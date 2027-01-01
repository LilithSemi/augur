//! Decides which models hold the memory of each GPU, and which requests run, wait or are
//! refused because of that.
//!
//! It has no thread, no clock and no device. The caller tells it what happened with `handle`,
//! does what `next` returns in that order, and reports how each placement and removal went. All
//! times are in nanoseconds on one clock that never goes back.
//!
//!     try manager.handle(.{ .arrived = .{ .model = m, .request = id } }, now);
//!     while (manager.next()) |action| perform(action);
//!     // Send a tick at manager.wakeAt(now), unless another event comes first.
//!
//! A device changes for one model at a time: the models in its way take no new request, their
//! replies end, they are removed, and then the new one is placed.

const std = @import("std");

const Allocator = std.mem.Allocator;

pub const ModelId = u32;
pub const DeviceId = u32;
/// Chosen by the caller, and in use until the request is admitted, refused or abandoned.
pub const RequestId = u64;

pub const Gpu = struct {
    memory: u64,
    /// Left free for other programs.
    reserve: u64 = 0,
    /// How long a model stays once it is placed, which stops two models from trading places all
    /// the time.
    min_hold_ns: u64 = 0,

    fn room(self: Gpu) u64 {
        return self.memory -| self.reserve;
    }
};

pub const Share = union(enum) {
    /// Of the memory after the reserve.
    percent: f32,
    bytes: u64,
    /// What the model needs, or an equal part of what the other shares leave.
    auto,
};

/// What a request does while its model is not on the device and has no room there.
pub const Policy = union(enum) {
    /// It waits until the models in the way are idle. After `max_wait_ns` they take no new
    /// request, so that they become idle.
    queue: struct { max_wait_ns: u64 },
    /// It is refused, unless the models in the way are idle.
    reject,
};

pub const Model = struct {
    /// Null for a model that always runs on the CPU.
    device: ?DeviceId = null,
    share: Share = .auto,
    /// Bytes that let all of the model run on the device.
    need: u64 = 0,
    /// The smallest budget that is worth a placement. Equal to `need` for a model that can only
    /// run on the device as a whole.
    least: u64 = 0,
    /// What to do with a share below `need`.
    too_small: enum { partial, refuse } = .partial,
    when_full: Policy = .{ .queue = .{ .max_wait_ns = 120 * std.time.ns_per_s } },

    /// The smallest budget that this model accepts.
    fn floor(self: *const Model) u64 {
        return if (self.too_small == .refuse) self.need else @min(self.least, self.need);
    }
};

/// The memory that a model gets whenever it is on its device.
pub const Size = union(enum) {
    bytes: u64,
    /// Too little for a useful part of the model, so it runs on the CPU.
    cpu,
    /// Below `need` for a model that refuses that. The program should not start.
    refused,
};

/// Turns the shares into sizes. Automatic shares are made to fit beside all the others when
/// that leaves each model enough. Otherwise they are as large as the device allows, and the
/// models take turns.
pub fn sizes(gpus: []const Gpu, models: []const Model, out: []Size) void {
    for (models, out) |*model, *size| {
        std.debug.assert(model.device == null or model.device.? < gpus.len);
        size.* = .cpu;
    }
    for (gpus, 0..) |gpu, device| {
        const room = gpu.room();
        var left = room;
        var floors: u64 = 0;
        for (models, out) |*model, *size| {
            if (model.device != @as(DeviceId, @intCast(device))) continue;
            const share = switch (model.share) {
                .percent => |x| @as(u64, @intFromFloat(@as(f64, @floatFromInt(room)) * x / 100)),
                .bytes => |x| x,
                .auto => {
                    floors +|= model.floor();
                    continue;
                },
            };
            size.* = fit(model, @min(share, room));
            if (size.* == .bytes) left -|= size.bytes;
        }
        const together = floors <= left;
        const level = if (together) waterLevel(models, @intCast(device), left) else 0;
        for (models, out) |*model, *size| {
            if (model.device != @as(DeviceId, @intCast(device)) or model.share != .auto) continue;
            const limit = if (together) @max(level, model.floor()) else if (model.floor() <= left) left else room;
            size.* = fit(model, @min(model.need, limit));
        }
    }
}

fn fit(model: *const Model, budget: u64) Size {
    if (budget > 0 and budget >= model.floor()) return .{ .bytes = budget };
    return if (model.too_small == .refuse) .refused else .cpu;
}

/// The largest level at which the automatic shares, each between its floor and its need, take no
/// more than `left`.
fn waterLevel(models: []const Model, device: DeviceId, left: u64) u64 {
    var low: u64 = 0;
    var high = left;
    while (low < high) {
        const level = high - (high - low) / 2;
        var sum: u64 = 0;
        for (models) |*model| {
            if (model.device != device or model.share != .auto) continue;
            sum +|= @min(model.need, @max(level, model.floor()));
        }
        if (sum <= left) low = level else high = level - 1;
    }
    return low;
}

pub const Event = union(enum) {
    /// The program is ready. Models that fit are placed without a request, in their order.
    start,
    arrived: struct { model: ModelId, request: RequestId },
    /// A waiting request whose client is gone. Ignored when it no longer waits.
    abandoned: RequestId,
    /// An admitted request of the model is over.
    ended: ModelId,
    placed: ModelId,
    /// The model left nothing on the device.
    place_failed: ModelId,
    removed: ModelId,
    /// The device did not give the memory back. The model cannot use the device any more, and
    /// nobody else can use that memory. A placement that failed in this way counts too.
    remove_failed: ModelId,
    /// The time that `wakeAt` gave has come.
    tick,
    /// Refuses what waits and all that comes. What was admitted goes on.
    stop,
};

pub const Action = union(enum) {
    admit: Target,
    wait: Target,
    refuse: struct { request: RequestId, model: ModelId, retry_after_ns: u64 },
    /// No reply of the model runs. Answer with `removed` or `remove_failed`.
    remove: struct { model: ModelId, device: DeviceId },
    /// Answer with `placed` or `place_failed`.
    place: struct { model: ModelId, device: DeviceId, budget: u64 },
    /// The model could not be placed or removed and stays on the CPU.
    run_on_cpu: ModelId,

    pub const Target = struct { request: RequestId, model: ModelId };
};

pub const Phase = enum {
    /// Not on its device. Its requests wait or are refused.
    off,
    placing,
    on,
    /// On the device, but new requests wait until the replies have ended and it is removed.
    draining,
    removing,
    cpu,
};

const State = struct {
    phase: Phase,
    /// Bytes it takes on the device.
    size: u64 = 0,
    active: usize = 0,
    placed_at: u64 = 0,
    /// When it last began or ended a reply.
    used_at: u64 = 0,
    /// Times it was placed after another model was removed for it.
    swaps: u64 = 0,
    /// To be placed at the start, if there is room.
    eager: bool = false,
    /// Whether its memory is gone for good, whatever the phase says.
    lost: bool = false,

    fn holds(self: *const State) bool {
        return self.lost or switch (self.phase) {
            .placing, .on, .draining, .removing => true,
            .off, .cpu => false,
        };
    }
};

const Waiting = struct { request: RequestId, model: ModelId, since: u64 };

/// The model that a device changes for.
const Change = struct { model: ModelId, evicts: bool };

pub const GpuManager = struct {
    gpa: Allocator,
    gpus: []const Gpu,
    models: []const Model,
    states: []State,
    changes: []?Change,
    /// In the order of arrival.
    waiting: std.ArrayList(Waiting) = .empty,
    actions: std.ArrayList(Action) = .empty,
    /// Actions that `next` has given out.
    taken: usize = 0,
    /// What a refused client is told when nothing better is known.
    retry_ns: u64 = 10 * std.time.ns_per_s,
    stopped: bool = false,

    /// Keeps both slices. Call `sizes` first to learn which model has too small a share.
    pub fn init(gpa: Allocator, gpus: []const Gpu, models: []const Model) error{ OutOfMemory, ShareTooSmall }!GpuManager {
        const budgets = try gpa.alloc(Size, models.len);
        defer gpa.free(budgets);
        sizes(gpus, models, budgets);
        const states = try gpa.alloc(State, models.len);
        errdefer gpa.free(states);
        for (states, budgets) |*state, size| state.* = switch (size) {
            .bytes => |bytes| .{ .phase = .off, .size = bytes },
            .cpu => .{ .phase = .cpu },
            .refused => return error.ShareTooSmall,
        };
        const changes = try gpa.alloc(?Change, gpus.len);
        errdefer gpa.free(changes);
        @memset(changes, null);
        var self: GpuManager = .{ .gpa = gpa, .gpus = gpus, .models = models, .states = states, .changes = changes };
        try self.actions.ensureTotalCapacity(gpa, 3 + 3 * models.len);
        return self;
    }

    pub fn deinit(self: *GpuManager) void {
        self.actions.deinit(self.gpa);
        self.waiting.deinit(self.gpa);
        self.gpa.free(self.changes);
        self.gpa.free(self.states);
        self.* = undefined;
    }

    pub fn phase(self: *const GpuManager, model: ModelId) Phase {
        return self.states[model].phase;
    }

    /// Bytes that count for the model on its device now.
    pub fn budget(self: *const GpuManager, model: ModelId) u64 {
        const state = &self.states[model];
        return if (state.holds()) state.size else 0;
    }

    pub fn swaps(self: *const GpuManager, model: ModelId) u64 {
        return self.states[model].swaps;
    }

    /// The next thing to do. Take all of them before the next event.
    pub fn next(self: *GpuManager) ?Action {
        if (self.taken == self.actions.items.len) return null;
        defer self.taken += 1;
        return self.actions.items[self.taken];
    }

    /// Only an arrival can fail, and it changes nothing then.
    pub fn handle(self: *GpuManager, event: Event, now: u64) error{OutOfMemory}!void {
        std.debug.assert(self.taken == self.actions.items.len);
        if (event == .arrived) {
            // Each waiting request gets one answer at most, a new one gets two, and a model can be
            // removed, placed and sent to the CPU. The next arrival makes room for itself.
            try self.waiting.ensureUnusedCapacity(self.gpa, 1);
            try self.actions.ensureTotalCapacity(self.gpa, self.waiting.items.len + 3 + 3 * self.models.len);
        }
        self.actions.clearRetainingCapacity();
        self.taken = 0;

        switch (event) {
            .start => for (self.states) |*state| {
                state.eager = state.phase == .off;
            },
            .arrived => |it| return self.arrive(it.model, it.request, now),
            .abandoned => |request| for (self.waiting.items, 0..) |it, i| {
                if (it.request != request) continue;
                _ = self.waiting.orderedRemove(i);
                break;
            },
            .ended => |model| {
                self.states[model].active -= 1;
                self.states[model].used_at = now;
            },
            .placed => |model| {
                const state = &self.states[model];
                std.debug.assert(state.phase == .placing);
                state.phase = .on;
                state.placed_at = now;
                state.used_at = now;
                const change = &self.changes[self.models[model].device.?];
                if (change.*.?.evicts) state.swaps += 1;
                change.* = null;
                self.admitAll(model, now);
            },
            .place_failed => |model| {
                std.debug.assert(self.states[model].phase == .placing);
                self.changes[self.models[model].device.?] = null;
                self.toCpu(model, now);
            },
            .removed => |model| {
                std.debug.assert(self.states[model].phase == .removing);
                self.states[model].phase = .off;
            },
            .remove_failed => |model| {
                const phase_was = self.states[model].phase;
                std.debug.assert(phase_was == .removing or phase_was == .placing);
                if (phase_was == .placing) self.changes[self.models[model].device.?] = null;
                self.states[model].lost = true;
                self.toCpu(model, now);
            },
            .tick => {},
            .stop => {
                self.stopped = true;
                for (self.waiting.items) |it| self.refuse(it.request, it.model, self.retry_ns);
                self.waiting.clearRetainingCapacity();
            },
        }
        self.settle(now);
    }

    /// When a `tick` is due, or null when only another event can change something.
    pub fn wakeAt(self: *const GpuManager, now: u64) ?u64 {
        var at: ?u64 = null;
        for (self.waiting.items) |it| {
            const device = self.models[it.model].device.?;
            if (self.changes[device] != null) continue;
            switch (self.models[it.model].when_full) {
                .queue => |queue| at = sooner(at, it.since +| queue.max_wait_ns, now),
                .reject => {},
            }
            for (self.models, self.states) |*model, *state| {
                if (model.device == device and state.phase == .on) at = sooner(at, self.heldUntil(state, device), now);
            }
        }
        return at;
    }

    fn sooner(best: ?u64, at: u64, now: u64) ?u64 {
        if (at <= now) return best;
        return @min(at, best orelse at);
    }

    fn heldUntil(self: *const GpuManager, state: *const State, device: DeviceId) u64 {
        return state.placed_at +| self.gpus[device].min_hold_ns;
    }

    fn arrive(self: *GpuManager, id: ModelId, request: RequestId, now: u64) void {
        if (self.stopped) return self.refuse(request, id, self.retry_ns);
        const state = &self.states[id];
        if (state.phase == .on or state.phase == .cpu) return self.admit(id, request, now);

        const device = self.models[id].device.?;
        self.waiting.appendAssumeCapacity(.{ .request = request, .model = id, .since = now });
        self.settle(now);
        // The model may have had room after all, or wait for others to leave.
        if (!self.waits(request)) return;
        const coming = if (self.changes[device]) |change| change.model == id else false;
        switch (self.models[id].when_full) {
            .queue => {},
            .reject => if (!coming) {
                _ = self.waiting.pop();
                return self.refuse(request, id, self.retryTime(device, now));
            },
        }
        self.actions.appendAssumeCapacity(.{ .wait = .{ .request = request, .model = id } });
    }

    /// When a refused client should come back: not before a model may leave the device.
    fn retryTime(self: *const GpuManager, device: DeviceId, now: u64) u64 {
        var held: ?u64 = null;
        for (self.models, self.states) |*model, *state| {
            if (model.device != device or state.phase != .on) continue;
            const left = self.heldUntil(state, device) -| now;
            held = @min(left, held orelse left);
        }
        return @max(held orelse 0, self.retry_ns);
    }

    fn waits(self: *const GpuManager, request: RequestId) bool {
        for (self.waiting.items) |it| if (it.request == request) return true;
        return false;
    }

    fn wanted(self: *const GpuManager, id: ModelId) bool {
        for (self.waiting.items) |it| if (it.model == id) return true;
        return self.states[id].eager;
    }

    fn admit(self: *GpuManager, id: ModelId, request: RequestId, now: u64) void {
        const state = &self.states[id];
        state.active += 1;
        state.used_at = now;
        self.actions.appendAssumeCapacity(.{ .admit = .{ .request = request, .model = id } });
    }

    fn admitAll(self: *GpuManager, id: ModelId, now: u64) void {
        var kept: usize = 0;
        for (self.waiting.items) |it| {
            if (it.model == id) {
                self.admit(id, it.request, now);
            } else {
                self.waiting.items[kept] = it;
                kept += 1;
            }
        }
        self.waiting.shrinkRetainingCapacity(kept);
    }

    fn refuse(self: *GpuManager, request: RequestId, id: ModelId, retry_after_ns: u64) void {
        self.actions.appendAssumeCapacity(.{ .refuse = .{ .request = request, .model = id, .retry_after_ns = retry_after_ns } });
    }

    fn toCpu(self: *GpuManager, id: ModelId, now: u64) void {
        self.states[id].phase = .cpu;
        self.states[id].eager = false;
        self.actions.appendAssumeCapacity(.{ .run_on_cpu = id });
        self.admitAll(id, now);
    }

    /// Moves every device as far as it can go without another event.
    fn settle(self: *GpuManager, now: u64) void {
        for (self.changes, 0..) |*change, i| {
            const device: DeviceId = @intCast(i);
            while (true) {
                if (change.* == null) change.* = self.choose(device, now) orelse break;
                if (!self.advance(device, change.*.?, now)) break;
                change.* = null;
            }
        }
    }

    /// Takes the change one step further. True when it is over.
    fn advance(self: *GpuManager, device: DeviceId, change: Change, now: u64) bool {
        const state = &self.states[change.model];
        if (state.phase == .placing) return false;
        var busy = false;
        var draining = false;
        for (self.models, self.states) |*model, *other| {
            if (model.device != device) continue;
            // It cannot be called back, and only one step is under way at a time.
            if (other.phase == .removing) return false;
            if (other.phase != .draining) continue;
            draining = true;
            busy = busy or other.active > 0;
        }

        if (self.stopped or !self.wanted(change.model)) {
            for (self.models, self.states, 0..) |*model, *other, i| {
                if (model.device != device or other.phase != .draining) continue;
                other.phase = .on;
                self.admitAll(@intCast(i), now);
            }
            return true;
        }
        if (busy) return false;
        if (draining) {
            for (self.models, self.states, 0..) |*model, *other, i| {
                if (model.device != device or other.phase != .draining) continue;
                other.phase = .removing;
                self.actions.appendAssumeCapacity(.{ .remove = .{ .model = @intCast(i), .device = device } });
            }
            return false;
        }
        if (state.size > self.free(device)) {
            // A device lost memory, and the model will never fit again.
            self.toCpu(change.model, now);
            return true;
        }
        state.phase = .placing;
        state.eager = false;
        self.actions.appendAssumeCapacity(.{ .place = .{ .model = change.model, .device = device, .budget = state.size } });
        return false;
    }

    fn free(self: *const GpuManager, device: DeviceId) u64 {
        var left = self.gpus[device].room();
        for (self.models, self.states) |*model, *state| {
            if (model.device == device and state.holds()) left -= state.size;
        }
        return left;
    }

    /// What is free once every model has left.
    fn reachable(self: *const GpuManager, device: DeviceId) u64 {
        var left = self.gpus[device].room();
        for (self.models, self.states) |*model, *state| {
            if (model.device == device and state.lost) left -= state.size;
        }
        return left;
    }

    /// The next model to place on a device where nothing changes, with the models in its way
    /// set to drain. The longest wait goes first.
    fn choose(self: *GpuManager, device: DeviceId, now: u64) ?Change {
        if (self.stopped) return null;
        for (self.waiting.items, 0..) |it, i| {
            if (self.models[it.model].device != device) continue;
            // Only the oldest request of a model counts.
            for (self.waiting.items[0..i]) |older| {
                if (older.model == it.model) break;
            } else {
                const late = switch (self.models[it.model].when_full) {
                    .queue => |queue| now -| it.since >= queue.max_wait_ns,
                    .reject => false,
                };
                const size = self.states[it.model].size;
                if (size <= self.free(device) or size > self.reachable(device)) return .{ .model = it.model, .evicts = false };
                if (self.evict(device, it.model, late, now)) return .{ .model = it.model, .evicts = true };
                // Nobody who came later may take the device from under it.
                if (late) return null;
            }
        }
        for (self.models, self.states, 0..) |*model, *state, i| {
            if (model.device != device or !state.eager) continue;
            if (state.size <= self.free(device)) return .{ .model = @intCast(i), .evicts = false };
            state.eager = false;
        }
        return null;
    }

    /// Sets enough models to drain to make room for `id`, or none. Takes idle models first and
    /// the least recently used of those, and models with replies only when `late`.
    fn evict(self: *GpuManager, device: DeviceId, id: ModelId, late: bool, now: u64) bool {
        const size = self.states[id].size;
        var room = self.free(device);
        while (room < size) {
            var best: ?*State = null;
            for (self.models, self.states) |*model, *state| {
                if (model.device != device or state.phase != .on) continue;
                if (now < self.heldUntil(state, device)) continue;
                if (state.active > 0 and !late) continue;
                if (best == null or before(state, best.?)) best = state;
            }
            const state = best orelse {
                for (self.models, self.states) |*model, *other| {
                    if (model.device == device and other.phase == .draining) other.phase = .on;
                }
                return false;
            };
            state.phase = .draining;
            room += state.size;
        }
        // A large one that came last can make others unnecessary. Spare those with replies first.
        for ([_]bool{ true, false }) |busy| {
            for (self.models, self.states) |*model, *state| {
                if (model.device != device or state.phase != .draining or (state.active > 0) != busy) continue;
                if (room - state.size < size) continue;
                state.phase = .on;
                room -= state.size;
            }
        }
        return true;
    }

    fn before(a: *const State, b: *const State) bool {
        if ((a.active == 0) != (b.active == 0)) return a.active == 0;
        return a.used_at < b.used_at;
    }
};
