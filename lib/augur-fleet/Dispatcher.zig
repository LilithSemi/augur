//! The one thread that runs models. Every engine posts its passes here and they run one at a
//! time, so two models never share the workers or a device, and a GPU session only ever sees
//! the thread that made it.
//!
//! Engines with work share the time. A chunk of a prompt is a pass. An engine posts one pass at
//! a time, and `Shares` picks the engine that has the next one.

const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const Shares = @import("Shares.zig");
const gpu = @import("GpuManager.zig");
const Io = std.Io;

pub const Error = augur.engine.Error || augur.engine.TextError || error{ WindowTooSmall, Stopped, Busy, Abandoned };

/// Where one engine posts its passes.
pub const Box = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque) Error!void,
    share: Shares.Share = .{},
    finished: Io.Event = .unset,
    failure: ?Error = null,
    /// How long the last pass ran, without the wait for its turn.
    spent: u64 = 0,
};

/// Moves models between their devices and the host, as the manager decides.
pub const Mover = struct {
    ctx: *anyopaque,
    /// Runs on the dispatch thread, between two passes. Returns what the manager has to know.
    call: *const fn (ctx: *anyopaque, move: Move) ?gpu.Event,

    pub const Move = union(enum) {
        place: struct { model: gpu.ModelId, device: gpu.DeviceId, budget: u64 },
        remove: struct { model: gpu.ModelId, device: gpu.DeviceId },
        run_on_cpu: gpu.ModelId,
    };
};

/// A request that asks to run, for as long as `admit` takes.
pub const Visit = struct {
    /// Asked now and then whether the client is still there.
    cancel: ?serve.Reply.Cancel = null,
    /// After `error.Busy`: when the client should try again.
    retry_after_ns: u64 = 0,

    id: gpu.RequestId = 0,
    settled: Io.Event = .unset,
    answer: ?(error{ Stopped, Busy }!void) = null,
};

/// Time between two looks at a client that waits.
const patience_ms = 250;

pub const Dispatcher = struct {
    gpa: std.mem.Allocator,
    io: Io,
    mutex: Io.Mutex = .init,
    /// Signalled when there may be something new to run, or a reason to end.
    work: Io.Condition = .init,
    shares: Shares = .{},
    /// Replies that `enter` let in and that are not over.
    replies: usize = 0,
    /// Set by `stop`. No pass begins after this time.
    limit: ?u64 = null,
    /// Set when `run` ends.
    ended: bool = false,
    /// Decides which models hold the devices. A model has the same number there and in `shares`.
    manager: ?gpu.GpuManager = null,
    mover: Mover = undefined,
    /// What the manager wants done, in order. `manage` makes room for all that can wait.
    moves: std.ArrayList(Mover.Move) = .empty,
    visits: std.ArrayList(*Visit) = .empty,
    next_visit: gpu.RequestId = 0,
    tick_at: ?u64 = null,
    maintenance: ?Maintenance = null,
    servicing: bool = false,
    resumed: Io.Condition = .init,

    pub const Maintenance = struct {
        ctx: *anyopaque,
        step: *const fn (*anyopaque) bool,
    };

    // Admit a waiting reply before the next maintenance step.
    fn idle(self: *Dispatcher, at: u64) void {
        if (self.replies != 0 or self.limit != null or self.maintenance == null) return self.sleep(at, self.limit);
        const job = self.maintenance.?;
        self.servicing = true;
        self.mutex.unlock(self.io);
        const pending = job.step(job.ctx);
        self.mutex.lockUncancelable(self.io);
        self.servicing = false;
        self.resumed.broadcast(self.io);
        if (self.limit != null or self.replies != 0) return;
        for (self.shares.all.items) |share| if (share.posted) return;
        const after = now();
        self.sleep(after, if (pending) after +| 100 * std.time.ns_per_ms else null);
    }

    pub fn init(gpa: std.mem.Allocator, io: Io) Dispatcher {
        return .{ .gpa = gpa, .io = io };
    }

    pub fn deinit(self: *Dispatcher) void {
        if (self.manager) |*manager| manager.deinit();
        self.moves.deinit(self.gpa);
        self.visits.deinit(self.gpa);
        self.shares.all.deinit(self.gpa);
        self.* = undefined;
    }

    /// `box` must stay where it is until the dispatcher is gone.
    pub fn add(self: *Dispatcher, box: *Box) error{OutOfMemory}!void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.shares.all.append(self.gpa, &box.share);
    }

    /// Hands the devices to a manager, which this owns from now on, and places the models that
    /// fit. Call it after every `add`, on the thread that will call `run`.
    pub fn manage(self: *Dispatcher, manager: gpu.GpuManager, mover: Mover) error{OutOfMemory}!void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        std.debug.assert(self.manager == null and manager.models.len == self.shares.all.items.len);
        try self.moves.ensureTotalCapacity(self.gpa, 3 * manager.models.len);
        self.manager = manager;
        self.mover = mover;
        self.tell(.start) catch unreachable;
        while (self.moves.items.len > 0) self.move();
    }

    /// Lets a reply begin, unless the dispatcher is about to stop.
    pub fn enter(self: *Dispatcher, box: *Box) Error!void {
        var visit: Visit = .{};
        return self.admit(box, &visit);
    }

    /// Lets a reply begin once its model is where it runs.
    pub fn admit(self: *Dispatcher, box: *Box, visit: *Visit) error{ Stopped, Busy, Abandoned, OutOfMemory }!void {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (self.limit != null) return error.Stopped;
            if (self.manager == null) {
                self.begin(box);
                while (self.servicing) self.resumed.waitUncancelable(self.io, &self.mutex);
                return;
            }
            try self.visits.ensureUnusedCapacity(self.gpa, 1);
            visit.id = self.next_visit;
            self.next_visit += 1;
            self.visits.appendAssumeCapacity(visit);
            errdefer self.forget(visit);
            try self.tell(.{ .arrived = .{ .model = self.numberOf(box), .request = visit.id } });
            if (visit.answer) |answer| return answer;
        }
        while (true) {
            const length: Io.Clock.Duration = .{ .raw = .fromMilliseconds(patience_ms), .clock = .awake };
            if (visit.settled.waitTimeout(self.io, .{ .duration = length })) |_| return visit.answer.? else |_| {}
            const cancel = visit.cancel orelse continue;
            if (!cancel.gone(cancel.ctx)) continue;
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (visit.answer) |answer| return answer;
            self.forget(visit);
            self.tell(.{ .abandoned = visit.id }) catch unreachable;
            return error.Abandoned;
        }
    }

    fn begin(self: *Dispatcher, box: *Box) void {
        self.replies += 1;
        box.share.replies += 1;
    }

    fn numberOf(self: *const Dispatcher, box: *const Box) gpu.ModelId {
        return @intCast(std.mem.indexOfScalar(*Shares.Share, self.shares.all.items, @constCast(&box.share)).?);
    }

    fn forget(self: *Dispatcher, visit: *Visit) void {
        const i = std.mem.indexOfScalar(*Visit, self.visits.items, visit) orelse return;
        _ = self.visits.swapRemove(i);
    }

    /// Tells the manager what happened and does what it answers. Only an arrival can fail.
    fn tell(self: *Dispatcher, event: gpu.Event) error{OutOfMemory}!void {
        const manager = if (self.manager) |*manager| manager else return;
        const at = now();
        try manager.handle(event, at);
        while (manager.next()) |action| switch (action) {
            .admit => |it| {
                self.begin(@fieldParentPtr("share", self.shares.all.items[it.model]));
                self.settle(it.request, {}, 0);
            },
            .refuse => |it| self.settle(it.request, if (self.limit != null) error.Stopped else error.Busy, it.retry_after_ns),
            .wait => {},
            .place => |it| self.moves.appendAssumeCapacity(.{ .place = .{ .model = it.model, .device = it.device, .budget = it.budget } }),
            .remove => |it| self.moves.appendAssumeCapacity(.{ .remove = .{ .model = it.model, .device = it.device } }),
            .run_on_cpu => |model| self.moves.appendAssumeCapacity(.{ .run_on_cpu = model }),
        };
        self.tick_at = manager.wakeAt(at);
        self.work.signal(self.io);
    }

    fn settle(self: *Dispatcher, id: gpu.RequestId, answer: error{ Stopped, Busy }!void, retry_after_ns: u64) void {
        for (self.visits.items) |visit| {
            if (visit.id != id) continue;
            self.forget(visit);
            visit.retry_after_ns = retry_after_ns;
            visit.answer = answer;
            // The visit may be gone right after this.
            return visit.settled.set(self.io);
        }
    }

    /// Carries out the first move without the lock, so that requests can arrive meanwhile.
    fn move(self: *Dispatcher) void {
        const next = self.moves.orderedRemove(0);
        self.mutex.unlock(self.io);
        const event = self.mover.call(self.mover.ctx, next);
        self.mutex.lockUncancelable(self.io);
        if (event) |it| self.tell(it) catch unreachable;
    }

    /// How often the model was placed in the room of another one.
    pub fn swaps(self: *Dispatcher, model: gpu.ModelId) u64 {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return if (self.manager) |*manager| manager.swaps(model) else 0;
    }

    /// Ends a reply that `enter` let in.
    pub fn leave(self: *Dispatcher, box: *Box) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.replies -= 1;
        box.share.replies -= 1;
        self.tell(.{ .ended = self.numberOf(box) }) catch unreachable;
        // The dispatcher may be waiting for the next pass of this one, or for the last reply.
        self.work.signal(self.io);
    }

    /// Has the pass of `box` run and waits for it. Returns how long it ran, in nanoseconds.
    pub fn submit(self: *Dispatcher, box: *Box) Error!u64 {
        {
            self.mutex.lockUncancelable(self.io);
            defer self.mutex.unlock(self.io);
            if (self.ended) return error.Stopped;
            self.shares.post(&box.share, now());
            self.work.signal(self.io);
        }
        box.finished.waitUncancelable(self.io);
        box.finished.reset();
        if (box.failure) |err| return err;
        return box.spent;
    }

    /// Runs passes until `stop`. Call it on the thread that opened the models.
    pub fn run(self: *Dispatcher) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (true) {
            const at = now();
            if (self.limit) |limit| {
                if (self.replies == 0 or at >= limit) break;
            }
            if (self.tick_at) |due| if (at >= due) {
                self.tell(.tick) catch unreachable;
                continue;
            };
            if (self.moves.items.len > 0) {
                self.move();
                continue;
            }
            switch (self.shares.pick(at)) {
                .run => |share| self.pass(@fieldParentPtr("share", share)),
                .wait => |until| self.sleep(at, @min(until, self.limit orelse until)),
                .idle => self.idle(at),
            }
        }
        self.ended = true;
        for (self.shares.all.items) |share| {
            if (!share.posted) continue;
            share.posted = false;
            const box: *Box = @fieldParentPtr("share", share);
            box.failure = error.Stopped;
            box.finished.set(self.io);
        }
    }

    /// Runs one pass without the lock.
    fn pass(self: *Dispatcher, box: *Box) void {
        const start = now();
        self.shares.begin(&box.share, start);
        self.mutex.unlock(self.io);
        box.failure = null;
        box.call(box.ctx) catch |err| {
            box.failure = err;
        };
        self.mutex.lockUncancelable(self.io);
        const end = now();
        box.spent = end - start;
        self.shares.end(end);
        box.finished.set(self.io);
    }

    fn sleep(self: *Dispatcher, at: u64, until: ?u64) void {
        const end = if (self.tick_at) |tick| @min(tick, until orelse tick) else until orelse return self.work.waitUncancelable(self.io, &self.mutex);
        const length: Io.Clock.Duration = .{ .raw = .fromNanoseconds(end -| at), .clock = .awake };
        self.work.waitTimeout(self.io, &self.mutex, .{ .duration = length }) catch {};
    }

    /// Lets no new reply in. The replies that run have `grace_ns` to end, and after that every
    /// pass fails. A second call can only shorten the time. The pass in flight always ends.
    pub fn stop(self: *Dispatcher, grace_ns: u64) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        const limit = now() +| grace_ns;
        const first = self.limit == null;
        self.limit = @min(limit, self.limit orelse limit);
        if (first) self.tell(.stop) catch unreachable;
        self.work.signal(self.io);
    }

    pub fn stopping(self: *Dispatcher) bool {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.limit != null;
    }
};

pub fn now() u64 {
    return augur.profile.now();
}

const testing = std.testing;

/// Posts passes of one length from its own thread.
const Load = struct {
    dispatcher: *Dispatcher,
    box: Box = undefined,
    passes: usize,
    length: u64,
    ran: usize = 0,
    ended: ?Error = null,

    fn init(self: *Load, dispatcher: *Dispatcher, passes: usize, length: u64) !void {
        self.* = .{ .dispatcher = dispatcher, .passes = passes, .length = length };
        self.box = .{ .ctx = self, .call = pass };
        try dispatcher.add(&self.box);
    }

    fn drive(self: *Load) void {
        self.dispatcher.enter(&self.box) catch |err| {
            self.ended = err;
            return;
        };
        defer self.dispatcher.leave(&self.box);
        for (0..self.passes) |_| _ = self.dispatcher.submit(&self.box) catch |err| {
            self.ended = err;
            return;
        };
    }

    fn pass(ctx: *anyopaque) Error!void {
        const self: *Load = @ptrCast(@alignCast(ctx));
        self.ran += 1;
        const until = now() + self.length;
        while (now() < until) std.atomic.spinLoopHint();
    }
};

const far = std.time.ns_per_hour;

test "threads under load all get their passes" {
    var dispatcher: Dispatcher = .init(testing.allocator, testing.io);
    defer dispatcher.deinit();
    var loads: [3]Load = undefined;
    for (&loads, 1..) |*load, i| try load.init(&dispatcher, 100, i * 20 * std.time.ns_per_us);
    const runner = try std.Thread.spawn(.{}, Dispatcher.run, .{&dispatcher});
    var threads: [3]std.Thread = undefined;
    for (&threads, &loads) |*thread, *load| thread.* = try std.Thread.spawn(.{}, Load.drive, .{load});
    for (threads) |thread| thread.join();
    dispatcher.stop(far);
    runner.join();
    for (loads) |load| {
        try testing.expectEqual(null, load.ended);
        try testing.expectEqual(100, load.ran);
    }
}

test "a stopped dispatcher fails what is posted and what comes after" {
    var dispatcher: Dispatcher = .init(testing.allocator, testing.io);
    defer dispatcher.deinit();
    var load: Load = undefined;
    try load.init(&dispatcher, 1, 0);

    // It may post before the stop or after it, and gets the same answer.
    const poster = try std.Thread.spawn(.{}, Load.drive, .{&load});
    dispatcher.stop(0);
    dispatcher.run();
    poster.join();
    try testing.expectEqual(0, load.ran);
    try testing.expectError(error.Stopped, dispatcher.submit(&load.box));
}

test "a stop with time lets a reply end and takes no new one" {
    var dispatcher: Dispatcher = .init(testing.allocator, testing.io);
    defer dispatcher.deinit();
    var load: Load = undefined;
    try load.init(&dispatcher, 3, 0);
    try dispatcher.enter(&load.box);
    dispatcher.stop(far);
    try testing.expect(dispatcher.stopping());
    try testing.expectError(error.Stopped, dispatcher.enter(&load.box));

    const runner = try std.Thread.spawn(.{}, Dispatcher.run, .{&dispatcher});
    for (0..3) |_| _ = try dispatcher.submit(&load.box);
    dispatcher.leave(&load.box);
    // Ends long before the time is up.
    runner.join();
    try testing.expectEqual(3, load.ran);
}

test "a second stop shortens the time of the first" {
    var dispatcher: Dispatcher = .init(testing.allocator, testing.io);
    defer dispatcher.deinit();
    var load: Load = undefined;
    try load.init(&dispatcher, std.math.maxInt(usize), 0);
    const runner = try std.Thread.spawn(.{}, Dispatcher.run, .{&dispatcher});
    const poster = try std.Thread.spawn(.{}, Load.drive, .{&load});
    while (@atomicLoad(usize, &load.ran, .monotonic) == 0) try std.Thread.yield();
    dispatcher.stop(far);
    dispatcher.stop(0);
    dispatcher.stop(far);
    runner.join();
    poster.join();
    try testing.expectEqual(error.Stopped, load.ended.?);
}
test "idle maintenance runs on the owner and stays out of a request" {
    const Probe = struct {
        owner: std.Thread.Id,
        d: *Dispatcher,
        steps: usize = 0,
        fn run(ptr: *anyopaque) bool {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            std.debug.assert(p.owner == std.Thread.getCurrentId() and p.d.replies == 0);
            p.steps += 1;
            if (p.steps == 2) p.d.stop(0);
            return true;
        }
        fn pass(ptr: *anyopaque) Error!void {
            const p: *@This() = @ptrCast(@alignCast(ptr));
            std.debug.assert(p.steps == 0);
        }
        fn drive(p: *@This(), box: *Box) void {
            _ = p.d.submit(box) catch unreachable;
            _ = p.d.submit(box) catch unreachable;
            p.d.leave(box);
        }
    };
    var d = Dispatcher.init(testing.allocator, testing.io);
    defer d.deinit();
    var p = Probe{ .owner = std.Thread.getCurrentId(), .d = &d };
    d.maintenance = .{ .ctx = &p, .step = Probe.run };
    var box = Box{ .ctx = &p, .call = Probe.pass };
    try d.add(&box);
    try d.enter(&box);
    const poster = try std.Thread.spawn(.{}, Probe.drive, .{ &p, &box });
    d.run();
    poster.join();
    try testing.expectEqual(2, p.steps);
}

test "a reply arriving during maintenance runs before the next step" {
    const Probe = struct {
        d: *Dispatcher,
        began: Io.Event = .unset,
        steps: usize = 0,
        fn step(ctx: *anyopaque) bool {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.steps += 1;
            p.began.set(p.d.io);
            while (true) {
                p.d.mutex.lockUncancelable(p.d.io);
                const admitted = p.d.replies != 0;
                p.d.mutex.unlock(p.d.io);
                if (admitted) break;
                std.Thread.yield() catch {};
            }
            return true;
        }
        fn call(ctx: *anyopaque) Error!void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            std.debug.assert(p.steps == 1);
            p.d.stop(0);
        }
        fn drive(p: *@This(), box: *Box) void {
            p.began.waitUncancelable(p.d.io);
            p.d.enter(box) catch unreachable;
            defer p.d.leave(box);
            _ = p.d.submit(box) catch unreachable;
        }
    };
    var d = Dispatcher.init(testing.allocator, testing.io);
    defer d.deinit();
    var p = Probe{ .d = &d };
    var box = Box{ .ctx = &p, .call = Probe.call };
    try d.add(&box);
    d.maintenance = .{ .ctx = &p, .step = Probe.step };
    const poster = try std.Thread.spawn(.{}, Probe.drive, .{ &p, &box });
    d.run();
    poster.join();
    try testing.expectEqual(1, p.steps);
}
