const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const plan = @import("plan.zig");
const dispatch = @import("Dispatcher.zig");
const gm = @import("GpuManager.zig");
const Engine = @import("Engine.zig").Engine;
const Session = @import("Engine.zig").Session;

const api = augur.engine;
const metrics = serve.metrics;
const glm_model = augur.glm_model;
const nemo_model = augur.nemo_model;
const Spec = plan.Spec;

/// What every model of a fleet starts a reply with.
pub const Defaults = struct {
    max_thinking_tokens: ?u32 = null,
    sampling: augur.sample.Override = .{},
    /// Each connection draws its own sequence from this.
    seed: u64 = 0,
    kernels: augur.gemv.Options = .{},
    /// Runs a prompt and a few tokens before the first request.
    warmup: bool = true,
};

pub const Seat = struct {
    /// Must outlive the fleet.
    name: []const u8,
    window: u32,
    slots: usize = 1,
    /// The rows of the widest prompt pass of the model, for a model that does not read prompts in chunks.
    prompt_rows: usize = 0,
    /// The part of the engine time this model gets while others have work, against theirs.
    weight: f32 = 1,
    defaults: Defaults = .{},
    /// How the model uses a device that `Fleet.manage` gives it.
    place: Place = .{},
    /// The clock of the cards that the model runs on, or null. It must outlive the fleet.
    clock: ?*augur.tensix.Clock = null,
};

/// How a model that starts on the host uses a device later.
pub const Place = struct {
    /// Whether the states of its conversations live on the device. They are then lost when it
    /// leaves, and the next turn of each conversation reads its history again.
    states: bool = false,
    glm: struct { nvfp4: bool = false, expert_rows: usize = 0 } = .{},
    /// For `states` of a Nemo model.
    slots: usize = 1,
    /// Used when the budget has room for its buffers.
    block_prefill: bool = true,
};

/// A model of another kind that can move to a device and back.
pub const Other = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    status: *const api.Status,

    pub const VTable = struct {
        /// On an error the model goes on where it was. `status` then still counts the bytes that
        /// the device kept.
        place: *const fn (ptr: *anyopaque, device: u32, budget: usize) anyerror!void,
        /// The model leaves the device also on an error.
        remove: *const fn (ptr: *anyopaque) anyerror!void,
    };
};

/// The opened model behind a member, which knows where it runs.
pub const Source = union(enum) {
    glm: *glm_model.Model,
    nemo: *nemo_model.Model,
    deepseek: *augur.deepseek_model.Model,
    other: Other,
    /// An engine without one of these models. It counts as running on the CPU.
    bare,

    fn place(self: Source, how: Place, device_: u32, budget: usize) anyerror!void {
        switch (self) {
            .glm => |model| return model.place(.{ .device = device_, .budget = budget, .nvfp4 = how.glm.nvfp4, .expert_rows = how.glm.expert_rows }),
            .nemo => |model| return model.place(.{
                .device = device_,
                .budget = budget,
                .mode = if (how.states) .{ .full = how.slots } else .dense,
                .block_prefill = how.block_prefill and budget >= nemo_model.fullNeed(how.slots, true, model.dense_quant).total(),
            }),
            .other => |other| return other.vtable.place(other.ptr, device_, budget),
            .deepseek, .bare => return error.Unsupported,
        }
    }

    fn remove(self: Source) anyerror!void {
        switch (self) {
            .other => |other| return other.vtable.remove(other.ptr),
            .bare => return error.NotPlaced,
            inline else => |model| return model.remove(),
        }
    }

    fn placement(self: Source) metrics.Placement {
        const where: api.Placement = switch (self) {
            .bare => .cpu,
            .other => |other| other.status.placement(),
            inline else => |model| model.placement(),
        };
        return switch (where) {
            .gpu => .gpu,
            .partial => .partial,
            .cpu => .cpu,
        };
    }

    fn device(self: Source) ?u32 {
        return switch (self) {
            .bare => null,
            .other => |other| other.status.device(),
            inline else => |model| model.deviceOrdinal(),
        };
    }

    fn deviceBytes(self: Source) u64 {
        return switch (self) {
            .bare => 0,
            .other => |other| other.status.bytes.load(.monotonic),
            inline else => |model| model.deviceBytes(),
        };
    }

    fn close(self: Source) void {
        switch (self) {
            .bare, .other => {},
            inline else => |model| model.close(),
        }
    }
};

/// What happens while a model opens, for a program that shows progress. Called on the thread
/// that opens it.
pub const Watch = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, spec: *const Spec, event: Event) void,

    pub const Event = union(enum) {
        opening,
        glm: struct { report: *const glm_model.Report, stage: glm_model.Stage },
        nemo: struct { report: *const nemo_model.Report, step: nemo_model.Step },
        /// The model did not open. The step is the one that failed, when the model tells.
        failed: struct { err: anyerror, step: ?nemo_model.Step },
        ready: *const Member,
    };
};

pub const Member = struct {
    name: []const u8,
    engine: Engine,
    source: Source,
    /// Whether the fleet closes the model.
    owned: bool,
    place: Place,
    warmup_ns: ?u64 = null,

    /// Where the model runs, and what it holds there.
    pub fn runsOn(self: *const Member) struct { placement: metrics.Placement, device: ?u32, device_bytes: u64 } {
        return .{ .placement = self.source.placement(), .device = self.source.device(), .device_bytes = self.source.deviceBytes() };
    }

    fn sample(self: *Member, into: []metrics.Slot) metrics.Model {
        const report = self.engine.sample(into);
        const where = self.runsOn();
        return .{
            .name = self.name,
            .window = self.engine.window,
            .report = report,
            .slots = into[0..@min(into.len, self.engine.slots.len)],
            .placement = where.placement,
            .device = where.device,
            .device_bytes = where.device_bytes,
        };
    }
};

/// Open, run and close it on one thread, because a GPU session takes calls only from the thread
/// that made it. Everything else may come from any thread.
pub const Fleet = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    log: ?serve.Log,
    dispatcher: dispatch.Dispatcher,
    /// The ordinals behind the device numbers of the manager.
    ordinals: []const u32 = &.{},
    members: std.ArrayList(*Member) = .empty,
    /// Answers the requests that name no model.
    default: usize = 0,
    /// Lets `run` give the clock of the cards back when no reply is open for some seconds.
    lower_clock: bool = false,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, log: ?serve.Log) Fleet {
        return .{ .gpa = gpa, .io = io, .log = log, .dispatcher = .init(gpa, io) };
    }

    /// Closes the models that the fleet opened, the last one first. The sessions must be closed.
    pub fn deinit(self: *Fleet) void {
        var i = self.members.items.len;
        while (i > 0) {
            i -= 1;
            self.discard(self.members.items[i]);
        }
        self.members.deinit(self.gpa);
        self.dispatcher.deinit();
        self.* = undefined;
    }

    fn discard(self: *Fleet, member: *Member) void {
        member.engine.deinit();
        if (member.owned) member.source.close();
        self.gpa.destroy(member);
    }

    /// Opens a model and gives it a place. The fleet must not move after its first model.
    pub fn open(self: *Fleet, workers: *augur.Workers, spec: *const Spec, defaults: Defaults, watch: ?Watch) !*Member {
        var relay: Relay = .{ .spec = spec, .watch = watch };
        relay.tell(.opening);
        const source = relay.open(self.gpa, self.io, workers) catch |err| {
            relay.tell(.{ .failed = .{ .err = err, .step = relay.failed_step } });
            return err;
        };
        errdefer source.close();
        const engine, const text, const window = switch (source) {
            .bare, .other => unreachable,
            .glm => |model| .{ model.engine(), model.text(), model.serveWindow() },
            .nemo => |model| .{ model.engine(), model.text().?, model.serveWindow() },
            .deepseek => |model| .{ model.engine(), model.text(), model.serveWindow() },
        };
        const member = try self.adopt(source, engine, text, .{
            .name = spec.name,
            .window = spec.window orelse window,
            .slots = spec.slots,
            .weight = spec.weight,
            .defaults = defaults,
            .place = spec.place,
            .clock = switch (source) {
                .nemo => |model| if (model.tensix) |card| &card.clock else null,
                else => null,
            },
        });
        if (spec.max_thinking_tokens) |limit| member.engine.max_thinking_tokens = limit;
        member.owned = true;
        relay.tell(.{ .ready = member });
        return member;
    }

    /// Gives a place to a model that the caller opened and closes after the fleet is gone.
    pub fn adopt(self: *Fleet, source: Source, engine: api.Engine, text: api.Text, seat: Seat) !*Member {
        try self.members.ensureUnusedCapacity(self.gpa, 1);
        const member = try self.gpa.create(Member);
        errdefer self.gpa.destroy(member);
        const d = seat.defaults;
        member.* = .{
            .name = seat.name,
            .engine = try .init(self.gpa, self.io, engine, text, seat.window, seat.name, d.sampling.over(engine.info.sampling), d.seed, seat.slots),
            .source = source,
            .owned = false,
            .place = seat.place,
        };
        errdefer member.engine.deinit();
        member.engine.log = self.log;
        member.engine.max_thinking_tokens = d.max_thinking_tokens;
        member.engine.prompt_rows = seat.prompt_rows;
        member.engine.clock = seat.clock;
        switch (source) {
            .nemo => |model| {
                member.engine.prompt_span = &model.prompt_span;
                // Below the width of the resident engine a pass of one chat is faster. Rows on cards are not.
                if (model.tensix == null) member.engine.nemo = &model.nemo;
            },
            else => {},
        }
        member.engine.setOptions(d.kernels);
        if (d.warmup) {
            const start = dispatch.now();
            try member.engine.warmup();
            member.warmup_ns = dispatch.now() - start;
        }
        try member.engine.attach(&self.dispatcher, seat.weight);
        self.members.appendAssumeCapacity(member);
        return member;
    }

    /// Lets the models share the devices in `gpus`, whose ordinals are in `ordinals`. `wants` has
    /// an entry for each model, in the order of their opening. Places those that fit before it
    /// returns, and swaps them while `run` serves requests. The slices must outlive the fleet.
    /// The models must be on the host, on the thread that opened them.
    pub fn manage(self: *Fleet, gpus: []const gm.Gpu, ordinals: []const u32, wants: []const gm.Model) !void {
        std.debug.assert(gpus.len == ordinals.len and wants.len == self.members.items.len);
        var manager: gm.GpuManager = try .init(self.gpa, gpus, wants);
        errdefer manager.deinit();
        for (wants, self.members.items, 0..) |want, member, i| {
            if (want.device != null and manager.phase(@intCast(i)) == .cpu) self.report(member, .{ .what = .stays_on_cpu });
        }
        self.ordinals = ordinals;
        try self.dispatcher.manage(manager, .{ .ctx = self, .call = move });
    }

    const Moved = @FieldType(serve.Event, "moved");
    const What = struct { what: @FieldType(Moved, "what"), ns: u64 = 0, err: ?anyerror = null };

    fn report(self: *Fleet, member: *const Member, what: What) void {
        const log = self.log orelse return;
        const where = member.runsOn();
        log.emit(.{ .moved = .{ .model = member.name, .what = what.what, .device = where.device, .bytes = where.device_bytes, .ns = what.ns, .err = what.err } });
    }

    /// Runs on the dispatch thread while no reply of the model runs.
    fn move(ctx: *anyopaque, what: dispatch.Mover.Move) ?gm.Event {
        const self: *Fleet = @ptrCast(@alignCast(ctx));
        const start = dispatch.now();
        switch (what) {
            .place => |it| {
                const member = self.members.items[it.model];
                if (self.placeMember(member, self.ordinals[it.device], @intCast(it.budget))) |_| {
                    self.report(member, .{ .what = if (member.source.placement() == .partial) .partly_placed else .placed, .ns = dispatch.now() - start });
                    return .{ .placed = it.model };
                } else |err| {
                    self.report(member, .{ .what = .place_failed, .err = err });
                    return if (member.source.deviceBytes() == 0) .{ .place_failed = it.model } else .{ .remove_failed = it.model };
                }
            },
            .remove => |it| {
                const member = self.members.items[it.model];
                if (member.place.states) member.engine.dropStates();
                if (member.source.remove()) |_| {
                    self.report(member, .{ .what = .removed, .ns = dispatch.now() - start });
                    return .{ .removed = it.model };
                } else |err| {
                    self.report(member, .{ .what = .remove_failed, .err = err });
                    return .{ .remove_failed = it.model };
                }
            },
            .run_on_cpu => |model| {
                const member = self.members.items[model];
                member.engine.makeStates() catch |err| self.report(member, .{ .what = .stays_on_cpu, .err = err });
                return null;
            },
        }
    }

    fn placeMember(_: *Fleet, member: *Member, ordinal: u32, budget: usize) anyerror!void {
        if (member.place.states) member.engine.dropStates();
        try member.source.place(member.place, ordinal, budget);
        member.engine.makeStates() catch |err| {
            // The bytes that this leaves behind tell the caller when it fails.
            member.source.remove() catch {};
            return err;
        };
    }

    /// The member that answers for `name`. An empty name gets the default model, and with one
    /// model every name gets that one.
    pub fn find(self: *const Fleet, name: []const u8) ?*Member {
        return self.members.items[self.place(name) orelse return null];
    }

    fn place(self: *const Fleet, name: []const u8) ?usize {
        if (name.len == 0 or self.members.items.len == 1) return self.default;
        for (self.members.items, 0..) |member, i| {
            if (std.mem.eql(u8, member.name, name)) return i;
        }
        return null;
    }

    /// Names the model for requests that name none. The first one is it until then.
    pub fn setDefault(self: *Fleet, name: []const u8) error{UnknownModel}!void {
        for (self.members.items, 0..) |member, i| {
            if (!std.mem.eql(u8, member.name, name)) continue;
            self.default = i;
            return;
        }
        return error.UnknownModel;
    }

    fn idle(ctx: *anyopaque) bool {
        const self: *Fleet = @ptrCast(@alignCast(ctx));
        var pending = false;
        if (self.lower_clock) for (self.members.items) |member| {
            if (member.engine.clock) |clock| if (clock.settle(dispatch.now())) {
                pending = true;
            };
        };
        for (self.members.items) |member| switch (member.source) {
            .nemo => |model| if (model.device_model) |*gpu| {
                if (gpu.warming()) {
                    pending = true;
                    if (!gpu.readyForIdle()) continue;
                    _ = gpu.idle();
                    return true;
                }
            },
            else => {},
        };
        return pending;
    }
    /// Runs the passes of all models until `stop`.
    pub fn run(self: *Fleet) void {
        if (self.lower_clock) for (self.members.items) |member| {
            if (member.engine.clock != null) self.dispatcher.maintenance = .{ .ctx = self, .step = idle };
        };
        for (self.members.items) |member| switch (member.source) {
            .nemo => |model| {
                model.startWarmup();
                self.dispatcher.maintenance = .{ .ctx = self, .step = idle };
            },
            else => {},
        };
        self.dispatcher.run();
        for (self.members.items) |member| switch (member.source) {
            .nemo => |model| if (model.device_model) |*gpu| gpu.stopWarmup(),
            else => {},
        };
    }

    /// Lets no new reply in. The replies that run have `grace_ns` to end, and `run` returns when
    /// the last one is over. After that time they fail with `error.Stopped`. A second call can
    /// shorten the time. The pass in flight always ends.
    pub fn stop(self: *Fleet, grace_ns: u64) void {
        self.dispatcher.stop(grace_ns);
    }

    pub fn service(self: *Fleet) serve.Reply.Service {
        return .{ .ptr = self, .vtable = &service_vtable };
    }

    const service_vtable: serve.Reply.Service.VTable = .{
        .count = countThunk,
        .model = modelThunk,
        .find = findThunk,
        .open = openThunk,
        .close = closeThunk,
        .sample = sampleThunk,
        .stopping = stoppingThunk,
    };

    fn from(ptr: *anyopaque) *Fleet {
        return @ptrCast(@alignCast(ptr));
    }

    fn stoppingThunk(ptr: *anyopaque) bool {
        return from(ptr).dispatcher.stopping();
    }

    fn countThunk(ptr: *anyopaque) usize {
        return from(ptr).members.items.len;
    }

    fn modelThunk(ptr: *anyopaque, index: usize) serve.Reply.Service.Model {
        const member = from(ptr).members.items[index];
        return .{ .name = member.name, .window = member.engine.window, .slots = member.engine.slots.len };
    }

    fn findThunk(ptr: *anyopaque, name: []const u8) ?usize {
        return from(ptr).place(name);
    }

    fn openThunk(ptr: *anyopaque, index: usize) anyerror!serve.Reply.Backend {
        const session = try from(ptr).members.items[index].engine.open();
        return session.backend();
    }

    fn closeThunk(_: *anyopaque, backend: serve.Reply.Backend) void {
        const session: *Session = @ptrCast(@alignCast(backend.ptr));
        session.engine.close(session);
    }

    fn sampleThunk(ptr: *anyopaque, index: usize, into: []metrics.Slot) metrics.Model {
        const self = from(ptr);
        var model = self.members.items[index].sample(into);
        model.swaps = self.dispatcher.swaps(@intCast(index));
        return model;
    }
};

/// Opens the model of a spec and passes on what its loader reports.
const Relay = struct {
    spec: *const Spec,
    watch: ?Watch,
    failed_step: ?nemo_model.Step = null,

    fn tell(self: *const Relay, event: Watch.Event) void {
        if (self.watch) |watch| watch.call(watch.ctx, self.spec, event);
    }

    fn open(self: *Relay, gpa: std.mem.Allocator, io: std.Io, workers: *augur.Workers) !Source {
        switch (self.spec.loader) {
            .glm => |wanted| {
                var options = wanted;
                options.watch = .{ .ctx = self, .call = glmStage };
                var report: glm_model.Report = .{};
                return .{ .glm = try .open(gpa, io, self.spec.path, workers, options, &report) };
            },
            .nemo => |wanted| {
                var options = wanted;
                options.watch = .{ .ctx = self, .call = nemoStep };
                var report: nemo_model.Report = .{};
                errdefer self.failed_step = report.step;
                return .{ .nemo = try .open(gpa, io, self.spec.path, workers, options, &report) };
            },
            .deepseek => |options| return .{ .deepseek = try .open(gpa, io, self.spec.path, workers, options) },
        }
    }

    fn glmStage(ctx: *anyopaque, report: *const glm_model.Report, stage: glm_model.Stage) void {
        const self: *Relay = @ptrCast(@alignCast(ctx));
        self.tell(.{ .glm = .{ .report = report, .stage = stage } });
    }

    fn nemoStep(ctx: *anyopaque, report: *const nemo_model.Report, step: nemo_model.Step) void {
        const self: *Relay = @ptrCast(@alignCast(ctx));
        self.tell(.{ .nemo = .{ .report = report, .step = step } });
    }
};
