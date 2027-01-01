//! Models that take turns on one device. The device is the fake one of Anvil, without room for a
//! single matrix, so the host computes every reply and its text has to stay the same.

const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const gm = @import("GpuManager.zig");
const Fleet = @import("Fleet.zig").Fleet;
const Other = @import("Fleet.zig").Other;
const Session = @import("Engine.zig").Session;
const helper = @import("Fleet_test.zig");

const Compute = augur.compute.Compute;
const support = augur.test_support;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const ms = std.time.ns_per_ms;
const hour = std.time.ns_per_hour;

/// What the models hold on the device, which must never be more than it has.
const Ledger = struct {
    room: u64,
    held: u64 = 0,
};

/// Moves the context of a model, and takes real memory for its budget so that a leak shows.
const Movable = struct {
    ledger: *Ledger,
    home: *Compute,
    card: *Compute,
    live: ?*Compute,
    block: []u8 = &.{},
    status: augur.engine.Status = .{},
    placed: usize = 0,
    removed: usize = 0,
    fail_place: bool = false,
    fail_remove: bool = false,

    fn other(self: *Movable) Other {
        return .{ .ptr = self, .vtable = &.{ .place = place, .remove = remove }, .status = &self.status };
    }

    fn place(ptr: *anyopaque, device: u32, budget: usize) anyerror!void {
        const self: *Movable = @ptrCast(@alignCast(ptr));
        try testing.expectEqual(0, self.block.len);
        try testing.expect(self.ledger.held + budget <= self.ledger.room);
        if (self.fail_place) return error.DeviceFailure;
        self.block = try gpa.alloc(u8, budget);
        self.ledger.held += budget;
        self.placed += 1;
        self.live = self.card;
        self.status.bytes.store(budget, .monotonic);
        self.status.set(.gpu, device);
    }

    fn remove(ptr: *anyopaque) anyerror!void {
        const self: *Movable = @ptrCast(@alignCast(ptr));
        self.live = self.home;
        self.status.set(.cpu, self.status.device());
        if (self.fail_remove) return error.DeviceFailure;
        self.release();
        self.removed += 1;
        self.status.bytes.store(0, .monotonic);
        self.status.set(.cpu, null);
    }

    fn release(self: *Movable) void {
        self.ledger.held -= self.block.len;
        gpa.free(self.block);
        self.block = &.{};
    }
};

/// A tiny GLM that keeps its states on the host and a tiny Nemo that keeps them on the device,
/// on a card with room for one of them.
const Bench = struct {
    host: support.Scope,
    card: Compute,
    pool: *augur.pool.Pool,
    fixture: support.Fixture,
    tiny: *support.NemoTiny,
    ledger: Ledger,
    moving: [2]Movable,
    glm: augur.engine_glm.Glm,
    nemo: augur.engine_nemo.Nemo,
    gpus: [1]gm.Gpu,
    wants: [2]gm.Model,
    fleet: Fleet,

    const glm_id = 0;
    const nemo_id = 1;

    fn init(self: *Bench, min_hold_ns: u64, policy: gm.Policy) !void {
        self.host = try .init(gpa);
        errdefer self.host.deinit();
        self.card = try support.fakeCard(gpa);
        errdefer self.card.deinit();
        self.card.limit = 0;
        self.pool = try .init(gpa, 2);
        errdefer self.pool.deinit(gpa);
        self.fixture = try .load(gpa);
        errdefer self.fixture.deinit(gpa);
        self.tiny = try .create(gpa, 0x5eed);
        errdefer self.tiny.destroy(gpa);
        self.ledger = .{ .room = 1000 };
        for (&self.moving) |*it| it.* = .{ .ledger = &self.ledger, .home = &self.host.engine, .card = &self.card, .live = &self.host.engine };
        self.glm = .init(gpa, .{ .live = &self.moving[glm_id].live, .pool = self.pool, .ways = 3 }, self.fixture.shape(), self.fixture.weights(), 0, 4);
        self.nemo = .init(.{ .live = &self.moving[nemo_id].live, .pool = self.pool, .ways = 3 }, &self.tiny.model, self.tiny.config, null, 1, 0);
        self.nemo.experts = self.tiny.float_experts.provider();
        self.gpus = .{.{ .memory = 1100, .reserve = 100, .min_hold_ns = min_hold_ns }};
        self.wants = .{
            .{ .device = 0, .need = 800, .least = 800, .when_full = policy },
            .{ .device = 0, .need = 700, .least = 700, .when_full = policy },
        };
        self.fleet = .init(gpa, io, null);
        errdefer self.fleet.deinit();
        _ = try self.fleet.adopt(.{ .other = self.moving[glm_id].other() }, self.glm.interface(), helper.Digits.side, .{ .name = "glm", .window = 64, .slots = 2, .defaults = helper.greedy });
        _ = try self.fleet.adopt(.{ .other = self.moving[nemo_id].other() }, self.nemo.interface(), helper.Digits.side, .{ .name = "nemo", .window = 48, .slots = 2, .defaults = helper.greedy, .place = .{ .states = true } });
    }

    fn manage(self: *Bench) !void {
        try self.fleet.manage(&self.gpus, &.{4}, &self.wants);
    }

    fn deinit(self: *Bench) void {
        self.fleet.deinit();
        for (&self.moving) |*it| it.release();
        testing.expectEqual(0, self.ledger.held) catch unreachable;
        self.glm.deinit();
        self.tiny.destroy(gpa);
        self.fixture.deinit(gpa);
        self.pool.deinit(gpa);
        self.card.deinit();
        self.host.deinit();
    }

    fn totals(self: *Bench, id: usize) serve.metrics.Totals {
        var slots: [2]serve.metrics.Slot = undefined;
        return self.fleet.members.items[id].engine.sample(&slots).totals;
    }

    fn open(self: *Bench, id: usize) !*Session {
        return self.fleet.members.items[id].engine.open();
    }
};

const names = [_][]const u8{ "glm", "nemo" };
const prompts = [_][]const u8{ "abc", "abcabcab", "a longer prompt of several chunks", "x" };

test "many swaps under load lose no request and change no text" {
    var bench: Bench = undefined;
    try bench.init(0, .{ .queue = .{ .max_wait_ns = 2 * ms } });
    defer bench.deinit();

    var alone: [2][prompts.len][]u8 = undefined;
    {
        const running: helper.Running = try .start(&bench.fleet);
        defer running.end();
        for (names, &alone) |name, *texts| for (prompts, texts) |prompt, *text| {
            text.* = try helper.replyOf(&bench.fleet, name, prompt, 6);
        };
    }
    defer for (alone) |texts| for (texts) |text| gpa.free(text);
    const before = [2]serve.metrics.Totals{ bench.totals(0), bench.totals(1) };
    // The first run ended the dispatcher for good, so the fleet gets a new one.
    bench.fleet.dispatcher.limit = null;
    bench.fleet.dispatcher.ended = false;

    try bench.manage();
    const running: helper.Running = try .start(&bench.fleet);
    const Client = struct {
        bench: *Bench,
        id: usize,
        want: *const [prompts.len][]u8,
        first: usize,
        answered: usize = 0,
        failure: ?anyerror = null,

        const rounds = 40;

        fn drive(self: *@This()) void {
            for (0..rounds) |i| self.once((self.first + i) % prompts.len) catch |err| {
                self.failure = err;
                return;
            };
        }

        fn once(self: *@This(), i: usize) !void {
            const got = try helper.replyOf(&self.bench.fleet, names[self.id], prompts[i], 6);
            defer gpa.free(got);
            try testing.expectEqualStrings(self.want[i], got);
            self.answered += 1;
        }
    };
    var clients: [6]Client = undefined;
    var threads: [6]std.Thread = undefined;
    for (&clients, &threads, 0..) |*client, *thread, i| {
        client.* = .{ .bench = &bench, .id = i % 2, .want = &alone[i % 2], .first = i };
        thread.* = try .spawn(.{}, Client.drive, .{client});
    }
    for (threads) |thread| thread.join();
    running.end();
    for (clients) |client| {
        if (client.failure) |err| return err;
        try testing.expectEqual(Client.rounds, client.answered);
    }
    // Both went back and forth, and every removal gave its memory back.
    for (&bench.moving) |*it| {
        try testing.expect(it.placed > 10);
        try testing.expect(it.placed - it.removed <= 1);
    }
    var prompt_tokens: usize = 0;
    for (prompts) |prompt| prompt_tokens += prompt.len;
    prompt_tokens *= 3 * Client.rounds / prompts.len;
    for (0..2) |id| {
        const now = bench.totals(id);
        const was = before[id];
        try testing.expectEqual(3 * Client.rounds * 6, now.output - was.output);
        // The three sources together are the whole input.
        try testing.expectEqual(prompt_tokens, now.computed + now.cached + now.reread - was.computed - was.cached - was.reread);
        // Only the states on the device went with it.
        if (id == Bench.glm_id) try testing.expectEqual(0, now.reread);
    }
}

fn say(session: *Session, prompt: []const u8, tokens: u32) !void {
    _ = try session.start(prompt, .{ .max_tokens = tokens });
    while (try session.next()) |_| {}
}

test "a prompt that a swap made cold is read again and billed as cached" {
    var bench: Bench = undefined;
    try bench.init(0, .{ .queue = .{ .max_wait_ns = hour } });
    defer bench.deinit();
    try bench.manage();
    const running: helper.Running = try .start(&bench.fleet);
    defer running.end();
    const glm = try bench.open(Bench.glm_id);
    defer glm.engine.close(glm);
    const nemo = try bench.open(Bench.nemo_id);
    defer nemo.engine.close(nemo);

    try testing.expectEqual(.gpu, bench.moving[Bench.glm_id].status.placement());
    try say(nemo, "abc", 2);
    try testing.expectEqual(.gpu, bench.moving[Bench.nemo_id].status.placement());
    try testing.expectEqual(4, bench.fleet.members.items[Bench.nemo_id].runsOn().device);
    // On the device, the next turn finds the first one.
    try say(nemo, "abcdef", 2);
    try testing.expectEqual(3, nemo.backend().vtable.cached.?(nemo));
    try testing.expectEqual(3, bench.totals(Bench.nemo_id).cached);

    try say(glm, "abc", 2);
    try say(nemo, "abcdefgh", 2);
    const totals = bench.totals(Bench.nemo_id);
    try testing.expectEqual(6, nemo.backend().vtable.cached.?(nemo));
    try testing.expectEqual(6, totals.reread);
    try testing.expectEqual(3, totals.cached);
    try testing.expectEqual(3 + 3 + 2, totals.computed);

    // The host states of the other model are where they were.
    try say(glm, "abcde", 2);
    try testing.expectEqual(3, bench.totals(Bench.glm_id).cached);
    try testing.expectEqual(0, bench.totals(Bench.glm_id).reread);
    try testing.expectEqual(2, bench.fleet.dispatcher.swaps(Bench.nemo_id));

    const text = try serve.metrics.prometheus(gpa, &.{bench.fleet.service().sample(Bench.nemo_id, &.{})});
    defer gpa.free(text);
    try testing.expect(std.mem.indexOf(u8, text, "augur_model_swaps_total{model=\"nemo\"} 2\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "source=\"reread\"} 6\n") != null);
}

test "a refused request has a status and a time, also when it wants a stream" {
    var bench: Bench = undefined;
    try bench.init(hour, .reject);
    defer bench.deinit();
    try bench.manage();
    var web: helper.Web = undefined;
    try web.start(&bench.fleet);
    defer web.end();
    const body = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"max_tokens\":2}";
    for ([_][]const u8{ "/v1/chat/completions", "/v1/messages" }) |route| {
        for ([_][]const u8{ "{\"model\":\"nemo\",", "{\"model\":\"nemo\",\"stream\":true," }) |start| {
            const payload = try gpa.print("{s}{s}", .{ start, body });
            defer gpa.free(payload);
            const answer = try web.ask(route, payload);
            defer gpa.free(answer.body);
            try testing.expectEqual(.service_unavailable, answer.status);
            try testing.expect(answer.retry_after);
            try testing.expect(std.mem.indexOf(u8, answer.body, serve.Reply.busy_text) != null);
        }
        // The one that holds the device answers on the same connection.
        try web.expect(route, "{\"model\":\"glm\"," ++ body, .ok, &.{"\"model\":\"glm\""});
    }
    try testing.expectEqual(4, bench.totals(Bench.nemo_id).outcomes.get(.rejected));
    try testing.expectEqual(0, bench.moving[Bench.nemo_id].placed);
}

/// A client that has left, or will.
const Leaver = struct {
    gone: std.atomic.Value(bool) = .init(false),

    fn cancel(self: *Leaver) serve.Reply.Cancel {
        return .{ .ctx = self, .gone = ask };
    }

    fn ask(ctx: *anyopaque) bool {
        const self: *Leaver = @ptrCast(@alignCast(ctx));
        return self.gone.load(.acquire);
    }
};

/// Starts a prompt on a thread of its own.
const Starter = struct {
    session: *Session,
    result: ?anyerror = null,
    thread: std.Thread = undefined,

    fn begin(self: *Starter) !void {
        self.thread = try .spawn(.{}, drive, .{self});
        var slots: [2]serve.metrics.Slot = undefined;
        while (self.session.engine.sample(&slots).waiting == 0) try std.Thread.yield();
    }

    fn drive(self: *Starter) void {
        if (say(self.session, "abc", 2)) |_| {} else |err| self.result = err;
    }
};

test "a client that leaves while it waits causes no swap" {
    var bench: Bench = undefined;
    try bench.init(0, .{ .queue = .{ .max_wait_ns = hour } });
    defer bench.deinit();
    try bench.manage();
    const running: helper.Running = try .start(&bench.fleet);
    defer running.end();
    const glm = try bench.open(Bench.glm_id);
    const nemo = try bench.open(Bench.nemo_id);
    defer nemo.engine.close(nemo);

    _ = try glm.start("abc", .{});
    var leaver: Leaver = .{};
    nemo.cancel = leaver.cancel();
    var starter: Starter = .{ .session = nemo };
    try starter.begin();
    leaver.gone.store(true, .release);
    starter.thread.join();
    try testing.expectEqual(error.Abandoned, starter.result.?);
    // The holder ends its reply and keeps the device.
    glm.engine.close(glm);
    try testing.expectEqual(0, bench.moving[Bench.glm_id].removed);
    try testing.expectEqual(0, bench.moving[Bench.nemo_id].placed);
}

test "a model that cannot move runs on the CPU and the others go on" {
    for ([_]bool{ true, false }) |place| {
        var bench: Bench = undefined;
        try bench.init(0, .{ .queue = .{ .max_wait_ns = hour } });
        defer bench.deinit();
        try bench.manage();
        const running: helper.Running = try .start(&bench.fleet);
        defer running.end();
        if (place) bench.moving[Bench.nemo_id].fail_place = true else bench.moving[Bench.glm_id].fail_remove = true;
        for (0..2) |_| for (names) |name| gpa.free(try helper.replyOf(&bench.fleet, name, "abc", 3));
        try testing.expectEqual(.cpu, bench.moving[Bench.nemo_id].status.placement());
        // A device that kept the memory of the first model stays on its books.
        try testing.expectEqual(@as(augur.engine.Placement, if (place) .gpu else .cpu), bench.moving[Bench.glm_id].status.placement());
        try testing.expectEqual(800, bench.moving[Bench.glm_id].status.bytes.load(.monotonic));
        try testing.expectEqual(4, bench.moving[Bench.glm_id].status.device());
    }
}

test "a stop answers the requests that wait for the device" {
    var bench: Bench = undefined;
    try bench.init(0, .{ .queue = .{ .max_wait_ns = hour } });
    defer bench.deinit();
    try bench.manage();
    const running: helper.Running = try .start(&bench.fleet);
    const glm = try bench.open(Bench.glm_id);
    const nemo = try bench.open(Bench.nemo_id);
    _ = try glm.start("abc", .{});
    var starter: Starter = .{ .session = nemo };
    try starter.begin();
    bench.fleet.stop(hour);
    starter.thread.join();
    try testing.expectEqual(error.Stopped, starter.result.?);
    // The reply that runs still has its time.
    _ = try glm.next();
    glm.engine.close(glm);
    nemo.engine.close(nemo);
    running.end();
}
