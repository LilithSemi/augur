const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const chat = @import("augur-chat");
const plan = @import("plan.zig");
const Fleet = @import("Fleet.zig").Fleet;
const Defaults = @import("Fleet.zig").Defaults;
const Session = @import("Engine.zig").Session;

const api = augur.engine;
const support = augur.test_support;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;

pub const greedy: Defaults = .{ .sampling = .{ .temperature = 0 }, .warmup = false };

/// A text side for models with a vocabulary of a few ids. A byte becomes an id from 1 to 8, an
/// id becomes its number, and a conversation renders as its messages in a row.
pub const Digits = struct {
    fn tokenize(_: *anyopaque, a: std.mem.Allocator, text: []const u8) api.TextError![]u32 {
        const ids = try a.alloc(u32, text.len);
        for (ids, text) |*id, c| id.* = 1 + c % 8;
        return ids;
    }
    fn prompt(_: *anyopaque, _: std.mem.Allocator, _: api.Prompt) api.TextError![]u32 {
        return error.Unsupported;
    }
    fn decode(_: *anyopaque, id: u32, _: bool, out: *std.ArrayList(u8), a: std.mem.Allocator) api.TextError!void {
        try out.print(a, "{d} ", .{id});
    }
    fn stop(_: *anyopaque, _: u32) bool {
        return false;
    }
    fn render(_: *anyopaque, a: std.mem.Allocator, conversation: chat.Conversation, _: bool) api.TextError![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (conversation.messages) |message| try out.appendSlice(a, message.content);
        return out.toOwnedSlice(a);
    }
    const vtable: api.Text.VTable = .{ .tokenize = tokenize, .prompt = prompt, .decode_token = decode, .is_stop = stop, .render = render };
    var nothing: u8 = 0;
    pub const side: api.Text = .{ .ptr = &nothing, .vtable = &vtable, .reasoning_opens = false, .features = .{ .tools = false, .reasoning = false } };
};

/// A tiny GLM and a tiny Nemo on one pool.
const Duo = struct {
    host: support.Scope,
    pool: *augur.pool.Pool,
    fixture: support.Fixture,
    tiny: *support.NemoTiny,
    glm: augur.engine_glm.Glm,
    nemo: augur.engine_nemo.Nemo,

    fn init(self: *Duo) !void {
        self.host = try .init(gpa);
        errdefer self.host.deinit();
        self.pool = try .init(gpa, 2);
        errdefer self.pool.deinit(gpa);
        self.fixture = try .load(gpa);
        errdefer self.fixture.deinit(gpa);
        self.tiny = try .create(gpa, 0x5eed);
        const exec: augur.Context = .{ .compute = &self.host.engine, .pool = self.pool, .ways = 3 };
        self.glm = .init(gpa, exec, self.fixture.shape(), self.fixture.weights(), 0, 4);
        self.nemo = .init(.{ .pool = self.pool, .ways = 3 }, &self.tiny.model, self.tiny.config, null, 1, 0);
        self.nemo.experts = self.tiny.float_experts.provider();
    }

    fn deinit(self: *Duo) void {
        self.glm.deinit();
        self.tiny.destroy(gpa);
        self.fixture.deinit(gpa);
        self.pool.deinit(gpa);
        self.host.deinit();
    }

    fn addGlm(self: *Duo, fleet: *Fleet) !void {
        _ = try fleet.adopt(.bare, self.glm.interface(), Digits.side, .{ .name = "glm", .window = 64, .slots = 2, .defaults = greedy });
    }

    fn addNemo(self: *Duo, fleet: *Fleet) !void {
        _ = try fleet.adopt(.bare, self.nemo.interface(), Digits.side, .{ .name = "nemo", .window = 48, .slots = 2, .defaults = greedy });
    }
};

/// Runs the fleet on a thread of its own. These models live on the host, which any thread may
/// use.
pub const Running = struct {
    fleet: *Fleet,
    thread: std.Thread,

    pub fn start(fleet: *Fleet) !Running {
        return .{ .fleet = fleet, .thread = try .spawn(.{}, Fleet.run, .{fleet}) };
    }

    pub fn end(self: Running) void {
        self.fleet.stop(0);
        self.thread.join();
    }
};

pub fn replyOf(fleet: *Fleet, name: []const u8, prompt: []const u8, tokens: u32) ![]u8 {
    const engine = &fleet.find(name).?.engine;
    const session = try engine.open();
    defer engine.close(session);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    _ = try session.start(prompt, .{ .max_tokens = tokens });
    while (try session.next()) |piece| try out.appendSlice(gpa, piece);
    return out.toOwnedSlice(gpa);
}

test "a fleet finds a model by name and has a default" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();

    try duo.addGlm(&fleet);
    try testing.expectEqualStrings("glm", fleet.find("anything").?.name);

    try duo.addNemo(&fleet);
    try testing.expectEqualStrings("glm", fleet.find("glm").?.name);
    try testing.expectEqualStrings("nemo", fleet.find("nemo").?.name);
    try testing.expectEqual(null, fleet.find("anything"));
    try testing.expectEqualStrings("glm", fleet.find("").?.name);
    try fleet.setDefault("nemo");
    try testing.expectEqualStrings("nemo", fleet.find("").?.name);
    try testing.expectError(error.UnknownModel, fleet.setDefault("other"));
}

test "two models answer at the same time as each one does alone" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    const names = [_][]const u8{ "glm", "nemo" };
    const prompts = [_][]const u8{ "a longer prompt of several chunks", "abc" };

    var alone: [2][2][]u8 = undefined;
    for (names, &alone, 0..) |name, *texts, i| {
        var fleet: Fleet = .init(gpa, io, null);
        defer fleet.deinit();
        if (i == 0) try duo.addGlm(&fleet) else try duo.addNemo(&fleet);
        const running: Running = try .start(&fleet);
        defer running.end();
        for (prompts, texts) |prompt, *text| text.* = try replyOf(&fleet, name, prompt, 12);
    }
    defer for (alone) |texts| for (texts) |text| gpa.free(text);

    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    try duo.addGlm(&fleet);
    try duo.addNemo(&fleet);
    const running: Running = try .start(&fleet);
    defer running.end();

    const Client = struct {
        fleet: *Fleet,
        name: []const u8,
        prompt: []const u8,
        want: []const u8,
        failure: ?anyerror = null,

        fn drive(self: *@This()) void {
            for (0..6) |_| self.once() catch |err| {
                self.failure = err;
            };
        }

        fn once(self: *@This()) !void {
            const got = try replyOf(self.fleet, self.name, self.prompt, 12);
            defer gpa.free(got);
            try testing.expectEqualStrings(self.want, got);
        }
    };
    var clients: [4]Client = undefined;
    var threads: [4]std.Thread = undefined;
    for (&clients, &threads, 0..) |*client, *thread, i| {
        client.* = .{ .fleet = &fleet, .name = names[i / 2], .prompt = prompts[i % 2], .want = alone[i / 2][i % 2] };
        thread.* = try .spawn(.{}, Client.drive, .{client});
    }
    for (threads) |thread| thread.join();
    for (clients) |client| if (client.failure) |err| return err;
    for (fleet.members.items) |member| {
        var slots: [2]serve.metrics.Slot = undefined;
        try testing.expectEqual(2 * 6 * 12, member.engine.sample(&slots).totals.output);
    }
}

test "a reply that runs when the fleet stops fails and frees its slot" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    try duo.addGlm(&fleet);
    try duo.addNemo(&fleet);
    const running: Running = try .start(&fleet);

    var sessions: [2]*Session = undefined;
    for (&sessions, fleet.members.items) |*session, member| {
        session.* = try member.engine.open();
        _ = try session.*.start("abc", .{});
        _ = try session.*.next();
    }
    running.end();
    for (sessions, fleet.members.items) |session, member| {
        try testing.expectError(error.Stopped, session.next());
        try testing.expectError(error.Stopped, session.start("abc", .{}));
        for (member.engine.slots) |slot| try testing.expect(!slot.busy);
        member.engine.close(session);
    }
}

test "a model whose router gives no numbers fails the reply and nothing else" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    try duo.addGlm(&fleet);
    try duo.addNemo(&fleet);
    const running: Running = try .start(&fleet);
    defer running.end();

    const biases = duo.tiny.model.moe[0].router_biases;
    const kept = try gpa.dupe(f32, biases);
    defer gpa.free(kept);
    @memset(@constCast(biases), std.math.nan(f32));
    try testing.expectError(error.ComputeFailed, replyOf(&fleet, "nemo", "abc", 3));
    gpa.free(try replyOf(&fleet, "glm", "abc", 3));
    @memcpy(@constCast(biases), kept);
    gpa.free(try replyOf(&fleet, "nemo", "abc", 3));
}

/// A server on a free port, and a client that keeps its connection.
pub const Web = struct {
    fleet: *Fleet,
    running: Running,
    listening: std.Io.Future(@typeInfo(@TypeOf(serve.http.listen)).@"fn".return_type.?),
    port: u16,
    client: std.http.Client,

    const Door = struct {
        open: std.Io.Event = .unset,
        port: u16 = 0,

        fn call(ctx: *anyopaque, event: serve.Event) void {
            const self: *Door = @ptrCast(@alignCast(ctx));
            if (event != .listening) return;
            self.port = event.listening.port;
            self.open.set(io);
        }
    };

    pub fn start(self: *Web, fleet: *Fleet) !void {
        const door = try gpa.create(Door);
        errdefer gpa.destroy(door);
        door.* = .{};
        self.fleet = fleet;
        self.running = try .start(fleet);
        errdefer self.running.end();
        self.listening = try io.concurrent(serve.http.listen, .{ gpa, io, fleet.service(), .{ .port = 0, .workers = 3 }, .{ .ctx = door, .call = Door.call } });
        try door.open.wait(io);
        self.port = door.port;
        gpa.destroy(door);
        self.client = .{ .allocator = gpa, .io = io };
    }

    pub fn end(self: *Web) void {
        // The client still holds its connection here, as clients do.
        self.running.end();
        self.listening.cancel(io) catch {};
        self.client.deinit();
    }

    /// `retry_after` says whether that header came.
    const Answer = struct { status: std.http.Status, body: []u8, retry_after: bool };

    pub fn ask(self: *Web, route: []const u8, payload: ?[]const u8) !Answer {
        return fetch(&self.client, self.port, route, payload);
    }

    fn fetch(client: *std.http.Client, port: u16, route: []const u8, payload: ?[]const u8) !Answer {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        const url = try gpa.print("http://127.0.0.1:{d}{s}", .{ port, route });
        defer gpa.free(url);
        var request = try client.request(if (payload == null) .GET else .POST, try .parse(url), .{});
        defer request.deinit();
        if (payload) |text| {
            request.transfer_encoding = .{ .content_length = text.len };
            var body = try request.sendBodyUnflushed(&.{});
            try body.writer.writeAll(text);
            try body.end();
            try request.connection.?.flush();
        } else try request.sendBodiless();
        var response = try request.receiveHead(&.{});
        const status = response.head.status;
        var retry = false;
        var headers = response.head.iterateHeaders();
        while (headers.next()) |header| retry = retry or std.ascii.eqlIgnoreCase(header.name, "retry-after");
        var buffer: [64]u8 = undefined;
        _ = try response.reader(&buffer).streamRemaining(&out.writer);
        return .{ .status = status, .body = try out.toOwnedSlice(), .retry_after = retry };
    }

    pub fn expect(self: *Web, route: []const u8, payload: ?[]const u8, status: std.http.Status, parts: []const []const u8) !void {
        const answer = try self.ask(route, payload);
        defer gpa.free(answer.body);
        try testing.expectEqual(status, answer.status);
        for (parts) |part| {
            if (std.mem.indexOf(u8, answer.body, part) != null) continue;
            std.debug.print("missing {s}\nin {s}\n", .{ part, answer.body });
            return error.TestExpectedEqual;
        }
    }
};

const chat_route = "/v1/chat/completions";
const messages_route = "/v1/messages";

test "requests reach the model they name in both dialects" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    try duo.addGlm(&fleet);
    try duo.addNemo(&fleet);
    try fleet.setDefault("nemo");
    var web: Web = undefined;
    try web.start(&fleet);
    defer web.end();

    // The client keeps one connection, so these also change the model on it.
    const body = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"max_tokens\":3}";
    try web.expect(chat_route, "{\"model\":\"glm\"," ++ body, .ok, &.{ "\"model\":\"glm\"", "\"completion_tokens\":3" });
    try web.expect(chat_route, "{\"model\":\"nemo\"," ++ body, .ok, &.{"\"model\":\"nemo\""});
    try web.expect(chat_route, "{" ++ body, .ok, &.{"\"model\":\"nemo\""});
    try web.expect(messages_route, "{\"model\":\"glm\"," ++ body, .ok, &.{ "\"model\":\"glm\"", "\"output_tokens\":3" });
    for ([_][]const u8{ chat_route, messages_route, "/v1/messages/count_tokens" }) |route| {
        try web.expect(route, "{\"model\":\"gpt\"," ++ body, .not_found, &.{ "\"type\":\"model_not_found\"", "'gpt'" });
    }
    try web.expect("/v1/messages/count_tokens", "{\"model\":\"glm\"," ++ body, .ok, &.{"\"input_tokens\":3"});
    try web.expect(chat_route, "{", .bad_request, &.{"invalid_request_error"});

    // A client that stays on a model finds its last prompt there.
    const longer = "\"messages\":[{\"role\":\"user\",\"content\":\"abcdef\"}],\"max_tokens\":1}";
    try web.expect(chat_route, "{\"model\":\"glm\"," ++ longer, .ok, &.{"\"cached_tokens\":3"});

    try web.expect("/v1/models", null, .ok, &.{ "\"id\":\"glm\"", "\"id\":\"nemo\"" });
    try web.expect("/metrics", null, .ok, &.{
        "augur_model_loaded{model=\"glm\",placement=\"cpu\"} 1\n",
        "augur_model_loaded{model=\"nemo\",placement=\"cpu\"} 1\n",
        "augur_output_tokens_total{model=\"glm\"} 7\naugur_output_tokens_total{model=\"nemo\"} 6\n",
        "augur_requests_total{model=\"nemo\",outcome=\"rejected\"} 1\n",
    });
    try web.expect("/metrics.json", null, .ok, &.{ "{\"models\":[{\"model\":\"glm\"", "{\"model\":\"nemo\"" });
}

test "one model answers for every name and its metrics are a list of one" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    try duo.addNemo(&fleet);
    var web: Web = undefined;
    try web.start(&fleet);
    defer web.end();
    try web.expect(chat_route, "{\"model\":\"gpt\",\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}],\"max_tokens\":3}", .ok, &.{"\"model\":\"nemo\""});
    try web.expect("/metrics.json", null, .ok, &.{"{\"models\":[{\"model\":\"nemo\",\"window\":48"});
}

test "a server closes while a stream runs" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    // Room for far more tokens than the test waits for.
    _ = try fleet.adopt(.bare, duo.nemo.interface(), Digits.side, .{ .name = "nemo", .window = 4096, .defaults = greedy });
    var web: Web = undefined;
    try web.start(&fleet);

    const Reader = struct {
        fn drain(w: *Web) void {
            const answer = w.ask(chat_route, "{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]}") catch return;
            gpa.free(answer.body);
        }
    };
    const reader = try std.Thread.spawn(.{}, Reader.drain, .{&web});
    var slots: [1]serve.metrics.Slot = undefined;
    while (fleet.members.items[0].engine.sample(&slots).totals.output < 3) try std.Thread.yield();
    fleet.stop(0);
    reader.join();
    web.end();
    try testing.expectEqual(1, fleet.members.items[0].engine.sample(&slots).totals.outcomes.get(.failed));
}

/// Asks for a reply on a thread of its own, and waits until it has begun.
const Asker = struct {
    web: *Web,
    route: []const u8,
    payload: []const u8,
    answer: ?Web.Answer = null,
    failure: ?anyerror = null,
    thread: std.Thread = undefined,

    fn begin(self: *Asker, member: usize, tokens: u64) !void {
        self.thread = try .spawn(.{}, drive, .{self});
        const engine = &self.web.fleet.members.items[member].engine;
        var slots: [2]serve.metrics.Slot = undefined;
        while (engine.sample(&slots).totals.output < tokens) try std.Thread.yield();
    }

    fn drive(self: *Asker) void {
        // A connection of its own, because the client of the test has other uses for its one.
        var client: std.http.Client = .{ .allocator = gpa, .io = io };
        defer client.deinit();
        self.answer = Web.fetch(&client, self.web.port, self.route, self.payload) catch |err| {
            self.failure = err;
            return;
        };
    }

    pub fn end(self: *Asker) !Web.Answer {
        self.thread.join();
        if (self.failure) |err| return err;
        return self.answer.?;
    }
};

const say_abc = "\"messages\":[{\"role\":\"user\",\"content\":\"abc\"}]";

/// A fleet with a window that no reply of a test fills.
const Endless = struct {
    duo: Duo,
    fleet: Fleet,
    web: Web,

    fn init(self: *Endless) !void {
        try self.duo.init();
        self.fleet = .init(gpa, io, null);
        _ = try self.fleet.adopt(.bare, self.duo.nemo.interface(), Digits.side, .{ .name = "nemo", .window = 16384, .defaults = greedy });
        try self.web.start(&self.fleet);
    }

    fn deinit(self: *Endless) void {
        self.web.end();
        self.fleet.deinit();
        self.duo.deinit();
    }
};

test "replies cut off by a stop say so in the way of their dialect" {
    const cases = [_]struct { route: []const u8, stream: bool, status: std.http.Status, ending: []const u8 }{
        .{ .route = chat_route, .stream = true, .status = .ok, .ending = "data: {\"error\":{\"message\":\"the server is stopping\",\"type\":\"server_error\"}}\n\n" },
        .{ .route = messages_route, .stream = true, .status = .ok, .ending = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"the server is stopping\"}}\n\n" },
        .{ .route = chat_route, .stream = false, .status = .service_unavailable, .ending = "\"type\":\"server_error\"}}" },
        .{ .route = messages_route, .stream = false, .status = .service_unavailable, .ending = "\"message\":\"the server is stopping\"}}" },
    };
    for (cases) |case| {
        var endless: Endless = undefined;
        try endless.init();
        defer endless.deinit();
        const payload = if (case.stream) "{\"stream\":true,\"max_tokens\":16000," ++ say_abc ++ "}" else "{\"max_tokens\":16000," ++ say_abc ++ "}";
        var asker: Asker = .{ .web = &endless.web, .route = case.route, .payload = payload };
        try asker.begin(0, 3);
        endless.fleet.stop(1);
        const answer = try asker.end();
        defer gpa.free(answer.body);
        try testing.expectEqual(case.status, answer.status);
        try testing.expect(std.mem.endsWith(u8, answer.body, case.ending));
        try testing.expect(std.mem.indexOf(u8, answer.body, "[DONE]") == null);
        try testing.expectEqual(!case.stream, answer.retry_after);
    }
}

test "a stop with time finishes the reply that runs and refuses the next" {
    var endless: Endless = undefined;
    try endless.init();
    defer endless.deinit();
    var asker: Asker = .{ .web = &endless.web, .route = chat_route, .payload = "{\"stream\":true,\"max_tokens\":400," ++ say_abc ++ "}" };
    try asker.begin(0, 3);
    endless.fleet.stop(std.time.ns_per_hour);

    for ([_][]const u8{ chat_route, messages_route, "/v1/messages/count_tokens" }) |route| {
        const refused = try endless.web.ask(route, "{\"max_tokens\":3," ++ say_abc ++ "}");
        defer gpa.free(refused.body);
        try testing.expectEqual(.service_unavailable, refused.status);
        try testing.expect(refused.retry_after);
        try testing.expect(std.mem.indexOf(u8, refused.body, "the server is stopping") != null);
    }
    const health = try endless.web.ask("/health", null);
    defer gpa.free(health.body);
    try testing.expectEqual(.service_unavailable, health.status);

    const answer = try asker.end();
    defer gpa.free(answer.body);
    try testing.expect(std.mem.endsWith(u8, answer.body, "data: [DONE]\n\n"));
    // The fleet ends by itself, long before the time is up.
    endless.web.running.thread.join();
    endless.web.running.thread = try .spawn(.{}, Fleet.run, .{&endless.fleet});
    var slots: [1]serve.metrics.Slot = undefined;
    try testing.expectEqual(400, endless.fleet.members.items[0].engine.sample(&slots).totals.output);
}

test "a fleet opens both kinds of checkpoint and closes them after a failure" {
    var glm_tmp = testing.tmpDir(.{});
    defer glm_tmp.cleanup();
    var nemo_tmp = testing.tmpDir(.{});
    defer nemo_tmp.cleanup();
    const glm_path = try support.glm_file.write(&glm_tmp, null, true);
    defer gpa.free(glm_path);
    const nemo_path = try support.nemo_dir.write(&nemo_tmp, null);
    defer gpa.free(nemo_path);
    try support.nemo_dir.writeTekken(&nemo_tmp);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const config: serve.config.Config = .{ .models = &.{
        .{ .name = "nemo", .path = nemo_path, .options = .{ .dense_quant = .q8, .expert_math = .integer } },
        .{ .name = "glm", .path = glm_path, .context = 16 },
    } };
    const specs = (try plan.resolve(gpa, arena.allocator(), io, &config, .{})).ready.specs;
    try testing.expect(specs[0].loader == .nemo and specs[1].loader == .glm);

    var workers: augur.Workers = try .init(gpa, io, .{ .threads = 3 });
    defer workers.deinit() catch unreachable;
    const cold: Defaults = .{ .warmup = false };
    {
        var fleet: Fleet = .init(gpa, io, null);
        defer fleet.deinit();
        for (specs) |*spec| _ = fleet.open(&workers, spec, cold, null) catch |err| switch (err) {
            error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
            else => return err,
        };
        const service = fleet.service();
        try testing.expectEqual(2, service.count());
        try testing.expectEqual(16384, service.model(0).window);
        try testing.expectEqual(16, service.model(1).window);
        var slots: [2]serve.metrics.Slot = undefined;
        try testing.expectEqual(.cpu, service.sample(0, &slots).placement);
        try testing.expectEqual(null, service.sample(1, &slots).device);
    }
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    _ = try fleet.open(&workers, &specs[0], cold, null);
    var broken = specs[1];
    broken.path = "no-such.gguf";
    try testing.expectError(error.FileNotFound, fleet.open(&workers, &broken, cold, null));
    try testing.expectEqual(1, fleet.members.items.len);
}

test "server engine resets a request seed across replies and concurrent slots" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    try duo.addGlm(&fleet);
    const running = try Running.start(&fleet);
    defer running.end();
    const engine = &fleet.find("glm").?.engine;
    const first = try engine.open();
    defer engine.close(first);
    const other = try engine.open();
    defer engine.close(other);

    const Client = struct {
        session: *Session,
        seed: ?u64,
        output: std.ArrayList(u8) = .empty,
        failure: ?anyerror = null,

        fn run(self: *@This()) void {
            self.answer() catch |err| {
                self.failure = err;
            };
        }

        fn answer(self: *@This()) !void {
            self.output.clearRetainingCapacity();
            _ = try self.session.start("abc", .{ .temperature = 1.5, .seed = self.seed, .max_tokens = 16 });
            defer self.session.backend().finished(.length);
            while (try self.session.next()) |piece| try self.output.appendSlice(gpa, piece);
        }
    };
    var a = Client{ .session = first, .seed = 42 };
    defer a.output.deinit(gpa);
    var b = Client{ .session = other, .seed = 42 };
    defer b.output.deinit(gpa);
    try a.answer();
    const saved = try gpa.dupe(u8, a.output.items);
    defer gpa.free(saved);
    a.seed = null;
    try a.answer();
    try testing.expect(!std.mem.eql(u8, saved, a.output.items));
    a.seed = 42;
    const thread = try std.Thread.spawn(.{}, Client.run, .{&b});
    a.run();
    thread.join();
    if (a.failure) |err| return err;
    if (b.failure) |err| return err;
    try testing.expectEqualStrings(saved, a.output.items);
    try testing.expectEqualStrings(saved, b.output.items);
    try a.answer();
    try testing.expectEqualStrings(saved, a.output.items);
}

test "server engine rebuilds its wave after moving a model and resets thought state" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    const Markers = struct {
        fn tokenize(ptr: *anyopaque, a: std.mem.Allocator, text: []const u8) api.TextError![]u32 {
            if (std.mem.eql(u8, text, "[THINK]")) return a.dupe(u32, &.{1});
            if (std.mem.eql(u8, text, "[/THINK]")) return a.dupe(u32, &.{2});
            return Digits.tokenize(ptr, a, text);
        }
    };
    var table = Digits.vtable;
    table.tokenize = Markers.tokenize;
    var text = Digits.side;
    text.dialect = .mistral;
    text.vtable = &table;
    const member = try fleet.adopt(.bare, duo.nemo.interface(), text, .{ .name = "nano", .window = 32, .slots = 4, .defaults = .{ .max_thinking_tokens = 0, .warmup = false } });
    const engine = &member.engine;
    var placement = duo.nemo;
    var device: augur.engine_nemo.resident.Model = undefined;
    device.count = 4;
    engine.nemo = &placement;
    engine.dropStates();
    placement.device_model = &device;
    try engine.makeStates();
    try testing.expect(engine.eng.info.capabilities.batch);
    try testing.expectEqual(4, engine.eng.info.chunk_width);
    try testing.expect(engine.wave.len >= 4);
    engine.dropStates();
    placement.device_model = null;
    try engine.makeStates();
    try testing.expect(!engine.eng.info.capabilities.batch);
    try testing.expectEqual(0, engine.eng.info.chunk_width);

    const running = try Running.start(&fleet);
    defer running.end();
    const session = try engine.open();
    defer engine.close(session);
    _ = try session.start("[THINK]", .{ .max_tokens = 1 });
    try testing.expectEqualStrings("2 ", (try session.next()).?);
    try testing.expectEqual(0, session.chooser.thought.forced_index.?);
    session.backend().finished(.length);
    _ = try session.start("[THINK]", .{ .max_tokens = 1, .max_thinking_tokens = 3 });
    _ = try session.next();
    try testing.expectEqual(null, session.chooser.thought.forced_index);
    session.backend().finished(.length);
}

test "two chats of a model with a drafting layer draft in the same pass and reply as without drafts" {
    const Rig = augur.qwen.test_rig.Rig;
    const prompts = [_][]const u8{ "a longer prompt", "abc" };
    const window = 32;

    var plain: Rig = undefined;
    try plain.initWith(0, 2, 9, 0);
    defer plain.deinit();
    var alone: [2][]u8 = undefined;
    {
        var fleet: Fleet = .init(gpa, io, null);
        defer fleet.deinit();
        _ = try fleet.adopt(.bare, plain.qwen.interface(), Digits.side, .{ .name = "qwen", .window = window, .slots = 2, .defaults = greedy });
        const running: Running = try .start(&fleet);
        defer running.end();
        for (prompts, &alone) |prompt, *text| text.* = try replyOf(&fleet, "qwen", prompt, 12);
    }
    defer for (alone) |text| gpa.free(text);

    var drafting: Rig = undefined;
    try drafting.initWith(2, 2, 9, 3);
    defer drafting.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    _ = try fleet.adopt(.bare, drafting.qwen.interface(), Digits.side, .{ .name = "qwen", .window = window, .slots = 2, .defaults = greedy });
    const running: Running = try .start(&fleet);
    defer running.end();

    const Client = struct {
        fleet: *Fleet,
        prompt: []const u8,
        want: []const u8,
        failure: ?anyerror = null,

        fn drive(self: *@This()) void {
            for (0..6) |_| self.once() catch |err| {
                self.failure = err;
            };
        }

        fn once(self: *@This()) !void {
            const got = try replyOf(self.fleet, "qwen", self.prompt, 12);
            defer gpa.free(got);
            try testing.expectEqualStrings(self.want, got);
        }
    };
    // On a busy machine the two chats can miss each other, so they get more rounds.
    for (0..50) |_| {
        var clients: [2]Client = undefined;
        var threads: [2]std.Thread = undefined;
        for (&clients, &threads, 0..) |*client, *thread, i| {
            client.* = .{ .fleet = &fleet, .prompt = prompts[i], .want = alone[i] };
            thread.* = try .spawn(.{}, Client.drive, .{client});
        }
        for (threads) |thread| thread.join();
        for (clients) |client| if (client.failure) |err| return err;
        if (drafting.qwen.shared_passes > 0) break;
    } else return error.NoSharedPass;
}

/// Stands in for the cards under a `Clock`.
const FakeCards = struct {
    level: std.atomic.Value(u8) = .init(0),
    calls: std.atomic.Value(usize) = .init(0),

    fn set(ctx: *anyopaque, level: augur.tensix.Clock.Level) anyerror!void {
        const self: *FakeCards = @ptrCast(@alignCast(ctx));
        _ = self.calls.fetchAdd(1, .monotonic);
        self.level.store(@backingInt(level), .release);
    }

    fn isFull(self: *const FakeCards) bool {
        return self.level.load(.acquire) == @backingInt(augur.tensix.Clock.Level.full);
    }
};

test "a server raises the clock before the first pass of a reply and lowers it when idle" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var cards: FakeCards = .{};
    var clock: augur.tensix.Clock = .{ .mode = .auto, .quiet_ns = 100 * std.time.ns_per_ms, .ctx = &cards, .set = FakeCards.set };
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    _ = try fleet.adopt(.bare, duo.nemo.interface(), Digits.side, .{ .name = "nemo", .window = 48, .slots = 2, .defaults = greedy, .clock = &clock });
    fleet.lower_clock = true;
    const running: Running = try .start(&fleet);
    defer running.end();
    try testing.expect(!cards.isFull());

    for (0..2) |round| {
        const text = try replyOf(&fleet, "nemo", "abc", 4);
        gpa.free(text);
        try testing.expect(cards.isFull());
        try testing.expectEqual(2 * round + 1, cards.calls.load(.monotonic));
        // The dispatch thread gives the clock back on its own, without a request.
        var waited: usize = 0;
        while (cards.isFull() and waited < 500) : (waited += 1) std.Io.sleep(io, .fromMilliseconds(10), .awake) catch {};
        try testing.expect(!cards.isFull());
        try testing.expectEqual(2 * round + 2, cards.calls.load(.monotonic));
    }
}

test "a fleet that does not lower the clock keeps it full" {
    var duo: Duo = undefined;
    try duo.init();
    defer duo.deinit();
    var cards: FakeCards = .{};
    var clock: augur.tensix.Clock = .{ .mode = .auto, .quiet_ns = 1, .ctx = &cards, .set = FakeCards.set };
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    _ = try fleet.adopt(.bare, duo.nemo.interface(), Digits.side, .{ .name = "nemo", .window = 48, .slots = 2, .defaults = greedy, .clock = &clock });
    const running: Running = try .start(&fleet);
    defer running.end();
    const text = try replyOf(&fleet, "nemo", "abc", 4);
    gpa.free(text);
    std.Io.sleep(io, .fromMilliseconds(300), .awake) catch {};
    try testing.expect(cards.isFull());
    try testing.expectEqual(1, cards.calls.load(.monotonic));
}

/// As `Digits`, but the token 3 ends a turn.
const Ending = struct {
    fn stop(_: *anyopaque, id: u32) bool {
        return id == 3;
    }
    const vtable: api.Text.VTable = .{ .tokenize = Digits.tokenize, .prompt = Digits.prompt, .decode_token = Digits.decode, .is_stop = stop, .render = Digits.render };
    const side: api.Text = .{ .ptr = &Digits.nothing, .vtable = &vtable, .reasoning_opens = false, .features = .{ .tools = false, .reasoning = false } };
};

const Options = serve.options.Options;

const wishes = [_]Options{
    .{ .max_tokens = 12, .seed = 7, .temperature = 0.6, .top_k = 3, .top_p = 0.95 },
    .{ .max_tokens = 12, .seed = 11, .temperature = 1, .top_k = 0, .top_p = 1, .min_p = 0 },
    .{ .max_tokens = 9, .seed = 5, .temperature = 1.4, .top_k = 0, .top_p = 1, .min_p = 0.05 },
    .{ .max_tokens = 12, .temperature = 0 },
};

/// The pieces of one reply, each on its own line.
fn piecesOf(engine: *@import("Engine.zig").Engine, prompt: []const u8, options: Options) ![]u8 {
    const session = try engine.open();
    defer engine.close(session);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    _ = try session.start(prompt, options);
    while (try session.next()) |piece| try out.print(gpa, "{s}\n", .{piece});
    try out.print(gpa, "{t}", .{session.ending});
    return out.toOwnedSlice(gpa);
}

test "replies of every temperature share drafting passes and read as without drafts" {
    const Rig = augur.qwen.test_rig.Rig;
    const window = 32;
    for ([_]api.Text{ Digits.side, Digits.side, Ending.side }, [_]bool{ false, true, false }) |side, adaptive| {
        var want: [wishes.len][]u8 = undefined;
        {
            var plain: Rig = undefined;
            try plain.initWith(0, 2, 9, 0);
            defer plain.deinit();
            var fleet: Fleet = .init(gpa, io, null);
            defer fleet.deinit();
            _ = try fleet.adopt(.bare, plain.qwen.interface(), side, .{ .name = "qwen", .window = window, .slots = 2, .defaults = greedy });
            const running: Running = try .start(&fleet);
            defer running.end();
            for (wishes, &want) |wish, *text| text.* = try piecesOf(&fleet.find("qwen").?.engine, "abc", wish);
        }
        defer for (want) |text| gpa.free(text);

        var drafting: Rig = undefined;
        try drafting.initWith(2, 2, 9, 3);
        defer drafting.deinit();
        drafting.drafter.?.adaptive = adaptive;
        var fleet: Fleet = .init(gpa, io, null);
        defer fleet.deinit();
        _ = try fleet.adopt(.bare, drafting.qwen.interface(), side, .{ .name = "qwen", .window = window, .slots = 2, .defaults = greedy });
        const running: Running = try .start(&fleet);
        defer running.end();
        const engine = &fleet.find("qwen").?.engine;

        const Client = struct {
            engine: @TypeOf(engine),
            first: usize,
            want: []const []u8,
            failure: ?anyerror = null,

            fn drive(self: *@This()) void {
                for (0..wishes.len) |i| self.once((self.first + i) % wishes.len) catch |err| {
                    self.failure = err;
                };
            }

            fn once(self: *@This(), i: usize) !void {
                const got = try piecesOf(self.engine, "abc", wishes[i]);
                defer gpa.free(got);
                try testing.expectEqualStrings(self.want[i], got);
            }
        };
        // On a busy machine the two chats can miss each other, so they get more rounds.
        for (0..50) |_| {
            var clients: [2]Client = undefined;
            var threads: [2]std.Thread = undefined;
            for (&clients, &threads, 0..) |*client, *thread, i| {
                client.* = .{ .engine = engine, .first = i, .want = &want };
                thread.* = try .spawn(.{}, Client.drive, .{client});
            }
            for (threads) |thread| thread.join();
            for (clients) |client| if (client.failure) |err| return err;
            if (drafting.qwen.shared_passes > 0) break;
        } else return error.NoSharedPass;
        var accepted: u64 = 0;
        for (engine.slots) |slot| {
            // The next prompt relies on the history, so it has to say what the state holds.
            try testing.expectEqual(slot.history.items.len, augur.qwen.engine.Engine.concrete(slot.state).pos);
            accepted += augur.qwen.engine.Engine.draftOf(slot.state).?.accepted;
        }
        // The times of this small model can say that drafts do not pay.
        try testing.expect(adaptive or accepted > 0);
    }
}

test "a client that leaves inside the accepted drafts does not disturb the next reply" {
    var rig: augur.qwen.test_rig.Rig = undefined;
    try rig.initWith(0, 1, 9, 3);
    defer rig.deinit();
    var fleet: Fleet = .init(gpa, io, null);
    defer fleet.deinit();
    _ = try fleet.adopt(.bare, rig.qwen.interface(), Digits.side, .{ .name = "qwen", .window = 32, .slots = 1, .defaults = greedy });
    const running: Running = try .start(&fleet);
    defer running.end();
    const engine = &fleet.find("qwen").?.engine;
    const want = try piecesOf(engine, "abc", wishes[1]);
    defer gpa.free(want);
    var inside: usize = 0;
    for (1..10) |count| {
        const session = try engine.open();
        defer engine.close(session);
        _ = try session.start("abc", wishes[1]);
        // A stop string ends a reply this way too.
        for (0..count) |_| _ = try session.next();
        inside += @intFromBool(session.queued < session.ask.accepted);
        session.backend().finished(.stop);
        try testing.expectEqual(engine.slots[0].history.items.len, augur.qwen.engine.Engine.concrete(engine.slots[0].state).pos);
        const got = try piecesOf(engine, "abc", wishes[1]);
        defer gpa.free(got);
        try testing.expectEqualStrings(want, got);
    }
    try testing.expect(inside > 0);
}
