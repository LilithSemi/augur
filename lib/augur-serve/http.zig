//! The HTTP shell: a listener, the routes both dialects need, and the response plumbing.
//!
//! A fixed set of workers each run their own accept loop on the one listening socket, so
//! several connections are served at once and a long reply does not shut the others out.
//! Each connection asks the `Service` for a reply channel to the model its request names. What
//! the engines behind it do about running them together is their business, not the shell's.

const std = @import("std");
const chat = @import("augur-chat");
const openai = @import("openai.zig");
const anthropic = @import("anthropic.zig");
const Reply = @import("Reply.zig");
const metrics = @import("metrics.zig");
const log_mod = @import("log.zig");

const Io = std.Io;
const Backend = Reply.Backend;
const Service = Reply.Service;
const Log = log_mod.Log;

pub const Error = error{OutOfMemory};

/// Caps the request body. A harness sends a large prompt, so this is generous, but it is not
/// unbounded: an open socket should not be able to exhaust memory.
const body_limit: Io.Limit = .limited(64 << 20);

pub const Options = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    /// Connections served at once. A connection holds a worker for as long as the client
    /// keeps it alive, so this is the number of clients that can talk to the server, not
    /// the number of replies it runs together.
    workers: usize = 8,
};

/// Answers requests until the task is canceled or the socket fails. Cancel it with the future
/// that `io.concurrent` gives, after the models have stopped. The requests that run then have a
/// moment to send what is left.
pub fn listen(
    gpa: std.mem.Allocator,
    io: Io,
    service: Service,
    options: Options,
    log: ?Log,
) !void {
    const address = try Io.net.IpAddress.parse(options.host, options.port);
    try requireFree(io, address);
    var server = try address.listen(io, .{ .reuse_address = true });
    defer server.deinit(io);

    const workers = @max(1, options.workers);
    var shell: Shell = .{ .gpa = gpa, .io = io, .service = service, .server = &server, .log = log, .alive = .init(workers) };
    if (log) |l| l.emit(.{ .listening = .{
        .service = service,
        .host = options.host,
        .port = server.socket.address.getPort(),
        .workers = workers,
    } });

    // `await` would cancel the workers before `stopping` is set.
    var group: Io.Group = .init;
    defer {
        shell.stopping.store(true, .release);
        shell.settle();
        group.cancel(io);
    }
    for (0..workers) |_| {
        try group.concurrent(io, Shell.worker, .{&shell});
    }
    try shell.ended.wait(io);
}

/// Refuses an address that a server already answers on. `reuse_address` lets a restart bind at once,
/// but it also lets two servers share a port, and the kernel then splits the requests between them.
fn requireFree(io: Io, address: Io.net.IpAddress) error{AddressInUse}!void {
    const stream = address.connect(io, .{ .mode = .stream }) catch return;
    stream.close(io);
    return error.AddressInUse;
}

test "an address with a server on it is refused" {
    const io = std.testing.io;
    var server = try (try Io.net.IpAddress.parse("127.0.0.1", 0)).listen(io, .{ .reuse_address = true });
    const taken = server.socket.address;
    try std.testing.expectError(error.AddressInUse, requireFree(io, taken));
    server.deinit(io);
    try requireFree(io, taken);
}

/// What the workers share.
const Shell = struct {
    gpa: std.mem.Allocator,
    io: Io,
    service: Service,
    server: *Io.net.Server,
    log: ?Log,
    /// Set before the workers are canceled. A connection can take the cancellation in the
    /// middle of a request, and the accept loop would not see it again.
    stopping: std.atomic.Value(bool) = .init(false),
    alive: std.atomic.Value(usize),
    mutex: Io.Mutex = .init,
    /// Requests that are not answered yet.
    busy: usize = 0,
    /// Signalled when none are left.
    quiet: Io.Condition = .init,
    /// Set by the last worker that ends, which happens when the socket fails.
    ended: Io.Event = .unset,

    /// One accept loop. Several run at once on the same socket, and the kernel hands each
    /// connection to whichever is waiting.
    fn worker(self: *Shell) !void {
        defer if (self.alive.fetchSub(1, .acq_rel) == 1) self.ended.set(self.io);
        while (!self.stopping.load(.acquire)) {
            const stream = self.server.accept(self.io) catch |err| switch (err) {
                error.ConnectionAborted, error.WouldBlock => continue,
                else => return,
            };
            self.connection(stream);
        }
    }

    fn connection(self: *Shell, stream: Io.net.Stream) void {
        defer stream.close(self.io);
        var channel: Channel = .{ .service = self.service };
        defer channel.close();
        self.serve(&channel, stream) catch {};
    }

    fn serve(self: *Shell, channel: *Channel, stream: Io.net.Stream) !void {
        var in_buffer: [16 << 10]u8 = undefined;
        var out_buffer: [16 << 10]u8 = undefined;
        var reader = stream.reader(self.io, &in_buffer);
        var writer = stream.writer(self.io, &out_buffer);
        var server: std.http.Server = .init(&reader.interface, &writer.interface);

        while (!self.stopping.load(.acquire)) {
            var request = server.receiveHead() catch return;
            self.count(1);
            defer self.count(-1);
            self.handle(channel, .{ .handle = stream.socket.handle }, &request) catch |err| {
                if (self.log) |l| l.emit(.{ .broken = err });
                return;
            };
            if (!request.head.keep_alive or self.service.stopping()) return;
        }
    }

    fn count(self: *Shell, change: isize) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.busy = @intCast(@as(isize, @intCast(self.busy)) + change);
        if (self.busy == 0) self.quiet.signal(self.io);
    }

    /// Waits for the requests that run, but not for a client that does not read its answer.
    fn settle(self: *Shell) void {
        const end: Io.Timeout = .{ .deadline = .fromNow(self.io, .{ .raw = .fromSeconds(1), .clock = .awake }) };
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.busy > 0) self.quiet.waitTimeout(self.io, &self.mutex, end) catch return;
    }

    /// Wall clock seconds, which is what both dialects stamp a response with. It is read once
    /// per request, so the handlers are handed it rather than reaching for a global.
    fn now(self: *const Shell) i64 {
        const stamp = Io.Clock.Timestamp.now(self.io, .real);
        return @intCast(@divFloor(stamp.raw.nanoseconds, std.time.ns_per_s));
    }

    fn handle(self: *Shell, channel: *Channel, peer: Peer, request: *std.http.Server.Request) !void {
        const gpa = self.gpa;
        const service = self.service;
        // The head buffer is reused once the body stream starts, so anything from it that is
        // needed after reading the body has to be copied first.
        var route_buffer: [256]u8 = undefined;
        const target = path(request.head.target);
        const route = if (target.len <= route_buffer.len) blk: {
            @memcpy(route_buffer[0..target.len], target);
            break :blk route_buffer[0..target.len];
        } else target;
        const method = request.head.method;

        if (method == .GET and std.mem.eql(u8, route, "/health")) {
            if (service.stopping()) return request.respond("stopping\n", .{ .status = .service_unavailable, .keep_alive = false, .extra_headers = &.{ plain, retry_after } });
            return request.respond("ok\n", .{ .extra_headers = &.{plain} });
        }
        const scrape = std.mem.eql(u8, route, "/metrics");
        if (method == .GET and (scrape or std.mem.eql(u8, route, "/metrics.json"))) {
            var arena: std.heap.ArenaAllocator = .init(gpa);
            defer arena.deinit();
            const models = try arena.allocator().alloc(metrics.Model, service.count());
            for (models, 0..) |*model, i| {
                model.* = service.sample(i, try arena.allocator().alloc(metrics.Slot, service.model(i).slots));
            }
            const text = try (if (scrape) &metrics.prometheus else &metrics.body)(gpa, models);
            defer gpa.free(text);
            // A scraper keeps its connection open, which would hold a worker between scrapes.
            return request.respond(text, .{ .keep_alive = false, .extra_headers = &.{if (scrape) prometheus else json} });
        }
        if (method == .GET and std.mem.eql(u8, route, "/v1/models")) {
            const names = try gpa.alloc([]const u8, service.count());
            defer gpa.free(names);
            for (names, 0..) |*name, i| name.* = service.model(i).name;
            const body = try openai.models(gpa, names, self.now());
            defer gpa.free(body);
            return request.respond(body, .{ .extra_headers = &.{json} });
        }

        const counting = std.mem.eql(u8, route, "/v1/messages/count_tokens");
        const dialect: Reply.Dialect = if (std.mem.eql(u8, route, "/v1/chat/completions"))
            .openai
        else if (counting or std.mem.eql(u8, route, "/v1/messages"))
            .anthropic
        else
            return notFound(gpa, request, .openai);

        if (!counting and method != .POST) return notFound(gpa, request, dialect);

        var body_buffer: [4096]u8 = undefined;
        const reader = request.readerExpectContinue(&body_buffer) catch return;
        const body = reader.allocRemaining(gpa, body_limit) catch {
            return fail(gpa, request, dialect, .bad_request, "could not read the request body");
        };
        defer gpa.free(body);

        if (service.stopping()) return refuseStopping(gpa, request, dialect);
        if (counting) return self.countTokens(channel, request, body);
        if (self.log) |l| l.emit(.{ .request = .{ .route = route, .bytes = body.len } });

        switch (dialect) {
            inline else => |d| {
                const Format = if (d == .openai) openai else anthropic;
                var parsed = Format.parseRequest(gpa, body) catch |err| {
                    // Nothing says which model it was for, so the default one counts it.
                    const backend = channel.to("") catch |e| return reportBad(gpa, request, dialect, 0, e);
                    return refuse(gpa, request, dialect, backend, err);
                };
                defer parsed.deinit();
                const backend = channel.to(parsed.options.model) catch |err| return unserved(gpa, request, dialect, parsed.options.model, err);
                try run(gpa, backend, self.now(), peer, request, dialect, parsed.conversation, parsed.options);
            },
        }
    }

    fn countTokens(self: *Shell, channel: *Channel, request: *std.http.Server.Request, body: []const u8) !void {
        const gpa = self.gpa;
        var parsed = anthropic.parseRequest(gpa, body) catch |err| return reportBad(gpa, request, .anthropic, 0, err);
        defer parsed.deinit();
        const backend = channel.to(parsed.options.model) catch |err| return unserved(gpa, request, .anthropic, parsed.options.model, err);

        backend.check(parsed.conversation) catch |err| return reportBad(gpa, request, .anthropic, backend.window, err);
        const prompt = backend.render(gpa, parsed.conversation) catch |err| return reportBad(gpa, request, .anthropic, backend.window, err);
        defer gpa.free(prompt);

        const tokens = backend.count(prompt) catch 0;
        const out = try std.json.Stringify.valueAlloc(gpa, .{ .input_tokens = tokens }, .{});
        defer gpa.free(out);
        return request.respond(out, .{ .extra_headers = &.{json} });
    }
};

/// The reply channel of one connection. It stays open between requests for the same model, so
/// a client that keeps to one keeps its sampler.
const Channel = struct {
    service: Service,
    held: ?struct { model: usize, backend: Backend } = null,

    /// The channel to the model that answers for `name`, which is empty for a request that
    /// names none.
    fn to(self: *Channel, name: []const u8) error{ UnknownModel, Backend, OutOfMemory }!Backend {
        const model = self.service.find(name) orelse return error.UnknownModel;
        if (self.held) |held| {
            if (held.model == model) return held.backend;
            self.close();
        }
        const backend = self.service.open(model) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.Backend;
        self.held = .{ .model = model, .backend = backend };
        return backend;
    }

    fn close(self: *Channel) void {
        const held = self.held orelse return;
        self.held = null;
        self.service.close(held.backend);
    }
};

/// The path with any query string removed, so `/v1/models?x=1` still routes.
fn path(target: []const u8) []const u8 {
    const at = std.mem.indexOfScalar(u8, target, '?') orelse return target;
    return target[0..at];
}

fn run(
    gpa: std.mem.Allocator,
    backend: Backend,
    created: i64,
    peer: Peer,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    conversation: chat.Conversation,
    options: @import("options.zig").Options,
) !void {
    backend.check(conversation) catch |err| return refuse(gpa, request, dialect, backend, err);
    var id_buffer: [48]u8 = undefined;
    const id = try std.fmt.bufPrint(&id_buffer, "{s}_{d}", .{
        switch (dialect) {
            .openai => "chatcmpl",
            .anthropic => "msg",
        },
        created,
    });

    var watcher = peer;
    const cancel: Reply.Cancel = .{ .ctx = &watcher, .gone = Peer.hungUp };
    backend.attend(cancel);
    defer backend.attend(null);
    if (!options.stream) {
        const body = Reply.whole(gpa, backend, dialect, conversation, options, id, created) catch |err| {
            return unstarted(gpa, request, dialect, backend, err);
        };
        defer gpa.free(body);
        return request.respond(body, .{ .extra_headers = &.{json} });
    }

    const prompt_tokens = Reply.begin(gpa, backend, conversation, options) catch |err| return unstarted(gpa, request, dialect, backend, err);
    var send_buffer: [8 << 10]u8 = undefined;
    var body = request.respondStreaming(&send_buffer, .{ .respond_options = .{
        .extra_headers = &.{ event_stream, no_cache },
    } }) catch return backend.finished(.cancelled);

    Reply.sendAll(gpa, backend, dialect, options, id, created, prompt_tokens, .{
        .out = &body.writer,
        // The chunked writer drains into the connection's buffer and stops there, so the
        // connection has to be pushed as well or the whole reply arrives at once.
        .push = body.http_protocol_output,
        .cancel = cancel,
    }) catch {};
    body.end() catch {};
}

/// Reports a reply that failed before any of it was sent.
fn unstarted(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    backend: Backend,
    err: Reply.Error,
) !void {
    if (err != error.Busy) return reportBad(gpa, request, dialect, backend.window, err);
    const seconds = std.math.divCeil(u64, @max(1, backend.retryAfter()), std.time.ns_per_s) catch unreachable;
    return refuseForNow(gpa, request, dialect, Reply.busy_text, seconds);
}

/// Reports a request that never reached the model, and counts it.
fn refuse(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    backend: Backend,
    err: anyerror,
) !void {
    backend.finished(if (err == error.OutOfMemory) .failed else .rejected);
    return reportBad(gpa, request, dialect, backend.window, err);
}

/// Reports a request that no model took.
fn unserved(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    model: []const u8,
    err: anyerror,
) !void {
    if (err != error.UnknownModel) return reportBad(gpa, request, dialect, 0, err);
    const text = try gpa.print("the model '{s}' does not exist, /v1/models lists those that do", .{model});
    defer gpa.free(text);
    return failAs(gpa, request, dialect, .not_found, "model_not_found", text);
}

fn reportBad(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    window: u32,
    err: anyerror,
) !void {
    return switch (err) {
        // Nobody reads this one after `Abandoned`, and the connection closes.
        error.Stopped, error.Abandoned => refuseStopping(gpa, request, dialect),
        error.Invalid => fail(gpa, request, dialect, .bad_request, "the request could not be read"),
        error.OutOfMemory => fail(gpa, request, dialect, .internal_server_error, "out of memory"),
        error.Unsupported => fail(gpa, request, dialect, .bad_request, "the chat template of this model does not support tools or reasoning in the request"),
        // The caller's to fix, so it has to say so and say what the room is.
        error.ContextTooLong => {
            const text = try gpa.print(
                "the prompt is longer than the {d} position window this model is serving",
                .{window},
            );
            defer gpa.free(text);
            return fail(gpa, request, dialect, .bad_request, text);
        },
        else => fail(gpa, request, dialect, .internal_server_error, "the model failed to answer"),
    };
}

/// Sends the client to try again, when another server or the next start can take it.
fn refuseStopping(gpa: std.mem.Allocator, request: *std.http.Server.Request, dialect: Reply.Dialect) !void {
    return refuseForNow(gpa, request, dialect, Reply.stopping_text, null);
}

/// Answers 503. With `seconds` the client can try again here, on the same connection.
fn refuseForNow(gpa: std.mem.Allocator, request: *std.http.Server.Request, dialect: Reply.Dialect, text: []const u8, seconds: ?u64) !void {
    const body = switch (dialect) {
        .openai => try openai.errorBody(gpa, text, Reply.stoppingKind(dialect)),
        .anthropic => try anthropic.errorBody(gpa, text, Reply.stoppingKind(dialect)),
    };
    defer gpa.free(body);
    var buffer: [20]u8 = undefined;
    const later: std.http.Header = if (seconds) |n| .{ .name = "retry-after", .value = std.fmt.bufPrint(&buffer, "{d}", .{n}) catch unreachable } else retry_after;
    return request.respond(body, .{ .status = .service_unavailable, .keep_alive = seconds != null, .extra_headers = &.{ json, later } });
}

/// The other end of a connection, asked between tokens whether it is still there.
const Peer = struct {
    handle: std.posix.fd_t,

    fn hungUp(ctx: *anyopaque) bool {
        const self: *Peer = @ptrCast(@alignCast(ctx));
        var fds = [_]std.os.linux.pollfd{.{
            .fd = self.handle,
            .events = rdhup,
            .revents = 0,
        }};
        const ready = std.os.linux.poll(&fds, 1, 0);
        if (ready == 0) return false;
        const closed = std.os.linux.POLL.HUP | std.os.linux.POLL.ERR |
            std.os.linux.POLL.NVAL | rdhup;
        return (fds[0].revents & closed) != 0;
    }

    /// Set when the peer has shut down its writing half, which a client that has gone away
    /// does whether or not anything is ever written to it again.
    const rdhup: i16 = 0x2000;
};

fn notFound(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
) !void {
    return fail(gpa, request, dialect, .not_found, "no such endpoint");
}

fn fail(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    status: std.http.Status,
    message: []const u8,
) !void {
    return failAs(gpa, request, dialect, status, switch (status) {
        .not_found => "not_found_error",
        .internal_server_error => "api_error",
        else => "invalid_request_error",
    }, message);
}

fn failAs(
    gpa: std.mem.Allocator,
    request: *std.http.Server.Request,
    dialect: Reply.Dialect,
    status: std.http.Status,
    kind: []const u8,
    message: []const u8,
) !void {
    const body = switch (dialect) {
        .openai => try openai.errorBody(gpa, message, kind),
        .anthropic => try anthropic.errorBody(gpa, message, kind),
    };
    defer gpa.free(body);
    return request.respond(body, .{ .status = status, .extra_headers = &.{json} });
}

const json: std.http.Header = .{ .name = "content-type", .value = "application/json" };
const prometheus: std.http.Header = .{ .name = "content-type", .value = metrics.prometheus_type };
const plain: std.http.Header = .{ .name = "content-type", .value = "text/plain" };
const retry_after: std.http.Header = .{ .name = "retry-after", .value = "10" };
const event_stream: std.http.Header = .{ .name = "content-type", .value = "text/event-stream" };
const no_cache: std.http.Header = .{ .name = "cache-control", .value = "no-cache" };

test "a query string does not change the route" {
    try std.testing.expectEqualStrings("/v1/models", path("/v1/models?beta=true"));
    try std.testing.expectEqualStrings("/v1/models", path("/v1/models"));
    try std.testing.expectEqualStrings("/", path("/?a=1"));
}
