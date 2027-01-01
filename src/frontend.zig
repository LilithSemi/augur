//! The two long running ways to use a model: a chat on the terminal and the HTTP server. Both
//! take a model and its text through `augur.engine`, so one body serves every model family.

const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const fleet_mod = @import("augur-fleet");
const chat_lib = @import("augur-chat");
const cli = @import("cli.zig");
const console = @import("console.zig");
const repl = @import("repl.zig");
const signals_mod = @import("signals.zig");

const File = std.Io.File;
const Args = cli.Args;

const sayf = console.sayf;
const elapsed = console.elapsed;
const seconds = console.seconds;

const Fleet = fleet_mod.Fleet;

fn modelRender(ctx: *anyopaque, gpa: std.mem.Allocator, conversation: chat_lib.Conversation, generation_prompt: bool) anyerror![]u8 {
    const text: *const augur.engine.Text = @ptrCast(@alignCast(ctx));
    return text.render(gpa, conversation, generation_prompt);
}

fn lastReused(ctx: *anyopaque) usize {
    const engine: *fleet_mod.Engine = @ptrCast(@alignCast(ctx));
    return engine.slots[0].reused;
}

/// Talks to the user until the input ends. The engine runs on this thread, as when serving,
/// and the conversation runs on another.
pub fn converse(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: Args,
    sampling: augur.sample.Override,
    first: ?[]const u8,
    source: fleet_mod.Source,
    eng: augur.engine.Engine,
    text: augur.engine.Text,
    reserved: u32,
    interactive: bool,
    workers: *const augur.Workers,
) !void {
    var fleet: Fleet = .init(gpa, io, slotLines());
    defer fleet.deinit();
    const member = try fleet.adopt(source, eng, text, .{
        .name = std.fs.path.basename(args.model.?),
        .window = reserved,
        .defaults = defaultsOf(io, args, sampling),
        .prompt_rows = args.slab orelse 0,
    });
    const engine = &member.engine;

    const session = try engine.open();
    defer engine.close(session);

    const Talk = struct {
        fleet: *Fleet,
        engine: *fleet_mod.Engine,
        backend: serve.Reply.Backend,
        args: Args,
        first: ?[]const u8,
        interactive: bool,
        workers: *const augur.Workers,
        failure: ?anyerror = null,

        fn run(self: *@This()) void {
            self.workers.loosen();
            defer self.fleet.stop(0);
            self.talk() catch |err| {
                self.failure = err;
            };
        }

        fn talk(self: *@This()) !void {
            const e = self.engine;
            var input_buffer: [4096]u8 = undefined;
            var out_buffer: [4096]u8 = undefined;
            var err_buffer: [1024]u8 = undefined;
            var input = File.stdin().readerStreaming(e.io, &input_buffer);
            var out = File.stdout().writerStreaming(e.io, &out_buffer);
            var err = File.stderr().writerStreaming(e.io, &err_buffer);
            try repl.run(e.gpa, e.io, self.backend, .{
                .render = modelRender,
                .render_ctx = &self.engine.text,
                .reasoning = self.engine.text.reasoning_opens and !(self.engine.text.thinking_switch and self.args.thinking_off),
                .thinking = !self.args.thinking_off,
                .effort = if (self.args.effort) |level| std.meta.stringToEnum(chat_lib.Effort, @tagName(level)).? else null,
                .system = self.args.system,
                .first = self.first,
                .max_tokens = if (self.args.tokens) |n| (if (n == 0) null else n) else null,
                .prompt_marker = self.interactive,
                .perf = self.args.perf,
                .reused = lastReused,
                .reused_ctx = e,
            }, .{ .input = &input.interface, .out = &out.interface, .err = &err.interface });
        }
    };
    var talk: Talk = .{ .fleet = &fleet, .engine = engine, .backend = session.backend(), .args = args, .first = first, .interactive = interactive, .workers = workers };
    const thread = try std.Thread.spawn(.{}, Talk.run, .{&talk});
    fleet.run();
    thread.join();
    if (talk.failure) |err| return err;
}

/// The tile clock that `--card-clock` asks for.
pub fn clockOf(args: Args) augur.tensix.ClockMode {
    return switch (args.card_clock orelse .auto) {
        inline else => |mode| @field(augur.tensix.ClockMode, @tagName(mode)),
    };
}

/// What the flags say about every model of the server.
pub fn defaultsOf(io: std.Io, args: Args, sampling: augur.sample.Override) fleet_mod.Defaults {
    const entropy: std.Random.IoSource = .{ .io = io };
    return .{
        .sampling = sampling,
        .max_thinking_tokens = args.max_thinking_tokens,
        .seed = args.seed orelse entropy.interface().int(u64),
        .kernels = .{ .host_batch = !args.no_host_batch, .q6_integer = args.q6_integer },
        .warmup = args.warmup orelse true,
    };
}

/// Serves one model that the caller has open.
///
/// The window is reserved once and reused for every request, because allocating it per
/// request would cost more than the request. It is larger than the one the command line
/// picks: a harness sends a whole conversation and grows it a turn at a time.
pub fn listen(
    gpa: std.mem.Allocator,
    io: std.Io,
    address: []const u8,
    args: Args,
    sampling: augur.sample.Override,
    source: fleet_mod.Source,
    clock: ?*augur.tensix.Clock,
    eng: augur.engine.Engine,
    text: augur.engine.Text,
    reserved: u32,
    workers: *const augur.Workers,
) !void {
    const colon = std.mem.lastIndexOfScalar(u8, address, ':') orelse return error.BadAddress;
    const host = address[0..colon];
    const port = try std.fmt.parseInt(u16, address[colon + 1 ..], 10);

    var lines: Lines = undefined;
    lines.init(io);
    var fleet: Fleet = .init(gpa, io, lines.log());
    defer fleet.deinit();
    const member = try fleet.adopt(source, eng, text, .{
        .name = std.fs.path.basename(args.model.?),
        .window = reserved,
        .slots = args.slots,
        .defaults = defaultsOf(io, args, sampling),
        .prompt_rows = args.slab orelse 0,
        .clock = clock,
    });
    try sayWarmup(io, gpa, member);
    return answer(&fleet, .{ .host = host, .port = port, .workers = @max(args.workers, args.slots) }, &lines, args.stop_timeout_s, workers);
}

pub fn sayWarmup(io: std.Io, gpa: std.mem.Allocator, member: *const fleet_mod.Member) !void {
    const ns = member.warmup_ns orelse return;
    const routing = &member.engine.routing;
    try sayf(io, gpa, "warmup     {d:.2} s, batch {d:.1} ms, single {d:.1} ms, route {s}\n", .{
        seconds(ns),
        routing.ns[0] / 1e6,
        routing.ns[1] / 1e6,
        if (!routing.enabled) "batch (disagreement)" else if (routing.single) "single" else "batch",
    });
}

/// Answers requests for the fleet until a signal or until the socket fails. The models run on
/// this thread, which also closes them. Fails with `StoppedAtOnce` after a second signal.
pub fn answer(fleet: *Fleet, options: serve.http.Options, lines: *Lines, stop_timeout_s: u32, workers: ?*const augur.Workers) !void {
    for (fleet.members.items) |member| try lines.window(fleet, member);
    const Listener = struct {
        fleet: *Fleet,
        options: serve.http.Options,
        log: serve.Log,
        workers: ?*const augur.Workers,
        failure: ?anyerror = null,

        fn run(self: *@This()) void {
            if (self.workers) |w| w.loosen();
            defer self.fleet.stop(0);
            serve.http.listen(self.fleet.gpa, self.fleet.io, self.fleet.service(), self.options, self.log) catch |err| {
                self.failure = err;
            };
        }
    };
    var listener: Listener = .{ .fleet = fleet, .options = options, .log = lines.log(), .workers = workers };
    var signals: signals_mod.Watcher = undefined;
    try signals.start(fleet, stop_timeout_s);
    defer signals.end();
    var listening = try fleet.io.concurrent(Listener.run, .{&listener});
    fleet.lower_clock = true;
    fleet.run();
    listening.cancel(fleet.io);
    if (listener.failure) |err| if (err != error.Canceled) return err;
    if (signals.forced != null) return error.StoppedAtOnce;
}

/// Prints what the server reports. Requests go to stdout and the slots to stderr.
pub const Lines = struct {
    io: std.Io,
    buffer: [4096]u8,
    /// Streaming, not positional: a redirected stdout is seekable, and the positional writer
    /// would start again at offset zero and overwrite what the setup already printed.
    out: File.Writer,
    /// Every connection writes here, so a line is put down whole under the lock.
    mutex: std.Io.Mutex,
    /// With several models the slots need the name of theirs.
    several: bool,

    /// Must stay in place after this.
    pub fn init(self: *Lines, io: std.Io) void {
        self.io = io;
        self.mutex = .init;
        self.several = false;
        self.out = File.stdout().writerStreaming(io, &self.buffer);
    }

    pub fn log(self: *Lines) serve.Log {
        return .{ .ctx = self, .call = call };
    }

    /// Goes out with the first line of the server.
    fn window(self: *Lines, fleet: *const Fleet, member: *const fleet_mod.Member) !void {
        self.several = fleet.members.items.len > 1;
        if (self.several) try self.out.interface.print("{s}: ", .{member.name});
        try self.out.interface.print("window     {d} positions\n", .{member.engine.window});
        switch (member.source) {
            .nemo => |model| if (model.cardList().len != 0) {
                if (self.several) try self.out.interface.print("{s}: ", .{member.name});
                try self.out.interface.writeAll("cards      Tenstorrent ");
                for (model.cardList(), 0..) |card, i| try self.out.interface.print("{s}{d}", .{ if (i == 0) "" else ",", card });
                try self.out.interface.print(", {d:.2} GiB of weights\n", .{console.gib(model.deviceBytes())});
            },
            else => {},
        }
    }

    fn call(ctx: *anyopaque, event: serve.Event) void {
        const self: *Lines = @ptrCast(@alignCast(ctx));
        switch (event) {
            .prompt, .reply => return slotLine(event, self.several),
            else => {},
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.write(&self.out.interface, event) catch {};
        self.out.interface.flush() catch {};
    }

    fn write(_: *Lines, out: *std.Io.Writer, event: serve.Event) !void {
        switch (event) {
            .listening => |on| {
                try out.writeAll("serving ");
                for (0..on.service.count()) |i| try out.print("{s}{s}", .{ if (i > 0) ", " else "", on.service.model(i).name });
                try out.print(" on http://{s}:{d}, {d} workers\n", .{ on.host, on.port, on.workers });
            },
            .request => |request| try out.print("{s} {d} bytes\n", .{ request.route, request.bytes }),
            .broken => |err| try out.print("request failed: {t}\n", .{err}),
            .moved => |m| switch (m.what) {
                .placed, .partly_placed => try out.print("{s} is {s}on gpu {d}, {d:.2} GiB, after {d:.1} s\n", .{ m.model, if (m.what == .partly_placed) "partly " else "", m.device.?, console.gib(m.bytes), seconds(m.ns) }),
                .removed => try out.print("{s} left the gpu after {d:.1} s\n", .{ m.model, seconds(m.ns) }),
                .place_failed => try out.print("{s} could not go to the gpu and stays on the CPU: {t}\n", .{ m.model, m.err.? }),
                .remove_failed => try out.print("{s} runs on the CPU, but gpu {d} did not give back {d:.2} GiB: {t}\n", .{ m.model, m.device orelse 0, console.gib(m.bytes), m.err.? }),
                .stays_on_cpu => if (m.err) |err|
                    try out.print("{s} has no memory for its conversations and fails its requests: {t}\n", .{ m.model, err })
                else
                    try out.print("{s} runs on the CPU, because its share of the gpu is too small to help\n", .{m.model}),
            },
            .prompt, .reply => unreachable,
        }
    }
};

fn slotLine(event: serve.Event, named: bool) void {
    switch (event) {
        .prompt => |p| std.debug.print("{s}{s}slot {d}: prompt {d} tokens, {d} reused{s}, {d} to prefill{s}\n", .{
            if (named) p.model else "",
            if (named) " " else "",
            p.slot,
            p.tokens,
            p.reused,
            if (p.rewound) " from the turn mark" else "",
            p.tokens - p.reused,
            if (p.reread > 0) ", part of it again after a swap" else "",
        }),
        .reply => |r| std.debug.print("{s}{s}slot {d}: {s}\n", .{ if (named) r.model else "", if (named) " " else "", r.slot, r.text }),
        else => {},
    }
}

/// The slot lines alone, for a chat.
fn slotLines() serve.Log {
    const Call = struct {
        fn call(_: *anyopaque, event: serve.Event) void {
            slotLine(event, false);
        }
    };
    return .{ .ctx = @constCast(&Call.call), .call = Call.call };
}
