//! The interactive chat of the command line.
//!
//! It talks to a `Backend` and a template function only, so any model family that serves
//! over HTTP can chat here with no further work. The prompt text always comes from the
//! template, never from this file.

const std = @import("std");
const chat = @import("augur-chat");
const serve = @import("augur-serve");

const Backend = serve.Reply.Backend;
const Writer = std.Io.Writer;

pub const Render = *const fn (ctx: *anyopaque, gpa: std.mem.Allocator, conversation: chat.Conversation, generation_prompt: bool) anyerror![]u8;

pub const Options = struct {
    render: Render,
    render_ctx: *anyopaque = undefined,
    effort: ?chat.Effort = null,
    system: ?[]const u8 = null,
    /// The first user message, taken before anything is read.
    first: ?[]const u8 = null,
    max_tokens: ?u32 = null,
    /// Print "> " before reading a line.
    prompt_marker: bool = true,
    perf: bool = true,
    /// Whether replies open inside a reasoning block.
    reasoning: bool = true,
    /// False leaves the thinking out of the prompt, for a template that has the switch.
    thinking: bool = true,
    /// How many tokens of the last prompt the backend already held.
    reused: ?*const fn (ctx: *anyopaque) usize = null,
    reused_ctx: *anyopaque = undefined,
};

pub const Streams = struct {
    input: *std.Io.Reader,
    /// Reply text only, so it can be piped.
    out: *Writer,
    /// The banner, reasoning, notices and the speed line.
    err: *Writer,
};

pub const Command = enum { exit, clear, none };

pub fn command(line: []const u8) Command {
    if (std.mem.eql(u8, line, "/exit") or std.mem.eql(u8, line, "/quit")) return .exit;
    if (std.mem.eql(u8, line, "/clear")) return .clear;
    return .none;
}

pub const Perf = struct {
    prompt_tokens: usize,
    reused: usize = 0,
    prompt_ns: u64,
    generated: usize,
    decode_ns: u64,

    pub fn write(self: Perf, w: *Writer) Writer.Error!void {
        const fresh = self.prompt_tokens -| self.reused;
        try w.print("[ prompt: {d} tokens", .{self.prompt_tokens});
        if (self.reused > 0) try w.print(" ({d} cached)", .{self.reused});
        try w.print(", {d:.2} t/s | generated: {d} tokens, {d:.2} t/s ]\n", .{
            rate(fresh, self.prompt_ns), self.generated, rate(self.generated, self.decode_ns),
        });
    }
};

fn rate(count: usize, ns: u64) f64 {
    if (ns == 0) return 0;
    return @as(f64, @floatFromInt(count)) / (@as(f64, @floatFromInt(ns)) / 1.0e9);
}

fn elapsed(from: std.Io.Clock.Timestamp, to: std.Io.Clock.Timestamp) u64 {
    const ns = from.durationTo(to).raw.nanoseconds;
    return if (ns < 0) 0 else @intCast(ns);
}

/// Owns the strings of the messages it holds.
const History = struct {
    gpa: std.mem.Allocator,
    messages: std.ArrayList(chat.Message) = .empty,
    /// Messages that survive /clear.
    kept: usize = 0,

    fn deinit(self: *History) void {
        self.truncate(0);
        self.messages.deinit(self.gpa);
    }

    fn truncate(self: *History, len: usize) void {
        for (self.messages.items[len..]) |m| {
            self.gpa.free(m.content);
            if (m.reasoning) |r| self.gpa.free(r);
        }
        self.messages.shrinkRetainingCapacity(len);
    }

    fn add(self: *History, role: chat.Role, content: []const u8, reasoning: ?[]const u8) !void {
        const text = try self.gpa.dupe(u8, content);
        errdefer self.gpa.free(text);
        const thought = if (reasoning) |r| try self.gpa.dupe(u8, r) else null;
        errdefer if (thought) |t| self.gpa.free(t);
        try self.messages.append(self.gpa, .{ .role = role, .content = text, .reasoning = thought });
    }
};

/// Runs until the input ends or the user types /exit.
pub fn run(gpa: std.mem.Allocator, io: std.Io, backend: Backend, opts: Options, s: Streams) !void {
    var history: History = .{ .gpa = gpa };
    defer history.deinit();
    if (opts.system) |text| try history.add(.system, text, null);
    history.kept = history.messages.items.len;

    try s.err.writeAll("augur chat, type /exit or end the input to leave, /clear to start over\n");
    try s.err.flush();

    var first = opts.first;
    while (true) {
        const line = if (first) |text| blk: {
            first = null;
            break :blk text;
        } else blk: {
            if (opts.prompt_marker) {
                try s.out.writeAll("> ");
                try s.out.flush();
            }
            const raw = (try s.input.takeDelimiter('\n')) orelse break;
            break :blk raw;
        };
        const text = std.mem.trim(u8, line, " \t\r");
        if (text.len == 0) continue;
        switch (command(text)) {
            .exit => break,
            .clear => {
                history.truncate(history.kept);
                try s.err.writeAll("conversation cleared\n");
                try s.err.flush();
                continue;
            },
            .none => {},
        }

        try history.add(.user, text, null);
        reply(gpa, io, backend, opts, s, &history) catch |err| switch (err) {
            error.WindowTooSmall => {
                history.truncate(history.messages.items.len - 1);
                try s.err.print("error: the conversation does not fit the window, use /clear or a bigger -c (window {d})\n", .{backend.window});
                try s.err.flush();
            },
            else => return err,
        };
    }
}

fn reply(gpa: std.mem.Allocator, io: std.Io, backend: Backend, opts: Options, s: Streams, history: *History) !void {
    const prompt = try opts.render(opts.render_ctx, gpa, .{ .messages = history.messages.items, .effort = opts.effort, .thinking = opts.thinking }, true);
    defer gpa.free(prompt);

    const clock: std.Io.Clock = .awake;
    const began = std.Io.Clock.Timestamp.now(io, clock);
    const prompt_tokens = try backend.vtable.start(backend.ptr, prompt, .{ .max_tokens = opts.max_tokens });
    const started = std.Io.Clock.Timestamp.now(io, clock);

    var scanner: chat.stream.Scanner = .init(gpa);
    defer scanner.deinit();
    if (!opts.reasoning) scanner.phase = .content;
    var thought: std.ArrayList(u8) = .empty;
    defer thought.deinit(gpa);
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(gpa);

    var generated: usize = 0;
    while (try backend.vtable.next(backend.ptr)) |piece| {
        generated += 1;
        try scanner.push(piece);
        while (try scanner.next()) |event| try show(gpa, s, event, &thought, &content);
    }
    while (try scanner.finish()) |event| try show(gpa, s, event, &thought, &content);
    try s.out.writeAll("\n");
    try s.out.flush();
    const finished = std.Io.Clock.Timestamp.now(io, clock);

    const trimmed = std.mem.trim(u8, thought.items, " \t\r\n");
    try history.add(.assistant, std.mem.trim(u8, content.items, " \t\r\n"), if (trimmed.len == 0) null else trimmed);

    if (opts.perf) {
        const perf: Perf = .{
            .prompt_tokens = prompt_tokens,
            .reused = if (opts.reused) |f| f(opts.reused_ctx) else 0,
            .prompt_ns = elapsed(began, started),
            .generated = generated,
            .decode_ns = elapsed(started, finished),
        };
        try perf.write(s.err);
        try s.err.flush();
    }
}

fn show(gpa: std.mem.Allocator, s: Streams, event: chat.stream.Event, thought: *std.ArrayList(u8), content: *std.ArrayList(u8)) !void {
    switch (event) {
        .reasoning => |text| {
            try thought.appendSlice(gpa, text);
            try s.err.writeAll(text);
            try s.err.flush();
        },
        .content => |text| {
            try content.appendSlice(gpa, text);
            try s.out.writeAll(text);
            try s.out.flush();
        },
        .tool_call => {},
    }
}

// Tests

const testing = std.testing;

const Stub = struct {
    answers: []const []const u8,
    turn: usize = 0,
    piece: usize = 0,
    prompts: [4][]const u8 = undefined,

    fn start(ptr: *anyopaque, prompt: []const u8, _: serve.options.Options) anyerror!u32 {
        const self: *Stub = @ptrCast(@alignCast(ptr));
        self.prompts[self.turn] = try std.heap.page_allocator.dupe(u8, prompt);
        self.piece = 0;
        return @intCast(prompt.len);
    }

    fn next(ptr: *anyopaque) anyerror!?[]const u8 {
        const self: *Stub = @ptrCast(@alignCast(ptr));
        const answer = self.answers[self.turn];
        if (self.piece >= answer.len) {
            self.turn += 1;
            return null;
        }
        self.piece += 1;
        return answer[self.piece - 1 .. self.piece];
    }

    fn ending(_: *anyopaque) serve.options.Ending {
        return .stop;
    }

    fn count(_: *anyopaque, text: []const u8) anyerror!u32 {
        return @intCast(text.len);
    }

    const vtable: Backend.VTable = .{ .start = start, .next = next, .ending = ending, .count = count };
};

fn plain(_: *anyopaque, gpa: std.mem.Allocator, conversation: chat.Conversation, _: bool) anyerror![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (conversation.messages) |m| {
        try out.print(gpa, "[{s}]{s}", .{ @tagName(m.role), m.content });
    }
    try out.appendSlice(gpa, "[assistant]");
    return out.toOwnedSlice(gpa);
}

fn drive(stub: *Stub, input: []const u8, opts: Options, out: *Writer, err: *Writer) !void {
    const backend: Backend = .{ .ptr = stub, .model = "stub", .window = 100, .vtable = &Stub.vtable };
    var reader: std.Io.Reader = .fixed(input);
    try run(testing.allocator, testing.io, backend, opts, .{ .input = &reader, .out = out, .err = err });
}

test "a second turn carries the first" {
    var stub: Stub = .{ .answers = &.{ "</think>Paris", "</think>Rome" } };
    var out_buf: [512]u8 = undefined;
    var err_buf: [512]u8 = undefined;
    var out: Writer = .fixed(&out_buf);
    var err: Writer = .fixed(&err_buf);
    try drive(&stub, "capital of France?\ncapital of Italy?\n/exit\nnever read\n", .{ .render = plain, .prompt_marker = false }, &out, &err);

    try testing.expectEqualStrings("Paris\nRome\n", out.buffered());
    try testing.expectEqualStrings("[user]capital of France?[assistant]", stub.prompts[0]);
    try testing.expectEqualStrings("[user]capital of France?[assistant]Paris[user]capital of Italy?[assistant]", stub.prompts[1]);
    try testing.expectEqual(@as(usize, 2), stub.turn);
    try testing.expect(std.mem.indexOf(u8, err.buffered(), "[ prompt: ") != null);
}

test "clear drops the turns and keeps the system message" {
    var stub: Stub = .{ .answers = &.{ "</think>one", "</think>two" } };
    var out_buf: [512]u8 = undefined;
    var err_buf: [512]u8 = undefined;
    var out: Writer = .fixed(&out_buf);
    var err: Writer = .fixed(&err_buf);
    try drive(&stub, "a\n/clear\nb\n", .{ .render = plain, .system = "be brief", .prompt_marker = false, .perf = false }, &out, &err);
    try testing.expectEqualStrings("[system]be brief[user]b[assistant]", stub.prompts[1]);
    try testing.expect(std.mem.indexOf(u8, err.buffered(), "[ prompt:") == null);
}

test "the first message is answered before any input is read" {
    var stub: Stub = .{ .answers = &.{"</think>hi"} };
    var out_buf: [512]u8 = undefined;
    var err_buf: [512]u8 = undefined;
    var out: Writer = .fixed(&out_buf);
    var err: Writer = .fixed(&err_buf);
    try drive(&stub, "", .{ .render = plain, .first = "hello", .prompt_marker = false }, &out, &err);
    try testing.expectEqualStrings("[user]hello[assistant]", stub.prompts[0]);
    try testing.expectEqualStrings("hi\n", out.buffered());
}

test "reasoning goes to the error stream" {
    var stub: Stub = .{ .answers = &.{"thinking</think>answer"} };
    var out_buf: [512]u8 = undefined;
    var err_buf: [512]u8 = undefined;
    var out: Writer = .fixed(&out_buf);
    var err: Writer = .fixed(&err_buf);
    try drive(&stub, "q\n", .{ .render = plain, .prompt_marker = false }, &out, &err);
    try testing.expectEqualStrings("answer\n", out.buffered());
    try testing.expect(std.mem.indexOf(u8, err.buffered(), "thinking") != null);
}

test "commands are recognised" {
    try testing.expectEqual(Command.exit, command("/exit"));
    try testing.expectEqual(Command.clear, command("/clear"));
    try testing.expectEqual(Command.none, command("/exits"));
}
