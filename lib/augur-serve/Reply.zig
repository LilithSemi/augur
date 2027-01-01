//! Turning a stream of generated token text into a response, in either dialect.
//!
//! The engine sits behind `Backend`, so this file never touches tokens or weights and can be
//! driven by a stub in a test.

const std = @import("std");
const chat = @import("augur-chat");
const metrics = @import("metrics.zig");
const openai = @import("openai.zig");
const anthropic = @import("anthropic.zig");
const options_mod = @import("options.zig");
const arguments = @import("arguments.zig");

const Conversation = chat.Conversation;
const Options = options_mod.Options;
const Ending = options_mod.Ending;
const Writer = std.Io.Writer;

pub const Error = error{ OutOfMemory, WriteFailed, Invalid, Backend, ContextTooLong, Unsupported, Stopped, Busy, Abandoned };

/// Where a streamed reply goes, and the two things only the transport knows about it: how to
/// get an event onto the wire, and whether anyone is still listening.
pub const Stream = struct {
    out: *Writer,
    /// The transport under `out`, flushed once an event has been written into it. A chunked
    /// body writer drains into its connection's buffer and no further, so without this the
    /// whole reply waits for that buffer to fill and streaming is streaming in name only. A
    /// plain buffer has nothing under it.
    push: ?*Writer = null,
    cancel: ?Cancel = null,
};

/// Lets the caller stop a reply the client is no longer listening to.
///
/// A write to a socket whose peer has gone does not fail: it succeeds into the kernel buffer
/// until a reset arrives, which for small events may be never. So the socket has to be asked
/// directly, between tokens, rather than waiting for an error that does not come.
pub const Cancel = struct {
    ctx: *anyopaque,
    gone: *const fn (ctx: *anyopaque) bool,
};

pub const Dialect = enum { openai, anthropic };

/// What the listener is handed: the models behind it, and a reply channel for one of them.
///
/// Several connections are served at once, and each needs a channel of its own: a sampler, a
/// budget, and a hold on the conversation it is answering. A connection opens one for the model
/// its first request names, keeps it while the requests stay on that model, and gives it back
/// when the connection ends.
pub const Service = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const Model = struct {
        name: []const u8,
        window: u32,
        /// Conversation slots, so a caller can size the room a sample needs.
        slots: usize,
    };

    pub const VTable = struct {
        count: *const fn (ptr: *anyopaque) usize,
        /// The models keep their places for the life of the server.
        model: *const fn (ptr: *anyopaque, index: usize) Model,
        /// The place of the model that answers for `name`. An empty name is a request that
        /// names none. Null when no model answers for it.
        find: *const fn (ptr: *anyopaque, name: []const u8) ?usize,
        open: *const fn (ptr: *anyopaque, index: usize) anyerror!Backend,
        close: *const fn (ptr: *anyopaque, backend: Backend) void,
        /// Fills `into` with one entry per slot of the model and returns its numbers.
        sample: *const fn (ptr: *anyopaque, index: usize, into: []metrics.Slot) metrics.Model,
        /// Whether the models take no new replies because the server is about to end.
        stopping: ?*const fn (ptr: *anyopaque) bool = null,
    };

    pub fn stopping(self: Service) bool {
        const f = self.vtable.stopping orelse return false;
        return f(self.ptr);
    }

    pub fn count(self: Service) usize {
        return self.vtable.count(self.ptr);
    }

    pub fn model(self: Service, index: usize) Model {
        return self.vtable.model(self.ptr, index);
    }

    pub fn find(self: Service, name: []const u8) ?usize {
        return self.vtable.find(self.ptr, name);
    }

    pub fn open(self: Service, index: usize) Error!Backend {
        return self.vtable.open(self.ptr, index) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.Backend,
        };
    }

    pub fn close(self: Service, backend: Backend) void {
        self.vtable.close(self.ptr, backend);
    }

    pub fn sample(self: Service, index: usize, into: []metrics.Slot) metrics.Model {
        return self.vtable.sample(self.ptr, index, into);
    }
};

/// Chat features a model template supports. A request that needs one the model lacks is
/// refused with a clear error before any token is made.
pub const Features = struct {
    tools: bool = true,
    reasoning: bool = true,
};

/// The engine of one model, as this file needs it. `start` renders nothing: it is handed the
/// prompt text already built from the template.
pub const Backend = struct {
    ptr: *anyopaque,
    model: []const u8,
    /// Positions the engine has room for, so a refusal can say what the limit is.
    window: u32,
    vtable: *const VTable,
    /// What the chat template of the model can express.
    features: Features = .{},
    /// Whether a reply starts inside a reasoning block.
    reasoning_opens: bool = true,
    dialect: chat.stream.Dialect = .glm,
    /// Whether a request can turn reasoning off, so that its reply starts as content.
    thinking_switch: bool = false,

    pub const VTable = struct {
        /// Begins a reply. Returns how many tokens the prompt came to.
        start: *const fn (ptr: *anyopaque, prompt: []const u8, options: Options) anyerror!u32,
        /// The text of the next token, or null once the reply has ended.
        next: *const fn (ptr: *anyopaque) anyerror!?[]const u8,
        /// Why the reply ended. Read after `next` returns null.
        ending: *const fn (ptr: *anyopaque) Ending,
        /// How many tokens a piece of text comes to, without generating anything.
        count: *const fn (ptr: *anyopaque, text: []const u8) anyerror!u32,
        /// Renders a conversation with the chat template of the model. A backend that leaves
        /// this out gets the GLM template.
        render: ?*const fn (ptr: *anyopaque, gpa: std.mem.Allocator, conversation: Conversation, generation_prompt: bool) anyerror![]u8 = null,
        /// Timing of the reply that just ended, for the response body. Left out, none is reported.
        timings: ?*const fn (ptr: *anyopaque) ?openai.Timings = null,
        /// How many tokens of the prompt that just started were in a slot already.
        cached: ?*const fn (ptr: *anyopaque) u32 = null,
        /// Told once per request how it ended, for the metrics.
        finished: ?*const fn (ptr: *anyopaque, outcome: metrics.Outcome) void = null,
        /// Gives `start` a way to see that the client left while the request waits.
        attend: ?*const fn (ptr: *anyopaque, cancel: ?Cancel) void = null,
        /// After `start` failed with `error.Busy`: nanoseconds until a new try makes sense.
        retry_after: ?*const fn (ptr: *anyopaque) u64 = null,
    };

    pub fn attend(self: Backend, cancel: ?Cancel) void {
        if (self.vtable.attend) |f| f(self.ptr, cancel);
    }

    pub fn retryAfter(self: Backend) u64 {
        const f = self.vtable.retry_after orelse return 0;
        return f(self.ptr);
    }

    fn start(self: Backend, prompt: []const u8, options: Options) Error!u32 {
        return self.vtable.start(self.ptr, prompt, options) catch |err| switch (err) {
            // Worth telling apart: this one is the caller's to fix.
            error.WindowTooSmall => error.ContextTooLong,
            error.Stopped => error.Stopped,
            error.Busy => error.Busy,
            error.Abandoned => error.Abandoned,
            else => error.Backend,
        };
    }

    fn next(self: Backend) Error!?[]const u8 {
        return self.vtable.next(self.ptr) catch |err| if (err == error.Stopped) error.Stopped else error.Backend;
    }

    fn ending(self: Backend) Ending {
        return self.vtable.ending(self.ptr);
    }

    fn timings(self: Backend) ?openai.Timings {
        const f = self.vtable.timings orelse return null;
        return f(self.ptr);
    }

    fn cached(self: Backend) u32 {
        const f = self.vtable.cached orelse return 0;
        return f(self.ptr);
    }

    pub fn finished(self: Backend, outcome: metrics.Outcome) void {
        const f = self.vtable.finished orelse return;
        f(self.ptr, outcome);
    }

    pub fn count(self: Backend, text: []const u8) Error!u32 {
        return self.vtable.count(self.ptr, text) catch error.Backend;
    }

    /// The prompt text of a conversation, ending where the model starts to answer.
    pub fn render(self: Backend, gpa: std.mem.Allocator, conversation: Conversation) Error![]u8 {
        const call = self.vtable.render orelse return chat.template.render(gpa, conversation, true);
        return call(self.ptr, gpa, conversation, true) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Unsupported => error.Unsupported,
            else => error.Backend,
        };
    }

    /// Refuses a conversation that uses a feature the template of the model lacks.
    pub fn check(self: Backend, conversation: Conversation) Error!void {
        if (!self.features.tools) {
            if (conversation.tools.len > 0) return error.Unsupported;
            for (conversation.messages) |m| {
                if (m.role == .tool or m.tool_calls.len > 0) return error.Unsupported;
            }
        }
        if (!self.features.reasoning) {
            for (conversation.messages) |m| {
                if (m.reasoning != null) return error.Unsupported;
            }
        }
    }
};

fn opensReasoning(backend: Backend, options: Options) bool {
    return backend.reasoning_opens and !(backend.thinking_switch and !options.thinking);
}

fn scannerOf(gpa: std.mem.Allocator, backend: Backend, options: Options) chat.stream.Scanner {
    var scanner: chat.stream.Scanner = .init(gpa);
    scanner.dialect = backend.dialect;
    if (!opensReasoning(backend, options)) scanner.phase = .content;
    return scanner;
}

fn outcomeOf(ending: Ending) metrics.Outcome {
    return switch (ending) {
        .stop => .stop,
        .budget => .length,
        .sequence => .stop_sequence,
    };
}

fn outcomeOfError(err: Error) metrics.Outcome {
    return switch (err) {
        error.Invalid, error.ContextTooLong, error.Unsupported, error.Busy => .rejected,
        error.WriteFailed, error.Abandoned => .cancelled,
        error.OutOfMemory, error.Backend, error.Stopped => .failed,
    };
}

/// Generation with no streaming: the whole reply is collected, then parsed once.
pub fn whole(
    gpa: std.mem.Allocator,
    backend: Backend,
    dialect: Dialect,
    conversation: Conversation,
    options: Options,
    id: []const u8,
    created: i64,
) Error![]u8 {
    var ending = Ending.stop;
    const body = collect(gpa, backend, dialect, conversation, options, id, created, &ending) catch |err| {
        backend.finished(outcomeOfError(err));
        return err;
    };
    backend.finished(outcomeOf(ending));
    return body;
}

fn collect(
    gpa: std.mem.Allocator,
    backend: Backend,
    dialect: Dialect,
    conversation: Conversation,
    options: Options,
    id: []const u8,
    created: i64,
    ended: *Ending,
) Error![]u8 {
    const prompt = try backend.render(gpa, conversation);
    defer gpa.free(prompt);

    const prompt_tokens = try backend.start(prompt, options);

    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(gpa);
    // Only counts the tokens of the thought. The text itself is parsed once, at the end.
    var scanner = scannerOf(gpa, backend, options);
    defer scanner.deinit();
    var thought: u32 = 0;

    var produced: u32 = 0;
    var ending = Ending.stop;
    while (try backend.next()) |piece| {
        try text.appendSlice(gpa, piece);
        produced += 1;
        const before = scanner.phase;
        try scanner.push(piece);
        while (try scanner.next()) |_| {}
        thought += @intFromBool(before == .reasoning and scanner.phase == .reasoning);
        // Searching the whole reply again per token costs a substring scan over a few
        // kilobytes against a quarter of a second for the token that produced it.
        if (chat.stop.cut(text.items, options.stop)) |at| {
            text.shrinkRetainingCapacity(at);
            ending = .sequence;
            break;
        }
    } else {
        ending = backend.ending();
    }

    var answer = try chat.reply.parseWith(gpa, text.items, opensReasoning(backend, options), backend.dialect);
    defer answer.deinit(gpa);

    // The ids outlive the call list but not this function, so they get their own arena
    // rather than being threaded through the reply's own ownership.
    var ids: std.heap.ArenaAllocator = .init(gpa);
    defer ids.deinit();
    try assignIds(ids.allocator(), answer.tool_calls);

    ended.* = ending;
    return switch (dialect) {
        .openai => openai.completion(gpa, id, backend.model, created, answer, finishOf(ending, answer), .init(prompt_tokens, backend.cached(), produced, thought), backend.timings()),
        .anthropic => anthropic.message(gpa, id, backend.model, answer, stopOf(ending, answer), .init(prompt_tokens, backend.cached(), produced)),
    };
}

/// A tool call needs an id for the client to match its result against. The model does not
/// emit one, so the position in the reply becomes the id.
fn assignIds(arena: std.mem.Allocator, calls: []Conversation.ToolCall) Error!void {
    for (calls, 0..) |*call, i| {
        if (call.id.len > 0) continue;
        call.id = try arena.print("call_{d}", .{i});
    }
}

fn finishOf(ending: Ending, answer: chat.Reply) openai.Finish {
    if (answer.tool_calls.len > 0) return .tool_calls;
    return switch (ending) {
        // OpenAI tells a stop token and a stop sequence apart only in `stop_reason` on the
        // non streaming shape, which this dialect does not have, so both read as `stop`.
        .stop, .sequence => .stop,
        .budget => .length,
    };
}

fn stopOf(ending: Ending, answer: chat.Reply) anthropic.Stop {
    if (answer.tool_calls.len > 0) return .tool_use;
    return switch (ending) {
        .stop => .end_turn,
        .budget => .max_tokens,
        .sequence => .stop_sequence,
    };
}

/// Starts a reply that `stream` sends. An error here comes before anything is on the wire, so it
/// can still have a status of its own. Returns the length of the prompt.
pub fn begin(gpa: std.mem.Allocator, backend: Backend, conversation: Conversation, options: Options) Error!u32 {
    return start(gpa, backend, conversation, options) catch |err| {
        backend.finished(outcomeOfError(err));
        return err;
    };
}

fn start(gpa: std.mem.Allocator, backend: Backend, conversation: Conversation, options: Options) Error!u32 {
    const prompt = try backend.render(gpa, conversation);
    defer gpa.free(prompt);
    return backend.start(prompt, options);
}

/// Generation with streaming. Writes server sent events until the reply ends.
pub fn streamed(
    gpa: std.mem.Allocator,
    backend: Backend,
    dialect: Dialect,
    conversation: Conversation,
    options: Options,
    id: []const u8,
    created: i64,
    stream: Stream,
) Error!void {
    const prompt_tokens = begin(gpa, backend, conversation, options) catch |err| {
        sendError(gpa, dialect, stream, err) catch {};
        return err;
    };
    return sendAll(gpa, backend, dialect, options, id, created, prompt_tokens, stream);
}

/// Sends the reply that `begin` started.
pub fn sendAll(
    gpa: std.mem.Allocator,
    backend: Backend,
    dialect: Dialect,
    options: Options,
    id: []const u8,
    created: i64,
    prompt_tokens: u32,
    stream: Stream,
) Error!void {
    const outcome = send(gpa, backend, dialect, options, id, created, prompt_tokens, stream) catch |err| {
        // The status line is long gone, so an event has to say that the reply is broken.
        if (err != error.WriteFailed) sendError(gpa, dialect, stream, err) catch {};
        backend.finished(outcomeOfError(err));
        return err;
    };
    backend.finished(outcome);
}

pub const stopping_text = "the server is stopping";

pub const busy_text = "the model waits for a GPU that another model uses";

/// The error type for a request that can be sent again later.
pub fn stoppingKind(dialect: Dialect) []const u8 {
    return switch (dialect) {
        .openai => "server_error",
        .anthropic => "overloaded_error",
    };
}

fn sendError(gpa: std.mem.Allocator, dialect: Dialect, stream: Stream, err: Error) Error!void {
    const kind, const text = switch (err) {
        error.Stopped => .{ stoppingKind(dialect), stopping_text },
        error.Busy => .{ stoppingKind(dialect), busy_text },
        error.ContextTooLong => .{ "invalid_request_error", "the prompt is longer than the window of the model" },
        else => .{ "api_error", "the model failed to answer" },
    };
    const body = switch (dialect) {
        .openai => try openai.errorBody(gpa, text, kind),
        .anthropic => try anthropic.errorBody(gpa, text, kind),
    };
    defer gpa.free(body);
    if (dialect == .anthropic) stream.out.writeAll("event: error\n") catch return error.WriteFailed;
    return writeData(stream, body);
}

fn send(
    gpa: std.mem.Allocator,
    backend: Backend,
    dialect: Dialect,
    options: Options,
    id: []const u8,
    created: i64,
    prompt_tokens: u32,
    stream: Stream,
) Error!metrics.Outcome {
    var sink: Sink = switch (dialect) {
        .openai => .{ .openai = .{ .gpa = gpa, .wire = stream, .id = id, .model = backend.model, .created = created } },
        .anthropic => .{ .anthropic = .{ .gpa = gpa, .wire = stream, .id = id, .model = backend.model } },
    };
    try sink.open(prompt_tokens, backend.cached());

    var scanner = scannerOf(gpa, backend, options);
    defer scanner.deinit();
    var thought: u32 = 0;

    // Content leaves as it is made, so a stop sequence straddling two tokens can only be
    // caught by holding a little back. The reasoning is not watched: see `chat.stop.cut`.
    var stopper: chat.stop.Stopper = .init(gpa, options.stop);
    defer stopper.deinit();

    var produced: u32 = 0;
    var ending = Ending.stop;
    while (try backend.next()) |piece| {
        produced += 1;
        const before = scanner.phase;
        try scanner.push(piece);
        while (try scanner.next()) |event| {
            switch (event) {
                .content => |content| {
                    const keep = try stopper.push(content);
                    if (keep.len > 0) try sink.event(.{ .content = keep });
                },
                else => try sink.event(event),
            }
        }
        thought += @intFromBool(before == .reasoning and scanner.phase == .reasoning);
        if (stopper.done()) {
            ending = .sequence;
            break;
        }
        // Checked between tokens, which is the only place it can be: a token takes a quarter
        // of a second and the client may have given up during it.
        if (stream.cancel) |c| {
            if (c.gone(c.ctx)) return .cancelled;
        }
    } else {
        ending = backend.ending();
    }

    if (ending != .sequence) {
        while (try scanner.finish()) |event| {
            switch (event) {
                .content => |content| {
                    const keep = try stopper.push(content);
                    if (keep.len > 0) try sink.event(.{ .content = keep });
                },
                else => try sink.event(event),
            }
        }
        // Nothing is coming to settle the holdback, so what is left was never a mark.
        const rest = stopper.drain();
        if (rest.len > 0) try sink.event(.{ .content = rest });
    }

    const usage: ?openai.Usage = if (options.include_usage) .init(prompt_tokens, backend.cached(), produced, thought) else null;
    try sink.close(ending, produced, usage);
    return outcomeOf(ending);
}

/// Writes the events of one dialect. The two protocols differ in more than naming: the
/// Anthropic one wraps each run of text in a block that has to be opened and closed, so the
/// kind of the last event has to be remembered.
const Sink = union(Dialect) {
    openai: OpenAi,
    anthropic: Anthropic,

    fn open(self: *Sink, prompt_tokens: u32, cached: u32) Error!void {
        return switch (self.*) {
            .openai => |*s| s.open(),
            .anthropic => |*s| s.open(prompt_tokens, cached),
        };
    }

    fn event(self: *Sink, value: chat.stream.Event) Error!void {
        return switch (self.*) {
            .openai => |*s| s.event(value),
            .anthropic => |*s| s.event(value),
        };
    }

    fn close(self: *Sink, ending: Ending, produced: u32, usage: ?openai.Usage) Error!void {
        return switch (self.*) {
            .openai => |*s| s.close(ending, usage),
            .anthropic => |*s| s.close(ending, produced),
        };
    }
};

/// Writes one event and pushes it all the way out.
fn writeData(wire: Stream, body: []const u8) Error!void {
    wire.out.writeAll("data: ") catch return error.WriteFailed;
    wire.out.writeAll(body) catch return error.WriteFailed;
    wire.out.writeAll("\n\n") catch return error.WriteFailed;
    push(wire) catch return error.WriteFailed;
}

fn push(wire: Stream) !void {
    try wire.out.flush();
    if (wire.push) |under| try under.flush();
}

const OpenAi = struct {
    gpa: std.mem.Allocator,
    wire: Stream,
    id: []const u8,
    model: []const u8,
    created: i64,
    calls: usize = 0,

    fn send(self: *OpenAi, delta: openai.Delta) Error!void {
        const body = try openai.chunk(self.gpa, self.id, self.model, self.created, delta);
        defer self.gpa.free(body);
        try writeData(self.wire, body);
    }

    fn open(self: *OpenAi) Error!void {
        return self.send(.role);
    }

    fn event(self: *OpenAi, value: chat.stream.Event) Error!void {
        switch (value) {
            .reasoning => |text| try self.send(.{ .reasoning = text }),
            .content => |text| try self.send(.{ .content = text }),
            .tool_call => |call| {
                var owned = call;
                const id = try self.gpa.print("call_{d}", .{self.calls});
                defer self.gpa.free(id);
                owned.id = id;
                self.calls += 1;
                try self.send(.{ .tool_calls = &.{owned} });
            },
        }
    }

    fn close(self: *OpenAi, ending: Ending, usage: ?openai.Usage) Error!void {
        const finish: openai.Finish = if (self.calls > 0)
            .tool_calls
        else switch (ending) {
            .stop, .sequence => .stop,
            .budget => .length,
        };
        try self.send(.{ .finish = finish });
        if (usage) |u| try self.send(.{ .usage = u });
        self.wire.out.writeAll("data: [DONE]\n\n") catch return error.WriteFailed;
        push(self.wire) catch return error.WriteFailed;
    }
};

const Anthropic = struct {
    gpa: std.mem.Allocator,
    wire: Stream,
    id: []const u8,
    model: []const u8,
    /// Which block is open, and the index it was opened at.
    open_block: ?anthropic.Block = null,
    index: usize = 0,
    calls: usize = 0,

    fn send(self: *Anthropic, name: []const u8, body: []const u8) Error!void {
        self.wire.out.writeAll("event: ") catch return error.WriteFailed;
        self.wire.out.writeAll(name) catch return error.WriteFailed;
        self.wire.out.writeAll("\n") catch return error.WriteFailed;
        try writeData(self.wire, body);
    }

    fn sendOwned(self: *Anthropic, name: []const u8, body: []u8) Error!void {
        defer self.gpa.free(body);
        try self.send(name, body);
    }

    fn open(self: *Anthropic, prompt_tokens: u32, cached: u32) Error!void {
        try self.sendOwned(
            "message_start",
            try anthropic.messageStart(self.gpa, self.id, self.model, .init(prompt_tokens, cached, 0)),
        );
    }

    fn closeBlock(self: *Anthropic) Error!void {
        if (self.open_block == null) return;
        try self.sendOwned("content_block_stop", try anthropic.blockStop(self.gpa, self.index));
        self.open_block = null;
        self.index += 1;
    }

    /// Opens `kind` if it is not already the open block, closing whatever was.
    fn want(self: *Anthropic, kind: anthropic.Block, call: ?Conversation.ToolCall) Error!void {
        if (self.open_block) |current| {
            if (current == kind and kind != .tool_use) return;
            try self.closeBlock();
        }
        try self.sendOwned(
            "content_block_start",
            try anthropic.blockStart(self.gpa, self.index, kind, call),
        );
        self.open_block = kind;
    }

    fn delta(self: *Anthropic, kind: anthropic.Block, text: []const u8) Error!void {
        try self.sendOwned(
            "content_block_delta",
            try anthropic.blockDelta(self.gpa, self.index, kind, text),
        );
    }

    fn event(self: *Anthropic, value: chat.stream.Event) Error!void {
        switch (value) {
            .reasoning => |text| {
                try self.want(.thinking, null);
                try self.delta(.thinking, text);
            },
            .content => |text| {
                try self.want(.text, null);
                try self.delta(.text, text);
            },
            // The whole call is known at once, so its input arrives as a single delta.
            .tool_call => |call| {
                var owned = call;
                const id = try self.gpa.print("call_{d}", .{self.calls});
                defer self.gpa.free(id);
                owned.id = id;
                self.calls += 1;

                try self.want(.tool_use, owned);
                const input = try arguments.toObject(self.gpa, call.arguments);
                defer self.gpa.free(input);
                try self.delta(.tool_use, input);
                try self.closeBlock();
            },
        }
    }

    fn close(self: *Anthropic, ending: Ending, produced: u32) Error!void {
        try self.closeBlock();
        const stop: anthropic.Stop = if (self.calls > 0)
            .tool_use
        else switch (ending) {
            .stop => .end_turn,
            .budget => .max_tokens,
            .sequence => .stop_sequence,
        };
        try self.sendOwned("message_delta", try anthropic.messageDelta(self.gpa, stop, produced));
        try self.sendOwned("message_stop", try anthropic.messageStop(self.gpa));
    }
};
