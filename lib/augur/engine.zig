//! What a command line run, the chat, the server and a batch of requests need from a model.
//!
//! `Engine` runs the model: it makes carried states, feeds tokens into them and gives back
//! logits. `Text` turns text into token ids and back, and renders a conversation with the
//! chat template of the model. Both are a pointer plus a function table. One call costs a
//! decode step or a prefill chunk, so the indirect call is far below what it pays for.
//! Nothing here runs once per element.
//!
//! A model that cannot do a thing says so in `Capabilities`, and the caller falls back.
//! Calling an operation the capabilities rule out returns `error.Unsupported`.

const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const deepseek = @import("deepseek.zig");
const drafts = @import("drafts.zig");
const gemv = @import("gemv.zig");
const hybrid = @import("hybrid.zig");
const nemo = @import("nemo.zig");
const sample = @import("sample.zig");

pub const Error = hybrid.Error || nemo.Error || deepseek.Error || error{ Unsupported, ResidentFailure };

pub const TextError = tokenizer.Error || chat.template.Error || error{Unsupported};

/// The carried state of one conversation. Only the engine that made it can read it.
pub const State = opaque {};

/// A saved copy of the parts of a state that a rewind needs, small beside a whole state.
pub const Mark = opaque {};

/// Where a model runs once it is open.
pub const Placement = enum {
    /// Everything that the mode of the model can put on a device is there.
    gpu,
    /// The device had no room for a part of that.
    partial,
    cpu,
};

/// Where a model runs, for threads that do not own it.
pub const Status = struct {
    /// The placement, and the ordinal of the device plus one.
    where: std.atomic.Value(u64) = .init(@backingInt(Placement.cpu)),
    /// Device memory in the buffers of the model.
    bytes: std.atomic.Value(u64) = .init(0),

    pub fn set(self: *Status, new: Placement, ordinal: ?u32) void {
        const number: u64 = if (ordinal) |n| @as(u64, n) + 1 else 0;
        self.where.store(number << 8 | @backingInt(new), .release);
    }

    /// After a placement failed: names the device if it kept any memory.
    pub fn setLost(self: *Status, ordinal: u32) void {
        self.set(.cpu, if (self.bytes.load(.monotonic) == 0) null else ordinal);
    }

    pub fn placement(self: *const Status) Placement {
        return @fromBackingInt(@intCast(self.where.load(.acquire) & 0xff));
    }

    /// The device that the model runs on, or that did not give its memory back.
    pub fn device(self: *const Status) ?u32 {
        const number = self.where.load(.acquire) >> 8;
        return if (number == 0) null else @intCast(number - 1);
    }
};

test "a status keeps the placement beside the device" {
    var status: Status = .{};
    try std.testing.expectEqual(.cpu, status.placement());
    try std.testing.expectEqual(null, status.device());
    status.set(.partial, 0);
    try std.testing.expectEqual(.partial, status.placement());
    try std.testing.expectEqual(0, status.device());
}

pub const Capabilities = struct {
    /// `markSave` and `markRestore` put a state back to an earlier point.
    rewind: bool,
    /// `copy` makes one state equal to another.
    copy: bool,
    /// `stepBatch` carries one token for each of several states in one pass.
    batch: bool,
    /// `advance` feeds a chunk of tokens in one pass, so a long prompt costs fewer passes.
    chunked: bool,
    /// `stepDrafts` can settle several tokens in one pass, by drafting and checking them.
    speculate: bool,
    /// `stepDraftsBatch` does the same for several states in one pass.
    speculate_batch: bool = false,
};

pub const Info = struct {
    /// Entries in the logits of one state.
    vocab: u32,
    /// The context length the checkpoint declares, or zero when it declares none.
    context: u64,
    /// Most tokens `advance` takes at once and most states `stepBatch` takes, or zero.
    chunk_width: u32,
    /// Most drafts `stepDrafts` takes in one pass, or zero.
    max_drafts: u32 = 0,
    /// What the maker of the model recommends.
    sampling: sample.Config = .{},
    capabilities: Capabilities,
};

pub const Engine = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    info: Info,

    pub const VTable = struct {
        create: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, window: u32) Error!*State,
        destroy: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, state: *State) void,
        reset: *const fn (ptr: *anyopaque, state: *State) void,
        set_options: *const fn (ptr: *anyopaque, state: *State, options: gemv.Options) void,
        logits: *const fn (ptr: *anyopaque, state: *State) []const f32,
        prefill: *const fn (ptr: *anyopaque, state: *State, ids: []const u32) Error!void,
        advance: *const fn (ptr: *anyopaque, state: *State, ids: []const u32) Error!void,
        finish: *const fn (ptr: *anyopaque, state: *State) Error!void,
        step: *const fn (ptr: *anyopaque, state: *State, token: u32) Error!void,
        step_batch: *const fn (ptr: *anyopaque, states: []const *State, tokens: []const u32) Error!void,
        step_drafts: *const fn (ptr: *anyopaque, state: *State, token: u32, ask: *drafts.Ask) Error!void,
        mark_create: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, state: *State) Error!*Mark,
        mark_destroy: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, mark: *Mark) void,
        mark_save: *const fn (ptr: *anyopaque, mark: *Mark, state: *State) void,
        mark_restore: *const fn (ptr: *anyopaque, mark: *Mark, state: *State) void,
        copy: *const fn (ptr: *anyopaque, dst: *State, src: *const State) Error!void,
        /// `step_drafts` for several states in one pass, null when the engine has none.
        step_drafts_batch: ?*const fn (ptr: *anyopaque, states: []const *State, tokens: []const u32, asks: []drafts.Ask) Error!void = null,
        /// A short line about the state for a log, such as how many drafts were accepted.
        report: ?*const fn (ptr: *anyopaque, state: *State, out: []u8) []const u8 = null,
    };

    /// A state with room for `window` positions. The caller resets it before the first prompt.
    pub fn create(self: Engine, gpa: std.mem.Allocator, window: u32) Error!*State {
        return self.vtable.create(self.ptr, gpa, window);
    }

    pub fn destroy(self: Engine, gpa: std.mem.Allocator, state: *State) void {
        self.vtable.destroy(self.ptr, gpa, state);
    }

    /// Forgets every token the state has seen.
    pub fn reset(self: Engine, state: *State) void {
        self.vtable.reset(self.ptr, state);
    }

    /// Sets the kernel switches the state uses from now on.
    pub fn setOptions(self: Engine, state: *State, options: gemv.Options) void {
        self.vtable.set_options(self.ptr, state, options);
    }

    /// The scores of the next token. Valid after `prefill`, `finish`, `step` or `stepBatch`,
    /// and until the next call that feeds the state.
    pub fn logits(self: Engine, state: *State) []const f32 {
        return self.vtable.logits(self.ptr, state);
    }

    /// Feeds a whole prompt. The logits are valid after it. Uses chunks when the engine has
    /// them.
    pub fn prefill(self: Engine, state: *State, ids: []const u32) Error!void {
        return self.vtable.prefill(self.ptr, state, ids);
    }

    /// Feeds up to `info.chunk_width` tokens without making logits. `finish` makes them.
    pub fn advance(self: Engine, state: *State, ids: []const u32) Error!void {
        if (!self.info.capabilities.chunked) return error.Unsupported;
        std.debug.assert(ids.len <= self.info.chunk_width);
        return self.vtable.advance(self.ptr, state, ids);
    }

    /// Makes the logits of the state current after `advance`.
    pub fn finish(self: Engine, state: *State) Error!void {
        if (!self.info.capabilities.chunked) return error.Unsupported;
        return self.vtable.finish(self.ptr, state);
    }

    /// Feeds one token. The logits are valid after it.
    pub fn step(self: Engine, state: *State, token: u32) Error!void {
        return self.vtable.step(self.ptr, state, token);
    }

    /// Feeds one token into each state in one pass. The logits of every state are valid after
    /// it, and each state ends as if it had been stepped alone.
    pub fn stepBatch(self: Engine, states: []const *State, tokens: []const u32) Error!void {
        if (!self.info.capabilities.batch) return error.Unsupported;
        std.debug.assert(states.len == tokens.len and states.len <= self.info.chunk_width);
        return self.vtable.step_batch(self.ptr, states, tokens);
    }

    /// Feeds `token`, then drafts up to `ask.room` more tokens and checks them in the same pass.
    /// The drafts that the judge of `ask` also chooses are fed to the state, so the logits follow
    /// the last of them. With the same logits the judge chooses the tokens that it chooses when
    /// they are fed one at a time. The engine may take fewer drafts than there is room for.
    pub fn stepDrafts(self: Engine, state: *State, token: u32, ask: *drafts.Ask) Error!void {
        if (!self.info.capabilities.speculate) return error.Unsupported;
        std.debug.assert(ask.room <= self.info.max_drafts and ask.out.len >= ask.room);
        return self.vtable.step_drafts(self.ptr, state, token, ask);
    }

    /// `stepDrafts` for each state in one pass. Each state has its own judge, and the judges of two
    /// states may run at the same time.
    pub fn stepDraftsBatch(self: Engine, states: []const *State, tokens: []const u32, asks: []drafts.Ask) Error!void {
        const f = self.vtable.step_drafts_batch orelse return error.Unsupported;
        if (!self.info.capabilities.speculate_batch) return error.Unsupported;
        std.debug.assert(states.len == tokens.len and states.len == asks.len and states.len <= self.info.chunk_width);
        return f(self.ptr, states, tokens, asks);
    }

    /// `stepDrafts` that takes the best token each time. Returns how many drafts are in `out`.
    pub fn stepMany(self: Engine, state: *State, token: u32, room: usize, out: []u32) Error!usize {
        var ask: drafts.Ask = .{ .room = room, .out = out };
        try self.stepDrafts(state, token, &ask);
        return ask.accepted;
    }

    pub fn markCreate(self: Engine, gpa: std.mem.Allocator, state: *State) Error!*Mark {
        if (!self.info.capabilities.rewind) return error.Unsupported;
        return self.vtable.mark_create(self.ptr, gpa, state);
    }

    pub fn markDestroy(self: Engine, gpa: std.mem.Allocator, mark: *Mark) void {
        self.vtable.mark_destroy(self.ptr, gpa, mark);
    }

    /// Records the state as it is now.
    pub fn markSave(self: Engine, mark: *Mark, state: *State) void {
        self.vtable.mark_save(self.ptr, mark, state);
    }

    /// Puts the state back to the last `markSave`.
    pub fn markRestore(self: Engine, mark: *Mark, state: *State) void {
        self.vtable.mark_restore(self.ptr, mark, state);
    }

    /// Makes `dst` equal to `src`. Both must come from this engine and `dst` needs at least
    /// as many positions.
    pub fn copy(self: Engine, dst: *State, src: *const State) Error!void {
        if (!self.info.capabilities.copy) return error.Unsupported;
        return self.vtable.copy(self.ptr, dst, src);
    }

    /// A line for a log, empty when the engine has nothing to say. `out` holds it.
    pub fn report(self: Engine, state: *State, out: []u8) []const u8 {
        const f = self.vtable.report orelse return "";
        return f(self.ptr, state, out);
    }
};

/// How the text of a prompt becomes ids.
pub const Prompt = struct {
    text: []const u8,
    /// A system message, which needs `.chat`.
    system: ?[]const u8 = null,
    /// Text the reply starts with, placed after the generation prompt.
    prefill: ?[]const u8 = null,
    /// Null takes the default of the model.
    effort: ?chat.Effort = null,
    /// Whether the model reasons before it answers. Only models with a switch for it read this.
    thinking: bool = true,
    mode: Mode = .chat,

    pub const Mode = enum {
        /// The text alone, as a model continues it.
        raw,
        /// The text after the start of sequence tokens, with no chat turns.
        completion,
        /// The text as a user turn of the chat template.
        chat,
    };
};

/// Chat features the template of a model can express.
pub const Features = struct {
    tools: bool,
    reasoning: bool,
};

pub const Text = struct {
    ptr: *anyopaque,
    vtable: *const VTable,
    /// A request that needs a feature the model lacks is refused.
    features: Features,
    /// Whether a reply starts inside a reasoning block, because the template ends in the
    /// opening marker.
    reasoning_opens: bool,
    dialect: chat.stream.Dialect = .glm,
    /// Whether the template can turn reasoning off, so that a reply then starts as content.
    thinking_switch: bool = false,
    /// Whether the bytes of one token can end inside a character, so a caller must hold back
    /// an unfinished tail until the next token completes it.
    holdback: bool = false,

    pub const VTable = struct {
        /// Ids of text that can hold the names of control tokens, which become their ids.
        tokenize: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, text: []const u8) TextError![]u32,
        prompt: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, prompt: Prompt) TextError![]u32,
        decode_token: *const fn (ptr: *anyopaque, id: u32, special: bool, out: *std.ArrayList(u8), gpa: std.mem.Allocator) TextError!void,
        is_stop: *const fn (ptr: *anyopaque, id: u32) bool,
        render: *const fn (ptr: *anyopaque, gpa: std.mem.Allocator, conversation: chat.Conversation, generation_prompt: bool) TextError![]u8,
    };

    pub fn tokenize(self: Text, gpa: std.mem.Allocator, text: []const u8) TextError![]u32 {
        return self.vtable.tokenize(self.ptr, gpa, text);
    }

    pub fn prompt(self: Text, gpa: std.mem.Allocator, request: Prompt) TextError![]u32 {
        return self.vtable.prompt(self.ptr, gpa, request);
    }

    /// Appends the text of one token. A control token adds nothing unless `special` is set.
    pub fn decodeToken(self: Text, id: u32, special: bool, out: *std.ArrayList(u8), gpa: std.mem.Allocator) TextError!void {
        return self.vtable.decode_token(self.ptr, id, special, out, gpa);
    }

    /// Whether the token ends the turn.
    pub fn isStop(self: Text, id: u32) bool {
        return self.vtable.is_stop(self.ptr, id);
    }

    pub fn render(self: Text, gpa: std.mem.Allocator, conversation: chat.Conversation, generation_prompt: bool) TextError![]u8 {
        return self.vtable.render(self.ptr, gpa, conversation, generation_prompt);
    }
};
