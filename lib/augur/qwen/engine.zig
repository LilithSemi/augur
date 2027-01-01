//! Qwen3.8-Flash-Next behind `engine.Engine`, and its tokenizer and chat template behind
//! `engine.Text`.
//!
//! Every pass goes through the rows of one `forward.Batch`, also a pass of one token. Calls that
//! use the rows must not overlap. A state holds the whole chat, and a mark is a full copy of it.

const std = @import("std");
const builtin = @import("builtin");
const huge = @import("../huge.zig");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const api = @import("../engine.zig");
const Context = @import("../Context.zig").Context;
const Config = @import("Config.zig").Config;
const forward = @import("forward.zig");
const loader = @import("loader.zig");
const draft = @import("draft.zig");
const attention = @import("attention.zig");

const Allocator = std.mem.Allocator;

/// The most states that one pass takes.
pub const max_rows = forward.max_rows;

/// Where the large tables of a chat go. The tests keep the allocator that finds leaks.
fn tables(gpa: Allocator) Allocator {
    return if (builtin.is_test) gpa else huge.allocator;
}

pub const Engine = struct {
    /// Copied into every pass, so what it points at must outlive the engine.
    exec: Context,
    model: *const loader.Model,
    config: Config,
    rows: *forward.Batch,
    /// The longest window that `create` accepts, which is what the rows were made for.
    limit: u32,
    /// The most states that `stepBatch` takes. Below two it takes none.
    slots: u32,
    sampling: @import("../sample.zig").Config = .{ .temperature = 0.6, .top_p = 0.95, .top_k = 20, .min_p = 0 },
    /// The drafting layer, set by `enableDrafts`.
    drafter: ?*draft.Drafter = null,
    /// The most drafts of one chat in one pass.
    depth: u32 = 0,
    /// Format of the keys and values in the attention caches.
    kv_format: attention.KvFormat = .f32,
    /// Passes of drafting that took more than one chat.
    shared_passes: u64 = 0,

    /// The model and the rows must outlive the engine and every state it makes. The rows must
    /// have been made for windows up to `limit` and at least `slots` rows.
    pub fn init(exec: Context, model: *const loader.Model, config: Config, rows: *forward.Batch, limit: u32, slots: u32) Engine {
        std.debug.assert(slots >= 1 and slots <= rows.block);
        return .{ .exec = exec, .model = model, .config = config, .rows = rows, .limit = limit, .slots = slots };
    }

    /// Makes the states carry a cache for the drafting layer and lets `stepMany` draft up to
    /// `depth` tokens. Call it before the first state is made. `rows` needs scores for its rows.
    pub fn enableDrafts(self: *Engine, drafter: *draft.Drafter, depth: u32) !void {
        std.debug.assert(depth >= 1 and depth <= draft.max_depth);
        try self.rows.allocScores(self.config.vocab);
        self.drafter = drafter;
        self.depth = depth;
    }

    pub fn interface(self: *Engine) api.Engine {
        const width: u32 = if (self.slots >= 2) self.slots else 0;
        return .{
            .ptr = self,
            .vtable = &vtable,
            .info = .{
                .vocab = self.config.vocab,
                .context = 0,
                .chunk_width = width,
                .max_drafts = self.depth,
                .sampling = self.sampling,
                .capabilities = .{
                    .rewind = true,
                    .copy = true,
                    .batch = width != 0,
                    .chunked = false,
                    .speculate = self.depth != 0,
                    .speculate_batch = self.depth != 0 and width != 0,
                },
            },
        };
    }

    const Slot = struct {
        state: forward.State,
        window: u32,
        draft: ?draft.State = null,
        spare: ?forward.Spare = null,
    };

    const Saved = struct {
        state: forward.State,
        window: u32,
        draft: ?draft.State = null,
    };

    /// The state behind a handle, for code that reads model internals.
    pub fn concrete(state: *api.State) *forward.State {
        return &slotOf(state).state;
    }

    /// The drafting cache behind a handle, or null when the engine does not draft.
    pub fn draftOf(state: *api.State) ?*draft.State {
        return if (slotOf(state).draft) |*d| d else null;
    }

    fn slotOf(state: *api.State) *Slot {
        return @ptrCast(@alignCast(state));
    }

    fn from(ptr: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ptr));
    }

    fn create(ptr: *anyopaque, gpa: Allocator, window: u32) api.Error!*api.State {
        const self = from(ptr);
        if (window == 0 or window > self.limit) return error.Malformed;
        const slot = try gpa.create(Slot);
        errdefer gpa.destroy(slot);
        slot.* = .{ .state = try .allocWith(tables(gpa), self.model, self.config, window, self.kv_format), .window = window };
        errdefer slot.state.free();
        if (self.drafter != null) {
            slot.draft = try .alloc(tables(gpa), self.config, window);
            errdefer slot.draft.?.free();
            slot.spare = try .alloc(tables(gpa), self.model, self.config, self.depth + 1);
        }
        return @ptrCast(slot);
    }

    fn destroy(_: *anyopaque, gpa: Allocator, state: *api.State) void {
        const slot = slotOf(state);
        if (slot.spare) |*spare| spare.free();
        if (slot.draft) |*d| d.free();
        slot.state.free();
        gpa.destroy(slot);
    }

    fn reset(_: *anyopaque, state: *api.State) void {
        const slot = slotOf(state);
        slot.state.reset();
        if (slot.draft) |*d| d.reset();
    }

    fn setOptions(_: *anyopaque, _: *api.State, _: @import("../gemv.zig").Options) void {}

    fn logits(_: *anyopaque, state: *api.State) []const f32 {
        return slotOf(state).state.logits;
    }

    fn prefill(ptr: *anyopaque, state: *api.State, ids: []const u32) api.Error!void {
        const self = from(ptr);
        const slot = slotOf(state);
        if (ids.len == 0) return error.Malformed;
        if (slot.state.pos + ids.len > slot.window) return error.Full;
        const drafter = self.drafter orelse return forward.prefill(&self.exec, self.rows, &slot.state, self.model, ids);
        const d = &slot.draft.?;
        // The drafting layer takes one block of residuals at a time. The residuals of a slab stay
        // in `rows.residual` until the next main pass.
        const piece = @min(self.rows.block, drafter.width);
        var at: usize = 0;
        while (at < ids.len) {
            const n = try forward.readPart(&self.exec, self.rows, &slot.state, self.model, ids, at);
            var offset: usize = 0;
            while (offset < n) : (offset += piece) {
                const m = @min(piece, n - offset);
                try drafter.absorb(&self.exec, self.rows, &.{.{ .draft = d, .roots = self.rows.residual[offset..][0..m], .tokens = ids[at + offset ..][0..m], .count = m }});
            }
            at += n;
        }
    }

    fn advance(_: *anyopaque, _: *api.State, _: []const u32) api.Error!void {
        return error.Unsupported;
    }

    fn finish(_: *anyopaque, _: *api.State) api.Error!void {
        return error.Unsupported;
    }

    fn step(ptr: *anyopaque, state: *api.State, token: u32) api.Error!void {
        const self = from(ptr);
        const slot = slotOf(state);
        if (slot.state.pos + 1 > slot.window) return error.Full;
        const one: [1]*forward.State = .{&slot.state};
        try forward.forwardRows(&self.exec, self.rows, &one, null, self.model, &.{token}, &.{true});
        if (self.drafter) |drafter| {
            try drafter.absorb(&self.exec, self.rows, &.{.{ .draft = &slot.draft.?, .roots = self.rows.residual[0..1], .tokens = &.{token}, .count = 1 }});
        }
    }

    fn stepBatch(ptr: *anyopaque, states: []const *api.State, tokens: []const u32) api.Error!void {
        const self = from(ptr);
        if (states.len == 0 or states.len > self.slots or tokens.len != states.len) return error.Malformed;
        var chats: [max_rows]*forward.State = undefined;
        var wanted: [max_rows]bool = undefined;
        for (states, chats[0..states.len], wanted[0..states.len]) |state, *to, *want| {
            const slot = slotOf(state);
            if (slot.state.pos + 1 > slot.window) return error.Full;
            to.* = &slot.state;
            want.* = true;
        }
        // A state must not take two tokens in one pass, because two rows of one chat follow each other.
        for (chats[0..states.len], 0..) |a, i| {
            for (chats[0..i]) |b| if (a == b) return error.Malformed;
        }
        try forward.forwardRows(&self.exec, self.rows, chats[0..states.len], null, self.model, tokens, wanted[0..states.len]);
        if (self.drafter) |drafter| {
            var kept: [max_rows]draft.Drafter.Absorb = undefined;
            for (states, 0..) |state, i| {
                kept[i] = .{ .draft = &slotOf(state).draft.?, .roots = self.rows.residual[i..], .tokens = tokens[i..], .count = 1 };
            }
            try drafter.absorb(&self.exec, self.rows, kept[0..states.len]);
        }
    }

    fn stepMany(ptr: *anyopaque, state: *api.State, token: u32, room: usize, out: []u32) api.Error!usize {
        const states: [1]*api.State = .{state};
        const outs: [1][]u32 = .{out};
        var accepted: [1]usize = undefined;
        try stepManyBatch(ptr, &states, &.{token}, &.{room}, &outs, &accepted);
        return accepted[0];
    }

    fn stepManyBatch(ptr: *anyopaque, states: []const *api.State, tokens: []const u32, rooms: []const usize, outs: []const []u32, accepted: []usize) api.Error!void {
        const self = from(ptr);
        const drafter = self.drafter orelse return error.Unsupported;
        const n = states.len;
        if (n == 0 or n > self.slots or tokens.len != n or rooms.len != n or outs.len != n or accepted.len != n) return error.Malformed;
        var chats: [max_rows]draft.Drafter.Chat = undefined;
        for (states, 0..) |state, i| {
            const slot = slotOf(state);
            for (states[0..i]) |other| if (other == state) return error.Malformed;
            if (slot.state.pos + 1 > slot.window) return error.Full;
            const left = slot.window - slot.state.pos - 1;
            chats[i] = .{
                .state = &slot.state,
                .spare = &slot.spare.?,
                .draft = &slot.draft.?,
                .token = tokens[i],
                .room = @min(@min(rooms[i], self.depth), left),
                .out = outs[i],
            };
        }
        if (n > 1) self.shared_passes += 1;
        try drafter.step(&self.exec, self.rows, chats[0..n], accepted);
    }

    /// The counts of the chat, and the mean times of all passes when `out` has room for them.
    fn report(ptr: *anyopaque, state: *api.State, out: []u8) []const u8 {
        const self = from(ptr);
        const d = slotOf(state).draft orelse return "";
        const counts = std.fmt.bufPrint(out, "mtp passes {d}, drafts {d}, accepted {d}", .{ d.passes, d.drafts, d.accepted }) catch return "";
        const drafter = self.drafter orelse return counts;
        const rest = out[counts.len..];
        const scale = 1e-6 / @as(f64, @floatFromInt(@max(1, d.passes)));
        var ms: [drafter.spent.len]f64 = undefined;
        for (&ms, drafter.spent) |*to, ns| to.* = @as(f64, @floatFromInt(ns)) * scale;
        const times = std.fmt.bufPrint(rest, ", ms: drafts {d:.1}, pass {d:.1}, rest {d:.1}, between {d:.1}", .{ ms[0], ms[1], ms[2], ms[3] }) catch return counts;
        var end = counts.len + times.len;
        for (std.meta.tags(forward.Part), drafter.parts) |part, ns| {
            const text = std.fmt.bufPrint(out[end..], ", {t} {d:.1}", .{ part, @as(f64, @floatFromInt(ns)) * scale }) catch break;
            end += text.len;
        }
        if (self.rows.prefetch) |p| {
            const s = p.stats();
            const text = std.fmt.bufPrint(out[end..], ", table pages asked {d}, repeated {d}, dropped {d}", .{ s.asked, s.repeated, s.dropped }) catch return out[0..end];
            end += text.len;
        }
        return out[0..end];
    }

    fn markCreate(ptr: *anyopaque, gpa: Allocator, state: *api.State) api.Error!*api.Mark {
        const self = from(ptr);
        const slot = slotOf(state);
        const saved = try gpa.create(Saved);
        errdefer gpa.destroy(saved);
        saved.* = .{ .state = try .allocWith(tables(gpa), self.model, self.config, slot.window, self.kv_format), .window = slot.window };
        errdefer saved.state.free();
        if (slot.draft != null) saved.draft = try .alloc(tables(gpa), self.config, slot.window);
        return @ptrCast(saved);
    }

    fn markDestroy(_: *anyopaque, gpa: Allocator, mark: *api.Mark) void {
        const saved = savedOf(mark);
        if (saved.draft) |*d| d.free();
        saved.state.free();
        gpa.destroy(saved);
    }

    fn markSave(ptr: *anyopaque, mark: *api.Mark, state: *api.State) void {
        const saved = savedOf(mark);
        const slot = slotOf(state);
        // After an error both states are behind, so the next pass of each fails.
        saved.state.copyWith(&from(ptr).exec, &slot.state) catch |err| std.log.err("the states of a chat did not come from the cards: {t}", .{err});
        if (saved.draft) |*d| d.copyFrom(&slot.draft.?);
    }

    fn markRestore(_: *anyopaque, mark: *api.Mark, state: *api.State) void {
        const saved = savedOf(mark);
        const slot = slotOf(state);
        slot.state.copyFrom(&saved.state);
        if (saved.draft) |*d| slot.draft.?.copyFrom(d);
    }

    fn savedOf(mark: *api.Mark) *Saved {
        return @ptrCast(@alignCast(mark));
    }

    fn copy(ptr: *anyopaque, dst: *api.State, src: *const api.State) api.Error!void {
        const from_slot: *const Slot = @ptrCast(@alignCast(src));
        const to_slot = slotOf(dst);
        if (from_slot.state.pos > to_slot.window) return error.Full;
        try to_slot.state.copyWith(&from(ptr).exec, &from_slot.state);
        if (to_slot.draft) |*d| d.copyFrom(&from_slot.draft.?);
    }

    const vtable: api.Engine.VTable = .{
        .create = create,
        .destroy = destroy,
        .reset = reset,
        .set_options = setOptions,
        .logits = logits,
        .prefill = prefill,
        .advance = advance,
        .finish = finish,
        .step = step,
        .step_batch = stepBatch,
        .step_many = stepMany,
        .mark_create = markCreate,
        .mark_destroy = markDestroy,
        .mark_save = markSave,
        .mark_restore = markRestore,
        .copy = copy,
        .step_many_batch = stepManyBatch,
        .report = report,
    };
};

/// The ids of `<think>` and `</think>`, which `Thinking` watches.
pub const think_start = "<think>";
pub const think_end = "</think>";

pub const Text = struct {
    bpe: *const tokenizer.HfBpe,
    /// The tokens that end a turn.
    stops: [2]?u32,

    pub fn init(bpe: *const tokenizer.HfBpe) Text {
        return .{ .bpe = bpe, .stops = .{ bpe.addedId("<|im_end|>"), bpe.addedId("<|endoftext|>") } };
    }

    pub fn text(self: *Text) api.Text {
        return .{
            .ptr = self,
            .vtable = &text_vtable,
            .reasoning_opens = true,
            .thinking_switch = true,
            // A token can end inside a character.
            .holdback = true,
            .dialect = .glm,
            .features = .{ .tools = false, .reasoning = true },
        };
    }

    /// The ids that open and close a thought.
    pub fn marks(self: *const Text) ?struct { start: u32, end: u32 } {
        const start = self.bpe.addedId(think_start) orelse return null;
        const end = self.bpe.addedId(think_end) orelse return null;
        return .{ .start = start, .end = end };
    }

    fn mapped(err: tokenizer.HfBpe.Error) api.TextError {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidId, error.UnknownToken => error.UnknownToken,
            else => error.Malformed,
        };
    }

    fn selfOf(ptr: *anyopaque) *const Text {
        return @ptrCast(@alignCast(ptr));
    }

    fn tokenize(ptr: *anyopaque, gpa: Allocator, source: []const u8) api.TextError![]u32 {
        return selfOf(ptr).bpe.encode(gpa, source) catch |err| return mapped(err);
    }

    fn prompt(ptr: *anyopaque, gpa: Allocator, request: api.Prompt) api.TextError![]u32 {
        const bpe = selfOf(ptr).bpe;
        switch (request.mode) {
            .raw, .completion => {
                if (request.system != null or request.prefill != null) return error.Unsupported;
                return bpe.encode(gpa, request.text) catch |err| return mapped(err);
            },
            .chat => {
                const user: chat.Message = .{ .role = .user, .content = request.text };
                const system: chat.Message = .{ .role = .system, .content = request.system orelse "" };
                const all = [_]chat.Message{ system, user };
                const messages = if (request.system != null) all[0..] else all[1..];
                const rendered = try chat.template_qwen.render(gpa, .{
                    .effort = request.effort,
                    .thinking = request.thinking,
                    .messages = messages,
                }, true);
                defer gpa.free(rendered);
                if (request.prefill) |start| {
                    const joined = try std.mem.concat(gpa, u8, &.{ rendered, start });
                    defer gpa.free(joined);
                    return bpe.encode(gpa, joined) catch |err| return mapped(err);
                }
                return bpe.encode(gpa, rendered) catch |err| return mapped(err);
            },
        }
    }

    /// A control token adds nothing unless `special` is set. The tokens that mark a thought are
    /// not control tokens of the vocabulary, so the reply scanner sees them.
    fn decodeToken(ptr: *anyopaque, id: u32, special: bool, out: *std.ArrayList(u8), gpa: Allocator) api.TextError!void {
        const bpe = selfOf(ptr).bpe;
        if (!special and bpe.isSpecial(id)) return;
        const bytes = bpe.tokenBytes(id) catch |err| return mapped(err);
        try out.appendSlice(gpa, bytes);
    }

    fn isStop(ptr: *anyopaque, id: u32) bool {
        for (selfOf(ptr).stops) |stop| {
            if (stop == id) return true;
        }
        return false;
    }

    fn render(_: *anyopaque, gpa: Allocator, conversation: chat.Conversation, generation_prompt: bool) api.TextError![]u8 {
        return chat.template_qwen.render(gpa, conversation, generation_prompt);
    }

    const text_vtable: api.Text.VTable = .{
        .tokenize = tokenize,
        .prompt = prompt,
        .decode_token = decodeToken,
        .is_stop = isStop,
        .render = render,
    };
};
