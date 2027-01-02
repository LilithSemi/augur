//! The dense decoder behind `engine.Engine`. Each state is one chat with its own cache. A prompt
//! goes in blocks of rows, and several chats can take one token each in one pass.

const std = @import("std");
const api = @import("../engine.zig");
const gemv = @import("../gemv.zig");
const sample = @import("../sample.zig");
const Context = @import("../Context.zig").Context;
const Config = @import("Config.zig").Config;
const Weights = @import("Weights.zig").Weights;
const forward = @import("forward.zig");

const Allocator = std.mem.Allocator;

pub const Engine = struct {
    /// What these point at must outlive every state.
    exec: *const Context,
    config: *const Config,
    weights: *const Weights,
    format: forward.KvFormat,
    /// Rows of one pass. It is also the width of a block of a prompt and the most chats that
    /// step together.
    rows: u32,

    pub fn interface(self: *Engine) api.Engine {
        const c = self.config;
        var sampling: sample.Config = .{};
        if (c.temperature) |t| sampling.temperature = t;
        if (c.top_p) |p| sampling.top_p = p;
        if (c.top_k) |k| sampling.top_k = k;
        return .{
            .ptr = self,
            .vtable = &vtable,
            .info = .{
                .vocab = c.vocab,
                .context = c.context,
                .chunk_width = self.rows,
                .sampling = sampling,
                .capabilities = .{ .rewind = true, .copy = true, .batch = true, .chunked = true, .speculate = false },
            },
        };
    }

    fn from(ptr: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ptr));
    }

    fn stateOf(state: *api.State) *forward.State {
        return @ptrCast(@alignCast(state));
    }

    const Mark = struct {
        len: usize,
        logits: []f32,
    };

    fn markOf(mark: *api.Mark) *Mark {
        return @ptrCast(@alignCast(mark));
    }

    /// A shape fault cannot happen after the weights are loaded and checked.
    fn widen(err: forward.Error) api.Error {
        return switch (err) {
            error.WrongShape => error.Malformed,
            else => |e| e,
        };
    }

    fn create(ptr: *anyopaque, gpa: Allocator, window: u32) api.Error!*api.State {
        const self = from(ptr);
        const state = try gpa.create(forward.State);
        errdefer gpa.destroy(state);
        state.* = forward.State.alloc(gpa, self.exec, self.config, self.weights, window, self.format, self.rows) catch |err| return widen(err);
        return @ptrCast(state);
    }

    fn destroy(_: *anyopaque, gpa: Allocator, state: *api.State) void {
        stateOf(state).free();
        gpa.destroy(stateOf(state));
    }

    fn reset(_: *anyopaque, state: *api.State) void {
        stateOf(state).reset();
    }

    fn setOptions(_: *anyopaque, state: *api.State, options: gemv.Options) void {
        stateOf(state).setOptions(options);
    }

    fn logits(_: *anyopaque, state: *api.State) []const f32 {
        return stateOf(state).logits;
    }

    /// Feeds `ids` in blocks. The scores of the last token are ready at the end.
    fn feed(self: *Engine, state: *forward.State, ids: []const u32) api.Error!void {
        if (ids.len == 0) return error.Malformed;
        if (ids.len > state.window - state.len) return error.Full;
        for (ids) |token| if (token >= self.config.vocab) return error.Malformed;
        var list: [max_rows]forward.Row = undefined;
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(ids.len - at, self.rows);
            for (list[0..n], ids[at..][0..n], 0..) |*row, id, i| {
                row.* = .{ .state = state, .token = id, .pos = @intCast(state.len + i), .logits = at + i + 1 == ids.len };
            }
            forward.run(self.exec, self.weights, self.config, list[0..n], null) catch |err| return widen(err);
            state.len += n;
            at += n;
        }
    }

    fn prefill(ptr: *anyopaque, state: *api.State, ids: []const u32) api.Error!void {
        try from(ptr).feed(stateOf(state), ids);
    }

    fn advance(ptr: *anyopaque, state: *api.State, ids: []const u32) api.Error!void {
        try from(ptr).feed(stateOf(state), ids);
    }

    /// The scores of the last block are made by `advance` already.
    fn finish(_: *anyopaque, _: *api.State) api.Error!void {}

    fn step(ptr: *anyopaque, state: *api.State, token: u32) api.Error!void {
        try from(ptr).feed(stateOf(state), &.{token});
    }

    fn stepBatch(ptr: *anyopaque, states: []const *api.State, tokens: []const u32) api.Error!void {
        const self = from(ptr);
        var list: [max_rows]forward.Row = undefined;
        if (states.len == 0 or states.len > self.rows or states.len != tokens.len) return error.Malformed;
        for (list[0..states.len], states, tokens, 0..) |*row, state, token, i| {
            if (std.mem.indexOfScalar(*api.State, states[0..i], state) != null) return error.Malformed;
            const s = stateOf(state);
            row.* = .{ .state = s, .token = token, .pos = @intCast(s.len), .logits = true };
        }
        forward.run(self.exec, self.weights, self.config, list[0..states.len], null) catch |err| return widen(err);
        for (states) |state| stateOf(state).len += 1;
    }

    fn stepDrafts(_: *anyopaque, _: *api.State, _: u32, _: *@import("../drafts.zig").Ask) api.Error!void {
        return error.Unsupported;
    }

    fn markCreate(_: *anyopaque, gpa: Allocator, state: *api.State) api.Error!*api.Mark {
        const mark = try gpa.create(Mark);
        errdefer gpa.destroy(mark);
        mark.* = .{ .len = 0, .logits = try gpa.alloc(f32, stateOf(state).logits.len) };
        return @ptrCast(mark);
    }

    fn markDestroy(_: *anyopaque, gpa: Allocator, mark: *api.Mark) void {
        gpa.free(markOf(mark).logits);
        gpa.destroy(markOf(mark));
    }

    fn markSave(_: *anyopaque, mark: *api.Mark, state: *api.State) void {
        const m = markOf(mark);
        m.len = stateOf(state).len;
        @memcpy(m.logits, stateOf(state).logits);
    }

    /// Keys and values past the saved length are written again by the next tokens.
    fn markRestore(_: *anyopaque, mark: *api.Mark, state: *api.State) void {
        const m = markOf(mark);
        stateOf(state).len = m.len;
        @memcpy(stateOf(state).logits, m.logits);
    }

    fn copy(_: *anyopaque, dst: *api.State, src: *const api.State) api.Error!void {
        const from_state: *const forward.State = @ptrCast(@alignCast(src));
        if (stateOf(dst).window < from_state.len) return error.Full;
        stateOf(dst).copyFrom(from_state);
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
        .step_drafts = stepDrafts,
        .mark_create = markCreate,
        .mark_destroy = markDestroy,
        .mark_save = markSave,
        .mark_restore = markRestore,
        .copy = copy,
    };
};

/// Largest `rows` of an engine, for the lists on the stack.
pub const max_rows = 512;
