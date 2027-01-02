//! The DeepSeek V4.1 Flash model behind `engine.Engine`, and its tokenizer behind `engine.Text`.

const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const engine = @import("engine.zig");
const deepseek = @import("deepseek.zig");
const gemv = @import("gemv.zig");
const loader = @import("deepseek_loader.zig");
const experts = @import("deepseek_experts.zig");
const Context = @import("Context.zig").Context;
const DeepseekConfig = @import("DeepseekConfig.zig").DeepseekConfig;

const Allocator = std.mem.Allocator;

/// Prompt tokens in one pass unless told otherwise.
pub const default_width = 256;
/// A token of a pass takes about 1 MiB.
pub const max_width = 4096;

pub const Deepseek = struct {
    gpa: Allocator,
    /// What it points at must outlive every state.
    exec: Context,
    config: *const DeepseekConfig,
    model: *const loader.Model,
    kernels: ?*const experts.Kernels = null,
    /// The most tokens in one pass.
    width: u32 = default_width,
    /// All states share it, because one pass runs at a time.
    pass: ?deepseek.Pass = null,

    pub fn deinit(self: *Deepseek) void {
        if (self.pass) |*pass| pass.free();
        self.pass = null;
    }

    /// The pass, with room for states of `window` positions. No other pass may run.
    pub fn reserve(self: *Deepseek, window: usize) deepseek.Error!*deepseek.Pass {
        if (self.pass == null or self.pass.?.window < window) {
            const wider = try deepseek.Pass.alloc(self.gpa, &self.exec, self.config, self.width, window);
            self.deinit();
            self.pass = wider;
            self.pass.?.kernels = self.kernels;
        }
        return &self.pass.?;
    }

    pub fn interface(self: *Deepseek) engine.Engine {
        return .{
            .ptr = self,
            .vtable = &vtable,
            .info = .{
                .vocab = self.config.vocab,
                .context = self.config.context,
                .chunk_width = self.width,
                .sampling = .{ .temperature = 1, .top_p = 1, .top_k = 0 },
                .capabilities = .{ .rewind = true, .copy = true, .batch = true, .chunked = true, .speculate = false },
            },
        };
    }

    fn from(ptr: *anyopaque) *Deepseek {
        return @ptrCast(@alignCast(ptr));
    }

    fn stateOf(state: *engine.State) *deepseek.State {
        return @ptrCast(@alignCast(state));
    }

    fn markOf(mark: *engine.Mark) *deepseek.Mark {
        return @ptrCast(@alignCast(mark));
    }

    fn create(ptr: *anyopaque, gpa: Allocator, window: u32) engine.Error!*engine.State {
        const self = from(ptr);
        _ = try self.reserve(window);
        const state = try gpa.create(deepseek.State);
        errdefer gpa.destroy(state);
        state.* = try deepseek.State.alloc(gpa, self.config, window);
        return @ptrCast(state);
    }

    fn destroy(_: *anyopaque, gpa: Allocator, state: *engine.State) void {
        stateOf(state).free();
        gpa.destroy(stateOf(state));
    }

    fn reset(_: *anyopaque, state: *engine.State) void {
        stateOf(state).reset();
    }

    fn setOptions(_: *anyopaque, _: *engine.State, _: gemv.Options) void {}

    fn logits(_: *anyopaque, state: *engine.State) []const f32 {
        return stateOf(state).logits;
    }

    fn prefill(ptr: *anyopaque, state: *engine.State, ids: []const u32) engine.Error!void {
        const self = from(ptr);
        _ = try deepseek.prefill(&self.pass.?, stateOf(state), self.model, ids);
    }

    fn step(ptr: *anyopaque, state: *engine.State, token: u32) engine.Error!void {
        const self = from(ptr);
        _ = try deepseek.forward(&self.pass.?, stateOf(state), self.model, token);
    }

    fn advance(ptr: *anyopaque, state: *engine.State, ids: []const u32) engine.Error!void {
        const self = from(ptr);
        return self.pass.?.advance(stateOf(state), self.model, ids);
    }

    fn finish(ptr: *anyopaque, state: *engine.State) engine.Error!void {
        const self = from(ptr);
        return self.pass.?.finish(&.{stateOf(state)}, self.model);
    }

    fn stepBatch(ptr: *anyopaque, states: []const *engine.State, tokens: []const u32) engine.Error!void {
        const self = from(ptr);
        return self.pass.?.step(@ptrCast(states), self.model, tokens);
    }

    fn stepDrafts(_: *anyopaque, _: *engine.State, _: u32, _: *@import("drafts.zig").Ask) engine.Error!void {
        return error.Unsupported;
    }

    fn markCreate(_: *anyopaque, gpa: Allocator, state: *engine.State) engine.Error!*engine.Mark {
        const mark = try gpa.create(deepseek.Mark);
        errdefer gpa.destroy(mark);
        mark.* = try .alloc(gpa, stateOf(state));
        return @ptrCast(mark);
    }

    fn markDestroy(_: *anyopaque, gpa: Allocator, mark: *engine.Mark) void {
        markOf(mark).free(gpa);
        gpa.destroy(markOf(mark));
    }

    fn markSave(_: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        markOf(mark).save(stateOf(state));
    }

    fn markRestore(_: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        markOf(mark).restore(stateOf(state));
    }

    fn copy(_: *anyopaque, dst: *engine.State, src: *const engine.State) engine.Error!void {
        stateOf(dst).copyFrom(@ptrCast(@alignCast(src)));
    }

    const vtable: engine.Engine.VTable = .{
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

pub const DeepseekText = struct {
    vocab: *const tokenizer.Vocab,
    encoder: *const tokenizer.Encoder,
    markers: tokenizer.special.Markers,

    pub fn init(gpa: Allocator, vocab: *const tokenizer.Vocab, encoder: *const tokenizer.Encoder) tokenizer.Error!DeepseekText {
        return .{ .vocab = vocab, .encoder = encoder, .markers = try .init(gpa, vocab) };
    }

    pub fn deinit(self: *DeepseekText, gpa: Allocator) void {
        self.markers.deinit(gpa);
        self.* = undefined;
    }

    pub fn text(self: *DeepseekText) engine.Text {
        return .{
            .ptr = self,
            .vtable = &vtable,
            .features = .{ .tools = true, .reasoning = true },
            .reasoning_opens = true,
            .dialect = .deepseek,
            .holdback = true,
        };
    }

    fn from(ptr: *anyopaque) *DeepseekText {
        return @ptrCast(@alignCast(ptr));
    }

    fn tokenize(ptr: *anyopaque, gpa: Allocator, source: []const u8) engine.TextError![]u32 {
        const self = from(ptr);
        return tokenizer.special.encode(gpa, self.encoder, self.markers, source);
    }

    fn prompt(ptr: *anyopaque, gpa: Allocator, request: engine.Prompt) engine.TextError![]u32 {
        if (request.system != null and request.mode != .chat) return error.Unsupported;
        const system: chat.Message = .{ .role = .system, .content = request.system orelse "" };
        const all = [_]chat.Message{ system, .{ .role = .user, .content = request.text } };
        const body = switch (request.mode) {
            .raw => try gpa.dupe(u8, request.text),
            .completion => try std.mem.concat(gpa, u8, &.{ chat.template_deepseek.start, request.text }),
            .chat => try chat.template_deepseek.render(gpa, .{
                .messages = if (request.system != null) &all else all[1..],
                .effort = request.effort,
            }, true),
        };
        defer gpa.free(body);
        const whole = try std.mem.concat(gpa, u8, &.{ body, request.prefill orelse "" });
        defer gpa.free(whole);
        return tokenize(ptr, gpa, whole);
    }

    fn decodeToken(ptr: *anyopaque, id: u32, special: bool, out: *std.ArrayList(u8), gpa: Allocator) engine.TextError!void {
        return from(ptr).vocab.decodeToken(id, special, out, gpa);
    }

    fn isStop(ptr: *anyopaque, id: u32) bool {
        return id == from(ptr).vocab.specials.eos;
    }

    fn render(_: *anyopaque, gpa: Allocator, conversation: chat.Conversation, generation_prompt: bool) engine.TextError![]u8 {
        return chat.template_deepseek.render(gpa, conversation, generation_prompt);
    }

    const vtable: engine.Text.VTable = .{
        .tokenize = tokenize,
        .prompt = prompt,
        .decode_token = decodeToken,
        .is_stop = isStop,
        .render = render,
    };
};
