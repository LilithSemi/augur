//! The GLM-5.3 Flash model behind `engine.Engine`, and its GGUF tokenizer behind `engine.Text`.
//!
//! Every method calls the `hybrid` function the command line and the server called before,
//! with the same arguments in the same order.

const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const engine = @import("engine.zig");
const hybrid = @import("hybrid.zig");
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;

const Allocator = std.mem.Allocator;

pub const Glm = struct {
    shape: hybrid.Shape,
    weights: hybrid.Weights,
    gpa: Allocator,
    /// Copied into every state, so what it points at must outlive them.
    exec: Context,
    context: u64,
    chunk_width: u32,
    /// Room for batched prefill and batched decode, made by the first call that needs it so a
    /// run that never prefills in chunks does not pay for it.
    chunk: ?hybrid.Chunk = null,

    /// `chunk_width` of zero leaves out the chunk, and every prefill then feeds one token at
    /// a time.
    pub fn init(
        gpa: Allocator,
        exec: Context,
        shape: hybrid.Shape,
        weights: hybrid.Weights,
        context: u64,
        chunk_width: u32,
    ) Glm {
        return .{
            .shape = shape,
            .weights = weights,
            .gpa = gpa,
            .exec = exec,
            .context = context,
            .chunk_width = chunk_width,
        };
    }

    pub fn deinit(self: *Glm) void {
        if (self.chunk) |*chunk| chunk.free(self.gpa);
        self.* = undefined;
    }

    fn ensureChunk(self: *Glm) hybrid.Error!*hybrid.Chunk {
        if (self.chunk == null) self.chunk = try hybrid.Chunk.alloc(self.gpa, &self.exec, self.shape, self.weights, self.chunk_width);
        return &self.chunk.?;
    }

    pub fn interface(self: *Glm) engine.Engine {
        const width = self.chunk_width;
        return .{
            .ptr = self,
            .vtable = &vtable,
            .info = .{
                .vocab = self.shape.vocab,
                .context = self.context,
                .chunk_width = width,
                .capabilities = .{ .rewind = true, .copy = false, .batch = width > 0, .chunked = width > 0, .speculate = false },
            },
        };
    }

    /// The model state behind a handle, for the diagnostics that read model internals.
    pub fn concrete(state: *engine.State) *hybrid.State {
        return @ptrCast(@alignCast(state));
    }

    fn handle(state: *hybrid.State) *engine.State {
        return @ptrCast(state);
    }

    fn from(ptr: *anyopaque) *Glm {
        return @ptrCast(@alignCast(ptr));
    }

    fn create(ptr: *anyopaque, gpa: Allocator, window: u32) engine.Error!*engine.State {
        const self = from(ptr);
        const state = try gpa.create(hybrid.State);
        errdefer gpa.destroy(state);
        state.* = try hybrid.State.alloc(gpa, &self.exec, self.shape, self.weights, window);
        return handle(state);
    }

    fn destroy(_: *anyopaque, gpa: Allocator, state: *engine.State) void {
        const model = concrete(state);
        model.free(gpa);
        gpa.destroy(model);
    }

    fn reset(_: *anyopaque, state: *engine.State) void {
        concrete(state).reset();
    }

    fn setOptions(_: *anyopaque, state: *engine.State, options: gemv.Options) void {
        concrete(state).setOptions(options);
    }

    fn logits(_: *anyopaque, state: *engine.State) []const f32 {
        return concrete(state).logits;
    }

    fn prefill(ptr: *anyopaque, state: *engine.State, ids: []const u32) engine.Error!void {
        const self = from(ptr);
        if (self.chunk_width > 1) return hybrid.prefillChunked(concrete(state), try self.ensureChunk(), ids, self.shape, self.weights);
        return hybrid.prefill(concrete(state), ids, self.shape, self.weights);
    }

    fn advance(ptr: *anyopaque, state: *engine.State, ids: []const u32) engine.Error!void {
        const self = from(ptr);
        return hybrid.advanceChunk(concrete(state), try self.ensureChunk(), ids, self.shape, self.weights);
    }

    fn finish(ptr: *anyopaque, state: *engine.State) engine.Error!void {
        const self = from(ptr);
        const model = concrete(state);
        return gemv.gemvTensor(&model.exec, model.logits, self.weights.lm_head, model.x, model.head_scratch);
    }

    fn step(ptr: *anyopaque, state: *engine.State, token: u32) engine.Error!void {
        const self = from(ptr);
        return hybrid.forward(concrete(state), token, self.shape, self.weights);
    }

    fn stepBatch(ptr: *anyopaque, states: []const *engine.State, tokens: []const u32) engine.Error!void {
        const self = from(ptr);
        const chunk = try self.ensureChunk();
        const owners = chunk.owners[0..states.len];
        for (owners, states) |*owner, state| owner.* = concrete(state);
        try hybrid.advanceBatch(owners, chunk, tokens, self.shape, self.weights);
        try hybrid.batchLogits(owners, chunk, self.shape, self.weights);
    }

    fn stepDrafts(_: *anyopaque, _: *engine.State, _: u32, _: *@import("drafts.zig").Ask) engine.Error!void {
        return error.Unsupported;
    }

    fn markCreate(_: *anyopaque, gpa: Allocator, state: *engine.State) engine.Error!*engine.Mark {
        const snapshot = try gpa.create(hybrid.Snapshot);
        errdefer gpa.destroy(snapshot);
        snapshot.* = try hybrid.Snapshot.alloc(gpa, concrete(state));
        return @ptrCast(snapshot);
    }

    fn snapshotOf(mark: *engine.Mark) *hybrid.Snapshot {
        return @ptrCast(@alignCast(mark));
    }

    fn markDestroy(_: *anyopaque, gpa: Allocator, mark: *engine.Mark) void {
        const snapshot = snapshotOf(mark);
        snapshot.free(gpa);
        gpa.destroy(snapshot);
    }

    fn markSave(_: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        snapshotOf(mark).save(concrete(state));
    }

    fn markRestore(_: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        snapshotOf(mark).restore(concrete(state));
    }

    fn copy(_: *anyopaque, _: *engine.State, _: *const engine.State) engine.Error!void {
        return error.Unsupported;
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

/// Whether a token ends the turn. This model ends an assistant turn with `eot`, which is the
/// `<|user|>` token, so checking end of sequence alone never stops. Some GGUFs leave out the
/// end ids, so the text of the token is checked as well.
pub fn isStop(vocab: *const tokenizer.Vocab, token: u32) bool {
    inline for (.{ vocab.specials.eos, vocab.specials.eot, vocab.specials.eom }) |maybe| {
        if (maybe) |id| {
            if (token == id) return true;
        }
    }
    const text = vocab.textOf(token) catch return false;
    inline for (.{
        "<|endoftext|>",
        "<|endofturn|>",
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|end|>",
    }) |marker| {
        if (std.mem.eql(u8, text, marker)) return true;
    }
    return false;
}

pub const GlmText = struct {
    vocab: *const tokenizer.Vocab,
    encoder: *const tokenizer.Encoder,
    markers: tokenizer.special.Markers,

    pub fn init(gpa: Allocator, vocab: *const tokenizer.Vocab, encoder: *const tokenizer.Encoder) tokenizer.Error!GlmText {
        return .{
            .vocab = vocab,
            .encoder = encoder,
            .markers = try tokenizer.special.Markers.init(gpa, vocab),
        };
    }

    pub fn deinit(self: *GlmText, gpa: Allocator) void {
        self.markers.deinit(gpa);
        self.* = undefined;
    }

    pub fn text(self: *GlmText) engine.Text {
        return .{ .ptr = self, .vtable = &text_vtable, .reasoning_opens = true, .features = .{ .tools = true, .reasoning = true } };
    }

    fn from(ptr: *anyopaque) *GlmText {
        return @ptrCast(@alignCast(ptr));
    }

    fn tokenize(ptr: *anyopaque, gpa: Allocator, source: []const u8) engine.TextError![]u32 {
        const self = from(ptr);
        return tokenizer.special.encode(gpa, self.encoder, self.markers, source);
    }

    fn decodeToken(ptr: *anyopaque, id: u32, special: bool, out: *std.ArrayList(u8), gpa: Allocator) engine.TextError!void {
        return from(ptr).vocab.decodeToken(id, special, out, gpa);
    }

    fn isStopToken(ptr: *anyopaque, id: u32) bool {
        return isStop(from(ptr).vocab, id);
    }

    fn render(_: *anyopaque, gpa: Allocator, conversation: chat.Conversation, generation_prompt: bool) engine.TextError![]u8 {
        return chat.template.render(gpa, conversation, generation_prompt);
    }

    /// The chat form opens a system block with the reasoning effort and ends in `<think>`, so
    /// the model starts inside its reasoning. Without both it answers with junk:
    ///
    ///     [gMASK]<sop><|system|>Reasoning Effort: Max<|user|>...<|assistant|><think>
    fn prompt(ptr: *anyopaque, gpa: Allocator, request: engine.Prompt) engine.TextError![]u32 {
        const self = from(ptr);
        if (request.system != null and request.mode != .chat) return error.Unsupported;
        switch (request.mode) {
            .raw => return self.encoder.encode(gpa, request.text, false),
            .completion => return self.plain(gpa, request, false),
            .chat => if (request.system) |system| return self.withSystem(gpa, request, system) else return self.plain(gpa, request, true),
        }
    }

    fn plain(self: *GlmText, gpa: Allocator, request: engine.Prompt, in_chat: bool) engine.TextError![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);

        if (self.vocab.specials.bos) |bos| try out.append(gpa, bos);
        try self.appendSpecial(&out, gpa, "<sop>");
        if (in_chat) {
            try self.appendSpecial(&out, gpa, "<|system|>");
            try self.appendText(&out, gpa, effortLine(request.effort orelse .max));
            try self.appendSpecial(&out, gpa, "<|user|>");
        }
        try self.appendText(&out, gpa, request.text);
        if (in_chat) {
            try self.appendSpecial(&out, gpa, "<|assistant|>");
            try self.appendSpecial(&out, gpa, "<think>");
        }
        if (request.prefill) |said| try self.appendText(&out, gpa, said);
        return out.toOwnedSlice(gpa);
    }

    fn withSystem(self: *GlmText, gpa: Allocator, request: engine.Prompt, system: []const u8) engine.TextError![]u32 {
        const rendered = try chat.template.render(gpa, .{
            .messages = &.{
                .{ .role = .system, .content = system },
                .{ .role = .user, .content = request.text },
            },
            .effort = request.effort,
        }, true);
        defer gpa.free(rendered);
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        const ids = try tokenizer.special.encode(gpa, self.encoder, self.markers, rendered);
        defer gpa.free(ids);
        try out.appendSlice(gpa, ids);
        if (request.prefill) |said| try self.appendText(&out, gpa, said);
        return out.toOwnedSlice(gpa);
    }

    fn appendText(self: *GlmText, out: *std.ArrayList(u32), gpa: Allocator, source: []const u8) engine.TextError!void {
        const ids = try self.encoder.encode(gpa, source, false);
        defer gpa.free(ids);
        try out.appendSlice(gpa, ids);
    }

    fn appendSpecial(self: *GlmText, out: *std.ArrayList(u32), gpa: Allocator, name: []const u8) engine.TextError!void {
        for (self.vocab.texts, 0..) |candidate, id| {
            if (std.mem.eql(u8, candidate, name)) return out.append(gpa, @intCast(id));
        }
    }

    const text_vtable: engine.Text.VTable = .{
        .tokenize = tokenize,
        .prompt = prompt,
        .decode_token = decodeToken,
        .is_stop = isStopToken,
        .render = render,
    };
};

fn effortLine(effort: chat.Effort) []const u8 {
    return switch (effort) {
        .low => "Reasoning Effort: Low",
        .high => "Reasoning Effort: High",
        .max => "Reasoning Effort: Max",
    };
}
