//! The multi token prediction head of Mistral 5 Nano. For the position `t` it reads the
//! embedding of the token that follows and the readout of the main model at `t`, and it
//! gives the logits of the token after that. The block has one residual stream and its own
//! sparse attention, so it keeps a cache of one entry per position.

const std = @import("std");
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const latent_moe = @import("latent_moe.zig");
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const ops = @import("ops.zig");
const sparse_mqa = @import("sparse_mqa.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = nemo.Error;

pub const Head = struct {
    gpa: std.mem.Allocator,
    weights: *const loader.MtpWeights,
    /// What it points at must outlive the head.
    exec: Context,
    dim: usize,
    eps: f32,
    sparse: sparse_mqa.State,
    moe: latent_moe.State,
    /// Replaces the routed experts of the checkpoint.
    experts: ?latent_moe.Experts = null,
    cat: []f32,
    x: []f32,
    normed: []f32,
    attn: []f32,
    resid: []f32,
    ffn_in: []f32,
    update: []f32,
    block: []f32,
    /// The block output after its norm. It feeds the output head and a chained draft.
    post: []f32,
    logits: []f32,
    scratch: []f32,

    /// The kernel scratch is sized for the workers of `exec`.
    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, weights: *const loader.MtpWeights, config: NemoConfig, max_ctx: usize) Error!Head {
        const dim: usize = config.dim;
        var sparse = try sparse_mqa.State.alloc(gpa, exec, sparse_mqa.Dims.fromConfig(config), max_ctx);
        errdefer sparse.free(gpa);
        const moe = try latent_moe.State.alloc(gpa, exec, latent_moe.Shape.fromConfig(config));
        errdefer moe.free(gpa);

        const cat = try gpa.alloc(f32, 2 * dim);
        errdefer gpa.free(cat);
        const x = try gpa.alloc(f32, dim);
        errdefer gpa.free(x);
        const normed = try gpa.alloc(f32, dim);
        errdefer gpa.free(normed);
        const attn = try gpa.alloc(f32, dim);
        errdefer gpa.free(attn);
        const resid = try gpa.alloc(f32, dim);
        errdefer gpa.free(resid);
        const ffn_in = try gpa.alloc(f32, dim);
        errdefer gpa.free(ffn_in);
        const update = try gpa.alloc(f32, dim);
        errdefer gpa.free(update);
        const block = try gpa.alloc(f32, dim);
        errdefer gpa.free(block);
        const post = try gpa.alloc(f32, dim);
        errdefer gpa.free(post);
        const logits = try gpa.alloc(f32, config.vocab_size);
        errdefer gpa.free(logits);
        const scratch = try gpa.alloc(f32, gemv.scratchLen(exec, 2 * dim));
        errdefer gpa.free(scratch);

        return .{
            .gpa = gpa,
            .weights = weights,
            .exec = exec.*,
            .dim = dim,
            .eps = config.norm_eps,
            .sparse = sparse,
            .moe = moe,
            .cat = cat,
            .x = x,
            .normed = normed,
            .attn = attn,
            .resid = resid,
            .ffn_in = ffn_in,
            .update = update,
            .block = block,
            .post = post,
            .logits = logits,
            .scratch = scratch,
        };
    }

    pub fn free(self: *Head) void {
        const gpa = self.gpa;
        gpa.free(self.scratch);
        gpa.free(self.logits);
        gpa.free(self.post);
        gpa.free(self.block);
        gpa.free(self.update);
        gpa.free(self.ffn_in);
        gpa.free(self.resid);
        gpa.free(self.attn);
        gpa.free(self.normed);
        gpa.free(self.x);
        gpa.free(self.cat);
        self.moe.free(gpa);
        self.sparse.free(gpa);
        self.* = undefined;
    }

    pub fn reset(self: *Head) void {
        self.sparse.reset();
    }

    /// Positions the cache holds.
    pub fn len(self: *const Head) usize {
        return self.sparse.len();
    }

    /// Forgets the positions from `at` on.
    pub fn truncate(self: *Head, at: usize) void {
        sparse_mqa.truncate(&self.sparse, at);
    }

    /// The block input for a position: the projection of the embedding of `token` and the
    /// normed readout `hidden`, in that order.
    fn input(self: *Head, model: *const loader.NemoModel, token: u32, hidden: []const f32) Error!void {
        const w = self.weights;
        const dim = self.dim;
        try nemo.embedRow(self.x, model, token);
        ops.rmsNorm(self.cat[0..dim], self.x, w.norm_e, self.eps);
        ops.rmsNorm(self.cat[dim..], hidden, w.norm_h, self.eps);
        try gemv.gemvTensor(&self.exec, self.x, w.linear, self.cat, self.scratch);
        ops.rmsNorm(self.normed, self.x, w.sparse.attention_norm, self.eps);
    }

    /// Stores the cache entry of the next position without running the block. `hidden` is the
    /// readout of the main model at that position and `token` is the one that follows it.
    pub fn remember(self: *Head, model: *const loader.NemoModel, token: u32, hidden: []const f32) Error!void {
        try self.input(model, token, hidden);
        try sparse_mqa.append(&self.exec, &self.sparse, &self.weights.sparse, self.normed, self.sparse.len());
    }

    /// `remember` for consecutive positions. `tokens[t]` follows the position that has the
    /// readout `hiddens[t]`. It uses the work rows of `batch`, except `hidden`, so `hiddens` may
    /// be rows of `batch.hidden`.
    pub fn rememberRows(self: *Head, model: *const loader.NemoModel, batch: *nemo_batch.Batch, tokens: []const u32, hiddens: []const []const f32) Error!void {
        const n = tokens.len;
        if (n == 0) return;
        if (hiddens.len != n or n > batch.width) return error.Malformed;
        const w = self.weights;
        const dim = self.dim;
        var cats: [nemo_batch.max_block][]const f32 = undefined;
        for (cats[0..n], batch.resid[0..n]) |*cat, row| cat.* = row[0 .. 2 * dim];
        var work: Inputs = .{ .head = self, .model = model, .batch = batch, .tokens = tokens, .hiddens = hiddens };
        self.exec.run(n, n, &work, Inputs.before);
        if (work.failed.load(.acquire)) return error.Malformed;
        try gemv.projectBlocks(&self.exec, &.{.{ .outs = batch.mixed[0..n], .tensor = w.linear, .xs = cats[0..n] }}, batch.scratch);
        self.exec.run(n, n, &work, Inputs.after);
        try sparse_mqa.appendBatch(&self.exec, &self.sparse, &batch.sparse, batch.scratch, &w.sparse, batch.normed_in[0..n], self.sparse.len());
    }

    /// The parts of `rememberRows` that each row does alone.
    const Inputs = struct {
        head: *const Head,
        model: *const loader.NemoModel,
        batch: *nemo_batch.Batch,
        tokens: []const u32,
        hiddens: []const []const f32,
        failed: std.atomic.Value(bool) = .init(false),

        fn before(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *Inputs = @ptrCast(@alignCast(ctx));
            const head = self.head;
            const dim = head.dim;
            for (first..last) |t| {
                const x = self.batch.mixed[t];
                const cat = self.batch.resid[t];
                nemo.embedRow(x, self.model, self.tokens[t]) catch return self.failed.store(true, .release);
                ops.rmsNorm(cat[0..dim], x, head.weights.norm_e, head.eps);
                ops.rmsNorm(cat[dim .. 2 * dim], self.hiddens[t], head.weights.norm_h, head.eps);
            }
        }

        fn after(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *Inputs = @ptrCast(@alignCast(ctx));
            for (self.batch.normed[first..last], self.batch.mixed[first..last]) |normed, x| {
                ops.rmsNorm(normed, x, self.head.weights.sparse.attention_norm, self.head.eps);
            }
        }
    };

    /// Runs the block for the next position, stores its cache entry, and returns the logits of
    /// the token after `token`. The slice stays valid until the next call. `post` holds the
    /// normed block output, which a chained draft passes as `hidden`.
    pub fn draft(self: *Head, model: *const loader.NemoModel, token: u32, hidden: []const f32) Error![]const f32 {
        const w = self.weights;
        const dim = self.dim;
        try self.input(model, token, hidden);
        try sparse_mqa.step(&self.exec, &self.sparse, &w.sparse, self.normed, self.sparse.len(), self.attn);
        for (self.resid, self.x, self.attn) |*r, x, a| r.* = x + a;
        ops.rmsNorm(self.ffn_in, self.resid, w.moe.ffn_norm, self.eps);

        const s = &self.moe;
        ops.rmsNorm(s.shortcut, self.x, w.moe.shortcut_pre_norm, self.eps);
        var own: latent_moe.MtpExperts = .{ .weights = w };
        try latent_moe.moeFromShortcut(&self.exec, s, w.moe, self.experts orelse own.experts(), self.ffn_in, self.update);
        for (self.block, self.update, self.resid) |*b, u, r| b.* = u + r;

        ops.rmsNorm(self.post, self.block, w.norm, self.eps);
        std.debug.assert(self.post.len == dim);
        try gemv.gemvTensor(&self.exec, self.logits, model.output, self.post, self.scratch);
        return self.logits;
    }
};
