//! The next token prediction head, block 45 of the checkpoint.
//!
//! It predicts the token AFTER the one the main stack just predicted, from the main stack's
//! own residual plus the embedding of that predicted token. Its purpose is speculative
//! decoding: a draft it gets right is a token the main stack never has to spend a pass on,
//! and a draft it gets wrong costs only the verification, because the main stack's own answer
//! is always the one that is kept. Being wrong is therefore slow, never incorrect.
//!
//! The structure follows the multi token prediction module of the DeepSeek-V3 report, which
//! is what the tensor names say: `nextn.enorm`, `nextn.hnorm` and `nextn.eh_proj` around a
//! plain decoder block, then `nextn.shared_head_norm` before the head the main stack shares.
//!
//!     h = eh_proj . concat(hnorm(residual), enorm(embed(token)))
//!     h = h + attention(attn_norm(h))
//!     h = h + feed_forward(h)
//!     logits = head(shared_head_norm(h))
//!
//! Unlike every layer of the main stack this block carries no hyper-connection weights, so
//! its residual is the ordinary kind.

const std = @import("std");
const ops = @import("ops.zig");
const mla = @import("mla.zig");
const indexer = @import("indexer.zig");
const block = @import("block.zig");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const augur_weights = @import("augur-weights");

const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error;

pub const Shape = struct {
    hidden: u32,
    norm_eps: f32,
    rms_eps: f32,
};

pub const Weights = struct {
    shape: Shape,
    enorm: []const f32,
    hnorm: []const f32,
    eh_proj: Tensor,
    head_norm: []const f32,

    attn_norm: []const f32,
    mla_shape: mla.Shape,
    mla_weights: mla.Weights,
    index_shape: indexer.Shape,
    index_weights: indexer.Weights,

    mlp_weights: block.SparseFfn,
    mlp_params: block.MoeParams,
};

pub const State = struct {
    /// The two normed halves, laid out end to end so the projection reads one vector.
    joined: []f32,
    x: []f32,
    attn_out: []f32,
    mlp_out: []f32,
    embedded: []f32,
    scratch: []f32,

    q_a: []f32,
    selected: []i32,
    mla_state: mla.State,
    index_state: indexer.State,
    mlp_scratch: block.SparseScratch,
    /// What it points at must outlive the state.
    exec: Context,
    // Enabled only during profiled decode, after prefill.
    draft_head_ns: ?u64 = null,

    pub fn alloc(
        gpa: std.mem.Allocator,
        exec: *const Context,
        shape: Shape,
        weights: Weights,
        capacity: u32,
    ) Error!State {
        const hidden = @as(usize, shape.hidden);
        if (weights.mlp_weights.gate_exps.dims.len != 3) return error.Malformed;
        const ffn = std.math.cast(usize, weights.mlp_weights.gate_exps.dims[1]) orelse
            return error.Malformed;
        const experts = std.math.cast(usize, weights.mlp_weights.gate_exps.dims[0]) orelse
            return error.Malformed;

        const joined = try gpa.alloc(f32, 2 * hidden);
        errdefer gpa.free(joined);
        const x = try gpa.alloc(f32, hidden);
        errdefer gpa.free(x);
        const attn_out = try gpa.alloc(f32, hidden);
        errdefer gpa.free(attn_out);
        const mlp_out = try gpa.alloc(f32, hidden);
        errdefer gpa.free(mlp_out);
        const embedded = try gpa.alloc(f32, hidden);
        errdefer gpa.free(embedded);
        const scratch = try gpa.alloc(f32, gemv_mod.scratchLen(exec, 2 * hidden));
        errdefer gpa.free(scratch);
        const q_a = try gpa.alloc(f32, @as(usize, weights.mla_shape.q_lora_rank));
        errdefer gpa.free(q_a);

        const kpool = @as(usize, weights.index_shape.index_kpool);
        const select_k = @as(usize, weights.index_shape.index_topk / weights.index_shape.index_kpool);
        const selected = try gpa.alloc(i32, (kpool - 1) + select_k * kpool);
        errdefer gpa.free(selected);

        var mla_state = try mla.State.alloc(gpa, exec, weights.mla_shape, capacity);
        errdefer mla_state.free(gpa);
        var index_state = try indexer.State.alloc(gpa, exec, weights.index_shape, capacity);
        errdefer index_state.free(gpa);
        const mlp_scratch = try block.SparseScratch.alloc(
            gpa,
            exec,
            hidden,
            ffn,
            experts,
            @as(usize, weights.mlp_params.router.top_k),
        );

        return .{
            .joined = joined,
            .x = x,
            .attn_out = attn_out,
            .mlp_out = mlp_out,
            .embedded = embedded,
            .scratch = scratch,
            .q_a = q_a,
            .selected = selected,
            .mla_state = mla_state,
            .index_state = index_state,
            .mlp_scratch = mlp_scratch,
            .exec = exec.*,
        };
    }

    pub fn free(self: *State, gpa: std.mem.Allocator) void {
        self.mlp_scratch.free(gpa);
        self.index_state.free(gpa);
        self.mla_state.free(gpa);
        gpa.free(self.selected);
        gpa.free(self.q_a);
        gpa.free(self.scratch);
        gpa.free(self.embedded);
        gpa.free(self.mlp_out);
        gpa.free(self.attn_out);
        gpa.free(self.x);
        gpa.free(self.joined);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.mla_state.reset();
        self.index_state.reset();
    }
};

/// Drafts the token after `token`, from the main stack's residual at the position that
/// predicted it. Writes the draft's logits into `logits`.
pub fn draft(
    logits: []f32,
    state: *State,
    residual: []const f32,
    token: u32,
    shape: Shape,
    weights: Weights,
    embed: Tensor,
    head: Tensor,
    head_scratch: []f32,
) Error!void {
    try projectInput(state, residual, token, shape, weights, embed);
    const idx = &state.index_state;
    if (idx.len >= idx.capacity or state.mla_state.len >= state.mla_state.capacity) return error.Malformed;
    const dim: usize = weights.index_shape.index_head_dim;
    const start = idx.len * dim;
    const split = try gemv_mod.projectSplit(
        &state.exec,
        &.{ state.q_a, state.mla_state.c_kv_debug, idx.k_history[start..][0..dim], idx.gate_history[start..][0..dim] },
        &.{ weights.mla_weights.w_q_a, weights.mla_weights.w_kv_a, weights.index_weights.w_k, weights.index_weights.w_gate },
        state.attn_out,
    );
    if (!split) try gemv_mod.gemvTensor(&state.exec, state.q_a, weights.mla_weights.w_q_a, state.attn_out, state.scratch);
    ops.rmsNorm(state.q_a, state.q_a, weights.mla_weights.ln_q_a, weights.mla_shape.eps);
    try (if (split) &indexer.selectProjected else &indexer.selectPositions)(
        &state.exec,
        state.selected,
        &state.index_state,
        state.attn_out,
        state.q_a,
        weights.index_shape,
        weights.index_weights,
    );
    try mla.stepWithProjections(
        &state.exec,
        state.mlp_out,
        &state.mla_state,
        state.attn_out,
        weights.mla_shape,
        weights.mla_weights,
        state.selected,
        state.q_a,
        split,
    );
    for (state.x, state.mlp_out) |*acc, v| acc.* += v;

    try block.sparseFfn(
        &state.exec,
        state.mlp_out,
        state.x,
        weights.mlp_weights,
        weights.mlp_params,
        state.mlp_scratch,
    );
    for (state.x, state.mlp_out) |*acc, v| acc.* += v;

    ops.rmsNorm(state.attn_out, state.x, weights.head_norm, shape.rms_eps);
    const profile = @import("profile.zig");
    const at = if (state.draft_head_ns != null) profile.now() else 0;
    try gemv_mod.gemvTensor(&state.exec, logits, head, state.attn_out, head_scratch);
    if (state.draft_head_ns) |*ns| ns.* += profile.now() - at;
}

/// One row of the embedding table, dequantized.
fn embedRow(out: []f32, embed: Tensor, token: u32, hidden: usize) Error!void {
    if (embed.dims.len != 2) return error.Malformed;
    const cols = std.math.cast(usize, embed.dims[1]) orelse return error.Malformed;
    if (cols != hidden) return error.Malformed;

    const row_bytes_u64 = try augur_weights.quant.rowBytes(embed.quant, cols);
    const row_bytes = std.math.cast(usize, row_bytes_u64) orelse return error.Malformed;
    const at = std.math.mul(usize, @as(usize, token), row_bytes) catch return error.Malformed;
    const end = std.math.add(usize, at, row_bytes) catch return error.Malformed;
    if (end > embed.data.len) return error.Malformed;

    return augur_weights.quant.dequantize(embed.quant, embed.data[at..end], out);
}

fn projectInput(state: *State, residual: []const f32, token: u32, shape: Shape, weights: Weights, embed: Tensor) Error!void {
    const hidden = @as(usize, shape.hidden);
    std.debug.assert(residual.len == hidden);

    try embedRow(state.embedded, embed, token, hidden);
    ops.rmsNorm(state.joined[0..hidden], state.embedded, weights.enorm, shape.norm_eps);
    ops.rmsNorm(state.joined[hidden..], residual, weights.hnorm, shape.norm_eps);
    try gemv_mod.gemvTensor(&state.exec, state.x, weights.eh_proj, state.joined, state.scratch);

    // A plain pre-norm residual: this block carries no hyper-connection weights.
    ops.rmsNorm(state.attn_out, state.x, weights.attn_norm, shape.norm_eps);
}

/// A known token only needs the state read by future drafts. Its query,
/// attention output, experts and language head cannot affect that state.
pub fn remember(state: *State, residual: []const f32, token: u32, weights: Weights, embed: Tensor) Error!void {
    const cache = &state.mla_state;
    if (cache.len >= cache.capacity or state.index_state.len >= state.index_state.capacity) return error.Malformed;
    try projectInput(state, residual, token, weights.shape, weights, embed);
    const rank: usize = weights.mla_shape.kv_lora_rank;
    const row = cache.cache[cache.len * rank ..][0..rank];
    try gemv_mod.gemvTensor(&state.exec, row, weights.mla_weights.w_kv_a, state.attn_out, state.scratch);
    ops.rmsNorm(row, row, weights.mla_weights.ln_kv_a, weights.mla_shape.eps);
    try indexer.appendHistory(&state.exec, &state.index_state, state.attn_out, weights.index_shape, weights.index_weights, false);
    cache.len += 1;
}
