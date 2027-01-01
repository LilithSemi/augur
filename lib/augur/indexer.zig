const std = @import("std");
const ops = @import("ops.zig");
const augur_weights = @import("augur-weights");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error;

pub const Shape = struct {
    hidden: u32,
    q_lora_rank: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_kpool: u32,
    index_topk: u32,
    eps: f32,
    w_scale: f32,
};

pub const Weights = struct {
    w_q_b_idx: Tensor,
    w_k: Tensor,
    k_norm_w: []const f32,
    k_norm_b: []const f32,
    w_weights: []const f32,
    w_gate: Tensor,
    ape: []const f32,
};

pub const State = struct {
    k_history: []f32,
    gate_history: []f32,
    len: usize,
    capacity: usize,

    kpool: usize,
    select_k: usize,
    n_pools: usize,
    chosen_len: usize,

    scratch: []f32,

    q_idx_debug: []f32,
    w_debug: []f32,
    pooled_debug: []f32,
    pool_weights_debug: []f32,
    logits_debug: []f32,
    chosen_debug: []u32,

    pool_used_scratch: []bool,
    pool_a_scratch: []f32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, shape: Shape, capacity: u32) Error!State {
        if (shape.hidden == 0 or shape.index_n_heads == 0 or shape.index_head_dim == 0 or
            shape.index_kpool == 0 or shape.index_topk == 0 or capacity == 0)
        {
            return error.Malformed;
        }
        if (shape.index_topk % shape.index_kpool != 0) return error.Malformed;

        const heads = @as(usize, shape.index_n_heads);
        const di = @as(usize, shape.index_head_dim);
        const kpool = @as(usize, shape.index_kpool);
        const select_k = @as(usize, shape.index_topk / shape.index_kpool);
        const cap = @as(usize, capacity);
        const hidden = @as(usize, shape.hidden);
        const q_lora = @as(usize, shape.q_lora_rank);

        const qidx_len = std.math.mul(usize, heads, di) catch return error.Malformed;
        const history_len = std.math.mul(usize, cap, di) catch return error.Malformed;
        const max_pools = cap / kpool;
        const pooled_len = std.math.mul(usize, max_pools, di) catch return error.Malformed;
        const pool_weights_len = std.math.mul(usize, pooled_len, kpool) catch return error.Malformed;

        const k_history_buf = try allocator.alloc(f32, history_len);
        errdefer allocator.free(k_history_buf);

        const gate_history_buf = try allocator.alloc(f32, history_len);
        errdefer allocator.free(gate_history_buf);

        // Widest matrix multiplied here is hidden -> heads*head_dim (w_q_b_idx's
        // columns cap out at q_lora, but w_k, w_gate and w_weights all read hidden).
        const scratch_cols = @max(hidden, q_lora);
        const scratch_buf = try allocator.alloc(f32, gemv_mod.scratchLen(exec, scratch_cols));
        errdefer allocator.free(scratch_buf);

        const q_idx_buf = try allocator.alloc(f32, qidx_len);
        errdefer allocator.free(q_idx_buf);

        const w_buf = try allocator.alloc(f32, heads);
        errdefer allocator.free(w_buf);

        const pooled_buf = try allocator.alloc(f32, pooled_len);
        errdefer allocator.free(pooled_buf);

        const pool_weights_buf = try allocator.alloc(f32, pool_weights_len);
        errdefer allocator.free(pool_weights_buf);

        const logits_buf = try allocator.alloc(f32, max_pools);
        errdefer allocator.free(logits_buf);

        const chosen_buf = try allocator.alloc(u32, select_k);
        errdefer allocator.free(chosen_buf);

        const used_buf = try allocator.alloc(bool, max_pools);
        errdefer allocator.free(used_buf);

        const a_scratch_buf = try allocator.alloc(f32, kpool);
        errdefer allocator.free(a_scratch_buf);

        return .{
            .k_history = k_history_buf,
            .gate_history = gate_history_buf,
            .len = 0,
            .capacity = cap,
            .kpool = kpool,
            .select_k = select_k,
            .n_pools = 0,
            .chosen_len = 0,
            .scratch = scratch_buf,
            .q_idx_debug = q_idx_buf,
            .w_debug = w_buf,
            .pooled_debug = pooled_buf,
            .pool_weights_debug = pool_weights_buf,
            .logits_debug = logits_buf,
            .chosen_debug = chosen_buf,
            .pool_used_scratch = used_buf,
            .pool_a_scratch = a_scratch_buf,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        allocator.free(self.k_history);
        allocator.free(self.gate_history);
        allocator.free(self.scratch);
        allocator.free(self.q_idx_debug);
        allocator.free(self.w_debug);
        allocator.free(self.pooled_debug);
        allocator.free(self.pool_weights_debug);
        allocator.free(self.logits_debug);
        allocator.free(self.chosen_debug);
        allocator.free(self.pool_used_scratch);
        allocator.free(self.pool_a_scratch);
    }

    pub fn reset(self: *State) void {
        self.len = 0;
        self.n_pools = 0;
        self.chosen_len = 0;
    }
};

// Pools the tokens of one just-closed pool: for each channel the softmax runs
// down the pool axis over gate plus positional bias, then weights the keys.
fn closePool(state: *State, ape: []const f32, pool: usize, di: usize) void {
    const kpool = state.kpool;
    const pool_base = pool * kpool;
    const a = state.pool_a_scratch[0..kpool];

    for (0..di) |d| {
        for (0..kpool) |j| {
            a[j] = state.gate_history[(pool_base + j) * di + d] + ape[j * di + d];
        }
        ops.softmax(a);

        var pooled_v: f32 = 0.0;
        for (0..kpool) |j| {
            const weight = a[j];
            state.pool_weights_debug[(pool * kpool + j) * di + d] = weight;
            pooled_v += weight * state.k_history[(pool_base + j) * di + d];
        }
        state.pooled_debug[pool * di + d] = pooled_v;
    }
}

// Fills chosen with the highest-scoring, not-yet-used pool indices, ties broken
// towards the smaller pool index by only ever replacing on a strictly larger score.
fn selectTopPools(chosen: []u32, logits: []const f32, used: []bool) void {
    @memset(used, false);

    for (chosen) |*slot| {
        var best_idx: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        var found = false;

        for (0..logits.len) |p| {
            if (used[p]) continue;
            if (!found or logits[p] > best_val) {
                found = true;
                best_val = logits[p];
                best_idx = p;
            }
        }

        used[best_idx] = true;
        slot.* = @intCast(best_idx);
    }
}

pub fn step(
    exec: *const Context,
    selected: []i32,
    state: *State,
    x: []const f32,
    q_resid: []const f32,
    shape: Shape,
    weights: Weights,
) Error!void {
    return advance(exec, selected, state, x, q_resid, shape, weights, true, false);
}

/// Inference only needs the selected indices. Until there are more complete
/// pools than the selection budget, ranking cannot change those indices.
/// Continue building keys and gates for subsequent sparse attention.
pub fn selectPositions(exec: *const Context, selected: []i32, state: *State, x: []const f32, q_resid: []const f32, shape: Shape, weights: Weights) Error!void {
    return advance(exec, selected, state, x, q_resid, shape, weights, false, false);
}

/// The caller has filled this position's raw key and gate history slots.
pub fn selectProjected(exec: *const Context, selected: []i32, state: *State, x: []const f32, q_resid: []const f32, shape: Shape, weights: Weights) Error!void {
    return advance(exec, selected, state, x, q_resid, shape, weights, false, true);
}

fn advance(exec: *const Context, selected: []i32, state: *State, x: []const f32, q_resid: []const f32, shape: Shape, weights: Weights, comptime debug_scores: bool, comptime projected: bool) Error!void {
    const hidden = @as(usize, shape.hidden);
    const heads = @as(usize, shape.index_n_heads);
    const di = @as(usize, shape.index_head_dim);
    const kpool = state.kpool;
    const q_lora = @as(usize, shape.q_lora_rank);

    std.debug.assert(x.len == hidden);
    std.debug.assert(q_resid.len == q_lora);
    std.debug.assert(selected.len == (kpool - 1) + state.select_k * kpool);

    if (state.len >= state.capacity) return error.Malformed;

    const rank_pools = debug_scores or (state.len + 1) / kpool > state.select_k;
    if (rank_pools) try gemv_mod.gemvTensor(exec, state.q_idx_debug, weights.w_q_b_idx, q_resid, state.scratch);

    if (rank_pools) {
        try gemv_mod.gemv(exec, state.w_debug, std.mem.sliceAsBytes(weights.w_weights), .f32, heads, hidden, x, state.scratch);
        for (state.w_debug) |*wv| wv.* *= shape.w_scale;
    }

    try appendHistory(exec, state, x, shape, weights, projected);
    const seq_len = state.len;
    const n_pools = state.n_pools;
    const count = @min(state.select_k, n_pools);
    if (rank_pools) {
        const logits = state.logits_debug[0..n_pools];
        for (0..n_pools) |p| {
            const pooled_p = state.pooled_debug[p * di .. p * di + di];
            var logit: f32 = 0.0;
            for (0..heads) |h| {
                const q_h = state.q_idx_debug[h * di .. h * di + di];
                var dot: f32 = 0.0;
                for (q_h, pooled_p) |qv, pv| dot += qv * pv;
                logit += @max(dot, 0.0) * state.w_debug[h];
            }
            logits[p] = logit;
        }

        selectTopPools(state.chosen_debug[0..count], logits, state.pool_used_scratch[0..n_pools]);
        std.mem.sort(u32, state.chosen_debug[0..count], {}, std.sort.asc(u32));
    } else {
        for (state.chosen_debug[0..count], 0..) |*id, i| id.* = @intCast(i);
    }
    state.chosen_len = count;

    @memset(selected, -1);
    const full_tokens = n_pools * kpool;
    const tail_len = seq_len - full_tokens;
    for (0..tail_len) |i| selected[i] = @intCast(full_tokens + i);

    for (0..count) |i| {
        const p = state.chosen_debug[i];
        const base = (kpool - 1) + i * kpool;
        for (0..kpool) |j| selected[base + j] = @intCast(p * kpool + j);
    }
}

/// Record a confirmed token without scoring or choosing pools for it.
pub fn appendHistory(exec: *const Context, state: *State, x: []const f32, shape: Shape, weights: Weights, comptime projected: bool) Error!void {
    if (state.len >= state.capacity) return error.Malformed;
    const di: usize = shape.index_head_dim;
    const kpool = state.kpool;
    const t = state.len;
    const k_slot = state.k_history[t * di .. t * di + di];
    if (!projected) try gemv_mod.gemvTensor(exec, k_slot, weights.w_k, x, state.scratch);
    ops.layerNorm(k_slot, k_slot, weights.k_norm_w, weights.k_norm_b, shape.eps);

    const gate_slot = state.gate_history[t * di .. t * di + di];
    if (!projected) try gemv_mod.gemvTensor(exec, gate_slot, weights.w_gate, x, state.scratch);

    state.len += 1;
    const seq_len = state.len;
    const n_pools = seq_len / kpool;

    for (state.n_pools..n_pools) |p| {
        closePool(state, weights.ape, p, di);
    }
    state.n_pools = n_pools;
}
