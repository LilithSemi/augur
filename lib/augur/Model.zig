const std = @import("std");
const ops = @import("ops.zig");
const gemv = @import("gemv.zig");
const attention = @import("attention.zig");
const KvCache = @import("KvCache.zig").KvCache;

pub const Error = error{ Malformed, Full, OutOfMemory };

pub const Shape = struct {
    vocab: u32,
    hidden: u32,
    ffn: u32,
    layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    eps: f32,
    scale: f32,
    swiglu_limit: ?f32 = null,
    alpha: f32 = 1.0,
};

pub const Layer = struct {
    attn_norm: []const f32,
    wq: []const f32,
    wk: []const f32,
    wv: []const f32,
    wo: []const f32,
    ffn_norm: []const f32,
    gate: []const f32,
    up: []const f32,
    down: []const f32,
};

pub const Weights = struct {
    embed: []const f32,
    layers: []const Layer,
    final_norm: []const f32,
    lm_head: []const f32,
};

pub const State = struct {
    caches: []KvCache,
    x: []f32,
    normed: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn_out: []f32,
    proj: []f32,
    gate: []f32,
    up: []f32,
    act: []f32,
    logits: []f32,
    row: []f32,
    attn_scratch: attention.Scratch,

    pub fn alloc(allocator: std.mem.Allocator, shape: Shape, max_seq: usize) Error!State {
        const x = try allocator.alloc(f32, shape.hidden);
        errdefer allocator.free(x);
        const normed = try allocator.alloc(f32, shape.hidden);
        errdefer allocator.free(normed);
        const q = try allocator.alloc(f32, shape.n_heads * shape.head_dim);
        errdefer allocator.free(q);
        const k = try allocator.alloc(f32, shape.n_kv_heads * shape.head_dim);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, shape.n_kv_heads * shape.head_dim);
        errdefer allocator.free(v);
        const attn_out = try allocator.alloc(f32, shape.n_heads * shape.head_dim);
        errdefer allocator.free(attn_out);
        const proj = try allocator.alloc(f32, shape.hidden);
        errdefer allocator.free(proj);
        const gate = try allocator.alloc(f32, shape.ffn);
        errdefer allocator.free(gate);
        const up = try allocator.alloc(f32, shape.ffn);
        errdefer allocator.free(up);
        const act = try allocator.alloc(f32, shape.ffn);
        errdefer allocator.free(act);
        const logits = try allocator.alloc(f32, shape.vocab);
        errdefer allocator.free(logits);
        const row = try allocator.alloc(f32, @max(shape.hidden, shape.ffn));
        errdefer allocator.free(row);

        var attn_scratch = try attention.Scratch.alloc(allocator, max_seq);
        errdefer attn_scratch.free(allocator);

        var caches = try allocator.alloc(KvCache, shape.layers);
        errdefer allocator.free(caches);

        for (0..caches.len) |i| {
            caches[i] = try KvCache.alloc(allocator, max_seq, shape.n_kv_heads, shape.head_dim);
        }

        return State{
            .caches = caches,
            .x = x,
            .normed = normed,
            .q = q,
            .k = k,
            .v = v,
            .attn_out = attn_out,
            .proj = proj,
            .gate = gate,
            .up = up,
            .act = act,
            .logits = logits,
            .row = row,
            .attn_scratch = attn_scratch,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        allocator.free(self.x);
        allocator.free(self.normed);
        allocator.free(self.q);
        allocator.free(self.k);
        allocator.free(self.v);
        allocator.free(self.attn_out);
        allocator.free(self.proj);
        allocator.free(self.gate);
        allocator.free(self.up);
        allocator.free(self.act);
        allocator.free(self.logits);
        allocator.free(self.row);
        self.attn_scratch.free(allocator);
        for (self.caches) |cache| {
            cache.free(allocator);
        }
        allocator.free(self.caches);
    }

    pub fn reset(self: *State) void {
        for (self.caches) |*cache| {
            cache.reset();
        }
    }

    pub fn position(self: State) usize {
        if (self.caches.len == 0) return 0;
        return self.caches[0].len;
    }
};

pub fn forward(state: *State, token: u32, shape: Shape, weights: Weights) Error!void {
    if (token >= shape.vocab) return error.Malformed;

    const hidden_start = token * shape.hidden;
    const hidden_end = hidden_start + shape.hidden;
    if (hidden_end > weights.embed.len) return error.Malformed;

    @memcpy(state.x, weights.embed[hidden_start..hidden_end]);

    for (0..shape.layers) |layer_idx| {
        const layer = weights.layers[layer_idx];

        ops.rmsNorm(state.normed, state.x, layer.attn_norm, shape.eps);

        const q_rows = shape.n_heads * shape.head_dim;
        const q_cols = shape.hidden;
        if (layer.wq.len < q_rows * q_cols) return error.Malformed;
        var q_idx: usize = 0;
        for (0..q_rows) |r| {
            var acc: f32 = 0.0;
            for (0..q_cols) |c| {
                acc += layer.wq[r * q_cols + c] * state.normed[c];
            }
            state.q[q_idx] = acc;
            q_idx += 1;
        }

        const k_rows = shape.n_kv_heads * shape.head_dim;
        const k_cols = shape.hidden;
        if (layer.wk.len < k_rows * k_cols) return error.Malformed;
        var k_idx: usize = 0;
        for (0..k_rows) |r| {
            var acc: f32 = 0.0;
            for (0..k_cols) |c| {
                acc += layer.wk[r * k_cols + c] * state.normed[c];
            }
            state.k[k_idx] = acc;
            k_idx += 1;
        }

        const v_rows = shape.n_kv_heads * shape.head_dim;
        const v_cols = shape.hidden;
        if (layer.wv.len < v_rows * v_cols) return error.Malformed;
        var v_idx: usize = 0;
        for (0..v_rows) |r| {
            var acc: f32 = 0.0;
            for (0..v_cols) |c| {
                acc += layer.wv[r * v_cols + c] * state.normed[c];
            }
            state.v[v_idx] = acc;
            v_idx += 1;
        }

        try state.caches[layer_idx].append(state.k, state.v);

        const attn_params = attention.Params{
            .n_heads = shape.n_heads,
            .n_kv_heads = shape.n_kv_heads,
            .head_dim = shape.head_dim,
            .scale = shape.scale,
        };

        try attention.decode(state.attn_out, state.q, state.caches[layer_idx].keys(), state.caches[layer_idx].values(), state.caches[layer_idx].len, attn_params, state.attn_scratch);

        const wo_rows = shape.hidden;
        const wo_cols = shape.n_heads * shape.head_dim;
        if (layer.wo.len < wo_rows * wo_cols) return error.Malformed;
        var proj_idx: usize = 0;
        for (0..wo_rows) |r| {
            var acc: f32 = 0.0;
            for (0..wo_cols) |c| {
                acc += layer.wo[r * wo_cols + c] * state.attn_out[c];
            }
            state.proj[proj_idx] = acc;
            proj_idx += 1;
        }

        for (0..shape.hidden) |i| {
            state.x[i] += state.proj[i];
        }

        ops.rmsNorm(state.normed, state.x, layer.ffn_norm, shape.eps);

        const gate_rows = shape.ffn;
        const gate_cols = shape.hidden;
        if (layer.gate.len < gate_rows * gate_cols) return error.Malformed;
        for (0..gate_rows) |r| {
            var acc: f32 = 0.0;
            for (0..gate_cols) |c| {
                acc += layer.gate[r * gate_cols + c] * state.normed[c];
            }
            state.gate[r] = acc;
        }

        const up_rows = shape.ffn;
        const up_cols = shape.hidden;
        if (layer.up.len < up_rows * up_cols) return error.Malformed;
        for (0..up_rows) |r| {
            var acc: f32 = 0.0;
            for (0..up_cols) |c| {
                acc += layer.up[r * up_cols + c] * state.normed[c];
            }
            state.up[r] = acc;
        }

        if (shape.swiglu_limit) |limit| {
            ops.swigluClamp(state.act, state.gate, state.up, shape.alpha, limit);
        } else {
            ops.swiglu(state.act, state.gate, state.up);
        }

        const down_rows = shape.hidden;
        const down_cols = shape.ffn;
        if (layer.down.len < down_rows * down_cols) return error.Malformed;
        for (0..down_rows) |r| {
            var acc: f32 = 0.0;
            for (0..down_cols) |c| {
                acc += layer.down[r * down_cols + c] * state.act[c];
            }
            state.proj[r] = acc;
        }

        for (0..shape.hidden) |i| {
            state.x[i] += state.proj[i];
        }
    }

    ops.rmsNorm(state.normed, state.x, weights.final_norm, shape.eps);

    const lm_rows = shape.vocab;
    const lm_cols = shape.hidden;
    if (weights.lm_head.len < lm_rows * lm_cols) return error.Malformed;
    for (0..lm_rows) |r| {
        var acc: f32 = 0.0;
        for (0..lm_cols) |c| {
            acc += weights.lm_head[r * lm_cols + c] * state.normed[c];
        }
        state.logits[r] = acc;
    }
}

pub fn generate(
    out: []u32,
    state: *State,
    prompt: []const u32,
    shape: Shape,
    weights: Weights,
) Error![]u32 {
    var write_pos: usize = 0;

    for (prompt) |token| {
        try forward(state, token, shape, weights);
        if (write_pos < out.len) {
            out[write_pos] = @intCast(ops.argmax(state.logits));
            write_pos += 1;
        } else {
            return error.Full;
        }
    }

    if (write_pos == 0) {
        try forward(state, 0, shape, weights);
        if (write_pos < out.len) {
            out[write_pos] = @intCast(ops.argmax(state.logits));
            write_pos += 1;
        } else {
            return error.Full;
        }
    }

    while (write_pos < out.len) {
        const next_token = out[write_pos - 1];
        try forward(state, next_token, shape, weights);
        out[write_pos] = @intCast(ops.argmax(state.logits));
        write_pos += 1;
    }

    return out[0..write_pos];
}
