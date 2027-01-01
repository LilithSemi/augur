const std = @import("std");
const ops = @import("ops.zig");

pub const Error = error{Malformed};

pub const Params = struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
};

pub const Scratch = struct {
    scores: []f32,

    pub fn alloc(allocator: std.mem.Allocator, max_seq: usize) !Scratch {
        const scores = try allocator.alloc(f32, max_seq);
        return .{ .scores = scores };
    }

    pub fn free(self: Scratch, allocator: std.mem.Allocator) void {
        allocator.free(self.scores);
    }
};

pub fn decode(
    out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    seq_len: usize,
    params: Params,
    scratch: Scratch,
) Error!void {
    try decodeImpl(out, q, k, v, seq_len, params, scratch, null);
}

pub fn decodeWithScores(
    out: []f32,
    scores_out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    seq_len: usize,
    params: Params,
    scratch: Scratch,
) Error!void {
    try decodeImpl(out, q, k, v, seq_len, params, scratch, scores_out);
}

fn decodeImpl(
    out: []f32,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    seq_len: usize,
    params: Params,
    scratch: Scratch,
    scores_out: ?[]f32,
) Error!void {
    if (params.n_heads == 0 or params.n_kv_heads == 0) {
        return error.Malformed;
    }

    if (params.n_heads % params.n_kv_heads != 0) {
        return error.Malformed;
    }

    if (seq_len > scratch.scores.len) {
        return error.Malformed;
    }

    std.debug.assert(out.len == params.n_heads * params.head_dim);
    std.debug.assert(q.len == params.n_heads * params.head_dim);
    std.debug.assert(k.len == seq_len * params.n_kv_heads * params.head_dim);
    std.debug.assert(v.len == seq_len * params.n_kv_heads * params.head_dim);

    const head_ratio = params.n_heads / params.n_kv_heads;

    var head_idx: u32 = 0;
    while (head_idx < params.n_heads) : (head_idx += 1) {
        const kv_head_idx = head_idx / head_ratio;

        const q_start = head_idx * params.head_dim;
        const q_end = q_start + params.head_dim;
        const q_slice = q[q_start..q_end];

        const out_start = head_idx * params.head_dim;
        const accum = out[out_start..][0..params.head_dim];
        @memset(accum, 0.0);

        for (0..seq_len) |pos| {
            const k_start = (pos * params.n_kv_heads + kv_head_idx) * params.head_dim;
            const k_end = k_start + params.head_dim;
            const k_slice = k[k_start..k_end];

            var score: f32 = 0.0;
            for (0..params.head_dim) |d| {
                score += q_slice[d] * k_slice[d];
            }
            score *= params.scale;

            scratch.scores[pos] = score;
        }

        ops.softmax(scratch.scores[0..seq_len]);

        if (scores_out) |scores| {
            if (scores.len >= (head_idx + 1) * seq_len) {
                for (0..seq_len) |pos| {
                    scores[head_idx * seq_len + pos] = scratch.scores[pos];
                }
            }
        }

        for (0..seq_len) |pos| {
            const v_start = (pos * params.n_kv_heads + kv_head_idx) * params.head_dim;
            const v_end = v_start + params.head_dim;
            const v_slice = v[v_start..v_end];

            const weight = scratch.scores[pos];
            for (0..params.head_dim) |d| {
                accum[d] += weight * v_slice[d];
            }
        }
    }
}
