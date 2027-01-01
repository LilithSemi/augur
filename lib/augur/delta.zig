const std = @import("std");
const math = std.math;
const ops = @import("ops.zig");
const Context = @import("Context.zig").Context;

pub const Error = error{ Malformed, OutOfMemory };

pub const Params = struct {
    n_heads: u32,
    head_dim: u32,
    a_log: []const f32,
    dt_bias: []const f32,
    lower_bound: f32,
};

/// Rows of scratch one head needs: the scaled key, the scaled query, the decay and the
/// delta. Heads run on separate workers, so each slot gets its own set.
const scratch_rows = 4;

pub const State = struct {
    s: []f32,
    scratch: []f32,
    n_heads: u32,
    head_dim: u32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, n_heads: u32, head_dim: u32) Error!State {
        if (n_heads == 0 or head_dim == 0) return error.Malformed;

        const per_head = std.math.mul(usize, head_dim, head_dim) catch return error.Malformed;
        const total = std.math.mul(usize, n_heads, per_head) catch return error.Malformed;

        const s = try allocator.alloc(f32, total);
        errdefer allocator.free(s);
        const scratch = try allocator.alloc(f32, scratch_rows * @as(usize, head_dim) * exec.workers());

        return .{
            .s = s,
            .scratch = scratch,
            .n_heads = n_heads,
            .head_dim = head_dim,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        allocator.free(self.s);
        allocator.free(self.scratch);
    }

    pub fn reset(self: State) void {
        @memset(self.s, 0.0);
    }

    pub fn head(self: State, index: u32) []f32 {
        const per_head = @as(usize, self.head_dim) * @as(usize, self.head_dim);
        const start = @as(usize, index) * per_head;
        return self.s[start .. start + per_head];
    }
};

pub fn step(
    exec: *const Context,
    out: []f32,
    state: State,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g_raw: []const f32,
    b_raw: []const f32,
    params: Params,
) Error!void {
    var work = try prepare(exec, out, state, q, k, v, g_raw, b_raw, params);
    exec.run(params.n_heads, work.slots(), &work, Work.headRange);
}

pub fn prepare(
    exec: *const Context,
    out: []f32,
    state: State,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g_raw: []const f32,
    b_raw: []const f32,
    params: Params,
) Error!Work {
    if (params.n_heads == 0 or params.head_dim == 0) return error.Malformed;
    if (params.a_log.len != params.n_heads) return error.Malformed;
    if (params.dt_bias.len != @as(usize, params.n_heads) * @as(usize, params.head_dim)) {
        return error.Malformed;
    }

    std.debug.assert(out.len == @as(usize, params.n_heads) * @as(usize, params.head_dim));
    std.debug.assert(q.len == out.len);
    std.debug.assert(k.len == out.len);
    std.debug.assert(v.len == out.len);
    std.debug.assert(g_raw.len == out.len);
    std.debug.assert(b_raw.len == params.n_heads);

    return .{
        .exec = exec,
        .out = out,
        .state = state,
        .q = q,
        .k = k,
        .v = v,
        .g_raw = g_raw,
        .b_raw = b_raw,
        .params = params,
    };
}

/// One head of the gated delta rule. Heads share nothing, so they run on separate workers.
pub const Work = struct {
    exec: *const Context,
    out: []f32,
    state: State,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    g_raw: []const f32,
    b_raw: []const f32,
    params: Params,
    // During speculative verification the confirmed matrix stays untouched.
    previous: ?[]const f32 = null,

    pub fn slots(self: *const Work) usize {
        return self.state.scratch.len / (scratch_rows * @as(usize, self.params.head_dim));
    }

    pub fn headRange(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Work = @ptrCast(@alignCast(ctx));
        const dim = @as(usize, self.params.head_dim);

        const base = slot * scratch_rows * dim;
        const scaled_k = self.state.scratch[base..][0..dim];
        const scaled_q = self.state.scratch[base + dim ..][0..dim];
        const decay = self.state.scratch[base + 2 * dim ..][0..dim];
        const delta = self.state.scratch[base + 3 * dim ..][0..dim];

        for (first..last) |h| self.head(h, scaled_k, scaled_q, decay, delta);
    }

    fn head(self: *Work, h: usize, scaled_k: []f32, scaled_q: []f32, decay: []f32, delta: []f32) void {
        const dim = @as(usize, self.params.head_dim);
        const base = h * dim;

        const q_slice = self.q[base..][0..dim];
        const k_slice = self.k[base..][0..dim];
        const v_slice = self.v[base..][0..dim];
        const g_slice = self.g_raw[base..][0..dim];
        const dt_slice = self.params.dt_bias[base..][0..dim];

        var q_norm: f32 = 0.0;
        for (q_slice) |val| q_norm += val * val;
        // The query carries an extra 1/sqrt(head_dim) on top of the l2 norm. It is NOT
        // absorbed by the output norm that follows: that norm divides by
        // `sqrt(mean(x*x) + eps)`, and the readout is small enough here that `eps` dominates,
        // so the norm is not scale invariant at this magnitude.
        const dim_scale = 1.0 / math.sqrt(@as(f32, @floatFromInt(dim)));
        const q_scale = dim_scale / math.sqrt(q_norm + 1e-6);

        var k_norm: f32 = 0.0;
        for (k_slice) |val| k_norm += val * val;
        const k_scale = 1.0 / math.sqrt(k_norm + 1e-6);

        for (scaled_k, k_slice) |*dst, val| dst.* = val * k_scale;
        for (scaled_q, q_slice) |*dst, val| dst.* = val * q_scale;

        // The gate scale is per head, so it is computed once rather than per channel.
        const a = math.exp(self.params.a_log[h]);
        for (decay, g_slice, dt_slice) |*dst, gate_in, bias| {
            dst.* = math.exp(self.params.lower_bound * ops.sigmoid(a * (gate_in + bias)));
        }

        const beta = ops.sigmoid(self.b_raw[h]);
        const s_head = self.state.head(@intCast(h));

        const source = if (self.previous) |prev| prev[h * dim * dim ..][0 .. dim * dim] else s_head;

        const out_slice = self.out[base..][0..dim];
        if (@import("gemv.zig").deltaHead(self.exec, s_head, source, v_slice, scaled_k, scaled_q, decay, out_slice, beta)) return;

        // The state is keyed by row and valued by column, and both passes below read it in
        // that order. Walking a column instead touches a cache line per element and blocks
        // the vectorizer, which is what made this the whole cost of a KDA layer.
        //
        // The decay belongs to the KEY axis, so a whole row shares one factor. Applying it
        // down the value axis instead still runs and still looks plausible, and it throws
        // away the long range content of the state: perplexity goes from 4.3 to 18.
        @memcpy(delta, v_slice);
        for (0..dim) |key| {
            const row = s_head[key * dim ..][0..dim];
            const weight = scaled_k[key];
            const factor = decay[key];
            for (row, source[key * dim ..][0..dim], delta) |*cell, old, *acc| {
                cell.* = old * factor;
                acc.* -= cell.* * weight;
            }
        }
        for (delta) |*acc| acc.* *= beta;

        @memset(out_slice, 0.0);
        for (0..dim) |key| {
            const row = s_head[key * dim ..][0..dim];
            const weight = scaled_k[key];
            const readout = scaled_q[key];
            for (row, delta, out_slice) |*cell, step_in, *acc| {
                cell.* += weight * step_in;
                acc.* += cell.* * readout;
            }
        }
    }
};
