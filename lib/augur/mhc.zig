const std = @import("std");
const ops = @import("ops.zig");
const augur_weights = @import("augur-weights");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error;

pub const Shape = struct {
    hidden: u32,
    streams: u32,
    rms_eps: f32,
    hc_eps: f32,
    post_mult: f32,
    sinkhorn_repeat: u32,
};

pub const Weights = struct {
    fn_w: Tensor,
    hc_scale: []const f32,
    hc_base: []const f32,
};

pub const State = struct {
    scratch: []f32,
    mixes_debug: []f32,
    pre_mix_debug: []f32,
    post_mix_debug: []f32,
    comb_soft_debug: []f32,
    comb_debug: []f32,
    layer_input_debug: []f32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, shape: Shape) Error!State {
        if (shape.hidden == 0 or shape.streams == 0 or shape.sinkhorn_repeat == 0) {
            return error.Malformed;
        }

        const n = @as(usize, shape.streams);
        const hidden = @as(usize, shape.hidden);

        const nn = std.math.mul(usize, n, n) catch return error.Malformed;
        const two_n = std.math.mul(usize, n, 2) catch return error.Malformed;
        const mixes_len = std.math.add(usize, two_n, nn) catch return error.Malformed;
        const nh = std.math.mul(usize, n, hidden) catch return error.Malformed;

        // fn_w is the only matrix here, projecting the full residual (n * hidden
        // columns) down to the mix vector.
        const scratch_buf = try allocator.alloc(f32, gemv_mod.scratchLen(exec, nh));
        errdefer allocator.free(scratch_buf);

        const mixes_buf = try allocator.alloc(f32, mixes_len);
        errdefer allocator.free(mixes_buf);

        const pre_mix_buf = try allocator.alloc(f32, n);
        errdefer allocator.free(pre_mix_buf);

        const post_mix_buf = try allocator.alloc(f32, n);
        errdefer allocator.free(post_mix_buf);

        const comb_soft_buf = try allocator.alloc(f32, nn);
        errdefer allocator.free(comb_soft_buf);

        const comb_buf = try allocator.alloc(f32, nn);
        errdefer allocator.free(comb_buf);

        const layer_input_buf = try allocator.alloc(f32, hidden);
        errdefer allocator.free(layer_input_buf);

        return .{
            .scratch = scratch_buf,
            .mixes_debug = mixes_buf,
            .pre_mix_debug = pre_mix_buf,
            .post_mix_debug = post_mix_buf,
            .comb_soft_debug = comb_soft_buf,
            .comb_debug = comb_buf,
            .layer_input_debug = layer_input_buf,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        allocator.free(self.scratch);
        allocator.free(self.mixes_debug);
        allocator.free(self.pre_mix_debug);
        allocator.free(self.post_mix_debug);
        allocator.free(self.comb_soft_debug);
        allocator.free(self.comb_debug);
        allocator.free(self.layer_input_debug);
    }
};

fn columnNormalize(comb: []f32, n: usize, hc_eps: f32) void {
    for (0..n) |j| {
        var sum: f32 = 0.0;
        for (0..n) |i| sum += comb[i * n + j];
        const denom = sum + hc_eps;
        for (0..n) |i| comb[i * n + j] /= denom;
    }
}

fn rowNormalize(comb: []f32, n: usize, hc_eps: f32) void {
    for (0..n) |i| {
        const row = comb[i * n .. i * n + n];
        var sum: f32 = 0.0;
        for (row) |v| sum += v;
        const denom = sum + hc_eps;
        for (row) |*v| v.* /= denom;
    }
}

// Alternates row and column normalization of a square matrix towards a doubly
// stochastic one, but starts and ends on a column pass: `repeat` counts column
// normalizations, not full row-and-column iterations, so the result is skewed
// towards exact column sums rather than exact row sums.
pub fn sinkhorn(comb: []f32, streams: u32, repeat: u32, hc_eps: f32) void {
    const n = @as(usize, streams);
    std.debug.assert(comb.len == n * n);
    std.debug.assert(repeat >= 1);

    columnNormalize(comb, n, hc_eps);
    for (1..repeat) |_| {
        rowNormalize(comb, n, hc_eps);
        columnNormalize(comb, n, hc_eps);
    }
}

// Model entry: broadcasts the single hidden vector into every hyper-connection
// stream unchanged.
pub fn expand(out: []f32, x: []const f32, streams: u32) void {
    const hidden = x.len;
    std.debug.assert(out.len == @as(usize, streams) * hidden);

    for (0..streams) |s| {
        @memcpy(out[s * hidden .. s * hidden + hidden], x);
    }
}

// Model exit: averages the streams back down to one hidden vector.
pub fn contract(out: []f32, residual: []const f32, streams: u32) void {
    const hidden = out.len;
    std.debug.assert(residual.len == @as(usize, streams) * hidden);

    @memset(out, 0.0);
    for (0..streams) |s| {
        const row = residual[s * hidden .. s * hidden + hidden];
        for (out, row) |*o, v| o.* += v;
    }

    const inv_n = 1.0 / @as(f32, @floatFromInt(streams));
    for (out) |*o| o.* *= inv_n;
}

/// Keep both reductions in token order while the workers project the two
/// residuals. Only the small mix vectors survive the worker dispatch.
pub const Pair = struct {
    mixes: [2][24]f32 = undefined,
    sums: [2]f32 = @splat(0),

    pub fn project(self: *Pair, exec: *const Context, residuals: []const []f32, shape: Shape, weights: Weights) Error!bool {
        return self.projectAfter(exec, residuals, shape, weights, null);
    }

    pub fn supports(exec: *const Context, width: usize, shape: Shape, weights: Weights) bool {
        return width == 2 and shape.streams == 4 and shape.hidden == 4096 and weights.fn_w.quant == .q8_0 and exec.workers() >= 2 and gemv_mod.hostAvailable(exec);
    }

    pub const Previous = struct { comb: [][]f32, mix: [][]f32, out: [][]f32 };

    /// Rebuild all four streams of a tile before quantizing its complete Q8 blocks.
    /// Joining here publishes both the residual and its scales to the row workers.
    pub fn rebuild(exec: *const Context, projections: *[2]gemv_mod.Q8Projection, residuals: []const []f32, mixes: *[2][24]f32, weights: Weights, prev: Previous) Error!void {
        const tiles = 8;
        const width = 4096 / tiles;
        if (residuals.len != 2 or prev.comb.len < 2 or prev.mix.len < 2 or prev.out.len < 2) return error.Malformed;
        if (!gemv_mod.hostAvailable(exec)) return error.ComputeFailed;
        const Work = struct {
            p: *[2]gemv_mod.Q8Projection,
            xs: []const []f32,
            prev: Previous,
            fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
                const w: *@This() = @ptrCast(@alignCast(ctx));
                for (first..last) |tile| {
                    const t = tile / tiles;
                    w.p[t].rebuild(w.xs[t], w.prev.comb[t], w.prev.mix[t], w.prev.out[t], tile % tiles * width, width);
                }
            }
        };
        for (projections, residuals, mixes, 0..) |*p, x, *mix, t| {
            if (x.len != 16384 or prev.comb[t].len != 16 or prev.mix[t].len != 4 or prev.out[t].len != 4096) return error.Malformed;
            try p.prepare(exec, mix, weights.fn_w, x);
        }
        var work = Work{ .p = projections, .xs = residuals, .prev = prev };
        exec.run(2 * tiles, exec.workers(), &work, Work.run);
    }

    pub fn projectAfter(self: *Pair, exec: *const Context, residuals: []const []f32, shape: Shape, weights: Weights, previous: ?Previous) Error!bool {
        if (!supports(exec, residuals.len, shape, weights)) return false;
        const Work = struct {
            projections: [2]gemv_mod.Q8Projection = undefined,
            xs: []const []f32,
            result: *Pair,
            exec: *const Context,
            fn sum(ctx: *anyopaque) void {
                const w: *@This() = @ptrCast(@alignCast(ctx));
                if (!gemv_mod.pairSquares(w.exec, &w.result.sums, w.xs[0], w.xs[1])) unreachable;
            }
            fn rows(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
                const w: *@This() = @ptrCast(@alignCast(ctx));
                if (first < 24) w.projections[0].project(first, @min(last, 24));
                if (last > 24) w.projections[1].project(first -| 24, last - 24);
            }
        };
        var work = Work{ .xs = residuals, .result = self, .exec = exec };
        if (previous) |prev| {
            try rebuild(exec, &work.projections, residuals, &self.mixes, weights, prev);
        } else for (&work.projections, residuals, &self.mixes) |*p, x, *mix| {
            if (x.len != 4 * 4096) return error.Malformed;
            try p.init(exec, mix, weights.fn_w, x);
        }
        exec.runAlongside(48, exec.workers(), &work, Work.rows, .{ .ctx = &work, .run = Work.sum });
        return true;
    }
};

/// Makes the first half of a pair for each residual, and reads the weights once for all of them.
/// False when no host kernel takes the weights.
pub fn projectSome(exec: *const Context, pairs: []Pair, residuals: []const []const f32, shape: Shape, weights: Weights) bool {
    const cols = @as(usize, shape.streams) * shape.hidden;
    const matrix = weights.fn_w;
    if (shape.streams != 4 or matrix.quant != .f32 or matrix.data.len != 4 * 24 * cols) return false;
    var outs: [8][]f32 = undefined;
    for (pairs, outs[0..pairs.len]) |*pair, *out| out.* = &pair.mixes[0];
    if (!gemv_mod.floatRows(exec, outs[0..pairs.len], matrix.data, cols, residuals)) return false;
    for (pairs, residuals) |*pair, x| pair.sums[0] = gemv_mod.sumSquares(exec, x) orelse return false;
    return true;
}

pub fn pre(exec: *const Context, state: *State, residual: []const f32, shape: Shape, weights: Weights) Error!void {
    return preProjected(exec, state, residual, shape, weights, null, 0);
}

pub fn preProjected(exec: *const Context, state: *State, residual: []const f32, shape: Shape, weights: Weights, pair: ?*const Pair, t: usize) Error!void {
    if (shape.hidden == 0 or shape.streams == 0 or shape.sinkhorn_repeat == 0) {
        return error.Malformed;
    }

    const n = @as(usize, shape.streams);
    const hidden = @as(usize, shape.hidden);
    const nh = std.math.mul(usize, n, hidden) catch return error.Malformed;
    const nn = std.math.mul(usize, n, n) catch return error.Malformed;
    const two_n = std.math.mul(usize, n, 2) catch return error.Malformed;
    const mixes_len = std.math.add(usize, two_n, nn) catch return error.Malformed;

    if (residual.len != nh) return error.Malformed;
    if (weights.hc_scale.len != 3) return error.Malformed;
    if (weights.hc_base.len != mixes_len) return error.Malformed;

    std.debug.assert(state.mixes_debug.len == mixes_len);
    std.debug.assert(state.pre_mix_debug.len == n);
    std.debug.assert(state.post_mix_debug.len == n);
    std.debug.assert(state.comb_soft_debug.len == nn);
    std.debug.assert(state.comb_debug.len == nn);
    std.debug.assert(state.layer_input_debug.len == hidden);

    const sum_sq = if (pair) |p| blk: {
        @memcpy(state.mixes_debug, &p.mixes[t]);
        break :blk p.sums[t];
    } else blk: {
        try gemv_mod.gemvTensor(exec, state.mixes_debug, weights.fn_w, residual, state.scratch);
        break :blk gemv_mod.sumSquares(exec, residual) orelse return error.ComputeFailed;
    };
    const mean_sq = sum_sq / @as(f32, @floatFromInt(nh));
    const rms_scale = 1.0 / std.math.sqrt(mean_sq + shape.rms_eps);
    for (state.mixes_debug) |*m| m.* *= rms_scale;

    for (0..n) |i| {
        state.pre_mix_debug[i] = ops.sigmoid(state.mixes_debug[i] * weights.hc_scale[0] + weights.hc_base[i]) + shape.hc_eps;
    }
    for (0..n) |i| {
        const idx = n + i;
        state.post_mix_debug[i] = ops.sigmoid(state.mixes_debug[idx] * weights.hc_scale[1] + weights.hc_base[idx]) * shape.post_mult;
    }

    for (0..n) |i| {
        const row = state.comb_soft_debug[i * n .. i * n + n];
        for (0..n) |j| {
            const idx = two_n + i * n + j;
            row[j] = state.mixes_debug[idx] * weights.hc_scale[2] + weights.hc_base[idx];
        }
        ops.softmax(row);
        for (row) |*v| v.* += shape.hc_eps;
    }

    @memcpy(state.comb_debug, state.comb_soft_debug);
    if (n != 4 or !gemv_mod.sinkhorn4(exec, state.comb_debug, shape.sinkhorn_repeat, shape.hc_eps)) sinkhorn(state.comb_debug, shape.streams, shape.sinkhorn_repeat, shape.hc_eps);

    if (!gemv_mod.layerInput(exec, state.layer_input_debug, residual, state.pre_mix_debug)) return error.ComputeFailed;
}

// Rebuilds every stream from the pre-sublayer residual streams and the single
// sublayer output. The sum runs over the first index of `comb`, the transpose of
// the row read out during `pre`.
pub fn post(out: []f32, state: *const State, residual: []const f32, sub_out: []const f32, shape: Shape) void {
    postWith(out, state.comb_debug, state.post_mix_debug, residual, sub_out, shape);
}

/// Batched tokens own their residuals. The four-stream path consumes every
/// source lane before storing it, so only the general path needs scratch.
pub fn postBatch(exec: *const Context, residual: []f32, scratch: []f32, comb: []const f32, post_mix: []const f32, sub_out: []const f32, shape: Shape) void {
    if (shape.streams == 4 and shape.hidden % 4 == 0) {
        if (gemv_mod.residualInPlace(exec, residual, comb, post_mix, sub_out)) return;
        return postWith(residual, comb, post_mix, residual, sub_out, shape);
    }
    postWith(scratch, comb, post_mix, residual, sub_out, shape);
    @memcpy(residual, scratch);
}

test "in-place Anvil residual rebuild preserves all four streams exactly" {
    const a = std.testing.allocator;
    var host = try @import("host_dot.zig").Kernels.init(a) orelse return error.SkipZigTest;
    defer host.deinit();
    const shape = Shape{ .hidden = 4096, .streams = 4, .rms_eps = 1e-6, .hc_eps = 1e-6, .post_mult = 2, .sinkhorn_repeat = 1 };
    var rng = std.Random.DefaultPrng.init(482);
    var comb: [16]f32 = undefined;
    var mix: [4]f32 = undefined;
    var sub: [4096]f32 = undefined;
    var residual: [4 * 4096]f32 = undefined;
    var expected: [4 * 4096]f32 = undefined;
    var actual: [4 * 4096]f32 = undefined;
    for (0..8) |_| {
        inline for (.{ &comb, &mix, &sub, &residual }) |buf| for (buf) |*x| {
            x.* = rng.random().float(f32) * 2 - 1;
        };
        postWith(&expected, &comb, &mix, &residual, &sub, shape);
        actual = residual;
        host.residual.call(&actual, &comb, &mix, &sub, 4096);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&actual));
        postWith(&residual, &comb, &mix, &residual, &sub, shape);
        try std.testing.expectEqualSlices(f32, &expected, &residual);
    }
}

/// The same rebuild from a combinator and a post mix held somewhere other than the state.
///
/// A batched pass runs every token's `pre` before any of their sublayers, so the single state
/// has been overwritten by the time a token's `post` is due and each token has to keep its own
/// pair. They are twenty floats, so keeping them is cheaper than keeping a whole state.
pub fn postWith(
    out: []f32,
    comb: []const f32,
    post_mix: []const f32,
    residual: []const f32,
    sub_out: []const f32,
    shape: Shape,
) void {
    const n = @as(usize, shape.streams);
    const hidden = @as(usize, shape.hidden);

    std.debug.assert(out.len == n * hidden);
    std.debug.assert(residual.len == n * hidden);
    std.debug.assert(sub_out.len == hidden);
    std.debug.assert(comb.len == n * n);
    std.debug.assert(post_mix.len == n);

    // Keep all four stream accumulators in registers. Load each input
    // vector once and preserve the scalar path's exact addition order.
    if (n == 4 and hidden % 4 == 0) {
        const V = @Vector(4, f32);
        var c: usize = 0;
        while (c < hidden) : (c += 4) {
            const sub: V = sub_out[c..][0..4].*;
            var sums: [4]V = undefined;
            inline for (0..4) |j| sums[j] = sub * @as(V, @splat(post_mix[j]));
            inline for (0..4) |i| {
                const row: V = residual[i * hidden + c ..][0..4].*;
                inline for (0..4) |j| sums[j] += row * @as(V, @splat(comb[i * 4 + j]));
            }
            inline for (0..4) |j| out[j * hidden + c ..][0..4].* = sums[j];
        }
        return;
    }

    for (0..n) |j| {
        const out_row = out[j * hidden .. j * hidden + hidden];
        const post_mix_j = post_mix[j];
        for (out_row, sub_out) |*o, s| o.* = post_mix_j * s;

        for (0..n) |i| {
            const comb_ij = comb[i * n + j];
            const in_row = residual[i * hidden .. i * hidden + hidden];
            for (out_row, in_row) |*o, v| o.* += comb_ij * v;
        }
    }
}

test "paired Q8 residual projection and concurrent RMS preserve both serial results" {
    const a = std.testing.allocator;
    var host = try @import("host_scope_test.zig").Scope.init(a);
    defer host.deinit();
    const pool = try @import("pool.zig").Pool.init(a, 4);
    defer pool.deinit(a);
    const exec: Context = .{ .compute = &host.engine, .pool = pool, .ways = pool.slots() };
    const shape = Shape{ .hidden = 4096, .streams = 4, .rms_eps = 1e-6, .hc_eps = 1e-6, .post_mult = 2, .sinkhorn_repeat = 20 };
    var state = try State.alloc(a, &exec, shape);
    defer state.free(a);
    const data = try a.alloc(u8, 24 * 512 * 34);
    defer a.free(data);
    var rng = std.Random.DefaultPrng.init(709);
    gemv_mod.sowBlockScales(data, 34, rng.random());
    const base: [24]f32 = @splat(0);
    const w = Weights{ .fn_w = .{ .name = "hc", .quant = .q8_0, .dims = &.{ 24, 16384 }, .data = data }, .hc_scale = &.{ 0.1, 0.2, 0.3 }, .hc_base = &base };
    var xs: [2][16384]f32 = undefined;
    for (&xs) |*row| for (row) |*v| {
        v.* = rng.random().float(f32) - 0.5;
    };
    var pair: Pair = .{};
    try std.testing.expect(!try pair.project(&exec, &.{&xs[0]}, shape, w));
    try std.testing.expect(try pair.project(&exec, &.{ &xs[0], &xs[1] }, shape, w));
    for (&xs, 0..) |*row, t| {
        try pre(&exec, &state, row, shape, w);
        const expected = state.mixes_debug[0..24].*;
        try preProjected(&exec, &state, row, shape, w, &pair, t);
        try std.testing.expectEqualSlices(f32, &expected, state.mixes_debug);
    }
}
