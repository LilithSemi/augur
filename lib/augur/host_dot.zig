//! Host kernels built as Vulcan IR and compiled by Anvil for the native target.
const std = @import("std");
const anvil = @import("anvil");
const HostKernel = anvil.native.HostKernel;
const elem = @import("host_elem.zig");
const IQ3 = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i32, usize, [*]f32) callconv(.c) void);
pub const SecondInput = extern struct { q: [*]const i8, d: [*]const f32, offsets: [*]const i32, out: [*]f32 };
const IQ3Pair = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i32, usize, [*]f32, *const SecondInput) callconv(.c) void);
const IQ4Pair = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i8, usize, [*]f32, [*]const i8, [*]const f32) callconv(.c) void);
const IQ4 = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i8, usize) callconv(.c) f32);
const IQ4Four = IQ4Pair;
const Q6Pair = HostKernel(*const fn ([*]const u8, [*]const f32, usize, [*]const f32, [*]f32) callconv(.c) void);
pub const Pair = extern struct { a: f32, b: f32 };

pub const Kernels = struct {
    gate128: Gate128,
    gate128_pair: Gate128Pair,
    absorb_pair: Gate128Pair,
    readout_pair: Gate128Pair,
    residual: Residual,
    conv4: Conv4,
    delta: Delta,
    scores: Scores,
    scores16: Scores,
    values: Values,
    values4: Values4,
    stripe4: Values4,
    quantize: Quantize,
    iq3: IQ3,
    iq3_pair: IQ3Pair,
    iq4: IQ4,
    iq4_pair: IQ4Pair,
    iq4_four: IQ4Four,
    iq4_four_pair: IQ4Four,
    router: Router,
    router_pair: RouterPair,
    layer_input: elem.LayerInput,
    sum_squares: elem.SumSquares,
    pair_squares: elem.PairSquares,
    sinkhorn4: elem.Sinkhorn4,
    q3: KDot,
    q4: KDot,
    expanded: KDot,
    expanded_pair: Q6Pair,
    q6: KDot,
    q6_pair: Q6Pair,
    q6_int: Q6Int,
    q6_int_pair: Q6IntPair,
    raw_iq3: HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, i32, [*]const i8) callconv(.c) f32),
    q8: HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, i32) callconv(.c) f32),

    pub fn init(allocator: std.mem.Allocator) anvil.Error!?Kernels {
        return initCached(allocator, null);
    }

    pub fn initCached(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) anvil.Error!?Kernels {
        if (!anvil.native.isAvailable()) return null;
        var gate128 = try buildQ8Rows(allocator, cache, 128, false);
        errdefer gate128.deinit();
        var gate128_pair = try buildQ8Rows(allocator, cache, 128, true);
        errdefer gate128_pair.deinit();
        var absorb_pair = try buildQ8Rows(allocator, cache, 256, true);
        errdefer absorb_pair.deinit();
        var readout_pair = try buildQ8Rows(allocator, cache, 512, true);
        errdefer readout_pair.deinit();
        var residual = try buildResidual(allocator, cache);
        errdefer residual.deinit();
        var conv4 = try buildConv4(allocator, cache);
        errdefer conv4.deinit();
        var delta = try buildDelta(allocator, cache);
        errdefer delta.deinit();
        var values = try buildValues(allocator, cache);
        errdefer values.deinit();
        var values4 = try buildValues4(allocator, cache, 2048);
        errdefer values4.deinit();
        var stripe4 = try buildValues4(allocator, cache, 64);
        errdefer stripe4.deinit();
        var scores = try buildScores(allocator, cache, false);
        errdefer scores.deinit();
        var scores16 = try buildScores(allocator, cache, true);
        errdefer scores16.deinit();
        var quantize = try buildQuantize(allocator, cache);
        errdefer quantize.deinit();
        var iq3 = try buildIQ3(allocator, cache, false);
        errdefer iq3.deinit();
        var iq3_pair = try buildIQ3(allocator, cache, true);
        errdefer iq3_pair.deinit();
        var iq4_pair = try buildIQ4(allocator, cache, true, false);
        errdefer iq4_pair.deinit();
        var iq4 = try buildIQ4(allocator, cache, false, false);
        errdefer iq4.deinit();
        var iq4_four = try buildIQ4(allocator, cache, false, true);
        errdefer iq4_four.deinit();
        var iq4_four_pair = try buildIQ4(allocator, cache, true, true);
        errdefer iq4_four_pair.deinit();
        var q3 = try buildKDot(allocator, cache, .q3, false);
        errdefer q3.deinit();
        var q4 = try buildKDot(allocator, cache, .q4, false);
        errdefer q4.deinit();
        var expanded = try buildKDot(allocator, cache, .expanded, false);
        errdefer expanded.deinit();
        var expanded_pair = try buildKDot(allocator, cache, .expanded, true);
        errdefer expanded_pair.deinit();
        var q6_pair = try buildKDot(allocator, cache, .q6, true);
        errdefer q6_pair.deinit();
        var q6 = try buildKDot(allocator, cache, .q6, false);
        errdefer q6.deinit();
        var f = ir.function.Function.init(allocator);
        defer f.deinit();
        try @import("jit.zig").buildQ8_0RowDot(&f, true);
        var q8 = try @FieldType(Kernels, "q8").compileCached(allocator, &f, cache);
        errdefer q8.deinit();
        var q6i = ir.function.Function.init(allocator);
        defer q6i.deinit();
        try @import("jit.zig").buildQ6_KRowDotInt(&q6i, 1);
        var q6_int = try Q6Int.compileCached(allocator, &q6i, cache);
        errdefer q6_int.deinit();
        var q6p = ir.function.Function.init(allocator);
        defer q6p.deinit();
        try @import("jit.zig").buildQ6_KRowDotInt(&q6p, 2);
        var q6_int_pair = try Q6IntPair.compileCached(allocator, &q6p, cache);
        errdefer q6_int_pair.deinit();
        var raw = ir.function.Function.init(allocator);
        defer raw.deinit();
        try @import("jit.zig").buildIQ3_SRowDot(&raw, true);
        var raw_iq3 = try @FieldType(Kernels, "raw_iq3").compileCached(allocator, &raw, cache);
        errdefer raw_iq3.deinit();
        var layer_input = try elem.buildLayerInput(allocator, cache);
        errdefer layer_input.deinit();
        var sum_squares = try elem.buildSumSquares(allocator, cache);
        errdefer sum_squares.deinit();
        var pair_squares = try elem.buildPairSquares(allocator, cache);
        errdefer pair_squares.deinit();
        var sinkhorn4 = try elem.buildSinkhorn4(allocator, cache);
        errdefer sinkhorn4.deinit();
        var router_pair = try buildRouterPair(allocator, cache);
        errdefer router_pair.deinit();
        return .{ .gate128 = gate128, .gate128_pair = gate128_pair, .absorb_pair = absorb_pair, .readout_pair = readout_pair, .residual = residual, .conv4 = conv4, .delta = delta, .values = values, .values4 = values4, .stripe4 = stripe4, .scores = scores, .scores16 = scores16, .quantize = quantize, .raw_iq3 = raw_iq3, .q8 = q8, .iq3 = iq3, .iq3_pair = iq3_pair, .iq4 = iq4, .iq4_pair = iq4_pair, .iq4_four = iq4_four, .iq4_four_pair = iq4_four_pair, .q3 = q3, .q4 = q4, .expanded = expanded, .expanded_pair = expanded_pair, .q6 = q6, .q6_pair = q6_pair, .q6_int = q6_int, .q6_int_pair = q6_int_pair, .router_pair = router_pair, .router = try buildRouter(allocator, cache), .layer_input = layer_input, .sum_squares = sum_squares, .pair_squares = pair_squares, .sinkhorn4 = sinkhorn4 };
    }

    pub fn deinit(self: *Kernels) void {
        self.gate128.deinit();
        self.gate128_pair.deinit();
        self.absorb_pair.deinit();
        self.readout_pair.deinit();
        self.residual.deinit();
        self.conv4.deinit();
        self.delta.deinit();
        self.values4.deinit();
        self.stripe4.deinit();
        self.values.deinit();
        self.scores16.deinit();
        self.scores.deinit();
        self.quantize.deinit();
        self.iq3.deinit();
        self.iq3_pair.deinit();
        self.iq4.deinit();
        self.iq4_pair.deinit();
        self.iq4_four.deinit();
        self.iq4_four_pair.deinit();
        self.router.deinit();
        self.router_pair.deinit();
        self.layer_input.deinit();
        self.sum_squares.deinit();
        self.pair_squares.deinit();
        self.sinkhorn4.deinit();
        self.q3.deinit();
        self.q4.deinit();
        self.expanded.deinit();
        self.expanded_pair.deinit();
        self.q6.deinit();
        self.q6_pair.deinit();
        self.q6_int.deinit();
        self.q6_int_pair.deinit();
        self.q8.deinit();
        self.raw_iq3.deinit();
    }

    pub fn down(self: *const Kernels, row: [*]const u8, q: [*]const i8, scales: [*]const f32, blocks: usize) f32 {
        return self.iq4.call(row, q, scales, &iq4_grid, blocks);
    }
    pub fn downPair(self: *const Kernels, row: [*]const u8, q: [*]const i8, scales: [*]const f32, blocks: usize, q2: [*]const i8, d2: [*]const f32) Pair {
        var result: [2]f32 = undefined;
        self.iq4_pair.call(row, q, scales, &iq4_grid, blocks, &result, q2, d2);
        return .{ .a = result[0], .b = result[1] };
    }
};
pub fn q6Pair(kernel: *const Q6Pair, row: [*]const u8, x: [*]const f32, blocks: usize, y: [*]const f32) Pair {
    var result: [2]f32 = undefined;
    kernel.call(row, x, blocks, y, &result);
    return .{ .a = result[0], .b = result[1] };
}
const Residual = HostKernel(*const fn ([*]f32, [*]const f32, [*]const f32, [*]const f32, usize) callconv(.c) void);
const Conv4 = HostKernel(*const fn ([*]f32, [*]f32, [*]f32, [*]const f32, [*]const f32, [*]f32, usize) callconv(.c) void);
const Delta = HostKernel(*const fn ([*]f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]const f32, [*]f32, f32) callconv(.c) void);
const Scores = HostKernel(*const fn ([*]const f32, [*]const f32, usize, [*]f32) callconv(.c) void);
const Values = HostKernel(*const fn ([*]f32, [*]const f32, [*]const f32, usize) callconv(.c) void);
const Values4 = HostKernel(*const fn ([*]f32, [*]const f32, [*]const f32, usize, usize) callconv(.c) void);
const Quantize = HostKernel(*const fn ([*]const f32, [*]i8, [*]f32, usize) callconv(.c) void);
const Gate128 = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]f32, usize) callconv(.c) void);
const Gate128Pair = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]f32, usize, [*]const i8, [*]const f32, [*]f32) callconv(.c) void);
test "four tap convolution preserves history and scalar rounding across steps" {
    if (!anvil.native.isAvailable()) return error.SkipZigTest;
    var kernel = try buildConv4(std.testing.allocator, null);
    defer kernel.deinit();
    var rng = std.Random.DefaultPrng.init(802);
    const n = 128;
    var history: [3][n]f32 = undefined;
    var taps: [n][4]f32 = undefined;
    var out: [n]f32 = undefined;
    for (&history) |*plane| for (plane) |*v| {
        v.* = rng.random().float(f32) - 0.5;
    };
    for (&taps) |*row| for (row) |*v| {
        v.* = rng.random().float(f32) - 0.5;
    };
    for (0..5) |_| {
        var x: [n]f32 = undefined;
        for (&x) |*v| v.* = rng.random().float(f32) - 0.5;
        const old = history;
        kernel.call(&history[0], &history[1], &history[2], &x, @ptrCast(&taps), &out, n / 8);
        for (0..n) |i| {
            var sum: f32 = 0;
            for (0..3) |j| sum += old[j][i] * taps[i][j];
            sum += x[i] * taps[i][3];
            try std.testing.expectEqual(sum, out[i]);
        }
        try std.testing.expectEqual(old[1], history[0]);
        try std.testing.expectEqual(old[2], history[1]);
        try std.testing.expectEqual(x, history[2]);
    }
}
fn buildResidual(allocator: std.mem.Allocator, cache: Cache) !Residual {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const rows = try b.arg(b.ptr);
    const comb = try b.arg(b.ptr);
    const mix = try b.arg(b.ptr);
    const sub = try b.arg(b.ptr);
    const l = try b.begin(try b.arg(b.size), &.{});
    const dst = try b.index(rows, l.i, 4);
    const x = try b.load(b.vf, try b.index(sub, l.i, 4), 0);
    var sums: [4]V = undefined;
    for (&sums, 0..) |*s, j| s.* = try b.mul(x, try b.broadcast(mix, j * 4));
    for (0..4) |i| {
        const v = try b.load(b.vf, dst, i * 4096 * 4);
        for (&sums, 0..) |*s, j| s.* = try b.add(s.*, try b.mul(v, try b.broadcast(comb, 4 * (4 * i + j))));
    }
    // Read all four streams before overwriting any of them.
    for (sums, 0..) |v, j| try b.store(v, dst, j * 4096 * 4);
    try b.end(l, 4, &.{});
    b.ret(null);
    return b.compile(Residual, cache);
}

fn buildConv4(allocator: std.mem.Allocator, cache: Cache) !Conv4 {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    var planes: [4]V = undefined;
    for (&planes) |*p| p.* = try b.arg(b.ptr);
    const taps = try b.arg(b.ptr);
    const out = try b.arg(b.ptr);
    const groups = try b.arg(b.size);
    const z = try b.splat(b.vf, try b.num(0));
    const l = try b.begin(try b.imm(.mul, groups, 8), &.{});
    const coeff = try b.index(taps, l.i, 16);
    var sum = z;
    for (planes, 0..) |plane, i| {
        var weights: [4]V = undefined;
        for (&weights, 0..) |*v, j| v.* = try b.load(b.float, coeff, 16 * j + i * 4);
        const x = try b.load(b.vf, try b.index(plane, l.i, 4), 0);
        sum = try b.add(sum, try b.mul(x, try f.appendStructNew(b.bb, b.vf, &weights)));
        if (i > 0) try b.store(x, try b.index(planes[i - 1], l.i, 4), 0);
    }
    try b.store(sum, try b.index(out, l.i, 4), 0);
    try b.end(l, 4, &.{});
    b.ret(null);
    return b.compile(Conv4, cache);
}

/// Complete the prediction before updating the stripe. Source and
/// destination may refer to the same KDA state.
fn buildDelta(allocator: std.mem.Allocator, cache: Cache) !Delta {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const dst = try b.arg(b.ptr);
    const src = try b.arg(b.ptr);
    const value = try b.arg(b.ptr);
    const key = try b.arg(b.ptr);
    const query = try b.arg(b.ptr);
    const decay = try b.arg(b.ptr);
    const out = try b.arg(b.ptr);
    const beta = try b.arg(b.float);
    const factor = try b.splat(b.vf, beta);
    const n = try b.icon(b.size, 128);
    const zero = try b.splat(b.vf, try b.num(0));
    const stripe = try b.begin(n, &.{});
    const a = try b.index(src, stripe.i, 4);
    const d = try b.index(dst, stripe.i, 4);
    const x = try b.index(value, stripe.i, 4);
    var diff: [4]V = undefined;
    for (&diff, 0..) |*v, i| v.* = try b.load(b.vf, x, i * 16);
    var sums: [4]V = @splat(zero);
    inline for (.{ false, true }) |update| {
        const acc = if (update) &sums else &diff;
        const l = try b.begin(n, acc);
        const row = try b.index(a, l.i, 512);
        const k = try b.broadcast(try b.index(key, l.i, 4), 0);
        const scale = try b.broadcast(try b.index(decay, l.i, 4), 0);
        const q = if (update) try b.broadcast(try b.index(query, l.i, 4), 0) else undefined;
        for (0..4) |i| {
            const cell = try b.mul(try b.load(b.vf, row, i * 16), scale);
            if (update) {
                const v = try b.add(cell, try b.mul(diff[i], k));
                try b.store(v, try b.index(d, l.i, 512), i * 16);
                sums[i] = try b.add(sums[i], try b.mul(v, q));
            } else diff[i] = try b.bin(.sub, diff[i], try b.mul(cell, k));
        }
        try b.end(l, 1, acc);
        if (!update) for (&diff) |*v| {
            v.* = try b.mul(v.*, factor);
        };
    }
    for (sums, 0..) |v, i| try b.store(v, try b.index(out, stripe.i, 4), i * 16);
    try b.end(stripe, 16, &.{});
    b.ret(null);
    return b.compile(Delta, cache);
}

/// Either four row-major cache rows or sixteen interleaved positions.
fn buildScores(allocator: std.mem.Allocator, cache: Cache, comptime interleaved: bool) !Scores {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const q = try b.arg(b.ptr);
    const rows = try b.arg(b.ptr);
    const width = try b.arg(b.size);
    const out = try b.arg(b.ptr);
    const zero = try b.num(0);
    var sums: [4]V = @splat(if (interleaved) try b.splat(b.vf, zero) else zero);
    const l = try b.begin(width, &sums);
    const qp = try b.index(q, l.i, 4);
    const x = if (interleaved) try b.broadcast(qp, 0) else try b.load(b.vf, qp, 0);
    var p = try b.index(rows, l.i, if (interleaved) 64 else 4);
    for (&sums, 0..) |*s, j| {
        if (!interleaved and j != 0) p = try b.index(p, width, 4);
        const product = try b.mul(x, try b.load(b.vf, p, if (interleaved) 16 * j else 0));
        s.* = if (interleaved) try b.add(s.*, product) else try f.appendOrderedSum(b.bb, s.*, product);
    }
    try b.end(l, if (interleaved) 1 else 4, &sums);
    for (sums, 0..) |v, i| try b.store(v, out, if (interleaved) i * 16 else i * 4);
    b.ret(null);
    return b.compile(Scores, cache);
}

fn buildValues(allocator: std.mem.Allocator, cache: Cache) !Values {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const out = try b.arg(b.ptr);
    const rows = try b.arg(b.ptr);
    const probs = try b.arg(b.ptr);
    const width = try b.arg(b.size);
    const l = try b.begin(width, &.{});
    const dst = try b.index(out, l.i, 4);
    var row = try b.index(rows, l.i, 4);
    var sums: [4]V = undefined;
    for (&sums, 0..) |*s, j| s.* = try b.load(b.vf, dst, j * 16);
    for (0..4) |i| {
        const p = try b.broadcast(probs, 4 * i);
        for (&sums, 0..) |*s, j| s.* = try b.add(s.*, try b.mul(try b.load(b.vf, row, j * 16), p));
        if (i < 3) row = try b.index(row, width, 4);
    }
    for (sums, 0..) |v, j| try b.store(v, dst, j * 16);
    try b.end(l, 16, &.{});
    b.ret(null);
    return b.compile(Values, cache);
}

fn buildValues4(allocator: std.mem.Allocator, cache: Cache, comptime row_bytes: usize) !Values4 {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const out = try b.arg(b.ptr);
    const rows = try b.arg(b.ptr);
    const probs = try b.arg(b.ptr);
    const n = try b.arg(b.size);
    const stride = try b.arg(b.size);
    var sums: [16]V = @splat(try b.splat(b.vf, try b.num(0)));
    const l = try b.begin(n, &sums);
    const row = try b.index(rows, l.i, row_bytes);
    var p = try b.index(probs, l.i, 4);
    var cols: [4]V = undefined;
    for (&cols, 0..) |*v, j| v.* = try b.load(b.vf, row, j * 16);
    for (0..4) |h| {
        const scale = try b.broadcast(p, 0);
        for (cols, 0..) |v, j| sums[4 * h + j] = try b.add(sums[4 * h + j], try b.mul(v, scale));
        if (h < 3) p = try b.index(p, stride, 4);
    }
    try b.end(l, 1, &sums);
    for (sums, 0..) |v, j| try b.store(v, out, j / 4 * 2048 + j % 4 * 16);
    b.ret(null);
    return b.compile(Values4, cache);
}
/// Peak absolute value then round to nearest with ties away from zero.
fn buildQuantize(allocator: std.mem.Allocator, cache: Cache) !Quantize {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const x = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const blocks = try b.arg(b.size);
    const zero = try b.num(0);
    const one = try b.num(1);
    const max = try b.num(127);
    const i16_t = try f.types.intern(.{ .int = .{ .bits = 16, .signedness = .signed } });
    const halves = try f.types.intern(.{ .vector = .{ .len = 8, .elem = i16_t } });
    const l = try b.begin(blocks, &.{});
    const src = try b.index(x, l.i, 128);
    const dst = try b.index(q, l.i, 32);
    var values: [8]V = undefined;
    var peaks: [8]V = undefined;
    for (&values, &peaks, 0..) |*v, *p, i| {
        v.* = try b.load(b.vf, src, 16 * i);
        p.* = try f.appendLaneOp(b.bb, b.vf, .abs, &.{v.*});
    }
    for ([_]usize{ 4, 2, 1 }) |n| {
        for (0..n) |i| peaks[i] = try f.appendLaneOp(b.bb, b.vf, .max, &.{ peaks[2 * i], peaks[2 * i + 1] });
    }
    const peak = try f.appendLaneOp(b.bb, b.float, .reduce_max, &.{peaks[0]});
    const scale = try b.bin(.div, peak, max);
    try b.store(scale, try b.index(d, l.i, 4), 0);
    const inv = try b.bin(.div, one, try b.choose(.gt, scale, zero, scale, one));
    const factor = try b.splat(b.vf, inv);
    for (0..2) |part| {
        var words: [4]V = undefined;
        for (&words, 0..) |*w, i| {
            const scaled = try b.mul(values[4 * part + i], factor);
            w.* = try f.appendLaneOp(b.bb, b.vi, .round_away, &.{scaled});
        }
        const lo = try f.appendLaneOp(b.bb, halves, .narrow, words[0..2]);
        const hi = try f.appendLaneOp(b.bb, halves, .narrow, words[2..4]);
        try b.store(try f.appendLaneOp(b.bb, b.vs, .narrow, &.{ lo, hi }), dst, part * 16);
    }
    try b.end(l, 1, &.{});
    b.ret(null);
    return b.compile(Quantize, cache);
}

fn buildQ8Rows(allocator: std.mem.Allocator, cache: Cache, comptime cols: usize, comptime pair: bool) !(if (pair) Gate128Pair else Gate128) {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const weights = try b.arg(b.ptr);
    const count = if (pair) 2 else 1;
    var q: [count]V = undefined;
    var d: [count]V = undefined;
    var out: [count]V = undefined;
    var n: V = undefined;
    for (0..count) |t| {
        q[t] = try b.arg(b.ptr);
        d[t] = try b.arg(b.ptr);
        out[t] = try b.arg(b.ptr);
        if (t == 0) n = try b.arg(b.size);
    }
    const zero = try b.splat(b.vi, try b.icon(b.int, 0));
    const init = try b.num(0);
    const l = try b.begin(try b.imm(.mul, n, 4), &.{});
    const row = try b.index(weights, l.i, cols / 32 * 34);
    var sums: [count]V = @splat(init);
    for (0..cols / 32) |k| {
        const scale = try b.halfScale(row, k * 34);
        const lo = try b.load(b.vs, row, k * 34 + 2);
        const hi = try b.load(b.vs, row, k * 34 + 18);
        for (&sums, 0..) |*s, t| {
            const a = try b.dot(zero, lo, try b.load(b.vs, q[t], k * 32));
            const dot = try b.dot(a, hi, try b.load(b.vs, q[t], k * 32 + 16));
            const factor = try b.mul(scale, try b.load(b.float, d[t], k * 4));
            s.* = try b.add(s.*, try b.mul(factor, try b.cast(b.float, try f.appendReduce(b.bb, .add, dot))));
        }
    }
    for (sums, out) |v, p| try b.store(v, try b.index(p, l.i, 4), 0);
    try b.end(l, 1, &.{});
    b.ret(null);
    return b.compile(if (pair) Gate128Pair else Gate128, cache);
}
const B = @import("host_ir.zig");
const V = ir.function.Value;
const Cache = ?*anvil.Session.ArtifactCache;

fn buildIQ3(allocator: std.mem.Allocator, cache: Cache, comptime pair: bool) !(if (pair) IQ3Pair else IQ3) {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const count = if (pair) 2 else 1;
    const row = try b.arg(b.ptr);
    var q: [count]V = undefined;
    var d: [count]V = undefined;
    var offsets: [count]V = undefined;
    var out: [count]V = undefined;
    q[0] = try b.arg(b.ptr);
    d[0] = try b.arg(b.ptr);
    offsets[0] = try b.arg(b.ptr);
    const blocks = try b.arg(b.size);
    out[0] = try b.arg(b.ptr);
    if (pair) {
        const other = try b.arg(b.ptr);
        q[1] = try b.load(b.ptr, other, @offsetOf(SecondInput, "q"));
        d[1] = try b.load(b.ptr, other, @offsetOf(SecondInput, "d"));
        offsets[1] = try b.load(b.ptr, other, @offsetOf(SecondInput, "offsets"));
        out[1] = try b.load(b.ptr, other, @offsetOf(SecondInput, "out"));
    }
    const metadata = try b.index(row, blocks, 512);
    const zero = try b.splat(b.vi, try b.icon(b.int, 0));
    var sums: [count]V = @splat(try b.splat(b.vf, try b.num(0)));
    const l = try b.begin(blocks, &sums);
    const payload = try b.index(row, l.i, 512);
    const meta = try b.index(metadata, l.i, 24);
    var scales: [4]V = undefined;
    for (&scales, 0..) |*v, i| v.* = try b.halfScale(meta, i * 2);
    const base = try f.appendStructNew(b.bb, b.vf, &scales);
    const packed_scales = try b.load(b.vi, meta, 8);
    for (0..count) |t| {
        q[t] = try b.index(q[t], l.i, 256);
        d[t] = try b.index(d[t], l.i, 32);
        offsets[t] = try b.index(offsets[t], l.i, 32);
    }
    var corrections: [count]V = undefined;
    for (0..8) |g| {
        if (g % 2 == 0) try f.appendPrefetch(b.bb, try b.at(payload, 1536 + 64 * g));
        var lo: [count]V = undefined;
        var hi: [count]V = @splat(zero);
        var qlo: [count]V = undefined;
        var qhi: [count]V = undefined;
        for (0..count) |t| {
            qlo[t] = try b.load(b.vs, q[t], 32 * g);
            qhi[t] = try b.load(b.vs, q[t], 32 * g + 16);
            if (g % 4 == 0) corrections[t] = try b.load(b.vi, offsets[t], 4 * g);
            lo[t] = try b.splat(b.vi, try b.lane(corrections[t], g % 4));
        }
        // One 32-bit activation word per four rows. Both inputs share the
        // same unpacked nibbles and each has its own odd-weight correction.
        for (0..4) |k| {
            const bytes = try b.load(b.vb, payload, 64 * g + 16 * k);
            const low = try b.bits(b.vs, try b.imm(.shl, bytes, 4));
            const high = try b.bits(b.vs, try b.imm(.bit_and, bytes, 240));
            for (0..count) |t| {
                lo[t] = try f.appendDotLane(b.bb, lo[t], low, qlo[t], @intCast(k));
                hi[t] = try f.appendDotLane(b.bb, hi[t], high, qhi[t], @intCast(k));
            }
        }
        const nibble = try b.field(packed_scales, g * 4, 15);
        const scale = try b.mul(base, try b.cast(b.vf, try b.imm(.add, try b.add(nibble, nibble), 1)));
        for (&sums, 0..) |*v, t| {
            const dots = try b.imm(.shr, try b.add(lo[t], hi[t]), 3);
            const factor = try b.mul(scale, try b.broadcast(d[t], 4 * g));
            v.* = try b.add(v.*, try b.mul(factor, try b.cast(b.vf, dots)));
        }
    }
    try b.end(l, 1, &sums);
    for (sums, out) |v, p| try b.store(v, p, 0);
    b.ret(null);
    return b.compile(if (pair) IQ3Pair else IQ3, cache);
}

pub const iq4_grid = @import("augur-weights").quant.iq_grid.kvalues_iq4nl;

fn buildIQ4(allocator: std.mem.Allocator, cache: Cache, comptime pair: bool, comptime four: bool) !(if (four) IQ4Four else if (pair) IQ4Pair else IQ4) {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const count = if (pair) 2 else 1;
    const row = try b.arg(b.ptr);
    var q: [count]V = undefined;
    var d: [count]V = undefined;
    q[0] = try b.arg(b.ptr);
    d[0] = try b.arg(b.ptr);
    const grid = try b.arg(b.ptr);
    const n = try b.arg(b.size);
    const out = if (four or pair) try b.arg(b.ptr) else undefined;
    if (four or pair) {
        const q2 = try b.arg(b.ptr);
        const d2 = try b.arg(b.ptr);
        if (pair) {
            q[1] = q2;
            d[1] = d2;
        }
    }
    const zero = try b.num(0);
    const table = try b.load(b.vs, grid, 0);
    const iz = try b.splat(b.vi, try b.icon(b.int, 0));
    var sums: [count]V = @splat(if (four) try b.splat(b.vf, zero) else zero);
    const groups = try b.icon(b.size, 8);
    const block = try b.begin(n, &sums);
    const w = try b.index(row, block.i, if (four) 544 else 136);
    var base: V = undefined;
    var high: V = undefined;
    var low: V = undefined;
    if (four) {
        var scales: [4]V = undefined;
        var hi: [4]V = undefined;
        for (0..4) |j| {
            scales[j] = try b.halfScale(w, 2 * j);
            hi[j] = try b.cast(b.int, try b.load(b.short, w, 8 + j * 2));
        }
        base = try f.appendStructNew(b.bb, b.vf, &scales);
        high = try f.appendStructNew(b.bb, b.vi, &hi);
        low = try b.load(b.vi, w, 16);
    } else {
        base = try b.halfScale(w, 0);
        high = try b.cast(b.int, try b.load(b.short, w, 2));
        low = try b.load(b.int, w, 4);
    }
    var state: [count + 2]V = undefined;
    @memcpy(state[0..count], &sums);
    state[count] = low;
    state[count + 1] = high;
    const g = try b.begin(groups, &state);
    const bytes = try b.index(try b.at(w, if (four) 32 else 8), g.i, if (four) 64 else 16);
    const code = try b.bin(.bit_or, try b.imm(.bit_and, state[count], 15), try b.imm(.shl, try b.imm(.bit_and, state[count + 1], 3), 4));
    const scale = try b.mul(base, try b.cast(if (four) b.vf else b.float, try b.imm(.sub, code, 32)));
    state[count] = try b.imm(.shr, state[count], 4);
    state[count + 1] = try b.imm(.shr, state[count + 1], 2);
    const i = try b.add(try b.imm(.mul, block.i, 8), g.i);
    var dots: [count]V = @splat(iz);
    var qlo: [count]V = undefined;
    var qhi: [count]V = undefined;
    for (0..count) |t| {
        const p = try b.index(q[t], i, 32);
        qlo[t] = try b.load(b.vs, p, 0);
        qhi[t] = try b.load(b.vs, p, 16);
    }
    for (0..(if (four) @as(usize, 4) else 1)) |k| {
        const codes = try b.load(b.vb, bytes, k * 16);
        const x = try f.appendLookup16(b.bb, table, try b.imm(.bit_and, codes, 15));
        const y = try f.appendLookup16(b.bb, table, try b.imm(.shr, codes, 4));
        for (&dots, 0..) |*v, t| {
            if (four) {
                v.* = try f.appendDotLane(b.bb, v.*, x, qlo[t], @intCast(k));
                v.* = try f.appendDotLane(b.bb, v.*, y, qhi[t], @intCast(k));
            } else {
                v.* = try b.dot(v.*, x, qlo[t]);
                v.* = try b.dot(v.*, y, qhi[t]);
            }
        }
    }
    for (dots, 0..) |dot, t| {
        const dx = try b.load(b.float, try b.index(d[t], i, 4), 0);
        const factor = try b.mul(scale, if (four) try b.splat(b.vf, dx) else dx);
        const val = if (four) try b.cast(b.vf, dot) else try b.cast(b.float, try f.appendReduce(b.bb, .add, dot));
        state[t] = try b.add(state[t], try b.mul(factor, val));
    }
    try b.end(g, 1, &state);
    @memcpy(&sums, state[0..count]);
    try b.end(block, 1, &sums);
    if (four or pair) {
        for (sums, 0..) |v, t| try b.store(v, out, if (four) 16 * t else 4 * t);
        b.ret(null);
    } else b.ret(sums[0]);
    return b.compile(if (four) IQ4Four else if (pair) IQ4Pair else IQ4, cache);
}
const ir = @import("vulcan-ir");
const Router = HostKernel(*const fn ([*]const u8, [*]const f32, i32) callconv(.c) f32);

/// Four independent accumulators, with a reduction at each tile boundary.
fn buildRouter(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !Router {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const ptr = try f.types.ptrGlobal();
    const int = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const float = try f.types.intern(.{ .float = .f32 });
    const vec = try f.types.intern(.{ .vector = .{ .len = 4, .elem = float } });
    const boolean = try f.types.intern(.bool);
    const entry = try f.appendBlock();
    const body = try f.appendBlock();
    const exit = try f.appendBlock();
    const row = try f.appendBlockParam(entry, ptr);
    const x = try f.appendBlockParam(entry, ptr);
    const bytes = try f.appendBlockParam(entry, int);
    const zero = try f.appendInst(entry, int, .{ .iconst = 0 });
    const initial = try f.appendInst(entry, float, .{ .fconst = 0 });
    const zeros = try f.appendSplat(entry, vec, initial);
    try f.setJump(entry, body, &.{ zero, zeros, zeros, zeros, zeros });
    const base = try f.appendBlockParam(body, int);
    var sums: [4]ir.function.Value = undefined;
    for (&sums) |*v| v.* = try f.appendBlockParam(body, vec);
    for (&sums, 0..) |*v, k| {
        const offset = try f.appendArithImm(body, int, .add, base, @intCast(16 * k));
        const a = try f.appendInst(body, ptr, .{ .arith = .{ .op = .add, .lhs = row, .rhs = offset } });
        const b = try f.appendInst(body, ptr, .{ .arith = .{ .op = .add, .lhs = x, .rhs = offset } });
        const av = try f.appendInst(body, vec, .{ .load = .{ .ptr = a } });
        const bv = try f.appendInst(body, vec, .{ .load = .{ .ptr = b } });
        const product = try f.appendInst(body, vec, .{ .arith = .{ .op = .mul, .lhs = av, .rhs = bv } });
        v.* = try f.appendInst(body, vec, .{ .arith = .{ .op = .add, .lhs = v.*, .rhs = product } });
    }
    const next = try f.appendArithImm(body, int, .add, base, 64);
    const more = try f.appendInst(body, boolean, .{ .icmp = .{ .op = .lt, .lhs = next, .rhs = bytes } });
    try f.appendIf(body, more, .{ .target = body, .args = &.{ next, sums[0], sums[1], sums[2], sums[3] } }, .{ .target = exit, .args = &sums });
    var result = initial;
    for (&sums) |*v| v.* = try f.appendBlockParam(exit, vec);
    for (sums) |v| {
        var sum = initial;
        for (0..4) |lane| {
            const scalar = try f.appendInst(exit, float, .{ .extract = .{ .aggregate = v, .index = @intCast(lane) } });
            sum = try f.appendInst(exit, float, .{ .arith = .{ .op = .add, .lhs = sum, .rhs = scalar } });
        }
        result = try f.appendInst(exit, float, .{ .arith = .{ .op = .add, .lhs = result, .rhs = sum } });
    }
    f.setTerminator(exit, .{ .ret = ir.function.Ret.one(result) });
    return Router.compileCached(allocator, &f, cache);
}

const Q6Int = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, i32) callconv(.c) f32);

const Q6IntPair = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, i32, [*]const i8, [*]const f32, [*]f32) callconv(.c) void);

const KDot = HostKernel(*const fn ([*]const u8, [*]const f32, usize) callconv(.c) f32);

const Format = enum { q3, q4, q6, expanded };

/// All K formats use four independent four-lane sums over each tile.
/// The paired form shares decoded weights and writes two scalar results.
fn buildKDot(allocator: std.mem.Allocator, cache: Cache, comptime format: Format, comptime pair: bool) !(if (pair) Q6Pair else KDot) {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const count = if (pair) 2 else 1;
    const weights = try b.arg(b.ptr);
    var x: [count]V = undefined;
    x[0] = try b.arg(b.ptr);
    const n = try b.arg(b.size);
    if (pair) x[1] = try b.arg(b.ptr);
    const out = if (pair) try b.arg(b.ptr) else undefined;
    const bytes = try f.types.intern(.{ .vector = .{ .len = 4, .elem = b.signed } });
    const zero = try b.num(0);
    var sums: [4 * count]V = @splat(try b.splat(b.vf, zero));
    const l = try b.begin(n, &sums);
    const row = try b.index(weights, l.i, switch (format) {
        .q3 => 110,
        .q4 => 144,
        .q6 => 210,
        .expanded => 320,
    });
    for (&x) |*p| p.* = try b.index(p.*, l.i, 1024);
    const d = if (format == .expanded) undefined else try b.halfScale(row, switch (format) {
        .q3 => 108,
        .q4 => 0,
        .q6 => 208,
        .expanded => unreachable,
    });
    const dm = if (format == .q4) try b.halfScale(row, 2) else undefined;
    for (0..16) |i| {
        const g = i / 2;
        const h = i % 2;
        var scale: V = undefined;
        var minimum: V = undefined;
        switch (format) {
            .q3 => {
                const a = try b.cast(b.int, try b.load(b.byte, row, 96 + i % 8));
                const c = try b.cast(b.int, try b.load(b.byte, row, 104 + i % 4));
                const code = try b.bin(.bit_or, try b.field(a, i / 8 * 4, 15), try b.imm(.shl, try b.field(c, i / 4 * 2, 3), 4));
                scale = try b.mul(d, try b.cast(b.float, try b.imm(.sub, code, 32)));
            },
            .q4 => {
                for (0..2) |j| {
                    const a = try b.cast(b.int, try b.load(b.byte, row, 4 + g % 4 + j * 4));
                    const code = if (g < 4) try b.imm(.bit_and, a, 63) else try b.bin(.bit_or, try b.field(try b.cast(b.int, try b.load(b.byte, row, 8 + g)), 4 * j, 15), try b.imm(.shl, try b.imm(.shr, a, 6), 4));
                    const v = try b.mul(if (j == 0) d else dm, try b.cast(b.float, code));
                    if (j == 0) scale = v else minimum = try b.splat(b.vf, v);
                }
            },
            .q6 => scale = try b.mul(d, try b.cast(b.float, try b.cast(b.int, try b.load(b.signed, row, 192 + i)))),
            .expanded => scale = try b.load(b.float, row, 256 + i * 4),
        }
        const factor = try b.splat(b.vf, scale);
        for (0..4) |j| {
            const off = h * 16 + j * 4;
            const codes = switch (format) {
                .q3 => blk: {
                    const a = try b.load(bytes, row, 32 + g / 4 * 32 + off);
                    const c = try b.load(bytes, row, off);
                    const low = try b.field(try b.cast(b.vi, a), g % 4 * 2, 3);
                    const high = try b.field(try b.cast(b.vi, c), g, 1);
                    break :blk try b.imm(.sub, try b.bin(.bit_or, low, try b.imm(.shl, high, 2)), 4);
                },
                .q4 => try b.field(try b.cast(b.vi, try b.load(bytes, row, 16 + g / 2 * 32 + off)), g % 2 * 4, 15),
                .q6 => blk: {
                    const a = try b.load(bytes, row, g / 4 * 64 + g % 2 * 32 + off);
                    const c = try b.load(bytes, row, 128 + g / 4 * 32 + off);
                    const low = try b.field(try b.cast(b.vi, a), g % 4 / 2 * 4, 15);
                    const high = try b.field(try b.cast(b.vi, c), g % 4 * 2, 3);
                    break :blk try b.imm(.sub, try b.bin(.bit_or, low, try b.imm(.shl, high, 4)), 32);
                },
                .expanded => try b.cast(b.vi, try b.load(bytes, row, i * 16 + j * 4)),
            };
            const scaled = try b.mul(factor, try b.cast(b.vf, codes));
            const w = if (format == .q4) try b.bin(.sub, scaled, minimum) else scaled;
            for (x, 0..) |p, t| {
                const a = try b.load(b.vf, p, i * 64 + j * 16);
                sums[t * 4 + j] = try b.add(sums[t * 4 + j], try b.mul(w, a));
            }
        }
    }
    try b.end(l, 1, &sums);
    for (0..count) |t| {
        var total = zero;
        for (sums[t * 4 ..][0..4]) |v| total = try b.add(total, try f.appendOrderedSum(b.bb, zero, v));
        if (pair) try b.store(total, out, t * 4) else b.ret(total);
    }
    if (pair) b.ret(null);
    return b.compile(if (pair) Q6Pair else KDot, cache);
}
const RouterPair = HostKernel(*const fn ([*]const u8, [*]const f32, [*]const f32, usize, *[2]f32) callconv(.c) void);

/// Share the weight load, preserving the single-row kernel's four independent
/// sums and its lane-by-lane reduction at each 1024-element boundary.
fn buildRouterPair(allocator: std.mem.Allocator, cache: Cache) !RouterPair {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const row = try b.arg(b.ptr);
    const xs = [2]V{ try b.arg(b.ptr), try b.arg(b.ptr) };
    const count = try b.arg(b.size);
    const out = try b.arg(b.ptr);
    const zero = try b.num(0);
    var sums: [8]V = @splat(try b.splat(b.vf, zero));
    const loop = try b.begin(count, &sums);
    const w = try b.index(row, loop.i, 4);
    const inputs = [2]V{ try b.index(xs[0], loop.i, 4), try b.index(xs[1], loop.i, 4) };
    for (0..4) |j| {
        const weight = try b.load(b.vf, w, j * 16);
        for (inputs, 0..) |x, t| {
            const s = &sums[4 * t + j];
            s.* = try b.add(s.*, try b.mul(weight, try b.load(b.vf, x, j * 16)));
        }
    }
    try b.end(loop, 16, &sums);
    for (0..2) |t| {
        var total = zero;
        for (sums[4 * t ..][0..4]) |v| {
            var sum = zero;
            for (0..4) |lane| sum = try b.add(sum, try b.lane(v, lane));
            total = try b.add(total, sum);
        }
        try b.store(total, out, 4 * t);
    }
    b.ret(null);
    return b.compile(RouterPair, cache);
}
