//! Vector loops that the four Qwen layer kinds share.

const std = @import("std");
const builtin = @import("builtin");
const vector = @import("../vector.zig");

pub const lanes = vector.lanes;
pub const Vec = vector.Vec;

pub fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc0: Vec = @splat(0);
    var acc1: Vec = @splat(0);
    var i: usize = 0;
    while (i + 2 * lanes <= a.len) : (i += 2 * lanes) {
        acc0 = @mulAdd(Vec, a[i..][0..lanes].*, b[i..][0..lanes].*, acc0);
        acc1 = @mulAdd(Vec, a[i + lanes ..][0..lanes].*, b[i + lanes ..][0..lanes].*, acc1);
    }
    var total = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) total += a[i] * b[i];
    return total;
}

/// `row += scale * x`
pub fn axpy(row: []f32, x: []const f32, scale: f32) void {
    std.debug.assert(row.len == x.len);
    const s: Vec = @splat(scale);
    var i: usize = 0;
    while (i + lanes <= row.len) : (i += lanes) {
        row[i..][0..lanes].* = @mulAdd(Vec, s, x[i..][0..lanes].*, row[i..][0..lanes].*);
    }
    while (i < row.len) : (i += 1) row[i] += scale * x[i];
}

pub fn sumSquares(x: []const f32) f32 {
    return dot(x, x);
}

pub fn sigmoidVec(x: Vec) Vec {
    const one: Vec = @splat(1);
    return one / (one + vector.exp(-x));
}

pub fn sigmoid(x: f32) f32 {
    return sigmoidVec(@splat(x))[0];
}

pub fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

/// Eight or sixteen bf16 values at any byte offset. A bf16 is the top half of an f32.
inline fn loadBf16(bytes: []const u8, at: usize) Vec {
    const raw = vector.read(@Vector(lanes, u16), bytes[at..][0 .. lanes * 2]);
    const high: @Vector(lanes, u32) = raw;
    return @bitCast(high << @as(@Vector(lanes, u5), @splat(16)));
}

fn scalarBf16(bytes: []const u8, at: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[at..][0..2], .little)) << 16);
}

/// Dot of a bf16 row with `x`. The order of the sums depends on `x.len` only.
pub fn dotBf16(row: []const u8, x: []const f32) f32 {
    std.debug.assert(row.len == x.len * 2);
    var acc0: Vec = @splat(0);
    var acc1: Vec = @splat(0);
    var i: usize = 0;
    while (i + 2 * lanes <= x.len) : (i += 2 * lanes) {
        acc0 = @mulAdd(Vec, loadBf16(row, i * 2), x[i..][0..lanes].*, acc0);
        acc1 = @mulAdd(Vec, loadBf16(row, (i + lanes) * 2), x[i + lanes ..][0..lanes].*, acc1);
    }
    var total = @reduce(.Add, acc0 + acc1);
    while (i < x.len) : (i += 1) total += scalarBf16(row, i * 2) * x[i];
    return total;
}

test "dotBf16 equals the f32 dot of the widened row" {
    var bytes: [2 * 53]u8 = undefined;
    var wide: [53]f32 = undefined;
    var x: [53]f32 = undefined;
    for (0..53) |i| {
        const bits: u16 = 0x3f00 +% @as(u16, @intCast(i * 37 % 200));
        std.mem.writeInt(u16, bytes[i * 2 ..][0..2], bits, .little);
        wide[i] = @bitCast(@as(u32, bits) << 16);
        x[i] = @as(f32, @floatFromInt(i)) * 0.125 - 3.0;
    }
    try std.testing.expectApproxEqRel(dot(&wide, &x), dotBf16(&bytes, &x), 1e-6);
}

/// `vector.exp` for any width. The inputs stop at -87 and 88.
pub fn expN(comptime n: usize, x: @Vector(n, f32)) @Vector(n, f32) {
    const V = @Vector(n, f32);
    const Int = @Vector(n, i32);
    const v = @max(@min(x, @as(V, @splat(88))), @as(V, @splat(-87)));
    const k = @round(v * @as(V, @splat(1.44269504088896341)));
    const r = @mulAdd(V, k, @splat(-1.42860682030941723212e-6), @mulAdd(V, k, @splat(-0.693145751953125), v));
    var p: V = @splat(1.9875691500e-4);
    inline for (.{ 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1.0, 1.0 }) |c| p = @mulAdd(V, p, r, @splat(c));
    const power = (@as(Int, @intFromFloat(k)) + @as(Int, @splat(127))) << @splat(23);
    return p * @as(V, @bitCast(power));
}

pub fn sigmoidN(comptime n: usize, x: @Vector(n, f32)) @Vector(n, f32) {
    const one: @Vector(n, f32) = @splat(1);
    return one / (one + expN(n, -x));
}

/// `1 / (1 + exp(-x))` with an exp of degree four. The error is below 2e-5 for every `x`.
pub fn sigmoidCoarseN(comptime n: usize, x: @Vector(n, f32)) @Vector(n, f32) {
    const V = @Vector(n, f32);
    const Int = @Vector(n, i32);
    const v = @max(@min(-x, @as(V, @splat(88))), @as(V, @splat(-87)));
    const k = @round(v * @as(V, @splat(1.44269504088896341)));
    const r = @mulAdd(V, k, @splat(-1.42860682030941723212e-6), @mulAdd(V, k, @splat(-0.693145751953125), v));
    var p: V = @splat(1.0 / 24.0);
    inline for (.{ 1.0 / 6.0, 0.5, 1.0, 1.0 }) |c| p = @mulAdd(V, p, r, @splat(c));
    const power = (@as(Int, @intFromFloat(k)) + @as(Int, @splat(127))) << @splat(23);
    const one: V = @splat(1);
    return one / (one + p * @as(V, @bitCast(power)));
}

test "the coarse sigmoid stays within 2e-5 of the exact one" {
    var worst: f32 = 0;
    var x: f32 = -40;
    while (x < 40) : (x += 0.0137) {
        const got = sigmoidCoarseN(8, @splat(x))[0];
        const want: f32 = @floatCast(1.0 / (1.0 + @exp(-@as(f64, x))));
        worst = @max(worst, @abs(got - want));
    }
    try std.testing.expect(worst < 2e-5);
}

/// Lets a fixed set of threads wait for each other inside one pool range. Every thread of the
/// set must call `wait` for every round, in the same order.
pub const SpinBarrier = struct {
    parts: u32,
    count: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),

    /// Returns when all `parts` threads have reached round `round`. Rounds count from one.
    pub fn wait(self: *SpinBarrier, round: u32) void {
        _ = self.count.fetchAdd(1, .acq_rel);
        const goal = round * self.parts;
        var spins: u32 = 0;
        while (self.count.load(.acquire) < goal) {
            spins +%= 1;
            if (spins % 4096 == 0) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
        }
    }
};

test "expN with the width of Vec gives the bits of vector.exp" {
    var values: [lanes]f32 = undefined;
    for (&values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.7 - 5.0;
    const x: Vec = values;
    try std.testing.expectEqual(@as([lanes]f32, vector.exp(x)), @as([lanes]f32, expN(lanes, x)));
    const eight = sigmoidN(8, @as(@Vector(8, f32), @splat(0.5)));
    try std.testing.expectApproxEqRel(@as(f32, 0.6224593), eight[3], 1e-6);
}

/// `out[i] = silu(in[i] * scale)`. The value of an element does not depend on where it is.
pub fn siluScaled(out: []f32, in: []const f32, scale: f32) void {
    std.debug.assert(out.len == in.len);
    const s: Vec = @splat(scale);
    var i: usize = 0;
    while (i + lanes <= in.len) : (i += lanes) out[i..][0..lanes].* = vector.silu(@as(Vec, in[i..][0..lanes].*) * s);
    while (i < in.len) : (i += 1) out[i] = silu(in[i] * scale);
}

test "siluScaled gives the same bits at every position" {
    var x: [3 * lanes + 3]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.9 - 17.0;
    var whole: [x.len]f32 = undefined;
    siluScaled(&whole, &x, 0.25);
    for (x, whole) |v, got| try std.testing.expectEqual(silu(v * 0.25), got);
}

/// A bf16 is the top half of an f32. This rounds to nearest, ties to even.
pub fn toBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if (x != x) return @intCast((bits >> 16) | 0x40);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

pub fn fromBf16(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

/// `lanes` values at any element offset, widened to f32. `E` is `f32` or `u16` for bf16.
inline fn loadVec(comptime E: type, p: [*]const E) Vec {
    if (E == f32) return p[0..lanes].*;
    const raw: @Vector(lanes, u16) = p[0..lanes].*;
    const wide: @Vector(lanes, u32) = raw;
    return @bitCast(wide << @as(@Vector(lanes, u5), @splat(16)));
}

inline fn widen(comptime E: type, x: E) f32 {
    return if (E == f32) x else fromBf16(x);
}

/// Queries and keys that one step of `scoreTile` holds in registers. Their product is `lanes`.
pub const tile_q = if (lanes >= 16) 4 else 2;
pub const tile_k = lanes / tile_q;

fn pairAdd(a: Vec, b: Vec) Vec {
    const evens = comptime blk: {
        var m: [lanes]i32 = undefined;
        for (0..lanes) |i| m[i] = if (2 * i < lanes) @intCast(2 * i) else ~@as(i32, @intCast(2 * i - lanes));
        break :blk m;
    };
    const odds = comptime blk: {
        var m: [lanes]i32 = undefined;
        for (0..lanes) |i| m[i] = if (2 * i + 1 < lanes) @intCast(2 * i + 1) else ~@as(i32, @intCast(2 * i + 1 - lanes));
        break :blk m;
    };
    return @shuffle(f32, a, b, evens) + @shuffle(f32, a, b, odds);
}

/// Sums the lanes of each of `lanes` vectors, in few shuffles. Lane `j` of the result is the sum
/// of vector `reduce_order[j]`.
fn reduceAll(acc: [lanes]Vec) Vec {
    var cur = acc;
    comptime var n: usize = lanes;
    inline while (n > 1) : (n /= 2) {
        var next: [lanes]Vec = undefined;
        inline for (0..n / 2) |i| next[i] = pairAdd(cur[2 * i], cur[2 * i + 1]);
        cur = next;
    }
    return cur[0];
}

const reduce_order = blk: {
    @setEvalBranchQuota(10000);
    var accs: [lanes]Vec = undefined;
    for (0..lanes) |k| accs[k] = @splat(@as(f32, @floatFromInt(k + 1)));
    const r = reduceAll(accs);
    var order: [lanes]usize = undefined;
    for (0..lanes) |j| order[j] = @as(usize, @intFromFloat(r[j])) / lanes - 1;
    break :blk order;
};

/// `out[t * stride + q] = scale * dot(qs[q][0..n], ks[t][0..n])`. `stride` is at least `qs.len`.
/// Several queries and keys go through one loop, so a key is read once for all of them.
pub fn scoreTile(comptime E: type, n: usize, qs: []const [*]const f32, ks: []const [*]const E, scale: f32, out: []f32, stride: usize) void {
    scoreTileQ(f32, E, n, qs, ks, scale, out, stride);
}

/// True when the CPU has `vdpbf16ps`, which adds two products of bf16 pairs to each lane.
pub const has_bf16_dot = lanes == 16 and builtin.cpu.arch == .x86_64 and
    std.Target.x86.featureSetHas(builtin.cpu.features, .avx512bf16);

/// `acc[i] += a[2i] * b[2i] + a[2i+1] * b[2i+1]`, with the bf16 pairs in the lanes of `a` and `b`.
inline fn dpbf16(acc: Vec, a: Vec, b: Vec) Vec {
    return asm volatile ("vdpbf16ps %[b], %[a], %[acc]"
        : [acc] "=v" (-> Vec),
        : [a] "v" (a),
          [b] "v" (b),
          [in] "0" (acc),
    );
}

/// `scoreTile` with queries and keys of the types `Q` and `E`. Two bf16 types use `vdpbf16ps`
/// when the CPU has it.
pub fn scoreTileQ(comptime Q: type, comptime E: type, n: usize, qs: []const [*]const Q, ks: []const [*]const E, scale: f32, out: []f32, stride: usize) void {
    std.debug.assert(stride >= qs.len and out.len >= (ks.len -| 1) * stride + qs.len);
    const pairs = comptime has_bf16_dot and Q == u16 and E == u16;
    if (n % lanes != 0) {
        for (0..ks.len) |t| for (0..qs.len) |q| {
            var sum: f32 = 0;
            for (0..n) |d| sum += widen(Q, qs[q][d]) * widen(E, ks[t][d]);
            out[t * stride + q] = sum * scale;
        };
        return;
    }
    if (pairs and n % (2 * lanes) == 0) return scorePairs(n, qs, ks, scale, out, stride);
    var q0: usize = 0;
    while (q0 < qs.len) : (q0 += tile_q) {
        var qp: [tile_q][*]const Q = undefined;
        inline for (0..tile_q) |i| qp[i] = qs[@min(q0 + i, qs.len - 1)];
        var t0: usize = 0;
        while (t0 < ks.len) : (t0 += tile_k) {
            var kp: [tile_k][*]const E = undefined;
            inline for (0..tile_k) |i| kp[i] = ks[@min(t0 + i, ks.len - 1)];
            const zero: Vec = @splat(0);
            var acc: [lanes]Vec = @splat(zero);
            var d: usize = 0;
            while (d < n) : (d += lanes) {
                var qv: [tile_q]Vec = undefined;
                inline for (0..tile_q) |i| qv[i] = loadVec(Q, qp[i] + d);
                inline for (0..tile_k) |j| {
                    const kv = loadVec(E, kp[j] + d);
                    inline for (0..tile_q) |i| acc[j * tile_q + i] = @mulAdd(Vec, qv[i], kv, acc[j * tile_q + i]);
                }
            }
            const sums: [lanes]f32 = reduceAll(acc) * @as(Vec, @splat(scale));
            inline for (0..lanes) |lane| {
                const which = comptime reduce_order[lane];
                const t = t0 + which / tile_q;
                const q = q0 + which % tile_q;
                if (t < ks.len and q < qs.len) out[t * stride + q] = sums[lane];
            }
        }
    }
}

/// `o[q] = o[q] * alpha[q] + sum over t of p[t * stride + q] * vs[t][0..n]`, for `q < nq`. `p` and
/// `o` have rows up to the next multiple of `tile_q`, and the values of those rows do not matter.
pub fn weighTile(comptime E: type, n: usize, nq: usize, p: []const f32, stride: usize, vs: []const [*]const E, alpha: []const f32, o: []f32) void {
    if (n % lanes != 0) {
        for (0..nq) |q| {
            const row = o[q * n ..][0..n];
            for (row) |*x| x.* *= alpha[q];
            for (0..vs.len) |t| for (row, 0..) |*x, d| {
                x.* += p[t * stride + q] * widen(E, vs[t][d]);
            };
        }
        return;
    }
    const nvec = n / lanes;
    if (nvec % 4 == 0) return weighGroups(E, 4, n, nq, p, stride, vs, alpha, o);
    if (nvec % 2 == 0) return weighGroups(E, 2, n, nq, p, stride, vs, alpha, o);
    return weighGroups(E, 1, n, nq, p, stride, vs, alpha, o);
}

fn weighGroups(comptime E: type, comptime dv: usize, n: usize, nq: usize, p: []const f32, stride: usize, vs: []const [*]const E, alpha: []const f32, o: []f32) void {
    var q0: usize = 0;
    while (q0 < nq) : (q0 += tile_q) {
        var d0: usize = 0;
        while (d0 < n) : (d0 += dv * lanes) {
            var acc: [tile_q][dv]Vec = undefined;
            inline for (0..tile_q) |i| {
                const a: Vec = @splat(alpha[q0 + i]);
                inline for (0..dv) |j| acc[i][j] = @as(Vec, o[(q0 + i) * n + d0 + j * lanes ..][0..lanes].*) * a;
            }
            for (vs, 0..) |v, t| {
                var vv: [dv]Vec = undefined;
                inline for (0..dv) |j| vv[j] = loadVec(E, v + d0 + j * lanes);
                inline for (0..tile_q) |i| {
                    const b: Vec = @splat(p[t * stride + q0 + i]);
                    inline for (0..dv) |j| acc[i][j] = @mulAdd(Vec, b, vv[j], acc[i][j]);
                }
            }
            inline for (0..tile_q) |i| inline for (0..dv) |j| {
                o[(q0 + i) * n + d0 + j * lanes ..][0..lanes].* = acc[i][j];
            };
        }
    }
}

fn scorePairs(n: usize, qs: []const [*]const u16, ks: []const [*]const u16, scale: f32, out: []f32, stride: usize) void {
    var q0: usize = 0;
    while (q0 < qs.len) : (q0 += tile_q) {
        var qp: [tile_q][*]const u16 = undefined;
        inline for (0..tile_q) |i| qp[i] = qs[@min(q0 + i, qs.len - 1)];
        var t0: usize = 0;
        while (t0 < ks.len) : (t0 += tile_k) {
            var kp: [tile_k][*]const u16 = undefined;
            inline for (0..tile_k) |i| kp[i] = ks[@min(t0 + i, ks.len - 1)];
            const zero: Vec = @splat(0);
            var acc: [lanes]Vec = @splat(zero);
            var d: usize = 0;
            while (d < n) : (d += 2 * lanes) {
                var qv: [tile_q]Vec = undefined;
                inline for (0..tile_q) |i| qv[i] = @bitCast(@as(@Vector(2 * lanes, u16), (qp[i] + d)[0 .. 2 * lanes].*));
                inline for (0..tile_k) |j| {
                    const kv: Vec = @bitCast(@as(@Vector(2 * lanes, u16), (kp[j] + d)[0 .. 2 * lanes].*));
                    inline for (0..tile_q) |i| acc[j * tile_q + i] = dpbf16(acc[j * tile_q + i], qv[i], kv);
                }
            }
            const sums: [lanes]f32 = reduceAll(acc) * @as(Vec, @splat(scale));
            inline for (0..lanes) |lane| {
                const which = comptime reduce_order[lane];
                const t = t0 + which / tile_q;
                const q = q0 + which % tile_q;
                if (t < ks.len and q < qs.len) out[t * stride + q] = sums[lane];
            }
        }
    }
}

const U32s = @Vector(lanes, u32);

fn roundBf16(x: Vec) U32s {
    const bits: U32s = @bitCast(x);
    const one: U32s = @splat(1);
    const half: U32s = @splat(0x7fff);
    return (bits + half + ((bits >> @as(@Vector(lanes, u5), @splat(16))) & one)) >> @as(@Vector(lanes, u5), @splat(16));
}

/// Rounds the rows `2k` and `2k + 1` of the weights `s` to bf16 and puts them in one word, the
/// even row in the low half, as `weighPairs` reads them. `stride` is a multiple of `lanes`.
pub fn packPairs(s: []const f32, stride: usize, npairs: usize, pw: []u32) void {
    std.debug.assert(stride % lanes == 0);
    const shift: @Vector(lanes, u5) = @splat(16);
    for (0..npairs) |k| {
        var c: usize = 0;
        while (c < stride) : (c += lanes) {
            const lo = roundBf16(s[2 * k * stride + c ..][0..lanes].*);
            const hi = roundBf16(s[(2 * k + 1) * stride + c ..][0..lanes].*);
            pw[k * stride + c ..][0..lanes].* = lo | (hi << shift);
        }
    }
}

const Pair = if (has_bf16_dot) Vec else struct { lo: Vec, hi: Vec };

inline fn loadPair(p: [*]const u16) Pair {
    const raw: @Vector(2 * lanes, u16) = p[0 .. 2 * lanes].*;
    if (comptime has_bf16_dot) return @bitCast(raw);
    const evens = comptime blk: {
        var m: [lanes]i32 = undefined;
        for (0..lanes) |i| m[i] = 2 * i;
        break :blk m;
    };
    const odds = comptime blk: {
        var m: [lanes]i32 = undefined;
        for (0..lanes) |i| m[i] = 2 * i + 1;
        break :blk m;
    };
    const shift: @Vector(lanes, u5) = @splat(16);
    const lo: U32s = @shuffle(u16, raw, undefined, evens);
    const hi: U32s = @shuffle(u16, raw, undefined, odds);
    return .{ .lo = @bitCast(lo << shift), .hi = @bitCast(hi << shift) };
}

inline fn pairStep(acc: Vec, v: Pair, word: u32) Vec {
    if (comptime has_bf16_dot) {
        const w: U32s = @splat(word);
        return dpbf16(acc, v, @bitCast(w));
    }
    const even: Vec = @splat(@as(f32, @bitCast(word << 16)));
    const odd: Vec = @splat(@as(f32, @bitCast(word & 0xffff0000)));
    return @mulAdd(Vec, odd, v.hi, @mulAdd(Vec, even, v.lo, acc));
}

/// `o[q] = o[q] * alpha[q] + sum over k of the pair of weights pw[k * stride + q] times the pair of
/// values at vs[k]`, for `q < nq`. A pair of values holds the positions `2k` and `2k + 1` side
/// by side: for each dimension the even position, then the odd one. The weights are bf16 and
/// the sums are f32.
pub fn weighPairs(n: usize, nq: usize, pw: []const u32, stride: usize, vs: []const [*]const u16, alpha: []const f32, o: []f32) void {
    if (n % lanes != 0) {
        for (0..nq) |q| {
            const row = o[q * n ..][0..n];
            for (row) |*x| x.* *= alpha[q];
            for (vs, 0..) |v, k| {
                const word = pw[k * stride + q];
                const even: f32 = @bitCast(word << 16);
                const odd: f32 = @bitCast(word & 0xffff0000);
                for (row, 0..) |*x, d| x.* += even * fromBf16(v[2 * d]) + odd * fromBf16(v[2 * d + 1]);
            }
        }
        return;
    }
    const nvec = n / lanes;
    if (nvec % 4 == 0) return weighPairGroups(4, n, nq, pw, stride, vs, alpha, o);
    if (nvec % 2 == 0) return weighPairGroups(2, n, nq, pw, stride, vs, alpha, o);
    return weighPairGroups(1, n, nq, pw, stride, vs, alpha, o);
}

fn weighPairGroups(comptime dv: usize, n: usize, nq: usize, pw: []const u32, stride: usize, vs: []const [*]const u16, alpha: []const f32, o: []f32) void {
    var q0: usize = 0;
    while (q0 < nq) : (q0 += tile_q) {
        var d0: usize = 0;
        while (d0 < n) : (d0 += dv * lanes) {
            var acc: [tile_q][dv]Vec = undefined;
            inline for (0..tile_q) |i| {
                const a: Vec = @splat(alpha[q0 + i]);
                inline for (0..dv) |j| acc[i][j] = @as(Vec, o[(q0 + i) * n + d0 + j * lanes ..][0..lanes].*) * a;
            }
            for (vs, 0..) |v, k| {
                var vv: [dv]Pair = undefined;
                inline for (0..dv) |j| vv[j] = loadPair(v + 2 * (d0 + j * lanes));
                inline for (0..tile_q) |i| {
                    const word = pw[k * stride + q0 + i];
                    inline for (0..dv) |j| acc[i][j] = pairStep(acc[i][j], vv[j], word);
                }
            }
            inline for (0..tile_q) |i| inline for (0..dv) |j| {
                o[(q0 + i) * n + d0 + j * lanes ..][0..lanes].* = acc[i][j];
            };
        }
    }
}

test "toBf16 rounds to nearest even" {
    try std.testing.expectEqual(@as(u16, 0x3f80), toBf16(1.0));
    // Halfway between two bf16 values goes to the even one.
    try std.testing.expectEqual(@as(u16, 0x3f80), toBf16(@bitCast(@as(u32, 0x3f808000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), toBf16(@bitCast(@as(u32, 0x3f818000))));
    try std.testing.expectEqual(@as(u16, 0x3f81), toBf16(@bitCast(@as(u32, 0x3f808001))));
    try std.testing.expectEqual(@as(u16, 0x7f80), toBf16(std.math.inf(f32)));
    try std.testing.expect(std.math.isNan(fromBf16(toBf16(std.math.nan(f32)))));
}

fn fillTest(out: []f32, seed: u32) void {
    var s: u32 = seed;
    for (out) |*x| {
        s = s *% 1664525 +% 1013904223;
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast(s >> 8)) - (1 << 23))) / @as(f32, 1 << 23);
    }
}

test "scoreTile and weighTile equal the plain loops for any counts and both formats" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 3 * lanes, 20 }) |n| for ([_]usize{ 1, 5, 13 }) |nq| for ([_]usize{ 1, 6, 9 }) |nk| {
        const q = try gpa.alloc(f32, nq * n);
        defer gpa.free(q);
        const k = try gpa.alloc(f32, nk * n);
        defer gpa.free(k);
        fillTest(q, 1);
        fillTest(k, 2);
        const k16 = try gpa.alloc(u16, nk * n);
        defer gpa.free(k16);
        for (k16, k) |*h, x| h.* = toBf16(x);
        const qs = try gpa.alloc([*]const f32, nq);
        defer gpa.free(qs);
        for (qs, 0..) |*p, i| p.* = q[i * n ..].ptr;
        const ks = try gpa.alloc([*]const f32, nk);
        defer gpa.free(ks);
        const ks16 = try gpa.alloc([*]const u16, nk);
        defer gpa.free(ks16);
        for (0..nk) |i| {
            ks[i] = k[i * n ..].ptr;
            ks16[i] = k16[i * n ..].ptr;
        }
        const stride = (nq + lanes - 1) / lanes * lanes;
        const out = try gpa.alloc(f32, nk * stride);
        defer gpa.free(out);
        const out16 = try gpa.alloc(f32, nk * stride);
        defer gpa.free(out16);
        scoreTile(f32, n, qs, ks, 0.5, out, stride);
        scoreTile(u16, n, qs, ks16, 0.5, out16, stride);
        for (0..nk) |t| for (0..nq) |i| {
            var want: f32 = 0;
            var want16: f32 = 0;
            for (0..n) |d| {
                want += q[i * n + d] * k[t * n + d];
                want16 += q[i * n + d] * fromBf16(k16[t * n + d]);
            }
            try std.testing.expectApproxEqAbs(want * 0.5, out[t * stride + i], 1e-5);
            try std.testing.expectApproxEqAbs(want16 * 0.5, out16[t * stride + i], 1e-5);
        };

        // The same values as weights over the keys, as values.
        const rows = (nq + tile_q - 1) / tile_q * tile_q;
        const o = try gpa.alloc(f32, rows * n);
        defer gpa.free(o);
        const was = try gpa.alloc(f32, rows * n);
        defer gpa.free(was);
        fillTest(o, 3);
        @memcpy(was, o);
        const alpha = try gpa.alloc(f32, rows);
        defer gpa.free(alpha);
        for (alpha, 0..) |*a, i| a.* = 0.25 + 0.1 * @as(f32, @floatFromInt(i));
        const p = try gpa.alloc(f32, nk * stride);
        defer gpa.free(p);
        fillTest(p, 4);
        weighTile(u16, n, nq, p, stride, ks16, alpha, o);
        for (0..nq) |i| for (0..n) |d| {
            var want: f32 = was[i * n + d] * alpha[i];
            for (0..nk) |t| want += p[t * stride + i] * fromBf16(k16[t * n + d]);
            try std.testing.expectApproxEqAbs(want, o[i * n + d], 1e-5);
        };
    };
}

test "bf16 pair weights and values give the sums of their products" {
    const n = 4 * lanes;
    const nq = 6;
    const stride = lanes;
    const npairs = 3;
    var rng = std.Random.DefaultPrng.init(7);
    const r = rng.random();
    var s: [2 * npairs * stride]f32 = undefined;
    for (&s) |*x| x.* = r.float(f32);
    var vals: [npairs][n * 2]u16 = undefined;
    for (&vals) |*row| for (row.*[0..]) |*x| {
        x.* = toBf16(r.float(f32) * 2 - 1);
    };
    var vs: [npairs][*]const u16 = undefined;
    for (&vs, &vals) |*p, *row| p.* = row;
    var pw: [npairs * stride]u32 = undefined;
    packPairs(&s, stride, npairs, &pw);

    var o: [8 * n]f32 = undefined;
    for (&o) |*x| x.* = r.float(f32);
    var want: [8 * n]f32 = o;
    var alpha: [8]f32 = .{ 0.5, 1, 2, 0.25, 1, 1, 1, 1 };
    for (0..nq) |q| for (0..n) |d| {
        var sum = want[q * n + d] * alpha[q];
        for (0..npairs) |k| {
            const even = fromBf16(toBf16(s[2 * k * stride + q]));
            const odd = fromBf16(toBf16(s[(2 * k + 1) * stride + q]));
            sum += even * fromBf16(vals[k][2 * d]) + odd * fromBf16(vals[k][2 * d + 1]);
        }
        want[q * n + d] = sum;
    };
    weighPairs(n, 8, &pw, stride, &vs, &alpha, &o);
    for (0..nq) |q| for (0..n) |d| try std.testing.expectApproxEqAbs(want[q * n + d], o[q * n + d], 1e-5);

    // A width that is not a multiple of the vector takes the scalar loop and gives the same sums.
    const odd_n = n + 3;
    var odd_vals: [npairs][odd_n * 2]u16 = undefined;
    for (&odd_vals) |*row| for (row.*[0..]) |*x| {
        x.* = toBf16(r.float(f32));
    };
    for (&vs, &odd_vals) |*p, *row| p.* = row;
    var odd_o: [nq * odd_n]f32 = @splat(0);
    var one: [nq]f32 = @splat(1);
    weighPairs(odd_n, nq, &pw, stride, &vs, &one, &odd_o);
    for (0..nq) |q| for (0..odd_n) |d| {
        var sum: f32 = 0;
        for (0..npairs) |k| {
            const even = fromBf16(toBf16(s[2 * k * stride + q]));
            const odd = fromBf16(toBf16(s[(2 * k + 1) * stride + q]));
            sum += even * fromBf16(odd_vals[k][2 * d]) + odd * fromBf16(odd_vals[k][2 * d + 1]);
        }
        try std.testing.expectApproxEqAbs(sum, odd_o[q * odd_n + d], 1e-5);
    };
}

test "scores with bf16 queries and keys match the products of the rounded values" {
    const n = 4 * lanes;
    var rng = std.Random.DefaultPrng.init(11);
    const r = rng.random();
    var qv: [5][n]u16 = undefined;
    var kv: [7][n]u16 = undefined;
    for (&qv) |*row| for (row.*[0..]) |*x| {
        x.* = toBf16(r.float(f32) * 2 - 1);
    };
    for (&kv) |*row| for (row.*[0..]) |*x| {
        x.* = toBf16(r.float(f32) * 2 - 1);
    };
    var qs: [5][*]const u16 = undefined;
    var ks: [7][*]const u16 = undefined;
    for (&qs, &qv) |*p, *row| p.* = row;
    for (&ks, &kv) |*p, *row| p.* = row;
    var out: [7 * 8]f32 = undefined;
    scoreTileQ(u16, u16, n, &qs, &ks, 0.5, &out, 8);
    for (0..7) |t| for (0..5) |q| {
        var sum: f32 = 0;
        for (0..n) |d| sum += fromBf16(qv[q][d]) * fromBf16(kv[t][d]);
        try std.testing.expectApproxEqAbs(sum * 0.5, out[t * 8 + q], 1e-4);
    };
}

/// The most rows that one call of a matrix product takes. A pass reads this many rows of a slab
/// through the projections before it goes on to the part that keeps the order of the rows.
pub const max_project = 128;
