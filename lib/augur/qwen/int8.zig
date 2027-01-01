//! Eight bit matrices for the host products of the hyper connections.
//!
//! A weight row is cut into blocks of 32 values. Each block has its own f16 scale and codes from
//! -127 to 127. Eight rows form a tile. Inside a tile the codes sit in groups of four values of
//! one row, eight rows one after the other, so one 32 byte load and one dot instruction advance
//! eight rows by four columns. The scales of a block follow its codes. One core reads a run of
//! tiles from front to back, once, for every activation row of the call.
//!
//! The activations are cut into the same blocks. Each block has an f32 scale. A second plane
//! of codes holds the part that the first plane lost. With both planes an activation has about
//! 14 bits and its error is much smaller than the error of the weights.

const std = @import("std");
const builtin = @import("builtin");

pub const tile_rows = 8;
pub const block = 32;
const word = 4;
const groups = block / word;
/// Bytes of one block of one tile: the codes, then the eight f16 scales.
pub const record = block * tile_rows + tile_rows * 2;
/// Most activation rows in one call.
pub const max_rows = 32;

pub const Error = error{ Malformed, NonFinite, OutOfRange };

const features = builtin.target.cpu.features;
const has_vnni = builtin.target.cpu.arch == .x86_64 and
    ((std.Target.x86.featureSetHas(features, .avx512vnni) and std.Target.x86.featureSetHas(features, .avx512vl)) or
        std.Target.x86.featureSetHas(features, .avxvnni));
const has_dotprod = builtin.target.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(features, .dotprod);

/// `hi_bias` and `lo_bias` hold the integer that goes into the sum of a block before the dots.
/// It is minus 128 times the sum of the codes when `biased` is set, else zero.
/// The x86 dot instruction needs one unsigned operand. The weight codes carry 128 more than
/// their value there, and the block sum of the activations takes it out again.
pub const biased = has_vnni;

pub const kernel_name = if (has_vnni) "avx512-vnni" else if (has_dotprod) "sdot" else "plain";

pub const I8 = @Vector(8, i32);
pub const F8 = @Vector(8, f32);
const Bytes = @Vector(32, u8);

/// Eight rows of one tile as bf16 bytes. A null row is a row of zeros.
pub const Rows = [tile_rows]?[]const u8;

pub fn tileBytes(blocks: usize) usize {
    return blocks * record;
}

fn bf16(bytes: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
}

/// Packs one tile. Each row holds `segs` segments of `seg` values. The packed row gives every
/// segment `seg_pad` values, a multiple of the block, and the extra values are zero. The output
/// has `segs * seg_pad / block` blocks.
pub fn packTile(dst: []u8, rows: Rows, seg: usize, seg_pad: usize, segs: usize) Error!void {
    if (seg == 0 or segs == 0 or seg_pad % block != 0 or seg > seg_pad) return error.Malformed;
    const blocks = segs * seg_pad / block;
    if (dst.len != tileBytes(blocks)) return error.Malformed;
    for (rows) |row| if (row) |r| if (r.len != segs * seg * 2) return error.Malformed;
    for (0..blocks) |b| {
        const rec = dst[b * record ..][0..record];
        for (rows, 0..) |row, r| {
            var v: [block]f32 = @splat(0);
            var peak: f32 = 0;
            if (row) |bytes| for (&v, 0..) |*x, i| {
                const k = b * block + i;
                const j = k % seg_pad;
                if (j >= seg) continue;
                x.* = bf16(bytes, k / seg_pad * seg + j);
                if (!std.math.isFinite(x.*)) return error.NonFinite;
                peak = @max(peak, @abs(x.*));
            };
            const scale: f16 = @floatCast(peak / 127);
            if (!std.math.isFinite(scale)) return error.OutOfRange;
            const d: f32 = scale;
            for (v, 0..) |x, i| {
                const code: i8 = if (d == 0) 0 else @intFromFloat(std.math.clamp(@round(x / d), -127, 127));
                const byte: u8 = @bitCast(code);
                rec[(i / word * tile_rows + r) * word + i % word] = if (biased) byte ^ 0x80 else byte;
            }
            std.mem.writeInt(u16, rec[block * tile_rows + r * 2 ..][0..2], @bitCast(scale), .little);
        }
    }
}

/// Activation rows in blocks of 32. Row `m` has `kp` values, so `kp / block` blocks.
pub const Acts = struct {
    kp: usize,
    hi: []i8,
    lo: []i8,
    scale: []f32,
    hi_bias: []i32,
    lo_bias: []i32,

    pub fn blocks(self: Acts) usize {
        return self.kp / block;
    }
};

/// Room for `max_rows` activation rows of at most `max_k` values.
pub fn ActStore(comptime max_k: usize) type {
    return struct {
        hi: [max_rows * max_k]i8 = undefined,
        lo: [max_rows * max_k]i8 = undefined,
        scale: [max_rows * max_k / block]f32 = undefined,
        hi_bias: [max_rows * max_k / block]i32 = undefined,
        lo_bias: [max_rows * max_k / block]i32 = undefined,

        pub fn acts(self: *@This(), kp: usize) Acts {
            std.debug.assert(kp <= max_k and kp % block == 0);
            return .{
                .kp = kp,
                .hi = self.hi[0 .. max_rows * kp],
                .lo = self.lo[0 .. max_rows * kp],
                .scale = self.scale[0 .. max_rows * kp / block],
                .hi_bias = self.hi_bias[0 .. max_rows * kp / block],
                .lo_bias = self.lo_bias[0 .. max_rows * kp / block],
            };
        }
    };
}

/// Rounds to the nearest integer and a tie to the even one, for magnitudes far below 2^22.
fn roundEven(v: @Vector(block, f32)) @Vector(block, f32) {
    @setFloatMode(.strict);
    const magic: @Vector(block, f32) = @splat(12582912);
    return (v + magic) - magic;
}

/// Quantizes `src` into the blocks of row `m` that start at block `first`. A last short block
/// is filled with zeros.
pub fn quantizeBlocks(a: Acts, m: usize, first: usize, src: []const f32) void {
    quantizeBlocksN(2, a, m, first, src);
}

/// `quantizeBlocks` that fills only the first `planes` planes. With one plane the fine codes and
/// their bias stay as they were, and no product of one plane reads them.
pub fn quantizeBlocksN(comptime planes: u2, a: Acts, m: usize, first: usize, src: []const f32) void {
    const full = src.len / block;
    std.debug.assert(first + (src.len + block - 1) / block <= a.blocks());
    for (0..full) |c| quantizeVec(planes, a, m, first + c, src[c * block ..][0..block].*);
    if (src.len % block != 0) {
        var tail: [block]f32 = @splat(0);
        @memcpy(tail[0 .. src.len % block], src[full * block ..]);
        quantizeVec(planes, a, m, first + full, tail);
    }
}

/// One block of row `m`. The largest value is found on the bits, where the order of the
/// absolute values of finite numbers is the order of the integers.
pub fn quantizeVec(comptime planes: u2, a: Acts, m: usize, at_block: usize, v: @Vector(block, f32)) void {
    const nb = a.blocks();
    const bits: @Vector(block, u32) = @bitCast(@abs(v));
    const peak: f32 = @bitCast(@reduce(.Max, bits));
    const at = m * nb + at_block;
    const hi = a.hi[m * a.kp + at_block * block ..][0..block];
    if (peak == 0) {
        @memset(hi, 0);
        a.scale[at] = 0;
        a.hi_bias[at] = 0;
        if (planes == 2) {
            @memset(a.lo[m * a.kp + at_block * block ..][0..block], 0);
            a.lo_bias[at] = 0;
        }
        return;
    }
    const scale = peak / 127;
    const top: @Vector(block, f32) = @splat(127);
    const q = std.math.clamp(roundEven(v * @as(@Vector(block, f32), @splat(127 / peak))), -top, top);
    const qi: @Vector(block, i32) = @intFromFloat(q);
    hi.* = @as(@Vector(block, i8), @intCast(qi));
    a.scale[at] = scale;
    a.hi_bias[at] = if (biased) -128 * @reduce(.Add, qi) else 0;
    if (planes == 2) {
        const lo = a.lo[m * a.kp + at_block * block ..][0..block];
        const rest = v - q * @as(@Vector(block, f32), @splat(scale));
        const fine = std.math.clamp(roundEven(rest * @as(@Vector(block, f32), @splat(254 / scale))), -top, top);
        const fi: @Vector(block, i32) = @intFromFloat(fine);
        lo.* = @as(@Vector(block, i8), @intCast(fi));
        a.lo_bias[at] = if (biased) -128 * @reduce(.Add, fi) else 0;
    }
}

/// Blocks `first` to `first + count` of row `m` as zeros.
pub fn zeroBlocks(a: Acts, m: usize, first: usize, count: usize) void {
    const nb = a.blocks();
    @memset(a.hi[m * a.kp + first * block ..][0 .. count * block], 0);
    @memset(a.lo[m * a.kp + first * block ..][0 .. count * block], 0);
    @memset(a.scale[m * nb + first ..][0..count], 0);
    @memset(a.hi_bias[m * nb + first ..][0..count], 0);
    @memset(a.lo_bias[m * nb + first ..][0..count], 0);
}

/// Adds to each of eight rows the sum of four products of their codes with the four codes in
/// `x`. The codes of the weights are unsigned when `biased` is set.
pub inline fn dot4x8(acc: I8, w: Bytes, x: i32) I8 {
    if (comptime has_vnni) {
        return asm volatile ("vpdpbusd %[x], %[w], %[acc]"
            : [acc] "=v" (-> I8),
            : [w] "v" (w),
              [x] "v" (@as(I8, @splat(x))),
              [in] "0" (acc),
        );
    }
    if (comptime has_dotprod) {
        const V4 = @Vector(4, i32);
        const halves: [2]@Vector(16, u8) = @bitCast(w);
        const sums: [2]V4 = @bitCast(acc);
        const xs: V4 = @splat(x);
        var out: [2]V4 = undefined;
        inline for (0..2) |h| {
            out[h] = asm ("sdot %[sum].4s, %[a].16b, %[x].4b[0]"
                : [sum] "=w" (-> V4),
                : [a] "w" (halves[h]),
                  [x] "w" (xs),
                  [in] "0" (sums[h]),
            );
        }
        return @bitCast(out);
    }
    return dotPlain(biased, acc, w, x);
}

/// The same sums in vector operations that every target has.
pub fn dotPlain(comptime unsigned: bool, acc: I8, w: Bytes, x: i32) I8 {
    const W = @Vector(32, i16);
    const wide: W = if (unsigned) w else @as(@Vector(32, i8), @bitCast(w));
    const xs: W = @as(@Vector(32, i8), @bitCast(@as(I8, @splat(x))));
    const p = wide * xs;
    const e0 = @shuffle(i16, p, undefined, @Vector(8, i32){ 0, 4, 8, 12, 16, 20, 24, 28 });
    const e1 = @shuffle(i16, p, undefined, @Vector(8, i32){ 1, 5, 9, 13, 17, 21, 25, 29 });
    const e2 = @shuffle(i16, p, undefined, @Vector(8, i32){ 2, 6, 10, 14, 18, 22, 26, 30 });
    const e3 = @shuffle(i16, p, undefined, @Vector(8, i32){ 3, 7, 11, 15, 19, 23, 27, 31 });
    const E = @Vector(8, i32);
    return acc + @as(E, e0) + @as(E, e1) + @as(E, e2) + @as(E, e3);
}

/// A vector from the bytes at `at`, with no alignment.
inline fn loadVec(comptime T: type, bytes: []const u8, at: usize) T {
    return @as(*align(1) const T, @ptrCast(bytes[at..][0..@sizeOf(T)])).*;
}

inline fn actWord(plane: []const i8, at: usize) i32 {
    return std.mem.readInt(i32, @ptrCast(plane[at..][0..word]), .little);
}

inline fn actPtr(plane: []const i8, at: usize) *align(1) const i32 {
    return @ptrCast(plane[at..][0..word]);
}

/// One block of one tile against `rows` activation rows, added to `facc`.
inline fn blockStep(comptime rows: usize, comptime planes: u2, rec: []const u8, a: Acts, m: usize, b: usize, facc: *[rows]F8) void {
    const nb = a.blocks();
    const sc: F8 = @floatCast(loadVec(@Vector(8, f16), rec, block * tile_rows));
    // Eight sums in flight keep the dot units busy whatever the row count.
    const ways = comptime (8 + rows * planes - 1) / (rows * planes);
    var acc: [planes][rows][ways]I8 = undefined;
    inline for (0..planes) |p| {
        const bias = if (p == 0) a.hi_bias else a.lo_bias;
        inline for (0..rows) |i| {
            inline for (0..ways) |k| acc[p][i][k] = @splat(0);
            if (biased) acc[p][i][0] = @splat(bias[(m + i) * nb + b]);
        }
    }
    inline for (0..groups) |g| {
        const w = loadVec(Bytes, rec, g * 32);
        inline for (0..planes) |p| {
            const codes = if (p == 0) a.hi else a.lo;
            inline for (0..rows) |i| {
                const k = g % ways;
                acc[p][i][k] = dot4x8(acc[p][i][k], w, actPtr(codes, (m + i) * a.kp + b * block + g * word).*);
            }
        }
    }
    inline for (0..planes) |p| inline for (0..rows) |i| {
        var total = acc[p][i][0];
        inline for (1..ways) |k| total += acc[p][i][k];
        var s = sc * @as(F8, @splat(a.scale[(m + i) * nb + b]));
        if (p == 1) s *= @as(F8, @splat(1.0 / 254.0));
        facc[i] = @mulAdd(F8, @as(F8, @floatFromInt(total)), s, facc[i]);
    };
}

/// The sums of all blocks of one tile with `rows` rows, kept in registers.
fn run(comptime rows: usize, comptime planes: u2, tile: []const u8, a: Acts, b0: usize, b1: usize, m: usize, out: *[max_rows]F8) void {
    var facc: [rows]F8 = @splat(@as(F8, @splat(0)));
    for (b0..b1) |b| blockStep(rows, planes, tile[b * record ..][0..record], a, m, b, &facc);
    inline for (0..rows) |i| out[m + i] = facc[i];
}

/// The eight sums of one tile with each of the first `n` activation rows, in `out`. Every row
/// gets the same operations in the same order, so a row does not depend on the other rows.
/// `planes` is 1 or 2 and says how many code planes of the activations count.
pub fn tileDot(comptime planes: u2, tile: []const u8, a: Acts, n: usize, out: *[max_rows]F8) void {
    tileDotRange(planes, tile, a, 0, a.blocks(), n, out);
}

/// `tileDot` over the blocks `b0` to `b1` of the tile only. The sums of the ranges of a tile add
/// up to the sums of the whole tile.
pub fn tileDotRange(comptime planes: u2, tile: []const u8, a: Acts, b0: usize, b1: usize, n: usize, out: *[max_rows]F8) void {
    std.debug.assert(n <= max_rows and tile.len == tileBytes(a.blocks()) and b0 <= b1 and b1 <= a.blocks());
    var m: usize = 0;
    const most = @as(usize, 8) / planes;
    while (n - m >= most) : (m += most) run(most, planes, tile, a, b0, b1, m, out);
    inline for (1..most) |size| {
        if (n - m == size) run(size, planes, tile, a, b0, b1, m, out);
    }
}
