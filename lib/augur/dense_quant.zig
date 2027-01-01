//! Load time int8 quantization of dense bf16 matrices. The output uses the q8_0 block
//! layout, so every existing q8_0 kernel reads it: 34 bytes per 32 values, a little endian
//! f16 scale and then 32 signed bytes.

const std = @import("std");
const float = @import("augur-weights").quant.float;

pub const block_elems = 32;
pub const block_bytes = 34;
const max_code = 127;

pub const Error = error{ Malformed, NonFinite, OutOfRange };

pub fn rowBytes(cols: usize) usize {
    std.debug.assert(cols % block_elems == 0);
    return cols / block_elems * block_bytes;
}

/// Quantizes one little endian bf16 row. A block scale that underflows f16 gives a block of
/// zero codes. A block whose scale does not fit f16 gives `error.OutOfRange`.
pub fn quantizeRow(dst: []u8, src: []const u8) Error!void {
    if (src.len % 2 != 0 or src.len / 2 % block_elems != 0) return error.Malformed;
    const cols = src.len / 2;
    if (dst.len != rowBytes(cols)) return error.Malformed;

    var values: [block_elems]f32 = undefined;
    for (0..cols / block_elems) |b| {
        var amax: f32 = 0;
        for (&values, 0..) |*v, i| {
            v.* = float.bf16ToF32(std.mem.readInt(u16, src[(b * block_elems + i) * 2 ..][0..2], .little));
            if (!std.math.isFinite(v.*)) return error.NonFinite;
            amax = @max(amax, @abs(v.*));
        }
        const scale: f16 = @floatCast(amax / max_code);
        if (!std.math.isFinite(scale)) return error.OutOfRange;
        const out = dst[b * block_bytes ..][0..block_bytes];
        std.mem.writeInt(u16, out[0..2], @bitCast(scale), .little);
        const d: f32 = scale;
        for (values, out[2..]) |v, *q| {
            const code: i8 = if (d == 0) 0 else @intFromFloat(std.math.clamp(@round(v / d), -max_code, max_code));
            q.* = @bitCast(code);
        }
    }
}

const max_code4 = 7;
/// Fractions of the largest scale that `quantizeRow4` tries for each block, in this order.
const steps4 = [_]f32{ 1, 0.92, 0.84, 0.76, 0.68, 0.6 };

/// Quantizes one bf16 row to codes from -7 to 7 in the layout of `quantizeRow`, so each code also
/// fits in four bits. A block takes the scale with the smallest squared error.
pub fn quantizeRow4(dst: []u8, src: []const u8) Error!void {
    if (src.len % 2 != 0 or src.len / 2 % block_elems != 0) return error.Malformed;
    const cols = src.len / 2;
    if (dst.len != rowBytes(cols)) return error.Malformed;

    for (0..cols / block_elems) |b| {
        var values: [block_elems]f32 = undefined;
        var peak: f32 = 0;
        for (&values, 0..) |*v, i| {
            v.* = float.bf16ToF32(std.mem.readInt(u16, src[(b * block_elems + i) * 2 ..][0..2], .little));
            if (!std.math.isFinite(v.*)) return error.NonFinite;
            peak = @max(peak, @abs(v.*));
        }
        const x: @Vector(block_elems, f32) = values;
        var best: f32 = std.math.inf(f32);
        var scale: f16 = 0;
        var codes: @Vector(block_elems, f32) = @splat(0);
        for (steps4) |step| {
            const s: f16 = @floatCast(peak / max_code4 * step);
            if (!std.math.isFinite(s)) return error.OutOfRange;
            if (s == 0) break;
            const d: @Vector(block_elems, f32) = @splat(s);
            const q = std.math.clamp(roundEven(x / d), @as(@Vector(block_elems, f32), @splat(-max_code4)), @as(@Vector(block_elems, f32), @splat(max_code4)));
            const gap = q * d - x;
            const err = @reduce(.Add, gap * gap);
            if (err >= best) continue;
            best = err;
            scale = s;
            codes = q;
        }
        const out = dst[b * block_bytes ..][0..block_bytes];
        std.mem.writeInt(u16, out[0..2], @bitCast(scale), .little);
        for (0..block_elems) |i| out[2 + i] = @bitCast(@as(i8, @intFromFloat(@as([block_elems]f32, codes)[i])));
    }
}

/// Rounds to the nearest integer and a tie to the even one, for values far below 2^22.
fn roundEven(v: @Vector(block_elems, f32)) @Vector(block_elems, f32) {
    @setFloatMode(.strict);
    const magic: @Vector(block_elems, f32) = @splat(12582912);
    return (v + magic) - magic;
}

/// Quantizes `rows` rows of `cols` bf16 values. `cols` must be a multiple of 32.
pub fn quantizeMatrix(dst: []u8, src: []const u8, rows: usize, cols: usize) Error!void {
    if (cols == 0 or cols % block_elems != 0) return error.Malformed;
    if (src.len != rows * cols * 2 or dst.len != rows * rowBytes(cols)) return error.Malformed;
    for (0..rows) |r| try quantizeRow(dst[r * rowBytes(cols) ..][0..rowBytes(cols)], src[r * cols * 2 ..][0 .. cols * 2]);
}

/// Scalar dot of one quantized row with `x`. Each block sums its products in f32 and then
/// applies the block scale. This is the order that the CPU path uses when the flag is on.
pub fn dotRow(row: []const u8, x: []const f32) f32 {
    std.debug.assert(x.len % block_elems == 0 and row.len == rowBytes(x.len));
    var total: f32 = 0;
    for (0..x.len / block_elems) |b| {
        const blk = row[b * block_bytes ..][0..block_bytes];
        const d: f32 = @as(f16, @bitCast(std.mem.readInt(u16, blk[0..2], .little)));
        var sum: f32 = 0;
        for (blk[2..], x[b * block_elems ..][0..block_elems]) |q, xv| {
            sum += @as(f32, @floatFromInt(@as(i8, @bitCast(q)))) * xv;
        }
        total += d * sum;
    }
    return total;
}
