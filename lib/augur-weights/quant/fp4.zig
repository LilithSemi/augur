const std = @import("std");

/// The e2m1 values stored DOUBLED, which is why both scale conversions below halve
/// their result. Shared by MXFP4 and NVFP4.
pub const kvalues_fp4 = [16]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

// A nibble indexes this table directly, so the width check belongs at build time.
comptime {
    std.debug.assert(kvalues_fp4.len == 16);
}

pub fn e8m0ToF32Half(x: u8) f32 {
    // Below two the value is denormal, so it cannot be built from an exponent field.
    const bits: u32 = if (x < 2)
        @as(u32, 0x00200000) << @intCast(x)
    else
        @as(u32, x - 1) << 23;
    return @bitCast(bits);
}

pub fn ue4m3ToF32(x: u8) f32 {
    if (x == 0 or x == 0x7F) {
        return 0.0;
    }

    const exp = (x >> 3) & 0xF;
    const man = x & 0x7;

    const raw = if (exp == 0)
        std.math.ldexp(@as(f32, @floatFromInt(man)), -9)
    else
        std.math.ldexp(1.0 + @as(f32, @floatFromInt(man)) / 8.0, @as(i32, @intCast(exp)) - 7);

    return raw * 0.5;
}

/// The true e8m0 value, 2^(x - 127). e8m0ToF32Half returns half of this because ggml's
/// fp4 table is stored doubled.
pub fn e8m0ToF32(x: u8) f32 {
    const bits: u32 = if (x == 0)
        0x00400000
    else
        @as(u32, x) << 23;
    return @bitCast(bits);
}

/// The true e4m3 value. ue4m3ToF32 returns half of this, for the same reason.
/// Sign bit, 4 exponent bits with a bias of 7, 3 mantissa bits.
pub fn e4m3ToF32(x: u8) f32 {
    const sign: i32 = if ((x & 0x80) != 0) -1 else 1;
    const exp = (x >> 3) & 0xF;
    const man = x & 0x7;

    if (exp == 15 and man == 7) {
        return std.math.nan(f32);
    }

    const raw = if (exp == 0)
        std.math.ldexp(@as(f32, @floatFromInt(man)), -9)
    else
        std.math.ldexp(1.0 + @as(f32, @floatFromInt(man)) / 8.0, @as(i32, @intCast(exp)) - 7);

    return @as(f32, @floatFromInt(sign)) * raw;
}

/// Sign bit, 5 exponent bits with a bias of 15, 2 mantissa bits.
pub fn e5m2ToF32(x: u8) f32 {
    // E5M2 is simply an f16 with the low 8 mantissa bits removed, so cast directly.
    return @floatCast(@as(f16, @bitCast(@as(u16, x) << 8)));
}

pub fn rowMXFP4(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = e8m0ToF32Half(blocks[offset]);
        offset += 1;

        for (0..16) |j| {
            const byte = blocks[offset + j];
            const low = byte & 0x0F;
            const high = (byte >> 4) & 0x0F;
            out[written + j] = @as(f32, @floatFromInt(kvalues_fp4[low])) * d;
            out[written + j + 16] = @as(f32, @floatFromInt(kvalues_fp4[high])) * d;
        }

        offset += 16;
        written += 32;
    }
}

pub fn rowNVFP4(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        for (0..4) |s| {
            const d = ue4m3ToF32(blocks[offset + s]);
            const yb_offset = written + s * 16;

            for (0..8) |j| {
                const byte = blocks[offset + 4 + s * 8 + j];
                const low = byte & 0x0F;
                const high = (byte >> 4) & 0x0F;
                out[yb_offset + j] = @as(f32, @floatFromInt(kvalues_fp4[low])) * d;
                out[yb_offset + j + 8] = @as(f32, @floatFromInt(kvalues_fp4[high])) * d;
            }
        }

        offset += 36;
        written += 64;
    }
}

pub fn rowF8E4M3(blocks: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = e4m3ToF32(blocks[i]);
    }
}

pub fn rowF8E5M2(blocks: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = e5m2ToF32(blocks[i]);
    }
}

pub fn rowE8M0(blocks: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        out[i] = e8m0ToF32(blocks[i]);
    }
}

test "e8m0 is a power of two exponent with a bias of 127, halved" {
    try std.testing.expectEqual(@as(f32, 0.5), e8m0ToF32Half(127));
    try std.testing.expectEqual(@as(f32, 1.0), e8m0ToF32Half(128));
    try std.testing.expectEqual(@as(f32, 0.25), e8m0ToF32Half(126));
}

test "e8m0 has no NaN case and gives a finite value at 255" {
    const v = e8m0ToF32Half(255);
    try std.testing.expect(std.math.isFinite(v));
    try std.testing.expectEqual(@as(f32, 0x1p127), v);
}

test "e8m0 uses denormal patterns below two" {
    try std.testing.expectEqual(@as(u32, 0x00200000), @as(u32, @bitCast(e8m0ToF32Half(0))));
    try std.testing.expectEqual(@as(u32, 0x00400000), @as(u32, @bitCast(e8m0ToF32Half(1))));
}

test "ue4m3 returns zero for its two reserved codes" {
    try std.testing.expectEqual(@as(f32, 0.0), ue4m3ToF32(0));
    try std.testing.expectEqual(@as(f32, 0.0), ue4m3ToF32(0x7F));
}

test "ue4m3 halves its value to match the doubled fp4 table" {
    try std.testing.expectEqual(@as(f32, 0.5), ue4m3ToF32(0x38));
    try std.testing.expectEqual(@as(f32, 1.0), ue4m3ToF32(0x40));
}

test "mxfp4 scales a four bit float by a halved power of two exponent" {
    var block: [17]u8 = @splat(0);
    block[0] = 128;
    block[1] = 0x21;
    var out: [32]f32 = undefined;
    rowMXFP4(&block, &out);
    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0), out[16]);
}

test "mxfp4 reaches the last element of the block" {
    var block: [17]u8 = @splat(0);
    block[0] = 128;
    block[16] = 0xF0;
    var out: [32]f32 = undefined;
    rowMXFP4(&block, &out);
    try std.testing.expectEqual(@as(f32, 0.0), out[15]);
    try std.testing.expectEqual(@as(f32, -12.0), out[31]);
}

test "nvfp4 gives each sixteen element sub block its own scale" {
    var block: [36]u8 = @splat(0);
    block[0] = 0x40;
    block[3] = 0x48;
    block[4] = 0x11;
    block[28] = 0x11;
    var out: [64]f32 = undefined;
    rowNVFP4(&block, &out);
    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out[8]);
    try std.testing.expectEqual(@as(f32, 2.0), out[48]);
    try std.testing.expectEqual(@as(f32, 2.0), out[56]);
}

test "e8m0ToF32 is the true value" {
    try std.testing.expectEqual(@as(f32, 2.0), e8m0ToF32(128));
    try std.testing.expectEqual(@as(f32, 4.0), e8m0ToF32(129));
    try std.testing.expectEqual(@as(f32, 1.0), e8m0ToF32(127));
}

test "rowF8E4M3 decodes one byte per element" {
    var blocks = [_]u8{ 0x00, 0x38, 0x3F };
    var out: [3]f32 = undefined;
    rowF8E4M3(&blocks, &out);
    try std.testing.expectEqual(@as(f32, 0.0), out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out[1]);
    try std.testing.expectEqual(@as(f32, 1.875), out[2]);
}

test "rowF8E5M2 decodes one byte per element" {
    var blocks = [_]u8{ 0x3C, 0x7C };
    var out: [2]f32 = undefined;
    rowF8E5M2(&blocks, &out);
    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expect(std.math.isPositiveInf(out[1]));
}

test "rowE8M0 decodes one byte per element" {
    var blocks = [_]u8{ 127, 128, 129 };
    var out: [3]f32 = undefined;
    rowE8M0(&blocks, &out);
    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0), out[1]);
    try std.testing.expectEqual(@as(f32, 4.0), out[2]);
}
