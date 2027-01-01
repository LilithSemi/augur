const std = @import("std");
const float = @import("float.zig");

/// The fifth bit of element `index` of a q5_0 or q5_1 block, already placed at bit 4
/// so a caller can or it onto a nibble.
fn fifthBit(qh: u32, index: usize) u8 {
    return @as(u8, @truncate(qh >> @intCast(index))) << 4 & 0x10;
}

pub fn rowQ4_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 2;

        for (0..16) |j| {
            const byte = blocks[offset + j];
            const x0 = @as(f32, @floatFromInt(@as(i32, byte & 0x0F) - 8));
            const x1 = @as(f32, @floatFromInt(@as(i32, byte >> 4) - 8));
            out[written + j] = x0 * d;
            out[written + j + 16] = x1 * d;
        }

        offset += 16;
        written += 32;
    }
}

pub fn rowQ4_1(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const m = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 2 ..][0..2], .little));
        offset += 4;

        for (0..16) |j| {
            const byte = blocks[offset + j];
            const x0 = @as(f32, @floatFromInt(byte & 0x0F));
            const x1 = @as(f32, @floatFromInt(byte >> 4));
            out[written + j] = x0 * d + m;
            out[written + j + 16] = x1 * d + m;
        }

        offset += 16;
        written += 32;
    }
}

pub fn rowQ5_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 2;

        const qh = std.mem.readInt(u32, blocks[offset..][0..4], .little);
        offset += 4;

        for (0..16) |j| {
            const byte = blocks[offset + j];
            const low = fifthBit(qh, j);
            const high = fifthBit(qh, j + 16);

            const v0: f32 = @floatFromInt(@as(i32, (byte & 0x0F) | low) - 16);
            const v1: f32 = @floatFromInt(@as(i32, (byte >> 4) | high) - 16);
            out[written + j] = v0 * d;
            out[written + j + 16] = v1 * d;
        }

        offset += 16;
        written += 32;
    }
}

pub fn rowQ5_1(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const m = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 2 ..][0..2], .little));
        offset += 4;

        const qh = std.mem.readInt(u32, blocks[offset..][0..4], .little);
        offset += 4;

        for (0..16) |j| {
            const byte = blocks[offset + j];
            const v0: f32 = @floatFromInt((byte & 0x0F) | fifthBit(qh, j));
            const v1: f32 = @floatFromInt((byte >> 4) | fifthBit(qh, j + 16));
            out[written + j] = v0 * d + m;
            out[written + j + 16] = v1 * d + m;
        }

        offset += 16;
        written += 32;
    }
}

pub fn rowQ8_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 2;

        const q_u8: @Vector(32, u8) = blocks[offset..][0..32].*;
        const q: @Vector(32, i8) = @bitCast(q_u8);
        const wide: @Vector(32, f32) = @floatFromInt(q);
        out[written..][0..32].* = wide * @as(@Vector(32, f32), @splat(d));

        offset += 32;
        written += 32;
    }
}

pub fn rowQ8_1(blocks: []const u8, out: []f32) void {
    // s is a cached sum and not used in reconstruction
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 4;

        const q_u8: @Vector(32, u8) = blocks[offset..][0..32].*;
        const q: @Vector(32, i8) = @bitCast(q_u8);
        const wide: @Vector(32, f32) = @floatFromInt(q);
        out[written..][0..32].* = wide * @as(@Vector(32, f32), @splat(d));

        offset += 32;
        written += 32;
    }
}

pub fn rowQ1_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 2;

        for (0..16) |byte_idx| {
            const byte = blocks[offset + byte_idx];
            for (0..8) |bit_idx| {
                const bit = (byte >> @intCast(bit_idx)) & 1;
                const idx = written + byte_idx * 8 + bit_idx;
                out[idx] = if (bit != 0) d else -d;
            }
        }

        offset += 16;
        written += 128;
    }
}

pub fn rowQ2_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 2;

        for (0..16) |byte_idx| {
            const byte = blocks[offset + byte_idx];
            for (0..4) |elem_idx| {
                const q = (byte >> @intCast(elem_idx * 2)) & 0x03;
                const idx = written + byte_idx * 4 + elem_idx;
                out[idx] = @as(f32, @floatFromInt(@as(i32, q) - 1)) * d;
            }
        }

        offset += 16;
        written += 64;
    }
}

test "q8_0 scales each of 32 signed bytes by the block scale" {
    var block: [34]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3800, .little);
    for (0..32) |i| block[2 + i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(i)) - 16)));
    var out: [32]f32 = undefined;
    rowQ8_0(&block, &out);
    try std.testing.expectEqual(@as(f32, -8.0), out[0]);
    try std.testing.expectEqual(@as(f32, 0.0), out[16]);
    try std.testing.expectEqual(@as(f32, 7.5), out[31]);
}

test "q4_0 centres its nibbles on eight" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    @memset(block[2..], 0x80);
    var out: [32]f32 = undefined;
    rowQ4_0(&block, &out);
    try std.testing.expectEqual(@as(f32, -8.0), out[0]);
    try std.testing.expectEqual(@as(f32, 0.0), out[16]);
}

test "q4_1 applies a minimum as well as a scale" {
    var block: [20]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, block[2..4], 0x4000, .little);
    @memset(block[4..], 0x30);
    var out: [32]f32 = undefined;
    rowQ4_1(&block, &out);
    try std.testing.expectEqual(@as(f32, 2.0), out[0]);
    try std.testing.expectEqual(@as(f32, 5.0), out[16]);
}

test "q5_0 takes its fifth bit from the qh word" {
    var block: [22]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    std.mem.writeInt(u32, block[2..6], 0x0000_0001, .little);
    @memset(block[6..], 0x00);
    var out: [32]f32 = undefined;
    rowQ5_0(&block, &out);
    try std.testing.expectEqual(@as(f32, 0.0), out[0]);
    try std.testing.expectEqual(@as(f32, -16.0), out[1]);
}

test "q1_0 maps a clear bit to minus the scale and a set bit to plus it" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x4000, .little);
    @memset(block[2..], 0x00);
    block[2] = 0b0000_0101;
    var out: [128]f32 = undefined;
    rowQ1_0(&block, &out);
    try std.testing.expectEqual(@as(f32, 2.0), out[0]);
    try std.testing.expectEqual(@as(f32, -2.0), out[1]);
    try std.testing.expectEqual(@as(f32, 2.0), out[2]);
    try std.testing.expectEqual(@as(f32, -2.0), out[127]);
}

test "q2_0 maps its four codes onto minus one through plus two" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    @memset(block[2..], 0x00);
    block[2] = 0b11_10_01_00;
    var out: [64]f32 = undefined;
    rowQ2_0(&block, &out);
    try std.testing.expectEqual(@as(f32, -1.0), out[0]);
    try std.testing.expectEqual(@as(f32, 0.0), out[1]);
    try std.testing.expectEqual(@as(f32, 1.0), out[2]);
    try std.testing.expectEqual(@as(f32, 2.0), out[3]);
}

test "a zero scale gives a row of zeros and never a NaN" {
    const block: [34]u8 = @splat(0);
    var out: [32]f32 = undefined;
    rowQ8_0(&block, &out);
    for (out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "every legacy type fills two whole blocks with finite values" {
    const quant = @import("../quant.zig");
    inline for (.{
        .{ quant.QuantType.q4_0, 18, 32 },  .{ quant.QuantType.q4_1, 20, 32 },
        .{ quant.QuantType.q5_0, 22, 32 },  .{ quant.QuantType.q5_1, 24, 32 },
        .{ quant.QuantType.q8_0, 34, 32 },  .{ quant.QuantType.q8_1, 36, 32 },
        .{ quant.QuantType.q1_0, 18, 128 }, .{ quant.QuantType.q2_0, 18, 64 },
    }) |c| {
        const blocks: [c[1] * 2]u8 = @splat(0x5A);
        var out: [256]f32 = undefined;
        const n = c[2] * 2;
        @memset(out[0..n], std.math.nan(f32));
        try quant.dequantize(c[0], &blocks, out[0..n]);
        for (out[0..n]) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

test "q5_1 with qh setting fifth bit of element 16 but not element 0" {
    var block: [24]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, block[2..4], 0x3C00, .little);
    std.mem.writeInt(u32, block[4..8], 0x0001_0000, .little);
    @memset(block[8..], 0x00);
    block[8] = 0x11;
    var out: [32]f32 = undefined;
    rowQ5_1(&block, &out);
    try std.testing.expectEqual(@as(f32, 2.0), out[0]);
    try std.testing.expectEqual(@as(f32, 18.0), out[16]);
}

test "q8_1 ignores the s field" {
    // Both blocks are fully initialised. Copying from an `undefined` array instead would be
    // undefined behaviour, and it only looks stable because Debug fills undefined with 0xAA.
    var block1: [36]u8 = @splat(0);
    var block2: [36]u8 = @splat(0);
    std.mem.writeInt(u16, block1[0..2], 0x3C00, .little); // d = 1.0
    std.mem.writeInt(u16, block2[0..2], 0x3C00, .little); // the same d
    std.mem.writeInt(u16, block1[2..4], 0x0000, .little); // s of zero
    std.mem.writeInt(u16, block2[2..4], 0x3F80, .little); // a different s
    for (0..32) |i| {
        const q: i8 = @intCast(@as(i32, @intCast(i)) - 16);
        block1[4 + i] = @bitCast(q);
        block2[4 + i] = @bitCast(q);
    }

    var out1: [32]f32 = undefined;
    var out2: [32]f32 = undefined;
    rowQ8_1(&block1, &out1);
    rowQ8_1(&block2, &out2);

    try std.testing.expectEqual(@as(f32, -16.0), out1[0]);
    try std.testing.expectEqual(@as(f32, 15.0), out1[31]);
    try std.testing.expectEqualSlices(f32, &out1, &out2);
}

test "q1_0 and q2_0 at the last byte handle the end correctly" {
    var block1: [18]u8 = undefined;
    std.mem.writeInt(u16, block1[0..2], 0x4000, .little);
    @memset(block1[2..], 0x00);
    block1[17] = 0b1010_1010;
    var out1: [128]f32 = undefined;
    rowQ1_0(&block1, &out1);
    try std.testing.expectEqual(@as(f32, -2.0), out1[120]);
    try std.testing.expectEqual(@as(f32, 2.0), out1[121]);
    try std.testing.expectEqual(@as(f32, -2.0), out1[122]);

    var block2: [18]u8 = undefined;
    std.mem.writeInt(u16, block2[0..2], 0x3C00, .little);
    @memset(block2[2..], 0x00);
    block2[17] = 0b1110_0001;
    var out2: [64]f32 = undefined;
    rowQ2_0(&block2, &out2);
    try std.testing.expectEqual(@as(f32, 0.0), out2[60]);
    try std.testing.expectEqual(@as(f32, -1.0), out2[61]);
    try std.testing.expectEqual(@as(f32, 1.0), out2[62]);
    try std.testing.expectEqual(@as(f32, 2.0), out2[63]);
}
