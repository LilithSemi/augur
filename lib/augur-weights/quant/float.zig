const std = @import("std");
const builtin = @import("builtin");

// A GGUF file is little endian whatever the host is.
const native_endian = builtin.target.cpu.arch.endian();

pub fn f16ToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn rowF32(blocks: []const u8, out: []f32) void {
    if (native_endian == .little) {
        @memcpy(std.mem.sliceAsBytes(out), blocks[0 .. out.len * 4]);
        return;
    }
    for (out, 0..) |*slot, i| {
        slot.* = @bitCast(std.mem.readInt(u32, blocks[i * 4 ..][0..4], .little));
    }
}

pub fn rowF16(blocks: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        const bits = std.mem.readInt(u16, blocks[i * 2 ..][0..2], .little);
        out[i] = f16ToF32(bits);
    }
}

pub fn rowBF16(blocks: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        const bits = std.mem.readInt(u16, blocks[i * 2 ..][0..2], .little);
        out[i] = bf16ToF32(bits);
    }
}

pub fn rowF64(blocks: []const u8, out: []f32) void {
    for (0..out.len) |i| {
        const bits = std.mem.readInt(u64, blocks[i * 8 ..][0..8], .little);
        out[i] = @floatCast(@as(f64, @bitCast(bits)));
    }
}

test "bf16 is the high half of an f32" {
    try std.testing.expectEqual(@as(f32, 1.0), bf16ToF32(0x3F80));
    try std.testing.expectEqual(@as(f32, -2.0), bf16ToF32(0xC000));
    try std.testing.expectEqual(@as(f32, 0.0), bf16ToF32(0x0000));
}

test "f16 covers normal, subnormal and infinite values" {
    try std.testing.expectEqual(@as(f32, 1.0), f16ToF32(0x3C00));
    try std.testing.expectEqual(@as(f32, -2.0), f16ToF32(0xC000));
    try std.testing.expectEqual(@as(f32, 5.9604645e-8), f16ToF32(0x0001));
    try std.testing.expect(std.math.isPositiveInf(f16ToF32(0x7C00)));
    try std.testing.expect(std.math.isNan(f16ToF32(0x7E00)));
}

test "rowBF16 over two values" {
    var blocks: [4]u8 = undefined;
    std.mem.writeInt(u16, blocks[0..2], 0x3F80, .little);
    std.mem.writeInt(u16, blocks[2..4], 0xC000, .little);

    var out: [2]f32 = undefined;
    rowBF16(&blocks, &out);

    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expectEqual(@as(f32, -2.0), out[1]);
}

test "rowF64 rounds and overflows the way f32 must" {
    const values = [_]f64{ 0.1, 1.0e300, -1.0e300, 1.0 };
    var blocks: [values.len * 8]u8 = undefined;
    for (values, 0..) |v, i| {
        std.mem.writeInt(u64, blocks[i * 8 ..][0..8], @bitCast(v), .little);
    }

    var out: [values.len]f32 = undefined;
    rowF64(&blocks, &out);

    // 0.1 has no exact f32, and the nearest one is this bit pattern.
    try std.testing.expectEqual(@as(u32, 0x3DCC_CCCD), @as(u32, @bitCast(out[0])));
    try std.testing.expect(std.math.isPositiveInf(out[1]));
    try std.testing.expect(std.math.isNegativeInf(out[2]));
    try std.testing.expectEqual(@as(f32, 1.0), out[3]);
}

test "rowF32 reads four little endian bytes per value" {
    var blocks: [8]u8 = undefined;
    std.mem.writeInt(u32, blocks[0..4], 0x3F80_0000, .little);
    std.mem.writeInt(u32, blocks[4..8], 0xC000_0000, .little);

    var out: [2]f32 = undefined;
    rowF32(&blocks, &out);

    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expectEqual(@as(f32, -2.0), out[1]);
}

test "rowF16 reads two little endian bytes per value" {
    var blocks: [4]u8 = undefined;
    std.mem.writeInt(u16, blocks[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, blocks[2..4], 0xFC00, .little);

    var out: [2]f32 = undefined;
    rowF16(&blocks, &out);

    try std.testing.expectEqual(@as(f32, 1.0), out[0]);
    try std.testing.expect(std.math.isNegativeInf(out[1]));
}
