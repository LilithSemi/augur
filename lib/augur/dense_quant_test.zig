const std = @import("std");
const quant = @import("augur-weights").quant;
const dq = @import("dense_quant.zig");

const testing = std.testing;

/// Little endian bf16 bytes of values that bf16 holds exactly.
fn bf16Bytes(comptime values: []const f32) [values.len * 2]u8 {
    var out: [values.len * 2]u8 = undefined;
    for (values, 0..) |v, i| {
        const bits: u32 = @bitCast(v);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    return out;
}

fn splatBlock(comptime head: []const f32, comptime fill: f32) [32]f32 {
    var out: [32]f32 = @splat(fill);
    for (head, 0..) |v, i| out[i] = v;
    return out;
}

test "integer block round trips with scale one" {
    const src = bf16Bytes(&splatBlock(&.{ 127, -127, 0, 1, 2, -3, 64 }, 5));
    var dst: [dq.block_bytes]u8 = undefined;
    try dq.quantizeRow(&dst, &src);
    try testing.expectEqualSlices(u8, &.{ 0x00, 0x3c, 127, 0x81, 0, 1, 2, 0xfd, 64, 5 }, dst[0..10]);
    try testing.expectEqual(@as(u8, 5), dst[33]);
}

test "zero row gives zero scale and codes" {
    const src = bf16Bytes(&splatBlock(&.{}, 0));
    var dst: [dq.block_bytes]u8 = @splat(0xaa);
    try dq.quantizeRow(&dst, &src);
    try testing.expectEqualSlices(u8, &@as([dq.block_bytes]u8, @splat(0)), &dst);
    const x: [32]f32 = @splat(3);
    try testing.expectEqual(@as(f32, 0), dq.dotRow(&dst, &x));
}

test "scale underflow gives zero codes" {
    const src = bf16Bytes(&splatBlock(&.{}, 0x1p-20));
    var dst: [dq.block_bytes]u8 = undefined;
    try dq.quantizeRow(&dst, &src);
    try testing.expectEqualSlices(u8, &@as([dq.block_bytes]u8, @splat(0)), &dst);
}

test "scale beyond f16 is rejected" {
    const src = bf16Bytes(&splatBlock(&.{0x1p24}, 0));
    var dst: [dq.block_bytes]u8 = undefined;
    try testing.expectError(error.OutOfRange, dq.quantizeRow(&dst, &src));
}

test "non finite and ragged input is rejected" {
    var dst: [dq.block_bytes]u8 = undefined;
    const nan = bf16Bytes(&splatBlock(&.{std.math.nan(f32)}, 0));
    try testing.expectError(error.NonFinite, dq.quantizeRow(&dst, &nan));
    const short = bf16Bytes(&@as([31]f32, @splat(1)));
    try testing.expectError(error.Malformed, dq.quantizeRow(&dst, &short));
    const full = bf16Bytes(&splatBlock(&.{}, 1));
    try testing.expectError(error.Malformed, dq.quantizeRow(dst[0..33], &full));
}

test "two block row matches a hand computed dot" {
    // Block one has scale 1 and sums to 0 + 1 + ... + 30 + 127 = 592.
    // Block two has scale 2 and holds twice those values, so it sums to 1184.
    const first = comptime blk: {
        var v: [32]f32 = undefined;
        for (&v, 0..) |*e, i| e.* = @floatFromInt(i);
        v[31] = 127;
        break :blk v;
    };
    const second = comptime blk: {
        var v: [32]f32 = undefined;
        for (&v, 0..) |*e, i| e.* = @floatFromInt(2 * i);
        v[31] = 254;
        break :blk v;
    };
    const src = bf16Bytes(&(first ++ second));
    var dst: [2 * dq.block_bytes]u8 = undefined;
    try dq.quantizeRow(&dst, &src);
    var x: [64]f32 = undefined;
    @memset(x[0..32], 2);
    @memset(x[32..], 0.5);
    // 592 * 2 + 1184 * 0.5 = 1776.
    try testing.expectEqual(@as(f32, 1776), dq.dotRow(&dst, &x));
}

test "stored blocks decode through the q8_0 reader" {
    const src = bf16Bytes(&splatBlock(&.{ 3, -1.5, 0.25, 100 }, -2));
    var dst: [dq.block_bytes]u8 = undefined;
    try dq.quantizeRow(&dst, &src);
    var out: [32]f32 = undefined;
    try quant.dequantize(.q8_0, &dst, &out);
    const scale: f32 = 100.0 / 127.0;
    for (out, 0..) |v, i| {
        const head = [_]f32{ 3, -1.5, 0.25, 100 };
        const want: f32 = if (i < 4) head[i] else -2;
        try testing.expect(@abs(v - want) <= scale / 2 * 1.001);
    }
}

test "matrix quantizes each row on its own" {
    const src = bf16Bytes(&(splatBlock(&.{127}, 0) ++ splatBlock(&.{ 0, 64 }, 0)));
    var dst: [2 * dq.block_bytes]u8 = undefined;
    try dq.quantizeMatrix(&dst, &src, 2, 32);
    try testing.expectEqual(@as(u8, 127), dst[2]);
    try testing.expectEqual(@as(u8, 0), dst[dq.block_bytes + 2]);
    try testing.expectEqual(@as(u8, 127), dst[dq.block_bytes + 3]);
    try testing.expectError(error.Malformed, dq.quantizeMatrix(&dst, &src, 2, 16));
}

test "four bit row keeps exact codes and takes the first of equal scales" {
    const src = bf16Bytes(&splatBlock(&.{ 7, -7, 0, 1, 2, -3 }, 5));
    var dst: [dq.block_bytes]u8 = undefined;
    try dq.quantizeRow4(&dst, &src);
    try testing.expectEqualSlices(u8, &.{ 0x00, 0x3c, 7, 0xf9, 0, 1, 2, 0xfd, 5 }, dst[0..9]);
    const zero = bf16Bytes(&splatBlock(&.{}, 0));
    try dq.quantizeRow4(&dst, &zero);
    try testing.expectEqualSlices(u8, &@as([dq.block_bytes]u8, @splat(0)), &dst);
}

test "four bit row clips a lone peak when the rest of the block gains" {
    // With the full scale of 1, each 0.6 is 0.4 off. With 0.6 each is exact and only the peak loses.
    const src = bf16Bytes(&splatBlock(&.{7}, 0.6015625));
    var dst: [dq.block_bytes]u8 = undefined;
    try dq.quantizeRow4(&dst, &src);
    const scale: f16 = @bitCast(std.mem.readInt(u16, dst[0..2], .little));
    try testing.expect(scale < 0.99);
    try testing.expectEqual(7, dst[2]);
    try testing.expectEqual(1, dst[3]);
}

test "four bit row rounds a tie to the even code" {
    const src = bf16Bytes(&splatBlock(&.{ 7, 0.5, 1.5, 2.5, -0.5, -2.5 }, 3));
    var dst: [dq.block_bytes]u8 = undefined;
    try dq.quantizeRow4(&dst, &src);
    try testing.expectEqualSlices(u8, &.{ 0x00, 0x3c, 7, 0, 2, 2, 0, 0xfe, 3 }, dst[0..9]);
}
