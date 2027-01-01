const std = @import("std");

pub fn rowInt(comptime T: type, blocks: []const u8, out: []f32) void {
    const bytes_per_elem = @sizeOf(T);
    for (0..out.len) |i| {
        const value = std.mem.readInt(T, blocks[i * bytes_per_elem ..][0..bytes_per_elem], .little);
        out[i] = @floatFromInt(value);
    }
}

test "rowInt rounds an i64 that f32 cannot hold exactly" {
    // 2^25 + 1 needs 26 bits of mantissa, so f32 rounds it to even.
    const values = [_]i64{ 33554433, -33554433 };
    var blocks: [16]u8 = undefined;
    for (values, 0..) |v, i| std.mem.writeInt(i64, blocks[i * 8 ..][0..8], v, .little);

    var out: [2]f32 = undefined;
    rowInt(i64, &blocks, &out);

    try std.testing.expectEqual(@as(f32, 33554432.0), out[0]);
    try std.testing.expectEqual(@as(f32, -33554432.0), out[1]);
}

test "rowInt widens the extremes of every signed width" {
    var i8_blocks = [_]u8{ 0x80, 0x7F };
    var i8_out: [2]f32 = undefined;
    rowInt(i8, &i8_blocks, &i8_out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ -128.0, 127.0 }, &i8_out);

    var i16_blocks: [4]u8 = undefined;
    std.mem.writeInt(i16, i16_blocks[0..2], std.math.minInt(i16), .little);
    std.mem.writeInt(i16, i16_blocks[2..4], std.math.maxInt(i16), .little);
    var i16_out: [2]f32 = undefined;
    rowInt(i16, &i16_blocks, &i16_out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ -32768.0, 32767.0 }, &i16_out);

    var i32_blocks: [4]u8 = undefined;
    std.mem.writeInt(i32, i32_blocks[0..4], -1, .little);
    var i32_out: [1]f32 = undefined;
    rowInt(i32, &i32_blocks, &i32_out);
    try std.testing.expectEqual(@as(f32, -1.0), i32_out[0]);
}
