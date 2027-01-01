const std = @import("std");

pub const byte_to_code: [256]u21 = blk: {
    var table: [256]u21 = undefined;
    var n: u32 = 0;

    for (0..256) |b| {
        if (b >= 0x21 and b <= 0x7E) {
            table[b] = @intCast(b);
        } else if (b >= 0xA1 and b <= 0xAC) {
            table[b] = @intCast(b);
        } else if (b >= 0xAE) {
            table[b] = @intCast(b);
        } else {
            table[b] = 0x100 + n;
            n += 1;
        }
    }

    var seen: [0x144]bool = @splat(false);
    for (table) |code| {
        if (code >= 0x144) @compileError("code point out of range");
        if (seen[code]) @compileError("duplicate code point");
        seen[code] = true;
    }

    break :blk table;
};

pub fn codeToByte(code: u21) ?u8 {
    for (byte_to_code, 0..) |c, b| {
        if (c == code) return @intCast(b);
    }
    return null;
}

test "byte_to_code has 256 distinct entries and round trips" {
    var seen: [0x144]bool = @splat(false);
    for (byte_to_code, 0..) |code, b| {
        try std.testing.expect(!seen[code]);
        seen[code] = true;

        try std.testing.expectEqual(@as(?u8, @intCast(b)), codeToByte(code));
    }
}

test "byte_to_code specific anchors" {
    try std.testing.expectEqual(@as(u21, 0x120), byte_to_code[' ']);
    try std.testing.expectEqual(@as(u21, 0x10A), byte_to_code['\n']);
    try std.testing.expectEqual(@as(u21, 0x21), byte_to_code['!']);
    try std.testing.expectEqual(@as(u21, 0x7E), byte_to_code['~']);
    try std.testing.expectEqual(@as(u21, 0x100), byte_to_code[0]);
}

test "codeToByte returns null for code points outside the table" {
    try std.testing.expectEqual(@as(?u8, null), codeToByte(0x200));
    try std.testing.expectEqual(@as(?u8, null), codeToByte(0x145));
}
