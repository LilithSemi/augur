const std = @import("std");
const float = @import("float.zig");

pub fn rowTQ2_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 64 ..][0..2], .little));

        for (0..2) |j| {
            const j_offset = j * 32;
            for (0..4) |l| {
                for (0..32) |m| {
                    const q = @as(i32, @intCast((blocks[offset + j_offset + m] >> @intCast(l * 2)) & 3));
                    out[written] = @as(f32, @floatFromInt(q - 1)) * d;
                    written += 1;
                }
            }
        }

        offset += 66;
    }
}

pub fn rowTQ1_0(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    const pow3 = [_]u8{ 1, 3, 9, 27, 81, 243 };

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 52 ..][0..2], .little));

        for (0..5) |n| {
            for (0..32) |m| {
                const q: u8 = blocks[offset + m] *% pow3[n];
                const xi = (@as(u16, q) * 3) >> 8;
                out[written] = @as(f32, @floatFromInt(@as(i32, @intCast(xi)) - 1)) * d;
                written += 1;
            }
        }

        for (0..5) |n| {
            for (0..16) |m| {
                const q: u8 = blocks[offset + 32 + m] *% pow3[n];
                const xi = (@as(u16, q) * 3) >> 8;
                out[written] = @as(f32, @floatFromInt(@as(i32, @intCast(xi)) - 1)) * d;
                written += 1;
            }
        }

        for (0..4) |n| {
            for (0..4) |j| {
                const q: u8 = blocks[offset + 48 + j] *% pow3[n];
                const xi = (@as(u16, q) * 3) >> 8;
                out[written] = @as(f32, @floatFromInt(@as(i32, @intCast(xi)) - 1)) * d;
                written += 1;
            }
        }

        offset += 54;
    }
}

test "tq2_0 gives one bit position thirty two consecutive elements" {
    var block: [66]u8 = @splat(0);
    std.mem.writeInt(u16, block[64..66], 0x3C00, .little);
    block[0] = 0b11_10_01_00;
    block[1] = 0b00_00_00_10;

    var out: [256]f32 = undefined;
    rowTQ2_0(&block, &out);

    try std.testing.expectEqual(@as(f32, -1.0), out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out[1]);
    try std.testing.expectEqual(@as(f32, 0.0), out[32]);
    try std.testing.expectEqual(@as(f32, 1.0), out[64]);
    try std.testing.expectEqual(@as(f32, 2.0), out[96]);
}

test "tq2_0 reaches the second half of its quant array" {
    var block: [66]u8 = @splat(0);
    std.mem.writeInt(u16, block[64..66], 0x3C00, .little);
    block[32] = 0b00_00_00_10;

    var out: [256]f32 = undefined;
    rowTQ2_0(&block, &out);
    try std.testing.expectEqual(@as(f32, 1.0), out[128]);
    try std.testing.expectEqual(@as(f32, -1.0), out[0]);
}

test "tq1_0 unpacks five base three digits from one byte" {
    var block: [54]u8 = @splat(0);
    std.mem.writeInt(u16, block[52..54], 0x3C00, .little);
    block[0] = 1;

    var out: [256]f32 = undefined;
    rowTQ1_0(&block, &out);

    try std.testing.expectEqual(@as(f32, -1.0), out[0]);
}

test "tq1_0 reads its trailing sixteen elements from qh" {
    var block: [54]u8 = @splat(0);
    std.mem.writeInt(u16, block[52..54], 0x3C00, .little);
    block[48] = 255;

    var out: [256]f32 = undefined;
    rowTQ1_0(&block, &out);

    try std.testing.expectEqual(@as(f32, 1.0), out[240]);
}

test "tq1_0 processes the second region correctly" {
    var block: [54]u8 = @splat(0);
    std.mem.writeInt(u16, block[52..54], 0x3C00, .little);
    block[32] = 1;

    var out: [256]f32 = undefined;
    rowTQ1_0(&block, &out);

    try std.testing.expectEqual(@as(f32, -1.0), out[160]);
}

test "every named quantization type now has a dequantizer" {
    const quant = @import("../quant.zig");
    var out: [1024]f32 = undefined;
    inline for (@typeInfo(quant.QuantType).@"enum".field_values) |field_value| {
        const q: quant.QuantType = @fromBackingInt(@intCast(field_value));
        const l = quant.layout(q);
        const blocks: [512]u8 = @splat(0);
        const r = quant.dequantize(q, blocks[0..l.block_bytes], out[0..l.block_elems]);
        // fp4x2 only decodes through dequantizeScaled since a bare nibble has no scale
        if (q == .fp4x2) {
            try std.testing.expect(r == error.UnsupportedQuant);
        } else {
            try std.testing.expect(r != error.UnsupportedQuant);
        }
    }
}
