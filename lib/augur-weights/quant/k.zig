const std = @import("std");
const float = @import("float.zig");

pub fn scaleMinK4(scales: []const u8, j: usize, sc: *u8, m: *u8) void {
    if (j < 4) {
        sc.* = scales[j] & 63;
        m.* = scales[j + 4] & 63;
    } else {
        sc.* = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        m.* = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

pub fn rowQ2_K(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 80 ..][0..2], .little));
        const min = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 82 ..][0..2], .little));
        const scales = blocks[offset .. offset + 16];
        const qs = blocks[offset + 16 .. offset + 16 + 64];
        offset += 84;

        var is: usize = 0;
        var q_idx: usize = 0;
        for (0..2) |_| {
            var shift: u8 = 0;
            for (0..4) |_| {
                const sc = scales[is];
                is += 1;
                const dl = d * @as(f32, @floatFromInt(sc & 0xF));
                const ml = min * @as(f32, @floatFromInt(sc >> 4));
                for (0..16) |l| {
                    const val = @as(i8, @intCast((qs[q_idx + l] >> @as(u3, @intCast(shift))) & 3));
                    out[written] = dl * @as(f32, @floatFromInt(val)) - ml;
                    written += 1;
                }

                const sc2 = scales[is];
                is += 1;
                const dl2 = d * @as(f32, @floatFromInt(sc2 & 0xF));
                const ml2 = min * @as(f32, @floatFromInt(sc2 >> 4));
                for (0..16) |l| {
                    const val = @as(i8, @intCast((qs[q_idx + l + 16] >> @as(u3, @intCast(shift))) & 3));
                    out[written] = dl2 * @as(f32, @floatFromInt(val)) - ml2;
                    written += 1;
                }
                shift += 2;
            }
            q_idx += 32;
        }
    }
}

pub fn rowQ3_K(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const hmask = blocks[offset .. offset + 32];
        const qs = blocks[offset + 32 .. offset + 32 + 64];
        const scales_bytes = blocks[offset + 96 .. offset + 96 + 12];
        const d_all = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 108 ..][0..2], .little));
        offset += 110;

        var aux: [4]u32 = undefined;
        aux[0] = std.mem.readInt(u32, scales_bytes[0..4], .little);
        aux[1] = std.mem.readInt(u32, scales_bytes[4..8], .little);
        aux[2] = std.mem.readInt(u32, scales_bytes[8..12], .little);
        const tmp = aux[2];

        const kmask1: u32 = 0x03030303;
        const kmask2: u32 = 0x0f0f0f0f;

        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = ((aux[0]) & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = ((aux[1]) & kmask2) | (((tmp >> 2) & kmask1) << 4);

        var scales_buf: [16]u8 = undefined;
        inline for (0..4) |i| {
            std.mem.writeInt(u32, scales_buf[i * 4 ..][0..4], aux[i], .little);
        }
        const scales = std.mem.bytesAsSlice(i8, &scales_buf);

        const Bytes = @Vector(16, u8);
        const Signed = @Vector(16, i8);
        const Vec = @Vector(16, f32);
        inline for (0..8) |group| {
            inline for (0..2) |half| {
                const start = (group / 4) * 32 + half * 16;
                const packed_q: Bytes = qs[start..][0..16].*;
                const mask: Bytes = hmask[half * 16 ..][0..16].*;
                const low = (packed_q >> @splat(2 * (group % 4))) & @as(Bytes, @splat(3));
                const high = ((mask >> @splat(group)) & @as(Bytes, @splat(1))) << @splat(2);
                const vals = @as(Signed, @intCast(low | high)) - @as(Signed, @splat(4));
                const scale = d_all * @as(f32, @floatFromInt(scales[2 * group + half] - 32));
                out[written..][0..16].* = @as(Vec, @splat(scale)) * @as(Vec, @floatFromInt(vals));
                written += 16;
            }
        }
    }
}

pub fn rowQ4_K(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const min = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 2 ..][0..2], .little));
        const scales = blocks[offset + 4 .. offset + 4 + 12];
        const qs = blocks[offset + 16 .. offset + 16 + 128];
        offset += 144;

        var is: usize = 0;
        var j: usize = 0;
        while (j < 256) {
            var sc: u8 = undefined;
            var m: u8 = undefined;
            scaleMinK4(scales, is, &sc, &m);
            is += 1;
            const d1 = d * @as(f32, @floatFromInt(sc));
            const m1 = min * @as(f32, @floatFromInt(m));

            scaleMinK4(scales, is, &sc, &m);
            is += 1;
            const d2 = d * @as(f32, @floatFromInt(sc));
            const m2 = min * @as(f32, @floatFromInt(m));

            for (0..32) |l| {
                const val = qs[j / 2 + l] & 0xF;
                out[written] = d1 * @as(f32, @floatFromInt(val)) - m1;
                written += 1;
            }
            for (0..32) |l| {
                const val = qs[j / 2 + l] >> 4;
                out[written] = d2 * @as(f32, @floatFromInt(val)) - m2;
                written += 1;
            }
            j += 64;
        }
    }
}

pub fn rowQ5_K(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const min = float.f16ToF32(std.mem.readInt(u16, blocks[offset + 2 ..][0..2], .little));
        const scales = blocks[offset + 4 .. offset + 4 + 12];
        const qh = blocks[offset + 16 .. offset + 16 + 32];
        const ql = blocks[offset + 48 .. offset + 48 + 128];
        offset += 176;

        var is: usize = 0;
        var j: usize = 0;
        var u_bit1: u8 = 1;
        var u_bit2: u8 = 2;

        while (j < 256) {
            var sc: u8 = undefined;
            var m: u8 = undefined;
            scaleMinK4(scales, is, &sc, &m);
            is += 1;
            const d1 = d * @as(f32, @floatFromInt(sc));
            const m1 = min * @as(f32, @floatFromInt(m));

            scaleMinK4(scales, is, &sc, &m);
            is += 1;
            const d2 = d * @as(f32, @floatFromInt(sc));
            const m2 = min * @as(f32, @floatFromInt(m));

            for (0..32) |l| {
                const low = ql[j / 2 + l] & 0xF;
                const high = if ((qh[l] & u_bit1) != 0) @as(u8, 16) else @as(u8, 0);
                const val = low + high;
                out[written] = d1 * @as(f32, @floatFromInt(val)) - m1;
                written += 1;
            }
            for (0..32) |l| {
                const low = ql[j / 2 + l] >> 4;
                const high = if ((qh[l] & u_bit2) != 0) @as(u8, 16) else @as(u8, 0);
                const val = low + high;
                out[written] = d2 * @as(f32, @floatFromInt(val)) - m2;
                written += 1;
            }
            j += 64;
            u_bit1 <<= 2;
            u_bit2 <<= 2;
        }
    }
}

/// Sixteen adjacent weights share a signed scale. Each high byte
/// supplies two bits to each of four groups of 32.
pub inline fn q6Values(block: *const [210]u8, d: f32, part: usize, comptime group: usize, comptime half: usize) @Vector(16, f32) {
    const Bytes = @Vector(16, u8);
    const high: Bytes = block[128 + part * 32 + half * 16 ..][0..16].*;
    const low: Bytes = block[part * 64 + (group % 2) * 32 + half * 16 ..][0..16].*;
    const nibble = if (group < 2) low & @as(Bytes, @splat(15)) else low >> @splat(4);
    const bits = (high >> @splat(group * 2)) & @as(Bytes, @splat(3));
    const values = @as(@Vector(16, i8), @intCast(nibble | (bits << @splat(4)))) - @as(@Vector(16, i8), @splat(32));
    const sc: i8 = @bitCast(block[192 + part * 8 + group * 2 + half]);
    const scale = d * @as(f32, @floatFromInt(sc));
    const Vec = @Vector(16, f32);
    return @as(Vec, @floatFromInt(values)) * @as(Vec, @splat(scale));
}

pub fn rowQ6_K(blocks: []const u8, out: []f32) void {
    for (0..out.len / 256) |b| {
        const block = blocks[b * 210 ..][0..210];
        const d = float.f16ToF32(std.mem.readInt(u16, block[208..210], .little));
        for (0..2) |part| {
            inline for (0..4) |group| {
                inline for (0..2) |half| {
                    const i = b * 256 + part * 128 + group * 32 + half * 16;
                    out[i..][0..16].* = q6Values(block, d, part, group, half);
                }
            }
        }
    }
}

pub fn rowQ8_K(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = @as(f32, @bitCast(std.mem.readInt(u32, blocks[offset..][0..4], .little)));
        const qs = std.mem.bytesAsSlice(i8, blocks[offset + 4 .. offset + 4 + 256]);
        offset += 292;

        for (0..256) |j| {
            out[written + j] = d * @as(f32, @floatFromInt(qs[j]));
        }
        written += 256;
    }
}

test "the six bit scale and minimum unpack of a K super block" {
    var scales: [12]u8 = @splat(0);
    scales[0] = 0x3F;
    scales[4] = 0x01;
    var sc: u8 = undefined;
    var m: u8 = undefined;
    scaleMinK4(&scales, 0, &sc, &m);
    try std.testing.expectEqual(@as(u8, 63), sc);
    try std.testing.expectEqual(@as(u8, 1), m);

    var high: [12]u8 = @splat(0);
    high[8] = 0x0F;
    high[0] = 0xC0;
    scaleMinK4(&high, 4, &sc, &m);
    try std.testing.expectEqual(@as(u8, 0x3F), sc);
}

test "q6_K reads the second half of a block from its own quants and scales" {
    var block: [210]u8 = @splat(0);
    std.mem.writeInt(u16, block[208..210], 0x3C00, .little);
    for (0..16) |i| block[192 + i] = 1;
    block[64] = 0x21; // ql[64] is element 128, the first of the second pass

    var out: [256]f32 = undefined;
    rowQ6_K(&block, &out);

    // Reading ql[0] instead of ql[64] here would give -32 and -32.
    try std.testing.expectEqual(@as(f32, -31.0), out[128]);
    try std.testing.expectEqual(@as(f32, -30.0), out[192]);
    try std.testing.expectEqual(@as(f32, -32.0), out[0]);
}

test "q6_K places the high nibble of ql sixty four elements later" {
    var block: [210]u8 = @splat(0);
    std.mem.writeInt(u16, block[208..210], 0x3C00, .little);
    for (0..16) |i| block[192 + i] = 1;
    block[0] = 0x21;

    var out: [256]f32 = undefined;
    rowQ6_K(&block, &out);

    try std.testing.expectEqual(@as(f32, -31.0), out[0]);
    try std.testing.expectEqual(@as(f32, -32.0), out[1]);
    try std.testing.expectEqual(@as(f32, -32.0), out[32]);
    try std.testing.expectEqual(@as(f32, -30.0), out[64]);
    try std.testing.expectEqual(@as(f32, -32.0), out[96]);
}

test "q6_K takes the top two bits of a quant from qh" {
    var block: [210]u8 = @splat(0);
    std.mem.writeInt(u16, block[208..210], 0x3C00, .little);
    for (0..16) |i| block[192 + i] = 1;
    block[0] = 0x01;
    block[128] = 0x03;

    var out: [256]f32 = undefined;
    rowQ6_K(&block, &out);

    try std.testing.expectEqual(@as(f32, 17.0), out[0]);
}

test "a K block with a zero scale gives zeros" {
    const block: [144]u8 = @splat(0);
    var out: [256]f32 = undefined;
    rowQ4_K(&block, &out);
    for (out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "q4_K applies its sub block scale and minimum" {
    var block: [144]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, block[2..4], 0x3C00, .little);
    block[4] = 2;
    block[8] = 3;
    block[16] = 0x51;

    var out: [256]f32 = undefined;
    rowQ4_K(&block, &out);

    try std.testing.expectEqual(@as(f32, 2.0 * 1.0 - 3.0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0 * 0.0 - 3.0), out[1]);
    try std.testing.expectEqual(@as(f32, 0.0), out[32]);
}

test "q8_K reads a full f32 scale and not an f16" {
    var block: [292]u8 = @splat(0);
    std.mem.writeInt(u32, block[0..4], @bitCast(@as(f32, 0.25)), .little);
    block[4] = @bitCast(@as(i8, -4));
    block[5] = @bitCast(@as(i8, 8));

    var out: [256]f32 = undefined;
    rowQ8_K(&block, &out);

    try std.testing.expectEqual(@as(f32, -1.0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0), out[1]);
}

test "every K type fills two whole blocks with finite values" {
    const quant = @import("../quant.zig");
    inline for (.{
        .{ quant.QuantType.q2_k, 84 },  .{ quant.QuantType.q3_k, 110 },
        .{ quant.QuantType.q4_k, 144 }, .{ quant.QuantType.q5_k, 176 },
        .{ quant.QuantType.q6_k, 210 }, .{ quant.QuantType.q8_k, 292 },
    }) |c| {
        const blocks: [c[1] * 2]u8 = @splat(0xA5);
        var out: [512]f32 = undefined;
        @memset(&out, std.math.nan(f32));
        try quant.dequantize(c[0], &blocks, &out);
        for (out) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

test "q2_K with non-zero d, dmin, and scales" {
    var block: [84]u8 = @splat(0);
    std.mem.writeInt(u16, block[80..82], 0x3C00, .little);
    std.mem.writeInt(u16, block[82..84], 0x3C00, .little);
    block[0] = 0x12;
    block[1] = 0x34;
    block[16] = 0x55;

    var out: [256]f32 = undefined;
    rowQ2_K(&block, &out);

    const expected_dl = 1.0 * @as(f32, @floatFromInt(0x12 & 0xF));
    const expected_ml = 1.0 * @as(f32, @floatFromInt(0x12 >> 4));
    const q_val = @as(i8, @intCast(0x55 & 3));
    try std.testing.expectApproxEqAbs(expected_dl * @as(f32, @floatFromInt(q_val)) - expected_ml, out[0], 0.01);

    const q_val16 = @as(i8, @intCast((block[16 + 16] >> 0) & 3));
    const expected_dl2 = 1.0 * @as(f32, @floatFromInt(0x34 & 0xF));
    const expected_ml2 = 1.0 * @as(f32, @floatFromInt(0x34 >> 4));
    try std.testing.expectApproxEqAbs(expected_dl2 * @as(f32, @floatFromInt(q_val16)) - expected_ml2, out[16], 0.01);
}

test "q3_K decodes every mask bit and both halves across blocks" {
    var rng = std.Random.DefaultPrng.init(432);
    var bytes: [2 * 110]u8 = undefined;
    rng.random().bytes(&bytes);
    var decoded: [512]f32 = undefined;
    for (0..2) |b| std.mem.writeInt(u16, bytes[b * 110 + 108 ..][0..2], @bitCast(@as(f16, if (b == 0) 0.5 else -0.25)), .little);
    rowQ3_K(&bytes, &decoded);
    for (decoded, 0..) |actual, i| {
        const block = bytes[i / 256 * 110 ..][0..110];
        const group = i % 256 / 32;
        const lane = i % 32;
        const low = (block[32 + group / 4 * 32 + lane] >> @intCast(group % 4 * 2)) & 3;
        const sign: i32 = if (block[lane] & (@as(u8, 1) << @intCast(group)) == 0) -4 else 0;
        const scale_index = i % 256 / 16;
        const sc_low = (block[96 + scale_index % 8] >> @intCast(scale_index / 8 * 4)) & 15;
        const sc_high = (block[104 + scale_index % 4] >> @intCast(scale_index / 4 * 2)) & 3;
        const scale = @as(i32, sc_low + 16 * sc_high) - 32;
        const d: f32 = if (i < 256) 0.5 else -0.25;
        try std.testing.expectEqual(d * @as(f32, @floatFromInt(scale * (@as(i32, low) + sign))), actual);
    }
}

test "q3_K hmask inversion polarity" {
    var block: [110]u8 = @splat(0);
    std.mem.writeInt(u16, block[108..110], 0x3C00, .little);
    @memset(block[96..108], 0x20);
    block[32] = 0x01;
    block[0] = 0x00;

    var out: [256]f32 = undefined;
    rowQ3_K(&block, &out);

    try std.testing.expectApproxEqAbs(@as(f32, 96.0), out[0], 0.1);

    var block2: [110]u8 = @splat(0);
    std.mem.writeInt(u16, block2[108..110], 0x3C00, .little);
    @memset(block2[96..108], 0x20);
    block2[32] = 0x01;
    block2[0] = 0x01;

    var out2: [256]f32 = undefined;
    rowQ3_K(&block2, &out2);

    try std.testing.expectApproxEqAbs(@as(f32, -32.0), out2[0], 0.1);
}

test "q5_K qh bit adds sixteen" {
    var block: [176]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, block[2..4], 0x3C00, .little);
    @memset(block[4..16], 0x01);
    block[48] = 0x05;

    var out: [256]f32 = undefined;
    rowQ5_K(&block, &out);

    const low = 5 & 0xF;
    const with_bit = low;
    try std.testing.expectApproxEqAbs(1.0 * @as(f32, @floatFromInt(with_bit)) - 1.0, out[0], 0.01);

    var block2: [176]u8 = @splat(0);
    std.mem.writeInt(u16, block2[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, block2[2..4], 0x3C00, .little);
    @memset(block2[4..16], 0x01);
    block2[48] = 0x05;
    block2[16] = 0x01;

    var out2: [256]f32 = undefined;
    rowQ5_K(&block2, &out2);

    const with_high = low + 16;
    try std.testing.expectApproxEqAbs(1.0 * @as(f32, @floatFromInt(with_high)) - 1.0, out2[0], 0.01);
}
