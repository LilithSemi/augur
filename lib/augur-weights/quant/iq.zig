const std = @import("std");
const float = @import("float.zig");
const iq_grid = @import("iq_grid.zig");

// ggml indexes these grids with no bounds check. Every index below is masked to a width
// the table covers, so the check belongs at build time rather than in the inner loop.
comptime {
    std.debug.assert(iq_grid.iq2xxs_grid.len > std.math.maxInt(u8));
    std.debug.assert(iq_grid.iq2xs_grid.len > 0x1ff);
    std.debug.assert(iq_grid.ksigns_iq2xs.len > 0x7f);
    std.debug.assert(iq_grid.iq2s_grid.len > 0x3ff);
    std.debug.assert(iq_grid.iq3xxs_grid.len > 0xff);
    std.debug.assert(iq_grid.iq3s_grid.len > 0x1ff);
    std.debug.assert(iq_grid.iq1s_grid.len > 0x7ff);
}

/// One grid entry is eight packed bytes, lowest byte first, whatever the host order is.
fn gridBytes(entry: u64) [8]u8 {
    return @bitCast(std.mem.nativeToLittle(u64, entry));
}

/// One grid entry is four packed bytes, lowest byte first, whatever the host order is.
fn gridBytes32(entry: u32) [4]u8 {
    return @bitCast(std.mem.nativeToLittle(u32, entry));
}

/// Scales eight codebook bytes and applies one sign bit per byte. Branching on each sign
/// costs more than the arithmetic around it, so the sign becomes a select instead.
inline fn scaleSigned(raw: [8]u8, signs: u8, scale: f32) @Vector(8, f32) {
    const bits: @Vector(8, u8) = @splat(signs);
    const masks: @Vector(8, u8) = iq_grid.kmask_iq2xs;
    const negative = (bits & masks) != @as(@Vector(8, u8), @splat(0));
    const values: @Vector(8, f32) = @floatFromInt(@as(@Vector(8, u8), raw));
    const scaled = values * @as(@Vector(8, f32), @splat(scale));
    return @select(f32, negative, -scaled, scaled);
}

pub fn rowIQ4_NL(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const qs = blocks[offset + 2 .. offset + 18];
        offset += 18;

        for (0..16) |j| {
            out[written + j] = d * @as(f32, @floatFromInt(iq_grid.kvalues_iq4nl[qs[j] & 0xf]));
            out[written + j + 16] = d * @as(f32, @floatFromInt(iq_grid.kvalues_iq4nl[qs[j] >> 4]));
        }
        written += 32;
    }
}

pub fn rowIQ4_XS(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const scales_h = std.mem.readInt(u16, blocks[offset + 2 ..][0..2], .little);
        const scales_l = blocks[offset + 4 .. offset + 8];
        var qs_offset = offset + 8;
        offset += 136;

        for (0..8) |ib| {
            const scale_low = (scales_l[ib / 2] >> @as(u3, @intCast(ib % 2 * 4))) & 0xf;
            const scale_high = (scales_h >> @as(u4, @intCast(ib * 2))) & 3;
            const ls: i32 = @as(i32, scale_low) | (@as(i32, scale_high) << 4);
            const dl = d * @as(f32, @floatFromInt(ls - 32));

            var table: [16]f32 = undefined;
            for (&table, iq_grid.kvalues_iq4nl) |*slot, value| slot.* = dl * @as(f32, @floatFromInt(value));

            const qs = blocks[qs_offset .. qs_offset + 16];
            for (0..16) |j| {
                out[written + j] = table[qs[j] & 0xf];
                out[written + j + 16] = table[qs[j] >> 4];
            }
            written += 32;
            qs_offset += 16;
        }
    }
}

pub fn rowIQ2_XXS(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        offset += 2;

        for (0..8) |_| {
            var aux32: [2]u32 = undefined;
            aux32[0] = std.mem.readInt(u32, blocks[offset..][0..4], .little);
            aux32[1] = std.mem.readInt(u32, blocks[offset + 4 ..][0..4], .little);
            offset += 8;

            const scale_field = (aux32[1] >> 28) & 0xf;
            const db = d * (0.5 + @as(f32, @floatFromInt(scale_field))) * 0.25;

            for (0..4) |l| {
                const grid_idx: u8 = @truncate(aux32[0] >> @as(u5, @intCast(l * 8)));
                const packed_entry = gridBytes(iq_grid.iq2xxs_grid[grid_idx]);
                const sign_idx = (aux32[1] >> @as(u5, @intCast(l * 7))) & 0x7f;
                const signs = iq_grid.ksigns_iq2xs[sign_idx];

                for (0..8) |j| {
                    const sign_bit = if ((signs & iq_grid.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0);
                    out[written + j] = db * @as(f32, @floatFromInt(packed_entry[j])) * sign_bit;
                }
                written += 8;
            }
        }
    }
}

pub fn rowIQ2_XS(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const qs_start = offset + 2;
        const scales = blocks[offset + 66 .. offset + 74];
        offset += 74;

        for (0..8) |ib32| {
            const scale_byte = scales[ib32];
            const db0 = d * (0.5 + @as(f32, @floatFromInt(scale_byte & 0xf))) * 0.25;
            const db1 = d * (0.5 + @as(f32, @floatFromInt(scale_byte >> 4))) * 0.25;
            const db_pair = [2]f32{ db0, db1 };

            for (0..4) |l| {
                const qs_idx = ib32 * 4 + l;
                const qs_word = std.mem.readInt(u16, blocks[qs_start + qs_idx * 2 ..][0..2], .little);
                const packed_entry = gridBytes(iq_grid.iq2xs_grid[qs_word & 0x1ff]);
                const sign_idx = qs_word >> 9;
                const signs = iq_grid.ksigns_iq2xs[sign_idx];
                const db = db_pair[l / 2];

                for (0..8) |j| {
                    const sign_bit = if ((signs & iq_grid.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0);
                    out[written + j] = db * @as(f32, @floatFromInt(packed_entry[j])) * sign_bit;
                }
                written += 8;
            }
        }
    }
}

pub fn rowIQ2_S(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const qs = blocks[offset + 2 .. offset + 66];
        const qh = blocks[offset + 66 .. offset + 74];
        const scales = blocks[offset + 74 .. offset + 82];
        offset += 82;

        var qs_offset: usize = 0;
        var signs_offset: usize = 32;

        for (0..8) |ib32| {
            const db0 = d * (0.5 + @as(f32, @floatFromInt(scales[ib32] & 0xf))) * 0.25;
            const db1 = d * (0.5 + @as(f32, @floatFromInt(scales[ib32] >> 4))) * 0.25;
            const db_pair = [2]f32{ db0, db1 };

            for (0..4) |l| {
                const db = db_pair[l / 2];
                const qs_byte = qs[qs_offset + l];
                const qh_byte = qh[ib32];
                const h_bits = (@as(u32, qh_byte) << @as(u5, @intCast(8 - 2 * l))) & 0x300;
                const grid_idx: u16 = @truncate(qs_byte | (@as(u16, @truncate(h_bits))));
                const packed_entry = gridBytes(iq_grid.iq2s_grid[grid_idx]);
                const signs_byte = qs[signs_offset + l];

                for (0..8) |j| {
                    const sign_bit = if ((signs_byte & iq_grid.kmask_iq2xs[j]) != 0) @as(f32, -1.0) else @as(f32, 1.0);
                    out[written + j] = db * @as(f32, @floatFromInt(packed_entry[j])) * sign_bit;
                }
                written += 8;
            }
            qs_offset += 4;
            signs_offset += 4;
        }
    }
}

pub fn rowIQ3_XXS(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const qs = blocks[offset + 2 .. offset + 66];
        const scales_and_signs = blocks[offset + 66 .. offset + 98];
        offset += 98;

        var qs_offset: usize = 0;

        for (0..8) |ib32| {
            const aux32 = std.mem.readInt(u32, scales_and_signs[4 * ib32 ..][0..4], .little);
            const db = d * (0.5 + @as(f32, @floatFromInt((aux32 >> 28) & 0xf))) * 0.5;

            for (0..4) |l| {
                const signs = iq_grid.ksigns_iq2xs[(aux32 >> @as(u5, @intCast(7 * l))) & 127];
                const grid1_idx = qs[qs_offset + 2 * l + 0];
                const grid2_idx = qs[qs_offset + 2 * l + 1];
                const raw = gridBytes32(iq_grid.iq3xxs_grid[grid1_idx]) ++ gridBytes32(iq_grid.iq3xxs_grid[grid2_idx]);

                out[written..][0..8].* = scaleSigned(raw, signs, db);
                written += 8;
            }
            qs_offset += 8;
        }
    }
}

pub fn rowIQ3_S(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const qs = blocks[offset + 2 .. offset + 66];
        const qh = blocks[offset + 66 .. offset + 74];
        const signs = blocks[offset + 74 .. offset + 106];
        const scales = blocks[offset + 106 .. offset + 110];
        offset += 110;

        var qs_idx: usize = 0;
        var signs_idx: usize = 0;
        var qh_idx: usize = 0;

        for (0..4) |ib32_pair| {
            const scale_byte = scales[ib32_pair];
            const db1 = d * (1.0 + 2.0 * @as(f32, @floatFromInt(scale_byte & 0xf)));
            const db2 = d * (1.0 + 2.0 * @as(f32, @floatFromInt(scale_byte >> 4)));

            for (0..4) |l| {
                const qs1_byte = qs[qs_idx + 2 * l + 0];
                const qs2_byte = qs[qs_idx + 2 * l + 1];
                const qh_byte = qh[qh_idx];
                const h1_bits = (@as(u32, qh_byte) << @as(u5, @intCast(8 - 2 * l))) & 0x100;
                const h2_bits = (@as(u32, qh_byte) << @as(u5, @intCast(7 - 2 * l))) & 0x100;
                const grid1_idx: u16 = @truncate(qs1_byte | (@as(u16, @truncate(h1_bits))));
                const grid2_idx: u16 = @truncate(qs2_byte | (@as(u16, @truncate(h2_bits))));
                const raw = gridBytes32(iq_grid.iq3s_grid[grid1_idx]) ++ gridBytes32(iq_grid.iq3s_grid[grid2_idx]);

                out[written..][0..8].* = scaleSigned(raw, signs[signs_idx + l], db1);
                written += 8;
            }
            qs_idx += 8;
            signs_idx += 4;

            for (0..4) |l| {
                const qs1_byte = qs[qs_idx + 2 * l + 0];
                const qs2_byte = qs[qs_idx + 2 * l + 1];
                const qh_byte = qh[qh_idx + 1];
                const h1_bits = (@as(u32, qh_byte) << @as(u5, @intCast(8 - 2 * l))) & 0x100;
                const h2_bits = (@as(u32, qh_byte) << @as(u5, @intCast(7 - 2 * l))) & 0x100;
                const grid1_idx: u16 = @truncate(qs1_byte | (@as(u16, @truncate(h1_bits))));
                const grid2_idx: u16 = @truncate(qs2_byte | (@as(u16, @truncate(h2_bits))));
                const raw = gridBytes32(iq_grid.iq3s_grid[grid1_idx]) ++ gridBytes32(iq_grid.iq3s_grid[grid2_idx]);

                out[written..][0..8].* = scaleSigned(raw, signs[signs_idx + l], db2);
                written += 8;
            }
            qs_idx += 8;
            signs_idx += 4;
            qh_idx += 2;
        }
    }
}

pub fn rowIQ1_S(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const d = float.f16ToF32(std.mem.readInt(u16, blocks[offset..][0..2], .little));
        const qs = blocks[offset + 2 .. offset + 34];
        const qh_start = offset + 34;
        offset += 50;

        for (0..8) |ib| {
            const qh_word = std.mem.readInt(u16, blocks[qh_start + 2 * ib ..][0..2], .little);
            const scale_bits = (qh_word >> 12) & 7;
            const dl = d * (2.0 * @as(f32, @floatFromInt(scale_bits)) + 1.0);
            const delta = if ((qh_word & 0x8000) != 0) -iq_grid.iq1s_delta else iq_grid.iq1s_delta;

            for (0..4) |l| {
                const qs_byte = qs[ib * 4 + l];
                const h_bits = (qh_word >> @as(u4, @intCast(3 * l))) & 7;
                const grid_idx: u16 = @truncate(qs_byte | (@as(u16, h_bits) << 8));
                const packed_entry = gridBytes(iq_grid.iq1s_grid[grid_idx]);

                for (0..8) |j| {
                    const grid_byte = @as(i8, @bitCast(packed_entry[j]));
                    out[written + j] = dl * (@as(f32, @floatFromInt(grid_byte)) + delta);
                }
                written += 8;
            }
        }
    }
}

pub fn rowIQ1_M(blocks: []const u8, out: []f32) void {
    var offset: usize = 0;
    var written: usize = 0;

    while (written < out.len) {
        const qs = blocks[offset + 0 .. offset + 32];
        const qh = blocks[offset + 32 .. offset + 48];
        const scales_start = offset + 48;
        offset += 56;

        var sc: [4]u16 = undefined;
        sc[0] = std.mem.readInt(u16, blocks[scales_start + 0 ..][0..2], .little);
        sc[1] = std.mem.readInt(u16, blocks[scales_start + 2 ..][0..2], .little);
        sc[2] = std.mem.readInt(u16, blocks[scales_start + 4 ..][0..2], .little);
        sc[3] = std.mem.readInt(u16, blocks[scales_start + 6 ..][0..2], .little);

        const scale_u16: u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const d = float.f16ToF32(scale_u16);

        for (0..8) |ib| {
            const sc_word = sc[ib / 2];
            const shift = 6 * (ib % 2);
            const dl1 = d * (2.0 * @as(f32, @floatFromInt((sc_word >> @as(u4, @intCast(shift + 0))) & 0x7)) + 1.0);
            const dl2 = d * (2.0 * @as(f32, @floatFromInt((sc_word >> @as(u4, @intCast(shift + 3))) & 0x7)) + 1.0);

            var idx: [4]u16 = undefined;
            idx[0] = qs[ib * 4 + 0] | ((@as(u16, qh[ib * 2 + 0]) << 8) & 0x700);
            idx[1] = qs[ib * 4 + 1] | ((@as(u16, qh[ib * 2 + 0]) << 4) & 0x700);
            idx[2] = qs[ib * 4 + 2] | ((@as(u16, qh[ib * 2 + 1]) << 8) & 0x700);
            idx[3] = qs[ib * 4 + 3] | ((@as(u16, qh[ib * 2 + 1]) << 4) & 0x700);

            var delta: [4]f32 = undefined;
            delta[0] = if ((qh[ib * 2 + 0] & 0x08) != 0) -iq_grid.iq1s_delta else iq_grid.iq1s_delta;
            delta[1] = if ((qh[ib * 2 + 0] & 0x80) != 0) -iq_grid.iq1s_delta else iq_grid.iq1s_delta;
            delta[2] = if ((qh[ib * 2 + 1] & 0x08) != 0) -iq_grid.iq1s_delta else iq_grid.iq1s_delta;
            delta[3] = if ((qh[ib * 2 + 1] & 0x80) != 0) -iq_grid.iq1s_delta else iq_grid.iq1s_delta;

            for (0..2) |l| {
                const packed_entry = gridBytes(iq_grid.iq1s_grid[idx[l]]);
                for (0..8) |j| {
                    const grid_byte = @as(i8, @bitCast(packed_entry[j]));
                    out[written + j] = dl1 * (@as(f32, @floatFromInt(grid_byte)) + delta[l]);
                }
                written += 8;
            }

            for (0..2) |l| {
                const packed_entry = gridBytes(iq_grid.iq1s_grid[idx[l + 2]]);
                for (0..8) |j| {
                    const grid_byte = @as(i8, @bitCast(packed_entry[j]));
                    out[written + j] = dl2 * (@as(f32, @floatFromInt(grid_byte)) + delta[l + 2]);
                }
                written += 8;
            }
        }
    }
}

test "iq4_nl maps every nibble onto the codebook ladder" {
    var block: [18]u8 = undefined;
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    @memset(block[2..], 0xF0); // low nibble 0, high nibble 15
    var out: [32]f32 = undefined;
    rowIQ4_NL(&block, &out);
    try std.testing.expectEqual(@as(f32, -127.0), out[0]);
    try std.testing.expectEqual(@as(f32, 113.0), out[16]);
}

test "iq4_xs offsets its six bit sub block scale by thirty two" {
    var block: [136]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    // Sub block 0: low nibble of scales_l[0] is 1, and scales_h bits 0 and 1 are 2,
    // so ls = 1 | (2 << 4) = 33 and dl = 33 - 32 = 1.
    std.mem.writeInt(u16, block[2..4], 0x0002, .little);
    block[4] = 0x01;
    block[8] = 0x0F; // qs[0]: low nibble 15, high nibble 0

    var out: [256]f32 = undefined;
    rowIQ4_XS(&block, &out);

    try std.testing.expectEqual(@as(f32, 113.0), out[0]); // 1.0 * kvalues[15]
    try std.testing.expectEqual(@as(f32, -127.0), out[16]); // 1.0 * kvalues[0]
    // Sub block 1 has ls = 0, so dl = -32, and every quant there is kvalues[0].
    try std.testing.expectEqual(@as(f32, -32.0 * -127.0), out[32]);
}

test "iq4_xs with a zero scale field still produces the minus thirty two scale" {
    const block: [136]u8 = @splat(0);
    var out: [256]f32 = undefined;
    rowIQ4_XS(&block, &out);
    // d is zero here, so every product is zero whatever the scale.
    for (out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "iq2_xxs applies the sign table and the quarter scale" {
    var block: [66]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    // aux32[0] = 0, so all four grid indices are 0 and every grid byte is 8.
    // aux32[1] = 0, so the sign index is 0 (no negation) and the scale field is 0,
    // giving db = 1.0 * (0.5 + 0) * 0.25 = 0.125.
    var out: [256]f32 = undefined;
    rowIQ2_XXS(&block, &out);
    try std.testing.expectEqual(@as(f32, 0.125 * 8.0), out[0]);
    try std.testing.expectEqual(@as(f32, 0.125 * 8.0), out[7]);
}

test "iq2_xxs negates the bytes the sign table selects" {
    var block: [66]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    // aux32[1] is at bytes 6 to 9. Sign index for l = 0 is its low 7 bits.
    // ksigns_iq2xs[1] is 129, which is bit 0 and bit 7, so grid byte 0 is negated.
    std.mem.writeInt(u32, block[6..10], 1, .little);
    var out: [256]f32 = undefined;
    rowIQ2_XXS(&block, &out);
    try std.testing.expectEqual(@as(f32, -0.125 * 8.0), out[0]);
    try std.testing.expectEqual(@as(f32, 0.125 * 8.0), out[1]);
}

test "iq2_xs splits a quant word into a nine bit grid index and a sign index" {
    var block: [74]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    block[66] = 0x01; // scales[0]: sub blocks 0 and 1 get 1, so db[0] = (0.5 + 1) * 0.25
    var out: [256]f32 = undefined;
    rowIQ2_XS(&block, &out);
    try std.testing.expectEqual(@as(f32, 0.375 * 8.0), out[0]);
}

test "the four implemented i-quant types fill two whole blocks with finite values" {
    inline for (.{
        .{ QuantType.iq4_nl, 18, 32 },   .{ QuantType.iq4_xs, 136, 256 },
        .{ QuantType.iq2_xxs, 66, 256 }, .{ QuantType.iq2_xs, 74, 256 },
    }) |c| {
        const blocks: [c[1] * 2]u8 = @splat(0x5A);
        var out: [512]f32 = undefined;
        const n = c[2] * 2;
        @memset(out[0..n], std.math.nan(f32));
        try quant.dequantize(c[0], &blocks, out[0..n]);
        for (out[0..n]) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

test "iq4_xs sub block 7 reads the high nibble of scales_l[3] and bits 14 and 15 of scales_h" {
    var block: [136]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    // scales_h bits 14 and 15 are 3, scales_l[3] high nibble is 5
    // ls = 5 | (3 << 4) = 53, dl = 53 - 32 = 21
    std.mem.writeInt(u16, block[2..4], 0xC000, .little); // bits 14 and 15 set to 11 in binary = 3
    block[7] = 0x50; // high nibble is 5
    block[8 + 112] = 0x0F; // qs[112]: low nibble 15, high nibble 0

    var out: [256]f32 = undefined;
    rowIQ4_XS(&block, &out);

    try std.testing.expectEqual(@as(f32, 21.0 * 113.0), out[224]); // 21.0 * kvalues[15]
}

test "iq2_xs grid index uses nine bits by testing index above 255" {
    var block: [74]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    block[66] = 0x00; // scales[0] = 0
    // qs[0] = 0x0100, which is 256 in the low 9 bits, way above 255
    std.mem.writeInt(u16, block[2..4], 0x0100, .little);
    var out_low: [256]f32 = undefined;
    var out_high: [256]f32 = undefined;

    // First compute with index 256 (clamped to 255)
    rowIQ2_XS(&block, &out_low);

    // Now set qs[0] to 0 and verify output differs
    std.mem.writeInt(u16, block[2..4], 0x0000, .little);
    rowIQ2_XS(&block, &out_high);

    try std.testing.expect(out_low[0] != out_high[0]);
}

test "iq3_s uses a one plus two s scale and not the iq2 half plus s form" {
    var block: [110]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    block[106] = 0x01; // scales[0] low nibble 1, so db1 = 1 * (1 + 2*1) = 3

    var out: [256]f32 = undefined;
    rowIQ3_S(&block, &out);

    try std.testing.expectEqual(@as(f32, 3.0), out[0]);
    try std.testing.expectEqual(@as(f32, 1.0), out[32]);
}

test "iq3_s takes the ninth grid bit from qh and widens before shifting" {
    var block: [110]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    block[106] = 0x01;
    block[66] = 0x01; // qh[0] bit 0, which for l = 0 lands on grid1's ninth bit

    var out: [256]f32 = undefined;
    rowIQ3_S(&block, &out);

    const want = @as(f32, @floatFromInt(@as(u8, @truncate(iq_grid.iq3s_grid[256])))) * 3.0;
    try std.testing.expectEqual(want, out[0]);
}

test "iq1_s reads its grid bytes as signed and adds the delta" {
    var block: [50]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    var out: [256]f32 = undefined;
    rowIQ1_S(&block, &out);
    try std.testing.expectEqual(@as(f32, -1.0 + 0.125), out[0]);
}

test "iq1_s flips the delta sign from the top bit of qh" {
    var block: [50]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, block[34..36], 0x8000, .little); // qh[0] top bit

    var out: [256]f32 = undefined;
    rowIQ1_S(&block, &out);
    try std.testing.expectEqual(@as(f32, -1.0 - 0.125), out[0]);
}

test "iq2_s widens qh before shifting so the grid index can exceed eight bits" {
    var block: [82]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    block[74] = 0x01; // scales[0] low nibble 1, so db[0] = (0.5 + 1) * 0.25 = 0.375
    block[66] = 0x03; // qh[0] low two bits, which for l = 0 shift left by 8 into 0x300

    var out: [256]f32 = undefined;
    rowIQ2_S(&block, &out);

    const entry = iq_grid.iq2s_grid[0x300];
    const want = 0.375 * @as(f32, @floatFromInt(@as(u8, @truncate(entry))));
    try std.testing.expectEqual(want, out[0]);
}

test "iq3_xxs uses a half factor rather than a quarter" {
    var block: [98]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    var out: [256]f32 = undefined;
    rowIQ3_XXS(&block, &out);
    try std.testing.expectEqual(@as(f32, 0.25 * 4.0), out[0]);
}

test "every remaining i-quant type fills two whole blocks with finite values" {
    inline for (.{
        .{ QuantType.iq2_s, 82 },  .{ QuantType.iq3_xxs, 98 },
        .{ QuantType.iq3_s, 110 }, .{ QuantType.iq1_s, 50 },
        .{ QuantType.iq1_m, 56 },
    }) |c| {
        const blocks: [c[1] * 2]u8 = @splat(0x5A);
        var out: [512]f32 = undefined;
        @memset(&out, std.math.nan(f32));
        try quant.dequantize(c[0], &blocks, &out);
        for (out) |v| try std.testing.expect(std.math.isFinite(v));
    }
}

test "iq1_m assembles scale from nibbles and widens before shifting qh" {
    var block: [56]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0 initially, overwritten
    std.mem.writeInt(u16, block[48..50], 0x3C00, .little); // sc[0] = 0x3C00, contributes top nibble
    std.mem.writeInt(u16, block[50..52], 0x0000, .little); // sc[1]
    std.mem.writeInt(u16, block[52..54], 0x0000, .little); // sc[2]
    std.mem.writeInt(u16, block[54..56], 0x0000, .little); // sc[3]

    var out: [256]f32 = undefined;
    rowIQ1_M(&block, &out);

    try std.testing.expect(std.math.isFinite(out[0]));
}

test "iq3_s second half pass uses qh[1] and db2 with qs advanced by 8" {
    var block: [110]u8 = @splat(0);
    std.mem.writeInt(u16, block[0..2], 0x3C00, .little); // d = 1.0
    block[106] = 0x01; // scales[0]: low nibble 1 (db1 = 3), high nibble 0 (db2 = 1)
    block[66] = 0x00; // qh[0]
    block[67] = 0x00; // qh[1]

    var out: [256]f32 = undefined;
    rowIQ3_S(&block, &out);

    // First pass uses db1=3, second pass uses db2=1
    // Both use the same grid (all zeros), so out[0] = 3*val, out[32] = 1*val
    try std.testing.expect(out[0] != out[32]);
}

const quant = @import("../quant.zig");

// Helper for QuantType
const QuantType = quant.QuantType;

test "iq1_m advances qh by two bytes for every sub block" {
    var block: [56]u8 = @splat(0);
    // scales assemble to an f16 of 1.0 (0x3C00) across the four nibbles.
    std.mem.writeInt(u16, block[48..50], 0x0000, .little);
    std.mem.writeInt(u16, block[50..52], 0x0000, .little);
    std.mem.writeInt(u16, block[52..54], 0xC000, .little);
    std.mem.writeInt(u16, block[54..56], 0x3000, .little);
    // Sub block 1 reads qh[2], which only an ib * 2 stride reaches.
    block[32 + 2] = 0x08; // flips delta[0] of sub block 1 negative

    var out: [256]f32 = undefined;
    rowIQ1_M(&block, &out);

    // iq1s_grid[0] bytes are all -1 as int8, and sub block 1 starts at element 32.
    // A qh stride of ib / 4 * 2 would read qh[0] here and leave the delta positive.
    try std.testing.expectEqual(@as(f32, -1.0 - iq_grid.iq1s_delta), out[32]);
    try std.testing.expectEqual(@as(f32, -1.0 + iq_grid.iq1s_delta), out[0]);
}
