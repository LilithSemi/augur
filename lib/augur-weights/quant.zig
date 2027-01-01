const std = @import("std");

pub const float = @import("quant/float.zig");
pub const int = @import("quant/int.zig");
pub const legacy = @import("quant/legacy.zig");
pub const k = @import("quant/k.zig");
pub const iq_grid = @import("quant/iq_grid.zig");
pub const iq = @import("quant/iq.zig");
pub const ternary = @import("quant/ternary.zig");
pub const fp4 = @import("quant/fp4.zig");

pub const Error = error{
    NotAContainer,
    UnsupportedVersion,
    Malformed,
    UnsupportedQuant,
    MissingShard,
    ShardMismatch,
    TensorNotFound,
    /// An overlay lists a tensor the base does not have. `Store.fault` names it.
    OverlayUnknownTensor,
    /// An overlay tensor differs from the base in dtype or shape. `Store.fault` names it.
    OverlayMismatch,
    BufferTooSmall,
    ComputeFailed,
    OutOfMemory,
};

pub const QuantType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,
    nvfp4 = 40,
    q1_0 = 41,
    q2_0 = 42,
    // Formats that safetensors carries and ggml has no identifier for. The range is
    // deliberately far above ggml's so a file value can never land on one.
    f8_e4m3 = 0x1000,
    f8_e5m2 = 0x1001,
    f8_e8m0 = 0x1002,
    /// Two e2m1 values packed into each byte, the low nibble first.
    fp4x2 = 0x1003,
    _,
};

pub const Layout = struct {
    block_elems: u16,
    block_bytes: u16,
};

pub fn layout(quant: QuantType) Layout {
    return switch (quant) {
        .f32 => .{ .block_elems = 1, .block_bytes = 4 },
        .f16 => .{ .block_elems = 1, .block_bytes = 2 },
        .q4_0 => .{ .block_elems = 32, .block_bytes = 18 },
        .q4_1 => .{ .block_elems = 32, .block_bytes = 20 },
        .q5_0 => .{ .block_elems = 32, .block_bytes = 22 },
        .q5_1 => .{ .block_elems = 32, .block_bytes = 24 },
        .q8_0 => .{ .block_elems = 32, .block_bytes = 34 },
        .q8_1 => .{ .block_elems = 32, .block_bytes = 36 },
        .q2_k => .{ .block_elems = 256, .block_bytes = 84 },
        .q3_k => .{ .block_elems = 256, .block_bytes = 110 },
        .q4_k => .{ .block_elems = 256, .block_bytes = 144 },
        .q5_k => .{ .block_elems = 256, .block_bytes = 176 },
        .q6_k => .{ .block_elems = 256, .block_bytes = 210 },
        .q8_k => .{ .block_elems = 256, .block_bytes = 292 },
        .iq2_xxs => .{ .block_elems = 256, .block_bytes = 66 },
        .iq2_xs => .{ .block_elems = 256, .block_bytes = 74 },
        .iq3_xxs => .{ .block_elems = 256, .block_bytes = 98 },
        .iq1_s => .{ .block_elems = 256, .block_bytes = 50 },
        .iq4_nl => .{ .block_elems = 32, .block_bytes = 18 },
        .iq3_s => .{ .block_elems = 256, .block_bytes = 110 },
        .iq2_s => .{ .block_elems = 256, .block_bytes = 82 },
        .iq4_xs => .{ .block_elems = 256, .block_bytes = 136 },
        .i8 => .{ .block_elems = 1, .block_bytes = 1 },
        .i16 => .{ .block_elems = 1, .block_bytes = 2 },
        .i32 => .{ .block_elems = 1, .block_bytes = 4 },
        .i64 => .{ .block_elems = 1, .block_bytes = 8 },
        .f64 => .{ .block_elems = 1, .block_bytes = 8 },
        .iq1_m => .{ .block_elems = 256, .block_bytes = 56 },
        .bf16 => .{ .block_elems = 1, .block_bytes = 2 },
        .tq1_0 => .{ .block_elems = 256, .block_bytes = 54 },
        .tq2_0 => .{ .block_elems = 256, .block_bytes = 66 },
        .mxfp4 => .{ .block_elems = 32, .block_bytes = 17 },
        .nvfp4 => .{ .block_elems = 64, .block_bytes = 36 },
        .q1_0 => .{ .block_elems = 128, .block_bytes = 18 },
        .q2_0 => .{ .block_elems = 64, .block_bytes = 18 },
        .f8_e4m3 => .{ .block_elems = 1, .block_bytes = 1 },
        .f8_e5m2 => .{ .block_elems = 1, .block_bytes = 1 },
        .f8_e8m0 => .{ .block_elems = 1, .block_bytes = 1 },
        .fp4x2 => .{ .block_elems = 2, .block_bytes = 1 },
        _ => .{ .block_elems = 0, .block_bytes = 0 },
    };
}

/// A removed ggml identifier still converts, because the enum is non-exhaustive.
/// The absent layout is what rejects it. Augur private types are also rejected.
pub fn quantTypeFromInt(value: u32) ?QuantType {
    // Reject Augur private identifiers and removed ggml types
    if (value >= 0x1000) return null;
    const quant = std.enums.fromInt(QuantType, value) orelse return null;
    if (layout(quant).block_elems == 0) return null;
    return quant;
}

pub const ScaleLayout = struct {
    inner: u32,
    outer: u32 = 1,
};

pub fn blockCount(quant: QuantType, elem_count: u64) Error!u64 {
    const l = layout(quant);
    if (l.block_elems == 0) {
        return error.UnsupportedQuant;
    }
    return std.math.divExact(u64, elem_count, l.block_elems) catch error.Malformed;
}

pub fn rowBytes(quant: QuantType, elem_count: u64) Error!u64 {
    const bc = try blockCount(quant, elem_count);
    const l = layout(quant);
    return std.math.mul(u64, bc, l.block_bytes) catch error.Malformed;
}

pub fn dequantize(quant: QuantType, blocks: []const u8, out: []f32) Error!void {
    const l = layout(quant);
    if (l.block_elems == 0) return error.UnsupportedQuant;
    const count = std.math.divExact(usize, out.len, l.block_elems) catch
        return error.BufferTooSmall;
    const need = std.math.mul(usize, count, l.block_bytes) catch return error.BufferTooSmall;
    if (blocks.len < need) return error.BufferTooSmall;
    return switch (quant) {
        .f32 => float.rowF32(blocks, out),
        .f16 => float.rowF16(blocks, out),
        .bf16 => float.rowBF16(blocks, out),
        .f64 => float.rowF64(blocks, out),
        .i8 => int.rowInt(i8, blocks, out),
        .i16 => int.rowInt(i16, blocks, out),
        .i32 => int.rowInt(i32, blocks, out),
        .i64 => int.rowInt(i64, blocks, out),
        .q4_0 => legacy.rowQ4_0(blocks, out),
        .q4_1 => legacy.rowQ4_1(blocks, out),
        .q5_0 => legacy.rowQ5_0(blocks, out),
        .q5_1 => legacy.rowQ5_1(blocks, out),
        .q8_0 => legacy.rowQ8_0(blocks, out),
        .q8_1 => legacy.rowQ8_1(blocks, out),
        .q1_0 => legacy.rowQ1_0(blocks, out),
        .q2_0 => legacy.rowQ2_0(blocks, out),
        .q2_k => k.rowQ2_K(blocks, out),
        .q3_k => k.rowQ3_K(blocks, out),
        .q4_k => k.rowQ4_K(blocks, out),
        .q5_k => k.rowQ5_K(blocks, out),
        .q6_k => k.rowQ6_K(blocks, out),
        .q8_k => k.rowQ8_K(blocks, out),
        .iq4_nl => iq.rowIQ4_NL(blocks, out),
        .iq4_xs => iq.rowIQ4_XS(blocks, out),
        .iq2_xxs => iq.rowIQ2_XXS(blocks, out),
        .iq2_xs => iq.rowIQ2_XS(blocks, out),
        .iq2_s => iq.rowIQ2_S(blocks, out),
        .iq3_xxs => iq.rowIQ3_XXS(blocks, out),
        .iq3_s => iq.rowIQ3_S(blocks, out),
        .iq1_s => iq.rowIQ1_S(blocks, out),
        .iq1_m => iq.rowIQ1_M(blocks, out),
        .tq1_0 => ternary.rowTQ1_0(blocks, out),
        .tq2_0 => ternary.rowTQ2_0(blocks, out),
        .mxfp4 => fp4.rowMXFP4(blocks, out),
        .nvfp4 => fp4.rowNVFP4(blocks, out),
        .f8_e4m3 => fp4.rowF8E4M3(blocks, out),
        .f8_e5m2 => fp4.rowF8E5M2(blocks, out),
        .f8_e8m0 => fp4.rowE8M0(blocks, out),
        // fp4x2 only decodes through dequantizeScaled, since a bare nibble has no scale
        .fp4x2 => return error.UnsupportedQuant,
        else => error.UnsupportedQuant,
    };
}

/// Decode a block scaled tensor whose quants and scales live in separate buffers, which is
/// how safetensors stores them.
///
/// row_elems is the logical width of one row, needed because a scale covers a rectangle
/// and the mapping from element to scale depends on the row width.
/// Scales are stored at arbitrary byte offsets, so they are read a byte at a time rather
/// than reinterpreted, which is also correct on a big-endian host.
fn scaleF32(scales: []const u8, index: usize) f32 {
    return @bitCast(std.mem.readInt(u32, scales[index * 4 ..][0..4], .little));
}

pub fn dequantizeScaled(
    value_quant: QuantType,
    blocks: []const u8,
    scale_quant: QuantType,
    scales: []const u8,
    row_elems: usize,
    scale_layout: ScaleLayout,
    out: []f32,
) Error!void {
    // Validate inputs
    if (row_elems == 0) return error.Malformed;
    if (out.len % row_elems != 0) return error.Malformed;

    if (scale_layout.inner == 0 or scale_layout.outer == 0) return error.Malformed;

    const value_layout = layout(value_quant);
    if (value_layout.block_elems == 0) return error.UnsupportedQuant;

    const scale_layout_info = layout(scale_quant);
    if (scale_layout_info.block_elems == 0) return error.UnsupportedQuant;

    // Calculate needed buffer sizes
    const value_blocks_needed = std.math.divExact(usize, out.len, value_layout.block_elems) catch
        return error.BufferTooSmall;
    const value_bytes_needed = std.math.mul(usize, value_blocks_needed, value_layout.block_bytes) catch
        return error.BufferTooSmall;
    if (blocks.len < value_bytes_needed) return error.BufferTooSmall;

    const rows = out.len / row_elems;
    const scale_rows = std.math.divCeil(usize, rows, scale_layout.outer) catch
        return error.Malformed;
    const scale_cols = std.math.divCeil(usize, row_elems, scale_layout.inner) catch
        return error.Malformed;

    const scale_blocks_needed = std.math.mul(usize, scale_rows, scale_cols) catch
        return error.BufferTooSmall;
    const scale_bytes_needed = std.math.mul(usize, scale_blocks_needed, scale_layout_info.block_bytes) catch
        return error.BufferTooSmall;
    if (scales.len < scale_bytes_needed) return error.BufferTooSmall;

    // Decode
    switch (value_quant) {
        .fp4x2 => {
            if (scale_quant != .f8_e8m0 and scale_quant != .f32) return error.UnsupportedQuant;

            for (0..rows) |r| {
                const scale_row = r / scale_layout.outer;
                for (0..row_elems) |c| {
                    const scale_col = c / scale_layout.inner;
                    const scale_idx = scale_row * scale_cols + scale_col;

                    const scale = if (scale_quant == .f8_e8m0)
                        fp4.e8m0ToF32Half(scales[scale_idx])
                    else blk: {
                        break :blk scaleF32(scales, scale_idx);
                    };

                    const elem_idx = r * row_elems + c;
                    const quant_byte_idx = elem_idx / 2;
                    const is_high = (elem_idx % 2) != 0;

                    const byte = blocks[quant_byte_idx];
                    const nibble = if (is_high) (byte >> 4) & 0xF else byte & 0xF;

                    const value = @as(f32, @floatFromInt(fp4.kvalues_fp4[nibble])) * scale;
                    out[elem_idx] = value;
                }
            }
        },
        .f8_e4m3 => {
            if (scale_quant != .f8_e8m0 and scale_quant != .f32) return error.UnsupportedQuant;

            for (0..rows) |r| {
                const scale_row = r / scale_layout.outer;
                for (0..row_elems) |c| {
                    const scale_col = c / scale_layout.inner;
                    const scale_idx = scale_row * scale_cols + scale_col;

                    const scale = if (scale_quant == .f8_e8m0)
                        fp4.e8m0ToF32(scales[scale_idx])
                    else blk: {
                        break :blk scaleF32(scales, scale_idx);
                    };

                    const elem_idx = r * row_elems + c;
                    const value = fp4.e4m3ToF32(blocks[elem_idx]) * scale;
                    out[elem_idx] = value;
                }
            }
        },
        else => return error.UnsupportedQuant,
    }
}

// A new tag with no row in `layout` would otherwise reach a caller as a zero-sized block.
comptime {
    for (@typeInfo(QuantType).@"enum".field_names, @typeInfo(QuantType).@"enum".field_values) |field_name, field_value| {
        const l = layout(@fromBackingInt(@intCast(field_value)));
        if (l.block_elems == 0 or l.block_bytes == 0) {
            @compileError("quantization type " ++ field_name ++ " has no layout");
        }
    }
}

test "every block layout matches the ggml block size" {
    const cases = [_]struct { q: QuantType, elems: u16, bytes: u16 }{
        .{ .q = .f32, .elems = 1, .bytes = 4 },
        .{ .q = .f16, .elems = 1, .bytes = 2 },
        .{ .q = .bf16, .elems = 1, .bytes = 2 },
        .{ .q = .q4_0, .elems = 32, .bytes = 18 },
        .{ .q = .q8_0, .elems = 32, .bytes = 34 },
        .{ .q = .q2_k, .elems = 256, .bytes = 84 },
        .{ .q = .q3_k, .elems = 256, .bytes = 110 },
        .{ .q = .q4_k, .elems = 256, .bytes = 144 },
        .{ .q = .q5_k, .elems = 256, .bytes = 176 },
        .{ .q = .q6_k, .elems = 256, .bytes = 210 },
        .{ .q = .iq3_s, .elems = 256, .bytes = 110 },
        .{ .q = .iq4_xs, .elems = 256, .bytes = 136 },
        .{ .q = .iq1_s, .elems = 256, .bytes = 50 },
        .{ .q = .mxfp4, .elems = 32, .bytes = 17 },
        .{ .q = .nvfp4, .elems = 64, .bytes = 36 },
    };
    for (cases) |c| {
        const l = layout(c.q);
        try std.testing.expectEqual(c.elems, l.block_elems);
        try std.testing.expectEqual(c.bytes, l.block_bytes);
    }
}

test "a removed or unknown type identifier does not become a tag" {
    try std.testing.expectEqual(@as(?QuantType, null), quantTypeFromInt(4));
    try std.testing.expectEqual(@as(?QuantType, null), quantTypeFromInt(33));
    try std.testing.expectEqual(@as(?QuantType, null), quantTypeFromInt(9999));
    try std.testing.expectEqual(QuantType.iq4_xs, quantTypeFromInt(23).?);
}

test "rowBytes rejects an element count that is not whole blocks" {
    try std.testing.expectEqual(@as(u64, 34 * 128), try rowBytes(.q8_0, 4096));
    try std.testing.expectError(error.Malformed, rowBytes(.q8_0, 33));
    try std.testing.expectEqual(@as(u64, 4 * 4096), try rowBytes(.f32, 4096));
}

test "rowBytes reports overflow instead of wrapping" {
    try std.testing.expectError(error.Malformed, rowBytes(.f64, std.math.maxInt(u64)));
}

test "blockCount on a 256-element type" {
    const bc = try blockCount(.q4_k, 256);
    try std.testing.expectEqual(@as(u64, 1), bc);
    const bc2 = try blockCount(.q4_k, 512);
    try std.testing.expectEqual(@as(u64, 2), bc2);
}

test "rowBytes on an unknown type gives error.UnsupportedQuant" {
    const unknown: QuantType = @fromBackingInt(@intCast(999));
    try std.testing.expectError(error.UnsupportedQuant, rowBytes(unknown, 1024));
}

test "dequantize rejects a length pair that is not whole blocks" {
    var out: [3]f32 = undefined;
    const blocks: [12]u8 = @splat(0);
    try std.testing.expectError(error.BufferTooSmall, dequantize(.q8_0, &blocks, &out));
}

test "dequantize rejects a block buffer that is too short for the output" {
    var out: [32]f32 = undefined;
    const blocks: [33]u8 = @splat(0);
    try std.testing.expectError(error.BufferTooSmall, dequantize(.q8_0, &blocks, &out));
}

test "dequantize copies f32 through unchanged" {
    const src = [_]f32{ 1.5, -2.25, 0.0, 1e30 };
    var out: [4]f32 = undefined;
    try dequantize(.f32, std.mem.sliceAsBytes(&src), &out);
    try std.testing.expectEqualSlices(f32, &src, &out);
}

test "dequantize widens every integer type" {
    const src = [_]i16{ -3, 0, 7 };
    var out: [3]f32 = undefined;
    try dequantize(.i16, std.mem.sliceAsBytes(&src), &out);
    try std.testing.expectEqualSlices(f32, &[_]f32{ -3.0, 0.0, 7.0 }, &out);
}

test "dequantize reports an unknown type rather than panicking" {
    var out: [1]f32 = undefined;
    const unknown: QuantType = @fromBackingInt(@intCast(9999));
    try std.testing.expectError(error.UnsupportedQuant, dequantize(unknown, &.{}, &out));
}

test "e8m0ToF32 is exactly twice e8m0ToF32Half" {
    for ([_]u8{ 0, 1, 127, 128, 254 }) |x| {
        const half = fp4.e8m0ToF32Half(x);
        const full = fp4.e8m0ToF32(x);
        try std.testing.expectEqual(2.0 * half, full);
    }
}

test "e4m3ToF32 on known values" {
    try std.testing.expectEqual(@as(f32, 0.0), fp4.e4m3ToF32(0x00));
    try std.testing.expectEqual(@as(f32, 1.0), fp4.e4m3ToF32(0x38));
    try std.testing.expectEqual(@as(f32, 1.875), fp4.e4m3ToF32(0x3F));
    try std.testing.expectEqual(@as(f32, 256.0), fp4.e4m3ToF32(0x78));
    try std.testing.expectEqual(@as(f32, 448.0), fp4.e4m3ToF32(0x7E));
    try std.testing.expect(std.math.isNan(fp4.e4m3ToF32(0x7F)));
    try std.testing.expectEqual(@as(f32, -1.0), fp4.e4m3ToF32(0xB8));

    const denormal = fp4.e4m3ToF32(0x01);
    try std.testing.expect(!std.math.isNan(denormal) and !std.math.isInf(denormal));
}

test "e5m2ToF32 on known values" {
    try std.testing.expectEqual(@as(f32, 1.0), fp4.e5m2ToF32(0x3C));
    try std.testing.expect(std.math.isPositiveInf(fp4.e5m2ToF32(0x7C)));
    try std.testing.expect(std.math.isNan(fp4.e5m2ToF32(0x7D)));
    try std.testing.expectEqual(@as(f32, -1.0), fp4.e5m2ToF32(0xBC));
}

test "dequantizeScaled with fp4x2 over 64 elements with inner scale of 32" {
    var scales = [_]u8{ 128, 129 };
    var quants: [32]u8 = @splat(0);
    quants[0] = 0x21;
    quants[31] = 0xF0;

    var out: [64]f32 = undefined;
    try dequantizeScaled(
        .fp4x2,
        &quants,
        .f8_e8m0,
        &scales,
        64,
        .{ .inner = 32, .outer = 1 },
        &out,
    );

    const scale0 = fp4.e8m0ToF32Half(128);
    const scale1 = fp4.e8m0ToF32Half(129);

    try std.testing.expectEqual(@as(f32, 1.0 * scale0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0 * scale0), out[1]);
    try std.testing.expectEqual(@as(f32, -12.0 * scale1), out[63]);
}

test "dequantizeScaled with f8_e4m3 over 2x256 with 128x128 block scale" {
    var scales = [_]u8{ 128, 128 };
    var quants: [512]u8 = @splat(0x38);

    var out: [512]f32 = undefined;
    try dequantizeScaled(
        .f8_e4m3,
        &quants,
        .f8_e8m0,
        &scales,
        256,
        .{ .inner = 128, .outer = 128 },
        &out,
    );

    const scale0 = fp4.e8m0ToF32(128);
    try std.testing.expectEqual(1.0 * scale0, out[0]);
    try std.testing.expectEqual(1.0 * scale0, out[128]);
}

test "dequantizeScaled rejects invalid parameters" {
    var scales = [_]u8{128};
    var quants: [64]u8 = @splat(0);
    var out: [32]f32 = undefined;

    try std.testing.expectError(error.Malformed, dequantizeScaled(
        .fp4x2,
        &quants,
        .f8_e8m0,
        &scales,
        0,
        .{ .inner = 32, .outer = 1 },
        &out,
    ));

    try std.testing.expectError(error.Malformed, dequantizeScaled(
        .fp4x2,
        &quants,
        .f8_e8m0,
        &scales,
        63,
        .{ .inner = 32, .outer = 1 },
        &out,
    ));

    try std.testing.expectError(error.BufferTooSmall, dequantizeScaled(
        .fp4x2,
        quants[0..1],
        .f8_e8m0,
        &scales,
        32,
        .{ .inner = 32, .outer = 1 },
        &out,
    ));

    try std.testing.expectError(error.BufferTooSmall, dequantizeScaled(
        .fp4x2,
        &quants,
        .f8_e8m0,
        scales[0..0],
        32,
        .{ .inner = 32, .outer = 1 },
        &out,
    ));
}

test "quantTypeFromInt rejects Augur private identifiers" {
    try std.testing.expectEqual(@as(?QuantType, null), quantTypeFromInt(0x1000));
    try std.testing.expectEqual(@as(?QuantType, null), quantTypeFromInt(0x1003));
    try std.testing.expectEqual(@as(?QuantType, null), quantTypeFromInt(0x2000));
}

test "every named quantization type has a dequantizer or is fp4x2" {
    var out: [512]f32 = undefined;
    var blocks: [2048]u8 = undefined;
    inline for (@typeInfo(QuantType).@"enum".field_values) |field_value| {
        const quant: QuantType = @fromBackingInt(@intCast(field_value));
        const l = layout(quant);
        if (l.block_elems > 0) {
            // fp4x2 is the exception: it only decodes through dequantizeScaled
            if (quant != .fp4x2) {
                const byte_count = l.block_bytes * (out.len / l.block_elems);
                if (byte_count <= blocks.len) {
                    try dequantize(quant, blocks[0..byte_count], out[0..512]);
                }
            }
        }
    }
}

test {
    _ = float;
    _ = int;
    _ = legacy;
    _ = k;
    _ = iq_grid;
    _ = iq;
    _ = ternary;
    _ = fp4;
}
