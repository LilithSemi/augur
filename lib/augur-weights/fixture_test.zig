//! Real blocks cut from a published checkpoint, checked against a decoder that shares no
//! code with this one. See testdata/README.md for provenance.

const std = @import("std");
const fixture_blocks = @import("fixture_blocks.zig");
const quant = @import("quant.zig");

const Case = struct {
    name: []const u8,
    quant: quant.QuantType,
    elems: usize,
};

const cases = [_]Case{
    .{ .name = "f32", .quant = .f32, .elems = 64 },
    .{ .name = "q8_0", .quant = .q8_0, .elems = 64 },
    .{ .name = "q3_k", .quant = .q3_k, .elems = 512 },
    .{ .name = "q4_k", .quant = .q4_k, .elems = 512 },
    .{ .name = "q6_k", .quant = .q6_k, .elems = 512 },
    .{ .name = "iq3_s", .quant = .iq3_s, .elems = 512 },
    .{ .name = "iq4_xs", .quant = .iq4_xs, .elems = 512 },
};

/// The oracle writes C99 hexadecimal floats, one per line, so no decimal rounding enters
/// the fixture and the comparison below can be exact.
fn expectedAt(text: []const u8, index: usize) !f32 {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var seen: usize = 0;
    while (lines.next()) |line| : (seen += 1) {
        if (seen != index) continue;
        return @floatCast(try std.fmt.parseFloat(f64, std.mem.trim(u8, line, " \r")));
    }
    return error.MissingExpectation;
}

fn countLines(text: []const u8) usize {
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    var n: usize = 0;
    while (lines.next()) |_| n += 1;
    return n;
}

test "every fixture cut from a real checkpoint dequantizes to the reference values" {
    var got: [512]f32 = undefined;
    inline for (cases) |c| {
        const blocks = &@field(fixture_blocks, c.name);
        const want = @embedFile("testdata/" ++ c.name ++ ".expected");

        try std.testing.expectEqual(c.elems, countLines(want));
        try quant.dequantize(c.quant, blocks, got[0..c.elems]);

        for (0..c.elems) |i| {
            const expected = try expectedAt(want, i);
            if (expected != got[i]) {
                std.debug.print(
                    "{s} element {d}: expected {x} got {x}\n",
                    .{ c.name, i, expected, got[i] },
                );
                return error.FixtureMismatch;
            }
        }
    }
}

test "a fixture holds exactly the bytes its block layout requires" {
    inline for (cases) |c| {
        const blocks = &@field(fixture_blocks, c.name);
        try std.testing.expectEqual(
            @as(u64, blocks.len),
            try quant.rowBytes(c.quant, c.elems),
        );
    }
}

test "planar fp8 blocks from a real safetensors checkpoint match an independent decoder" {
    const blocks = &fixture_blocks.f8_e4m3_planar;
    const scales = &fixture_blocks.f8_e4m3_planar_scale;
    const want = @embedFile("testdata/f8_e4m3_planar.expected");

    // The first 256 columns of row zero of a [512, 4096] tensor, decoded as a 1 by 256
    // rectangle. The scale grid is 128 by 128, so within row zero columns 0 to 127 take
    // scale 0 and columns 128 to 255 take scale 1, which is the same mapping the full
    // tensor gives those elements.
    var got: [256]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 256), countLines(want));
    try quant.dequantizeScaled(
        .f8_e4m3,
        blocks,
        .f8_e8m0,
        scales,
        256,
        .{ .inner = 128, .outer = 128 },
        &got,
    );

    for (0..got.len) |i| {
        const expected = try expectedAt(want, i);
        if (expected != got[i]) {
            std.debug.print("element {d}: expected {x} got {x}\n", .{ i, expected, got[i] });
            return error.FixtureMismatch;
        }
    }
}

test "planar fp4 expert blocks from a real checkpoint match an independent decoder" {
    const blocks = &fixture_blocks.fp4x2_planar;
    const scales = &fixture_blocks.fp4x2_planar_scale;
    const want = @embedFile("testdata/fp4x2_planar.expected");

    // The first 64 logical elements of an expert weight stored as [2048, 2048] bytes,
    // whose logical shape is [2048, 4096] because two e2m1 values pack into each byte.
    // Its scale is [2048, 128], so one scale covers 32 elements, which is the MXFP4 rule.
    var got: [64]f32 = undefined;
    try std.testing.expectEqual(@as(usize, 64), countLines(want));
    try quant.dequantizeScaled(
        .fp4x2,
        blocks,
        .f8_e8m0,
        scales,
        64,
        .{ .inner = 32, .outer = 1 },
        &got,
    );

    for (0..got.len) |i| {
        const expected = try expectedAt(want, i);
        if (expected != got[i]) {
            std.debug.print("element {d}: expected {x} got {x}\n", .{ i, expected, got[i] });
            return error.FixtureMismatch;
        }
    }
}
