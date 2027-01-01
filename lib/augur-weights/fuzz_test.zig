const std = @import("std");
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");

test "no single byte change anywhere in a small file causes a panic" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    _ = try b.build(
        .{
            .{ "meta.a", gguf_value.Value{ .u32 = 42 } },
            .{ "meta.b", gguf_value.Value{ .string = "test" } },
        },
        .{
            .{ "t0", [_]u64{2}, quant.QuantType.f32 },
            .{ "t1", [_]u64{4}, quant.QuantType.f16 },
        },
    );

    // A real allocator, so a flipped byte is carried through the WHOLE parse. The failing
    // allocator would stop every attempt at the first allocation and prove almost nothing.
    var parsed: usize = 0;
    for (0..b.buf.items.len) |offset| {
        const original = b.buf.items[offset];
        b.buf.items[offset] ^= 0xFF;

        if (gguf.File.parse(std.testing.allocator, b.buf.items)) |file| {
            var owned = file;
            // Touch every tensor, because a corrupt offset only bites on access.
            for (0..owned.tensorCount()) |i| {
                const t = owned.tensorAt(i) catch continue;
                std.mem.doNotOptimizeAway(t.data.len);
            }
            owned.deinit();
            parsed += 1;
        } else |_| {}

        b.buf.items[offset] = original;
    }

    // Flipping a byte of tensor payload or of a metadata value leaves a valid file, so the
    // sweep must reach real parses. A zero here would mean the sweep proved nothing.
    try std.testing.expect(parsed > 0);
}

const gguf_value = @import("gguf/Value.zig");

test "no truncation of a valid file causes a panic" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    _ = try b.build(
        .{.{ "k", gguf_value.Value{ .u32 = 1 } }},
        .{.{ "t", [_]u64{2}, quant.QuantType.f32 }},
    );

    var parsed: usize = 0;
    for (0..b.buf.items.len + 1) |len| {
        const prefix = b.buf.items[0..@min(len, b.buf.items.len)];
        if (gguf.File.parse(std.testing.allocator, prefix)) |file| {
            var owned = file;
            owned.deinit();
            parsed += 1;
        } else |_| {}
    }

    // Only the full length should parse, and it must.
    try std.testing.expectEqual(@as(usize, 1), parsed);
}

test "a declared tensor count of maxInt allocates nothing" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    _ = try b.build(.{}, .{});

    b.u64At(8, std.math.maxInt(u64));

    if (gguf.File.parse(std.testing.failing_allocator, b.buf.items)) |_| {} else |err| {
        try std.testing.expectEqual(quant.Error.Malformed, err);
    }
}

test "a declared key count of maxInt allocates nothing" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    _ = try b.build(.{}, .{});

    b.u64At(16, std.math.maxInt(u64));

    if (gguf.File.parse(std.testing.failing_allocator, b.buf.items)) |_| {} else |err| {
        try std.testing.expectEqual(quant.Error.Malformed, err);
    }
}

test "a string length of maxInt inside a key allocates nothing" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    _ = try b.build(
        .{.{ "k", gguf_value.Value{ .u32 = 1 } }},
        .{},
    );

    b.u64At(24, std.math.maxInt(u64));

    _ = gguf.File.parse(std.testing.failing_allocator, b.buf.items) catch {};
}

test "a huge alignment value does not overflow rounding" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    _ = try b.build(
        .{.{ "general.alignment", gguf_value.Value{ .u64 = 1 << 31 } }},
        .{},
    );

    _ = gguf.File.parse(std.testing.failing_allocator, b.buf.items) catch {};
}

test "enormous dimensions multiply without wrapping or panic" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();

    _ = try b.build(
        .{},
        .{.{ "t", [_]u64{ 100, 100 }, quant.QuantType.f32 }},
    );

    const dim_offset = b.dim_count_fields.items[0] + 4;
    b.u64At(dim_offset, 0xFFFF_FFFF);
    b.u64At(dim_offset + 8, 0xFFFF_FFFF);

    if (gguf.File.parse(std.testing.allocator, b.buf.items)) |_| {} else |err| {
        try std.testing.expectEqual(quant.Error.Malformed, err);
    }
}

test "records run out when count and size both large but individually bounded" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();

    _ = try b.build(
        .{},
        .{
            .{ "t0", [_]u64{1}, quant.QuantType.f32 },
            .{ "t1", [_]u64{1}, quant.QuantType.f32 },
        },
    );

    const limit = b.buf.items.len / 8;
    b.u64At(8, limit - 1);
    b.u64At(16, limit - 1);

    _ = gguf.File.parse(std.testing.allocator, b.buf.items) catch {};
}

// Blocks cut from the real GLM-5.3 checkpoint, see testdata/README.md for the offsets. The
// expected values below come from gguf-py 9967 and numpy 2.5.2, not from this code.
const real_q8_0 = [_]u8{
    0x2c, 0x06, 0xec, 0x13, 0x30, 0xce, 0xfc, 0xc1, 0xe8, 0xe8, 0x13, 0x0d, 0x04, 0x07, 0x2b, 0x03,
    0x1c, 0x36, 0xff, 0xfa, 0x2b, 0xb9, 0xdc, 0x93, 0x7f, 0xc5, 0xac, 0xe4, 0x3b, 0x23, 0x45, 0xa7,
    0xed, 0xf9,
};

const real_iq3_s = [_]u8{
    0xa8, 0x08, 0x39, 0x70, 0x72, 0xdc, 0x69, 0xb4, 0xdc, 0x67, 0x10, 0xe6, 0x6c, 0x45, 0x07, 0x85,
    0x28, 0xd1, 0xa4, 0xdd, 0x9d, 0x4a, 0x85, 0xf2, 0xca, 0xe9, 0x69, 0x1e, 0xa4, 0x76, 0x68, 0x84,
    0x7f, 0x10, 0x8f, 0x9d, 0xb1, 0xa0, 0x1c, 0x90, 0xd8, 0x6f, 0x06, 0xd1, 0x9f, 0x28, 0x4d, 0x22,
    0x39, 0x29, 0xe0, 0x9c, 0xe6, 0x3c, 0xde, 0xd3, 0x1b, 0x30, 0xca, 0x0f, 0xb1, 0x84, 0x7d, 0xf3,
    0x88, 0x62, 0x83, 0x4d, 0xc3, 0x27, 0x25, 0x59, 0x01, 0x80, 0xfe, 0x5e, 0x4b, 0x09, 0x48, 0x7c,
    0xe6, 0xc2, 0xe8, 0xbf, 0x45, 0xe8, 0xa5, 0xa1, 0x04, 0xe5, 0x2b, 0x5c, 0x2e, 0x43, 0x65, 0x72,
    0xe1, 0x4d, 0x39, 0xc9, 0x2d, 0xfb, 0x13, 0x9c, 0xc2, 0x19, 0xdf, 0xb8, 0xaa, 0xcc,
};

const real_iq4_xs = [_]u8{
    0xcc, 0x80, 0xc0, 0x03, 0x94, 0xb5, 0x08, 0x03, 0xad, 0x23, 0xa6, 0x97, 0x46, 0xb4, 0x9d, 0x6f,
    0x59, 0x1a, 0xa6, 0xab, 0x2b, 0x9f, 0x9c, 0x1b, 0x2d, 0x54, 0x74, 0xf0, 0x4b, 0x79, 0xc8, 0xb9,
    0xe4, 0x26, 0xc0, 0xab, 0x39, 0x16, 0xb9, 0xab, 0x63, 0xb2, 0xe6, 0x97, 0x04, 0x87, 0xe5, 0xb6,
    0x3d, 0xb1, 0x93, 0x78, 0xf6, 0xce, 0xea, 0x47, 0xac, 0x8a, 0x7d, 0xb9, 0x40, 0x49, 0x9e, 0xc5,
    0x84, 0x77, 0xa2, 0x7b, 0xae, 0x55, 0xa5, 0xa9, 0x53, 0xbb, 0x62, 0xa4, 0xcd, 0x6b, 0x58, 0xa0,
    0x44, 0xe6, 0x67, 0xb7, 0xf1, 0x5a, 0xd5, 0x49, 0x58, 0x65, 0x65, 0x38, 0xd0, 0x88, 0x36, 0x96,
    0x34, 0x4b, 0xab, 0xbb, 0x98, 0x9c, 0x59, 0xdd, 0x36, 0xb4, 0x8e, 0x38, 0x3a, 0x9a, 0xd8, 0x78,
    0x73, 0xac, 0x27, 0x04, 0xad, 0x49, 0x85, 0xc4, 0x36, 0x41, 0xe9, 0xf9, 0xc4, 0x20, 0xb2, 0x9c,
    0xae, 0x64, 0xe5, 0x98, 0xeb, 0xac, 0xdb, 0x5c,
};

const real_q6_k = [_]u8{
    0x08, 0xed, 0x90, 0x90, 0x7d, 0x09, 0x23, 0x29, 0xae, 0xa2, 0xcf, 0x99, 0xa4, 0xd8, 0xd1, 0xe5,
    0x73, 0xb4, 0xad, 0x13, 0x9c, 0xa1, 0x7c, 0xf8, 0x30, 0xba, 0x73, 0xab, 0x9f, 0x45, 0x7b, 0x01,
    0xeb, 0xe5, 0xbb, 0x05, 0x1e, 0xf6, 0x99, 0x50, 0x3b, 0x18, 0xe0, 0x9f, 0xfb, 0xe9, 0x32, 0x61,
    0xc0, 0xd5, 0x6b, 0x87, 0xe7, 0xdb, 0x74, 0x03, 0x5c, 0x7e, 0xd2, 0x3d, 0xcc, 0xaa, 0x07, 0x51,
    0x00, 0x01, 0xba, 0xaf, 0x0b, 0x1c, 0x4a, 0x60, 0x1c, 0xbc, 0x73, 0x66, 0xab, 0xda, 0x20, 0x5f,
    0xe2, 0x1e, 0xbe, 0xf0, 0x07, 0x7e, 0x15, 0xec, 0x8b, 0xca, 0x71, 0x14, 0x9e, 0xa1, 0x78, 0xe9,
    0x35, 0x2e, 0xfb, 0x96, 0x22, 0x93, 0x37, 0xa4, 0x88, 0x0f, 0xc6, 0x2e, 0xb9, 0x3d, 0xf1, 0xb2,
    0xe2, 0x9b, 0x8d, 0x13, 0xf8, 0x05, 0x6d, 0x22, 0x65, 0x57, 0x34, 0x11, 0x1a, 0x54, 0x41, 0xae,
    0x4b, 0x5b, 0xa8, 0xa9, 0x25, 0x68, 0x69, 0x9a, 0xb8, 0x96, 0x60, 0xd5, 0x55, 0x15, 0x9a, 0x9a,
    0x4f, 0x99, 0xab, 0x51, 0xb6, 0x7e, 0x56, 0x01, 0xa4, 0xc6, 0x5a, 0x82, 0x26, 0xd7, 0x62, 0x42,
    0x84, 0xba, 0x96, 0x49, 0x7a, 0x26, 0x8d, 0x56, 0x94, 0x1b, 0x39, 0x9a, 0x55, 0x66, 0x52, 0x90,
    0xa5, 0x87, 0x69, 0x1e, 0x37, 0xd9, 0x2e, 0x5e, 0xaf, 0x5a, 0xfa, 0xc5, 0x9a, 0xdc, 0x61, 0xab,
    0x4a, 0xc8, 0x80, 0x31, 0x45, 0xc4, 0x5f, 0x59, 0x5a, 0x3b, 0x73, 0x37, 0x38, 0xa7, 0x5c, 0xd6,
    0x12, 0x01,
};

const real_f32 = [_]u8{
    0x00, 0x00, 0xc0, 0x3f, 0x00, 0x00, 0xa4, 0x3f, 0x00, 0x00, 0xa5, 0x3f, 0x00, 0x00, 0xc6, 0x3f,
};

const Expect = struct {
    name: []const u8,
    first: [4]f32,
    last: f32,
};

const expects = [_]Expect{
    .{ .name = "output_norm.weight", .first = .{ 0x1.8p+0, 0x1.48p+0, 0x1.4ap+0, 0x1.8cp+0 }, .last = 0x1.8cp+0 },
    .{ .name = "token_embd.weight", .first = .{ -0x1.edcp-10, 0x1.d51p-10, 0x1.284p-8, -0x1.3498p-8 }, .last = -0x1.59ap-11 },
    .{ .name = "output.weight", .first = .{ 0x1.db38p-6, 0x1.1f1c8p-5, -0x1.3cdp-5, -0x1.3cdp-6 }, .last = -0x1.c188p-8 },
    .{ .name = "blk.3.ffn_down_exps.weight", .first = .{ 0x1.80e4p-6, -0x1.6a94p-6, -0x1.eaep-8, -0x1.be4p-9 }, .last = -0x1.be4p-7 },
    .{ .name = "blk.3.ffn_gate_exps.weight", .first = .{ 0x1.20bp-8, -0x1.b108p-7, -0x1.f934p-6, -0x1.f934p-6 }, .last = 0x1.05eap-5 },
};

/// One tensor of each quantisation the loader meets, with the real bytes copied over the
/// builder's filler. The returned slice is the builder's own buffer.
fn buildAllTypes(b: *gguf.Builder) ![]u8 {
    _ = try b.build(
        .{.{ "general.architecture", gguf_value.Value{ .string = "glm5next" } }},
        .{
            .{ "output_norm.weight", [_]u64{4}, quant.QuantType.f32 },
            .{ "token_embd.weight", [_]u64{32}, quant.QuantType.q8_0 },
            .{ "output.weight", [_]u64{256}, quant.QuantType.q6_k },
            .{ "blk.3.ffn_down_exps.weight", [_]u64{256}, quant.QuantType.iq4_xs },
            .{ "blk.3.ffn_gate_exps.weight", [_]u64{256}, quant.QuantType.iq3_s },
        },
    );
    const sources = [_][]const u8{ &real_f32, &real_q8_0, &real_q6_k, &real_iq4_xs, &real_iq3_s };

    var file = try gguf.File.parse(std.testing.allocator, b.buf.items);
    defer file.deinit();
    for (sources, 0..) |src, i| {
        const t = try file.tensorAt(i);
        try std.testing.expectEqual(src.len, t.data.len);
        const at = @intFromPtr(t.data.ptr) - @intFromPtr(b.buf.items.ptr);
        @memcpy(b.buf.items[at..][0..src.len], src);
    }
    return b.buf.items;
}

/// Parses `bytes` and dequantizes every tensor small enough for `out`. Any error is fine,
/// a panic or an out of bounds read is not.
fn parseAndDecode(bytes: []const u8, out: []f32) bool {
    var file = gguf.File.parse(std.testing.allocator, bytes) catch return false;
    defer file.deinit();
    for (0..file.tensorCount()) |i| {
        const t = file.tensorAt(i) catch continue;
        const n = t.elementCount() catch continue;
        if (n > out.len) continue;
        quant.dequantize(t.quant, t.data, out[0..@intCast(n)]) catch continue;
        for (out[0..@intCast(n)]) |v| std.mem.doNotOptimizeAway(v);
    }
    return true;
}

test "real blocks inside a container dequantize to the reference values" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try buildAllTypes(&b);

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var out: [256]f32 = undefined;
    for (expects) |want| {
        const t = try file.tensorByName(want.name);
        const n: usize = @intCast(try t.elementCount());
        try quant.dequantize(t.quant, t.data, out[0..n]);
        try std.testing.expectEqualSlices(f32, &want.first, out[0..4]);
        try std.testing.expectEqual(want.last, out[n - 1]);
    }
}

test "a file holding every quantisation survives truncation at every offset" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try buildAllTypes(&b);

    var out: [256]f32 = undefined;
    var parsed: usize = 0;
    for (0..bytes.len + 1) |len| {
        if (parseAndDecode(bytes[0..len], &out)) parsed += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), parsed);
}

test "flipping any header byte of a file holding every quantisation never panics" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try buildAllTypes(&b);

    var probe = try gguf.File.parse(std.testing.allocator, bytes);
    const header_end: usize = @intCast(probe.data_offset);
    probe.deinit();

    var out: [256]f32 = undefined;
    var parsed: usize = 0;
    for ([_]u8{ 0xFF, 0x01 }) |mask| {
        for (0..header_end) |offset| {
            b.buf.items[offset] ^= mask;
            if (parseAndDecode(b.buf.items, &out)) parsed += 1;
            b.buf.items[offset] ^= mask;
        }
    }
    // Most flips land in names, padding or unread values, so the sweep must reach parses.
    try std.testing.expect(parsed > 0);
    try std.testing.expect(parsed < 2 * header_end);
}

test "a tensor retyped to any ggml id never reads past its data" {
    var b = gguf.Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try buildAllTypes(&b);

    const original = [_]u32{
        @backingInt(quant.QuantType.f32),
        @backingInt(quant.QuantType.q8_0),
        @backingInt(quant.QuantType.q6_k),
        @backingInt(quant.QuantType.iq4_xs),
        @backingInt(quant.QuantType.iq3_s),
    };

    var out: [256]f32 = undefined;
    var accepted: usize = 0;
    var rejected: usize = 0;
    for (original, 0..) |own, index| {
        for (0..40) |raw| {
            b.patchTensorType(index, @intCast(raw));
            if (raw != own) {
                if (parseAndDecode(bytes, &out)) accepted += 1 else rejected += 1;
            }
            b.patchTensorType(index, own);
        }
    }
    try std.testing.expect(accepted > 0);
    try std.testing.expect(rejected > 0);
}
