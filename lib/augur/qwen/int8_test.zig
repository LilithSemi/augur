const std = @import("std");
const int8 = @import("int8.zig");

const F8 = int8.F8;

fn bf16Bits(x: f32) u16 {
    const b: u32 = @bitCast(x);
    return @intCast((b +% 0x7fff +% ((b >> 16) & 1)) >> 16);
}

fn bf16Value(x: f32) f32 {
    return @bitCast(@as(u32, bf16Bits(x)) << 16);
}

/// Normal values, and one in 1024 is eight times as large.
fn fill(random: std.Random, out: []f32, scale: f32) void {
    for (out) |*v| {
        const big: f32 = if (random.uintLessThan(u32, 1024) == 0) 8 else 1;
        v.* = bf16Value(random.floatNorm(f32) * scale * big);
    }
}

fn bytesOf(gpa: std.mem.Allocator, values: []const f32) ![]u8 {
    const out = try gpa.alloc(u8, values.len * 2);
    for (values, 0..) |v, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], bf16Bits(v), .little);
    return out;
}

/// Eight rows, packed, with the values they came from.
const Tile = struct {
    values: [8][]f32,
    bytes: [8][]u8,
    packed_tile: []u8,

    fn make(gpa: std.mem.Allocator, random: std.Random, seg: usize, seg_pad: usize, segs: usize, valid: usize) !Tile {
        var t: Tile = undefined;
        var rows: int8.Rows = @splat(null);
        for (0..8) |r| {
            t.values[r] = try gpa.alloc(f32, segs * seg);
            fill(random, t.values[r], 0.02);
            if (r >= valid) @memset(t.values[r], 0);
            t.bytes[r] = try bytesOf(gpa, t.values[r]);
            if (r < valid) rows[r] = t.bytes[r];
        }
        t.packed_tile = try gpa.alloc(u8, int8.tileBytes(segs * seg_pad / int8.block));
        try int8.packTile(t.packed_tile, rows, seg, seg_pad, segs);
        return t;
    }

    fn deinit(self: Tile, gpa: std.mem.Allocator) void {
        for (0..8) |r| {
            gpa.free(self.values[r]);
            gpa.free(self.bytes[r]);
        }
        gpa.free(self.packed_tile);
    }
};

const Store = int8.ActStore(512);

/// Activation rows with `len` values each, laid out like the packed rows.
fn makeActs(store: *Store, random: std.Random, n: usize, seg: usize, seg_pad: usize, segs: usize, raw: *[int8.max_rows][512]f32) int8.Acts {
    const a = store.acts(segs * seg_pad);
    for (0..n) |m| {
        fill(random, raw[m][0 .. segs * seg], 1.0);
        for (0..segs) |s| {
            int8.quantizeBlocks(a, m, s * seg_pad / int8.block, raw[m][s * seg ..][0..seg]);
            const used = (seg + int8.block - 1) / int8.block;
            int8.zeroBlocks(a, m, s * seg_pad / int8.block + used, seg_pad / int8.block - used);
        }
    }
    return a;
}

fn code(byte: u8) i32 {
    return @as(i8, @bitCast(if (int8.biased) byte ^ 0x80 else byte));
}

/// The same sums as `tileDot`, one value at a time.
fn reference(planes: u2, tile: []const u8, a: int8.Acts, m: usize) [8]f32 {
    var out: [8]f32 = @splat(0);
    for (0..a.blocks()) |b| {
        const rec = tile[b * int8.record ..][0..int8.record];
        for (0..planes) |plane| {
            const codes = if (plane == 0) a.hi else a.lo;
            for (0..8) |r| {
                var sum: i32 = 0;
                for (0..int8.block) |i| {
                    const w = code(rec[(i / 4 * 8 + r) * 4 + i % 4]);
                    sum += w * codes[m * a.kp + b * int8.block + i];
                }
                const d: f32 = @as(f16, @bitCast(std.mem.readInt(u16, rec[int8.block * 8 + r * 2 ..][0..2], .little)));
                var s = d * a.scale[m * a.blocks() + b];
                if (plane == 1) s *= 1.0 / 254.0;
                out[r] = @mulAdd(f32, @floatFromInt(sum), s, out[r]);
            }
        }
    }
    return out;
}

test "the dot instruction and the plain vectors give the same sums" {
    var prng = std.Random.DefaultPrng.init(1);
    const random = prng.random();
    for (0..200) |_| {
        var w: [32]u8 = undefined;
        random.bytes(&w);
        const x = random.int(i32);
        var acc: [8]i32 = undefined;
        for (&acc) |*v| v.* = random.int(i16);
        const got = int8.dot4x8(acc, w, x);
        const want = int8.dotPlain(int8.biased, acc, w, x);
        try std.testing.expectEqual(@as([8]i32, want), @as([8]i32, got));
        // A hand count of one lane.
        const xs: [4]i8 = @bitCast(x);
        var sum: i32 = acc[5];
        for (0..4) |j| {
            const wv: i32 = if (int8.biased) w[20 + j] else @as(i8, @bitCast(w[20 + j]));
            sum += wv * @as(i32, xs[j]);
        }
        try std.testing.expectEqual(sum, got[5]);
    }
}

test "tileDot gives the bits of the one value at a time reference" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(2);
    const random = prng.random();
    var store: Store = .{};
    var raw: [int8.max_rows][512]f32 = undefined;
    // 40 values in a segment of 64 and a segment of 32 that is full: neither fits the vector.
    for ([_][3]usize{ .{ 40, 64, 3 }, .{ 64, 64, 1 }, .{ 100, 128, 2 } }) |shape| {
        var tile = try Tile.make(gpa, random, shape[0], shape[1], shape[2], 8);
        defer tile.deinit(gpa);
        const a = makeActs(&store, random, int8.max_rows, shape[0], shape[1], shape[2], &raw);
        inline for (.{ 1, 2 }) |planes| {
            for ([_]usize{ 1, 2, 3, 4, 5, 7, 8, 31, 32 }) |n| {
                var out: [int8.max_rows]F8 = undefined;
                int8.tileDot(planes, tile.packed_tile, a, n, &out);
                for (0..n) |m| try std.testing.expectEqual(reference(planes, tile.packed_tile, a, m), @as([8]f32, out[m]));
            }
        }
    }
}

test "rows together equal rows one at a time" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    var store: Store = .{};
    var raw: [int8.max_rows][512]f32 = undefined;
    var tile = try Tile.make(gpa, random, 70, 128, 2, 8);
    defer tile.deinit(gpa);
    const a = makeActs(&store, random, int8.max_rows, 70, 128, 2, &raw);
    var together: [int8.max_rows]F8 = undefined;
    int8.tileDot(2, tile.packed_tile, a, int8.max_rows, &together);
    for (0..int8.max_rows) |m| {
        var shifted = a;
        shifted.hi = a.hi[m * a.kp ..];
        shifted.lo = a.lo[m * a.kp ..];
        shifted.scale = a.scale[m * a.blocks() ..];
        shifted.hi_bias = a.hi_bias[m * a.blocks() ..];
        shifted.lo_bias = a.lo_bias[m * a.blocks() ..];
        var single: [int8.max_rows]F8 = undefined;
        int8.tileDot(2, tile.packed_tile, shifted, 1, &single);
        try std.testing.expectEqual(@as([8]f32, together[m]), @as([8]f32, single[0]));
    }
}

const Errors = struct { rms: f64, peak: f64 };

/// Relative error of the products with the exact ones in f64: the root mean square of the
/// differences over the root mean square of the products, and the largest difference over the
/// largest product.
fn measure(gpa: std.mem.Allocator, comptime planes: u2, seg: usize, seg_pad: usize, segs: usize, seed: u64) !Errors {
    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();
    var store: Store = .{};
    var raw: [int8.max_rows][512]f32 = undefined;
    const n = 16;
    var diff: f64 = 0;
    var sum: f64 = 0;
    var worst: f64 = 0;
    var top: f64 = 0;
    for (0..12) |_| {
        var tile = try Tile.make(gpa, random, seg, seg_pad, segs, 8);
        defer tile.deinit(gpa);
        const a = makeActs(&store, random, n, seg, seg_pad, segs, &raw);
        var out: [int8.max_rows]F8 = undefined;
        int8.tileDot(planes, tile.packed_tile, a, n, &out);
        for (0..n) |m| for (0..8) |r| {
            var exact: f64 = 0;
            for (tile.values[r], raw[m][0 .. segs * seg]) |w, x| exact += @as(f64, w) * x;
            const d = @as(f64, @as([8]f32, out[m])[r]) - exact;
            diff += d * d;
            sum += exact * exact;
            worst = @max(worst, @abs(d));
            top = @max(top, @abs(exact));
        };
    }
    return .{ .rms = @sqrt(diff / sum), .peak = worst / top };
}

test "products stay near the exact ones on data with a few large values" {
    const gpa = std.testing.allocator;
    // 480 values like the rank of the real matrices, and 400 that end in padding.
    const two = try measure(gpa, 2, 480, 512, 1, 10);
    const one = try measure(gpa, 1, 480, 512, 1, 10);
    const padded = try measure(gpa, 2, 100, 128, 4, 11);
    std.debug.print("int8 error, two planes: rms {d:.3} % peak {d:.3} %, one plane: rms {d:.3} % peak {d:.3} %, padded: rms {d:.3} %\n", .{
        two.rms * 100, two.peak * 100, one.rms * 100, one.peak * 100, padded.rms * 100,
    });
    try std.testing.expect(two.rms < 0.0075 and two.peak < 0.008);
    try std.testing.expect(padded.rms < 0.0075);
    try std.testing.expect(one.rms < 0.011);
    // The second plane is what makes the difference.
    try std.testing.expect(two.rms < one.rms * 0.85);
}

test "a wrong scale or a wrong offset gives wrong products" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(4);
    const random = prng.random();
    var store: Store = .{};
    var raw: [int8.max_rows][512]f32 = undefined;
    var tile = try Tile.make(gpa, random, 128, 128, 1, 8);
    defer tile.deinit(gpa);
    const a = makeActs(&store, random, 2, 128, 128, 1, &raw);
    var good: [int8.max_rows]F8 = undefined;
    int8.tileDot(2, tile.packed_tile, a, 2, &good);

    // Row 3 of block 1 gets a scale that is twice as large.
    const bad = try gpa.dupe(u8, tile.packed_tile);
    defer gpa.free(bad);
    const at = int8.record + int8.block * 8 + 3 * 2;
    std.mem.writeInt(u16, bad[at..][0..2], std.mem.readInt(u16, bad[at..][0..2], .little) + 0x400, .little);
    var scaled: [int8.max_rows]F8 = undefined;
    int8.tileDot(2, bad, a, 2, &scaled);
    try std.testing.expect(@abs(@as([8]f32, scaled[0])[3] - @as([8]f32, good[0])[3]) > 0.05 * @abs(@as([8]f32, good[0])[3]));
    try std.testing.expectEqual(@as([8]f32, good[0])[2], @as([8]f32, scaled[0])[2]);

    // Every code moves by 128, which is what a missing or doubled offset does.
    const moved = try gpa.dupe(u8, tile.packed_tile);
    defer gpa.free(moved);
    for (0..2) |b| for (moved[b * int8.record ..][0 .. int8.block * 8]) |*c| {
        c.* ^= 0x80;
    };
    var shifted: [int8.max_rows]F8 = undefined;
    int8.tileDot(2, moved, a, 2, &shifted);
    for (0..8) |r| try std.testing.expect(@abs(@as([8]f32, shifted[1])[r] - @as([8]f32, good[1])[r]) > 0.1 * @abs(@as([8]f32, good[1])[r]));
}

test "packed codes sit within half a step of the value, and padding is zero" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(5);
    const random = prng.random();
    var tile = try Tile.make(gpa, random, 40, 64, 2, 5);
    defer tile.deinit(gpa);
    for (0..8) |r| for (0..2) |s| for (0..64) |j| {
        const k = s * 64 + j;
        const rec = tile.packed_tile[k / int8.block * int8.record ..][0..int8.record];
        const d: f32 = @as(f16, @bitCast(std.mem.readInt(u16, rec[int8.block * 8 + r * 2 ..][0..2], .little)));
        const got = @as(f32, @floatFromInt(code(rec[(k % int8.block / 4 * 8 + r) * 4 + k % 4]))) * d;
        const want: f32 = if (j < 40 and r < 5) tile.values[r][s * 40 + j] else 0;
        try std.testing.expect(@abs(got - want) <= 0.5 * d * 1.001);
    };
}

test "packing refuses values that cannot be coded" {
    var bytes: [int8.block * 2]u8 = @splat(0);
    std.mem.writeInt(u16, bytes[10..][0..2], 0x7f80, .little);
    var rows: int8.Rows = @splat(null);
    rows[0] = &bytes;
    var dst: [int8.record]u8 = undefined;
    try std.testing.expectError(error.NonFinite, int8.packTile(&dst, rows, int8.block, int8.block, 1));
    std.mem.writeInt(u16, bytes[10..][0..2], 0x7f00, .little);
    try std.testing.expectError(error.OutOfRange, int8.packTile(&dst, rows, int8.block, int8.block, 1));
    try std.testing.expectError(error.Malformed, int8.packTile(dst[1..], rows, int8.block, int8.block, 1));
}

test "activation planes rebuild a value to a fine step" {
    var store: Store = .{};
    const a = store.acts(64);
    var x: [40]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 1.7) * 3.0;
    int8.quantizeBlocks(a, 0, 0, &x);
    for (x, 0..) |v, i| {
        const s = a.scale[i / int8.block];
        const back = s * @as(f32, @floatFromInt(a.hi[i])) + s / 254.0 * @as(f32, @floatFromInt(a.lo[i]));
        try std.testing.expect(@abs(back - v) <= s / 508.0 * 1.01);
    }
    // The tail of the second block is zero.
    for (a.hi[40..64]) |c| try std.testing.expectEqual(@as(i8, 0), c);
}

test "one plane quantising gives the coarse codes and leaves the fine ones alone" {
    var both: Store = .{};
    var one: Store = .{};
    const a = both.acts(64);
    const b = one.acts(64);
    var x: [40]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 1.3) * 5.0;
    int8.quantizeBlocks(a, 0, 0, &x);
    @memset(b.lo, 77);
    int8.quantizeBlocksN(1, b, 0, 0, &x);
    try std.testing.expectEqualSlices(i8, a.hi[0..64], b.hi[0..64]);
    try std.testing.expectEqualSlices(f32, a.scale[0..2], b.scale[0..2]);
    try std.testing.expectEqualSlices(i32, a.hi_bias[0..2], b.hi_bias[0..2]);
    for (b.lo[0..64]) |c| try std.testing.expectEqual(@as(i8, 77), c);
    // A block of zeros takes the same path.
    var zeros: [32]f32 = @splat(0);
    int8.quantizeBlocksN(1, b, 0, 0, &zeros);
    for (b.hi[0..32]) |c| try std.testing.expectEqual(@as(i8, 0), c);
}
