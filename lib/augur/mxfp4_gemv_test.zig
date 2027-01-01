const std = @import("std");
const augur_weights = @import("augur-weights");
const mxfp4 = @import("mxfp4_gemv.zig");
const Context = @import("Context.zig").Context;
const ops = @import("ops.zig");
const slices = @import("mxfp4_gemv_slices.zig");
const pool_mod = @import("pool.zig");

const Mxfp4 = augur_weights.Mxfp4;
const Allocator = std.mem.Allocator;
const testing = std.testing;

/// Matrix bytes at chosen offsets of larger buffers. `view` borrows the dims stored here, so
/// the value must stay where it is while the view is used.
const Synth = struct {
    rows: usize,
    cols: usize,
    w_buf: []u8,
    s_buf: []u8,
    w_off: usize,
    s_off: usize,
    w_dims: [2]u64,
    s_dims: [2]u64,

    fn init(a: Allocator, rows: usize, cols: usize, w_off: usize, s_off: usize) !Synth {
        const w_buf = try a.alloc(u8, w_off + rows * cols / 2 + 3);
        errdefer a.free(w_buf);
        const s_buf = try a.alloc(u8, s_off + rows * cols / 32 + 3);
        @memset(w_buf, 0xa5);
        @memset(s_buf, 0xa5);
        return .{
            .rows = rows,
            .cols = cols,
            .w_buf = w_buf,
            .s_buf = s_buf,
            .w_off = w_off,
            .s_off = s_off,
            .w_dims = .{ rows, cols / 2 },
            .s_dims = .{ rows, cols / 32 },
        };
    }

    fn deinit(self: Synth, a: Allocator) void {
        a.free(self.w_buf);
        a.free(self.s_buf);
    }

    fn weights(self: Synth) []u8 {
        return self.w_buf[self.w_off..][0 .. self.rows * self.cols / 2];
    }

    fn scales(self: Synth) []u8 {
        return self.s_buf[self.s_off..][0 .. self.rows * self.cols / 32];
    }

    fn view(self: *const Synth) mxfp4.ExpertView {
        return .{
            .w = .{ .name = "w", .dims = &self.w_dims, .quant = .fp4x2, .data = self.w_buf[self.w_off..] },
            .scale = .{ .name = "s", .dims = &self.s_dims, .quant = .f8_e8m0, .data = self.s_buf[self.s_off..] },
        };
    }
};

const scale_cycle = [_]u8{ 127, 126, 128, 0, 125, 129, 127, 120 };

/// Bytes picked by formula so every nibble pair appears, scales around 2^0 and the edge byte 0.
fn fillHand(s: Synth) void {
    const row_bytes = s.cols / 2;
    const row_scales = s.cols / 32;
    for (0..s.rows) |r| {
        for (0..row_bytes) |i| s.weights()[r * row_bytes + i] = @truncate(r * 53 + i * 29 + 7);
        for (0..row_scales) |b| {
            s.scales()[r * row_scales + b] = if (r == 3) 0 else scale_cycle[(r + b) % scale_cycle.len];
        }
    }
}

fn fillX(x: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = prng.random().float(f32) * 2.0 - 1.0;
}

const Sum = struct { sum: f64, mag: f64 };

/// Dequantises through the weights library into f64 sums, a path the kernel does not share.
fn reference(a: Allocator, w: []const u8, scales: []const u8, rows: usize, cols: usize, x: []const f32, out: []Sum) !void {
    const dense = try a.alloc(f32, rows * cols);
    defer a.free(dense);
    try Mxfp4.dequantRows(w, scales, cols, 0, rows, dense);
    for (out, 0..) |*o, r| {
        o.* = .{ .sum = 0, .mag = 0 };
        for (dense[r * cols ..][0..cols], x) |wv, xv| {
            const p = @as(f64, wv) * @as(f64, xv);
            o.sum += p;
            o.mag += @abs(p);
        }
    }
}

fn expectMatches(got: []const f32, want: []const Sum) !void {
    for (got, want) |g, w| {
        try testing.expect(@abs(@as(f64, g) - w.sum) <= 1e-5 * w.mag);
    }
}

fn runHand(a: Allocator, cols: usize, w_off: usize, s_off: usize) !void {
    const rows = 5;
    var base = try Synth.init(a, rows, cols, 0, 0);
    defer base.deinit(a);
    fillHand(base);
    var moved = try Synth.init(a, rows, cols, w_off, s_off);
    defer moved.deinit(a);
    @memcpy(moved.weights(), base.weights());
    @memcpy(moved.scales(), base.scales());

    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, cols);
    var want: [rows]Sum = undefined;
    try reference(a, base.weights(), base.scales(), rows, cols, x, &want);

    var out: [rows]f32 = undefined;
    var scratch: [1]f32 = undefined;
    try mxfp4.gemv(&.{}, &out, moved.view(), rows, cols, x, &scratch);
    try expectMatches(&out, &want);
}

test "mxfp4 gemv matches an f64 dequant reference on hand chosen bytes" {
    const a = testing.allocator;
    try runHand(a, 64, 0, 0);
    try runHand(a, 96, 0, 0);
}

test "mxfp4 gemv tolerance rejects swapped nibbles" {
    const a = testing.allocator;
    const rows = 5;
    const cols = 96;
    var s = try Synth.init(a, rows, cols, 0, 0);
    defer s.deinit(a);
    fillHand(s);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, 7);

    var out: [rows]f32 = undefined;
    var scratch: [1]f32 = undefined;
    try mxfp4.gemv(&.{}, &out, s.view(), rows, cols, x, &scratch);

    const swapped = try a.dupe(u8, s.weights());
    defer a.free(swapped);
    for (swapped) |*byte| byte.* = byte.* << 4 | byte.* >> 4;
    var bad: [rows]Sum = undefined;
    try reference(a, swapped, s.scales(), rows, cols, x, &bad);

    var rejected: usize = 0;
    for (out, bad) |got, w| {
        if (@abs(@as(f64, got) - w.sum) > 1e-5 * w.mag) rejected += 1;
    }
    try testing.expect(rejected >= 4);
}

test "mxfp4 gemv reads weight and scale data at odd byte offsets" {
    const a = testing.allocator;
    for ([_]usize{ 0, 1, 3, 5 }) |w_off| {
        for ([_]usize{ 0, 1, 3, 5 }) |s_off| try runHand(a, 96, w_off, s_off);
    }
}

test "mxfp4 gemv turns only the row with scale byte 255 into NaN" {
    const a = testing.allocator;
    const rows = 5;
    const cols = 96;
    var s = try Synth.init(a, rows, cols, 1, 3);
    defer s.deinit(a);
    fillHand(s);
    s.scales()[2 * (cols / 32) + 1] = 255;
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, 9);

    var out: [rows]f32 = undefined;
    var scratch: [1]f32 = undefined;
    try mxfp4.gemv(&.{}, &out, s.view(), rows, cols, x, &scratch);
    for (out, 0..) |v, r| try testing.expectEqual(r == 2, std.math.isNan(v));
}

/// Random bytes with scales kept near one so no row overflows or turns NaN.
fn fillRandom(s: Synth, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    rand.bytes(s.weights());
    for (s.scales()) |*b| b.* = 110 + rand.uintLessThan(u8, 30);
}

fn expectBatchEqualsSingle(a: Allocator, rows: usize, cols: usize, width: usize) !void {
    var s = try Synth.init(a, rows, cols, 1, 3);
    defer s.deinit(a);
    fillRandom(s, 0x4f + width);

    const xs = try a.alloc([]f32, width);
    defer a.free(xs);
    const xs_const = try a.alloc([]const f32, width);
    defer a.free(xs_const);
    const want = try a.alloc([]f32, width);
    defer a.free(want);
    const got = try a.alloc([]f32, width);
    defer a.free(got);
    for (0..width) |i| {
        xs[i] = try a.alloc(f32, cols);
        fillX(xs[i], 100 + i);
        xs_const[i] = xs[i];
        want[i] = try a.alloc(f32, rows);
        got[i] = try a.alloc(f32, rows);
    }
    defer for (0..width) |i| {
        a.free(xs[i]);
        a.free(want[i]);
        a.free(got[i]);
    };

    const scratch = try a.alloc(f32, mxfp4.scratchLen(&.{}, cols));
    defer a.free(scratch);
    for (want, xs) |w, x| try mxfp4.gemv(&.{}, w, s.view(), rows, cols, x, scratch);
    try mxfp4.gemvBatch(&.{}, got, s.view(), rows, cols, xs_const, scratch);
    for (want, got) |w, g| try testing.expectEqualSlices(f32, w, g);
}

test "mxfp4 gemv batch of one, two and three equals the single path bit for bit" {
    const a = testing.allocator;
    for ([_]usize{ 1, 2, 3 }) |width| {
        try expectBatchEqualsSingle(a, 37, 96, width);
        try expectBatchEqualsSingle(a, 64, 768, width);
    }
}

test "mxfp4 gemv parallel equals serial and a one row scratch still agrees" {
    const a = testing.allocator;
    const rows = 512;
    const cols = 1536;
    var s = try Synth.init(a, rows, cols, 1, 3);
    defer s.deinit(a);
    fillRandom(s, 0xe5);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, 11);

    const serial = try a.alloc(f32, rows);
    defer a.free(serial);
    var none: [1]f32 = undefined;
    try mxfp4.gemv(&.{}, serial, s.view(), rows, cols, x, &none);

    const p = try pool_mod.Pool.init(a, 5);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    const wide = try a.alloc(f32, mxfp4.scratchLen(&exec, cols));
    defer a.free(wide);
    const one = try a.alloc(f32, cols);
    defer a.free(one);
    try testing.expect(exec.workers() > 1);
    try testing.expectEqual(exec.workers(), mxfp4.waysFor(&exec, rows, cols, wide.len));
    try testing.expectEqual(@as(usize, 1), mxfp4.waysFor(&exec, rows, cols, one.len));

    const out = try a.alloc(f32, rows);
    defer a.free(out);
    for (0..8) |_| {
        @memset(out, 0);
        try mxfp4.gemv(&exec, out, s.view(), rows, cols, x, wide);
        try testing.expectEqualSlices(f32, serial, out);
    }
    @memset(out, 0);
    try mxfp4.gemv(&exec, out, s.view(), rows, cols, x, one);
    try testing.expectEqualSlices(f32, serial, out);

    try expectBatchEqualsSingle(a, rows, cols, 3);
}

test "mxfp4 gemv rejects a column count that is not a multiple of 32" {
    var w: [64]u8 = @splat(0);
    var sc: [8]u8 = @splat(127);
    const dims_w = [_]u64{ 1, 24 };
    const dims_s = [_]u64{ 1, 1 };
    const view = mxfp4.ExpertView{
        .w = .{ .name = "w", .dims = &dims_w, .quant = .fp4x2, .data = &w },
        .scale = .{ .name = "s", .dims = &dims_s, .quant = .f8_e8m0, .data = &sc },
    };
    var x: [48]f32 = @splat(1);
    var out: [1]f32 = undefined;
    var scratch: [1]f32 = undefined;
    try testing.expectError(error.Malformed, mxfp4.gemv(&.{}, &out, view, 1, 48, &x, &scratch));
}

fn rampX(x: []f32) void {
    for (x, 0..) |*v, i| v.* = @floatCast(@sin(0.37 * @as(f64, @floatFromInt(i))));
}

const slice_dims_w = [2]u64{ 8, 384 };
const slice_dims_s = [2]u64{ 8, 24 };

fn sliceView(s: *const slices.Slice) mxfp4.ExpertView {
    return .{
        .w = .{ .name = "w", .dims = &slice_dims_w, .quant = .fp4x2, .data = &s.weights },
        .scale = .{ .name = "s", .dims = &slice_dims_s, .quant = .f8_e8m0, .data = &s.scales },
    };
}

fn closeToNumpy(want: []const f64, got: []const f32) bool {
    var mean: f64 = 0;
    for (want) |w| mean += @abs(w);
    mean /= @floatFromInt(want.len);
    for (want, got) |w, g| {
        if (!(@abs(@as(f64, g) - w) <= 1e-4 * (@abs(w) + mean))) return false;
    }
    return true;
}

const real_slices = [_]*const slices.Slice{ &slices.expert_0, &slices.expert_1, &slices.expert_255, &slices.expert_511 };

test "mxfp4 gemv matches numpy on the first 8 w1 rows of real layer 12 experts" {
    var x: [768]f32 = undefined;
    rampX(&x);
    var y: [8]f32 = undefined;
    var scratch: [1]f32 = undefined;
    for (real_slices) |s| {
        try mxfp4.gemv(&.{}, &y, sliceView(s), 8, 768, &x, &scratch);
        try testing.expect(closeToNumpy(&s.matvec, &y));
    }
}

test "mxfp4 gemv numpy check rejects swapped nibbles on real bytes" {
    var x: [768]f32 = undefined;
    rampX(&x);
    var y: [8]f32 = undefined;
    var scratch: [1]f32 = undefined;
    for (real_slices) |s| {
        var swapped = s.*;
        for (&swapped.weights) |*byte| byte.* = byte.* << 4 | byte.* >> 4;
        try mxfp4.gemv(&.{}, &y, sliceView(&swapped), 8, 768, &x, &scratch);
        try testing.expect(!closeToNumpy(&s.matvec, &y));
    }
}

test "mxfp4 gemv numpy check rejects a changed scale byte on real bytes" {
    var x: [768]f32 = undefined;
    rampX(&x);
    var y: [8]f32 = undefined;
    var scratch: [1]f32 = undefined;
    var doubled = slices.expert_0;
    doubled.scales[5 * 24 + 7] += 1;
    try mxfp4.gemv(&.{}, &y, sliceView(&doubled), 8, 768, &x, &scratch);
    try testing.expect(!closeToNumpy(&slices.expert_0.matvec, &y));
}

test "relu squared clamp of the real w1 rows matches numpy" {
    var x: [768]f32 = undefined;
    rampX(&x);
    var y: [8]f32 = undefined;
    var scratch: [1]f32 = undefined;
    for (real_slices) |s| {
        try mxfp4.gemv(&.{}, &y, sliceView(s), 8, 768, &x, &scratch);
        ops.reluSquaredClamp(&y, &y);
        try testing.expect(closeToNumpy(&s.act, &y));
    }
}

// The real w2 matrix has 4096 columns, so a real slice of it cannot take the 8 value hidden
// vector. The expert path is checked on hand chosen bytes against the f64 dequant instead.
test "mxfp4 expert equals w2 times the clamped squared w1 product on hand chosen bytes" {
    const a = testing.allocator;
    const hidden_len = 32;
    const cols = 64;
    const out_len = 5;
    var w1 = try Synth.init(a, hidden_len, cols, 1, 3);
    defer w1.deinit(a);
    fillHand(w1);
    var w2 = try Synth.init(a, out_len, hidden_len, 3, 1);
    defer w2.deinit(a);
    fillHand(w2);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, 21);

    var first: [hidden_len]Sum = undefined;
    try reference(a, w1.weights(), w1.scales(), hidden_len, cols, x, &first);
    var act: [hidden_len]f32 = undefined;
    for (&act, first) |*h, f| {
        const clamped = @max(16.0 * std.math.tanh(f.sum / 16.0), 0.0);
        h.* = @floatCast(clamped * clamped);
    }
    var want: [out_len]Sum = undefined;
    try reference(a, w2.weights(), w2.scales(), out_len, hidden_len, &act, &want);

    var hidden: [hidden_len]f32 = undefined;
    var y: [out_len]f32 = undefined;
    var scratch: [1]f32 = undefined;
    try mxfp4.expert(&.{}, &y, w1.view(), w2.view(), x, &hidden, &scratch);
    try expectMatches(&y, &want);

    var saturated: usize = 0;
    for (first) |f| {
        if (f.sum > 16) saturated += 1;
    }
    try testing.expect(saturated > 0);

    // The same expert with the second matrix nibbles swapped must leave the tolerance.
    const swapped = try a.dupe(u8, w2.weights());
    defer a.free(swapped);
    for (swapped) |*byte| byte.* = byte.* << 4 | byte.* >> 4;
    var bad: [out_len]Sum = undefined;
    try reference(a, swapped, w2.scales(), out_len, hidden_len, &act, &bad);
    var rejected: usize = 0;
    for (y, bad) |got, b| {
        if (@abs(@as(f64, got) - b.sum) > 1e-5 * b.mag) rejected += 1;
    }
    try testing.expect(rejected >= 4);
}

const split_ways = [_]usize{ 1, 2, 3, 4, 6, 8, 12 };

fn expectSplitEqualsWhole(view: mxfp4.ExpertView, rows: usize, cols: usize, x: []const f32, want: []const f32, got: []f32) !void {
    for (split_ways) |ways| {
        @memset(got, std.math.nan(f32));
        for (0..ways) |nth| {
            try mxfp4.gemvRows(got, view, cols, x, rows * nth / ways, rows * (nth + 1) / ways);
        }
        try testing.expectEqualSlices(f32, want, got);
    }
}

test "mxfp4 row slices equal the whole product bit for bit on random bytes with odd row counts" {
    const a = testing.allocator;
    const cols = 128;
    for ([_]usize{ 1, 7, 37, 101 }) |rows| {
        var s = try Synth.init(a, rows, cols, 1, 3);
        defer s.deinit(a);
        fillRandom(s, 0x77 + rows);
        const x = try a.alloc(f32, cols);
        defer a.free(x);
        fillX(x, 31);
        const want = try a.alloc(f32, rows);
        defer a.free(want);
        const got = try a.alloc(f32, rows);
        defer a.free(got);
        var none: [1]f32 = undefined;
        try mxfp4.gemv(&.{}, want, s.view(), rows, cols, x, &none);
        try expectSplitEqualsWhole(s.view(), rows, cols, x, want, got);
    }
}

test "mxfp4 row slices equal the whole product bit for bit on real bytes" {
    var x: [768]f32 = undefined;
    rampX(&x);
    var want: [8]f32 = undefined;
    var got: [8]f32 = undefined;
    var none: [1]f32 = undefined;
    for (real_slices) |s| {
        try mxfp4.gemv(&.{}, &want, sliceView(s), 8, 768, &x, &none);
        try expectSplitEqualsWhole(sliceView(s), 8, 768, &x, &want, &got);
    }
}

test "mxfp4 row slices reject a slice past the matrix" {
    var x: [768]f32 = undefined;
    rampX(&x);
    var y: [16]f32 = undefined;
    const view = sliceView(&slices.expert_0);
    try testing.expectError(error.BufferTooSmall, mxfp4.gemvRows(&y, view, 768, &x, 0, 9));
    try testing.expectError(error.Malformed, mxfp4.gemvRows(&y, view, 768, &x, 5, 4));
}
