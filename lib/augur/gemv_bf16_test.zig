const std = @import("std");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const jit_mod = @import("jit.zig");
const pool_mod = @import("pool.zig");

const Allocator = std.mem.Allocator;

fn widen(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn narrow(value: f32) u16 {
    return @truncate(@as(u32, @bitCast(value)) >> 16);
}

/// Random bf16 weights written little endian from `offset` bytes into a larger buffer.
fn fillWeights(buf: []u8, offset: usize, count: usize, rand: std.Random) void {
    for (0..count) |i| {
        const bits = narrow(rand.float(f32) * 2.0 - 1.0);
        std.mem.writeInt(u16, buf[offset + i * 2 ..][0..2], bits, .little);
    }
}

fn fillX(x: []f32, rand: std.Random) void {
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
}

/// Sum of products in f64, and the sum of their magnitudes for the tolerance.
/// `skew` reads the activation that many columns late, to model an off by one kernel.
fn reference(weight: []const u8, offset: usize, row: usize, cols: usize, x: []const f32, skew: usize) struct { sum: f64, mag: f64 } {
    var sum: f64 = 0;
    var mag: f64 = 0;
    for (0..cols) |c| {
        const bits = std.mem.readInt(u16, weight[offset + (row * cols + c) * 2 ..][0..2], .little);
        const p = @as(f64, widen(bits)) * @as(f64, x[(c + skew) % cols]);
        sum += p;
        mag += @abs(p);
    }
    return .{ .sum = sum, .mag = mag };
}

fn expectMatches(out: []const f32, weight: []const u8, offset: usize, cols: usize, x: []const f32) !void {
    for (out, 0..) |got, r| {
        const ref = reference(weight, offset, r, cols, x, 0);
        try std.testing.expect(@abs(@as(f64, got) - ref.sum) <= 1e-5 * ref.mag);
    }
}

fn runShape(a: Allocator, rows: usize, cols: usize, offset: usize, seed: u64) !void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();

    const weight = try a.alloc(u8, offset + rows * cols * 2 + 3);
    defer a.free(weight);
    @memset(weight, 0xa5);
    fillWeights(weight, offset, rows * cols, rand);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, rand);

    const out = try a.alloc(f32, rows);
    defer a.free(out);
    const scratch = try a.alloc(f32, gemv_mod.scratchLen(&.{}, cols));
    defer a.free(scratch);
    try gemv_mod.gemv(&.{}, out, weight[offset..], .bf16, rows, cols, x, scratch);
    try expectMatches(out, weight, offset, cols, x);

    // A kernel that reads one activation late must fail the same tolerance.
    var rejected: usize = 0;
    for (out, 0..) |got, r| {
        const bad = reference(weight, offset, r, cols, x, 1);
        const good = reference(weight, offset, r, cols, x, 0);
        if (@abs(@as(f64, got) - bad.sum) > 1e-5 * good.mag) rejected += 1;
    }
    if (cols > 1) try std.testing.expect(rejected * 10 >= rows * 9);
}

test "bf16 gemv matches an f32 reference on small and model shapes" {
    const a = std.testing.allocator;
    try runShape(a, 5, 37, 0, 1);
    try runShape(a, 64, 3072, 0, 2);
    try runShape(a, 1536, 3072, 0, 3);
    try runShape(a, 3072, 12288, 0, 4);
    try runShape(a, 9, 1536, 0, 5);
    try runShape(a, 7, 4096, 0, 6);
}

test "bf16 gemv reads weights at odd byte offsets" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 3, 7, 13 }) |offset| try runShape(a, 33, 1541, offset, 10 + offset);
}

test "bf16 gemv handles every column count around the vector width" {
    const a = std.testing.allocator;
    for (1..70) |cols| try runShape(a, 3, cols, cols % 4, 100 + cols);
}

test "bf16 gemv propagates special values like the f32 reference" {
    const cols = 40;
    const huge: u16 = 0x7f7f;
    const inf: u16 = 0x7f80;
    const nan: u16 = 0x7fc0;
    const Case = struct { head: []const u16, fill: u16 };
    const cases = [_]Case{
        .{ .head = &.{}, .fill = 0x0000 },
        .{ .head = &.{}, .fill = 0x8000 },
        .{ .head = &.{}, .fill = 0x0001 },
        .{ .head = &.{huge}, .fill = 0x0000 },
        .{ .head = &.{ huge, huge }, .fill = 0x0000 },
        .{ .head = &.{ inf, 0xff80 }, .fill = 0x0000 },
        .{ .head = &.{inf}, .fill = 0x3f80 },
        .{ .head = &.{ 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, 0x3f80, nan }, .fill = 0x0000 },
        .{ .head = &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, inf }, .fill = 0x0000 },
        .{ .head = &.{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, huge }, .fill = 0x0000 },
    };
    var weight: [cases.len * cols * 2]u8 = undefined;
    for (cases, 0..) |case, r| {
        for (0..cols) |c| {
            const bits = if (c < case.head.len) case.head[c] else case.fill;
            std.mem.writeInt(u16, weight[(r * cols + c) * 2 ..][0..2], bits, .little);
        }
    }
    var x: [cols]f32 = @splat(1.0);
    x[35] = 0.0;
    var out: [cases.len]f32 = undefined;
    var scratch: [cols]f32 = undefined;
    try gemv_mod.gemv(&.{}, &out, &weight, .bf16, cases.len, cols, &x, &scratch);

    for (cases, 0..) |_, r| {
        var want: f32 = 0;
        for (0..cols) |c| {
            const bits = std.mem.readInt(u16, weight[(r * cols + c) * 2 ..][0..2], .little);
            want += widen(bits) * x[c];
        }
        if (std.math.isNan(want)) {
            try std.testing.expect(std.math.isNan(out[r]));
        } else {
            try std.testing.expectEqual(want, out[r]);
        }
    }
    try std.testing.expect(std.math.isInf(out[4]));
    try std.testing.expect(std.math.isNan(out[5]));
    try std.testing.expect(std.math.isNan(out[7]));
    try std.testing.expect(std.math.isNan(out[8]));
    try std.testing.expectEqual(widen(huge), out[3]);
    try std.testing.expectEqual(@as(f32, 0.0), out[0]);
    try std.testing.expect(!std.math.signbit(out[1]));
    try std.testing.expect(out[2] > 0 and out[2] < std.math.floatMin(f32));
}

fn expectBatchEqualsSingle(a: Allocator, rows: usize, cols: usize, width: usize) !void {
    var prng = std.Random.DefaultPrng.init(0xb16 + width);
    const rand = prng.random();
    const weight = try a.alloc(u8, rows * cols * 2 + 1);
    defer a.free(weight);
    fillWeights(weight, 1, rows * cols, rand);

    const xs = try a.alloc([]f32, width);
    defer a.free(xs);
    const want = try a.alloc([]f32, width);
    defer a.free(want);
    const got = try a.alloc([]f32, width);
    defer a.free(got);
    const xs_const = try a.alloc([]const f32, width);
    defer a.free(xs_const);
    for (0..width) |i| {
        xs[i] = try a.alloc(f32, cols);
        fillX(xs[i], rand);
        xs_const[i] = xs[i];
        want[i] = try a.alloc(f32, rows);
        got[i] = try a.alloc(f32, rows);
    }
    defer for (0..width) |i| {
        a.free(xs[i]);
        a.free(want[i]);
        a.free(got[i]);
    };

    const single = try a.alloc(f32, gemv_mod.scratchLen(&.{}, cols));
    defer a.free(single);
    for (want, xs) |w, x| try gemv_mod.gemv(&.{}, w, weight[1..], .bf16, rows, cols, x, single);

    const scratch = try gemv_mod.BatchScratch.alloc(a, &.{}, width, cols);
    defer scratch.free(a);
    try gemv_mod.gemvBatch(&.{}, got, weight[1..], .bf16, rows, cols, xs_const, scratch);
    for (want, got) |w, g| try std.testing.expectEqualSlices(f32, w, g);
}

test "bf16 batched product equals one vector at a time" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 2, 3, 7 }) |width| {
        try expectBatchEqualsSingle(a, 37, 1541, width);
        try expectBatchEqualsSingle(a, 64, 3072, width);
    }
}

test "bf16 parallel gemv and batch equal the serial result and engage every way" {
    const a = std.testing.allocator;
    const rows = 512;
    const cols = 1541;
    var prng = std.Random.DefaultPrng.init(0xbf);
    const rand = prng.random();
    const weight = try a.alloc(u8, rows * cols * 2 + 1);
    defer a.free(weight);
    fillWeights(weight, 1, rows * cols, rand);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, rand);

    const serial = try a.alloc(f32, rows);
    defer a.free(serial);
    const one = try a.alloc(f32, cols);
    defer a.free(one);
    try gemv_mod.gemv(&.{}, serial, weight[1..], .bf16, rows, cols, x, one);

    const p = try pool_mod.Pool.init(a, 5);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    // The call takes min(ways, scratch.len / cols, rows) ways and splits only above the floor.
    const wide = try a.alloc(f32, gemv_mod.scratchLen(&exec, cols));
    defer a.free(wide);
    try std.testing.expect(exec.workers() > 1);
    try std.testing.expectEqual(exec.workers(), wide.len / cols);
    try std.testing.expect(rows * cols >= 1 << 15);

    const out = try a.alloc(f32, rows);
    defer a.free(out);
    for (0..8) |_| {
        @memset(out, 0);
        try gemv_mod.gemv(&exec, out, weight[1..], .bf16, rows, cols, x, wide);
        try std.testing.expectEqualSlices(f32, serial, out);
    }
    // A scratch of one row degrades to one way and still agrees.
    @memset(out, 0);
    try gemv_mod.gemv(&exec, out, weight[1..], .bf16, rows, cols, x, one);
    try std.testing.expectEqualSlices(f32, serial, out);

    try expectBatchEqualsSingle(a, rows, cols, 3);
}

test "bf16 gemv falls back to the CPU when a compute engine is active" {
    const a = std.testing.allocator;
    var engine = jit_mod.Compute.initDefault(a) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer engine.deinit();
    const exec: Context = .{ .compute = &engine };

    const rows = 64;
    const cols = 512;
    var prng = std.Random.DefaultPrng.init(0xe9);
    const rand = prng.random();
    const weight = try a.alloc(u8, rows * cols * 2);
    defer a.free(weight);
    fillWeights(weight, 0, rows * cols, rand);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, rand);
    const scratch = try a.alloc(f32, gemv_mod.scratchLen(&exec, cols));
    defer a.free(scratch);

    const cpu = try a.alloc(f32, rows);
    defer a.free(cpu);
    try gemv_mod.gemv(&.{}, cpu, weight, .bf16, rows, cols, x, scratch);

    const with_engine = try a.alloc(f32, rows);
    defer a.free(with_engine);
    try gemv_mod.gemv(&exec, with_engine, weight, .bf16, rows, cols, x, scratch);
    try std.testing.expectEqualSlices(f32, cpu, with_engine);
    try expectMatches(with_engine, weight, 0, cols, x);
}

fn now() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn bestSeconds(out: []f32, weight: []const u8, rows: usize, cols: usize, x: []const f32, scratch: []f32) !f64 {
    var best: u64 = std.math.maxInt(u64);
    for (0..5) |_| {
        const start = now();
        try gemv_mod.gemv(&.{}, out, weight, .bf16, rows, cols, x, scratch);
        best = @min(best, now() - start);
    }
    return @as(f64, @floatFromInt(best)) / 1e9;
}

test "bf16 gemv bandwidth" {
    if (std.testing.environ.getPosix("AUGUR_BENCH") == null) return error.SkipZigTest;
    const a = std.testing.allocator;
    const rows = 8192;
    const cols = 3072;
    var prng = std.Random.DefaultPrng.init(0xbe);
    const rand = prng.random();
    const weight = try a.alloc(u8, rows * cols * 2);
    defer a.free(weight);
    fillWeights(weight, 0, rows * cols, rand);
    const x = try a.alloc(f32, cols);
    defer a.free(x);
    fillX(x, rand);
    const out = try a.alloc(f32, rows);
    defer a.free(out);

    const one = try a.alloc(f32, cols);
    defer a.free(one);
    const bytes: f64 = @floatFromInt(weight.len);
    const single = try bestSeconds(out, weight, rows, cols, x, one);

    const workers = (std.Thread.getCpuCount() catch 2) - 1;
    const p = try pool_mod.Pool.init(a, workers);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };
    const wide = try a.alloc(f32, gemv_mod.scratchLen(&exec, cols));
    defer a.free(wide);
    const many = try bestSeconds(out, weight, rows, cols, x, wide);

    std.debug.print("bf16 {d}x{d}: 1 way {d:.1} GB/s, {d} ways {d:.1} GB/s, speedup {d:.1}x\n", .{
        rows, cols, bytes / single / 1e9, p.slots(), bytes / many / 1e9, single / many,
    });
}

test "NVIDIA: bf16 group on the device matches the CPU rows with one synchronize" {
    try @import("card_test.zig").need();
    const a = std.testing.allocator;
    var engine = try jit_mod.Compute.initNamed(a, "nvidia", 0);
    defer engine.deinit();

    const cols = 192;
    const rows = [_]usize{ 40, 7 };
    var bytes: [2][47 * cols * 2]u8 = undefined;
    var x: [cols]f32 = undefined;
    var scratch: [cols]f32 = undefined;
    var want: [2][40]f32 = undefined;
    var got: [2][40]f32 = undefined;
    var rand = std.Random.DefaultPrng.init(77);
    fillX(&x, rand.random());
    var weights: [2][]const u8 = undefined;
    var outs: [2][]f32 = undefined;
    for (rows, 0..) |n, i| {
        fillWeights(&bytes[i], 0, n * cols, rand.random());
        weights[i] = bytes[i][0 .. n * cols * 2];
        try gemv_mod.gemv(&.{}, want[i][0..n], weights[i], .bf16, n, cols, &x, &scratch);
        try engine.bf16Prepare(weights[i]);
        outs[i] = got[i][0..n];
    }
    try engine.bf16Group(&outs, &weights, &x);
    try std.testing.expectEqual(@as(u64, 1), engine.syncs);
    try std.testing.expectEqual(@as(u64, 1), engine.launches);
    for (rows, 0..) |n, i| {
        for (want[i][0..n], got[i][0..n], 0..) |w, g, r| {
            const mag = reference(weights[i], 0, r, cols, &x, 0).mag;
            try std.testing.expect(@abs(w - g) <= 1e-5 * @as(f32, @floatCast(mag)) + 1e-6);
        }
    }
}

test "NVIDIA: bf16 items with two inputs match the CPU rows with one synchronize" {
    try @import("card_test.zig").need();
    const a = std.testing.allocator;
    var engine = try jit_mod.Compute.initNamed(a, "nvidia", 0);
    defer engine.deinit();

    const cols = [_]usize{ 192, 100 };
    const rows = [_]usize{ 24, 33, 5 };
    const which = [_]usize{ 0, 1, 0 };
    var bytes: [3][33 * 192 * 2]u8 = undefined;
    var xs: [2][192]f32 = undefined;
    var scratch: [192]f32 = undefined;
    var want: [3][33]f32 = undefined;
    var got: [3][33]f32 = undefined;
    var rand = std.Random.DefaultPrng.init(91);
    for (&xs) |*x| fillX(x, rand.random());
    var items: [3]jit_mod.Compute.Bf16Item = undefined;
    for (rows, which, 0..) |n, w, i| {
        const c = cols[w];
        fillWeights(&bytes[i], 0, n * c, rand.random());
        const weight = bytes[i][0 .. n * c * 2];
        try gemv_mod.gemv(&.{}, want[i][0..n], weight, .bf16, n, c, xs[w][0..c], &scratch);
        try engine.bf16Prepare(weight);
        items[i] = .{ .out = got[i][0..n], .weight = weight, .x = xs[w][0..c] };
    }
    try engine.bf16Items(&items);
    try std.testing.expectEqual(@as(u64, 1), engine.syncs);
    try std.testing.expectEqual(@as(u64, 2), engine.launches);
    for (rows, which, 0..) |n, w, i| {
        for (want[i][0..n], got[i][0..n], 0..) |expected, actual, r| {
            const mag = reference(items[i].weight, 0, r, cols[w], xs[w][0..cols[w]], 0).mag;
            try std.testing.expect(@abs(expected - actual) <= 1e-5 * @as(f32, @floatCast(mag)) + 1e-6);
        }
    }
}
