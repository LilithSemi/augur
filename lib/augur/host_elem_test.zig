const std = @import("std");
const elem = @import("host_elem.zig");

fn scalarLayerInput(out: []f32, residual: []const f32, weights: []const f32) void {
    @memset(out, 0);
    for (weights, 0..) |w, s| {
        for (out, residual[s * out.len ..][0..out.len]) |*acc, v| acc.* += w * v;
    }
}

test "layer input keeps stream order and matches the scalar loop bit for bit" {
    const a = std.testing.allocator;
    var kernel = try elem.buildLayerInput(a, null);
    defer kernel.deinit();
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const rand = prng.random();
    const shapes = [_][2]usize{ .{ 4096, 4 }, .{ 13, 3 }, .{ 1, 1 }, .{ 8, 4 }, .{ 9, 2 }, .{ 7, 5 }, .{ 16, 1 }, .{ 37, 3 }, .{ 100, 4 } };
    for (shapes) |shape| {
        const hidden, const streams = shape;
        const residual = try a.alloc(f32, hidden * streams);
        defer a.free(residual);
        const weights = try a.alloc(f32, streams);
        defer a.free(weights);
        for (residual) |*v| v.* = (rand.float(f32) - 0.5) * 64;
        for (weights) |*v| v.* = rand.float(f32) + 0.01;
        const expected = try a.alloc(f32, hidden);
        defer a.free(expected);
        const actual = try a.alloc(f32, hidden + 4);
        defer a.free(actual);
        @memset(actual, 12345);
        scalarLayerInput(expected, residual, weights);
        kernel.call(actual.ptr, residual.ptr, weights.ptr, @intCast(hidden), @intCast(streams));
        for (expected, actual[0..hidden], 0..) |e, g, j| {
            var exact: f64 = 0;
            for (weights, 0..) |w, s| exact += @as(f64, w) * residual[s * hidden + j];
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(exact)), g, 1e-4 * @max(1, @abs(@as(f32, @floatCast(exact)))));
            try std.testing.expectEqual(@as(u32, @bitCast(e)), @as(u32, @bitCast(g)));
        }
        for (actual[hidden..]) |g| try std.testing.expectEqual(@as(f32, 12345), g);
    }
}

const lengths = [_]usize{ 1, 2, 3, 5, 15, 16, 17, 31, 64, 100, 512, 4096, 16384 };

test "sum of squares preserves scalar order for every tail length" {
    const a = std.testing.allocator;
    var kernel = try elem.buildSumSquares(a, null);
    defer kernel.deinit();
    var prng = std.Random.DefaultPrng.init(0x5c);
    const rand = prng.random();
    for (lengths) |len| {
        const x = try a.alloc(f32, len);
        defer a.free(x);
        for (x) |*v| v.* = (rand.float(f32) - 0.5) * 8;
        var exact: f32 = 0;
        for (x) |v| exact += v * v;
        const got = kernel.call(x.ptr, @intCast(len));
        try std.testing.expectEqual(exact, got);
    }
    const none: [0]f32 = .{};
    try std.testing.expectEqual(@as(f32, 0), kernel.call(&none, 0));
}

test "vector exp stays within a few ulp of the exact value over its argument range" {
    const a = std.testing.allocator;
    var kernel = try elem.buildExp(a, null);
    defer kernel.deinit();
    const n = 1 << 16;
    const x = try a.alloc(f32, n);
    defer a.free(x);
    const out = try a.alloc(f32, n);
    defer a.free(out);
    const lo: f32 = -87.3;
    const hi: f32 = 88.3;
    for (x, 0..) |*v, i| v.* = lo + (hi - lo) * @as(f32, @floatFromInt(i)) / (n - 1);
    kernel.call(out.ptr, x.ptr, n);
    var worst_rel: f64 = 0;
    for (x, out) |xv, got| {
        const exact = @exp(@as(f64, xv));
        const rel = @abs(got - exact) / exact;
        worst_rel = @max(worst_rel, rel);
    }
    try std.testing.expect(worst_rel < 5e-7);
}

test "ordered pair norms and four-stream Sinkhorn match scalar bits" {
    var squares = try elem.buildPairSquares(std.testing.allocator, null);
    defer squares.deinit();
    var norm = try elem.buildSinkhorn4(std.testing.allocator, null);
    defer norm.deinit();
    var rng = std.Random.DefaultPrng.init(41377);
    var x: [16384]f32 = undefined;
    var y: [16384]f32 = undefined;
    for (&x, &y) |*a, *b| {
        a.* = rng.random().float(f32) * 2 - 1;
        b.* = rng.random().float(f32) * 9;
    }
    for ([_]usize{ 0, 4, 12, 256, 16384 }) |n| {
        var expected: [2]f32 = @splat(0);
        for (x[0..n], y[0..n]) |a, b| {
            expected[0] += a * a;
            expected[1] += b * b;
        }
        var got: [2]f32 = undefined;
        squares.call(&got, &x, &y, @intCast(n));
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&got));
    }
    const eps: f32 = 1e-6;
    for ([_]u32{ 1, 2, 3, 20, 32 }) |repeat| {
        var ref: [16]f32 = undefined;
        for (&ref) |*v| v.* = rng.random().float(f32);
        var actual = ref;
        @import("mhc.zig").sinkhorn(&ref, 4, repeat, eps);
        norm.call(&actual, @intCast(repeat), @ptrCast(&eps));
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&ref), std.mem.asBytes(&actual));
    }
}
