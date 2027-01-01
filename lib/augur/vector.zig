//! Vectors of the width that this CPU works on at once, and the functions that Zig has no vector
//! form of.
const std = @import("std");
const cpu = @import("builtin").cpu;

pub const lanes = if (cpu.arch == .x86_64 and std.Target.x86.featureSetHas(cpu.features, .avx512f)) 16 else 8;
pub const Vec = @Vector(lanes, f32);

/// Reads a vector from any byte address. A vector that comes from a copied array of bytes, as in
/// `@bitCast(bytes[0..32].*)`, is built one byte at a time and takes about 80 instructions.
pub inline fn read(comptime V: type, bytes: *const [@sizeOf(V)]u8) V {
    return @as(*align(1) const V, @ptrCast(bytes)).*;
}

/// The largest relative error is about 1.2e-7. Inputs stop at -87 and 88.
pub fn exp(x: Vec) Vec {
    const Int = @Vector(lanes, i32);
    const v = @max(@min(x, @as(Vec, @splat(88))), @as(Vec, @splat(-87)));
    const n = @round(v * @as(Vec, @splat(1.44269504088896341)));
    const r = @mulAdd(Vec, n, @splat(-1.42860682030941723212e-6), @mulAdd(Vec, n, @splat(-0.693145751953125), v));
    var p: Vec = @splat(1.9875691500e-4);
    inline for (.{ 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1.0, 1.0 }) |k| p = @mulAdd(Vec, p, r, @splat(k));
    const power = (@as(Int, @intFromFloat(n)) + @as(Int, @splat(127))) << @splat(23);
    return p * @as(Vec, @bitCast(power));
}

/// `x * sigmoid(x)`.
pub fn silu(x: Vec) Vec {
    const one: Vec = @splat(1);
    return x * (one / (one + exp(-x)));
}

/// The largest relative error is about 3e-7.
pub fn tanh(x: Vec) Vec {
    const one: Vec = @splat(1);
    const z = x * x;
    var p: Vec = @splat(-5.70498872745e-3);
    inline for (.{ 2.06390887954e-2, -5.37397155531e-2, 1.33314422036e-1, -3.33332819422e-1 }) |k| p = @mulAdd(Vec, p, z, @splat(k));
    // Near zero the form with `exp` loses digits.
    const near = @mulAdd(Vec, x * z, p, x);
    const size = @abs(x);
    const far = one - (one + one) / (exp(size + size) + one);
    return @select(f32, size < @as(Vec, @splat(0.625)), near, @select(f32, x < @as(Vec, @splat(0)), -far, far));
}

/// The sum of the squares, added in several lanes.
pub fn sumSquares(x: []const f32) f32 {
    var sums: [4]Vec = @splat(@splat(0));
    var i: usize = 0;
    while (i + 4 * lanes <= x.len) : (i += 4 * lanes) {
        inline for (&sums, 0..) |*sum, k| {
            const v: Vec = x[i + k * lanes ..][0..lanes].*;
            sum.* = @mulAdd(Vec, v, v, sum.*);
        }
    }
    var total = @reduce(.Add, (sums[0] + sums[1]) + (sums[2] + sums[3]));
    while (i < x.len) : (i += 1) total += x[i] * x[i];
    return total;
}

test "vector tanh and the sum of squares stay close to the scalar functions" {
    var i: usize = 0;
    while (i < 100_000) : (i += 1) {
        const v = -12.0 + @as(f32, @floatFromInt(i)) * 0.00024;
        const want = std.math.tanh(@as(f64, v));
        try std.testing.expectApproxEqAbs(want, @as(f64, tanh(@splat(v))[lanes - 1]), @abs(want) * 4e-7);
    }
    for ([_]f32{ 0, -0.0, 1e-20, 200, -200, std.math.inf(f32) }) |v| try std.testing.expectEqual(std.math.tanh(v), tanh(@splat(v))[0]);
    var values: [4 * lanes + 7]f32 = undefined;
    for (&values, 0..) |*v, k| v.* = @floatFromInt(k);
    var want: f32 = 0;
    for (values) |v| want += v * v;
    try std.testing.expectEqual(want, sumSquares(&values));
}

test "vector exp and silu stay close to the scalar functions" {
    var i: usize = 0;
    while (i < 100_000) : (i += 1) {
        const v = -86.0 + @as(f32, @floatFromInt(i)) * 0.00172;
        const want = @exp(v);
        try std.testing.expect(@abs(exp(@splat(v))[lanes - 1] - want) <= want * 3e-7);
        const s = v / (1 + @exp(-v));
        try std.testing.expect(@abs(silu(@splat(v))[0] - s) <= @abs(s) * 5e-7);
    }
}

test "read takes the bytes in order from any address" {
    var bytes: [40]u8 = undefined;
    for (&bytes, 0..) |*b, i| b.* = @intCast(6 * i);
    for (0..8) |at| {
        const got: [16]u16 = read(@Vector(16, u16), bytes[at..][0..32]);
        for (got, 0..) |v, i| try std.testing.expectEqual(std.mem.readInt(u16, bytes[at + 2 * i ..][0..2], .little), v);
    }
}
