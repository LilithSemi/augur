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
