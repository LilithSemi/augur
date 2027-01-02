//! Rounds activations to the small float formats that DeepSeek V4.1 was trained with. The values
//! stay `f32`, because only the loss of precision is a part of the model.

const std = @import("std");

const Eight = @Vector(8, f32);

/// Four significant bits, up to 448.
fn e4m3(x: anytype) @TypeOf(x) {
    return nearest(x, 3, -6, 448);
}

/// Two significant bits, up to 6.
fn e2m1(x: anytype) @TypeOf(x) {
    return nearest(x, 1, 0, 6);
}

/// The nearest value with `bits` bits after the leading one. A tie takes the even one. `x` is a
/// finite number or a vector of them.
fn nearest(x: anytype, comptime bits: comptime_int, comptime least: comptime_int, comptime top: f32) @TypeOf(x) {
    const T = @TypeOf(x);
    const Bits = if (T == f32) u32 else @Vector(@typeInfo(T).vector.len, u32);
    const all = struct {
        fn of(comptime V: type, v: anytype) V {
            return if (T == f32) v else @splat(v);
        }
    }.of;
    const size = @abs(x);
    // Without the other bits a float is the power of two below it.
    const exponent = all(Bits, 0x7f800000);
    const power: T = @bitCast(@as(Bits, @bitCast(@max(size, all(T, comptime std.math.ldexp(@as(f32, 1), least))))) & exponent);
    const step = power * all(T, comptime std.math.ldexp(@as(f32, 1), -bits));
    // Adding 2^23 leaves no bits for the fraction.
    const shift = all(T, 1 << 23);
    const whole = (size / step + shift) - shift;
    const sign = @as(Bits, @bitCast(x)) & all(Bits, 0x80000000);
    return @bitCast(@as(Bits, @bitCast(@min(whole * step, all(T, top)))) | sign);
}

/// The least power of two that is not below `x`.
fn powerAbove(x: f32) f32 {
    const e = std.math.ilogb(x);
    const p = std.math.ldexp(@as(f32, 1), e);
    return if (p < x) 2 * p else p;
}

fn largest(group: []const f32) f32 {
    var top: f32 = 0;
    for (group) |v| top = @max(top, @abs(v));
    return top;
}

/// Eight bit floats in groups of 32, with a power of two as the scale of each group.
pub fn roundFp8(x: []f32) void {
    std.debug.assert(x.len % 32 == 0);
    var at: usize = 0;
    while (at < x.len) : (at += 32) {
        const group = x[at..][0..32];
        const scale = powerAbove(@max(largest(group), 1e-4) / 448.0);
        for (0..4) |i| {
            const part = group[8 * i ..][0..8];
            const v = @as(Eight, part.*) / @as(Eight, @splat(scale));
            part.* = e4m3(std.math.clamp(v, @as(Eight, @splat(-448)), @as(Eight, @splat(448)))) * @as(Eight, @splat(scale));
        }
    }
}

/// Four bit floats in groups of 32, with a power of two as the scale of each group.
pub fn roundFp4(x: []f32) void {
    std.debug.assert(x.len % 32 == 0);
    var at: usize = 0;
    while (at < x.len) : (at += 32) {
        const group = x[at..][0..32];
        round4(group, powerAbove(@max(largest(group), 6 * std.math.floatMin(f32)) / 6.0));
    }
}

/// Four bit floats in groups of 16, with an eight bit float as the scale of each group.
pub fn roundFp4Fine(x: []f32) void {
    std.debug.assert(x.len % 16 == 0);
    var at: usize = 0;
    while (at < x.len) : (at += 16) {
        const group = x[at..][0..16];
        round4(group, e4m3(@max(largest(group), 6.0 / 512.0) / 6.0));
    }
}

fn round4(group: []f32, scale: f32) void {
    for (0..group.len / 8) |i| {
        const part = group[8 * i ..][0..8];
        const v = @as(Eight, part.*) / @as(Eight, @splat(scale));
        part.* = e2m1(std.math.clamp(v, @as(Eight, @splat(-6)), @as(Eight, @splat(6)))) * @as(Eight, @splat(scale));
    }
}

test "the small floats round to their nearest value and ties go to the even one" {
    for ([_][2]f32{ .{ 0, 0 }, .{ 0.25, 0 }, .{ 0.26, 0.5 }, .{ 0.75, 1 }, .{ 1.25, 1 }, .{ 1.75, 2 }, .{ 2.5, 2 }, .{ 3.5, 4 }, .{ 5, 4 }, .{ 5.1, 6 }, .{ -5.9, -6 } }) |c| {
        try std.testing.expectEqual(c[1], e2m1(c[0]));
        try std.testing.expectEqual(@as(Eight, @splat(c[1])), e2m1(@as(Eight, @splat(c[0]))));
    }
    for ([_][2]f32{ .{ 1, 1 }, .{ 1.0625, 1 }, .{ 1.07, 1.125 }, .{ 1.1875, 1.25 }, .{ 448, 448 }, .{ 0.001, 0.001953125 }, .{ 0.0009765625, 0 }, .{ -17, -16 } }) |c| {
        try std.testing.expectEqual(c[1], e4m3(c[0]));
        try std.testing.expectEqual(@as(Eight, @splat(c[1])), e4m3(@as(Eight, @splat(c[0]))));
    }
}

test "each group gets the scale of its largest value" {
    var x: [64]f32 = @splat(0);
    x[0] = 12;
    x[1] = 3.1;
    x[32] = 0.5;
    x[33] = 0.07;
    var y = x;
    roundFp4(&x);
    // The scales are 2 and 1/8.
    try std.testing.expectEqualSlices(f32, &.{ 12, 3 }, x[0..2]);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.0625 }, x[32..34]);

    roundFp8(&y);
    try std.testing.expectEqualSlices(f32, &.{ 12, 3 }, y[0..2]);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, 0.0703125 }, y[32..34]);

    var z: [16]f32 = @splat(0);
    roundFp4Fine(&z);
    for (z) |v| try std.testing.expectEqual(0, v);
    z[3] = 7;
    roundFp4Fine(&z);
    // 7 / 6 becomes 1.125, and six times that is the most the group can hold.
    try std.testing.expectEqual(6.75, z[3]);
}
