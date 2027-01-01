//! Weights and inputs from a seeded generator. A numpy version of the same generator makes the
//! expected values of the layer tests.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Context = @import("../Context.zig").Context;
const pool_mod = @import("../pool.zig");

const Tensor = augur_weights.Tensor;

const golden: u64 = 0x9E3779B97F4A7C15;

fn splitmix64(value: u64) u64 {
    var v = value +% golden;
    v = (v ^ (v >> 30)) *% 0xBF58476D1CE4E5B9;
    v = (v ^ (v >> 27)) *% 0x94D049BB133111EB;
    return v ^ (v >> 31);
}

/// A number in `[-1, 1)` with 24 random bits.
pub fn unit(seed: u64, i: u64) f32 {
    const bits = splitmix64(seed *% golden +% i) >> 40;
    return (@as(f32, @floatFromInt(bits)) * (1.0 / 16777216.0) - 0.5) * 2.0;
}

pub fn vec(arena: std.mem.Allocator, seed: u64, n: usize, scale: f32, shift: f32) ![]f32 {
    const out = try arena.alloc(f32, n);
    for (out, 0..) |*v, i| v.* = unit(seed, i) * scale + shift;
    return out;
}

/// A bf16 tensor. The dims live as long as the arena.
pub fn matrix(arena: std.mem.Allocator, seed: u64, dims_in: []const u64, scale: f32) !Tensor {
    const dims = try arena.dupe(u64, dims_in);
    var n: usize = 1;
    for (dims) |d| n *= d;
    const bytes = try arena.alloc(u8, n * 2);
    for (0..n) |i| {
        const bits: u32 = @bitCast(unit(seed, i) * scale);
        std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    return .{ .name = "synthetic", .dims = dims, .quant = .bf16, .data = bytes };
}

pub fn expectClose(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    var peak: f32 = 0;
    var worst: f32 = 0;
    for (want, got) |w, g| {
        peak = @max(peak, @abs(w));
        worst = @max(worst, @abs(w - g));
    }
    if (worst > 1e-5 * peak) {
        std.debug.print("largest difference {e} against the largest value {e}\n", .{ worst, peak });
        return error.TestUnexpectedResult;
    }
}

pub fn expectSame(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (@as(u32, @bitCast(w)) != @as(u32, @bitCast(g))) {
            std.debug.print("element {d} differs: {e} against {e}\n", .{ i, w, g });
            return error.TestUnexpectedResult;
        }
    }
}

/// A context with a pool of `threads` workers, or none for the calling thread alone.
pub const Rig = struct {
    pool: ?*pool_mod.Pool,
    exec: Context,

    pub fn init(gpa: std.mem.Allocator, threads: usize) !Rig {
        if (threads == 0) return .{ .pool = null, .exec = .{} };
        const p = try pool_mod.Pool.init(gpa, threads);
        return .{ .pool = p, .exec = .{ .pool = p, .ways = p.slots() } };
    }

    pub fn deinit(self: *Rig, gpa: std.mem.Allocator) void {
        if (self.pool) |p| p.deinit(gpa);
    }
};
