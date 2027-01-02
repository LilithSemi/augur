//! A host kernel for experts that `packRows` unpacked from IQ1_S into memory, built as Vulcan IR.
//! That form has 74 bytes for 256 weights where the file has 50. It is the fastest way for few
//! tokens, and `host_four` is for many.

const std = @import("std");
const anvil = @import("anvil");
const ir = @import("vulcan-ir");
const four = @import("host_four.zig");
const quant = @import("augur-weights").quant;
const B = @import("host_ir.zig");

const V = ir.function.Value;
const Cache = ?*anvil.Session.ArtifactCache;
const grids = quant.iq_grid;

const Planes = anvil.native.HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i32, usize, [*]f32) callconv(.c) void);

/// Bytes of four packed rows for each 256 columns.
pub const packed_block = 296;
const stored_block = 50;

pub const Kernels = struct {
    planes: Planes,

    pub fn init(gpa: std.mem.Allocator, cache: Cache) anvil.Error!?Kernels {
        if (!anvil.native.isAvailable()) return null;
        return .{ .planes = try buildPlanes(gpa, cache) };
    }

    pub fn deinit(self: *Kernels) void {
        self.planes.deinit();
    }

    pub fn call(self: *const Kernels, rows: [*]const u8, x: four.Input, blocks: usize, out: *[4]f32) void {
        self.planes.call(rows, x.q, x.d, x.sums, blocks, out);
    }
};

fn buildPlanes(gpa: std.mem.Allocator, cache: Cache) !Planes {
    var f = ir.function.Function.init(gpa);
    defer f.deinit();
    var b = try B.init(&f);
    const rows = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const sums = try b.arg(b.ptr);
    const blocks = try b.arg(b.size);
    const out = try b.arg(b.ptr);
    const quad = try f.types.intern(.{ .vector = .{ .len = 4, .elem = b.byte } });
    const zero = try b.splat(b.vi, try b.icon(b.int, 0));
    var total = [1]V{try b.splat(b.vf, try b.num(0))};
    const l = try b.begin(blocks, &total);
    const w = try b.index(rows, l.i, packed_block);
    const x = try b.index(q, l.i, 256);
    const dx = try b.index(d, l.i, 32);
    const sx = try b.index(sums, l.i, 32);
    var scales: [4]V = undefined;
    for (&scales, 0..) |*s, r| s.* = try b.halfScale(w, 2 * r);
    const base = try b.mul(try f.appendStructNew(b.bb, b.vf, &scales), try b.splat(b.vf, try b.num(0.125)));
    var inner = try b.splat(b.vf, try b.num(0));
    for (0..8) |g| {
        var acc = zero;
        for (0..2) |half| {
            const codes = try b.load(b.vb, w, 40 + 32 * g + 16 * half);
            const values = try b.load(b.vs, x, 32 * g + 16 * half);
            for (0..4) |k| {
                const plane = switch (k) {
                    0 => try b.imm(.bit_and, codes, 3),
                    3 => try b.imm(.shr, codes, 6),
                    else => try b.field(codes, 2 * k, 3),
                };
                acc = try f.appendDotLane(b.bb, acc, try b.bits(b.vs, plane), values, @intCast(k));
            }
        }
        const meta = try b.cast(b.vi, try b.load(quad, w, 8 + 4 * g));
        const sum = try b.imm(.shr, try b.load(b.int, sx, 4 * g), 3);
        const less = try b.mul(try b.splat(b.vi, sum), try b.imm(.shr, meta, 4));
        const value = try b.mul(try b.bin(.sub, try b.imm(.shl, acc, 3), less), try b.imm(.bit_and, meta, 15));
        inner = try b.add(inner, try b.mul(try b.cast(b.vf, value), try b.broadcast(dx, 4 * g)));
    }
    total[0] = try b.add(total[0], try b.mul(inner, base));
    try b.end(l, 1, &total);
    try b.store(total[0], out, 0);
    b.ret(null);
    return b.compile(Planes, cache);
}

/// Unpacks four IQ1_S rows that follow each other in `src`.
///
/// Each 256 columns take four half scales, then for each group of 32 columns a byte per row with
/// the scale of the group and what to take off, then two bits for each weight plus one. A byte
/// has the weights of one row at four columns that are four apart.
pub fn packRows(dst: []u8, src: []const u8) void {
    const row_bytes = src.len / 4;
    std.debug.assert(row_bytes % stored_block == 0 and dst.len == row_bytes / stored_block * packed_block);
    @memset(dst, 0);
    for (0..row_bytes / stored_block) |block| {
        const to = dst[block * packed_block ..][0..packed_block];
        for (0..4) |r| {
            const from = src[r * row_bytes + block * stored_block ..][0..stored_block];
            to[2 * r ..][0..2].* = from[0..2].*;
            for (0..8) |g| {
                const high = std.mem.readInt(u16, from[34 + 2 * g ..][0..2], .little);
                const size: u8 = @intCast(2 * (high >> 12 & 7) + 1);
                const less: u8 = if (high & 0x8000 != 0) 9 else 7;
                to[8 + 4 * g + r] = size | less << 4;
                for (0..4) |k| {
                    const id = from[2 + 4 * g + k] | (high >> @intCast(3 * k) & 7) << 8;
                    const weights: [8]i8 = @bitCast(grids.iq1s_grid[id]);
                    for (weights, 0..) |v, i| {
                        const column = 8 * k + i;
                        const at = 40 + 32 * g + column / 16 * 16 + 4 * r + column % 4;
                        to[at] |= @as(u8, @intCast(v + 1)) << @intCast(column % 16 / 4 * 2);
                    }
                }
            }
        }
    }
}

test "the packed form gives the bits of the unpacked rows" {
    const gpa = std.testing.allocator;
    const columns = 512;
    var kernels = try Kernels.init(gpa, null) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var rows = try four.Kernels.init(gpa, null) orelse return error.SkipZigTest;
    defer rows.deinit();
    var prng = std.Random.DefaultPrng.init(61);
    const random = prng.random();
    var input: @import("gemv.zig").QuantX = .{};
    var x: [columns]f32 = undefined;
    var stored: [4 * columns / 256 * stored_block]u8 = undefined;
    var tiled: [columns / 256 * packed_block]u8 = undefined;
    var groups: [columns / 32]four.Group = undefined;
    for (0..20) |_| {
        for (&x) |*v| v.* = random.floatNorm(f32);
        input.fill(&.{}, &x);
        input.fillOffsets();
        const view: four.Input = .{ .q = &input.q, .d = &input.d, .sums = &input.offsets };
        four.sample(random, .iq1_s, &stored);
        packRows(&tiled, &stored);
        four.unpack(.iq1_s, &groups, &stored);
        var want: [4]f32 = undefined;
        var got: [4]f32 = undefined;
        rows.call(.iq1_s, &groups, view, &want);
        kernels.call(&tiled, view, columns / 256, &got);
        try std.testing.expectEqual(want, got);
    }
}
