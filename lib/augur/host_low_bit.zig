//! Host kernels for the experts of a checkpoint in IQ1_S and IQ2_XXS, built as Vulcan IR.
//!
//! The first two read one row as the file stores it, through the codebooks. `planes` reads four
//! rows that `packRows` unpacked from IQ1_S. That form has 74 bytes for 256 weights where the
//! file has 50, and its kernel does about a fifth of the work.

const std = @import("std");
const anvil = @import("anvil");
const ir = @import("vulcan-ir");
const quant = @import("augur-weights").quant;
const B = @import("host_ir.zig");

const HostKernel = anvil.native.HostKernel;
const V = ir.function.Value;
const Cache = ?*anvil.Session.ArtifactCache;
const grids = quant.iq_grid;

/// An input of a matrix in groups of 32 values: `q` times the scale in `d`, and `sums` holds eight
/// times the sum of each group of `q`.
pub const Input = struct {
    q: [*]const i8,
    d: [*]const f32,
    sums: [*]const i32,
};

const Row1 = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i32, usize, [*]const u64, [*]align(16) u8) callconv(.c) f32);
const Row2 = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, usize, [*]const u64, [*]const u64, [*]align(16) u8) callconv(.c) f32);
const Planes = HostKernel(*const fn ([*]const u8, [*]const i8, [*]const f32, [*]const i32, usize, [*]f32) callconv(.c) void);

/// Bytes of four packed rows for each 256 columns.
pub const packed_block = 296;
const stored_block = 50;
/// The longest row that the row kernels take, 8,192 columns.
pub const max_blocks = 32;

pub const Kernels = struct {
    row1: Row1,
    row2: Row2,
    planes: Planes,

    pub fn init(gpa: std.mem.Allocator, cache: Cache) anvil.Error!?Kernels {
        if (!anvil.native.isAvailable()) return null;
        var row1 = try buildRow1(gpa, cache);
        errdefer row1.deinit();
        var row2 = try buildRow2(gpa, cache);
        errdefer row2.deinit();
        return .{ .row1 = row1, .row2 = row2, .planes = try buildPlanes(gpa, cache) };
    }

    pub fn deinit(self: *Kernels) void {
        self.row1.deinit();
        self.row2.deinit();
        self.planes.deinit();
    }

    pub fn iq1(self: *const Kernels, row: [*]const u8, x: Input, blocks: usize) f32 {
        std.debug.assert(blocks <= max_blocks);
        var weights: [256 * max_blocks]u8 align(16) = undefined;
        return self.row1.call(row, x.q, x.d, x.sums, blocks, &grids.iq1s_grid, &weights);
    }

    pub fn iq2(self: *const Kernels, row: [*]const u8, x: Input, blocks: usize) f32 {
        std.debug.assert(blocks <= max_blocks);
        var weights: [256 * max_blocks]u8 align(16) = undefined;
        return self.row2.call(row, x.q, x.d, blocks, &grids.iq2xxs_grid, &sign_masks, &weights);
    }

    pub fn four(self: *const Kernels, rows: [*]const u8, x: Input, blocks: usize, out: *[4]f32) void {
        self.planes.call(rows, x.q, x.d, x.sums, blocks, out);
    }
};

/// All bits of a byte are set where the sign is negative.
const sign_masks: [128]u64 = build: {
    @setEvalBranchQuota(20_000);
    var out: [128]u64 = undefined;
    for (&out, 0..) |*mask, i| {
        var bytes: [8]u8 = undefined;
        for (&bytes, grids.kmask_iq2xs) |*b, bit| b.* = if (grids.ksigns_iq2xs[i] & bit != 0) 255 else 0;
        mask.* = @bitCast(bytes);
    }
    break :build out;
};

/// Copies the eight bytes of entry `index` of `table`.
fn entry(b: B, table: V, index: V) !V {
    return b.load(b.size, try b.index(table, try b.cast(b.size, index), 8), 0);
}

/// Both row kernels decode the whole row into `weights` first. A vector load that spans stores
/// from just before has to wait for them, and at the length of a row they are done.
fn buildRow1(gpa: std.mem.Allocator, cache: Cache) !Row1 {
    var f = ir.function.Function.init(gpa);
    defer f.deinit();
    var b = try B.init(&f);
    const row = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const sums = try b.arg(b.ptr);
    const blocks = try b.arg(b.size);
    const table = try b.arg(b.ptr);
    const weights = try b.arg(b.ptr);

    const first = try b.begin(blocks, &.{});
    const from = try b.index(row, first.i, stored_block);
    const to = try b.index(weights, first.i, 256);
    for (0..8) |g| {
        const high = try b.cast(b.int, try b.load(b.short, from, 34 + 2 * g));
        for (0..4) |k| {
            const low = try b.cast(b.int, try b.load(b.byte, from, 2 + 4 * g + k));
            const id = try b.bin(.bit_or, low, try b.imm(.shl, try b.field(high, 3 * k, 7), 8));
            try b.store(try entry(b, table, id), to, 32 * g + 8 * k);
        }
    }
    try b.end(first, 1, &.{});

    const zero = try b.splat(b.vi, try b.icon(b.int, 0));
    var total = [1]V{try b.num(0)};
    const l = try b.begin(blocks, &total);
    const w = try b.index(row, l.i, stored_block);
    const codes = try b.index(weights, l.i, 256);
    const x = try b.index(q, l.i, 256);
    const dx = try b.index(d, l.i, 32);
    const sx = try b.index(sums, l.i, 32);
    var inner = try b.num(0);
    for (0..8) |g| {
        const high = try b.cast(b.int, try b.load(b.short, w, 34 + 2 * g));
        const dots = try b.imm(.shl, try dotGroup(b, zero, codes, x, g), 6);
        // The codebook adds an eighth to each weight, or takes it away when the top bit is set.
        const sign = try b.imm(.sub, try b.imm(.shl, try b.imm(.shr, high, 15), 1), 1);
        const shift = try b.mul(try b.load(b.int, sx, 4 * g), sign);
        const size = try b.imm(.add, try b.imm(.shl, try b.field(high, 12, 7), 1), 1);
        const value = try b.mul(try b.bin(.sub, dots, shift), size);
        inner = try b.add(inner, try b.mul(try b.cast(b.float, value), try b.load(b.float, dx, 4 * g)));
    }
    const scale = try b.mul(try b.halfScale(w, 0), try b.num(1.0 / 64.0));
    total[0] = try b.add(total[0], try b.mul(inner, scale));
    try b.end(l, 1, &total);
    b.ret(total[0]);
    return b.compile(Row1, cache);
}

fn dotGroup(b: B, zero: V, codes: V, x: V, g: usize) !V {
    var acc = zero;
    for ([_]usize{ 32 * g, 32 * g + 16 }) |at| acc = try b.dot(acc, try b.load(b.vs, codes, at), try b.load(b.vs, x, at));
    return b.f.appendReduce(b.bb, .add, acc);
}

fn buildRow2(gpa: std.mem.Allocator, cache: Cache) !Row2 {
    var f = ir.function.Function.init(gpa);
    defer f.deinit();
    var b = try B.init(&f);
    const row = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const blocks = try b.arg(b.size);
    const table = try b.arg(b.ptr);
    const masks = try b.arg(b.ptr);
    const weights = try b.arg(b.ptr);

    const ones = try b.icon(b.size, 0x0101010101010101);
    const first = try b.begin(blocks, &.{});
    const from = try b.index(row, first.i, 66);
    const to = try b.index(weights, first.i, 256);
    for (0..8) |g| {
        const high = try b.load(b.int, from, 6 + 8 * g);
        for (0..4) |k| {
            const sizes = try entry(b, table, try b.cast(b.int, try b.load(b.byte, from, 2 + 8 * g + k)));
            const mask = try entry(b, masks, try b.field(high, 7 * k, 127));
            // Flipping the bits and adding one negates. No size is zero, so no byte carries over.
            const flipped = try b.bin(.bit_xor, sizes, mask);
            try b.store(try b.add(flipped, try b.bin(.bit_and, mask, ones)), to, 32 * g + 8 * k);
        }
    }
    try b.end(first, 1, &.{});

    const zero = try b.splat(b.vi, try b.icon(b.int, 0));
    var total = [1]V{try b.num(0)};
    const l = try b.begin(blocks, &total);
    const w = try b.index(row, l.i, 66);
    const codes = try b.index(weights, l.i, 256);
    const x = try b.index(q, l.i, 256);
    const dx = try b.index(d, l.i, 32);
    var inner = try b.num(0);
    for (0..8) |g| {
        const high = try b.load(b.int, w, 6 + 8 * g);
        const size = try b.imm(.add, try b.imm(.shl, try b.field(high, 28, 15), 1), 1);
        const value = try b.mul(try dotGroup(b, zero, codes, x, g), size);
        inner = try b.add(inner, try b.mul(try b.cast(b.float, value), try b.load(b.float, dx, 4 * g)));
    }
    const scale = try b.mul(try b.halfScale(w, 0), try b.num(0.125));
    total[0] = try b.add(total[0], try b.mul(inner, scale));
    try b.end(l, 1, &total);
    b.ret(total[0]);
    return b.compile(Row2, cache);
}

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

const columns = 512;

fn sample(random: std.Random, comptime bytes: usize, rows: *[4 * columns / 256 * bytes]u8) void {
    random.bytes(rows);
    for (0..rows.len / bytes) |b| {
        const scale: f16 = @floatCast(random.float(f32) * 0.01 + 0.001);
        rows[b * bytes ..][0..2].* = @bitCast(scale);
    }
}

test "the low bit kernels give the product of the decoded weights" {
    var kernels = try Kernels.init(std.testing.allocator, null) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var prng = std.Random.DefaultPrng.init(61);
    const random = prng.random();
    var q: [columns]i8 = undefined;
    var d: [columns / 32]f32 = undefined;
    var sums: [columns / 32]i32 = undefined;
    var stored1: [4 * columns / 256 * stored_block]u8 = undefined;
    var stored2: [4 * columns / 256 * 66]u8 = undefined;
    var four: [columns / 256 * packed_block]u8 = undefined;
    for (0..20) |_| {
        for (&q) |*v| v.* = random.intRangeAtMost(i8, -127, 127);
        for (&d) |*v| v.* = random.float(f32);
        for (&sums, 0..) |*s, g| {
            s.* = 0;
            for (q[32 * g ..][0..32]) |v| s.* += 8 * @as(i32, v);
        }
        const x: Input = .{ .q = &q, .d = &d, .sums = &sums };
        sample(random, stored_block, &stored1);
        sample(random, 66, &stored2);
        packRows(&four, &stored1);
        var tiled: [4]f32 = undefined;
        kernels.four(&four, x, columns / 256, &tiled);
        for (0..4) |r| {
            const row1 = stored1[r * stored1.len / 4 ..][0 .. stored1.len / 4];
            const row2 = stored2[r * stored2.len / 4 ..][0 .. stored2.len / 4];
            const want1 = try expected(.iq1_s, row1, &q, &d);
            try std.testing.expectApproxEqAbs(want1, kernels.iq1(row1.ptr, x, columns / 256), 1e-3);
            try std.testing.expectApproxEqAbs(want1, tiled[r], 1e-3);
            try std.testing.expectApproxEqAbs(try expected(.iq2_xxs, row2, &q, &d), kernels.iq2(row2.ptr, x, columns / 256), 1e-2);
        }
    }
}

fn expected(kind: quant.QuantType, row: []const u8, q: *const [columns]i8, d: *const [columns / 32]f32) !f32 {
    var weights: [columns]f32 = undefined;
    try quant.dequantize(kind, row, &weights);
    var sum: f64 = 0;
    for (weights, q, 0..) |w, v, i| sum += @as(f64, w) * @as(f64, @floatFromInt(v)) * d[i / 32];
    return @floatCast(sum);
}
