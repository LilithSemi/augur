//! Integer MXFP4 expert math. The activation is quantized once to 8 bit values with a scale per
//! block of 32, and a row of the expert matrix is dotted with it by signed 8 bit dot products over
//! the decoded nibbles. All kernels are Vulcan IR compiled by Anvil for the host.
const std = @import("std");
const ir = @import("vulcan-ir");
const anvil = @import("anvil");
const B = @import("host_ir.zig");
const V = ir.function.Value;
const HostKernel = anvil.native.HostKernel;

/// Four rows of one expert matrix against one activation. The arguments are the packed
/// weights, the block scale bytes, the quantized activation, its scales, the block count, the
/// nibble table, the scale table and the four results.
pub const Dot = HostKernel(*const fn ([*]const u8, [*]const u8, [*]const i8, [*]const f32, usize, [*]const i8, [*]const f32, [*]f32) callconv(.c) void);

/// The activations of a `Many` call.
pub fn Activations(comptime acts: usize) type {
    return extern struct {
        q: [acts][*]const i8,
        d: [acts][*]const f32,
        out: [acts][*]f32,
        blocks: usize,
    };
}

/// Four rows against `acts` activations, reading the weights once.
pub fn Many(comptime acts: usize) type {
    return HostKernel(*const fn ([*]const u8, [*]const u8, *const Activations(acts), [*]const i8, [*]const f32) callconv(.c) void);
}

pub const Quantize = HostKernel(*const fn ([*]const f32, [*]i8, [*]f32, usize, [*]const u8) callconv(.c) void);

pub const table = [16]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
pub const swap = [16]u8{ 1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14 };
pub const scales: [256]f32 = blk: {
    var s: [256]f32 = undefined;
    for (&s, 0..) |*v, i| v.* = @bitCast(@as(u32, switch (i) {
        0 => 1 << 21,
        1 => 1 << 22,
        255 => 0x7fc00000,
        else => (i - 1) << 23,
    }));
    break :blk s;
};

/// Values per quantization block, and the row alignment of every slice of work.
pub const block = 32;

pub fn buildDot(a: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !Dot {
    var f = ir.function.Function.init(a);
    defer f.deinit();
    var b = try B.init(&f);
    const weights = try b.arg(b.ptr);
    const exp = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const n = try b.arg(b.size);
    const lut = try b.arg(b.ptr);
    const half = try b.arg(b.ptr);
    const out = try b.arg(b.ptr);
    const codes = try b.load(b.vs, lut, 0);
    const iz = try b.splat(b.vi, try b.icon(b.int, 0));
    var rows: [4]V = undefined;
    var es: [4]V = undefined;
    for (0..4) |r| {
        rows[r] = if (r == 0) weights else try b.index(rows[r - 1], n, 16);
        es[r] = if (r == 0) exp else try b.index(es[r - 1], n, 1);
    }
    var sums: [4]V = @splat(try b.splat(b.vf, try b.num(0)));
    const loop = try b.begin(n, &sums);
    const act = try b.index(q, loop.i, 32);
    const lo = try b.load(b.vs, act, 0);
    const hi = try b.load(b.vs, act, 16);
    const dx = try b.load(b.float, try b.index(d, loop.i, 4), 0);
    for (0..4) |r| {
        const w = try b.load(b.vb, try b.index(rows[r], loop.i, 16), 0);
        const e = try b.cast(b.size, try b.load(b.byte, try b.index(es[r], loop.i, 1), 0));
        const sw = try b.load(b.float, try b.index(half, e, 4), 0);
        const x = try f.appendLookup16(b.bb, codes, try b.imm(.bit_and, w, 15));
        const y = try f.appendLookup16(b.bb, codes, try b.imm(.shr, w, 4));
        const dots = try b.dot(try b.dot(iz, x, lo), y, hi);
        const factor = try b.splat(b.vf, try b.mul(dx, sw));
        sums[r] = try b.add(sums[r], try b.mul(try b.cast(b.vf, dots), factor));
    }
    try b.end(loop, 1, &sums);
    for (sums, 0..) |sum, r| try b.store(try f.appendReduce(b.bb, .add, sum), out, r * 4);
    b.ret(null);
    return b.compile(Dot, cache);
}

/// The same arithmetic for `acts` activations. Each activation sums its rows in the order of
/// `buildDot`, so its results equal the single kernel's.
pub fn buildMany(a: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache, comptime acts: usize) !Many(acts) {
    const Args = Activations(acts);
    var f = ir.function.Function.init(a);
    defer f.deinit();
    var b = try B.init(&f);
    const weights = try b.arg(b.ptr);
    const exp = try b.arg(b.ptr);
    const args = try b.arg(b.ptr);
    const lut = try b.arg(b.ptr);
    const half = try b.arg(b.ptr);
    const n = try b.load(b.size, args, @offsetOf(Args, "blocks"));
    var q: [acts]V = undefined;
    var d: [acts]V = undefined;
    var out: [acts]V = undefined;
    for (0..acts) |v| {
        q[v] = try b.load(b.ptr, args, @offsetOf(Args, "q") + 8 * v);
        d[v] = try b.load(b.ptr, args, @offsetOf(Args, "d") + 8 * v);
        out[v] = try b.load(b.ptr, args, @offsetOf(Args, "out") + 8 * v);
    }
    const codes = try b.load(b.vs, lut, 0);
    const iz = try b.splat(b.vi, try b.icon(b.int, 0));
    var rows: [4]V = undefined;
    var es: [4]V = undefined;
    for (0..4) |r| {
        rows[r] = if (r == 0) weights else try b.index(rows[r - 1], n, 16);
        es[r] = if (r == 0) exp else try b.index(es[r - 1], n, 1);
    }
    var sums: [4 * acts]V = @splat(try b.splat(b.vf, try b.num(0)));
    const loop = try b.begin(n, &sums);
    var lo: [acts]V = undefined;
    var hi: [acts]V = undefined;
    var dx: [acts]V = undefined;
    for (0..acts) |v| {
        const act = try b.index(q[v], loop.i, 32);
        lo[v] = try b.load(b.vs, act, 0);
        hi[v] = try b.load(b.vs, act, 16);
        dx[v] = try b.load(b.float, try b.index(d[v], loop.i, 4), 0);
    }
    for (0..4) |r| {
        const w = try b.load(b.vb, try b.index(rows[r], loop.i, 16), 0);
        const e = try b.cast(b.size, try b.load(b.byte, try b.index(es[r], loop.i, 1), 0));
        const sw = try b.load(b.float, try b.index(half, e, 4), 0);
        const x = try f.appendLookup16(b.bb, codes, try b.imm(.bit_and, w, 15));
        const y = try f.appendLookup16(b.bb, codes, try b.imm(.shr, w, 4));
        for (0..acts) |v| {
            const dots = try b.dot(try b.dot(iz, x, lo[v]), y, hi[v]);
            const factor = try b.splat(b.vf, try b.mul(dx[v], sw));
            sums[v * 4 + r] = try b.add(sums[v * 4 + r], try b.mul(try b.cast(b.vf, dots), factor));
        }
    }
    try b.end(loop, 1, &sums);
    for (0..acts) |v| {
        for (0..4) |r| try b.store(try f.appendReduce(b.bb, .add, sums[v * 4 + r]), out[v], r * 4);
    }
    b.ret(null);
    return b.compile(Many(acts), cache);
}

/// Copies four rows of `blocks` blocks each. Every block of the copy has 64 bytes of weights,
/// where four bytes of each row take turns, and one scale byte of each row.
pub fn interleave(to: []u8, to_scales: []u8, from: []const u8, from_scales: []const u8, blocks: usize) void {
    for (0..blocks) |b| for (0..4) |row| {
        const at = row * blocks + b;
        for (0..4) |j| to[b * 64 + j * 16 + row * 4 ..][0..4].* = from[at * 16 + j * 4 ..][0..4].*;
        to_scales[b * 4 + row] = from_scales[at];
    };
}

/// Four rows in the layout of `interleave` against `acts` activations. The last two arguments
/// are `table` and `widen`.
pub fn Quad(comptime acts: usize) type {
    return HostKernel(*const fn ([*]const u8, [*]const u8, *const Activations(acts), [*]const i8, [*]const u8) callconv(.c) void);
}

/// Moves the scale bytes of four rows to the top bytes of four words.
pub const widen = [16]u8{ 255, 255, 255, 0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3 };

/// A block scale is 2^(byte - 128). The shifted byte gives twice that, so the sums are halved.
/// Byte 0 counts as zero.
pub fn buildQuad(a: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache, comptime acts: usize) !Quad(acts) {
    const Args = Activations(acts);
    var f = ir.function.Function.init(a);
    defer f.deinit();
    var b = try B.init(&f);
    const weights = try b.arg(b.ptr);
    const exps = try b.arg(b.ptr);
    const args = try b.arg(b.ptr);
    const codes = try b.load(b.vs, try b.arg(b.ptr), 0);
    const spread = try b.load(b.vb, try b.arg(b.ptr), 0);
    const word = try f.types.intern(.{ .int = .{ .bits = 32, .signedness = .unsigned } });
    const words = try f.types.intern(.{ .vector = .{ .len = 4, .elem = word } });
    const n = try b.load(b.size, args, @offsetOf(Args, "blocks"));
    var q: [acts]V = undefined;
    var d: [acts]V = undefined;
    var out: [acts]V = undefined;
    for (0..acts) |v| {
        q[v] = try b.load(b.ptr, args, @offsetOf(Args, "q") + 8 * v);
        d[v] = try b.load(b.ptr, args, @offsetOf(Args, "d") + 8 * v);
        out[v] = try b.load(b.ptr, args, @offsetOf(Args, "out") + 8 * v);
    }
    const iz = try b.splat(b.vi, try b.icon(b.int, 0));
    var sums: [acts]V = @splat(try b.splat(b.vf, try b.num(0)));
    const loop = try b.begin(n, &sums);
    const w = try b.index(weights, loop.i, 64);
    const four = try b.load(word, try b.index(exps, loop.i, 4), 0);
    const high = try f.appendLookup16(b.bb, try b.bits(b.vb, try b.splat(words, four)), spread);
    const sw = try b.bits(b.vf, try b.imm(.shr, try b.bits(words, high), 1));
    var lo: [acts]V = undefined;
    var hi: [acts]V = undefined;
    var dots: [acts]V = @splat(iz);
    for (0..acts) |v| {
        const act = try b.index(q[v], loop.i, 32);
        lo[v] = try b.load(b.vs, act, 0);
        hi[v] = try b.load(b.vs, act, 16);
    }
    for (0..4) |j| {
        const v4 = try b.load(b.vb, w, 16 * j);
        const x = try f.appendLookup16(b.bb, codes, try b.imm(.bit_and, v4, 15));
        const y = try f.appendLookup16(b.bb, codes, try b.imm(.shr, v4, 4));
        for (0..acts) |v| {
            dots[v] = try f.appendDotLane(b.bb, dots[v], x, lo[v], @intCast(j));
            dots[v] = try f.appendDotLane(b.bb, dots[v], y, hi[v], @intCast(j));
        }
    }
    for (0..acts) |v| {
        const factor = try b.mul(sw, try b.broadcast(try b.index(d[v], loop.i, 4), 0));
        sums[v] = try b.add(sums[v], try b.mul(try b.cast(b.vf, dots[v]), factor));
    }
    try b.end(loop, 1, &sums);
    const half = try b.splat(b.vf, try b.num(0.5));
    for (0..acts) |v| try b.store(try b.mul(sums[v], half), out[v], 0);
    b.ret(null);
    return b.compile(Quad(acts), cache);
}

pub fn buildQuantize(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !Quantize {
    var f = ir.function.Function.init(allocator);
    defer f.deinit();
    var b = try B.init(&f);
    const x = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const blocks = try b.arg(b.size);
    const perm = try b.load(b.vb, try b.arg(b.ptr), 0);
    var packed_q: [2]V = undefined;
    const zero = try b.num(0);
    const one = try b.num(1);
    const max = try b.num(127);
    const i16_t = try f.types.intern(.{ .int = .{ .bits = 16, .signedness = .signed } });
    const halves = try f.types.intern(.{ .vector = .{ .len = 8, .elem = i16_t } });
    const l = try b.begin(blocks, &.{});
    const src = try b.index(x, l.i, 128);
    const dst = try b.index(q, l.i, 32);
    var values: [8]V = undefined;
    var peaks: [8]V = undefined;
    for (&values, &peaks, 0..) |*v, *p, i| {
        v.* = try b.load(b.vf, src, 16 * i);
        p.* = try f.appendLaneOp(b.bb, b.vf, .abs, &.{v.*});
    }
    for ([_]usize{ 4, 2, 1 }) |count| {
        for (0..count) |i| peaks[i] = try f.appendLaneOp(b.bb, b.vf, .max, &.{ peaks[2 * i], peaks[2 * i + 1] });
    }
    const peak = try f.appendLaneOp(b.bb, b.float, .reduce_max, &.{peaks[0]});
    const scale = try b.bin(.div, peak, max);
    try b.store(scale, try b.index(d, l.i, 4), 0);
    const inv = try b.bin(.div, one, try b.choose(.gt, scale, zero, scale, one));
    const factor = try b.splat(b.vf, inv);
    for (0..2) |part| {
        var words: [4]V = undefined;
        for (&words, 0..) |*w, i| {
            const scaled = try b.mul(values[4 * part + i], factor);
            w.* = try f.appendLaneOp(b.bb, b.vi, .round_away, &.{scaled});
        }
        const lo = try f.appendLaneOp(b.bb, halves, .narrow, words[0..2]);
        const hi = try f.appendLaneOp(b.bb, halves, .narrow, words[2..4]);
        packed_q[part] = try f.appendLaneOp(b.bb, b.vs, .narrow, &.{ lo, hi });
    }
    var even: [2]V = undefined;
    var odd: [2]V = undefined;
    for (0..2) |i| {
        even[i] = try b.bits(halves, packed_q[i]);
        odd[i] = try b.bits(halves, try f.appendLookup16(b.bb, packed_q[i], perm));
    }
    try b.store(try f.appendLaneOp(b.bb, b.vs, .narrow, &even), dst, 0);
    try b.store(try f.appendLaneOp(b.bb, b.vs, .narrow, &odd), dst, 16);
    try b.end(l, 1, &.{});
    b.ret(null);
    return b.compile(Quantize, cache);
}

/// The compiled kernels. They hold no per call state, so one set serves every thread.
pub const Kernels = struct {
    dot: Dot,
    quantize: Quantize,
    two: Many(2),
    three: Many(3),
    /// For the rows of `interleave`.
    quad: struct { Quad(1), Quad(2), Quad(3), Quad(4) },

    pub fn init(a: std.mem.Allocator) !Kernels {
        var dot = try buildDot(a, null);
        errdefer dot.deinit();
        var quantize = try buildQuantize(a, null);
        errdefer quantize.deinit();
        var two = try buildMany(a, null, 2);
        errdefer two.deinit();
        var three = try buildMany(a, null, 3);
        errdefer three.deinit();
        var self = Kernels{ .dot = dot, .quantize = quantize, .two = two, .three = three, .quad = undefined };
        var made: usize = 0;
        errdefer inline for (&self.quad, 0..) |*kernel, i| {
            if (i < made) kernel.deinit();
        };
        inline for (&self.quad, 1..) |*kernel, acts| {
            kernel.* = try buildQuad(a, null, acts);
            made += 1;
        }
        return self;
    }

    pub fn deinit(self: *Kernels) void {
        inline for (&self.quad) |*kernel| kernel.deinit();
        self.three.deinit();
        self.two.deinit();
        self.quantize.deinit();
        self.dot.deinit();
    }
};
