//! Matrix times vector for MXFP4 expert matrices. A row holds two e2m1 values per byte, low
//! nibble first, with one e8m0 scale byte per 32 values. Weight and scale data may start at
//! any byte offset.

const std = @import("std");
const builtin = @import("builtin");
const augur_weights = @import("augur-weights");
const Context = @import("Context.zig").Context;
const ops = @import("ops.zig");

const Mxfp4 = augur_weights.Mxfp4;

pub const Error = Mxfp4.Error;
pub const ExpertView = Mxfp4.ExpertView;

const block = 32;
const block_bytes = block / 2;
const wide = 8;
const W = @Vector(wide, f32);
const accumulators = 4;
const parallel_floor = 1 << 15;

/// The e2m1 values times two, so every entry fits an i8.
const code_table: @Vector(16, i8) = .{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

/// Half of the e8m0 scale for each byte. The factor of one half undoes the doubled codes.
/// Byte 0 is 2^-127, byte 255 is NaN.
const half_scale: [256]f32 = blk: {
    var table: [256]f32 = undefined;
    for (&table, 0..) |*slot, byte| {
        const bits: u32 = switch (byte) {
            0 => 1 << 21,
            1 => 1 << 22,
            255 => 0x7fc00000,
            else => @as(u32, byte - 1) << 23,
        };
        slot.* = @bitCast(bits);
    }
    break :blk table;
};

inline fn lookup16(index: @Vector(16, u8)) @Vector(16, i8) {
    if (comptime builtin.target.cpu.arch == .aarch64) {
        return asm ("tbl %[out].16b, {%[tab].16b}, %[idx].16b"
            : [out] "=w" (-> @Vector(16, i8)),
            : [tab] "w" (code_table),
              [idx] "w" (index),
        );
    }

    const codes: [16]i8 = code_table;
    const raw: [16]u8 = index;
    var out: [16]i8 = undefined;
    for (&out, raw) |*slot, at| slot.* = codes[at & 0xf];
    return out;
}

fn interleaveMask(comptime k: usize) @Vector(wide, i32) {
    var mask: [wide]i32 = undefined;
    for (0..wide / 2) |i| {
        mask[2 * i] = @intCast(wide / 2 * k + i);
        mask[2 * i + 1] = ~@as(i32, @intCast(wide / 2 * k + i));
    }
    return mask;
}

/// The 32 doubled codes of one block, in element order, as four vectors of eight.
inline fn decodeBlock(bytes: *const [block_bytes]u8) [4]W {
    const raw: @Vector(16, u8) = bytes.*;
    const low = lookup16(raw & @as(@Vector(16, u8), @splat(0xf)));
    const high = lookup16(raw >> @as(@Vector(16, u3), @splat(4)));
    var out: [4]W = undefined;
    inline for (&out, 0..) |*slot, k| {
        slot.* = @floatFromInt(@shuffle(i8, low, high, interleaveMask(k)));
    }
    return out;
}

/// Adds the product of one decoded block with `x` into `acc`, scaled by the block scale.
inline fn accumulate(acc: *W, q: [4]W, x: *const [block]f32, scale: u8) void {
    var p = q[0] * @as(W, x[0..wide].*);
    inline for (1..4) |k| p = @mulAdd(W, q[k], x[k * wide ..][0..wide].*, p);
    acc.* = @mulAdd(W, p, @splat(half_scale[scale]), acc.*);
}

inline fn total(acc: [accumulators]W) f32 {
    var sum: f32 = 0;
    inline for (acc) |a| sum += @reduce(.Add, a);
    return sum;
}

fn dotRow(row: []const u8, scales: []const u8, x: []const f32) f32 {
    const blocks = x.len / block;
    var acc: [accumulators]W = @splat(@splat(0));
    var b: usize = 0;
    while (b + accumulators <= blocks) : (b += accumulators) {
        inline for (&acc, 0..) |*a, j| {
            const at = b + j;
            const q = decodeBlock(row[at * block_bytes ..][0..block_bytes]);
            accumulate(a, q, x[at * block ..][0..block], scales[at]);
        }
    }
    while (b < blocks) : (b += 1) {
        const q = decodeBlock(row[b * block_bytes ..][0..block_bytes]);
        accumulate(&acc[0], q, x[b * block ..][0..block], scales[b]);
    }
    return total(acc);
}

fn decodeRow(row: []const u8, out: []f32) void {
    for (0..out.len / block) |b| {
        const q = decodeBlock(row[b * block_bytes ..][0..block_bytes]);
        inline for (q, 0..) |v, k| out[b * block + k * wide ..][0..wide].* = v;
    }
}

/// The same sums in the same order as `dotRow`, over a row that is already decoded.
fn dotDecoded(decoded: []const f32, scales: []const u8, x: []const f32) f32 {
    const blocks = x.len / block;
    var acc: [accumulators]W = @splat(@splat(0));
    var b: usize = 0;
    while (b + accumulators <= blocks) : (b += accumulators) {
        inline for (&acc, 0..) |*a, j| {
            const at = b + j;
            accumulate(a, loadDecoded(decoded, at), x[at * block ..][0..block], scales[at]);
        }
    }
    while (b < blocks) : (b += 1) {
        accumulate(&acc[0], loadDecoded(decoded, b), x[b * block ..][0..block], scales[b]);
    }
    return total(acc);
}

inline fn loadDecoded(decoded: []const f32, at: usize) [4]W {
    var q: [4]W = undefined;
    inline for (&q, 0..) |*slot, k| slot.* = decoded[at * block + k * wide ..][0..wide].*;
    return q;
}

/// Number of ways a call takes. A scratch shorter than `cols` per way lowers it, down to one.
pub fn waysFor(exec: *const Context, rows: usize, cols: usize, scratch_len: usize) usize {
    const n = @min(exec.workers(), scratch_len / cols, rows);
    return if (n <= 1 or rows * cols < parallel_floor) 1 else n;
}

fn check(view: ExpertView, rows: usize, cols: usize) Error!void {
    if (cols == 0 or cols % block != 0) return error.Malformed;
    if (view.w.data.len < rows * (cols / 2)) return error.BufferTooSmall;
    if (view.scale.data.len < rows * (cols / block)) return error.BufferTooSmall;
}

const Chunk = struct {
    out: []f32,
    weight: []const u8,
    scales: []const u8,
    cols: usize,
    x: []const f32,

    fn rowRange(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *Chunk = @ptrCast(@alignCast(ctx));
        const row_bytes = self.cols / 2;
        const row_scales = self.cols / block;
        for (first..last) |r| {
            self.out[r] = dotRow(
                self.weight[r * row_bytes ..][0..row_bytes],
                self.scales[r * row_scales ..][0..row_scales],
                self.x,
            );
        }
    }
};

/// `out[r]` is the dot of decoded row `r` with `x`. A scale byte of 255 makes its row NaN.
/// `scratch` only sets the width: give it `scratchLen(exec, cols)` floats to use every way.
pub fn gemv(
    exec: *const Context,
    out: []f32,
    view: ExpertView,
    rows: usize,
    cols: usize,
    x: []const f32,
    scratch: []f32,
) Error!void {
    try check(view, rows, cols);
    if (x.len != cols or out.len < rows) return error.Malformed;

    var chunk = Chunk{
        .out = out,
        .weight = view.w.data,
        .scales = view.scale.data,
        .cols = cols,
        .x = x,
    };
    const n = waysFor(exec, rows, cols, scratch.len);
    if (n == 1) {
        Chunk.rowRange(&chunk, 0, rows, 0);
        return;
    }
    exec.run(rows, n, &chunk, Chunk.rowRange);
}

/// Fills `out[first..last]` on the calling thread. Each row equals the same row of `gemv`.
pub fn gemvRows(
    out: []f32,
    view: ExpertView,
    cols: usize,
    x: []const f32,
    first: usize,
    last: usize,
) Error!void {
    try check(view, last, cols);
    if (x.len != cols or first > last or out.len < last) return error.Malformed;
    var chunk = Chunk{
        .out = out,
        .weight = view.w.data,
        .scales = view.scale.data,
        .cols = cols,
        .x = x,
    };
    Chunk.rowRange(&chunk, first, last, 0);
}

const BatchChunk = struct {
    outs: []const []f32,
    weight: []const u8,
    scales: []const u8,
    cols: usize,
    xs: []const []const f32,
    scratch: []f32,

    fn rowRange(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *BatchChunk = @ptrCast(@alignCast(ctx));
        const row_bytes = self.cols / 2;
        const row_scales = self.cols / block;
        const decoded = self.scratch[slot * self.cols ..][0..self.cols];
        for (first..last) |r| {
            decodeRow(self.weight[r * row_bytes ..][0..row_bytes], decoded);
            const scales = self.scales[r * row_scales ..][0..row_scales];
            for (self.outs, self.xs) |out, x| out[r] = dotDecoded(decoded, scales, x);
        }
    }
};

/// Decodes each row once and dots it with every activation. `scratch` holds one decoded row
/// per way, so it needs `scratchLen(exec, cols)` floats to use every way.
pub fn gemvBatch(
    exec: *const Context,
    outs: []const []f32,
    view: ExpertView,
    rows: usize,
    cols: usize,
    xs: []const []const f32,
    scratch: []f32,
) Error!void {
    try check(view, rows, cols);
    if (outs.len != xs.len or scratch.len < cols) return error.Malformed;
    for (outs, xs) |out, x| {
        if (x.len != cols or out.len < rows) return error.Malformed;
    }

    var chunk = BatchChunk{
        .outs = outs,
        .weight = view.w.data,
        .scales = view.scale.data,
        .cols = cols,
        .xs = xs,
        .scratch = scratch,
    };
    const n = waysFor(exec, rows, cols, scratch.len);
    if (n == 1) {
        BatchChunk.rowRange(&chunk, 0, rows, 0);
        return;
    }
    exec.run(rows, n, &chunk, BatchChunk.rowRange);
}

/// Floats of scratch that let a call use every way.
pub fn scratchLen(exec: *const Context, cols: usize) usize {
    return cols * exec.workers();
}

/// One expert, `w2 @ act(w1 @ x)`. `hidden_buf` holds the w1 rows, `scratch` is sized for the
/// wider of the two matrices.
pub fn expert(
    exec: *const Context,
    out_y: []f32,
    w1: ExpertView,
    w2: ExpertView,
    x: []const f32,
    hidden_buf: []f32,
    scratch: []f32,
) Error!void {
    if (w1.cols() != x.len or w1.rows() != hidden_buf.len) return error.Malformed;
    if (w2.cols() != hidden_buf.len or w2.rows() != out_y.len) return error.Malformed;
    try gemv(exec, hidden_buf, w1, w1.rows(), w1.cols(), x, scratch);
    ops.reluSquaredClamp(hidden_buf, hidden_buf);
    try gemv(exec, out_y, w2, w2.rows(), w2.cols(), hidden_buf, scratch);
}
