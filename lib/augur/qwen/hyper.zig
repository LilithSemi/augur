//! Hyper connections of Qwen3.8-Flash-Next. The residual holds a few streams side by side. Before
//! a block, a low rank network turns the normed streams into one block input and one write gain
//! for each stream. After the block, the output is added to every stream with its gain.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv = @import("../gemv.zig");
const Context = @import("../Context.zig").Context;
const config_mod = @import("Config.zig");
const loader = @import("loader.zig");
const kernel = @import("kernel.zig");
pub const int8 = @import("int8.zig");

const Tensor = augur_weights.Tensor;
const Vec = kernel.Vec;
const lanes = kernel.lanes;

pub const Error = augur_weights.Error;

/// Most rows in one call.
pub const max_rows = 32;

/// Elements of one stream that one pool range handles.
const block = 256;

pub const Shape = struct {
    streams: u32,
    /// Width of one stream, the same as the width of a block input.
    width: u32,
    rank: u32,
    eps: f32,

    pub fn fromConfig(c: config_mod.Config) Shape {
        return .{ .streams = c.streams, .width = c.hidden, .rank = c.hyper_rank, .eps = c.norm_eps };
    }

    pub fn flat(self: Shape) usize {
        return @as(usize, self.streams) * self.width;
    }

    /// Columns of the widest matrix that `read` projects, for the scratch of the products.
    pub fn scratchCols(self: Shape) usize {
        return self.flat();
    }

    /// Divides the pre activations. It is the stream count of the checkpoint.
    fn scale(self: Shape) f32 {
        return 1.0 / @as(f32, @floatFromInt(self.streams));
    }
};

/// Room for the rows of one call.
/// Ranges of the columns that the tiles of the wide input are cut into, at most.
const max_kparts = 3;

/// The parts of a packed read that `Prof` counts for each thread.
pub const Stage = enum { update, sumsq, norm, quantize, wait_update, wait_streams, down, scatter, wait_wide, silu, gate, up, post, total };
const stage_count = 14;

/// Time that each thread of a packed read spends in each part, added up over the reads.
pub const Prof = struct {
    ns: [64][stage_count]u64 = @splat(@splat(0)),
};

fn clockNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const Batch = struct {
    /// Set by a timing program.
    prof: ?*Prof = null,
    /// Sums of the ranges of the columns of the wide input: `[range][tile][row]`.
    wide_sums: []int8.F8 = &.{},
    shape: Shape,
    width: usize,
    normed: [][]f32,
    low: [][]f32,
    gate: [][]f32,
    raw_inject: [][]f32,
    views: [][]f32,
    ins: [][]const f32,
    /// The normed streams as 8 bit blocks, for the packed products. Every stream starts at a block.
    acts: int8.Acts,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!Batch {
        if (width == 0 or width > max_rows or shape.streams == 0 or shape.width == 0 or shape.rank == 0) return error.Malformed;
        var self: Batch = .{ .shape = shape, .width = width, .normed = &.{}, .low = &.{}, .gate = &.{}, .raw_inject = &.{}, .views = &.{}, .ins = &.{}, .acts = .{ .kp = 0, .hi = &.{}, .lo = &.{}, .scale = &.{}, .hi_bias = &.{}, .lo_bias = &.{} } };
        errdefer self.free(gpa);
        self.normed = try rows(gpa, width, shape.flat());
        self.low = try rows(gpa, width, shape.rank);
        self.gate = try rows(gpa, width, shape.flat());
        self.raw_inject = try rows(gpa, width, shape.streams);
        self.views = try gpa.alloc([]f32, width);
        self.ins = try gpa.alloc([]const f32, width);
        const kp = shape.streams * paddedWidth(shape.width);
        self.acts.kp = kp;
        self.acts.hi = try gpa.alloc(i8, width * kp);
        self.acts.lo = try gpa.alloc(i8, width * kp);
        self.acts.scale = try gpa.alloc(f32, width * kp / int8.block);
        self.acts.hi_bias = try gpa.alloc(i32, width * kp / int8.block);
        self.acts.lo_bias = try gpa.alloc(i32, width * kp / int8.block);
        self.wide_sums = try gpa.alloc(int8.F8, max_kparts * ((shape.rank + shape.streams + int8.tile_rows - 1) / int8.tile_rows) * width);
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        inline for (.{ "hi", "lo", "scale", "hi_bias", "lo_bias" }) |name| {
            const slice = @field(self.acts, name);
            if (slice.len > 0) gpa.free(slice);
        }
        if (self.wide_sums.len > 0) gpa.free(self.wide_sums);
        if (self.ins.len > 0) gpa.free(self.ins);
        if (self.views.len > 0) gpa.free(self.views);
        inline for (.{ "raw_inject", "gate", "low", "normed" }) |name| freeRows(gpa, @field(self, name));
        self.* = undefined;
    }

    fn rows(gpa: std.mem.Allocator, count: usize, len: usize) Error![][]f32 {
        const out = try gpa.alloc([]f32, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(f32, len);
            made += 1;
        }
        return out;
    }

    fn freeRows(gpa: std.mem.Allocator, out: [][]f32) void {
        if (out.len == 0) return;
        for (out) |row| gpa.free(row);
        gpa.free(out);
    }
};

/// `x * rsqrt(mean(x^2) + eps) * (1 + w)` for one stream.
pub fn normStream(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    const mean = kernel.sumSquares(x) / @as(f32, @floatFromInt(x.len));
    normPart(out, x, w, 1.0 / @sqrt(mean + eps));
}

/// `x * inv * (1 + w)`, where `inv` comes from the whole stream.
fn normPart(out: []f32, x: []const f32, w: []const f32, inv: f32) void {
    const one: Vec = @splat(1);
    const scale: Vec = @splat(inv);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) {
        const v: Vec = x[i..][0..lanes].*;
        const g: Vec = w[i..][0..lanes].*;
        out[i..][0..lanes].* = v * scale * (one + g);
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * inv * (1.0 + w[i]);
}

const Rows = struct {
    shape: Shape,
    norm: []const f32,
    res: []const []const f32,
    batch: *Batch,
    xs: []const []f32,
    inject: []const []f32,

    fn streamsRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Rows = @ptrCast(@alignCast(ctx));
        const w: usize = self.shape.width;
        for (first..last) |u| {
            const t = u / self.shape.streams;
            const s = u % self.shape.streams;
            normStream(self.batch.normed[t][s * w ..][0..w], self.res[t][s * w ..][0..w], self.norm[s * w ..][0..w], self.shape.eps);
        }
    }

    fn lowRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Rows = @ptrCast(@alignCast(ctx));
        const scale = self.shape.scale();
        for (first..last) |t| {
            for (self.batch.low[t]) |*v| v.* = kernel.silu(v.* * scale);
            if (self.inject.len != 0) for (self.inject[t], self.batch.raw_inject[t]) |*g, raw| {
                g.* = 2.0 * kernel.sigmoid(raw * scale);
            };
        }
    }

    fn mixRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Rows = @ptrCast(@alignCast(ctx));
        const w: usize = self.shape.width;
        const blocks = (w + block - 1) / block;
        const streams: usize = self.shape.streams;
        const inv_streams: f32 = 1.0 / @as(f32, @floatFromInt(streams));
        for (first..last) |u| {
            const t = u / blocks;
            const from = (u % blocks) * block;
            const to = @min(from + block, w);
            const out = self.xs[t][from..to];
            @memset(out, 0);
            for (0..streams) |s| {
                const gate = self.batch.gate[t][s * w + from ..][0 .. to - from];
                const n = self.batch.normed[t][s * w + from ..][0 .. to - from];
                var i: usize = 0;
                while (i + lanes <= out.len) : (i += lanes) {
                    const g = kernel.sigmoidVec(gate[i..][0..lanes].*);
                    out[i..][0..lanes].* = @as(Vec, out[i..][0..lanes].*) + g * @as(Vec, n[i..][0..lanes].*);
                }
                while (i < out.len) : (i += 1) out[i] += kernel.sigmoid(gate[i]) * n[i];
            }
            for (out) |*o| o.* *= inv_streams;
        }
    }
};

/// The block input of each row, and the write gain of each stream when `inject` is not empty.
/// `res[t]` is the residual of row `t`, `xs[t]` receives `width` values and `inject[t]` `streams`
/// values. Two products, both in one call each. The first one takes the low rank down matrix
/// and the gain matrix, which read the same input.
fn readParts(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    norm: []const f32,
    down: Tensor,
    up: Tensor,
    inject_matrix: ?Tensor,
    res: []const []const f32,
    xs: []const []f32,
    inject: []const []f32,
) Error!void {
    const n = res.len;
    if (n == 0 or n > batch.width or xs.len != n) return error.Malformed;
    if (inject_matrix != null and inject.len != n) return error.Malformed;
    const shape = batch.shape;
    for (res, xs) |r, x| if (r.len != shape.flat() or x.len != shape.width) return error.Malformed;

    var work: Rows = .{ .shape = shape, .norm = norm, .res = res, .batch = batch, .xs = xs, .inject = if (inject_matrix != null) inject else &.{} };
    exec.run(n * shape.streams, n * shape.streams, &work, Rows.streamsRange);

    var normed: [max_rows][]const f32 = undefined;
    var lows: [max_rows][]f32 = undefined;
    var injects: [max_rows][]f32 = undefined;
    for (0..n) |t| {
        normed[t] = batch.normed[t];
        lows[t] = batch.low[t];
        injects[t] = batch.raw_inject[t];
    }
    var items: [2]gemv.BatchProjection = undefined;
    items[0] = .{ .outs = lows[0..n], .tensor = down, .xs = normed[0..n] };
    var count: usize = 1;
    if (inject_matrix) |m| {
        items[1] = .{ .outs = injects[0..n], .tensor = m, .xs = normed[0..n] };
        count = 2;
    }
    try gemv.projectBatchMany(exec, items[0..count], scratch);
    exec.run(n, n, &work, Rows.lowRange);

    var gates: [max_rows][]f32 = undefined;
    var low_in: [max_rows][]const f32 = undefined;
    for (0..n) |t| {
        gates[t] = batch.gate[t];
        low_in[t] = batch.low[t];
    }
    try gemv.projectBatchMany(exec, &.{.{ .outs = gates[0..n], .tensor = up, .xs = low_in[0..n] }}, scratch);
    const blocks = (shape.width + block - 1) / block;
    exec.run(n * blocks, n * blocks, &work, Rows.mixRange);
}

/// Reads the residual of every row before a block. Two calls of `projectBatchMany`.
pub fn read(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.HyperWeights,
    res: []const []const f32,
    xs: []const []f32,
    inject: []const []f32,
) Error!void {
    return readWith(exec, scratch, batch, w, null, res, xs, inject);
}

/// `read` with the packed form of `w` when there is one. It runs as one range of the pool.
pub fn readWith(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.HyperWeights,
    packed_w: ?*const Packed,
    res: []const []const f32,
    xs: []const []f32,
    inject: []const []f32,
) Error!void {
    if (packed_w) |p| return readPacked(exec, batch, p, null, res, xs, inject);
    return readParts(exec, scratch, batch, w.norm, w.down, w.up, w.inject, res, xs, inject);
}

/// The connection after the last layer. It only reads. Two calls of `projectBatchMany`.
pub fn readMixer(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.MixerWeights,
    res: []const []const f32,
    xs: []const []f32,
) Error!void {
    return readMixerWith(exec, scratch, batch, w, null, res, xs);
}

/// `readMixer` with the packed form of `w` when there is one.
pub fn readMixerWith(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.MixerWeights,
    packed_w: ?*const Packed,
    res: []const []const f32,
    xs: []const []f32,
) Error!void {
    if (packed_w) |p| return readPacked(exec, batch, p, null, res, xs, &.{});
    return readParts(exec, scratch, batch, w.norm, w.down, w.up, null, res, xs, &.{});
}

const Write = struct {
    shape: Shape,
    res: []const []f32,
    ys: []const []const f32,
    inject: []const []const f32,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Write = @ptrCast(@alignCast(ctx));
        const w: usize = self.shape.width;
        const blocks = (w + block - 1) / block;
        const streams: usize = self.shape.streams;
        for (first..last) |u| {
            const t = u / (blocks * streams);
            const s = (u / blocks) % streams;
            const from = (u % blocks) * block;
            const to = @min(from + block, w);
            kernel.axpy(self.res[t][s * w + from ..][0 .. to - from], self.ys[t][from..to], self.inject[t][s]);
        }
    }
};

/// Adds the block output of every row to each stream of its residual, scaled by the gain of the
/// stream. The residual is the raw one and nothing decays. No product.
pub fn write(exec: *const Context, shape: Shape, res: []const []f32, ys: []const []const f32, inject: []const []const f32) Error!void {
    const n = res.len;
    if (ys.len != n or inject.len != n) return error.Malformed;
    for (res, ys, inject) |r, y, g| if (r.len != shape.flat() or y.len != shape.width or g.len != shape.streams) return error.Malformed;
    var work: Write = .{ .shape = shape, .res = res, .ys = ys, .inject = inject };
    const blocks = (shape.width + block - 1) / block;
    const units = n * shape.streams * blocks;
    exec.run(units, units, &work, Write.range);
}

/// Values of one stream in the 8 bit blocks. It is the width rounded up to a whole block.
pub fn paddedWidth(width: usize) usize {
    return (width + int8.block - 1) / int8.block * int8.block;
}

/// Widest low rank that the packed form takes.
pub const max_rank = 1024;

fn roundUp(x: usize, to: usize) usize {
    return (x + to - 1) / to * to;
}

/// The threads that one packed read uses. They all must run at the same time.
fn participants(exec: *const Context) usize {
    const pool = exec.pool orelse return 1;
    return @max(1, @min(exec.workers(), pool.slots()));
}

/// One connection with its three matrices as 8 bit tiles. The tiles of one thread lie in one
/// run, and that thread both makes and reads them. The norm weights stay where `alloc` found
/// them, so the weights must outlive this.
pub const Packed = struct {
    shape: Shape,
    norm: []const f32,
    /// Streams when the connection has an inject matrix, else zero.
    inject_rows: usize,
    /// The runs that the tiles are split into.
    parts: usize,
    /// Code planes of the activations that count, 1 or 2. Two come close to f32 activations.
    act_planes: u2 = 2,
    blocks_a: usize,
    blocks_b: usize,
    tiles_a: usize,
    i_blocks: usize,
    off_b: usize,
    mem: []align(64) u8,

    /// Packs the matrices with the threads of `exec`. The tensors must be bf16.
    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, w: loader.HyperWeights) Error!Packed {
        return build(gpa, exec, shape, w.norm, w.down, w.up, w.inject);
    }

    pub fn allocMixer(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, w: loader.MixerWeights) Error!Packed {
        return build(gpa, exec, shape, w.norm, w.down, w.up, null);
    }

    pub fn free(self: *Packed, gpa: std.mem.Allocator) void {
        gpa.free(self.mem);
        self.* = undefined;
    }

    /// Bytes of the packed matrices.
    pub fn bytes(self: *const Packed) usize {
        return self.mem.len;
    }

    fn tileA(self: *const Packed, j: usize) []const u8 {
        const size = int8.tileBytes(self.blocks_a);
        return self.mem[j * size ..][0..size];
    }

    fn tileB(self: *const Packed, j: usize) []const u8 {
        const size = int8.tileBytes(self.blocks_b);
        return self.mem[self.off_b + j * size ..][0..size];
    }

    fn split(count: usize, parts: usize, part: usize) [2]usize {
        return .{ part * count / parts, (part + 1) * count / parts };
    }

    fn build(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, norm: []const f32, down: Tensor, up: Tensor, inject: ?Tensor) Error!Packed {
        const streams: usize = shape.streams;
        const width: usize = shape.width;
        const rank: usize = shape.rank;
        const flat = shape.flat();
        if (shape.streams == 0 or shape.width == 0 or shape.rank == 0 or rank > max_rank) return error.Malformed;
        if (norm.len != flat) return error.Malformed;
        try expectMatrix(down, rank, flat);
        try expectMatrix(up, flat, rank);
        if (inject) |m| try expectMatrix(m, streams, flat);

        const blocks_a = streams * paddedWidth(width) / int8.block;
        const blocks_b = (rank + int8.block - 1) / int8.block;
        const inject_rows: usize = if (inject != null) streams else 0;
        const tiles_a = (rank + inject_rows + int8.tile_rows - 1) / int8.tile_rows;
        const i_blocks = (width + int8.tile_rows - 1) / int8.tile_rows;
        const off_b = roundUp(tiles_a * int8.tileBytes(blocks_a), 64);
        const total = off_b + i_blocks * streams * int8.tileBytes(blocks_b);
        const mem = try gpa.alignedAlloc(u8, .@"64", total);
        errdefer gpa.free(mem);

        var self: Packed = .{
            .shape = shape,
            .norm = norm,
            .inject_rows = inject_rows,
            .parts = participants(exec),
            .blocks_a = blocks_a,
            .blocks_b = blocks_b,
            .tiles_a = tiles_a,
            .i_blocks = i_blocks,
            .off_b = off_b,
            .mem = mem,
        };
        var job: PackJob = .{ .pk = &self, .down = down.data, .up = up.data, .inject = if (inject) |m| m.data else &.{} };
        exec.run(self.parts, self.parts, &job, PackJob.range);
        if (job.failed.load(.acquire)) return error.Malformed;
        return self;
    }

    fn expectMatrix(t: Tensor, rows: usize, cols: usize) Error!void {
        if (t.quant != .bf16) return error.UnsupportedQuant;
        if (t.dims.len != 2 or t.dims[0] != rows or t.dims[1] != cols or t.data.len != rows * cols * 2) return error.Malformed;
    }
};

const PackJob = struct {
    pk: *const Packed,
    down: []const u8,
    up: []const u8,
    inject: []const u8,
    failed: std.atomic.Value(bool) = .init(false),

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *PackJob = @ptrCast(@alignCast(ctx));
        for (first..last) |part| self.pack(part) catch self.failed.store(true, .release);
    }

    fn pack(self: *PackJob, index: usize) int8.Error!void {
        const pk = self.pk;
        const shape = pk.shape;
        const rank: usize = shape.rank;
        const flat = shape.flat();
        const width: usize = shape.width;
        const wp = paddedWidth(width);
        const a = Packed.split(pk.tiles_a, pk.parts, index);
        for (a[0]..a[1]) |j| {
            var rows: int8.Rows = @splat(null);
            for (&rows, 0..) |*row, r| {
                const at = j * int8.tile_rows + r;
                if (at < rank) {
                    row.* = self.down[at * flat * 2 ..][0 .. flat * 2];
                } else if (at < rank + pk.inject_rows) {
                    row.* = self.inject[(at - rank) * flat * 2 ..][0 .. flat * 2];
                }
            }
            const size = int8.tileBytes(pk.blocks_a);
            try int8.packTile(pk.mem[j * size ..][0..size], rows, width, wp, shape.streams);
        }
        const b = Packed.split(pk.i_blocks, pk.parts, index);
        const size = int8.tileBytes(pk.blocks_b);
        for (b[0]..b[1]) |ib| for (0..shape.streams) |s| {
            var rows: int8.Rows = @splat(null);
            for (&rows, 0..) |*row, r| {
                const i = ib * int8.tile_rows + r;
                if (i < width) row.* = self.up[(s * width + i) * rank * 2 ..][0 .. rank * 2];
            }
            const j = ib * shape.streams + s;
            try int8.packTile(pk.mem[pk.off_b + j * size ..][0..size], rows, rank, pk.blocks_b * int8.block, 1);
        };
    }
};

const LowStore = int8.ActStore(max_rank);

/// One read of one connection in a single range of the pool. The threads go through three
/// stages with a wait between them: the streams, the two products of the wide input, and the
/// product of the low rank with the mix.
const PackedRead = struct {
    pk: *const Packed,
    batch: *Batch,
    res: []const []const f32,
    /// With these the call first adds `ys` to the streams, scaled by `gain`.
    update: []const []f32,
    ys: []const []const f32,
    gain: []const []const f32,
    xs: []const []f32,
    inject: []const []f32,
    n: usize,
    threads: usize,
    /// Ranges of the columns that each tile of the wide input is cut into.
    kparts: usize,
    barrier: kernel.SpinBarrier,
    prof: ?*Prof = null,

    fn tick(self: *const PackedRead) u64 {
        return if (self.prof != null) clockNs() else 0;
    }

    fn lap(self: *const PackedRead, id: usize, stage: Stage, mark: *u64) void {
        const p = self.prof orelse return;
        const now = clockNs();
        p.ns[id % 64][@backingInt(stage)] += now - mark.*;
        mark.* = now;
    }

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *PackedRead = @ptrCast(@alignCast(ctx));
        if (last - first == self.threads) {
            if (self.update.len != 0) for (0..self.threads) |id| self.updateSpan(id);
            for (0..self.threads) |id| self.streams(id);
            for (0..self.threads) |id| self.wide(id);
            for (0..self.threads) |id| self.mix(id);
            return;
        }
        const id = first;
        const begin = self.tick();
        var round: u32 = 0;
        if (self.update.len != 0) {
            self.updateSpan(id);
            round += 1;
            self.sync(id, .wait_update, round);
        }
        self.streams(id);
        round += 1;
        self.sync(id, .wait_streams, round);
        self.wide(id);
        round += 1;
        self.sync(id, .wait_wide, round);
        self.mix(id);
        if (self.prof) |p| p.ns[id % 64][@backingInt(Stage.total)] += clockNs() - begin;
    }

    fn sync(self: *PackedRead, id: usize, stage: Stage, round: u32) void {
        var mark = self.tick();
        self.barrier.wait(round);
        self.lap(id, stage, &mark);
    }

    /// The blocks of the streams of all rows, in one line, that thread `id` works on.
    fn span(self: *const PackedRead, id: usize) [2]usize {
        const total = self.n * self.pk.shape.streams * (paddedWidth(self.pk.shape.width) / int8.block);
        return .{ id * total / self.threads, (id + 1) * total / self.threads };
    }

    /// `ys` times the gain onto the streams, for the blocks of this thread.
    fn updateSpan(self: *PackedRead, id: usize) void {
        const shape = self.pk.shape;
        const w: usize = shape.width;
        const blocks = paddedWidth(w) / int8.block;
        var mark = self.tick();
        const bounds = self.span(id);
        var u = bounds[0];
        while (u < bounds[1]) {
            const b0 = u % blocks;
            const b1 = @min(blocks, b0 + (bounds[1] - u));
            const stream = u / blocks;
            const t = stream / shape.streams;
            const s = stream % shape.streams;
            const from = b0 * int8.block;
            const to = @min(b1 * int8.block, w);
            if (from < to) kernel.axpy(self.update[t][s * w + from ..][0 .. to - from], self.ys[t][from..to], self.gain[t][s]);
            u += b1 - b0;
        }
        self.lap(id, .update, &mark);
    }

    fn streams(self: *PackedRead, id: usize) void {
        const shape = self.pk.shape;
        const w: usize = shape.width;
        const blocks = paddedWidth(w) / int8.block;
        const bounds = self.span(id);
        var u = bounds[0];
        while (u < bounds[1]) {
            var mark = self.tick();
            const b0 = u % blocks;
            const b1 = @min(blocks, b0 + (bounds[1] - u));
            const stream = u / blocks;
            const t = stream / shape.streams;
            const s = stream % shape.streams;
            u += b1 - b0;
            const res = self.res[t][s * w ..][0..w];
            const inv = 1.0 / @sqrt(kernel.sumSquares(res) / @as(f32, @floatFromInt(w)) + shape.eps);
            self.lap(id, .sumsq, &mark);
            const normed = self.batch.normed[t][s * w ..][0..w];
            const weight = self.pk.norm[s * w ..][0..w];
            const scale: Vec = @splat(inv);
            const one: Vec = @splat(1);
            const planes = self.pk.act_planes;
            var b = b0;
            while (b < b1) : (b += 1) {
                const from = b * int8.block;
                if (from + int8.block <= w) {
                    var v: @Vector(int8.block, f32) = undefined;
                    inline for (0..int8.block / lanes) |c| {
                        const x: Vec = res[from + c * lanes ..][0..lanes].*;
                        const g: Vec = weight[from + c * lanes ..][0..lanes].*;
                        const y = x * scale * (one + g);
                        normed[from + c * lanes ..][0..lanes].* = y;
                        inline for (0..lanes) |i| v[c * lanes + i] = y[i];
                    }
                    if (planes == 1) {
                        int8.quantizeVec(1, self.batch.acts, t, s * blocks + b, v);
                    } else {
                        int8.quantizeVec(2, self.batch.acts, t, s * blocks + b, v);
                    }
                } else {
                    normPart(normed[from..w], res[from..w], weight[from..w], inv);
                    if (planes == 1) {
                        int8.quantizeBlocksN(1, self.batch.acts, t, s * blocks + b, normed[from..w]);
                    } else {
                        int8.quantizeBlocksN(2, self.batch.acts, t, s * blocks + b, normed[from..w]);
                    }
                }
            }
            self.lap(id, .quantize, &mark);
        }
    }

    /// Sum of the ranges of the columns of tile `j` for row `m`.
    fn wideSum(self: *const PackedRead, j: usize, m: usize) int8.F8 {
        const tiles = self.pk.tiles_a;
        var sum: int8.F8 = @splat(0);
        for (0..self.kparts) |k| sum += self.batch.wide_sums[(k * tiles + j) * self.batch.width + m];
        return sum;
    }

    fn wide(self: *PackedRead, id: usize) void {
        const pk = self.pk;
        const units = pk.tiles_a * self.kparts;
        for (id * units / self.threads..(id + 1) * units / self.threads) |u| {
            const j = u / self.kparts;
            const k = u % self.kparts;
            var out: [int8.max_rows]int8.F8 = undefined;
            var mark = self.tick();
            const b0 = k * pk.blocks_a / self.kparts;
            const b1 = (k + 1) * pk.blocks_a / self.kparts;
            if (pk.act_planes == 1) {
                int8.tileDotRange(1, pk.tileA(j), self.batch.acts, b0, b1, self.n, &out);
            } else {
                int8.tileDotRange(2, pk.tileA(j), self.batch.acts, b0, b1, self.n, &out);
            }
            self.lap(id, .down, &mark);
            const at = (k * pk.tiles_a + j) * self.batch.width;
            @memcpy(self.batch.wide_sums[at..][0..self.n], out[0..self.n]);
            self.lap(id, .scatter, &mark);
        }
    }

    fn mix(self: *PackedRead, id: usize) void {
        const pk = self.pk;
        const shape = pk.shape;
        const w: usize = shape.width;
        const rank: usize = shape.rank;
        const scale = shape.scale();
        const kp = pk.blocks_b * int8.block;
        var store: LowStore = undefined;
        var mark = self.tick();
        const low = store.acts(kp);
        for (0..self.n) |m| {
            var act: [max_rank]f32 = undefined;
            var raw: [max_rank]f32 = undefined;
            var j: usize = 0;
            while (j * int8.tile_rows < rank) : (j += 1) {
                const sum: [8]f32 = self.wideSum(j, m);
                const count = @min(int8.tile_rows, rank - j * int8.tile_rows);
                @memcpy(raw[j * int8.tile_rows ..][0..count], sum[0..count]);
            }
            kernel.siluScaled(act[0..rank], raw[0..rank], scale);
            if (pk.act_planes == 1) int8.quantizeBlocksN(1, low, m, 0, act[0..rank]) else int8.quantizeBlocksN(2, low, m, 0, act[0..rank]);
        }
        self.lap(id, .silu, &mark);
        if (id == 0 and pk.inject_rows != 0) for (0..self.n) |m| {
            for (self.inject[m], 0..) |*g, si| {
                const at = rank + si;
                const sum: [8]f32 = self.wideSum(at / int8.tile_rows, m);
                g.* = 2.0 * kernel.sigmoid(sum[at % int8.tile_rows] * scale);
            }
        };
        self.lap(id, .gate, &mark);
        const inv_streams: int8.F8 = @splat(1.0 / @as(f32, @floatFromInt(shape.streams)));
        var part = id;
        while (part < pk.parts) : (part += self.threads) {
            const blocks = Packed.split(pk.i_blocks, pk.parts, part);
            for (blocks[0]..blocks[1]) |ib| {
                const first_row = ib * int8.tile_rows;
                const valid = @min(int8.tile_rows, w - first_row);
                var sum: [int8.max_rows]int8.F8 = undefined;
                for (sum[0..self.n]) |*v| v.* = @splat(0);
                for (0..shape.streams) |s| {
                    var out: [int8.max_rows]int8.F8 = undefined;
                    tileDot(pk.act_planes, pk.tileB(ib * shape.streams + s), low, self.n, &out);
                    self.lap(id, .up, &mark);
                    var streamed: [int8.max_rows]int8.F8 = undefined;
                    for (0..self.n) |m| {
                        var normed: [8]f32 = @splat(0);
                        @memcpy(normed[0..valid], self.batch.normed[m][s * w + first_row ..][0..valid]);
                        streamed[m] = normed;
                    }
                    gateAdd(sum[0..self.n], out[0..self.n], streamed[0..self.n]);
                    self.lap(id, .post, &mark);
                }
                for (0..self.n) |m| {
                    const mixed: [8]f32 = sum[m] * inv_streams;
                    @memcpy(self.xs[m][first_row..][0..valid], mixed[0..valid]);
                }
                self.lap(id, .post, &mark);
            }
        }
    }
};

/// `sum[m] += sigmoid(out[m]) * stream[m]` for every row. Two rows go through one 16 lane vector
/// when the CPU has them.
fn gateAdd(sum: []int8.F8, out: []const int8.F8, stream: []const int8.F8) void {
    var m: usize = 0;
    if (comptime lanes == 16) while (m + 2 <= sum.len) : (m += 2) {
        const o: @Vector(16, f32) = @bitCast([2]int8.F8{ out[m], out[m + 1] });
        const x: @Vector(16, f32) = @bitCast([2]int8.F8{ stream[m], stream[m + 1] });
        const both: [2]int8.F8 = @bitCast(kernel.sigmoidCoarseN(16, o) * x);
        sum[m] += both[0];
        sum[m + 1] += both[1];
    };
    while (m < sum.len) : (m += 1) sum[m] += kernel.sigmoidCoarseN(8, out[m]) * stream[m];
}

fn tileDot(planes: u2, tile: []const u8, a: int8.Acts, n: usize, out: *[int8.max_rows]int8.F8) void {
    if (planes == 1) int8.tileDot(1, tile, a, n, out) else int8.tileDot(2, tile, a, n, out);
}

fn readPacked(
    exec: *const Context,
    batch: *Batch,
    pk: *const Packed,
    update: ?Update,
    res: []const []const f32,
    xs: []const []f32,
    inject: []const []f32,
) Error!void {
    const n = res.len;
    const shape = pk.shape;
    if (n == 0 or n > batch.width or xs.len != n) return error.Malformed;
    if (batch.shape.streams != shape.streams or batch.shape.width != shape.width or batch.shape.rank != shape.rank) return error.Malformed;
    if (pk.inject_rows != 0 and inject.len != n) return error.Malformed;
    for (res, xs) |r, x| if (r.len != shape.flat() or x.len != shape.width) return error.Malformed;
    for (inject) |g| if (g.len != shape.streams) return error.Malformed;
    if (update) |u| {
        if (u.res.len != n or u.ys.len != n or u.gain.len != n) return error.Malformed;
        for (u.res, u.ys, u.gain) |r, y, g| if (r.len != shape.flat() or y.len != shape.width or g.len != shape.streams) return error.Malformed;
    }
    const threads = participants(exec);
    var job: PackedRead = .{
        .pk = pk,
        .batch = batch,
        .res = res,
        .update = if (update) |u| u.res else &.{},
        .ys = if (update) |u| u.ys else &.{},
        .gain = if (update) |u| u.gain else &.{},
        .xs = xs,
        .inject = inject,
        .n = n,
        .threads = threads,
        .kparts = if (pk.blocks_a >= 8 * max_kparts) max_kparts else 1,
        .barrier = .{ .parts = @intCast(threads) },
        .prof = batch.prof,
    };
    exec.run(threads, threads, &job, PackedRead.range);
}

/// The block output that `writeRead` adds before it reads.
pub const Update = struct {
    /// The residual of each row. `writeRead` changes it.
    res: []const []f32,
    ys: []const []const f32,
    gain: []const []const f32,
};

/// `write` of the block before and `read` of the next connection in one range. The residual
/// of each row in `update` is changed in place and then read. The result of the reads is the
/// same as the two calls one after the other.
pub fn writeRead(
    exec: *const Context,
    batch: *Batch,
    packed_w: *const Packed,
    update: Update,
    xs: []const []f32,
    inject: []const []f32,
) Error!void {
    var views: [max_rows][]const f32 = undefined;
    if (update.res.len > max_rows) return error.Malformed;
    for (update.res, views[0..update.res.len]) |r, *v| v.* = r;
    return readPacked(exec, batch, packed_w, update, views[0..update.res.len], xs, inject);
}
