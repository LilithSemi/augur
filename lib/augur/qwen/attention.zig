//! Sparse attention of Qwen3.8-Flash-Next. A few key heads serve many query heads, rope turns the
//! first dimensions of a head, and each query has an output gate. An indexer pools the raw index
//! keys of every group of tokens and scores the pooled keys. The query reads the best groups
//! within the budget, and the tokens of the last incomplete group.
//!
//! The work goes by key head and range of positions. A piece walks its positions once for every
//! query of every row that reads a key head, with a running softmax. A last step joins the pieces.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv = @import("../gemv.zig");
const gdp = @import("../gdp.zig");
const sparse_mqa = @import("../sparse_mqa.zig");
const Context = @import("../Context.zig").Context;
const config_mod = @import("Config.zig");
const loader = @import("loader.zig");
const kernel = @import("kernel.zig");
const vector = @import("../vector.zig");

const Vec = kernel.Vec;
const lanes = kernel.lanes;

pub const kernel_tiles = kernel;

pub const Error = augur_weights.Error || error{Full};

/// Most rows in one call.
pub const max_rows = 32;

/// How a cache keeps keys and values. A bf16 is the top half of an f32, rounded to nearest even
/// when the value goes in.
pub const KvFormat = enum { f32, bf16 };

/// Largest rotated width that the stack tables have room for.
const max_rot = 256;
const max_head_dim = 1024;
const max_index_dim = 512;

/// Queries of all rows of one call that read one key head.
const max_queries = 1024;

/// Pieces of positions that one key head of one chat is cut into, at most.
const max_pieces = 16;
/// Fewest positions of a piece. A shorter piece costs more to start than to run.
const min_piece = 64;
/// Positions that one tile of scores holds.
const key_block = 64;
/// Pooled keys that one tile of index scores holds. It does not pass `key_block`.
const index_block = 32;

fn roundUp(x: usize, to: usize) usize {
    return (x + to - 1) / to * to;
}

pub const Shape = struct {
    hidden: u32,
    attn: config_mod.Attention,
    eps: f32,

    pub fn fromConfig(c: config_mod.Config) Shape {
        return .{ .hidden = c.hidden, .attn = c.attention, .eps = c.norm_eps };
    }

    fn valid(self: Shape) bool {
        const a = self.attn;
        return self.hidden != 0 and a.n_heads != 0 and a.n_kv_heads != 0 and a.n_heads % a.n_kv_heads == 0 and
            a.head_dim != 0 and a.head_dim <= max_head_dim and a.rope_dim % 2 == 0 and a.rope_dim <= a.head_dim and
            a.rope_dim <= a.index_head_dim and a.rope_dim <= max_rot and a.index_heads != 0 and a.index_head_dim != 0 and
            a.index_head_dim <= max_index_dim and a.index_ratio != 0 and a.index_budget >= a.index_ratio and
            a.n_heads / a.n_kv_heads * max_rows <= max_queries and a.index_heads * max_rows <= max_queries;
    }

    /// Blocks that the indexer may choose.
    fn budgetBlocks(self: Shape) usize {
        return self.attn.index_budget / self.attn.index_ratio;
    }

    fn perKv(self: Shape) usize {
        return self.attn.n_heads / self.attn.n_kv_heads;
    }

    fn headScale(self: Shape) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.attn.head_dim)));
    }

    fn indexScale(self: Shape) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.attn.index_head_dim)));
    }

    /// Columns of the widest matrix that a layer projects, for the scratch of the products.
    pub fn scratchCols(self: Shape) usize {
        return @max(@as(usize, self.hidden), self.attn.qWidth());
    }
};

/// What one chat keeps: roped keys, values, raw index keys and the finished pooled index keys.
pub const State = struct {
    shape: Shape,
    max_ctx: usize,
    len: usize,
    format: KvFormat,
    /// `[kv head][position][head_dim]`. Only the pair of the format of the state has room. The
    /// values of the bf16 format are `[kv head][position / 2][head_dim][position % 2]`.
    keys: []f32,
    values: []f32,
    keys16: []u16,
    values16: []u16,
    /// `[position][index_head_dim]`, as projected.
    raw: []f32,
    /// `[block][index_head_dim]`. A block is finished when all of its tokens are in.
    pooled: []f32,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, max_ctx: usize, format: KvFormat) Error!State {
        if (!shape.valid() or max_ctx == 0) return error.Malformed;
        const a = shape.attn;
        const kv_len = std.math.mul(usize, @as(usize, a.n_kv_heads) * a.head_dim, max_ctx) catch return error.Malformed;
        const raw_len = std.math.mul(usize, max_ctx, a.index_head_dim) catch return error.Malformed;
        const wide: usize = if (format == .f32) kv_len else 0;
        const narrow: usize = if (format == .bf16) kv_len else 0;
        const narrow_values: usize = if (format == .bf16) @as(usize, a.n_kv_heads) * a.head_dim * roundUp(max_ctx, 2) else 0;
        const keys = try gpa.alloc(f32, wide);
        errdefer gpa.free(keys);
        const values = try gpa.alloc(f32, wide);
        errdefer gpa.free(values);
        const keys16 = try gpa.alloc(u16, narrow);
        errdefer gpa.free(keys16);
        const values16 = try gpa.alloc(u16, narrow_values);
        errdefer gpa.free(values16);
        // A pair of positions may hold one position that no row has written, and its weight is zero.
        @memset(values16, 0);
        const raw = try gpa.alloc(f32, raw_len);
        errdefer gpa.free(raw);
        const pooled = try gpa.alloc(f32, (max_ctx / a.index_ratio) * a.index_head_dim);
        return .{
            .shape = shape,
            .max_ctx = max_ctx,
            .len = 0,
            .format = format,
            .keys = keys,
            .values = values,
            .keys16 = keys16,
            .values16 = values16,
            .raw = raw,
            .pooled = pooled,
        };
    }

    pub fn free(self: State, gpa: std.mem.Allocator) void {
        gpa.free(self.pooled);
        gpa.free(self.raw);
        gpa.free(self.values16);
        gpa.free(self.keys16);
        gpa.free(self.values);
        gpa.free(self.keys);
    }

    pub fn reset(self: *State) void {
        self.len = 0;
    }

    /// Forgets the positions from `len` on. The next position to arrive is `len`.
    pub fn truncate(self: *State, len: usize) void {
        std.debug.assert(len <= self.len);
        self.len = len;
    }

    /// Makes this state equal to `other`, which has the same shape and format and at most
    /// `max_ctx` positions.
    pub fn copyFrom(self: *State, other: *const State) void {
        const a = self.shape.attn;
        std.debug.assert(other.len <= self.max_ctx and self.format == other.format);
        const hd: usize = a.head_dim;
        for (0..a.n_kv_heads) |g| {
            const to = g * self.max_ctx * hd;
            const from = g * other.max_ctx * hd;
            const n = other.len * hd;
            switch (self.format) {
                .f32 => {
                    @memcpy(self.keys[to..][0..n], other.keys[from..][0..n]);
                    @memcpy(self.values[to..][0..n], other.values[from..][0..n]);
                },
                .bf16 => {
                    @memcpy(self.keys16[to..][0..n], other.keys16[from..][0..n]);
                    const paired = roundUp(other.len, 2) * hd;
                    @memcpy(self.values16[g * self.pairCtx() * hd ..][0..paired], other.values16[g * other.pairCtx() * hd ..][0..paired]);
                },
            }
        }
        const id: usize = a.index_head_dim;
        @memcpy(self.raw[0 .. other.len * id], other.raw[0 .. other.len * id]);
        @memcpy(self.pooled[0 .. (other.len / a.index_ratio) * id], other.pooled[0 .. (other.len / a.index_ratio) * id]);
        self.len = other.len;
    }

    /// Puts a key and a value in. The key is already roped.
    fn put(self: *const State, g: usize, pos: usize, key: []const f32, value: []const f32) void {
        const hd: usize = self.shape.attn.head_dim;
        const at = (g * self.max_ctx + pos) * hd;
        switch (self.format) {
            .f32 => {
                @memcpy(self.keys[at..][0..hd], key);
                @memcpy(self.values[at..][0..hd], value);
            },
            .bf16 => {
                for (self.keys16[at..][0..hd], key) |*h, x| h.* = kernel.toBf16(x);
                const at_pair = g * self.pairCtx() * hd + (pos / 2) * hd * 2 + pos % 2;
                for (0..hd) |d| self.values16[at_pair + 2 * d] = kernel.toBf16(value[d]);
            },
        }
    }

    /// The first key of a key head, as a pointer to elements of type `E`.
    fn keyBase(self: *const State, comptime E: type, g: usize) [*]const E {
        const at = g * self.max_ctx * self.shape.attn.head_dim;
        return if (E == f32) self.keys[at..].ptr else self.keys16[at..].ptr;
    }

    fn pairCtx(self: *const State) usize {
        return roundUp(self.max_ctx, 2);
    }

    /// The first pair of values of a key head in the bf16 format.
    fn pairBase(self: *const State, g: usize) [*]const u16 {
        return self.values16[g * self.pairCtx() * self.shape.attn.head_dim ..].ptr;
    }

    fn valueBase(self: *const State, comptime E: type, g: usize) [*]const E {
        const at = g * self.max_ctx * self.shape.attn.head_dim;
        return if (E == f32) self.values[at..].ptr else self.values16[at..].ptr;
    }

    fn rawKey(self: *const State, pos: usize) []f32 {
        const id: usize = self.shape.attn.index_head_dim;
        return self.raw[pos * id ..][0..id];
    }

    fn pooledKey(self: *const State, block: usize) []f32 {
        const id: usize = self.shape.attn.index_head_dim;
        return self.pooled[block * id ..][0..id];
    }
};

/// A range of positions of one key head of one chat.
const Unit = struct {
    run: u8,
    g: u8,
    lo: u32,
    hi: u32,
    /// Where its results start in `Batch.partial`.
    region: usize,
};

/// Where the units of one key head of one chat are.
const Group = struct { first: u32, count: u32 };

/// A range of pooled blocks that the sparse rows of one chat score.
const ScoreUnit = struct { run: u8, first_row: u8, rows: u8, lo: u32, hi: u32 };

const max_slots = 256;

/// The stages that `Batch.stage_ns` counts.
pub const Stage = enum { prepare, pool, index, choose, attend, join };
const stage_count = 6;

fn clockNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Room for the rows of one call, and for the scratch of each worker.
pub const Batch = struct {
    shape: Shape,
    /// The rows that the core takes in one call.
    width: usize,
    /// The rows that one call of the projections takes, at least `width`.
    project: usize,
    slots: usize,
    max_ctx: usize,
    qg: [][]f32,
    k: [][]f32,
    v: [][]f32,
    iqk: [][]f32,
    /// The normed and roped queries.
    q: [][]f32,
    /// The queries rounded to bf16, for the bf16 format.
    q16: [][]u16,
    /// The normed and roped index queries.
    iq: [][]f32,
    attn: [][]f32,
    /// `[row][block]` scores, and the blocks that each row reads.
    scores: []f32,
    flags: []u8,
    /// `[run][block]`: 1 when any row of the run reads the block.
    any: []u8,
    /// Selection scratch of each worker.
    order: []u32,
    chosen: []u32,
    /// Tile of scores of each worker, and the factors of the running softmax.
    tile: []f32,
    /// What the pieces give: for each query `head_dim` sums, a peak and a total.
    partial: []f32,
    units: []Unit,
    groups: []Group,
    score_units: []ScoreUnit,
    outs: [4][kernel.max_project][]f32 = undefined,
    ins: [kernel.max_project][]const f32 = undefined,
    /// Set by a timing program. The stages of `coreRows` then add their time to `stage_ns`.
    timed: bool = false,
    stage_ns: [stage_count]u64 = @splat(0),
    /// Time that each worker spends in `Attend` while `timed` is set, `max_slots` of them.
    busy_ns: [max_slots]u64 = @splat(0),

    /// `max_ctx` is the longest state that a call may see, `slots` the workers of the context.
    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize, max_ctx: usize, slots: usize) Error!Batch {
        return allocProject(gpa, shape, width, width, max_ctx, slots);
    }

    /// `alloc` with room for the projections of `project` rows, which the core takes in calls of
    /// `width` rows.
    pub fn allocProject(gpa: std.mem.Allocator, shape: Shape, width: usize, project: usize, max_ctx: usize, slots: usize) Error!Batch {
        if (width == 0 or width > max_rows or project < width or project > kernel.max_project or !shape.valid() or max_ctx == 0 or slots == 0) return error.Malformed;
        const a = shape.attn;
        var self: Batch = .{
            .shape = shape,
            .width = width,
            .project = project,
            .slots = slots,
            .max_ctx = max_ctx,
            .qg = &.{},
            .k = &.{},
            .v = &.{},
            .iqk = &.{},
            .q = &.{},
            .q16 = &.{},
            .iq = &.{},
            .attn = &.{},
            .scores = &.{},
            .flags = &.{},
            .any = &.{},
            .order = &.{},
            .chosen = &.{},
            .tile = &.{},
            .partial = &.{},
            .units = &.{},
            .groups = &.{},
            .score_units = &.{},
        };
        errdefer self.free(gpa);
        self.qg = try rows(gpa, project, 2 * a.qWidth());
        self.k = try rows(gpa, project, a.kvWidth());
        self.v = try rows(gpa, project, a.kvWidth());
        self.iqk = try rows(gpa, project, a.indexRows());
        self.q = try rows(gpa, width, a.qWidth());
        self.q16 = try rows16(gpa, width, a.qWidth());
        self.iq = try rows(gpa, width, @as(usize, a.index_heads) * a.index_head_dim);
        self.attn = try rows(gpa, project, a.qWidth());
        const nblocks = max_ctx / a.index_ratio + 1;
        self.scores = try gpa.alloc(f32, width * nblocks);
        self.flags = try gpa.alloc(u8, width * nblocks);
        self.any = try gpa.alloc(u8, width * nblocks);
        self.order = try gpa.alloc(u32, slots * nblocks);
        self.chosen = try gpa.alloc(u32, slots * shape.budgetBlocks());
        self.tile = try gpa.alloc(f32, slots * self.tileLen());
        // Each piece pads its queries to whole vectors.
        const queries = width * a.n_heads + width * a.n_kv_heads * (lanes - 1);
        self.partial = try gpa.alloc(f32, max_pieces * queries * (a.head_dim + 2));
        self.units = try gpa.alloc(Unit, width * a.n_kv_heads * max_pieces);
        self.groups = try gpa.alloc(Group, width * a.n_kv_heads);
        self.score_units = try gpa.alloc(ScoreUnit, width * (nblocks / index_block + 1));
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        gpa.free(self.score_units);
        if (self.q16.len != 0) {
            for (self.q16) |row| gpa.free(row);
            gpa.free(self.q16);
        }
        gpa.free(self.groups);
        gpa.free(self.units);
        gpa.free(self.partial);
        gpa.free(self.tile);
        gpa.free(self.chosen);
        gpa.free(self.order);
        gpa.free(self.any);
        gpa.free(self.flags);
        gpa.free(self.scores);
        inline for (.{ "attn", "iq", "q", "iqk", "v", "k", "qg" }) |name| freeRows(gpa, @field(self, name));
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

    fn rows16(gpa: std.mem.Allocator, count: usize, len: usize) Error![][]u16 {
        const out = try gpa.alloc([]u16, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(u16, len);
            made += 1;
        }
        return out;
    }

    fn freeRows(gpa: std.mem.Allocator, out: [][]f32) void {
        if (out.len == 0) return;
        for (out) |row| gpa.free(row);
        gpa.free(out);
    }

    /// Columns of the widest tile of scores.
    fn tileColumns(self: *const Batch) usize {
        const a = self.shape.attn;
        return roundUp(self.width * @max(self.shape.perKv(), a.index_heads), lanes);
    }

    fn tileLen(self: *const Batch) usize {
        return (key_block + 1 + key_block / 2) * self.tileColumns();
    }

    fn blocks(self: *const Batch) usize {
        return self.max_ctx / self.shape.attn.index_ratio + 1;
    }

    fn lap(self: *Batch, stage: Stage, mark: *u64) void {
        if (!self.timed) return;
        const now = clockNs();
        self.stage_ns[@backingInt(stage)] += now - mark.*;
        mark.* = now;
    }

    fn tileOf(self: *const Batch, slot: usize) Tile {
        const cols = self.tileColumns();
        const whole = self.tile[slot * self.tileLen() ..][0..self.tileLen()];
        return .{ .s = whole[0 .. key_block * cols], .alpha = whole[key_block * cols ..][0..cols], .pw = std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(whole[(key_block + 1) * cols ..][0 .. key_block / 2 * cols])) };
    }
};

const Tile = struct {
    s: []f32,
    alpha: []f32,
    /// Weights of pairs of positions as bf16 pairs.
    pw: []u32,
};

/// Cosine and sine of the first half of the rotated dimensions at one position.
const Angles = struct {
    cos: [max_rot / 2]f32,
    sin: [max_rot / 2]f32,

    fn at(theta: f32, rot: usize, pos: usize) Angles {
        var self: Angles = undefined;
        for (0..rot / 2) |i| {
            const exponent = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(rot));
            const inverse = 1.0 / std.math.pow(f64, theta, exponent);
            const angle = @as(f64, @floatFromInt(pos)) * inverse;
            self.cos[i] = @floatCast(@cos(angle));
            self.sin[i] = @floatCast(@sin(angle));
        }
        return self;
    }

    /// Turns the first `rot` values of `x` with the split halves layout.
    fn apply(self: *const Angles, x: []f32, rot: usize) void {
        const half = rot / 2;
        for (0..half) |i| {
            const a = x[i];
            const b = x[i + half];
            x[i] = a * self.cos[i] - b * self.sin[i];
            x[i + half] = b * self.cos[i] + a * self.sin[i];
        }
    }
};

/// `x * rsqrt(mean(x^2) + eps) * (1 + w)`. `out` may be `x`.
fn zcNorm(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    const inv = 1.0 / @sqrt(kernel.sumSquares(x) / @as(f32, @floatFromInt(x.len)) + eps);
    const one: Vec = @splat(1);
    const scale: Vec = @splat(inv);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) {
        out[i..][0..lanes].* = @as(Vec, x[i..][0..lanes].*) * scale * (one + @as(Vec, w[i..][0..lanes].*));
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * inv * (1.0 + w[i]);
}

/// The projections, norms and ropes of every row, and the writes into the caches.
const Prepare = struct {
    shape: Shape,
    w: loader.AttentionWeights,
    states: []const *State,
    batch: *Batch,
    /// Position of each row.
    pos: []const usize,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Prepare = @ptrCast(@alignCast(ctx));
        for (first..last) |t| self.row(t);
    }

    fn row(self: *const Prepare, t: usize) void {
        const a = self.shape.attn;
        const hd: usize = a.head_dim;
        const id: usize = a.index_head_dim;
        const rot: usize = a.rope_dim;
        const eps = self.shape.eps;
        const state = self.states[t];
        const p = self.pos[t];
        const angles = Angles.at(a.rope_theta, rot, p);
        const b = self.batch;

        for (0..a.n_heads) |h| {
            const q = b.q[t][h * hd ..][0..hd];
            zcNorm(q, b.qg[t][h * 2 * hd ..][0..hd], self.w.q_norm, eps);
            angles.apply(q, rot);
            for (b.q16[t][h * hd ..][0..hd], q) |*r, x| r.* = kernel.toBf16(x);
        }
        var k: [max_head_dim]f32 = undefined;
        for (0..a.n_kv_heads) |g| {
            zcNorm(k[0..hd], b.k[t][g * hd ..][0..hd], self.w.k_norm, eps);
            angles.apply(k[0..hd], rot);
            state.put(g, p, k[0..hd], b.v[t][g * hd ..][0..hd]);
        }
        const index = self.w.index;
        for (0..a.index_heads) |h| {
            const iq = b.iq[t][h * id ..][0..id];
            zcNorm(iq, b.iqk[t][h * id ..][0..id], index.q_norm, eps);
            angles.apply(iq, rot);
        }
        @memcpy(state.rawKey(p), b.iqk[t][a.index_heads * id ..][0..id]);
    }
};

/// A block that a run finishes. Its key is the mean of the raw keys, normed, roped at the first
/// token of the block.
const Pool = struct {
    shape: Shape,
    index: loader.IndexWeights,
    states: []const *State,
    jobs: []const Job,

    const Job = struct { state: u8, block: u32 };

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Pool = @ptrCast(@alignCast(ctx));
        const a = self.shape.attn;
        const id: usize = a.index_head_dim;
        const ratio: usize = a.index_ratio;
        for (self.jobs[first..last]) |job| {
            const state = self.states[job.state];
            const block: usize = job.block;
            var mean: [max_index_dim]f32 = undefined;
            const out = state.pooledKey(block);
            @memset(mean[0..id], 0);
            for (0..ratio) |i| for (mean[0..id], state.rawKey(block * ratio + i)) |*m, r| {
                m.* += r;
            };
            const inv = 1.0 / @as(f32, @floatFromInt(ratio));
            for (mean[0..id]) |*m| m.* *= inv;
            zcNorm(out, mean[0..id], self.index.k_norm, self.shape.eps);
            Angles.at(a.rope_theta, a.rope_dim, block * ratio).apply(out, a.rope_dim);
        }
    }
};

/// The tokens that one row reads. A block of tokens before `ca` is read when its flag is set,
/// and there is no flag array when every block is read. The tokens from `ca` to the position
/// itself are the tail of the last incomplete block, and the row reads all of them.
const RowView = struct {
    p: usize,
    ca: usize,
    ratio: usize,
    flags: ?[*]const u8,

    fn sees(self: RowView, t: usize) bool {
        if (t > self.p) return false;
        if (t >= self.ca) return true;
        const f = self.flags orelse return true;
        return f[t / self.ratio] != 0;
    }
};

/// Scores the pooled keys of a range of blocks for the sparse rows of a chat.
const Index = struct {
    shape: Shape,
    states: []const *State,
    batch: *Batch,
    runs: []const gdp.Run,
    units: []const ScoreUnit,
    views: []const RowView,

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *const Index = @ptrCast(@alignCast(ctx));
        for (self.units[first..last]) |u| self.unit(u, slot);
    }

    fn unit(self: *const Index, u: ScoreUnit, slot: usize) void {
        const a = self.shape.attn;
        const id: usize = a.index_head_dim;
        const heads: usize = a.index_heads;
        const run = self.runs[u.run];
        const state = self.states[run.first];
        const b = self.batch;
        const nq = @as(usize, u.rows) * heads;
        const stride = roundUp(nq, lanes);
        const tile = b.tileOf(slot);
        var qs: [max_queries][*]const f32 = undefined;
        for (0..u.rows) |r| for (0..heads) |h| {
            qs[r * heads + h] = b.iq[u.first_row + r][h * id ..].ptr;
        };
        const scale = self.shape.indexScale();
        const blocks = b.blocks();
        var ks: [index_block][*]const f32 = undefined;
        var j = u.lo;
        while (j < u.hi) {
            const n = @min(index_block, u.hi - j);
            for (0..n) |i| ks[i] = state.pooledKey(j + i).ptr;
            kernel.scoreTile(f32, id, qs[0..nq], ks[0..n], scale, tile.s, stride);
            for (0..u.rows) |r| {
                const t = u.first_row + r;
                const complete = (self.views[t].p + 1) / a.index_ratio;
                for (0..n) |i| {
                    if (j + i >= complete) break;
                    var total: f32 = 0;
                    for (0..heads) |h| total += @max(tile.s[i * stride + r * heads + h], 0);
                    b.scores[t * blocks + j + i] = total;
                }
            }
            j += n;
        }
    }
};

/// Chooses the blocks of one sparse row and sets its flags.
const Choose = struct {
    shape: Shape,
    batch: *Batch,
    views: []const RowView,
    rows: []const u8,

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *const Choose = @ptrCast(@alignCast(ctx));
        const a = self.shape.attn;
        const b = self.batch;
        const blocks = b.blocks();
        const budget = self.shape.budgetBlocks();
        for (self.rows[first..last]) |t| {
            const complete = (self.views[t].p + 1) / a.index_ratio;
            const order = b.order[slot * blocks ..][0..complete];
            const chosen = b.chosen[slot * budget ..][0..budget];
            const picked = sparse_mqa.selectTopK(b.scores[t * blocks ..][0..complete], budget, order, chosen);
            const flags = b.flags[t * blocks ..][0..complete];
            @memset(flags, 0);
            for (picked) |block| flags[block] = 1;
        }
    }
};

/// The pieces of positions. Each reads the keys and values of its range once for all queries.
const Attend = struct {
    shape: Shape,
    states: []const *State,
    batch: *Batch,
    runs: []const gdp.Run,
    views: []const RowView,
    units: []const Unit,
    /// For each run the blocks that a row reads, or null when every block is read.
    any: []const ?[*]const u8,

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *const Attend = @ptrCast(@alignCast(ctx));
        const begin = if (self.batch.timed) clockNs() else 0;
        for (self.units[first..last]) |u| switch (self.states[self.runs[u.run].first].format) {
            .f32 => self.unit(f32, u, slot),
            .bf16 => self.unitBf16(u, slot),
        };
        if (self.batch.timed) self.batch.busy_ns[slot % max_slots] += clockNs() - begin;
    }

    /// The bf16 format: pairs of positions go through together, and the weights are bf16.
    fn unitBf16(self: *const Attend, u: Unit, slot: usize) void {
        const a = self.shape.attn;
        const hd: usize = a.head_dim;
        const per_kv = self.shape.perKv();
        const run = self.runs[u.run];
        const state = self.states[run.first];
        const b = self.batch;
        const m = run.last - run.first;
        const nq = m * per_kv;
        const stride = roundUp(nq, lanes);
        const region = b.partial[u.region..][0 .. stride * (hd + 2)];
        const o = region[0 .. stride * hd];
        const peak = region[stride * hd ..][0..stride];
        const total = region[stride * hd + stride ..][0..stride];
        @memset(o[0 .. nq * hd], 0);
        @memset(peak, -std.math.inf(f32));
        @memset(total, 0);
        const tile = b.tileOf(slot);

        var qs: [max_queries][*]const u16 = undefined;
        for (0..m) |r| for (0..per_kv) |hh| {
            qs[r * per_kv + hh] = b.q16[run.first + r][(@as(usize, u.g) * per_kv + hh) * hd ..].ptr;
        };
        const keys = state.keyBase(u16, u.g);
        const pairs = state.pairBase(u.g);
        const views = self.views[run.first..run.last];
        const scale = self.shape.headScale();
        const last_p = views[m - 1].p;
        const any = self.any[u.run];
        const ratio: usize = a.index_ratio;
        const none = std.math.maxInt(usize);

        var ks: [key_block][*]const u16 = undefined;
        var vs: [key_block / 2][*]const u16 = undefined;
        var ids: [key_block / 2]usize = undefined;
        var toks: [key_block]usize = undefined;
        var t: usize = u.lo;
        while (t < u.hi) {
            var np: usize = 0;
            while (t < u.hi) {
                if (any) |f| if (f[t / ratio] == 0) {
                    t = (t / ratio + 1) * ratio;
                    continue;
                };
                if (t > last_p) break;
                const pair = t / 2;
                if (np == 0 or ids[np - 1] != pair) {
                    if (np == key_block / 2) break;
                    ids[np] = pair;
                    toks[2 * np] = none;
                    toks[2 * np + 1] = none;
                    const second = if (2 * pair + 1 < state.max_ctx) 2 * pair + 1 else 2 * pair;
                    ks[2 * np] = keys + 2 * pair * hd;
                    ks[2 * np + 1] = keys + second * hd;
                    vs[np] = pairs + pair * hd * 2;
                    np += 1;
                }
                toks[2 * (np - 1) + t % 2] = t;
                t += 1;
            }
            if (np == 0) break;
            const n = 2 * np;
            var whole = true;
            for (toks[0..n]) |x| whole = whole and x != none;

            kernel.scoreTileQ(u16, u16, hd, qs[0..nq], ks[0..n], scale, tile.s, stride);
            for (views, 0..) |v, r| {
                if (v.flags == null and whole and toks[n - 1] <= v.p) continue;
                for (0..n) |i| {
                    if (v.sees(toks[i])) continue;
                    @memset(tile.s[i * stride + r * per_kv ..][0..per_kv], -std.math.inf(f32));
                }
            }
            softmaxTile(tile.s, stride, nq, n, peak, total, tile.alpha);
            kernel.packPairs(tile.s, stride, np, tile.pw);
            kernel.weighPairs(hd, nq, tile.pw, stride, vs[0..np], tile.alpha, o);
        }
    }

    fn unit(self: *const Attend, comptime E: type, u: Unit, slot: usize) void {
        const a = self.shape.attn;
        const hd: usize = a.head_dim;
        const per_kv = self.shape.perKv();
        const run = self.runs[u.run];
        const state = self.states[run.first];
        const b = self.batch;
        const m = run.last - run.first;
        const nq = m * per_kv;
        const stride = roundUp(nq, lanes);
        const region = b.partial[u.region..][0 .. stride * (hd + 2)];
        const o = region[0 .. stride * hd];
        const peak = region[stride * hd ..][0..stride];
        const total = region[stride * hd + stride ..][0..stride];
        @memset(o[0 .. nq * hd], 0);
        @memset(peak, -std.math.inf(f32));
        @memset(total, 0);
        const tile = b.tileOf(slot);

        var qs: [max_queries][*]const f32 = undefined;
        for (0..m) |r| for (0..per_kv) |hh| {
            qs[r * per_kv + hh] = b.q[run.first + r][(@as(usize, u.g) * per_kv + hh) * hd ..].ptr;
        };
        const keys = state.keyBase(E, u.g);
        const values = state.valueBase(E, u.g);
        const views = self.views[run.first..run.last];
        const scale = self.shape.headScale();
        const last_p = views[m - 1].p;
        const any = self.any[u.run];
        const ratio: usize = a.index_ratio;

        var ks: [key_block][*]const E = undefined;
        var vs: [key_block][*]const E = undefined;
        var toks: [key_block]usize = undefined;
        var t = u.lo;
        while (t < u.hi) {
            var n: usize = 0;
            while (t < u.hi and n < key_block) : (t += 1) {
                if (any) |f| if (f[t / ratio] == 0) {
                    t += @as(u32, @intCast(ratio)) - t % @as(u32, @intCast(ratio)) - 1;
                    continue;
                };
                if (t > last_p) break;
                toks[n] = t;
                ks[n] = keys + t * hd;
                vs[n] = values + t * hd;
                n += 1;
            }
            if (n == 0) break;

            kernel.scoreTile(E, hd, qs[0..nq], ks[0..n], scale, tile.s, stride);
            for (views, 0..) |v, r| {
                if (v.flags == null and toks[n - 1] <= v.p) continue;
                for (0..n) |i| {
                    if (v.sees(toks[i])) continue;
                    @memset(tile.s[i * stride + r * per_kv ..][0..per_kv], -std.math.inf(f32));
                }
            }
            softmaxTile(tile.s, stride, nq, n, peak, total, tile.alpha);
            kernel.weighTile(E, hd, nq, tile.s, stride, vs[0..n], tile.alpha, o);
        }
    }
};

/// Updates the running peak and total of every query with a tile of scores `s[t][q]`, and
/// turns the scores into weights. `alpha` is the factor that the sums so far get. A score of
/// minus infinity is a token that the row does not read and gets a weight of zero.
pub fn softmaxTile(s: []f32, stride: usize, nq: usize, nb: usize, peak: []f32, total: []f32, alpha: []f32) void {
    const minus_inf: Vec = @splat(-std.math.inf(f32));
    const zero: Vec = @splat(0);
    var c: usize = 0;
    while (c < nq) : (c += lanes) {
        const old: Vec = peak[c..][0..lanes].*;
        var top = old;
        for (0..nb) |t| top = @max(top, @as(Vec, s[t * stride + c ..][0..lanes].*));
        const safe = @select(f32, top == minus_inf, zero, top);
        const factor = vector.exp(old - safe);
        var sum = @as(Vec, total[c..][0..lanes].*) * factor;
        for (0..nb) |t| {
            const x: Vec = s[t * stride + c ..][0..lanes].*;
            const e = @select(f32, x == minus_inf, zero, vector.exp(x - safe));
            s[t * stride + c ..][0..lanes].* = e;
            sum += e;
        }
        peak[c..][0..lanes].* = top;
        total[c..][0..lanes].* = sum;
        alpha[c..][0..lanes].* = factor;
    }
}

/// Joins the pieces of each head of each row, divides by the total and applies the output gate.
const Join = struct {
    shape: Shape,
    batch: *Batch,
    runs: []const gdp.Run,
    run_of: []const u8,
    groups: []const Group,
    units: []const Unit,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Join = @ptrCast(@alignCast(ctx));
        const heads = self.shape.attn.n_heads;
        for (first..last) |item| self.head(item / heads, item % heads);
    }

    fn head(self: *const Join, t: usize, h: usize) void {
        const a = self.shape.attn;
        const hd: usize = a.head_dim;
        const per_kv = self.shape.perKv();
        const g = h / per_kv;
        const r = self.run_of[t];
        const run = self.runs[r];
        const nq = (run.last - run.first) * per_kv;
        const stride = roundUp(nq, lanes);
        const qi = (t - run.first) * per_kv + h % per_kv;
        const group = self.groups[@as(usize, r) * a.n_kv_heads + g];
        const pieces = self.units[group.first..][0..group.count];
        const b = self.batch;

        var top: f32 = -std.math.inf(f32);
        for (pieces) |u| top = @max(top, b.partial[u.region + stride * hd + qi]);
        const out = b.attn[t][h * hd ..][0..hd];
        @memset(out, 0);
        var sum: f32 = 0;
        for (pieces) |u| {
            const peak = b.partial[u.region + stride * hd + qi];
            const w = vector.exp(@splat(peak - top))[0];
            sum += w * b.partial[u.region + stride * hd + stride + qi];
            kernel.axpy(out, b.partial[u.region + qi * hd ..][0..hd], w);
        }
        const inv = 1.0 / sum;
        const gate = b.qg[t][h * 2 * hd + hd ..][0..hd];
        var i: usize = 0;
        while (i + lanes <= hd) : (i += lanes) {
            out[i..][0..lanes].* = @as(Vec, out[i..][0..lanes].*) * @as(Vec, @splat(inv)) * kernel.sigmoidVec(gate[i..][0..lanes].*);
        }
        while (i < hd) : (i += 1) out[i] = out[i] * inv * kernel.sigmoid(gate[i]);
    }
};

/// The four input projections of the rows `xs`, up to `batch.project` of them in one call. Each
/// row depends on its own input only.
pub fn projectIn(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.AttentionWeights,
    xs: []const []const f32,
) Error!void {
    const n = xs.len;
    if (n == 0 or n > batch.project) return error.Malformed;
    for (xs) |x| if (x.len != batch.shape.hidden) return error.Malformed;
    const projections = [_]struct { tensor: augur_weights.Tensor, rows: [][]f32 }{
        .{ .tensor = w.q_proj, .rows = batch.qg },
        .{ .tensor = w.k_proj, .rows = batch.k },
        .{ .tensor = w.v_proj, .rows = batch.v },
        .{ .tensor = w.index.qk_proj, .rows = batch.iqk },
    };
    var items: [4]gemv.BatchProjection = undefined;
    for (&items, projections, &batch.outs) |*item, p, *column| {
        for (column[0..n], p.rows[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = p.tensor, .xs = xs };
    }
    try gemv.projectBatchMany(exec, &items, scratch);
}

/// The part of `stepRows` between the projections, for the rows `at` and on of the projections that
/// `projectIn` made. Calls follow each other in the order of the rows. A call that fails because a
/// cache is full leaves the caches as they were.
pub fn stepCore(
    exec: *const Context,
    states: []const *State,
    batch: *Batch,
    w: loader.AttentionWeights,
    at: usize,
) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or at + n > batch.project) return error.Malformed;
    const shape = batch.shape;
    for (states) |s| if (!std.meta.eql(s.shape, shape) or s.max_ctx > batch.max_ctx) return error.Malformed;

    var held: [max_rows]gdp.Run = undefined;
    const runs = gdp.runsOf(states, &held);
    var pos: [max_rows]usize = undefined;
    for (runs) |run| {
        const state = states[run.first];
        if (state.len + (run.last - run.first) > state.max_ctx) return error.Full;
        for (run.first..run.last, 0..) |t, i| pos[t] = state.len + i;
    }

    // The core numbers its rows from zero.
    var view = batch.*;
    view.qg = batch.qg[at..];
    view.k = batch.k[at..];
    view.v = batch.v[at..];
    view.iqk = batch.iqk[at..];
    view.attn = batch.attn[at..];
    coreRows(exec, states, &view, w, runs, pos[0..n]);
    batch.stage_ns = view.stage_ns;
    batch.busy_ns = view.busy_ns;
}

/// The output projection of the rows `outs`, which the core filled in the same order.
pub fn projectOut(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.AttentionWeights,
    outs: []const []f32,
) Error!void {
    const n = outs.len;
    if (n == 0 or n > batch.project) return error.Malformed;
    for (outs) |o| if (o.len != batch.shape.hidden) return error.Malformed;
    for (batch.ins[0..n], batch.attn[0..n]) |*view, row| view.* = row;
    try gemv.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.o_proj, .xs = batch.ins[0..n] }}, scratch);
}

/// One token in each row, at the end of the cache of its chat. Rows with the same state are
/// tokens of one chat in order, and each sees the positions before it. Two calls of
/// `projectBatchMany`: the four inputs, and the output projection.
pub fn stepRows(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    states: []const *State,
    batch: *Batch,
    w: loader.AttentionWeights,
    xs: []const []const f32,
    outs: []const []f32,
) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or xs.len != n or outs.len != n) return error.Malformed;
    try projectIn(exec, scratch, batch, w, xs);
    try stepCore(exec, states, batch, w, 0);
    try projectOut(exec, scratch, batch, w, outs);
}

/// The attention of every row, after the keys and values of the call are in the caches.
fn attend(exec: *const Context, states: []const *State, batch: *Batch, runs: []const gdp.Run, pos: []const usize) void {
    const shape = batch.shape;
    const a = shape.attn;
    const ratio: usize = a.index_ratio;
    const budget = shape.budgetBlocks();
    const blocks = batch.blocks();
    const per_kv = shape.perKv();
    const workers = @max(1, @min(batch.slots, exec.workers()));
    const n = states.len;

    // What each row reads. A row that has more blocks than the budget reads the best ones.
    var views: [max_rows]RowView = undefined;
    var sparse: [max_rows]u8 = undefined;
    var sparse_count: usize = 0;
    var run_of: [max_rows]u8 = undefined;
    var score_count: usize = 0;
    for (runs, 0..) |run, r| {
        var first_sparse: usize = run.last;
        for (run.first..run.last) |t| {
            run_of[t] = @intCast(r);
            const complete = (pos[t] + 1) / ratio;
            const is_sparse = complete > budget;
            views[t] = .{ .p = pos[t], .ca = complete * ratio, .ratio = ratio, .flags = if (is_sparse) batch.flags[t * blocks ..].ptr else null };
            if (is_sparse) {
                sparse[sparse_count] = @intCast(t);
                sparse_count += 1;
                first_sparse = @min(first_sparse, t);
            }
        }
        if (first_sparse < run.last) {
            const complete_last = (pos[run.last - 1] + 1) / ratio;
            const piece = roundUp(std.math.divCeil(usize, complete_last, workers) catch unreachable, index_block);
            var lo: usize = 0;
            while (lo < complete_last) : (lo += piece) {
                batch.score_units[score_count] = .{
                    .run = @intCast(r),
                    .first_row = @intCast(first_sparse),
                    .rows = @intCast(run.last - first_sparse),
                    .lo = @intCast(lo),
                    .hi = @intCast(@min(lo + piece, complete_last)),
                };
                score_count += 1;
            }
        }
    }
    if (sparse_count != 0) {
        var mark = if (batch.timed) clockNs() else 0;
        var index: Index = .{ .shape = shape, .states = states, .batch = batch, .runs = runs, .units = batch.score_units[0..score_count], .views = views[0..n] };
        exec.run(score_count, @min(score_count, workers), &index, Index.range);
        batch.lap(.index, &mark);
        var choose: Choose = .{ .shape = shape, .batch = batch, .views = views[0..n], .rows = sparse[0..sparse_count] };
        exec.run(sparse_count, @min(sparse_count, workers), &choose, Choose.range);
        batch.lap(.choose, &mark);
    }

    // Pieces of positions for each key head of each chat. A run with sparse rows is cut so
    // that each piece holds about the same number of blocks that some row reads.
    const hd: usize = a.head_dim;
    var unit_count: usize = 0;
    var region: usize = 0;
    var any: [max_rows]?[*]const u8 = @splat(null);
    const target = std.math.divCeil(usize, 2 * workers, runs.len * a.n_kv_heads) catch unreachable;
    for (runs, 0..) |run, r| {
        const len = pos[run.last - 1] + 1;
        var cuts: [max_pieces + 1]usize = undefined;
        cuts[0] = 0;
        var pieces: usize = 0;
        var sparse_run = false;
        for (run.first..run.last) |t| sparse_run = sparse_run or views[t].flags != null;
        if (sparse_run) {
            const flags = batch.any[r * blocks ..][0..blocks];
            any[r] = flags.ptr;
            const reach = (len + ratio - 1) / ratio;
            @memset(flags[0..reach], 0);
            var first_tail = reach;
            for (run.first..run.last) |t| {
                const complete = (pos[t] + 1) / ratio;
                first_tail = @min(first_tail, complete);
                if (views[t].flags) |f| {
                    for (flags[0..complete], f[0..complete]) |*x, y| x.* |= y;
                } else @memset(flags[0..complete], 1);
            }
            @memset(flags[first_tail..reach], 1);
            var union_blocks: usize = 0;
            for (flags[0..reach]) |x| union_blocks += x;
            const wanted = std.math.clamp(target, 1, max_pieces);
            pieces = @max(1, @min(wanted, std.math.divCeil(usize, union_blocks * ratio, min_piece) catch unreachable));
            const each = std.math.divCeil(usize, union_blocks, pieces) catch unreachable;
            var seen: usize = 0;
            var made: usize = 1;
            for (flags[0..reach], 0..) |x, j| {
                seen += x;
                if (seen == each * made and made < pieces) {
                    cuts[made] = (j + 1) * ratio;
                    made += 1;
                }
            }
            pieces = made;
            cuts[pieces] = len;
        } else {
            const wanted = std.math.clamp(target, 1, max_pieces);
            pieces = @max(1, @min(wanted, std.math.divCeil(usize, len, min_piece) catch unreachable));
            const piece_len = roundUp(std.math.divCeil(usize, len, pieces) catch unreachable, ratio);
            pieces = std.math.divCeil(usize, len, piece_len) catch unreachable;
            for (1..pieces) |i| cuts[i] = i * piece_len;
            cuts[pieces] = len;
        }
        const stride = roundUp((run.last - run.first) * per_kv, lanes);
        for (0..a.n_kv_heads) |g| {
            batch.groups[r * a.n_kv_heads + g] = .{ .first = @intCast(unit_count), .count = 0 };
            for (0..pieces) |i| {
                batch.units[unit_count] = .{ .run = @intCast(r), .g = @intCast(g), .lo = @intCast(cuts[i]), .hi = @intCast(cuts[i + 1]), .region = region };
                unit_count += 1;
                batch.groups[r * a.n_kv_heads + g].count += 1;
                region += stride * (hd + 2);
            }
        }
    }
    std.debug.assert(region <= batch.partial.len);
    var attention: Attend = .{ .shape = shape, .states = states, .batch = batch, .runs = runs, .views = views[0..n], .units = batch.units[0..unit_count], .any = any[0..runs.len] };
    var mark2 = if (batch.timed) clockNs() else 0;
    exec.run(unit_count, @min(unit_count, workers), &attention, Attend.range);
    batch.lap(.attend, &mark2);
    var join: Join = .{ .shape = shape, .batch = batch, .runs = runs, .run_of = run_of[0..n], .groups = batch.groups[0 .. runs.len * a.n_kv_heads], .units = batch.units[0..unit_count] };
    exec.run(n * a.n_heads, @min(n * a.n_heads, workers), &join, Join.range);
    batch.lap(.join, &mark2);
}

/// Everything of `stepRows` between the projections: norms and ropes, cache writes, pooling and
/// the attention. `pos` holds the position of each row. Rows with the same state are one run.
pub fn coreRows(
    exec: *const Context,
    states: []const *State,
    batch: *Batch,
    w: loader.AttentionWeights,
    runs: []const gdp.Run,
    pos: []const usize,
) void {
    const shape = batch.shape;
    const n = states.len;
    var mark = if (batch.timed) clockNs() else 0;
    var prepare: Prepare = .{ .shape = shape, .w = w, .states = states, .batch = batch, .pos = pos };
    exec.run(n, n, &prepare, Prepare.range);
    batch.lap(.prepare, &mark);

    const a = shape.attn;
    const ratio: usize = a.index_ratio;
    var jobs: [2 * max_rows]Pool.Job = undefined;
    var job_count: usize = 0;
    for (runs) |run| {
        const state = states[run.first];
        const before = state.len / ratio;
        const after = (state.len + run.last - run.first) / ratio;
        for (before..after) |block| {
            jobs[job_count] = .{ .state = @intCast(run.first), .block = @intCast(block) };
            job_count += 1;
        }
    }
    var pool: Pool = .{ .shape = shape, .index = w.index, .states = states, .jobs = jobs[0..job_count] };
    exec.run(job_count, job_count, &pool, Pool.range);
    for (runs) |run| states[run.first].len += run.last - run.first;
    batch.lap(.pool, &mark);

    attend(exec, states, batch, runs, pos);
}
