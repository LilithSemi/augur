//! Sparse multi query attention of the Nemo `*` sublayer. All query heads share one key head
//! and one value head, there is no rotary embedding, and every token attends to the best
//! `topk` earlier positions that a small indexer picks.

const std = @import("std");
const augur_weights = @import("augur-weights");
const kv_cache = @import("KvCache.zig");
const KvCache = kv_cache.KvCache;
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const SparseWeights = @import("nemo_loader.zig").SparseWeights;
const gdp = @import("gdp.zig");
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const ops = @import("ops.zig");
const pool = @import("pool.zig");

pub const Error = augur_weights.Error || kv_cache.Error;

/// Below this many multiply-accumulates a pool range costs more than the work.
const parallel_floor = 1 << 15;

/// Most tokens in one `stepBatch`.
const max_run = 32;

/// Rows go beside each other when the rows times this number reach the workers. Fewer rows
/// split the heads of one row.
const rows_beside = 2;

const vector = @import("vector.zig");
const lanes = vector.lanes;
const Vec = vector.Vec;
const expVec = vector.exp;

pub const Dims = struct {
    dim: u32,
    heads: u32,
    head_dim: u32,
    index_heads: u32,
    index_dim: u32,
    topk: u32,
    index_eps: f32,

    pub fn fromConfig(config: NemoConfig) Dims {
        return .{
            .dim = config.dim,
            .heads = config.n_heads,
            .head_dim = config.head_dim,
            .index_heads = config.dsa.n_heads,
            .index_dim = config.dsa.head_dim,
            .topk = config.dsa.topk,
            .index_eps = 1e-6,
        };
    }

    fn attendScale(self: Dims) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));
    }

    fn indexScale(self: Dims) f32 {
        return 1.0 / @sqrt(@as(f32, @floatFromInt(self.index_dim * self.index_heads)));
    }
};

pub const State = struct {
    dims: Dims,
    kv: KvCache,
    /// `[max_ctx, index_dim]`, one indexer key per position.
    ik: []f32,
    scores: []f32,
    order: []u32,
    chosen: []u32,
    probs: []f32,
    slots: usize,
    /// Positions the last step attended to, the first `picked` entries of `chosen`.
    picked: usize,
    qin: []f32,
    iq: []f32,
    iw: []f32,
    ik_raw: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attn: []f32,
    scratch: []f32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, dims: Dims, max_ctx: usize) Error!State {
        if (dims.dim == 0 or dims.heads == 0 or dims.head_dim == 0) return error.Malformed;
        if (dims.index_heads == 0 or dims.index_dim == 0 or dims.topk == 0) return error.Malformed;
        const ik_len = std.math.mul(usize, max_ctx, dims.index_dim) catch return error.Malformed;

        var kv = try KvCache.alloc(allocator, max_ctx, 1, dims.head_dim);
        errdefer kv.free(allocator);

        const selected = @min(dims.topk, max_ctx);
        const slots = exec.workers();
        const q_len = @as(usize, dims.heads) * dims.head_dim;
        const iq_len = @as(usize, dims.index_heads) * dims.index_dim;
        const scratch_cols = @max(dims.dim, q_len);

        const ik = try allocator.alloc(f32, ik_len);
        errdefer allocator.free(ik);
        const scores = try allocator.alloc(f32, max_ctx);
        errdefer allocator.free(scores);
        const order = try allocator.alloc(u32, max_ctx);
        errdefer allocator.free(order);
        const chosen = try allocator.alloc(u32, selected);
        errdefer allocator.free(chosen);
        const probs = try allocator.alloc(f32, dims.heads * selected);
        errdefer allocator.free(probs);
        const qin = try allocator.alloc(f32, dims.dim);
        errdefer allocator.free(qin);
        const iq = try allocator.alloc(f32, iq_len);
        errdefer allocator.free(iq);
        const iw = try allocator.alloc(f32, dims.index_heads);
        errdefer allocator.free(iw);
        const ik_raw = try allocator.alloc(f32, dims.index_dim);
        errdefer allocator.free(ik_raw);
        const q = try allocator.alloc(f32, q_len);
        errdefer allocator.free(q);
        const k = try allocator.alloc(f32, dims.head_dim);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, dims.head_dim);
        errdefer allocator.free(v);
        const attn = try allocator.alloc(f32, q_len);
        errdefer allocator.free(attn);
        const scratch = try allocator.alloc(f32, gemv.scratchLen(exec, scratch_cols));

        return .{
            .dims = dims,
            .kv = kv,
            .ik = ik,
            .scores = scores,
            .order = order,
            .chosen = chosen,
            .probs = probs,
            .slots = slots,
            .picked = 0,
            .qin = qin,
            .iq = iq,
            .iw = iw,
            .ik_raw = ik_raw,
            .q = q,
            .k = k,
            .v = v,
            .attn = attn,
            .scratch = scratch,
        };
    }

    pub fn free(self: *State, allocator: std.mem.Allocator) void {
        self.kv.free(allocator);
        allocator.free(self.ik);
        allocator.free(self.scores);
        allocator.free(self.order);
        allocator.free(self.chosen);
        allocator.free(self.probs);
        allocator.free(self.qin);
        allocator.free(self.iq);
        allocator.free(self.iw);
        allocator.free(self.ik_raw);
        allocator.free(self.q);
        allocator.free(self.k);
        allocator.free(self.v);
        allocator.free(self.attn);
        allocator.free(self.scratch);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.kv.reset();
        self.picked = 0;
    }

    pub fn len(self: State) usize {
        return self.kv.len;
    }
};

/// One token. `x_normed` is the attention norm output, `pos` must equal the cached length
/// and `out` receives the `wo` projection, `dims.dim` long.
pub fn step(exec: *const Context, state: *State, w: *const SparseWeights, x_normed: []const f32, pos: usize, out: []f32) Error!void {
    const d = state.dims;
    std.debug.assert(x_normed.len == d.dim);
    std.debug.assert(out.len == d.dim);
    std.debug.assert(pos == state.kv.len);
    if (pos >= state.kv.max_seq) return error.Full;

    const ind = w.indexer;
    ops.layerNorm(state.qin, x_normed, ind.q_input_norm_weight, ind.q_input_norm_bias, d.index_eps);
    try gemv.projectMany(exec, &.{
        .{ .out = state.iq, .tensor = ind.wq_b, .x = state.qin },
        .{ .out = state.ik_raw, .tensor = ind.wk, .x = x_normed },
        .{ .out = state.iw, .tensor = ind.weights_proj, .x = x_normed },
        .{ .out = state.q, .tensor = w.wq, .x = x_normed },
        .{ .out = state.k, .tensor = w.wk, .x = x_normed },
        .{ .out = state.v, .tensor = w.wv, .x = x_normed },
    }, state.scratch);
    try attendAt(exec, state, w, pos);
    try gemv.gemvTensor(exec, out, w.wo, state.attn, state.scratch);
}

/// Stores the key, the value and the indexer key of a position, and attends with the
/// projections that `state` holds.
fn attendAt(exec: *const Context, state: *State, w: *const SparseWeights, pos: usize) Error!void {
    const d = state.dims;
    const ind = w.indexer;
    const ik_at = state.ik[pos * d.index_dim ..][0..d.index_dim];
    ops.layerNorm(ik_at, state.ik_raw, ind.k_norm_weight, ind.k_norm_bias, d.index_eps);

    try state.kv.append(state.k, state.v);

    const n = pos + 1;
    const input: RowInput = .{
        .iq = state.iq,
        .iw = state.iw,
        .q = state.q,
        .ik = state.ik[0 .. n * d.index_dim],
        .keys = state.kv.keys(),
        .values = state.kv.values(),
    };
    const own: RowScratch = .{ .scores = state.scores, .order = state.order, .chosen = state.chosen, .probs = state.probs };
    state.picked = attendRow(exec, state.slots, d, input, own, state.attn).len;
}

/// What one row reads. `ik` holds the indexer keys of the positions the row may see.
const RowInput = struct {
    iq: []const f32,
    iw: []const f32,
    q: []const f32,
    ik: []const f32,
    keys: []const f32,
    values: []const f32,
};

/// Room for the selection and the attention of one row.
const RowScratch = struct {
    scores: []f32,
    order: []u32,
    chosen: []u32,
    probs: []f32,
};

/// Scores, selects and attends one row. The result is the positions it attended to.
fn attendRow(exec: *const Context, ways: usize, d: Dims, input: RowInput, s: RowScratch, out: []f32) []const u32 {
    const n = input.ik.len / d.index_dim;
    indexScores(exec, d, input.iq, input.iw, input.ik, s.scores[0..n]);
    const sel = selectTopK(s.scores[0..n], d.topk, s.order[0..n], s.chosen);
    attend(exec, ways, d, input, sel, s.probs, out);
    return sel;
}

/// Scratch for the rows of one call, a set for each worker, so the memory does not grow with
/// the number of chats.
pub const Rows = struct {
    gpa: std.mem.Allocator,
    window: usize = 0,
    slots: usize = 0,
    heads: usize = 0,
    topk: usize = 0,
    scores: []f32 = &.{},
    order: []u32 = &.{},
    chosen: []u32 = &.{},
    probs: []f32 = &.{},

    /// Makes room for rows that see up to `window` positions, on up to `slots` workers.
    pub fn reserve(self: *Rows, d: Dims, window: usize, slots: usize) Error!void {
        const new_window = @max(self.window, window);
        const new_slots = @max(self.slots, @max(1, @min(slots, max_run)));
        const new_heads = @max(self.heads, d.heads);
        const new_topk = @max(self.topk, d.topk);
        if (new_window == self.window and new_slots == self.slots and new_heads == self.heads and new_topk == self.topk) return;
        const picks = @min(new_topk, new_window);
        const wide = std.math.mul(usize, new_slots, new_window) catch return error.Malformed;
        const scores = try self.gpa.alloc(f32, wide);
        errdefer self.gpa.free(scores);
        const order = try self.gpa.alloc(u32, wide);
        errdefer self.gpa.free(order);
        const chosen = try self.gpa.alloc(u32, new_slots * picks);
        errdefer self.gpa.free(chosen);
        const probs = try self.gpa.alloc(f32, new_slots * new_heads * picks);
        self.release();
        self.* = .{
            .gpa = self.gpa,
            .window = new_window,
            .slots = new_slots,
            .heads = new_heads,
            .topk = new_topk,
            .scores = scores,
            .order = order,
            .chosen = chosen,
            .probs = probs,
        };
    }

    fn release(self: *Rows) void {
        if (self.scores.len > 0) self.gpa.free(self.scores);
        if (self.order.len > 0) self.gpa.free(self.order);
        if (self.chosen.len > 0) self.gpa.free(self.chosen);
        if (self.probs.len > 0) self.gpa.free(self.probs);
    }

    fn at(self: *const Rows, slot: usize) RowScratch {
        const picks = @min(self.topk, self.window);
        const per_probs = self.heads * picks;
        return .{
            .scores = self.scores[slot * self.window ..][0..self.window],
            .order = self.order[slot * self.window ..][0..self.window],
            .chosen = self.chosen[slot * picks ..][0..picks],
            .probs = self.probs[slot * per_probs ..][0..per_probs],
        };
    }
};

/// Stores the key, the value and the indexer key of one position without attending. The
/// result is the same as the cache entry that `step` makes.
pub fn append(exec: *const Context, state: *State, w: *const SparseWeights, x_normed: []const f32, pos: usize) Error!void {
    const d = state.dims;
    std.debug.assert(x_normed.len == d.dim);
    std.debug.assert(pos == state.kv.len);
    if (pos >= state.kv.max_seq) return error.Full;

    const ind = w.indexer;
    try gemv.projectMany(exec, &.{
        .{ .out = state.ik_raw, .tensor = ind.wk, .x = x_normed },
        .{ .out = state.k, .tensor = w.wk, .x = x_normed },
        .{ .out = state.v, .tensor = w.wv, .x = x_normed },
    }, state.scratch);
    ops.layerNorm(state.ik[pos * d.index_dim ..][0..d.index_dim], state.ik_raw, ind.k_norm_weight, ind.k_norm_bias, d.index_eps);
    try state.kv.append(state.k, state.v);
}

/// `append` for several consecutive positions from `start` on. Every projection matrix is read
/// once for all of them.
pub fn appendBatch(
    exec: *const Context,
    state: *State,
    batch: *Batch,
    scratch: gemv.BatchScratch,
    w: *const SparseWeights,
    xs: []const []const f32,
    start: usize,
) Error!void {
    const d = state.dims;
    const n = xs.len;
    std.debug.assert(start == state.kv.len);
    if (n > max_run or n > batch.k.len) return error.Malformed;
    if (start + n > state.kv.max_seq) return error.Full;

    const ind = w.indexer;
    const targets = [_][][]f32{ batch.ik_raw, batch.k, batch.v };
    const tensors = [_]augur_weights.Tensor{ ind.wk, w.wk, w.wv };
    var views: [3][max_run][]f32 = undefined;
    var items: [3]gemv.BatchProjection = undefined;
    for (&items, &views, targets, tensors) |*item, *column, target, tensor| {
        for (column[0..n], target[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = tensor, .xs = xs };
    }
    try gemv.projectBatchMany(exec, &items, scratch);
    for (0..n) |t| {
        ops.layerNorm(state.ik[(start + t) * d.index_dim ..][0..d.index_dim], batch.ik_raw[t], ind.k_norm_weight, ind.k_norm_bias, d.index_eps);
        try state.kv.append(batch.k[t], batch.v[t]);
    }
}

/// Forgets the positions from `len` on. The next position to arrive is `len`.
pub fn truncate(state: *State, len: usize) void {
    std.debug.assert(len <= state.kv.len);
    state.kv.len = len;
}

/// Room for the projections of a run of tokens, so each weight is read once for the run.
pub const Batch = struct {
    qin: [][]f32,
    iq: [][]f32,
    iw: [][]f32,
    ik_raw: [][]f32,
    q: [][]f32,
    k: [][]f32,
    v: [][]f32,
    attn: [][]f32,
    out_views: [][]f32,
    in_views: [][]const f32,
    /// Time in the attention of `stepRows`, without the projections.
    attend_ns: u64 = 0,
    /// Grows when a call needs more. `reserve` makes the room before the first call.
    rows_scratch: Rows,

    pub fn alloc(gpa: std.mem.Allocator, dims: Dims, width: usize) Error!Batch {
        if (width == 0) return error.Malformed;
        const q_len = @as(usize, dims.heads) * dims.head_dim;
        const iq_len = @as(usize, dims.index_heads) * dims.index_dim;
        var self: Batch = std.mem.zeroInit(Batch, .{ .rows_scratch = Rows{ .gpa = gpa } });
        errdefer self.free(gpa);
        self.qin = try rows(gpa, width, dims.dim);
        self.iq = try rows(gpa, width, iq_len);
        self.iw = try rows(gpa, width, dims.index_heads);
        self.ik_raw = try rows(gpa, width, dims.index_dim);
        self.q = try rows(gpa, width, q_len);
        self.k = try rows(gpa, width, dims.head_dim);
        self.v = try rows(gpa, width, dims.head_dim);
        self.attn = try rows(gpa, width, q_len);
        self.out_views = try gpa.alloc([]f32, width);
        self.in_views = try gpa.alloc([]const f32, width);
        return self;
    }

    /// Makes room for rows that see up to `window` positions, on up to `slots` workers.
    pub fn reserve(self: *Batch, dims: Dims, window: usize, slots: usize) Error!void {
        try self.rows_scratch.reserve(dims, window, slots);
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        self.rows_scratch.release();
        if (self.in_views.len > 0) gpa.free(self.in_views);
        if (self.out_views.len > 0) gpa.free(self.out_views);
        inline for (.{ "attn", "v", "k", "q", "ik_raw", "iw", "iq", "qin" }) |name| freeRows(gpa, @field(self, name));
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

/// Runs `step` for the tokens `xs` at the positions from `start` on, and reads every projection
/// matrix once for all of them. `outs[t]` gets the same values as `step` gives for token `t`.
/// The cache keeps all of the positions, `truncate` drops the ones that are not wanted.
pub fn stepBatch(
    exec: *const Context,
    state: *State,
    batch: *Batch,
    scratch: gemv.BatchScratch,
    w: *const SparseWeights,
    xs: []const []const f32,
    start: usize,
    outs: []const []f32,
) Error!void {
    const d = state.dims;
    const n = xs.len;
    std.debug.assert(outs.len == n and n <= batch.qin.len);
    std.debug.assert(start == state.kv.len);
    if (start + n > state.kv.max_seq) return error.Full;

    const ind = w.indexer;
    for (xs, batch.qin[0..n]) |x, qin| {
        std.debug.assert(x.len == d.dim);
        ops.layerNorm(qin, x, ind.q_input_norm_weight, ind.q_input_norm_bias, d.index_eps);
    }
    if (n > max_run) return error.Malformed;
    for (batch.in_views[0..n], batch.qin[0..n]) |*view, row| view.* = row;
    const targets = [_][][]f32{ batch.iq, batch.ik_raw, batch.iw, batch.q, batch.k, batch.v };
    const tensors = [_]augur_weights.Tensor{ ind.wq_b, ind.wk, ind.weights_proj, w.wq, w.wk, w.wv };
    var views: [6][max_run][]f32 = undefined;
    var items: [6]gemv.BatchProjection = undefined;
    for (&items, &views, targets, tensors, 0..) |*item, *column, target, tensor, i| {
        for (column[0..n], target[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = tensor, .xs = if (i == 0) batch.in_views[0..n] else xs };
    }
    try gemv.projectBatchMany(exec, &items, scratch);

    var same: [max_run]*State = @splat(state);
    try attendRows(exec, same[0..n], &.{.{ .first = 0, .last = n }}, batch, w);
    for (batch.in_views[0..n], batch.attn[0..n]) |*view, row| view.* = row;
    try gemv.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, scratch);
}

const Attend = struct {
    exec: *const Context,
    states: []const *State,
    batch: *Batch,
    /// Positions that each row may see.
    seen: [max_run]usize,
    /// The row that ends the run of its state.
    ends_run: [max_run]bool,

    fn rowInput(self: *const Attend, t: usize) RowInput {
        const b = self.batch;
        const state = self.states[t];
        return .{
            .iq = b.iq[t],
            .iw = b.iw[t],
            .q = b.q[t],
            .ik = state.ik[0 .. self.seen[t] * state.dims.index_dim],
            .keys = state.kv.keys(),
            .values = state.kv.values(),
        };
    }

    fn finish(self: *const Attend, t: usize, sel: []const u32) void {
        if (!self.ends_run[t]) return;
        const b = self.batch;
        const state = self.states[t];
        state.picked = sel.len;
        @memcpy(state.chosen[0..sel.len], sel);
        @memcpy(state.iq, b.iq[t]);
        @memcpy(state.iw, b.iw[t]);
        @memcpy(state.ik_raw, b.ik_raw[t]);
        @memcpy(state.q, b.q[t]);
        @memcpy(state.k, b.k[t]);
        @memcpy(state.v, b.v[t]);
        @memcpy(state.attn, b.attn[t]);
    }

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Attend = @ptrCast(@alignCast(ctx));
        for (first..last) |t| self.one(t, slot);
    }

    fn one(self: *Attend, t: usize, slot: usize) void {
        const state = self.states[t];
        // A call from a worker runs inline, so rows go beside each other when there are many
        // and one row alone splits its heads.
        const sel = attendRow(self.exec, state.slots, state.dims, self.rowInput(t), self.batch.rows_scratch.at(slot), self.batch.attn[t]);
        self.finish(t, sel);
    }
};

/// Stores the keys and values of every row, then attends the rows. A row sees its own position
/// and the ones before it, so the rows do not wait for each other. `batch` holds the projections.
/// A call that fails leaves the caches as they were.
fn attendRows(exec: *const Context, states: []const *State, runs: []const gdp.Run, batch: *Batch, w: *const SparseWeights) Error!void {
    const n = states.len;
    const d = states[0].dims;
    const ind = w.indexer;
    var window: usize = 0;
    for (runs) |run| {
        const kv = states[run.first].kv;
        if (kv.len + (run.last - run.first) > kv.max_seq) return error.Full;
        window = @max(window, kv.len + (run.last - run.first));
    }
    try batch.rows_scratch.reserve(d, window, exec.workers());

    var work: Attend = .{ .exec = exec, .states = states, .batch = batch, .seen = undefined, .ends_run = @splat(false) };
    for (runs) |run| work.ends_run[run.last - 1] = true;
    for (states, 0..) |state, t| {
        const at = state.kv.len;
        ops.layerNorm(state.ik[at * d.index_dim ..][0..d.index_dim], batch.ik_raw[t], ind.k_norm_weight, ind.k_norm_bias, d.index_eps);
        try state.kv.append(batch.k[t], batch.v[t]);
        work.seen[t] = at + 1;
    }

    const slots = @min(batch.rows_scratch.slots, exec.workers());
    if (n >= 2 and n * rows_beside >= slots) {
        exec.run(n, @min(n, slots), &work, Attend.range);
    } else {
        for (0..n) |t| work.one(t, 0);
    }
}

/// `step` for one token in each row, at the end of the cache of its chat. Rows with the same state
/// are tokens of one chat in order. Every projection matrix is read once for all rows.
pub fn stepRows(
    exec: *const Context,
    states: []const *State,
    batch: *Batch,
    scratch: gemv.BatchScratch,
    w: *const SparseWeights,
    xs: []const []const f32,
    outs: []const []f32,
) Error!void {
    const n = states.len;
    if (n == 0 or n > max_run or n > batch.qin.len or xs.len != n or outs.len != n) return error.Malformed;
    const d = states[0].dims;
    const ind = w.indexer;
    var held: [max_run]gdp.Run = undefined;
    const runs = gdp.runsOf(states, &held);
    for (runs) |run| {
        const kv = states[run.first].kv;
        if (kv.len + (run.last - run.first) > kv.max_seq) return error.Full;
    }
    for (xs, batch.qin[0..n], batch.in_views[0..n]) |x, qin, *view| {
        ops.layerNorm(qin, x, ind.q_input_norm_weight, ind.q_input_norm_bias, d.index_eps);
        view.* = qin;
    }
    const targets = [_][][]f32{ batch.iq, batch.ik_raw, batch.iw, batch.q, batch.k, batch.v };
    const tensors = [_]augur_weights.Tensor{ ind.wq_b, ind.wk, ind.weights_proj, w.wq, w.wk, w.wv };
    var views: [6][max_run][]f32 = undefined;
    var items: [6]gemv.BatchProjection = undefined;
    for (&items, &views, targets, tensors, 0..) |*item, *column, target, tensor, i| {
        for (column[0..n], target[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = tensor, .xs = if (i == 0) batch.in_views[0..n] else xs };
    }
    try gemv.projectBatchMany(exec, &items, scratch);

    const at = @import("profile.zig").now();
    try attendRows(exec, states, runs, batch, w);
    batch.attend_ns += @import("profile.zig").now() - at;

    for (batch.in_views[0..n], batch.attn[0..n]) |*view, row| view.* = row;
    try gemv.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, scratch);
}

/// Runs `step` for `n` consecutive tokens starting at `start`. `out` is `[n, dim]`.
pub fn chunk(exec: *const Context, state: *State, w: *const SparseWeights, x_normed: []const f32, start: usize, out: []f32) Error!void {
    const dim = state.dims.dim;
    std.debug.assert(x_normed.len % dim == 0);
    std.debug.assert(out.len == x_normed.len);
    const n = x_normed.len / dim;
    for (0..n) |t| {
        try step(exec, state, w, x_normed[t * dim ..][0..dim], start + t, out[t * dim ..][0..dim]);
    }
}

const ScoreJob = struct {
    dims: Dims,
    iq: []const f32,
    iw: []const f32,
    ik: []const f32,
    scores: []f32,

    fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const ScoreJob = @ptrCast(@alignCast(ctx));
        const d = self.dims;
        const scale = d.indexScale();
        for (first..last) |s| {
            const key = self.ik[s * d.index_dim ..][0..d.index_dim];
            var total: f32 = 0;
            for (0..d.index_heads) |h| {
                const dot_value = dot(self.iq[h * d.index_dim ..][0..d.index_dim], key);
                total += self.iw[h] * scale * @max(dot_value, 0);
            }
            self.scores[s] = total;
        }
    }
};

/// Fills `scores[s]` for every cached indexer key `ik[s]`, `[n, index_dim]`.
pub fn indexScores(exec: *const Context, d: Dims, iq: []const f32, iw: []const f32, ik: []const f32, scores: []f32) void {
    std.debug.assert(ik.len == scores.len * d.index_dim);
    var job = ScoreJob{ .dims = d, .iq = iq, .iw = iw, .ik = ik, .scores = scores };
    const work = scores.len * d.index_heads * d.index_dim;
    if (work < parallel_floor) return ScoreJob.run(&job, 0, scores.len, 0);
    exec.run(scores.len, exec.workers(), &job, ScoreJob.run);
}

/// The score as a whole number that orders like the float. Zero of either sign is one value.
fn rank(score: f32) u32 {
    const bits: u32 = @bitCast(if (score == 0) @as(f32, 0) else score);
    return if (bits >> 31 == 1) ~bits else bits | 0x80000000;
}

/// Writes the indices of the `k` highest scores to `out`, ascending, and returns them. A tie
/// goes to the lower index. `order` is scratch the length of `scores`. When there are `k`
/// scores or fewer every index is returned.
///
/// The `k`-th highest rank is found one digit at a time with counts, then one pass in index
/// order takes every score above it and the first ties with it.
pub fn selectTopK(scores: []const f32, k: usize, order: []u32, out: []u32) []const u32 {
    std.debug.assert(order.len == scores.len);
    std.debug.assert(out.len >= @min(k, scores.len));
    const n = scores.len;
    if (n <= k) {
        for (out[0..n], 0..) |*o, i| o.* = @intCast(i);
        return out[0..n];
    }

    var counts: [1 << 11]u32 = @splat(0);
    for (scores, order) |s, *r| {
        r.* = rank(s);
        counts[r.* >> 21] += 1;
    }
    var need = k;
    var found: u32 = 0;
    inline for (.{ .{ 21, 11 }, .{ 10, 11 }, .{ 0, 10 } }, 0..) |digit, pass| {
        const shift: u5 = digit[0];
        const width: u5 = digit[1];
        if (pass > 0) {
            @memset(counts[0 .. 1 << width], 0);
            const above = shift + width;
            for (order) |r| {
                if (r >> above == found >> above) counts[(r >> shift) & ((1 << width) - 1)] += 1;
            }
        }
        var d: usize = (1 << width) - 1;
        while (counts[d] < need) : (d -= 1) need -= counts[d];
        found |= @as(u32, @intCast(d)) << shift;
    }

    // `need` is now how many scores that equal the threshold are taken.
    var held: usize = 0;
    for (order, 0..) |r, i| {
        if (r > found or (r == found and need > 0)) {
            if (r == found) need -= 1;
            out[held] = @intCast(i);
            held += 1;
            if (held == k) break;
        }
    }
    return out[0..k];
}

const AttendJob = struct {
    dims: Dims,
    q: []const f32,
    keys: []const f32,
    values: []const f32,
    sel: []const u32,
    probs: []f32,
    out: []f32,

    /// `out += probs[i] * values[some[i]]`. A lane stays in its register for all rows of the block.
    fn addValues(self: *const AttendJob, out: []f32, some: []const u32, probs: []const f32) void {
        const hd = out.len;
        var i: usize = 0;
        // Four sums side by side, since each addition waits for the one before it.
        while (i + 4 * lanes <= hd) : (i += 4 * lanes) {
            var sums: [4]Vec = undefined;
            inline for (&sums, 0..) |*sum, k| sum.* = out[i + k * lanes ..][0..lanes].*;
            for (some, probs) |s, p| {
                const row = self.values[@as(usize, s) * hd + i ..][0 .. 4 * lanes];
                inline for (&sums, 0..) |*sum, k| sum.* = @mulAdd(Vec, @splat(p), row[k * lanes ..][0..lanes].*, sum.*);
            }
            inline for (sums, 0..) |sum, k| out[i + k * lanes ..][0..lanes].* = sum;
        }
        while (i + lanes <= hd) : (i += lanes) {
            var sum: Vec = out[i..][0..lanes].*;
            for (some, probs) |s, p| sum = @mulAdd(Vec, @splat(p), self.values[@as(usize, s) * hd + i ..][0..lanes].*, sum);
            out[i..][0..lanes].* = sum;
        }
        while (i < hd) : (i += 1) for (some, probs) |s, p| {
            out[i] += p * self.values[@as(usize, s) * hd + i];
        };
    }

    /// Positions that all heads of a range work on before the next ones. Their keys fit in the first
    /// cache, so each key and value comes from memory once and not once for each head.
    const block = 16;

    fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *const AttendJob = @ptrCast(@alignCast(ctx));
        const hd: usize = self.dims.head_dim;
        const n = self.sel.len;
        const scale = self.dims.attendScale();
        var at: usize = 0;
        while (at < n) : (at += block) {
            const some = self.sel[at..@min(at + block, n)];
            for (first..last) |h| {
                const qh = self.q[h * hd ..][0..hd];
                const probs = self.probs[h * n + at ..][0..some.len];
                var i: usize = 0;
                while (i + 4 <= some.len) : (i += 4) {
                    var rows: [4][]const f32 = undefined;
                    for (&rows, some[i..][0..4]) |*row, s| row.* = self.keys[@as(usize, s) * hd ..][0..hd];
                    for (probs[i..][0..4], dot4(qh, rows)) |*p, v| p.* = v * scale;
                }
                while (i < some.len) : (i += 1) probs[i] = dot(qh, self.keys[@as(usize, some[i]) * hd ..][0..hd]) * scale;
            }
        }
        for (first..last) |h| {
            const probs = self.probs[h * n ..][0..n];
            var peak: f32 = -std.math.inf(f32);
            for (probs) |p| peak = @max(peak, p);
            expRow(probs, peak);
            @memset(self.out[h * hd ..][0..hd], 0);
        }
        at = 0;
        while (at < n) : (at += block) {
            const some = self.sel[at..@min(at + block, n)];
            for (first..last) |h| {
                const oh = self.out[h * hd ..][0..hd];
                self.addValues(oh, some, self.probs[h * n + at ..][0..some.len]);
            }
        }
        for (first..last) |h| {
            var total: f32 = 0;
            for (self.probs[h * n ..][0..n]) |p| total += p;
            const inv = 1.0 / total;
            for (self.out[h * hd ..][0..hd]) |*o| o.* *= inv;
        }
    }
};

fn attend(exec: *const Context, ways: usize, d: Dims, input: RowInput, sel: []const u32, probs: []f32, out: []f32) void {
    var job = AttendJob{
        .dims = d,
        .q = input.q,
        .keys = input.keys,
        .values = input.values,
        .sel = sel,
        .probs = probs,
        .out = out,
    };
    const work = sel.len * d.heads * d.head_dim * 2;
    if (work < parallel_floor) return AttendJob.run(&job, 0, d.heads, 0);
    exec.run(d.heads, @min(ways, d.heads), &job, AttendJob.run);
}

/// `exp(row[i] - peak)`, with a largest relative error of about 1.2e-7.
fn expRow(row: []f32, peak: f32) void {
    var i: usize = 0;
    while (i + lanes <= row.len) : (i += lanes) {
        row[i..][0..lanes].* = expVec(@as(Vec, row[i..][0..lanes].*) - @as(Vec, @splat(peak)));
    }
    while (i < row.len) : (i += 1) row[i] = expVec(@splat(row[i] - peak))[0];
}

/// `dot` of `a` with four rows at once, with the same results.
fn dot4(a: []const f32, rows: [4][]const f32) [4]f32 {
    var acc0: [4]Vec = @splat(@splat(0));
    var acc1: [4]Vec = @splat(@splat(0));
    var i: usize = 0;
    while (i + 2 * lanes <= a.len) : (i += 2 * lanes) {
        const x: Vec = a[i..][0..lanes].*;
        const y: Vec = a[i + lanes ..][0..lanes].*;
        inline for (0..4) |k| {
            acc0[k] += x * @as(Vec, rows[k][i..][0..lanes].*);
            acc1[k] += y * @as(Vec, rows[k][i + lanes ..][0..lanes].*);
        }
    }
    var out: [4]f32 = undefined;
    inline for (0..4) |k| out[k] = @reduce(.Add, acc0[k] + acc1[k]);
    while (i < a.len) : (i += 1) {
        for (&out, rows) |*o, row| o.* += a[i] * row[i];
    }
    return out;
}

fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc0: Vec = @splat(0);
    var acc1: Vec = @splat(0);
    var i: usize = 0;
    while (i + 2 * lanes <= a.len) : (i += 2 * lanes) {
        acc0 += @as(Vec, a[i..][0..lanes].*) * @as(Vec, b[i..][0..lanes].*);
        acc1 += @as(Vec, a[i + lanes ..][0..lanes].*) * @as(Vec, b[i + lanes ..][0..lanes].*);
    }
    var total = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) total += a[i] * b[i];
    return total;
}
