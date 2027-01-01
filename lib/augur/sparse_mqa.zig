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
const packed_rows = @import("rows.zig");

pub const Error = augur_weights.Error || kv_cache.Error;

/// Below this many multiply-accumulates a pool range costs more than the work.
const parallel_floor = 1 << 15;

/// Most rows in one call.
pub const max_block = gdp.max_block;
const max_run = 32;

/// The rows of one chat that one worker takes through the cache together, so that they share each key
/// and value that comes from memory.
const group_rows = 8;

/// Rows go beside each other when the rows times this number reach the workers. Otherwise the workers
/// share the positions of each row.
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
    held: Scratch,
    chosen: []u32,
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

        const slots = exec.workers();
        const q_len = @as(usize, dims.heads) * dims.head_dim;
        const iq_len = @as(usize, dims.index_heads) * dims.index_dim;
        const scratch_cols = @max(dims.dim, q_len);

        const ik = try allocator.alloc(f32, ik_len);
        errdefer allocator.free(ik);
        var held: Scratch = try .alloc(allocator, 1, max_ctx, dims.topk, dims.heads, dims.head_dim);
        errdefer held.free(allocator);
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
            .held = held,
            .chosen = held.chosen,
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
        self.held.free(allocator);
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
    var jobs = [1]AttendJob{.init(d, input, state.held.at(0), state.attn)};
    attendFew(exec, state.slots, &jobs);
    state.picked = jobs[0].sel.len;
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
    /// The sum of the values of each span, `[span][head][head_dim]`.
    parts: []f32,
    /// The highest product and the sum of the weights of each span, `[span][2][head]`.
    tops: []f32,
};

/// Room for `places` rows that see up to `window` positions.
const Scratch = struct {
    window: usize = 0,
    picks: usize = 0,
    heads: usize = 0,
    head_dim: usize = 0,
    scores: []f32 = &.{},
    order: []u32 = &.{},
    chosen: []u32 = &.{},
    probs: []f32 = &.{},
    parts: []f32 = &.{},
    tops: []f32 = &.{},

    fn alloc(gpa: std.mem.Allocator, places: usize, window: usize, topk: usize, heads: usize, head_dim: usize) error{ OutOfMemory, Malformed }!Scratch {
        var self: Scratch = .{ .window = window, .picks = @min(topk, window), .heads = heads, .head_dim = head_dim };
        errdefer self.free(gpa);
        const wide = std.math.mul(usize, places, window) catch return error.Malformed;
        const spans = places * most_spans;
        self.scores = try gpa.alloc(f32, wide);
        self.order = try gpa.alloc(u32, wide);
        self.chosen = try gpa.alloc(u32, places * self.picks);
        self.probs = try gpa.alloc(f32, places * heads * self.picks);
        self.parts = try gpa.alloc(f32, spans * heads * head_dim);
        self.tops = try gpa.alloc(f32, spans * 2 * heads);
        return self;
    }

    fn free(self: *Scratch, gpa: std.mem.Allocator) void {
        inline for (.{ "scores", "order", "chosen", "probs", "parts", "tops" }) |name| if (@field(self, name).len > 0) gpa.free(@field(self, name));
        self.* = .{};
    }

    fn at(self: *const Scratch, place: usize) RowScratch {
        const probs = self.heads * self.picks;
        const parts = most_spans * self.heads * self.head_dim;
        const tops = most_spans * 2 * self.heads;
        return .{
            .scores = self.scores[place * self.window ..][0..self.window],
            .order = self.order[place * self.window ..][0..self.window],
            .chosen = self.chosen[place * self.picks ..][0..self.picks],
            .probs = self.probs[place * probs ..][0..probs],
            .parts = self.parts[place * parts ..][0..parts],
            .tops = self.tops[place * tops ..][0..tops],
        };
    }
};

/// The chosen positions come in up to this many spans, each with a sum of its own. The sums are then
/// added in order, so the result does not depend on how workers share the spans.
const most_spans = 16;

/// The positions of each span when there are `n`, whole tiles.
fn spanOf(n: usize) usize {
    return std.mem.alignForward(usize, @max(1, (n + most_spans - 1) / most_spans), AttendJob.tile);
}

fn spansOf(n: usize) usize {
    return (n + spanOf(n) - 1) / spanOf(n);
}

/// Scratch for the rows of one call, a set for each worker, so the memory does not grow with
/// the number of chats.
pub const Rows = struct {
    gpa: std.mem.Allocator,
    slots: usize = 0,
    /// The rows that a worker has room for.
    sets: usize = 1,
    topk: usize = 0,
    held: Scratch = .{},

    /// Makes room for rows that see up to `window` positions, on up to `slots` workers.
    pub fn reserve(self: *Rows, d: Dims, window: usize, slots: usize) Error!void {
        const h = &self.held;
        const new_window = @max(h.window, window);
        const new_slots = @max(self.slots, @max(1, @min(slots, max_run)));
        const new_heads = @max(h.heads, d.heads);
        const new_dim = @max(h.head_dim, d.head_dim);
        const new_topk = @max(self.topk, d.topk);
        if (new_window == h.window and new_slots == self.slots and new_heads == h.heads and new_dim == h.head_dim and new_topk == self.topk) return;
        const next: Scratch = try .alloc(self.gpa, new_slots * self.sets, new_window, new_topk, new_heads, new_dim);
        h.free(self.gpa);
        self.held = next;
        self.slots = new_slots;
        self.topk = new_topk;
    }

    fn release(self: *Rows) void {
        self.held.free(self.gpa);
    }

    /// The room of row `set` of a worker.
    fn at(self: *const Rows, slot: usize, set: usize) RowScratch {
        std.debug.assert(set < self.sets);
        return self.held.at(slot * self.sets + set);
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
    if (n > max_block or n > batch.k.len) return error.Malformed;
    if (start + n > state.kv.max_seq) return error.Full;

    const ind = w.indexer;
    const targets = [_][][]f32{ batch.ik_raw, batch.k, batch.v };
    const tensors = [_]augur_weights.Tensor{ ind.wk, w.wk, w.wv };
    var views: [3][max_block][]f32 = undefined;
    var items: [3]gemv.BatchProjection = undefined;
    for (&items, &views, targets, tensors) |*item, *column, target, tensor| {
        for (column[0..n], target[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = tensor, .xs = xs };
    }
    try gemv.projectBlocks(exec, &items, scratch);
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
        var self: Batch = std.mem.zeroInit(Batch, .{ .rows_scratch = Rows{ .gpa = gpa, .sets = @min(width, group_rows) } });
        errdefer self.free(gpa);
        self.qin = try packed_rows.alloc(f32, gpa, width, dims.dim);
        self.iq = try packed_rows.alloc(f32, gpa, width, iq_len);
        self.iw = try packed_rows.alloc(f32, gpa, width, dims.index_heads);
        self.ik_raw = try packed_rows.alloc(f32, gpa, width, dims.index_dim);
        self.q = try packed_rows.alloc(f32, gpa, width, q_len);
        self.k = try packed_rows.alloc(f32, gpa, width, dims.head_dim);
        self.v = try packed_rows.alloc(f32, gpa, width, dims.head_dim);
        self.attn = try packed_rows.alloc(f32, gpa, width, q_len);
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
        inline for (.{ "attn", "v", "k", "q", "ik_raw", "iw", "iq", "qin" }) |name| packed_rows.free(f32, gpa, @field(self, name));
        self.* = undefined;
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
    std.debug.assert(start == state.kv.len);
    if (xs.len > max_run) return error.Malformed;
    const same: [max_run]*State = @splat(state);
    return stepRows(exec, same[0..xs.len], batch, scratch, w, xs, outs);
}

const Attend = struct {
    states: []const *State,
    batch: *Batch,
    /// Positions that each row may see.
    seen: [max_block]usize,
    /// The row that ends the run of its state.
    ends_run: [max_block]bool,
    /// The rows that go through the cache together, in a call with many rows.
    groups: []const gdp.Run = &.{},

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

    fn job(self: *const Attend, t: usize, slot: usize, set: usize) AttendJob {
        return .init(self.states[t].dims, self.rowInput(t), self.batch.rows_scratch.at(slot, set), self.batch.attn[t]);
    }

    /// Takes the rows `g` of one chat through the cache. With `exec` the pool shares the work of these few
    /// rows, and without it this worker does all of it.
    fn together(self: *const Attend, exec: ?*const Context, g: gdp.Run, slot: usize) void {
        var held: [group_rows]AttendJob = undefined;
        const jobs = held[0 .. g.last - g.first];
        for (jobs, g.first.., 0..) |*to, t, set| to.* = self.job(t, slot, set);
        if (exec) |e| attendFew(e, e.workers(), jobs) else attendAlone(jobs);
        for (jobs, g.first..) |*done, t| self.finish(t, done.sel);
    }

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *const Attend = @ptrCast(@alignCast(ctx));
        for (self.groups[first..last]) |g| self.together(null, g, slot);
    }
};

/// Calls `work` for the chosen positions of each job that are in a tile, tile after tile, so that the jobs
/// share each key and value that comes from memory.
fn eachTile(jobs: []const AttendJob, comptime work: fn (*const AttendJob, usize, usize) void) void {
    var most: usize = 0;
    for (jobs) |*job| most = @max(most, job.seen());
    var next: [group_rows]usize = @splat(0);
    var end: usize = 0;
    while (end < most) {
        end += AttendJob.tile;
        for (jobs, next[0..jobs.len]) |*job, *from| {
            var to = from.*;
            while (to < job.sel.len and job.sel[to] < end) to += 1;
            if (to != from.*) work(job, from.*, to);
            from.* = to;
        }
    }
}

/// Selects and attends rows of one chat on the calling worker.
fn attendAlone(jobs: []AttendJob) void {
    var most: usize = 0;
    for (jobs) |*job| if (job.selects()) {
        most = @max(most, job.seen());
    };
    var at: usize = 0;
    while (at < most) : (at += score_tile) for (jobs) |*job| if (job.selects()) job.index(at, at + score_tile);
    for (jobs) |*job| {
        job.select();
        job.folds = true;
    }
    eachTile(jobs, AttendJob.score);
    for (jobs) |*job| {
        for (0..spansOf(job.sel.len)) |k| job.top(k);
        for (0..spansOf(job.sel.len)) |k| job.weigh(k);
    }
    eachTile(jobs, AttendJob.add);
    for (jobs) |*job| for (0..job.dims.heads) |h| job.join(h);
}

/// `attendAlone` with the work shared by position, so each key and value goes to one worker only.
fn attendFew(exec: *const Context, ways: usize, jobs: []AttendJob) void {
    const d = jobs[0].dims;
    var positions: usize = 0;
    var products: usize = 0;
    for (jobs) |*job| {
        if (job.selects()) positions = @max(positions, job.seen());
        products += @min(job.seen(), d.topk) * d.heads * d.head_dim * 2;
    }
    if (products < parallel_floor) return attendAlone(jobs);
    var shared: Shared = .{ .jobs = jobs };
    if (positions != 0) exec.run((positions + score_tile - 1) / score_tile, ways, &shared, Shared.index);
    exec.run(jobs.len, ways, &shared, Shared.select);
    var spans: usize = 0;
    for (jobs) |*job| spans = @max(spans, spansOf(job.sel.len));
    exec.run(spans, ways, &shared, Shared.score);
    exec.run(spans, ways, &shared, Shared.add);
    exec.run(jobs.len * d.heads, ways, &shared, Shared.join);
}

const score_tile = 32;

/// The steps of `attendFew`. Each one waits for the step before.
const Shared = struct {
    jobs: []AttendJob,

    fn of(ctx: *anyopaque) []AttendJob {
        const self: *const Shared = @ptrCast(@alignCast(ctx));
        return self.jobs;
    }

    fn index(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        for (first..last) |i| for (of(ctx)) |*job| if (job.selects()) job.index(i * score_tile, (i + 1) * score_tile);
    }

    fn select(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        for (of(ctx)[first..last]) |*job| job.select();
    }

    fn score(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        for (first..last) |k| {
            eachPiece(of(ctx), k, AttendJob.score);
            for (of(ctx)) |*job| if (k < spansOf(job.sel.len)) job.top(k);
        }
    }

    fn add(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        for (first..last) |k| {
            for (of(ctx)) |*job| if (k < spansOf(job.sel.len)) job.weigh(k);
            eachPiece(of(ctx), k, AttendJob.add);
        }
    }

    fn join(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const jobs = of(ctx);
        const heads = jobs[0].dims.heads;
        for (first..last) |i| jobs[i / heads].join(i % heads);
    }

    /// Calls `work` for the tiles of span `k` of each job.
    fn eachPiece(jobs: []const AttendJob, k: usize, comptime work: fn (*const AttendJob, usize, usize) void) void {
        var from: usize = 0;
        var left = true;
        while (left) : (from += AttendJob.tile) {
            left = false;
            for (jobs) |*job| {
                const own = spanOf(job.sel.len);
                const at = k * own + from;
                if (from >= own or at >= job.sel.len) continue;
                work(job, at, @min(at + AttendJob.tile, job.sel.len));
                left = true;
            }
        }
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
        // The room is for the longest text that the chat can hold. With the length of today every pass
        // of a growing text would allocate all of it again.
        window = @max(window, kv.max_seq);
    }
    try batch.rows_scratch.reserve(d, window, exec.workers());

    var work: Attend = .{ .states = states, .batch = batch, .seen = undefined, .ends_run = @splat(false) };
    for (runs) |run| work.ends_run[run.last - 1] = true;
    for (states, 0..) |state, t| {
        const at = state.kv.len;
        ops.layerNorm(state.ik[at * d.index_dim ..][0..d.index_dim], batch.ik_raw[t], ind.k_norm_weight, ind.k_norm_bias, d.index_eps);
        try state.kv.append(batch.k[t], batch.v[t]);
        work.seen[t] = at + 1;
    }

    // With many rows each worker takes some of them through the cache. With few rows the workers share
    // them.
    const sets = batch.rows_scratch.sets;
    const slots = @min(batch.rows_scratch.slots, exec.workers());
    const beside = n >= 2 and n * rows_beside >= slots;
    const most = if (beside) @min(sets, std.math.divCeil(usize, n, slots) catch unreachable) else sets;
    var groups: [max_block]gdp.Run = undefined;
    var count: usize = 0;
    for (runs) |run| {
        var at = run.first;
        while (at < run.last) : (at += most) {
            groups[count] = .{ .first = at, .last = @min(at + most, run.last) };
            count += 1;
        }
    }
    work.groups = groups[0..count];
    if (beside) return exec.run(count, slots, &work, Attend.range);
    for (work.groups) |g| work.together(exec, g, 0);
}

/// The input of the index queries of each row.
const QueryNorm = struct {
    xs: []const []const f32,
    outs: []const []f32,
    w: *const SparseWeights,
    eps: f32,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const QueryNorm = @ptrCast(@alignCast(ctx));
        const ind = self.w.indexer;
        for (self.xs[first..last], self.outs[first..last]) |x, out| ops.layerNorm(out, x, ind.q_input_norm_weight, ind.q_input_norm_bias, self.eps);
    }
};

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
    if (n == 0 or n > max_block or n > batch.qin.len or xs.len != n or outs.len != n) return error.Malformed;
    const d = states[0].dims;
    const ind = w.indexer;
    var held: [max_block]gdp.Run = undefined;
    const runs = gdp.runsOf(states, &held);
    for (runs) |run| {
        const kv = states[run.first].kv;
        if (kv.len + (run.last - run.first) > kv.max_seq) return error.Full;
    }
    var norm: QueryNorm = .{ .xs = xs, .outs = batch.qin[0..n], .w = w, .eps = d.index_eps };
    exec.run(n, n, &norm, QueryNorm.range);
    for (batch.qin[0..n], batch.in_views[0..n]) |qin, *view| view.* = qin;
    const targets = [_][][]f32{ batch.iq, batch.ik_raw, batch.iw, batch.q, batch.k, batch.v };
    const tensors = [_]augur_weights.Tensor{ ind.wq_b, ind.wk, ind.weights_proj, w.wq, w.wk, w.wv };
    var views: [6][max_block][]f32 = undefined;
    var items: [6]gemv.BatchProjection = undefined;
    for (&items, &views, targets, tensors, 0..) |*item, *column, target, tensor, i| {
        for (column[0..n], target[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = tensor, .xs = if (i == 0) batch.in_views[0..n] else xs };
    }
    try gemv.projectBlocks(exec, &items, scratch);

    const at = @import("profile.zig").now();
    try attendRows(exec, states, runs, batch, w);
    batch.attend_ns += @import("profile.zig").now() - at;

    for (batch.in_views[0..n], batch.attn[0..n]) |*view, row| view.* = row;
    try gemv.projectBlocks(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, scratch);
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
            if (d.index_heads == 4) {
                var heads: [4][]const f32 = undefined;
                for (&heads, 0..) |*row, h| row.* = self.iq[h * d.index_dim ..][0..d.index_dim];
                for (dot4(key, heads), self.iw[0..4]) |v, weight| total += weight * scale * @max(v, 0);
            } else for (0..d.index_heads) |h| {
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

/// The attention of one row: its inputs, its scratch and, after `select`, the positions it attends to.
const AttendJob = struct {
    dims: Dims,
    input: RowInput,
    own: RowScratch,
    sel: []const u32,
    out: []f32,
    /// One worker adds all spans in order, so `add` puts each span in `out` when it is complete and the
    /// spans share one place.
    folds: bool = false,

    /// Positions that all heads work on before the next ones. Their keys fit in the first cache.
    const tile = 16;

    fn init(d: Dims, input: RowInput, own: RowScratch, out: []f32) AttendJob {
        return .{ .dims = d, .input = input, .own = own, .sel = &.{}, .out = out };
    }

    /// The positions that the row may see.
    fn seen(self: *const AttendJob) usize {
        return self.input.ik.len / self.dims.index_dim;
    }

    /// Whether the row sees more positions than it attends to, so that it needs their scores.
    fn selects(self: *const AttendJob) bool {
        return self.seen() > self.dims.topk;
    }

    fn index(self: *const AttendJob, first: usize, last: usize) void {
        const n = self.seen();
        var job: ScoreJob = .{ .dims = self.dims, .iq = self.input.iq, .iw = self.input.iw, .ik = self.input.ik, .scores = self.own.scores[0..n] };
        if (first < n) ScoreJob.run(&job, first, @min(last, n), 0);
    }

    fn select(self: *AttendJob) void {
        const n = self.seen();
        self.sel = selectTopK(self.own.scores[0..n], self.dims.topk, self.own.order[0..n], self.own.chosen);
    }

    /// `out += probs[i] * values[some[i]]`. A lane stays in its register for all rows of the block.
    fn addValues(self: *const AttendJob, out: []f32, some: []const u32, probs: []const f32) void {
        const hd = out.len;
        var i: usize = 0;
        // Four sums side by side, since each addition waits for the one before it.
        while (i + 4 * lanes <= hd) : (i += 4 * lanes) {
            var sums: [4]Vec = undefined;
            inline for (&sums, 0..) |*sum, k| sum.* = out[i + k * lanes ..][0..lanes].*;
            for (some, probs) |s, p| {
                const row = self.input.values[@as(usize, s) * hd + i ..][0 .. 4 * lanes];
                inline for (&sums, 0..) |*sum, k| sum.* = @mulAdd(Vec, @splat(p), row[k * lanes ..][0..lanes].*, sum.*);
            }
            inline for (sums, 0..) |sum, k| out[i + k * lanes ..][0..lanes].* = sum;
        }
        while (i + lanes <= hd) : (i += lanes) {
            var sum: Vec = out[i..][0..lanes].*;
            for (some, probs) |s, p| sum = @mulAdd(Vec, @splat(p), self.input.values[@as(usize, s) * hd + i ..][0..lanes].*, sum);
            out[i..][0..lanes].* = sum;
        }
        while (i < hd) : (i += 1) for (some, probs) |s, p| {
            out[i] += p * self.input.values[@as(usize, s) * hd + i];
        };
    }

    /// The products of the queries with the keys of the chosen positions `from` to `to`.
    fn score(self: *const AttendJob, from: usize, to: usize) void {
        const hd: usize = self.dims.head_dim;
        const n = self.sel.len;
        const scale = self.dims.attendScale();
        const some = self.sel[from..to];
        const keys = self.input.keys;
        for (0..self.dims.heads) |h| {
            const qh = self.input.q[h * hd ..][0..hd];
            const probs = self.own.probs[h * n + from ..][0..some.len];
            var i: usize = 0;
            while (i + 4 <= some.len) : (i += 4) {
                var rows: [4][]const f32 = undefined;
                for (&rows, some[i..][0..4]) |*row, s| row.* = keys[@as(usize, s) * hd ..][0..hd];
                for (probs[i..][0..4], dot4(qh, rows)) |*p, v| p.* = v * scale;
            }
            while (i < some.len) : (i += 1) probs[i] = dot(qh, keys[@as(usize, some[i]) * hd ..][0..hd]) * scale;
        }
    }

    fn probsOf(self: *const AttendJob, k: usize, h: usize) []f32 {
        const n = self.sel.len;
        return self.own.probs[h * n ..][0..n][k * spanOf(n) .. @min((k + 1) * spanOf(n), n)];
    }

    /// The highest products and the sums of the weights of span `k`, one for each head.
    fn topsOf(self: *const AttendJob, k: usize) [2][]f32 {
        const heads: usize = self.dims.heads;
        const own = self.own.tops[k * 2 * heads ..][0 .. 2 * heads];
        return .{ own[0..heads], own[heads..] };
    }

    fn partOf(self: *const AttendJob, k: usize, h: usize) []f32 {
        const hd: usize = self.dims.head_dim;
        const place = if (self.folds) 0 else k;
        return self.own.parts[(place * self.dims.heads + h) * hd ..][0..hd];
    }

    /// Finds the highest product of each head in span `k`.
    fn top(self: *const AttendJob, k: usize) void {
        for (self.topsOf(k)[0], 0..) |*to, h| {
            var peak: f32 = -std.math.inf(f32);
            for (self.probsOf(k, h)) |p| peak = @max(peak, p);
            to.* = peak;
        }
    }

    /// Turns the products of span `k` into weights, which have no common factor yet, and adds them. It needs
    /// `top` of every span.
    fn weigh(self: *const AttendJob, k: usize) void {
        for (self.topsOf(k)[1], 0..) |*total, h| {
            var peak: f32 = -std.math.inf(f32);
            for (0..spansOf(self.sel.len)) |other| peak = @max(peak, self.topsOf(other)[0][h]);
            const probs = self.probsOf(k, h);
            expRow(probs, peak);
            total.* = 0;
            for (probs) |p| total.* += p;
            if (k == 0 or !self.folds) @memset(self.partOf(k, h), 0);
        }
        if (k == 0) @memset(self.out, 0);
    }

    /// Adds the values of the chosen positions `from` to `to` to the sums of their spans.
    fn add(self: *const AttendJob, from: usize, to: usize) void {
        const n = self.sel.len;
        const span = spanOf(n);
        var at = from;
        while (at < to) {
            const k = at / span;
            const end = @min(to, (k + 1) * span);
            const done = self.folds and (end == (k + 1) * span or end == n);
            for (0..self.dims.heads) |h| {
                const part = self.partOf(k, h);
                self.addValues(part, self.sel[at..end], self.own.probs[h * n + at ..][0 .. end - at]);
                if (done) {
                    self.fold(k, h);
                    @memset(part, 0);
                }
            }
            at = end;
        }
    }

    fn fold(self: *const AttendJob, k: usize, h: usize) void {
        const hd: usize = self.dims.head_dim;
        for (self.out[h * hd ..][0..hd], self.partOf(k, h)) |*o, v| o.* += v;
    }

    /// Adds the spans of head `h` that are left and divides by the sum of the weights.
    fn join(self: *const AttendJob, h: usize) void {
        const hd: usize = self.dims.head_dim;
        const out = self.out[h * hd ..][0..hd];
        var total: f32 = 0;
        for (0..spansOf(self.sel.len)) |k| {
            if (!self.folds) self.fold(k, h);
            total += self.topsOf(k)[1][h];
        }
        const inv = 1.0 / total;
        for (out) |*o| o.* *= inv;
    }
};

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
