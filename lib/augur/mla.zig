const std = @import("std");
const ops = @import("ops.zig");
const augur_weights = @import("augur-weights");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;
const quant = augur_weights.quant;

pub const Error = augur_weights.Error;

pub const Shape = struct {
    hidden: u32,
    heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    eps: f32,
    sm_scale: f32,
};

pub const Weights = struct {
    w_q_a: Tensor,
    ln_q_a: []const f32,
    w_q_b: Tensor,
    w_kv_a: Tensor,
    ln_kv_a: []const f32,
    w_uk: Tensor,
    w_uv: Tensor,
    w_o: Tensor,
};

pub const State = struct {
    cache: []f32,
    len: usize,
    capacity: usize,

    q: []f32,
    attend: []bool,
    scratch: []f32,

    q_a_debug: []f32,
    q_absorbed_debug: []f32,
    c_kv_debug: []f32,
    scores_debug: []f32,
    probs_debug: []f32,
    o_latent_debug: []f32,
    o_debug: []f32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, shape: Shape, capacity: u32) Error!State {
        if (shape.hidden == 0 or shape.heads == 0 or shape.kv_lora_rank == 0 or
            shape.qk_head_dim == 0 or shape.v_head_dim == 0 or capacity == 0)
        {
            return error.Malformed;
        }

        const heads = @as(usize, shape.heads);
        const kv_lora = @as(usize, shape.kv_lora_rank);
        const n = @as(usize, shape.qk_head_dim);
        const v = @as(usize, shape.v_head_dim);
        const q_lora = @as(usize, shape.q_lora_rank);
        const hidden = @as(usize, shape.hidden);
        const cap = @as(usize, capacity);

        const cache_len = std.math.mul(usize, cap, kv_lora) catch return error.Malformed;
        const q_len = std.math.mul(usize, heads, n) catch return error.Malformed;
        const hl_len = std.math.mul(usize, heads, kv_lora) catch return error.Malformed;
        const scores_len = std.math.mul(usize, heads, cap) catch return error.Malformed;
        const hv_len = std.math.mul(usize, heads, v) catch return error.Malformed;

        const cache_buf = try allocator.alloc(f32, cache_len);
        errdefer allocator.free(cache_buf);

        const q_buf = try allocator.alloc(f32, q_len);
        errdefer allocator.free(q_buf);

        const attend_buf = try allocator.alloc(bool, cap);
        errdefer allocator.free(attend_buf);

        // Widest matrix multiplied here is hidden -> heads*v_head_dim (w_o's
        // columns), so the dequant row buffer covers every smaller column count too.
        const scratch_cols = @max(hidden, @max(hv_len, @max(q_lora, @max(kv_lora, v))));
        const scratch_buf = try allocator.alloc(f32, gemv_mod.scratchLen(exec, scratch_cols));
        errdefer allocator.free(scratch_buf);

        const q_a_buf = try allocator.alloc(f32, q_lora);
        errdefer allocator.free(q_a_buf);

        const q_absorbed_buf = try allocator.alloc(f32, hl_len);
        errdefer allocator.free(q_absorbed_buf);

        const c_kv_buf = try allocator.alloc(f32, kv_lora);
        errdefer allocator.free(c_kv_buf);

        const scores_buf = try allocator.alloc(f32, scores_len);
        errdefer allocator.free(scores_buf);

        const probs_buf = try allocator.alloc(f32, scores_len);
        errdefer allocator.free(probs_buf);

        const o_latent_buf = try allocator.alloc(f32, hl_len);
        errdefer allocator.free(o_latent_buf);

        const o_buf = try allocator.alloc(f32, hv_len);
        errdefer allocator.free(o_buf);

        return .{
            .cache = cache_buf,
            .len = 0,
            .capacity = cap,
            .q = q_buf,
            .attend = attend_buf,
            .scratch = scratch_buf,
            .q_a_debug = q_a_buf,
            .q_absorbed_debug = q_absorbed_buf,
            .c_kv_debug = c_kv_buf,
            .scores_debug = scores_buf,
            .probs_debug = probs_buf,
            .o_latent_debug = o_latent_buf,
            .o_debug = o_buf,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        allocator.free(self.attend);
        allocator.free(self.cache);
        allocator.free(self.q);
        allocator.free(self.scratch);
        allocator.free(self.q_a_debug);
        allocator.free(self.q_absorbed_debug);
        allocator.free(self.c_kv_debug);
        allocator.free(self.scores_debug);
        allocator.free(self.probs_debug);
        allocator.free(self.o_latent_debug);
        allocator.free(self.o_debug);
    }

    pub fn reset(self: *State) void {
        self.len = 0;
    }
};

// Splits a fused safetensors `kv_b_proj`, which is [H * (N + V), L] row major seen as
// [H, N + V, L], into the two absorption operands. `w_uk` comes out [H, L, N] and `w_uv`
// [H, V, L], the orientation GGUF already stores as `attn_k_b` and `attn_v_b`, so both
// absorb with an ordinary matrix by vector product.
pub fn splitKvB(
    w_uk_out: []f32,
    w_uv_out: []f32,
    w_kv_b: []const f32,
    shape: Shape,
) Error!void {
    if (shape.heads == 0 or shape.qk_head_dim == 0 or shape.v_head_dim == 0 or shape.kv_lora_rank == 0) {
        return error.Malformed;
    }

    const heads = @as(usize, shape.heads);
    const n = @as(usize, shape.qk_head_dim);
    const v = @as(usize, shape.v_head_dim);
    const l = @as(usize, shape.kv_lora_rank);

    const inner = std.math.add(usize, n, v) catch return error.Malformed;
    const inner_l = std.math.mul(usize, inner, l) catch return error.Malformed;
    const kvb_len = std.math.mul(usize, heads, inner_l) catch return error.Malformed;
    const uk_len = std.math.mul(usize, std.math.mul(usize, heads, n) catch return error.Malformed, l) catch return error.Malformed;
    const uv_len = std.math.mul(usize, std.math.mul(usize, heads, l) catch return error.Malformed, v) catch return error.Malformed;

    if (w_kv_b.len != kvb_len or w_uk_out.len != uk_len or w_uv_out.len != uv_len) {
        return error.Malformed;
    }

    for (0..heads) |h| {
        const head_base = h * inner_l;

        // The k part is transposed to [L, N] so absorbing it into the query is a plain
        // matrix by vector product. GGUF ships `attn_k_b` already in this orientation.
        for (0..n) |i| {
            const src_row = head_base + i * l;
            for (0..l) |li| {
                w_uk_out[(h * l + li) * n + i] = w_kv_b[src_row + li];
            }
        }

        // The v part is already [V, L], so it copies straight across.
        for (0..v) |vi| {
            const src = head_base + (n + vi) * l;
            const dst = (h * v + vi) * l;
            @memcpy(w_uv_out[dst .. dst + l], w_kv_b[src .. src + l]);
        }
    }
}

// Slices `rows` rows starting at `row_start` out of a rank two tensor's byte data,
// keeping its quant type. The caller supplies the sliced dims, which must live at
// least as long as the returned tensor.
fn sliceRows(tensor: Tensor, row_start: u64, rows: u64, dims: *const [2]u64) Error!Tensor {
    if (tensor.rank() != 2) return error.Malformed;

    const cols = tensor.dims[1];
    const row_bytes = try quant.rowBytes(tensor.quant, cols);
    const start = std.math.mul(u64, row_start, row_bytes) catch return error.Malformed;
    const span = std.math.mul(u64, rows, row_bytes) catch return error.Malformed;
    const end = std.math.add(u64, start, span) catch return error.Malformed;
    if (end > tensor.data.len) return error.Malformed;

    return .{
        .name = tensor.name,
        .dims = dims,
        .quant = tensor.quant,
        .data = tensor.data[@intCast(start)..@intCast(end)],
    };
}

pub fn step(
    exec: *const Context,
    y: []f32,
    state: *State,
    x: []const f32,
    shape: Shape,
    weights: Weights,
) Error!void {
    return stepSelected(exec, y, state, x, shape, weights, null);
}

// `selected` restricts attention to the positions it names, which is what the kpool
// indexer produces. Negative entries are gather-only sentinels and are skipped, and a
// position may repeat without changing the result. A token is not required to appear,
// because the indexer does not force-include the query's own pool. Pass null to attend
// every cached position.
pub fn stepSelected(
    exec: *const Context,
    y: []f32,
    state: *State,
    x: []const f32,
    shape: Shape,
    weights: Weights,
    selected: ?[]const i32,
) Error!void {
    return stepWithQuery(exec, y, state, x, shape, weights, selected, null);
}

/// The indexer has already consumed the normalized low-rank query during decode.
pub fn stepWithQuery(
    exec: *const Context,
    y: []f32,
    state: *State,
    x: []const f32,
    shape: Shape,
    weights: Weights,
    selected: ?[]const i32,
    projected: ?[]const f32,
) Error!void {
    return stepWithProjections(exec, y, state, x, shape, weights, selected, projected, false);
}

/// A split projection writes the raw KV vector directly into c_kv_debug.
pub fn stepWithProjections(
    exec: *const Context,
    y: []f32,
    state: *State,
    x: []const f32,
    shape: Shape,
    weights: Weights,
    selected: ?[]const i32,
    projected: ?[]const f32,
    kv_projected: bool,
) Error!void {
    const hidden = @as(usize, shape.hidden);
    const heads = @as(usize, shape.heads);
    const kv_lora = @as(usize, shape.kv_lora_rank);
    const n = @as(usize, shape.qk_head_dim);
    const v = @as(usize, shape.v_head_dim);

    std.debug.assert(y.len == hidden);
    std.debug.assert(x.len == hidden);

    if (state.len >= state.capacity) return error.Malformed;

    // Built before the cache grows, so a rejected selection leaves the state untouched.
    const attend = state.attend[0 .. state.len + 1];
    if (selected) |picks| {
        @memset(attend, false);
        var any = false;
        for (picks) |pick| {
            if (pick < 0) continue;
            const pos = std.math.cast(usize, pick) orelse return error.Malformed;
            if (pos >= attend.len) return error.Malformed;
            attend[pos] = true;
            any = true;
        }
        if (!any) return error.Malformed;
    } else {
        @memset(attend, true);
    }

    if (projected) |q| {
        if (q.len != state.q_a_debug.len) return error.Malformed;
        @memcpy(state.q_a_debug, q);
    } else {
        try gemv_mod.gemvTensor(exec, state.q_a_debug, weights.w_q_a, x, state.scratch);
        ops.rmsNorm(state.q_a_debug, state.q_a_debug, weights.ln_q_a, shape.eps);
    }

    try gemv_mod.gemvTensor(exec, state.q, weights.w_q_b, state.q_a_debug, state.scratch);

    if (!kv_projected) try gemv_mod.gemvTensor(exec, state.c_kv_debug, weights.w_kv_a, x, state.scratch);
    ops.rmsNorm(state.c_kv_debug, state.c_kv_debug, weights.ln_kv_a, shape.eps);

    const t = state.len;
    @memcpy(state.cache[t * kv_lora .. t * kv_lora + kv_lora], state.c_kv_debug);
    state.len += 1;
    const seq_len = state.len;

    // Short sequences stay on one worker per head. Longer sequences reuse
    // each cache tile across heads before returning to independent outputs.
    var head_work = HeadWork{
        .exec = exec,
        .state = state,
        .weights = weights,
        .shape = shape,
        .attend = attend,
        .seq_len = seq_len,
        .kv_lora = kv_lora,
        .n = n,
        .v = v,
        .failed = .init(false),
    };
    try head_work.run(heads);

    try gemv_mod.gemvTensor(exec, y, weights.w_o, state.o_debug, state.scratch);
}

/// One attention head: absorb the query, score it against the cache, then read the values
/// back out. Heads share the cache read only, so they are independent.
const HeadWork = struct {
    exec: *const Context,
    state: *State,
    weights: Weights,
    shape: Shape,
    attend: []const bool,
    seq_len: usize,
    kv_lora: usize,
    n: usize,
    v: usize,
    failed: std.atomic.Value(bool),

    phase: enum { all, absorb, normalize, readout } = .all,

    fn run(self: *HeadWork, heads: usize) Error!void {
        if (gemv_mod.useScoreTiles(self.exec, self.kv_lora, self.seq_len, heads)) {
            self.phase = .absorb;
            self.exec.run(heads, self.exec.workers(), self, range);
            if (self.failed.load(.acquire)) return error.Malformed;
            self.exec.run((self.seq_len + 15) / 16, self.exec.workers(), self, score);
            self.phase = .normalize;
            self.exec.run(heads, self.exec.workers(), self, range);
            self.exec.run(heads / 4 * 32, self.exec.workers(), self, values);
            self.phase = .readout;
        }
        self.exec.run(heads, self.exec.workers(), self, range);
        if (self.failed.load(.acquire)) return error.Malformed;
    }

    fn values(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *HeadWork = @ptrCast(@alignCast(ctx));
        const state = self.state;
        gemv_mod.attentionValueTiles(self.exec, state.o_latent_debug, state.probs_debug, state.capacity, state.cache, self.seq_len, first, last);
    }

    fn score(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *HeadWork = @ptrCast(@alignCast(ctx));
        const state = self.state;
        gemv_mod.attentionScoreTiles(self.exec, state.scores_debug, state.capacity, state.q_absorbed_debug, state.cache, self.attend, self.shape.sm_scale, first, last);
    }

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *HeadWork = @ptrCast(@alignCast(ctx));
        for (first..last) |h| self.head(h) catch {
            self.failed.store(true, .release);
            return;
        };
    }

    fn head(self: *HeadWork, h: usize) Error!void {
        const state = self.state;
        const kv_lora = self.kv_lora;

        const scores_row = state.scores_debug[h * state.capacity ..][0..self.seq_len];
        if (self.phase == .all or self.phase == .absorb) {
            const q_h = state.q[h * self.n ..][0..self.n];
            const uk_dims = [2]u64{ kv_lora, self.n };
            const w_uk_h = try sliceRows(self.weights.w_uk, @as(u64, h) * kv_lora, kv_lora, &uk_dims);
            const q_absorbed_h = state.q_absorbed_debug[h * kv_lora ..][0..kv_lora];
            try gemv_mod.gemvTensor(self.exec, q_absorbed_h, w_uk_h, q_h, state.scratch);

            if (self.phase == .absorb) return;
            gemv_mod.attentionScores(self.exec, scores_row, q_absorbed_h, state.cache, self.attend, self.shape.sm_scale);
        }
        const probs_row = state.probs_debug[h * state.capacity ..][0..self.seq_len];

        const o_latent_h = state.o_latent_debug[h * kv_lora ..][0..kv_lora];
        if (self.phase != .readout) {
            if (probs_row.ptr != scores_row.ptr) @memcpy(probs_row, scores_row);
            ops.softmax(probs_row);
            if (self.phase == .normalize) return;
            gemv_mod.attentionValues(self.exec, o_latent_h, probs_row, state.cache);
        }

        const uv_dims = [2]u64{ self.v, kv_lora };
        const w_uv_h = try sliceRows(self.weights.w_uv, @as(u64, h) * self.v, self.v, &uv_dims);
        const o_h = state.o_debug[h * self.v ..][0..self.v];
        try gemv_mod.gemvTensor(self.exec, o_h, w_uv_h, o_latent_h, state.scratch);
    }
};

/// Per token room for a chunk of tokens through one latent attention layer.
///
/// Both positions share the projection weights. Dense pairs may also share
/// cache tiles, with a separate causal prefix for each query.
pub const Batch = struct {
    width: usize,
    q_a: [][]f32,
    q: [][]f32,
    c_kv: [][]f32,
    o: [][]f32,

    in_views: [][]const f32,
    out_views: [][]f32,
    gemv: gemv_mod.BatchScratch,
    pair_scratch: []f32,
    // One shared scratch plane for dense two-position verification.
    stripes: []f32 = &.{},

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, width: usize) Error!Batch {
        const heads = @as(usize, shape.heads);
        const hidden = @as(usize, shape.hidden);

        var self: Batch = std.mem.zeroInit(Batch, .{ .width = width });
        errdefer self.free(gpa);

        if (width >= 2 and shape.kv_lora_rank == 512 and heads % 4 == 0)
            self.pair_scratch = try gpa.alloc(f32, heads * (gemv_mod.max_score_rows + 512));
        if (width == 2 and self.pair_scratch.len != 0) self.stripes = try gpa.alloc(f32, gemv_mod.max_score_rows * 512);
        self.q_a = try rows(gpa, width, @as(usize, shape.q_lora_rank));
        self.q = try rows(gpa, width, heads * @as(usize, shape.qk_head_dim));
        self.c_kv = try rows(gpa, width, @as(usize, shape.kv_lora_rank));
        self.o = try rows(gpa, width, heads * @as(usize, shape.v_head_dim));
        self.in_views = try gpa.alloc([]const f32, width);
        self.out_views = try gpa.alloc([]f32, width);
        self.gemv = try gemv_mod.BatchScratch.alloc(gpa, exec, width, @max(hidden, heads * @as(usize, shape.v_head_dim)));
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        if (self.gemv.quant.len > 0) self.gemv.free(gpa);
        gpa.free(self.pair_scratch);
        gpa.free(self.stripes);
        gpa.free(self.out_views);
        gpa.free(self.in_views);
        freeRows(gpa, self.o);
        freeRows(gpa, self.c_kv);
        freeRows(gpa, self.q);
        freeRows(gpa, self.q_a);
        self.* = undefined;
    }

    fn rows(gpa: std.mem.Allocator, count: usize, width: usize) Error![][]f32 {
        const out = try gpa.alloc([]f32, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(f32, width);
            made += 1;
        }
        return out;
    }

    fn freeRows(gpa: std.mem.Allocator, out: [][]f32) void {
        for (out) |row| gpa.free(row);
        gpa.free(out);
    }
};

/// The query and key value projections for a whole chunk.
///
/// `q_a` is left in the batch because the indexer reads it too. The one token path computes it
/// twice, once for the indexer and once inside the attention; here it is computed once.
pub fn projectBatch(
    exec: *const Context,
    batch: *Batch,
    xs: []const []const f32,
    shape: Shape,
    weights: Weights,
) Error!void {
    const width = xs.len;
    std.debug.assert(width <= batch.width);

    for (batch.out_views[0..width], batch.q_a[0..width]) |*dst, row| dst.* = row;
    try gemv_mod.gemvBatchTensor(exec, batch.out_views[0..width], weights.w_q_a, xs, batch.gemv);
    try finishQueries(exec, batch, width, shape, weights);

    for (batch.out_views[0..width], batch.c_kv[0..width]) |*dst, row| dst.* = row;
    try gemv_mod.gemvBatchTensor(exec, batch.out_views[0..width], weights.w_kv_a, xs, batch.gemv);
    for (batch.c_kv[0..width]) |row| ops.rmsNorm(row, row, weights.ln_kv_a, shape.eps);
}

/// Complete a batch whose raw query and compressed key/value are already projected.
pub fn finishSplit(exec: *const Context, batch: *Batch, width: usize, shape: Shape, weights: Weights) Error!void {
    try finishQueries(exec, batch, width, shape, weights);
    for (batch.c_kv[0..width]) |row| ops.rmsNorm(row, row, weights.ln_kv_a, shape.eps);
}

fn finishQueries(exec: *const Context, batch: *Batch, width: usize, shape: Shape, weights: Weights) Error!void {
    for (batch.q_a[0..width]) |row| ops.rmsNorm(row, row, weights.ln_q_a, shape.eps);

    for (batch.in_views[0..width], batch.q_a[0..width]) |*dst, row| dst.* = row;
    for (batch.out_views[0..width], batch.q[0..width]) |*dst, row| dst.* = row;
    try gemv_mod.gemvBatchTensor(exec, batch.out_views[0..width], weights.w_q_b, batch.in_views[0..width], batch.gemv);
}

pub fn canPair(exec: *const Context, batch: *const Batch, shape: Shape, len: usize) bool {
    if (len < 254) return true;
    return len < gemv_mod.max_score_rows - 1 and
        gemv_mod.useScoreTiles(exec, shape.kv_lora_rank, len + 1, shape.heads) and
        batch.pair_scratch.len >= @as(usize, shape.heads) * (gemv_mod.max_score_rows + 512);
}

/// Append both keys, then limit the first query to its own causal prefix.
/// Short prefixes reuse per-head scratch in order. Tiled pairs share barriers.
pub fn attendDensePair(exec: *const Context, state: *State, batch: *Batch, shape: Shape, weights: Weights) Error!void {
    if (state.len > state.capacity or state.capacity - state.len < 2 or batch.width < 2) return error.Malformed;
    const Pair = struct {
        q8: bool = false,
        stripes: []f32 = &.{},
        views: [2]State,
        jobs: [2]HeadWork = undefined,
        // Each ordinal identifies one head within a 16-position tile.
        // Coalesce adjacent heads to share the worker-local transpose.
        fn dense(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const a = &self.views[0];
            const b = &self.views[1];
            const head_count: usize = self.jobs[0].shape.heads;
            const rows = self.jobs[1].seq_len;
            var i = first;
            while (i < last) {
                const start = i / head_count * 16;
                const h = i % head_count;
                const count = @min(head_count - h, last - i);
                // Only the range containing head zero packs this tile. The
                // score barrier publishes it before either prefix reads it.
                if (h == 0 and self.stripes.len != 0)
                    gemv_mod.packValueTile(self.stripes, b.cache, rows, start);
                gemv_mod.denseScoreTile(self.jobs[0].exec, .{ a.scores_debug, b.scores_debug }, .{ a.capacity, b.capacity }, .{ a.q_absorbed_debug, b.q_absorbed_debug }, b.cache, rows, self.jobs[0].shape.sm_scale, start, h, h + count);
                i += count;
            }
        }
        fn values(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.stripes.len != 0) {
                for (&self.jobs) |*job| {
                    const s = job.state;
                    gemv_mod.stripeValues(job.exec, s.o_latent_debug, s.probs_debug, s.capacity, self.stripes, self.jobs[1].seq_len, job.seq_len, first, last);
                }
                return;
            }
            for (&self.jobs) |*job| HeadWork.values(job, first, last, slot);
        }

        fn heads(self: *@This(), count: usize) Error!void {
            self.jobs[0].exec.run(count, self.jobs[0].exec.workers(), self, run);
            for (&self.jobs) |*job| if (job.failed.load(.acquire)) return error.Malformed;
        }
        fn pairedHead(self: *@This(), h: usize) Error!void {
            const a = &self.views[0];
            const b = &self.views[1];
            const phase = self.jobs[0].phase;
            const matrices = self.jobs[0].weights;
            const qa = a.q_absorbed_debug[h * 512 ..][0..512];
            const qb = b.q_absorbed_debug[h * 512 ..][0..512];
            const va = a.o_latent_debug[h * 512 ..][0..512];
            const vb = b.o_latent_debug[h * 512 ..][0..512];
            if (phase == .all or phase == .absorb) {
                const uk = try sliceRows(matrices.w_uk, h * 512, 512, &.{ 512, 256 });
                try gemv_mod.mlaPair(self.jobs[0].exec, 256, uk, .{ a.q[h * 256 ..][0..256], b.q[h * 256 ..][0..256] }, .{ qa, qb });
                if (phase == .absorb) return;
                // The two prefixes differ by one. Finish scoring each query
                // before its latent value overwrites the temporary query.
                for (&self.jobs) |*job| {
                    const s = job.state;
                    const scores = s.scores_debug[h * s.capacity ..][0..job.seq_len];
                    const probs = s.probs_debug[h * s.capacity ..][0..job.seq_len];
                    gemv_mod.attentionScores(job.exec, scores, s.q_absorbed_debug[h * 512 ..][0..512], s.cache, job.attend, job.shape.sm_scale);
                    if (scores.ptr != probs.ptr) @memcpy(probs, scores);
                    ops.softmax(probs);
                    gemv_mod.attentionValues(job.exec, s.o_latent_debug[h * 512 ..][0..512], probs, s.cache);
                }
            }
            const uv = try sliceRows(matrices.w_uv, h * 256, 256, &.{ 256, 512 });
            try gemv_mod.mlaPair(self.jobs[0].exec, 512, uv, .{ va, vb }, .{ a.o_debug[h * 256 ..][0..256], b.o_debug[h * 256 ..][0..256] });
        }
        fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.q8 and self.jobs[0].phase != .normalize) {
                for (first..last) |h| self.pairedHead(h) catch {
                    self.jobs[0].failed.store(true, .release);
                    return;
                };
                return;
            }
            for (first..last) |h| for (&self.jobs) |*job| job.head(h) catch {
                job.failed.store(true, .release);
                return;
            };
        }
    };
    var pair = Pair{ .views = .{ state.*, state.* } };
    const kv: usize = shape.kv_lora_rank;
    @memset(state.attend[0 .. state.len + 2], true);
    for (&pair.views, &pair.jobs, 0..) |*v, *job, t| {
        const pos = state.len + t;
        @memcpy(state.cache[pos * kv ..][0..kv], batch.c_kv[t]);
        v.q = batch.q[t];
        v.o_debug = batch.o[t];
        job.* = .{ .exec = exec, .state = v, .weights = weights, .shape = shape, .attend = state.attend[0 .. pos + 1], .seq_len = pos + 1, .kv_lora = kv, .n = shape.qk_head_dim, .v = shape.v_head_dim, .failed = .init(false) };
    }
    const tiled = gemv_mod.useScoreTiles(exec, kv, state.len + 1, shape.heads) and canPair(exec, batch, shape, state.len);
    pair.q8 = kv == 512 and shape.qk_head_dim == 256 and shape.v_head_dim == 256 and weights.w_uk.quant == .q8_0 and weights.w_uv.quant == .q8_0 and gemv_mod.hostAvailable(exec) and state.len + 2 <= gemv_mod.max_score_rows and batch.pair_scratch.len >= @as(usize, shape.heads) * (gemv_mod.max_score_rows + 512);
    if (tiled or pair.q8) {
        // Each head finishes scoring before it reuses its first query for values.
        // Keep the second position's debug planes intact for the caller.
        const a = &pair.views[0];
        const latent = @as(usize, shape.heads) * kv;
        a.capacity = gemv_mod.max_score_rows;
        a.q_absorbed_debug = batch.pair_scratch[0..latent];
        a.o_latent_debug = a.q_absorbed_debug;
        a.scores_debug = batch.pair_scratch[latent..][0 .. a.capacity * shape.heads];
        a.probs_debug = a.scores_debug;
    }
    if (tiled) {
        for (&pair.jobs) |*job| job.phase = .absorb;
        try pair.heads(shape.heads);
        const blocks = (state.len + 2 + 15) / 16;
        // Divide the full tile-by-head space evenly. A single range per
        // worker limits duplicate transposes at range boundaries.
        pair.stripes = batch.stripes;
        exec.runChunked(blocks * shape.heads, exec.workers(), 1, &pair, Pair.dense, null);
        for (&pair.jobs) |*job| job.phase = .normalize;
        try pair.heads(shape.heads);
        exec.run(shape.heads / 4 * 32, exec.workers(), &pair, Pair.values);
        for (&pair.jobs) |*job| job.phase = .readout;
    }
    try pair.heads(shape.heads);
    state.len += 2;
    @memcpy(state.q, batch.q[1]);
    @memcpy(state.c_kv_debug, batch.c_kv[1]);
    @memcpy(state.o_debug, batch.o[1]);
}

/// One token's attention over the cache, with its own key added first. Must be called in
/// token order, because the cache grows as it goes.
pub fn attendOne(
    exec: *const Context,
    state: *State,
    batch: *Batch,
    t: usize,
    shape: Shape,
    weights: Weights,
    selected: ?[]const i32,
) Error!void {
    const heads = @as(usize, shape.heads);
    const kv_lora = @as(usize, shape.kv_lora_rank);

    if (state.len >= state.capacity) return error.Malformed;

    const attend = state.attend[0 .. state.len + 1];
    if (selected) |picks| {
        @memset(attend, false);
        var any = false;
        for (picks) |pick| {
            if (pick < 0) continue;
            const pos = std.math.cast(usize, pick) orelse return error.Malformed;
            if (pos >= attend.len) return error.Malformed;
            attend[pos] = true;
            any = true;
        }
        if (!any) return error.Malformed;
    } else {
        @memset(attend, true);
    }

    @memcpy(state.q, batch.q[t]);
    @memcpy(state.c_kv_debug, batch.c_kv[t]);
    @memcpy(state.cache[state.len * kv_lora ..][0..kv_lora], batch.c_kv[t]);
    state.len += 1;

    var head_work = HeadWork{
        .exec = exec,
        .state = state,
        .weights = weights,
        .shape = shape,
        .attend = attend,
        .seq_len = state.len,
        .kv_lora = kv_lora,
        .n = @as(usize, shape.qk_head_dim),
        .v = @as(usize, shape.v_head_dim),
        .failed = .init(false),
    };
    try head_work.run(heads);

    @memcpy(batch.o[t], state.o_debug);
}

/// The output projection for a whole chunk.
pub fn outputBatch(exec: *const Context, batch: *Batch, outs: []const []f32, weights: Weights) Error!void {
    const width = outs.len;
    std.debug.assert(width <= batch.width);
    for (batch.in_views[0..width], batch.o[0..width]) |*dst, row| dst.* = row;
    try gemv_mod.gemvBatchTensor(exec, outs, weights.w_o, batch.in_views[0..width], batch.gemv);
}
