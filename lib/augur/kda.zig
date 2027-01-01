const std = @import("std");
const delta = @import("delta.zig");
const ops = @import("ops.zig");
const augur_weights = @import("augur-weights");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error;

pub const Shape = struct {
    hidden: u32,
    heads: u32,
    head_dim: u32,
    conv_kernel: u32,
    eps: f32,
    lower_bound: f32,
};

pub const Weights = struct {
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_beta: Tensor,
    w_f_a: Tensor,
    w_f_b: Tensor,
    w_g_a: Tensor,
    w_g_b: Tensor,
    conv_q: []const f32,
    conv_k: []const f32,
    conv_v: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    o_norm: []const f32,
    o_proj: Tensor,
};

pub const State = struct {
    delta: delta.State,
    conv: []f32,
    proj: []f32,
    gates: []f32,
    normed: []f32,
    scratch: []f32,
    options: gemv_mod.Options = .{},

    conv_out_debug: []f32,
    core_debug: []f32,
    o_debug: []f32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, shape: Shape) Error!State {
        if (shape.hidden == 0 or shape.heads == 0 or shape.head_dim == 0 or shape.conv_kernel == 0) {
            return error.Malformed;
        }

        const p = std.math.mul(u32, shape.heads, shape.head_dim) catch return error.Malformed;
        const p_usize = @as(usize, p);
        const heads_usize = @as(usize, shape.heads);
        const head_dim_usize = @as(usize, shape.head_dim);
        const hidden_usize = @as(usize, shape.hidden);

        const delta_state = try delta.State.alloc(allocator, exec, shape.heads, shape.head_dim);

        const conv_size = std.math.mul(usize, 3 * p_usize, shape.conv_kernel - 1) catch {
            delta_state.free(allocator);
            return error.Malformed;
        };

        const conv_buf = try allocator.alloc(f32, conv_size);
        errdefer allocator.free(conv_buf);

        const proj_buf = try allocator.alloc(f32, 3 * p_usize + heads_usize + head_dim_usize + head_dim_usize);
        errdefer allocator.free(proj_buf);

        const gates_buf = try allocator.alloc(f32, 2 * p_usize);
        errdefer allocator.free(gates_buf);

        const normed_buf = try allocator.alloc(f32, p_usize);
        errdefer allocator.free(normed_buf);

        // Widest matrix multiplied here is hidden -> p (the q/k/v/beta/f_a/g_a
        // projections), so the dequant row buffer is sized to the largest of the
        // three column counts actually used.
        const scratch_cols = @max(hidden_usize, @max(head_dim_usize, p_usize));
        const scratch_buf = try allocator.alloc(f32, gemv_mod.scratchLen(exec, scratch_cols));
        errdefer allocator.free(scratch_buf);

        const conv_out_debug_buf = try allocator.alloc(f32, 3 * p_usize);
        errdefer allocator.free(conv_out_debug_buf);

        const core_debug_buf = try allocator.alloc(f32, p_usize);
        errdefer allocator.free(core_debug_buf);

        const o_debug_buf = try allocator.alloc(f32, p_usize);
        errdefer allocator.free(o_debug_buf);

        return .{
            .delta = delta_state,
            .conv = conv_buf,
            .proj = proj_buf,
            .gates = gates_buf,
            .normed = normed_buf,
            .scratch = scratch_buf,
            .conv_out_debug = conv_out_debug_buf,
            .core_debug = core_debug_buf,
            .o_debug = o_debug_buf,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        self.delta.free(allocator);
        allocator.free(self.conv);
        allocator.free(self.proj);
        allocator.free(self.gates);
        allocator.free(self.normed);
        allocator.free(self.scratch);
        allocator.free(self.conv_out_debug);
        allocator.free(self.core_debug);
        allocator.free(self.o_debug);
    }

    pub fn reset(self: *State) void {
        self.delta.reset();
        @memset(self.conv, 0.0);
    }
};

pub fn step(
    exec: *const Context,
    out: []f32,
    state: *State,
    x: []const f32,
    shape: Shape,
    weights: Weights,
) Error!void {
    const hidden_usize = @as(usize, shape.hidden);
    const heads_usize = @as(usize, shape.heads);
    const head_dim_usize = @as(usize, shape.head_dim);
    const p = heads_usize * head_dim_usize;

    std.debug.assert(out.len == hidden_usize);
    std.debug.assert(x.len == hidden_usize);
    std.debug.assert(state.proj.len == 3 * p + heads_usize + 2 * head_dim_usize);

    const b_proj = state.proj[3 * p .. 3 * p + heads_usize];
    const f_a_proj = state.proj[3 * p + heads_usize .. 3 * p + heads_usize + head_dim_usize];
    const g_a_proj = state.proj[3 * p + heads_usize + head_dim_usize ..][0..head_dim_usize];

    const proj_at = exec.mark();
    try gemv_mod.projectTogether(exec, state.proj, &.{ weights.w_q, weights.w_k, weights.w_v, weights.w_beta, weights.w_f_a, weights.w_g_a }, x, state.scratch);

    const qkv_proj = state.proj[0 .. 3 * p];

    const g1 = state.gates[0..p];
    const g2 = state.gates[p..];
    var gates: [2]gemv_mod.Q8Projection = undefined;
    const fused = exec.workers() > 1 and p >= 8 and head_dim_usize == 128 and weights.w_f_b.quant == .q8_0 and weights.w_g_b.quant == .q8_0;
    if (fused) {
        try gates[0].init(exec, g1, weights.w_f_b, f_a_proj);
        try gates[1].init(exec, g2, weights.w_g_b, g_a_proj);
    } else if (exec.workers() > 1) {
        // Both projections have the same dimensions and adjacent inputs.
        try gemv_mod.expertProjections(exec, state.options, state.gates, &.{ weights.w_f_b, weights.w_g_b }, state.proj[3 * p + heads_usize ..], head_dim_usize, false, null);
    } else {
        try gemv_mod.gemvTensor(exec, g1, weights.w_f_b, f_a_proj, state.scratch);
        try gemv_mod.gemvTensor(exec, g2, weights.w_g_b, g_a_proj, state.scratch);
    }
    exec.add(.kda_gemv, proj_at);

    const rule_at = exec.mark();
    try mixHeads(exec, state, qkv_proj, b_proj, g1, g2, state.o_debug, shape, weights, if (fused) &gates else null);
    exec.add(.kda_rule, rule_at);

    const out_at = exec.mark();
    try gemv_mod.gemvTensor(exec, out, weights.o_proj, state.o_debug, state.scratch);
    exec.add(.kda_gemv, out_at);
}

// All three operations are independent between heads. Keep the same worker
// for each head so its convolution output and recurrent readout stay local.
const HeadWork = struct {
    conv: ConvWork,
    rule: delta.Work,
    out: OutWork,
    gates: ?*const [2]gemv_mod.Q8Projection,

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const dim = self.out.head_dim;
        inline for (0..3) |i| {
            const offset = i * self.conv.p;
            self.conv.channels(offset + first * dim, offset + last * dim);
        }
        // Only this range consumes these gate rows. Project them here so
        // other heads can start the recurrence without a second barrier.
        if (self.gates) |pair| for (pair) |*gate| gate.project(first * dim, last * dim);
        delta.Work.headRange(&self.rule, first, last, slot);
        self.out.heads(first, last);
    }
};

fn mixHeads(exec: *const Context, state: *State, current: []const f32, beta: []const f32, g1: []const f32, g2: []const f32, gated: []f32, shape: Shape, weights: Weights, gates: ?*const [2]gemv_mod.Q8Projection) Error!void {
    var work = try prepareHeads(exec, state, current, beta, g1, g2, gated, shape, weights, gates);
    exec.run(shape.heads, work.rule.slots(), &work, HeadWork.range);
}

fn prepareHeads(exec: *const Context, state: *State, current: []const f32, beta: []const f32, g1: []const f32, g2: []const f32, gated: []f32, shape: Shape, weights: Weights, gates: ?*const [2]gemv_mod.Q8Projection) Error!HeadWork {
    const p = @as(usize, shape.heads) * shape.head_dim;
    const qkv = state.conv_out_debug;
    return .{
        .gates = gates,
        .conv = .{
            .exec = exec,
            .history = state.conv,
            .current = current,
            .out = state.conv_out_debug,
            .conv_q = weights.conv_q,
            .conv_k = weights.conv_k,
            .conv_v = weights.conv_v,
            .p = p,
            .kernel = shape.conv_kernel,
        },
        .rule = try delta.prepare(exec, state.core_debug, state.delta, qkv[0..p], qkv[p .. 2 * p], qkv[2 * p ..], g1, beta, .{
            .n_heads = shape.heads,
            .head_dim = shape.head_dim,
            .a_log = weights.a_log,
            .dt_bias = weights.dt_bias,
            .lower_bound = shape.lower_bound,
        }),
        .out = .{ .core = state.core_debug, .normed = state.normed, .gated = gated, .gate = g2, .o_norm = weights.o_norm, .head_dim = shape.head_dim, .eps = shape.eps },
    };
}

/// The short depthwise convolution over the q, k and v projections. Every output channel is
/// independent, and at three times the projection width this is too much work for one core.
const ConvWork = struct {
    exec: *const Context,
    history: []f32,
    current: []const f32,
    out: []f32,
    conv_q: []const f32,
    conv_k: []const f32,
    conv_v: []const f32,
    p: usize,
    kernel: usize,

    fn channels(self: *ConvWork, first: usize, last: usize) void {
        const width = 3 * self.p;

        // HeadWork submits one projection at a time, so every channel in
        // this range uses the same coefficient table.
        if (self.kernel == 4 and first < last) {
            const taps = if (first < self.p) self.conv_q else if (first < 2 * self.p) self.conv_k else self.conv_v;
            const start = (first % self.p) * 4;
            const dst = self.out[first..last];
            if (gemv_mod.conv4(self.exec, self.history[first..], width, self.current[first..last], taps[start..][0 .. dst.len * 4], dst)) {
                for (dst) |*v| v.* = ops.silu(v.*);
                return;
            }
        }
        for (first..last) |c| {
            const local = c % self.p;
            const taps = if (c < self.p)
                self.conv_q
            else if (c < 2 * self.p)
                self.conv_k
            else
                self.conv_v;

            var sum: f32 = 0.0;
            // Each worker owns its channels across all taps. Shift only after
            // consuming each sample, keeping history in chronological order.
            const last_tap = self.kernel - 1;
            for (0..last_tap) |k| {
                const sample = self.history[k * width + c];
                sum += sample * taps[local * self.kernel + k];
                if (k != 0) self.history[(k - 1) * width + c] = sample;
            }
            sum += self.current[c] * taps[local * self.kernel + last_tap];
            if (last_tap != 0) self.history[(last_tap - 1) * width + c] = self.current[c];
            self.out[c] = ops.silu(sum);
        }
    }
};

/// The output norm and its gate, one head at a time.
const OutWork = struct {
    core: []const f32,
    normed: []f32,
    gated: []f32,
    gate: []const f32,
    o_norm: []const f32,
    head_dim: usize,
    eps: f32,

    fn heads(self: *OutWork, first: usize, last: usize) void {
        for (first..last) |h| {
            const base = h * self.head_dim;
            const normed = self.normed[base..][0..self.head_dim];
            ops.rmsNorm(normed, self.core[base..][0..self.head_dim], self.o_norm, self.eps);

            for (normed, self.gate[base..][0..self.head_dim], self.gated[base..][0..self.head_dim]) |value, g, *dst| {
                dst.* = value * ops.sigmoid(g);
            }
        }
    }
};

/// Per token room for a chunk of tokens through one KDA layer.
///
/// The projections are 4.7 G macs a token of q8_0 and the largest single phase of a prefill,
/// so they are what batching is for. The convolution and the recurrent scan stay one token at
/// a time: both carry state forward and have to see the tokens in order.
pub const Batch = struct {
    width: usize,
    proj: [][]f32,
    g1: [][]f32,
    g2: [][]f32,
    gated: [][]f32,

    in_views: [][]const f32,
    out_views: [][]f32,
    gemv: gemv_mod.BatchScratch,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, width: usize) Error!Batch {
        const p = @as(usize, shape.heads) * @as(usize, shape.head_dim);
        const proj_len = 3 * p + @as(usize, shape.heads) + 2 * @as(usize, shape.head_dim);

        var self: Batch = std.mem.zeroInit(Batch, .{ .width = width });
        errdefer self.free(gpa);

        self.proj = try rows(gpa, width, proj_len);
        self.g1 = try rows(gpa, width, p);
        self.g2 = try rows(gpa, width, p);
        self.gated = try rows(gpa, width, p);
        self.in_views = try gpa.alloc([]const f32, width);
        self.out_views = try gpa.alloc([]f32, width);
        self.gemv = try gemv_mod.BatchScratch.alloc(gpa, exec, width, @max(@as(usize, shape.hidden), p));
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        if (self.gemv.quant.len > 0) self.gemv.free(gpa);
        gpa.free(self.out_views);
        gpa.free(self.in_views);
        freeRows(gpa, self.gated);
        freeRows(gpa, self.g2);
        freeRows(gpa, self.g1);
        freeRows(gpa, self.proj);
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

/// Every projection of a chunk, one pass over each weight.
///
/// The six that read the layer input are independent, and the two gate projections read the
/// low rank results of two of them, so they come after.
pub fn projectBatch(
    exec: *const Context,
    batch: *Batch,
    xs: []const []const f32,
    shape: Shape,
    weights: Weights,
) Error!void {
    try projectInputs(exec, batch, xs, shape, weights, false);
}

fn projectInputs(exec: *const Context, batch: *Batch, xs: []const []const f32, shape: Shape, weights: Weights, defer_gates: bool) Error!void {
    const width = xs.len;
    std.debug.assert(width <= batch.width);

    const heads = @as(usize, shape.heads);
    const head_dim = @as(usize, shape.head_dim);
    const p = heads * head_dim;

    const spans = [_]struct { at: usize, len: usize, w: Tensor }{
        .{ .at = 0, .len = p, .w = weights.w_q },
        .{ .at = p, .len = p, .w = weights.w_k },
        .{ .at = 2 * p, .len = p, .w = weights.w_v },
        .{ .at = 3 * p, .len = heads, .w = weights.w_beta },
        .{ .at = 3 * p + heads, .len = head_dim, .w = weights.w_f_a },
        .{ .at = 3 * p + heads + head_dim, .len = head_dim, .w = weights.w_g_a },
    };

    // Use the same packed projection group in prefill and decode.
    if (gemv_mod.onDevice(exec, &.{ weights.w_q, weights.w_k, weights.w_v, weights.w_beta, weights.w_f_a, weights.w_g_a })) {
        try gemv_mod.projectBatchTogether(exec, batch.proj[0..width], &.{ weights.w_q, weights.w_k, weights.w_v, weights.w_beta, weights.w_f_a, weights.w_g_a }, xs, batch.gemv.rows);
    } else for (spans) |span| {
        for (batch.out_views[0..width], batch.proj[0..width]) |*dst, row| {
            dst.* = row[span.at..][0..span.len];
        }
        try gemv_mod.gemvBatchTensor(exec, batch.out_views[0..width], span.w, xs, batch.gemv);
    }

    if (defer_gates) return;
    const f_a_at = 3 * p + heads;
    const g_a_at = f_a_at + head_dim;

    for (batch.in_views[0..width], batch.proj[0..width]) |*dst, row| {
        dst.* = row[f_a_at..][0..head_dim];
    }
    try gemv_mod.gemvBatchTensor(exec, viewRows(batch.out_views, batch.g1, width), weights.w_f_b, batch.in_views[0..width], batch.gemv);

    for (batch.in_views[0..width], batch.proj[0..width]) |*dst, row| {
        dst.* = row[g_a_at..][0..head_dim];
    }
    try gemv_mod.gemvBatchTensor(exec, viewRows(batch.out_views, batch.g2, width), weights.w_g_b, batch.in_views[0..width], batch.gemv);
}

fn viewRows(views: [][]f32, from: [][]f32, width: usize) [][]f32 {
    for (views[0..width], from[0..width]) |*dst, row| dst.* = row;
    return views[0..width];
}

/// One token's convolution, recurrent scan, output norm and gate, reading the projections the
/// batch already holds. Must be called in token order: both the convolution window and the
/// recurrent state carry forward.
pub fn mixOne(
    exec: *const Context,
    state: *State,
    batch: *Batch,
    t: usize,
    shape: Shape,
    weights: Weights,
) Error!void {
    const heads_usize = @as(usize, shape.heads);
    const head_dim_usize = @as(usize, shape.head_dim);
    const p = heads_usize * head_dim_usize;

    const proj = batch.proj[t];
    const qkv_proj = proj[0 .. 3 * p];
    const b_proj = proj[3 * p ..][0..heads_usize];

    try mixHeads(exec, state, qkv_proj, b_proj, batch.g1[t], batch.g2[t], batch.gated[t], shape, weights, null);
}

/// Each worker advances the same heads twice. Its first output and
/// recurrent matrix are still local when it starts the draft position.
pub fn verifyPair(exec: *const Context, state: *State, batch: *Batch, xs: []const []const f32, shape: Shape, weights: Weights, confirmed: []f32, history: []f32) Error!void {
    const Pair = struct {
        work: [2]HeadWork,
        gates: ?*const [2][2]gemv_mod.Q8Projection = null,
        history: []f32,

        fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const conv = self.work[0].conv;
            const dim = self.work[0].out.head_dim;
            if (self.gates) |gates| for (0..2) |i| {
                gates[0][i].projectPair(&gates[1][i], first * dim, last * dim);
            };
            HeadWork.range(&self.work[0], first, last, slot);
            for (0..3 * (conv.kernel - 1)) |plane| {
                const start = plane * conv.p + first * dim;
                const end = plane * conv.p + last * dim;
                @memcpy(self.history[start..end], conv.history[start..end]);
            }
            HeadWork.range(&self.work[1], first, last, slot);
        }
    };
    var pair = Pair{ .work = undefined, .history = history };
    const heads: usize = shape.heads;
    const p = heads * shape.head_dim;
    if (xs.len != 2 or batch.width < 2 or confirmed.len != state.delta.s.len or history.len != state.conv.len) return error.Malformed;
    // A projected gate is consumed only by its own head. Let that head's
    // worker project both gates in place, avoiding four pool barriers.
    const fused = exec.workers() > 1 and p >= 8 and shape.head_dim == 128 and weights.w_f_b.quant == .q8_0 and weights.w_g_b.quant == .q8_0;
    const proj_at = exec.mark();
    try projectInputs(exec, batch, xs, shape, weights, fused);
    exec.add(.kda_gemv, proj_at);
    const rule_at = exec.mark();
    var gates: [2][2]gemv_mod.Q8Projection = undefined;
    for (&pair.work, 0..) |*work, t| {
        const proj = batch.proj[t];
        if (fused) {
            const inputs = proj[3 * p + heads ..];
            try gates[t][0].init(exec, batch.g1[t], weights.w_f_b, inputs[0..shape.head_dim]);
            try gates[t][1].init(exec, batch.g2[t], weights.w_g_b, inputs[shape.head_dim..][0..shape.head_dim]);
        }
        work.* = try prepareHeads(exec, state, proj[0 .. 3 * p], proj[3 * p ..][0..heads], batch.g1[t], batch.g2[t], batch.gated[t], shape, weights, null);
    }
    if (fused) pair.gates = &gates;
    pair.work[0].rule.previous = state.delta.s;
    pair.work[0].rule.state.s = confirmed;
    pair.work[1].rule.previous = confirmed;
    exec.run(heads, pair.work[0].rule.slots(), &pair, Pair.run);
    exec.add(.kda_rule, rule_at);
}

/// The output projection for a whole chunk.
pub fn outputBatch(
    exec: *const Context,
    batch: *Batch,
    outs: []const []f32,
    weights: Weights,
) Error!void {
    const width = outs.len;
    std.debug.assert(width <= batch.width);
    for (batch.in_views[0..width], batch.gated[0..width]) |*dst, row| dst.* = row;
    const at = exec.mark();
    try gemv_mod.gemvBatchTensor(exec, outs, weights.o_proj, batch.in_views[0..width], batch.gemv);
    exec.add(.kda_gemv, at);
}
