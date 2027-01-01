//! The gated delta product mixer of Mistral 5 Nano. Each head keeps one `[v_dim][qk_dim]` state
//! matrix. A token decays the whole matrix once with a single scalar per head, then applies
//! `householder` delta steps and reads the result with the query.
//!
//! Channel layout of the q, k and v projections, which is also the layout of the convolution:
//! q is `[head][d]`, k is `[head][step][d]` and v is `[head][step][d]`.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const ops = @import("ops.zig");
const nemo_loader = @import("nemo_loader.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = augur_weights.Error;
pub const Weights = nemo_loader.GdpWeights;

pub const Shape = struct {
    dim: u32,
    heads: u32,
    qk_dim: u32,
    v_dim: u32,
    householder: u32,
    conv_kernel: u32,
    norm_eps: f32,
    l2_eps: f32 = 1e-6,

    pub fn fromConfig(config: NemoConfig) Error!Shape {
        if (config.gdp.n_qk_heads != config.gdp.n_v_heads) return error.Malformed;
        return .{
            .dim = config.dim,
            .heads = config.gdp.n_v_heads,
            .qk_dim = config.gdp.qk_head_dim,
            .v_dim = config.gdp.v_head_dim,
            .householder = config.gdp.num_householder,
            .conv_kernel = config.gdp.conv_kernel_size,
            .norm_eps = config.norm_eps,
        };
    }

    fn q_len(self: Shape) usize {
        return @as(usize, self.heads) * self.qk_dim;
    }

    fn k_len(self: Shape) usize {
        return self.q_len() * self.householder;
    }

    fn v_len(self: Shape) usize {
        return @as(usize, self.heads) * self.householder * self.v_dim;
    }

    /// Channels that go through the convolution.
    pub fn channels(self: Shape) usize {
        return self.q_len() + self.k_len() + self.v_len();
    }

    /// Width of the attention output before the output projection.
    pub fn out_len(self: Shape) usize {
        return @as(usize, self.heads) * self.v_dim;
    }

    fn beta_len(self: Shape) usize {
        return @as(usize, self.heads) * self.householder;
    }

    /// One token's projections: q, k and v channels, then gate, decay and beta.
    pub fn proj_len(self: Shape) usize {
        return self.channels() + self.out_len() + self.heads + self.beta_len();
    }

    fn scratchCols(self: Shape) usize {
        return @max(@as(usize, self.dim), self.out_len());
    }
};

/// The projections of one token.
const Token = struct {
    qkv: []const f32,
    gate: []const f32,
    decay: []const f32,
    beta: []const f32,

    fn of(shape: Shape, proj: []const f32) Token {
        std.debug.assert(proj.len == shape.proj_len());
        const c = shape.channels();
        const g = shape.out_len();
        return .{
            .qkv = proj[0..c],
            .gate = proj[c..][0..g],
            .decay = proj[c + g ..][0..shape.heads],
            .beta = proj[c + g + shape.heads ..][0..shape.beta_len()],
        };
    }
};

pub const State = struct {
    shape: Shape,
    /// Recurrent matrices, `[head][v_dim][qk_dim]`.
    s: []f32,
    /// The raw inputs of the previous `conv_kernel - 1` tokens, oldest first.
    conv: []f32,
    proj: []f32,
    conv_out: []f32,
    q_n: []f32,
    k_n: []f32,
    beta: []f32,
    log_decay: []f32,
    core: []f32,
    gated: []f32,
    normed: []f32,
    scratch: []f32,

    /// The gemv scratch is sized for the workers of `exec`.
    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape) Error!State {
        if (shape.dim == 0 or shape.heads == 0 or shape.qk_dim == 0 or shape.v_dim == 0) return error.Malformed;
        if (shape.householder == 0 or shape.conv_kernel < 2) return error.Malformed;

        const heads: usize = shape.heads;
        const s = try gpa.alloc(f32, heads * shape.v_dim * shape.qk_dim);
        errdefer gpa.free(s);
        const conv = try gpa.alloc(f32, (shape.conv_kernel - 1) * shape.channels());
        errdefer gpa.free(conv);
        const proj = try gpa.alloc(f32, shape.proj_len());
        errdefer gpa.free(proj);
        const conv_out = try gpa.alloc(f32, shape.channels());
        errdefer gpa.free(conv_out);
        const q_n = try gpa.alloc(f32, shape.q_len());
        errdefer gpa.free(q_n);
        const k_n = try gpa.alloc(f32, shape.k_len());
        errdefer gpa.free(k_n);
        const beta = try gpa.alloc(f32, shape.beta_len());
        errdefer gpa.free(beta);
        const log_decay = try gpa.alloc(f32, heads);
        errdefer gpa.free(log_decay);
        const core = try gpa.alloc(f32, shape.out_len());
        errdefer gpa.free(core);
        const gated = try gpa.alloc(f32, shape.out_len());
        errdefer gpa.free(gated);
        const normed = try gpa.alloc(f32, shape.out_len());
        errdefer gpa.free(normed);
        const scratch = try gpa.alloc(f32, gemv_mod.scratchLen(exec, shape.scratchCols()));
        errdefer gpa.free(scratch);

        var self: State = .{
            .shape = shape,
            .s = s,
            .conv = conv,
            .proj = proj,
            .conv_out = conv_out,
            .q_n = q_n,
            .k_n = k_n,
            .beta = beta,
            .log_decay = log_decay,
            .core = core,
            .gated = gated,
            .normed = normed,
            .scratch = scratch,
        };
        self.reset();
        return self;
    }

    pub fn free(self: State, gpa: std.mem.Allocator) void {
        gpa.free(self.scratch);
        gpa.free(self.normed);
        gpa.free(self.gated);
        gpa.free(self.core);
        gpa.free(self.log_decay);
        gpa.free(self.beta);
        gpa.free(self.k_n);
        gpa.free(self.q_n);
        gpa.free(self.conv_out);
        gpa.free(self.proj);
        gpa.free(self.conv);
        gpa.free(self.s);
    }

    pub fn reset(self: *State) void {
        @memset(self.s, 0.0);
        @memset(self.conv, 0.0);
    }
};

/// One token through the mixer. `x` is the normed layer input, `out` receives the mixer output
/// that the caller writes back to the residual streams.
pub fn step(exec: *const Context, state: *State, w: Weights, x: []const f32, out: []f32) Error!void {
    const shape = state.shape;
    std.debug.assert(x.len == shape.dim);
    std.debug.assert(out.len == shape.dim);

    try project(exec, state.proj, shape, w, x, state.scratch);
    mix(exec, state, w, Token.of(shape, state.proj));
    try gemv_mod.gemvTensor(exec, out, w.wo, state.normed, state.scratch);
}

fn project(exec: *const Context, proj: []f32, shape: Shape, w: Weights, x: []const f32, scratch: []f32) Error!void {
    var outs: [6][]f32 = undefined;
    var tensors: [6]augur_weights.Tensor = undefined;
    for (projectionSpans(shape, w), 0..) |span, i| {
        outs[i] = proj[span.at..][0..span.len];
        tensors[i] = span.tensor;
    }
    try gemv_mod.projectGroup(exec, &outs, &tensors, x, scratch);
}

const Span = struct { at: usize, len: usize, tensor: augur_weights.Tensor };

fn projectionSpans(shape: Shape, w: Weights) [6]Span {
    const q = shape.q_len();
    const k = shape.k_len();
    const c = shape.channels();
    const g = shape.out_len();
    const h: usize = shape.heads;
    return .{
        .{ .at = 0, .len = q, .tensor = w.wq },
        .{ .at = q, .len = k, .tensor = w.wk },
        .{ .at = q + k, .len = c - q - k, .tensor = w.wv },
        .{ .at = c, .len = g, .tensor = w.wo_gate },
        .{ .at = c + g, .len = h, .tensor = w.w_decay },
        .{ .at = c + g + h, .len = shape.beta_len(), .tensor = w.w_beta },
    };
}

/// Heads are independent from the convolution to the output norm, so one range owns whole heads.
const Mix = struct {
    state: *State,
    w: Weights,
    token: Token,
    /// When set, the matrices go from `from` to `to` and `state.s` stays as it was.
    to: ?[]f32 = null,
    from: []const f32 = &.{},

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *const Mix = @ptrCast(@alignCast(ctx));
        for (first..last) |h| self.head(h);
    }

    fn head(self: *const Mix, h: usize) void {
        const st = self.state;
        const shape = st.shape;
        const kd: usize = shape.qk_dim;
        const vd: usize = shape.v_dim;
        const steps: usize = shape.householder;
        const kernel: usize = shape.conv_kernel;
        const q_off = shape.q_len();
        const v_off = q_off + shape.k_len();
        const width = shape.channels();

        convolve(st.conv, width, kernel, self.token.qkv, st.conv_out, h * kd, self.w.q_conv[h * kd * kernel ..][0 .. kd * kernel]);
        convolve(st.conv, width, kernel, self.token.qkv, st.conv_out, q_off + h * steps * kd, self.w.k_conv[h * steps * kd * kernel ..][0 .. steps * kd * kernel]);
        convolve(st.conv, width, kernel, self.token.qkv, st.conv_out, v_off + h * steps * vd, self.w.v_conv[h * steps * vd * kernel ..][0 .. steps * vd * kernel]);

        const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(kd)));
        const q = st.q_n[h * kd ..][0..kd];
        l2Normalize(q, st.conv_out[h * kd ..][0..kd], q_scale, shape.l2_eps);
        const keys = st.k_n[h * steps * kd ..][0 .. steps * kd];
        for (0..steps) |u| {
            const raw = st.conv_out[q_off + h * steps * kd ..][u * kd ..][0..kd];
            l2Normalize(keys[u * kd ..][0..kd], raw, 1.0, shape.l2_eps);
        }
        const values = st.conv_out[v_off + h * steps * vd ..][0 .. steps * vd];

        for (0..steps) |u| st.beta[h * steps + u] = ops.sigmoid(self.token.beta[h * steps + u]);
        const log_decay = logDecay(self.w.a_log[h], self.token.decay[h], self.w.dt_bias[h]);
        st.log_decay[h] = log_decay;

        const matrix = (self.to orelse st.s)[h * vd * kd ..][0 .. vd * kd];
        const decay = @exp(log_decay);
        if (self.to != null) {
            for (matrix, self.from[h * vd * kd ..][0 .. vd * kd]) |*e, from| e.* = from * decay;
        } else {
            for (matrix) |*e| e.* *= decay;
        }
        for (0..steps) |u| {
            const key = keys[u * kd ..][0..kd];
            const value = values[u * vd ..][0..vd];
            const b = st.beta[h * steps + u];
            for (0..vd) |r| {
                const row = matrix[r * kd ..][0..kd];
                axpy(row, key, b * (value[r] - dot(row, key)));
            }
        }

        const core = st.core[h * vd ..][0..vd];
        const gated = st.gated[h * vd ..][0..vd];
        for (0..vd) |r| core[r] = dot(matrix[r * kd ..][0..kd], q);
        const gate = self.token.gate[h * vd ..][0..vd];
        var r: usize = 0;
        while (r + lanes <= vd) : (r += lanes) gated[r..][0..lanes].* = @as(Vec, core[r..][0..lanes].*) * vector.silu(gate[r..][0..lanes].*);
        while (r < vd) : (r += 1) gated[r] = core[r] * ops.silu(gate[r]);
        ops.rmsNorm(st.normed[h * vd ..][0..vd], gated, self.w.o_norm[h * vd ..][0..vd], shape.norm_eps);
    }
};

fn mix(exec: *const Context, state: *State, w: Weights, token: Token) void {
    var work: Mix = .{ .state = state, .w = w, .token = token };
    exec.run(state.shape.heads, state.shape.heads, &work, Mix.range);
}

/// One token that reads the matrices `from` and leaves the new matrices in `to`, so both versions exist
/// afterwards. The convolution history still moves on.
fn mixInto(exec: *const Context, state: *State, w: Weights, token: Token, from: []const f32, to: []f32) void {
    var work: Mix = .{ .state = state, .w = w, .token = token, .to = to, .from = from };
    exec.run(state.shape.heads, state.shape.heads, &work, Mix.range);
}

/// Taps of channel `first + i` are `taps[i * kernel ..]`, the last tap multiplies the current
/// token. `history` holds the previous `kernel - 1` raw inputs of every channel, oldest first.
pub fn convolve(history: []f32, width: usize, kernel: usize, current: []const f32, out: []f32, first: usize, taps: []const f32) void {
    const count = taps.len / kernel;
    var done: usize = 0;
    if (kernel == 4) while (done + lanes <= count) : (done += lanes) {
        const c = first + done;
        const all: @Vector(4 * lanes, f32) = taps[done * 4 ..][0 .. 4 * lanes].*;
        const now: Vec = current[c..][0..lanes].*;
        var sum: Vec = @splat(0);
        inline for (0..4) |j| {
            const tap = @shuffle(f32, all, undefined, blk: {
                var mask: [lanes]i32 = undefined;
                for (&mask, 0..) |*m, k| m.* = 4 * k + j;
                break :blk mask;
            });
            const sample: Vec = if (j == 3) now else history[j * width + c ..][0..lanes].*;
            sum += sample * tap;
            if (j != 0) history[(j - 1) * width + c ..][0..lanes].* = sample;
        }
        out[c..][0..lanes].* = vector.silu(sum);
    };
    for (done..count) |i| {
        const c = first + i;
        const t = taps[i * kernel ..][0..kernel];
        var sum: f32 = 0.0;
        for (0..kernel - 1) |j| {
            const sample = history[j * width + c];
            sum += sample * t[j];
            if (j != 0) history[(j - 1) * width + c] = sample;
        }
        sum += current[c] * t[kernel - 1];
        history[(kernel - 2) * width + c] = current[c];
        out[c] = ops.silu(sum);
    }
}

fn l2Normalize(out: []f32, x: []const f32, scale: f32, eps: f32) void {
    const inv = scale / @sqrt(dot(x, x) + eps);
    for (out, x) |*o, v| o.* = v * inv;
}

/// Log of the per head decay of the state, always at most zero.
pub fn logDecay(a_log: f32, projected: f32, dt_bias: f32) f32 {
    return -@exp(a_log) * softplus(projected + dt_bias);
}

fn softplus(x: f32) f32 {
    return if (x <= 20.0) std.math.log1p(@exp(x)) else x;
}

const vector = @import("vector.zig");
const lanes = vector.lanes;
const Vec = vector.Vec;

fn dot(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + lanes <= a.len) : (i += lanes) {
        const x: Vec = a[i..][0..lanes].*;
        const y: Vec = b[i..][0..lanes].*;
        acc = @mulAdd(Vec, x, y, acc);
    }
    var sum = @reduce(.Add, acc);
    while (i < a.len) : (i += 1) sum += a[i] * b[i];
    return sum;
}

/// row += scale * x
fn axpy(row: []f32, x: []const f32, scale: f32) void {
    std.debug.assert(row.len == x.len);
    const s: Vec = @splat(scale);
    var i: usize = 0;
    while (i + lanes <= row.len) : (i += lanes) {
        const r: Vec = row[i..][0..lanes].*;
        const v: Vec = x[i..][0..lanes].*;
        row[i..][0..lanes].* = @mulAdd(Vec, s, v, r);
    }
    while (i < row.len) : (i += 1) row[i] += scale * x[i];
}

/// Room for the projections of a run of tokens, so each weight is read once for the whole run.
pub const Batch = struct {
    width: usize,
    proj: [][]f32,
    normed: [][]f32,
    in_views: [][]const f32,
    out_views: [][]f32,
    gemv: gemv_mod.BatchScratch,
    /// Time in the mixers of `stepRows`, without the projections.
    mix_ns: u64 = 0,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, width: usize) Error!Batch {
        if (width == 0) return error.Malformed;
        var self: Batch = std.mem.zeroInit(Batch, .{ .width = width });
        errdefer self.free(gpa);
        self.proj = try rows(gpa, width, shape.proj_len());
        self.normed = try rows(gpa, width, shape.out_len());
        self.in_views = try gpa.alloc([]const f32, width);
        self.out_views = try gpa.alloc([]f32, width);
        self.gemv = try gemv_mod.BatchScratch.alloc(gpa, exec, width, shape.scratchCols());
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        if (self.gemv.quant.len > 0) self.gemv.free(gpa);
        if (self.out_views.len > 0) gpa.free(self.out_views);
        if (self.in_views.len > 0) gpa.free(self.in_views);
        freeRows(gpa, self.normed);
        freeRows(gpa, self.proj);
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

/// A run of tokens in order. The projections and the output projection read each weight once
/// per `batch.width` tokens. The convolution and the recurrence still go one token at a time,
/// so the result matches `step` called on each token.
pub fn chunk(exec: *const Context, state: *State, batch: *Batch, w: Weights, xs: []const []const f32, outs: []const []f32) Error!void {
    std.debug.assert(xs.len == outs.len);
    const shape = state.shape;
    var at: usize = 0;
    while (at < xs.len) {
        const n = @min(batch.width, xs.len - at);
        const x_run = xs[at..][0..n];
        for (x_run) |x| std.debug.assert(x.len == shape.dim);

        for (projectionSpans(shape, w)) |span| {
            for (batch.out_views[0..n], batch.proj[0..n]) |*view, row| view.* = row[span.at..][0..span.len];
            try gemv_mod.gemvBatchTensor(exec, batch.out_views[0..n], span.tensor, x_run, batch.gemv);
        }
        for (0..n) |t| {
            mix(exec, state, w, Token.of(shape, batch.proj[t]));
            @memcpy(batch.normed[t], state.normed);
            batch.in_views[t] = batch.normed[t];
        }
        try gemv_mod.gemvBatchTensor(exec, outs[at..][0..n], w.wo, batch.in_views[0..n], batch.gemv);
        at += n;
    }
}

/// Rows `first` to `last` that belong to one state, in the order of its tokens.
pub const Run = struct { first: usize, last: usize };

/// Splits rows into the runs of equal states. The rows of a state must be next to each other.
pub fn runsOf(states: anytype, out: []Run) []Run {
    var n: usize = 0;
    for (states, 0..) |state, t| {
        if (t != 0 and states[t - 1] == state) out[n - 1].last = t + 1 else {
            out[n] = .{ .first = t, .last = t + 1 };
            n += 1;
        }
    }
    return out[0..n];
}

const MixRows = struct {
    states: []const *State,
    runs: []const Run,
    w: Weights,
    proj: []const []f32,
    outs: []const []f32,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const MixRows = @ptrCast(@alignCast(ctx));
        const shape = self.states[0].shape;
        const vd: usize = shape.v_dim;
        for (first..last) |i| {
            const run = self.runs[i / shape.heads];
            const h = i % shape.heads;
            // A head needs only its own past, so the heads of a chat run beside each other.
            for (run.first..run.last) |t| {
                const one: Mix = .{ .state = self.states[t], .w = self.w, .token = Token.of(shape, self.proj[t]) };
                one.head(h);
                @memcpy(self.outs[t][h * vd ..][0..vd], self.states[t].normed[h * vd ..][0..vd]);
            }
        }
    }
};

/// `step` for one token in each row. Rows with the same state are tokens of one chat in order.
/// Each weight is read once for all rows.
pub fn stepRows(exec: *const Context, states: []const *State, batch: *Batch, w: Weights, xs: []const []const f32, outs: []const []f32) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or n > max_run or xs.len != n or outs.len != n) return error.Malformed;
    const shape = states[0].shape;
    var views: [6][max_run][]f32 = undefined;
    var items: [6]gemv_mod.BatchProjection = undefined;
    for (projectionSpans(shape, w), &views, &items) |span, *column, *item| {
        for (column[0..n], batch.proj[0..n]) |*view, row| view.* = row[span.at..][0..span.len];
        item.* = .{ .outs = column[0..n], .tensor = span.tensor, .xs = xs };
    }
    try gemv_mod.projectBatchMany(exec, &items, batch.gemv);
    var held: [max_run]Run = undefined;
    const runs = runsOf(states, &held);
    var work: MixRows = .{ .states = states, .runs = runs, .w = w, .proj = batch.proj[0..n], .outs = batch.normed[0..n] };
    const at = @import("profile.zig").now();
    exec.run(runs.len * shape.heads, runs.len * shape.heads, &work, MixRows.range);
    batch.mix_ns += @import("profile.zig").now() - at;
    for (batch.in_views[0..n], batch.normed[0..n]) |*view, row| view.* = row;
    try gemv_mod.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, batch.gemv);
}

/// Most tokens in one `verifyChunk`.
const max_run = 32;

/// What a layer needs to give back the tokens of a verify pass that are not kept.
pub const Spare = struct {
    /// `alt[j]` holds the matrices after token `j + 1` of the pass.
    alt: [][]f32,
    /// The convolution history from before the pass.
    conv: []f32,
    /// The raw convolution inputs of the tokens of the pass, `[token][channel]`.
    inputs: []f32,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!Spare {
        if (width == 0) return error.Malformed;
        const alt = try gpa.alloc([]f32, width - 1);
        errdefer gpa.free(alt);
        var made: usize = 0;
        errdefer for (alt[0..made]) |m| gpa.free(m);
        for (alt) |*m| {
            m.* = try gpa.alloc(f32, @as(usize, shape.heads) * shape.v_dim * shape.qk_dim);
            made += 1;
        }
        const conv = try gpa.alloc(f32, (shape.conv_kernel - 1) * shape.channels());
        errdefer gpa.free(conv);
        const inputs = try gpa.alloc(f32, width * shape.channels());
        return .{ .alt = alt, .conv = conv, .inputs = inputs };
    }

    pub fn free(self: Spare, gpa: std.mem.Allocator) void {
        gpa.free(self.inputs);
        gpa.free(self.conv);
        for (self.alt) |m| gpa.free(m);
        gpa.free(self.alt);
    }
};

/// `chunk` for a run of at most `batch.width` tokens that `keep` may cut short. The first
/// token updates the state in place. Each later token decays and updates a copy of the matrices
/// before it, so the state after every prefix of the run exists and no copy of a matrix is made.
pub fn verifyChunk(exec: *const Context, state: *State, batch: *Batch, spare: *Spare, w: Weights, xs: []const []const f32, outs: []const []f32) Error!void {
    const n = xs.len;
    const shape = state.shape;
    if (n == 0 or n > batch.width or n - 1 > spare.alt.len or outs.len != n) return error.Malformed;
    for (xs) |x| std.debug.assert(x.len == shape.dim);
    @memcpy(spare.conv, state.conv);

    if (n > max_run) return error.Malformed;
    var views: [6][max_run][]f32 = undefined;
    var items: [6]gemv_mod.BatchProjection = undefined;
    for (projectionSpans(shape, w), &views, &items) |span, *column, *item| {
        for (column[0..n], batch.proj[0..n]) |*view, row| view.* = row[span.at..][0..span.len];
        item.* = .{ .outs = column[0..n], .tensor = span.tensor, .xs = xs };
    }
    try gemv_mod.projectBatchMany(exec, &items, batch.gemv);
    for (0..n) |t| {
        const token = Token.of(shape, batch.proj[t]);
        @memcpy(spare.inputs[t * shape.channels() ..][0..shape.channels()], token.qkv);
        if (t == 0) {
            mix(exec, state, w, token);
        } else {
            mixInto(exec, state, w, token, if (t == 1) state.s else spare.alt[t - 2], spare.alt[t - 1]);
        }
        @memcpy(batch.normed[t], state.normed);
        batch.in_views[t] = batch.normed[t];
    }
    try gemv_mod.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, batch.gemv);
}

/// Makes the state the one after the first `k` tokens of the last `verifyChunk`, which had `n`.
pub fn keep(state: *State, spare: *Spare, n: usize, k: usize) void {
    std.debug.assert(k >= 1 and k <= n);
    if (k >= 2) std.mem.swap([]f32, &state.s, &spare.alt[k - 2]);
    if (k == n) return;
    const width = state.shape.channels();
    const rows = state.shape.conv_kernel - 1;
    for (0..rows) |r| {
        const at = k + r;
        const dst = state.conv[r * width ..][0..width];
        if (at < rows) {
            @memcpy(dst, spare.conv[at * width ..][0..width]);
        } else {
            @memcpy(dst, spare.inputs[(at - rows) * width ..][0..width]);
        }
    }
}
