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
const packed_rows = @import("rows.zig");
const profile = @import("profile.zig");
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

/// On a cache line, so that no vector of a row lies in two lines.
const Matrices = []align(std.atomic.cache_line) f32;

pub const State = struct {
    shape: Shape,
    /// Recurrent matrices, `[head][v_dim][qk_dim]`.
    s: Matrices,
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
        const s = try gpa.alignedAlloc(f32, .fromByteUnits(std.atomic.cache_line), heads * shape.v_dim * shape.qk_dim);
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

        const matrix = st.s[h * vd * kd ..][0 .. vd * kd];
        const decay = @exp(log_decay);
        for (matrix) |*e| e.* *= decay;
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
    /// Room for `Block` of each worker.
    block: []align(std.atomic.cache_line) f32,
    /// Time in the mixers of `stepRows`, without the projections.
    mix_ns: u64 = 0,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape, width: usize) Error!Batch {
        if (width == 0) return error.Malformed;
        var self: Batch = std.mem.zeroInit(Batch, .{ .width = width });
        errdefer self.free(gpa);
        self.proj = try packed_rows.alloc(f32, gpa, width, shape.proj_len());
        self.normed = try packed_rows.alloc(f32, gpa, width, shape.out_len());
        self.in_views = try gpa.alloc([]const f32, width);
        self.out_views = try gpa.alloc([]f32, width);
        self.block = try gpa.alignedAlloc(f32, .fromByteUnits(std.atomic.cache_line), exec.workers() * Block.room(shape));
        self.gemv = try gemv_mod.BatchScratch.alloc(gpa, exec, @min(width, max_run), shape.scratchCols());
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        if (self.gemv.quant.len > 0) self.gemv.free(gpa);
        if (self.block.len > 0) gpa.free(self.block);
        if (self.out_views.len > 0) gpa.free(self.out_views);
        if (self.in_views.len > 0) gpa.free(self.in_views);
        packed_rows.free(f32, gpa, self.normed);
        packed_rows.free(f32, gpa, self.proj);
        self.* = undefined;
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
        const n = @min(batch.width, max_run, xs.len - at);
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

/// `Mix` for runs of rows, with the same values. A head needs only its own past, so the heads of a chat
/// run beside each other. A row of a recurrent matrix needs only itself and the keys, so a few rows go
/// through several tokens before the next rows do. They stay in the first cache, and so do the keys.
const Block = struct {
    states: []const *State,
    runs: []const Run,
    w: Weights,
    proj: []const []f32,
    outs: []const []f32,
    scratch: []align(std.atomic.cache_line) f32,
    /// For one run that `keep` can cut short. Token 0 changes the matrices of the state, and each later
    /// token leaves its matrices in `alt`.
    spare: ?*Spare = null,

    /// Tokens that go through a head together, and matrix rows that go through them together.
    const tile = 8;
    const group = 8;

    /// The parts of the scratch of one worker, for one head: the taps by tap and channel, and for
    /// each token of a tile the channels after the convolution, the normed query and keys, the result,
    /// and the decay and the step sizes.
    const Room = struct {
        taps: []f32,
        mixed: []f32,
        keys: []f32,
        core: []f32,
        factors: []f32,
    };

    fn sizes(shape: Shape) [5]usize {
        const c = shape.channels() / shape.heads;
        const kd: usize = shape.qk_dim;
        return .{ c * shape.conv_kernel, tile * c, tile * kd * (shape.householder + 1), tile * shape.v_dim, tile * (shape.householder + 1) };
    }

    fn aligned(len: usize) usize {
        return std.mem.alignForward(usize, len, std.atomic.cache_line / @sizeOf(f32));
    }

    fn room(shape: Shape) usize {
        var sum: usize = 0;
        for (sizes(shape)) |len| sum += aligned(len);
        return sum;
    }

    fn roomOf(self: *const Block, slot: usize) Room {
        const shape = self.states[0].shape;
        var out: Room = undefined;
        var at = slot * room(shape);
        inline for (@typeInfo(Room).@"struct".field_names, 0..) |name, i| {
            const len = sizes(shape)[i];
            @field(out, name) = self.scratch[at..][0..len];
            at += aligned(len);
        }
        return out;
    }

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *const Block = @ptrCast(@alignCast(ctx));
        const heads = self.states[0].shape.heads;
        const own = self.roomOf(slot);
        for (first..last) |i| self.head(self.runs[i / heads], i % heads, own);
    }

    fn head(self: *const Block, run: Run, h: usize, own: Room) void {
        const st = self.states[run.first];
        const shape = st.shape;
        const kd: usize = shape.qk_dim;
        const vd: usize = shape.v_dim;
        const steps: usize = shape.householder;
        const kernel: usize = shape.conv_kernel;
        const q_off = shape.q_len();
        const v_off = q_off + shape.k_len();
        const count = kd + steps * kd + steps * vd;
        const w = self.w;
        // The channels of this head: where they are in a projection, where in `mixed`, and their taps.
        const parts = [3]Part{
            .{ .from = h * kd, .to = 0, .len = kd, .taps = w.q_conv[h * kd * kernel ..] },
            .{ .from = q_off + h * steps * kd, .to = kd, .len = steps * kd, .taps = w.k_conv[h * steps * kd * kernel ..] },
            .{ .from = v_off + h * steps * vd, .to = kd + steps * kd, .len = steps * vd, .taps = w.v_conv[h * steps * vd * kernel ..] },
        };
        for (parts) |p| spreadTaps(own.taps[p.to..], count, p.taps[0 .. p.len * kernel], kernel);
        if (self.spare) |spare| self.save(spare, run, &parts);
        const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(kd)));
        const first = h * vd * kd;

        var at = run.first;
        while (at < run.last) : (at += tile) {
            const n = @min(tile, run.last - at);
            for (0..n) |i| {
                const t = at + i;
                const token = Token.of(shape, self.proj[t]);
                const mixed = own.mixed[i * count ..][0..count];
                for (parts) |p| self.convolveRow(run, t, p, own.taps, count, mixed);
                // The query is behind the keys, as one more step that only reads.
                const keys = own.keys[i * (steps + 1) * kd ..][0 .. (steps + 1) * kd];
                l2Normalize(keys[steps * kd ..][0..kd], mixed[0..kd], q_scale, shape.l2_eps);
                for (0..steps) |u| l2Normalize(keys[u * kd ..][0..kd], mixed[kd + u * kd ..][0..kd], 1.0, shape.l2_eps);
                const factors = own.factors[i * (steps + 1) ..][0 .. steps + 1];
                for (factors[0..steps], token.beta[h * steps ..][0..steps]) |*to, raw| to.* = ops.sigmoid(raw);
                factors[steps] = @exp(logDecay(w.a_log[h], token.decay[h], w.dt_bias[h]));
            }
            var from: [tile][]const f32 = undefined;
            var to: [tile][]f32 = undefined;
            for (from[0..n], to[0..n], at - run.first..) |*a, *b, t| {
                a.* = self.matrices(run, t -| 1)[first..][0 .. vd * kd];
                b.* = self.matrices(run, t)[first..][0 .. vd * kd];
            }
            var r: usize = 0;
            if (kd % lanes == 0) while (r + group <= vd) : (r += group) {
                for (from[0..n], to[0..n], 0..) |a, b, i| advance(group, a[r * kd ..][0 .. group * kd], b[r * kd ..][0 .. group * kd], own, i, r, shape);
            };
            while (r < vd) : (r += 1) for (from[0..n], to[0..n], 0..) |a, b, i| advanceOne(a[r * kd ..][0..kd], b[r * kd ..][0..kd], own, i, r, shape);

            for (0..n) |i| {
                const core = own.core[i * vd ..][0..vd];
                const gate = Token.of(shape, self.proj[at + i]).gate[h * vd ..][0..vd];
                var k: usize = 0;
                while (k + lanes <= vd) : (k += lanes) core[k..][0..lanes].* = @as(Vec, core[k..][0..lanes].*) * vector.silu(gate[k..][0..lanes].*);
                while (k < vd) : (k += 1) core[k] *= ops.silu(gate[k]);
                ops.rmsNorm(self.outs[at + i][h * vd ..][0..vd], core, w.o_norm[h * vd ..][0..vd], shape.norm_eps);
            }
        }
        self.keepHistory(run, &parts);
    }

    const Part = struct { from: usize, to: usize, len: usize, taps: []const f32 };

    /// The matrices after token `t` of a run.
    fn matrices(self: *const Block, run: Run, t: usize) []f32 {
        if (self.spare) |spare| if (t != 0) return spare.alt[t - 1];
        return self.states[run.first].s;
    }

    /// Keeps the history and the inputs of the channels of `parts` for `keep`.
    fn save(self: *const Block, spare: *Spare, run: Run, parts: []const Part) void {
        const st = self.states[run.first];
        const width = st.shape.channels();
        for (parts) |p| {
            for (0..st.shape.conv_kernel - 1) |j| @memcpy(spare.conv[j * width + p.from ..][0..p.len], st.conv[j * width + p.from ..][0..p.len]);
            for (self.proj[run.first..run.last], 0..) |row, t| @memcpy(spare.inputs[t * width + p.from ..][0..p.len], row[p.from..][0..p.len]);
        }
    }

    /// Writes tap `j` of channel `i` to `out[j * stride + i]`.
    fn spreadTaps(out: []f32, stride: usize, taps: []const f32, kernel: usize) void {
        const count = taps.len / kernel;
        var i: usize = 0;
        if (kernel == 4) while (i + lanes <= count) : (i += lanes) {
            const all: @Vector(4 * lanes, f32) = taps[i * 4 ..][0 .. 4 * lanes].*;
            inline for (0..4) |j| out[j * stride + i ..][0..lanes].* = @shuffle(f32, all, undefined, std.simd.iota(i32, lanes) * @as(@Vector(lanes, i32), @splat(4)) + @as(@Vector(lanes, i32), @splat(j)));
        };
        while (i < count) : (i += 1) for (0..kernel) |j| {
            out[j * stride + i] = taps[i * kernel + j];
        };
    }

    /// The raw channels of the token `back` places before row `t` of a run.
    fn past(self: *const Block, run: Run, t: usize, back: usize) []const f32 {
        const shape = self.states[run.first].shape;
        const width = shape.channels();
        if (t - run.first >= back) return self.proj[t - back][0..width];
        const row = shape.conv_kernel - 1 + (t - run.first) - back;
        return self.states[run.first].conv[row * width ..][0..width];
    }

    /// `convolve` for the channels of `p` and row `t`, which leaves the history as it is.
    fn convolveRow(self: *const Block, run: Run, t: usize, p: Part, taps: []const f32, stride: usize, out: []f32) void {
        const kernel: usize = self.states[run.first].shape.conv_kernel;
        var done: usize = 0;
        if (kernel == 4) {
            var inputs: [4][]const f32 = undefined;
            for (&inputs, 0..) |*in, j| in.* = self.past(run, t, 3 - j)[p.from..][0..p.len];
            while (done + lanes <= p.len) : (done += lanes) {
                var sum: Vec = @splat(0);
                inline for (inputs, 0..) |in, j| sum += @as(Vec, in[done..][0..lanes].*) * @as(Vec, taps[j * stride + p.to + done ..][0..lanes].*);
                out[p.to + done ..][0..lanes].* = vector.silu(sum);
            }
        }
        for (done..p.len) |i| {
            var sum: f32 = 0.0;
            for (0..kernel) |j| sum += self.past(run, t, kernel - 1 - j)[p.from + i] * taps[j * stride + p.to + i];
            out[p.to + i] = ops.silu(sum);
        }
    }

    /// Makes the history the one after the run, for the channels of `parts`.
    fn keepHistory(self: *const Block, run: Run, parts: []const Part) void {
        const st = self.states[run.first];
        const width = st.shape.channels();
        const rows = st.shape.conv_kernel - 1;
        // A row comes from a later one, so none is read after it was written.
        for (0..rows) |j| {
            const from = self.past(run, run.last, rows - j);
            for (parts) |p| @memcpy(st.conv[j * width + p.from ..][0..p.len], from[p.from..][0..p.len]);
        }
    }

    /// Takes one matrix row through token `i` of the tile, and leaves it in `row`.
    fn advanceOne(from: []const f32, row: []f32, own: Room, i: usize, r: usize, shape: Shape) void {
        const kd: usize = shape.qk_dim;
        const steps: usize = shape.householder;
        const keys = own.keys[i * (steps + 1) * kd ..];
        const factors = own.factors[i * (steps + 1) ..][0 .. steps + 1];
        const values = own.mixed[i * (kd + steps * (kd + shape.v_dim)) + (steps + 1) * kd ..];
        for (row, from) |*e, v| e.* = v * factors[steps];
        for (0..steps) |u| {
            const key = keys[u * kd ..][0..kd];
            axpy(row, key, factors[u] * (values[u * shape.v_dim + r] - dot(row, key)));
        }
        own.core[i * shape.v_dim + r] = dot(row, keys[steps * kd ..][0..kd]);
    }

    /// `advanceOne` for `n` rows from row `r` on. The change of one step and the product for the next
    /// one are one pass over the rows.
    fn advance(comptime n: usize, from: []const f32, rows: []f32, own: Room, i: usize, r: usize, shape: Shape) void {
        const kd: usize = shape.qk_dim;
        const vd: usize = shape.v_dim;
        const steps: usize = shape.householder;
        const keys = own.keys[i * (steps + 1) * kd ..][0 .. (steps + 1) * kd];
        const factors = own.factors[i * (steps + 1) ..][0 .. steps + 1];
        const values = own.mixed[i * (kd + steps * (kd + vd)) + (steps + 1) * kd ..];
        var sums = pass(n, from, rows, kd, null, @splat(factors[steps]), keys[0..kd]);
        for (0..steps) |u| {
            var change: [n]f32 = undefined;
            for (&change, sums, values[u * vd + r ..][0..n]) |*c, sum, v| c.* = factors[u] * (v - sum);
            sums = pass(n, rows, rows, kd, keys[u * kd ..][0..kd], change, keys[(u + 1) * kd ..][0..kd]);
        }
        own.core[i * vd + r ..][0..n].* = sums;
    }

    /// Adds `change[k] * key` to row `k` of `from`, or multiplies the row by `change[k]` without a key. It
    /// leaves the rows in `rows` and returns their products with `next`.
    inline fn pass(comptime n: usize, from: []const f32, rows: []f32, kd: usize, key: ?[]const f32, change: [n]f32, next: []const f32) [n]f32 {
        var sums: [n]Vec = @splat(@splat(0));
        var at: usize = 0;
        while (at < kd) : (at += lanes) {
            const y: Vec = next[at..][0..lanes].*;
            const x: Vec = if (key) |k| k[at..][0..lanes].* else undefined;
            inline for (&sums, 0..) |*sum, k| {
                const held: Vec = from[k * kd + at ..][0..lanes].*;
                const factor: Vec = @splat(change[k]);
                const value = if (key != null) @mulAdd(Vec, factor, x, held) else held * factor;
                rows[k * kd + at ..][0..lanes].* = value;
                sum.* = @mulAdd(Vec, value, y, sum.*);
            }
        }
        return addLanes(n, sums);
    }

    /// The sum of the lanes of each vector, added in the order of the lanes as `@reduce` does.
    inline fn addLanes(comptime n: usize, sums: [n]Vec) [n]f32 {
        comptime std.debug.assert(n == 8);
        var total: @Vector(n, f32) = undefined;
        inline for (0..lanes / n) |half| {
            var eight: [n]@Vector(n, f32) = undefined;
            inline for (sums, &eight) |sum, *to| to.* = @shuffle(f32, sum, undefined, std.simd.iota(i32, n) + @as(@Vector(n, i32), @splat(half * n)));
            inline for (transposed(eight), 0..) |column, k| total = if (half == 0 and k == 0) column else total + column;
        }
        return total;
    }

    fn transposed(rows: [8]@Vector(8, f32)) [8]@Vector(8, f32) {
        var now = rows;
        // Each turn exchanges blocks of 4, 2 and 1 values across the diagonal.
        inline for (.{ 4, 2, 1 }) |size| {
            const low: @Vector(8, i32), const high: @Vector(8, i32) = comptime masks: {
                var a: [8]i32 = undefined;
                var b: [8]i32 = undefined;
                for (0..8) |k| {
                    const second = k / size % 2 == 1;
                    a[k] = if (second) ~@as(i32, k - size) else k;
                    b[k] = if (second) ~@as(i32, k) else k + size;
                }
                break :masks .{ a, b };
            };
            inline for (0..8) |k| if (k / size % 2 == 0) {
                const top = now[k];
                const bottom = now[k + size];
                now[k] = @shuffle(f32, top, bottom, low);
                now[k + size] = @shuffle(f32, top, bottom, high);
            };
        }
        return now;
    }
};

/// `step` for one token in each row. Rows with the same state are tokens of one chat in order.
/// Each weight is read once for all rows.
pub fn stepRows(exec: *const Context, states: []const *State, batch: *Batch, w: Weights, xs: []const []const f32, outs: []const []f32) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or n > max_block or xs.len != n or outs.len != n) return error.Malformed;
    const shape = states[0].shape;
    var views: [6][max_block][]f32 = undefined;
    var items: [6]gemv_mod.BatchProjection = undefined;
    for (projectionSpans(shape, w), &views, &items) |span, *column, *item| {
        for (column[0..n], batch.proj[0..n]) |*view, row| view.* = row[span.at..][0..span.len];
        item.* = .{ .outs = column[0..n], .tensor = span.tensor, .xs = xs };
    }
    try gemv_mod.projectBlocks(exec, &items, batch.gemv);
    var held: [max_block]Run = undefined;
    const runs = runsOf(states, &held);
    const at = profile.now();
    const tasks = runs.len * shape.heads;
    var work: Block = .{ .states = states, .runs = runs, .w = w, .proj = batch.proj[0..n], .outs = batch.normed[0..n], .scratch = batch.block };
    exec.run(tasks, tasks, &work, Block.range);
    batch.mix_ns += profile.now() - at;
    for (batch.in_views[0..n], batch.normed[0..n]) |*view, row| view.* = row;
    try gemv_mod.projectBlocks(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, batch.gemv);
}

/// Most tokens in one `verifyChunk`, and the most that a product on the host takes in one call.
const max_run = 32;
/// Most rows in one `stepRows`.
pub const max_block = @import("tensix.zig").block_rows;

/// What a layer needs to give back the tokens of a verify pass that are not kept.
pub const Spare = struct {
    /// `alt[j]` holds the matrices after token `j + 1` of the pass.
    alt: []Matrices,
    /// The convolution history from before the pass.
    conv: []f32,
    /// The raw convolution inputs of the tokens of the pass, `[token][channel]`.
    inputs: []f32,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!Spare {
        if (width == 0) return error.Malformed;
        const alt = try gpa.alloc(Matrices, width - 1);
        errdefer gpa.free(alt);
        var made: usize = 0;
        errdefer for (alt[0..made]) |m| gpa.free(m);
        for (alt) |*m| {
            m.* = try gpa.alignedAlloc(f32, .fromByteUnits(std.atomic.cache_line), @as(usize, shape.heads) * shape.v_dim * shape.qk_dim);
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

    if (n > max_run) return error.Malformed;
    var views: [6][max_run][]f32 = undefined;
    var items: [6]gemv_mod.BatchProjection = undefined;
    for (projectionSpans(shape, w), &views, &items) |span, *column, *item| {
        for (column[0..n], batch.proj[0..n]) |*view, row| view.* = row[span.at..][0..span.len];
        item.* = .{ .outs = column[0..n], .tensor = span.tensor, .xs = xs };
    }
    try gemv_mod.projectBatchMany(exec, &items, batch.gemv);
    const at = profile.now();
    var work: Block = .{ .states = &.{state}, .runs = &.{.{ .first = 0, .last = n }}, .w = w, .proj = batch.proj[0..n], .outs = batch.normed[0..n], .scratch = batch.block, .spare = spare };
    exec.run(shape.heads, shape.heads, &work, Block.range);
    batch.mix_ns += profile.now() - at;
    for (batch.in_views[0..n], batch.normed[0..n]) |*view, row| view.* = row;
    try gemv_mod.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.wo, .xs = batch.in_views[0..n] }}, batch.gemv);
}

/// Makes the state the one after the first `k` tokens of the last `verifyChunk`, which had `n`.
pub fn keep(state: *State, spare: *Spare, n: usize, k: usize) void {
    std.debug.assert(k >= 1 and k <= n);
    if (k >= 2) std.mem.swap(Matrices, &state.s, &spare.alt[k - 2]);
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
