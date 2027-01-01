//! The gated delta net of Qwen3.8-Flash-Next. Each value head keeps a matrix `S[k][v]`. A token
//! decays the matrix with one scalar, moves the value that the key reads towards the new value,
//! and reads the result with the query. Several value heads share one query and key head.
//!
//! Channels of the projection and of the convolution: all q heads, then all k heads, then all v
//! heads.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv = @import("../gemv.zig");
const gdp = @import("../gdp.zig");
const Context = @import("../Context.zig").Context;
const config_mod = @import("Config.zig");
const loader = @import("loader.zig");
const kernel = @import("kernel.zig");
const vector = @import("../vector.zig");

const Vec = kernel.Vec;
const lanes = kernel.lanes;

pub const Error = augur_weights.Error;

/// Most rows in one call.
pub const max_rows = 32;

/// Most updates that a state keeps out of its matrices. A call that would pass this number
/// first writes all of them into the matrices.
pub const max_pending = 32;

comptime {
    std.debug.assert(max_rows <= max_pending);
}

/// Largest head width and convolution kernel that the loops have stack room for.
const max_head = 256;
const max_kernel = 16;

/// Channels that one convolution range handles.
const conv_block = 128;

const l2_eps: f32 = 1e-6;

pub const Shape = struct {
    hidden: u32,
    delta: config_mod.Delta,
    eps: f32,

    pub fn fromConfig(c: config_mod.Config) Shape {
        return .{ .hidden = c.hidden, .delta = c.delta, .eps = c.norm_eps };
    }

    fn channels(self: Shape) usize {
        return self.delta.convChannels();
    }

    fn matrixLen(self: Shape) usize {
        return @as(usize, self.delta.n_v_heads) * self.delta.v_dim * self.delta.k_dim;
    }

    fn historyLen(self: Shape) usize {
        return (self.delta.conv_kernel - 1) * self.channels();
    }

    fn valid(self: Shape) bool {
        const d = self.delta;
        return self.hidden != 0 and d.n_qk_heads != 0 and d.n_v_heads != 0 and d.n_v_heads % d.n_qk_heads == 0 and
            d.k_dim != 0 and d.k_dim <= max_head and d.v_dim != 0 and d.v_dim <= max_head and
            d.conv_kernel >= 2 and d.conv_kernel <= max_kernel;
    }

    /// Columns of the widest matrix that a layer projects, for the scratch of the products.
    pub fn scratchCols(self: Shape) usize {
        return @max(@as(usize, self.hidden), self.delta.vWidth());
    }
};

/// The updates of a head that are not yet in its matrix. Update `e` sets `S = S * decay[e]`
/// and then adds the outer product of `deltas[e]` and `keys[e]`.
const Pending = struct {
    count: usize,
    vd: usize,
    decay: []const f32,
    keys: []const f32,
    deltas: []const f32,
};

/// What one chat keeps: the matrices, the updates that are not yet in them, and the last raw
/// convolution inputs. The matrix of a head is the state before the pending updates.
pub const State = struct {
    shape: Shape,
    /// `[v head][tile][k][v in tile]`, see `tileWidth`.
    s: []f32,
    /// The raw inputs of the previous `kernel - 1` tokens, `[age][channel]`, oldest first.
    conv: []f32,
    /// `[v head][update]`.
    decay: []f32,
    /// `[v head][update][k]`.
    keys: []f32,
    /// `[v head][update][v]`.
    deltas: []f32,
    /// Updates in use, one for each token since the matrices were written.
    pending: usize = 0,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape) Error!State {
        if (!shape.valid()) return error.Malformed;
        const d = shape.delta;
        const heads: usize = d.n_v_heads;
        const s = try gpa.alloc(f32, shape.matrixLen());
        errdefer gpa.free(s);
        const conv = try gpa.alloc(f32, shape.historyLen());
        errdefer gpa.free(conv);
        const decay = try gpa.alloc(f32, heads * max_pending);
        errdefer gpa.free(decay);
        const keys = try gpa.alloc(f32, heads * max_pending * d.k_dim);
        errdefer gpa.free(keys);
        const deltas = try gpa.alloc(f32, heads * max_pending * d.v_dim);
        var self: State = .{ .shape = shape, .s = s, .conv = conv, .decay = decay, .keys = keys, .deltas = deltas };
        self.reset();
        return self;
    }

    pub fn free(self: State, gpa: std.mem.Allocator) void {
        gpa.free(self.deltas);
        gpa.free(self.keys);
        gpa.free(self.decay);
        gpa.free(self.conv);
        gpa.free(self.s);
    }

    pub fn reset(self: *State) void {
        @memset(self.s, 0);
        @memset(self.conv, 0);
        self.pending = 0;
    }

    /// Makes this state equal to `other`, which has the same shape.
    pub fn copyFrom(self: *State, other: *const State) void {
        std.debug.assert(self.s.len == other.s.len and self.conv.len == other.conv.len);
        @memcpy(self.s, other.s);
        @memcpy(self.conv, other.conv);
        const kd: usize = self.shape.delta.k_dim;
        const vd: usize = self.shape.delta.v_dim;
        const m = other.pending;
        for (0..self.shape.delta.n_v_heads) |h| {
            @memcpy(self.decay[h * max_pending ..][0..m], other.decay[h * max_pending ..][0..m]);
            @memcpy(self.keys[h * max_pending * kd ..][0 .. m * kd], other.keys[h * max_pending * kd ..][0 .. m * kd]);
            @memcpy(self.deltas[h * max_pending * vd ..][0 .. m * vd], other.deltas[h * max_pending * vd ..][0 .. m * vd]);
        }
        self.pending = m;
    }

    /// Writes the pending updates into the matrices. The next token sees the same state.
    pub fn settle(self: *State) void {
        settleHeads(self, 0, self.shape.delta.n_v_heads, 0);
        self.pending = 0;
    }

    /// `settle` with the workers of `exec`.
    pub fn settleWith(self: *State, exec: *const Context) void {
        if (self.pending == 0) return;
        const heads: usize = self.shape.delta.n_v_heads;
        exec.run(heads, heads, self, settleHeads);
        self.pending = 0;
    }

    fn settleHeads(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const State = @ptrCast(@alignCast(ctx));
        const kd: usize = self.shape.delta.k_dim;
        const vd: usize = self.shape.delta.v_dim;
        for (first..last) |h| applyGeneric(.settle, self.s[h * vd * kd ..][0 .. vd * kd], kd, vd, self.view(h));
    }

    /// The value columns of a tile of `s`.
    pub fn tile(self: *const State) usize {
        return tileWidth(self.shape.delta.v_dim);
    }

    fn view(self: *const State, h: usize) Pending {
        const kd: usize = self.shape.delta.k_dim;
        const vd: usize = self.shape.delta.v_dim;
        const m = self.pending;
        return .{
            .count = m,
            .vd = vd,
            .decay = self.decay[h * max_pending ..][0..m],
            .keys = self.keys[h * max_pending * kd ..][0 .. m * kd],
            .deltas = self.deltas[h * max_pending * vd ..][0 .. m * vd],
        };
    }
};

/// What a chat needs to give back the tokens of a verify pass that are not kept.
pub const Spare = struct {
    /// The convolution history from before the pass.
    conv: []f32,
    /// The raw convolution inputs of the tokens of the pass, `[token][channel]`.
    inputs: []f32,
    /// Tokens of the last pass.
    tokens: usize = 0,
    /// Updates that were pending before the first token of the last pass.
    base: usize = 0,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!Spare {
        if (width == 0 or !shape.valid()) return error.Malformed;
        const conv = try gpa.alloc(f32, shape.historyLen());
        errdefer gpa.free(conv);
        const inputs = try gpa.alloc(f32, width * shape.channels());
        return .{ .conv = conv, .inputs = inputs };
    }

    pub fn free(self: Spare, gpa: std.mem.Allocator) void {
        gpa.free(self.inputs);
        gpa.free(self.conv);
    }
};

/// Room for the rows of one call.
pub const Batch = struct {
    shape: Shape,
    /// The rows that the core takes in one call.
    width: usize,
    /// The rows that one call of the projections takes, at least `width`.
    project: usize,
    qkv: [][]f32,
    z: [][]f32,
    a: [][]f32,
    b: [][]f32,
    conv_out: [][]f32,
    gated: [][]f32,
    outs: [4][kernel.max_project][]f32 = undefined,
    ins: [kernel.max_project][]const f32 = undefined,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!Batch {
        return allocProject(gpa, shape, width, width);
    }

    /// `alloc` with room for the projections of `project` rows, which the core takes in calls of
    /// `width` rows.
    pub fn allocProject(gpa: std.mem.Allocator, shape: Shape, width: usize, project: usize) Error!Batch {
        if (width == 0 or width > max_rows or project < width or project > kernel.max_project or !shape.valid()) return error.Malformed;
        var self: Batch = .{ .shape = shape, .width = width, .project = project, .qkv = &.{}, .z = &.{}, .a = &.{}, .b = &.{}, .conv_out = &.{}, .gated = &.{} };
        errdefer self.free(gpa);
        const d = shape.delta;
        self.qkv = try rows(gpa, project, shape.channels());
        self.z = try rows(gpa, project, d.vWidth());
        self.a = try rows(gpa, project, d.n_v_heads);
        self.b = try rows(gpa, project, d.n_v_heads);
        self.conv_out = try rows(gpa, width, shape.channels());
        self.gated = try rows(gpa, project, d.vWidth());
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        inline for (.{ "gated", "conv_out", "b", "a", "z", "qkv" }) |name| freeRows(gpa, @field(self, name));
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

/// Taps of channel `c` are `taps[c * kernel ..]`, the last tap multiplies the newest input.
const Convolve = struct {
    shape: Shape,
    taps: []const f32,
    states: []const *State,
    runs: []const gdp.Run,
    spares: ?[]const *Spare,
    qkv: []const []const f32,
    out: []const []f32,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Convolve = @ptrCast(@alignCast(ctx));
        const channels = self.shape.channels();
        const blocks = (channels + conv_block - 1) / conv_block;
        for (first..last) |u| {
            const run = self.runs[u / blocks];
            const from = (u % blocks) * conv_block;
            self.block(run, from, @min(from + conv_block, channels));
        }
    }

    /// The input of token `j` of the run for the channel range, with `j` below zero reading the
    /// history.
    fn sample(self: *const Convolve, run: gdp.Run, history: []const f32, j: isize, c: usize) f32 {
        const kernel_len: isize = @intCast(self.shape.delta.conv_kernel);
        if (j < 0) return history[@as(usize, @intCast(kernel_len - 1 + j)) * self.shape.channels() + c];
        return self.qkv[run.first + @as(usize, @intCast(j))][c];
    }

    fn block(self: *const Convolve, run: gdp.Run, from: usize, to: usize) void {
        const state = self.states[run.first];
        const channels = self.shape.channels();
        const k: usize = self.shape.delta.conv_kernel;
        const m = run.last - run.first;
        const history = state.conv;
        if (self.spares) |spares| {
            const spare = spares[run.first];
            for (0..k - 1) |r| @memcpy(spare.conv[r * channels + from ..][0 .. to - from], history[r * channels + from ..][0 .. to - from]);
            for (0..m) |i| @memcpy(spare.inputs[i * channels + from ..][0 .. to - from], self.qkv[run.first + i][from..to]);
        }
        var c = from;
        if (k == 4) while (c + lanes <= to) : (c += lanes) {
            const all: @Vector(4 * lanes, f32) = self.taps[c * 4 ..][0 .. 4 * lanes].*;
            var tap: [4]Vec = undefined;
            inline for (0..4) |j| tap[j] = @shuffle(f32, all, undefined, blk: {
                var mask: [lanes]i32 = undefined;
                for (&mask, 0..) |*e, l| e.* = 4 * l + j;
                break :blk mask;
            });
            var win: [4]Vec = undefined;
            win[0] = @splat(0);
            inline for (0..3) |j| win[j + 1] = history[j * channels + c ..][0..lanes].*;
            for (0..m) |i| {
                win[0] = win[1];
                win[1] = win[2];
                win[2] = win[3];
                win[3] = self.qkv[run.first + i][c..][0..lanes].*;
                var sum: Vec = @splat(0);
                inline for (0..4) |j| sum += win[j] * tap[j];
                self.out[run.first + i][c..][0..lanes].* = vector.silu(sum);
            }
            inline for (0..3) |j| history[j * channels + c ..][0..lanes].* = win[j + 1];
        };
        while (c < to) : (c += 1) {
            const t = self.taps[c * k ..][0..k];
            for (0..m) |i| {
                var sum: f32 = 0;
                for (0..k) |j| {
                    const at: isize = @as(isize, @intCast(i)) - @as(isize, @intCast(k - 1)) + @as(isize, @intCast(j));
                    sum += self.sample(run, history, at, c) * t[j];
                }
                self.out[run.first + i][c] = kernel.silu(sum);
            }
            // The new history is the last `k - 1` samples. Ascending order reads old values first.
            for (0..k - 1) |r| {
                const at: isize = @as(isize, @intCast(m)) - @as(isize, @intCast(k - 1)) + @as(isize, @intCast(r));
                history[r * channels + c] = self.sample(run, history, at, c);
            }
        }
    }
};

/// One value head of one run. The tokens of a run go in order, so the heads of a run beside each
/// other and the runs beside each other are the units.
///
/// The matrix that a token reads is `S` times the decays so far, plus the outer products of the
/// earlier updates, each times the decays after it. One sweep over `S` gives `S k` and `S q` for
/// all tokens of the run. The dot products of the keys and the queries give the rest. A token is
/// a new pending update, and `S` changes only when the list is full.
const Heads = struct {
    shape: Shape,
    w: loader.DeltaWeights,
    states: []const *State,
    runs: []const gdp.Run,
    conv_out: []const []const f32,
    z: []const []const f32,
    a: []const []const f32,
    b: []const []const f32,
    gated: []const []f32,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Heads = @ptrCast(@alignCast(ctx));
        const heads: usize = self.shape.delta.n_v_heads;
        for (first..last) |u| self.head(self.runs[u / heads], u % heads);
    }

    fn head(self: *const Heads, run: gdp.Run, h: usize) void {
        const d = self.shape.delta;
        const kd: usize = d.k_dim;
        const vd: usize = d.v_dim;
        const q_width = d.qWidth();
        const g = h / (d.n_v_heads / d.n_qk_heads);
        const state = self.states[run.first];
        const n = run.last - run.first;
        const write_all = needsFlush(state, n);
        const kept = if (write_all) 0 else state.pending;
        const decay_base = -@exp(self.w.a_log[h]);

        var queries: [max_rows][max_head]f32 = undefined;
        var keys: [max_rows][max_head]f32 = undefined;
        var slots: [max_head * 2 * max_rows]f32 = undefined;
        var dots: [2 * max_rows][max_head]f32 = undefined;
        var betas: [max_rows]f32 = undefined;
        var decays: [max_pending]f32 = undefined;
        var total: [max_pending]f32 = undefined;
        for (0..n) |i| {
            const t = run.first + i;
            const row = self.conv_out[t];
            l2(queries[i][0..kd], row[g * kd ..][0..kd], 1.0 / @sqrt(@as(f32, @floatFromInt(kd))));
            l2(keys[i][0..kd], row[q_width + g * kd ..][0..kd], 1.0);
            betas[i] = kernel.sigmoid(self.b[t][h]);
            decays[kept + i] = @exp(decay_base * softplus(self.a[t][h] + self.w.dt_bias[h]));
        }
        const old = state.view(h);
        @memcpy(decays[0..kept], old.decay[0..kept]);

        // The only pass over the matrix.
        for (0..n) |i| for (0..kd) |k| {
            slots[k * 2 * n + i] = keys[i][k];
            slots[k * 2 * n + n + i] = queries[i][k];
        };
        const matrix = state.s[h * vd * kd ..][0 .. vd * kd];
        pass(matrix, kd, vd, slots[0 .. kd * 2 * n], 2 * n, if (write_all) old else null, &dots);

        const store_decay = state.decay[h * max_pending ..][0..max_pending];
        const store_keys = state.keys[h * max_pending * kd ..][0 .. max_pending * kd];
        const store_deltas = state.deltas[h * max_pending * vd ..][0 .. max_pending * vd];
        for (0..n) |i| {
            store_decay[kept + i] = decays[kept + i];
            @memcpy(store_keys[(kept + i) * kd ..][0..kd], keys[i][0..kd]);
        }
        total[0] = decays[0];
        for (1..kept + n) |e| total[e] = total[e - 1] * decays[e];

        var mem: [max_head]f32 = undefined;
        var core: [max_head]f32 = undefined;
        for (0..n) |i| {
            const e = kept + i;
            const row = self.conv_out[run.first + i];
            const value = row[2 * q_width + h * vd ..][0..vd];
            const delta = store_deltas[e * vd ..][0..vd];

            for (mem[0..vd], dots[i][0..vd]) |*m, f| m.* = total[e] * f;
            var weight: f32 = decays[e];
            var j = e;
            while (j > 0) {
                j -= 1;
                const key_j = store_keys[j * kd ..][0..kd];
                kernel.axpy(mem[0..vd], store_deltas[j * vd ..][0..vd], weight * kernel.dot(key_j, keys[i][0..kd]));
                weight *= decays[j];
            }
            for (delta, value, mem[0..vd]) |*x, v, m| x.* = (v - m) * betas[i];

            for (core[0..vd], dots[n + i][0..vd]) |*o, f| o.* = total[e] * f;
            weight = 1;
            j = e + 1;
            while (j > 0) {
                j -= 1;
                const key_j = store_keys[j * kd ..][0..kd];
                kernel.axpy(core[0..vd], store_deltas[j * vd ..][0..vd], weight * kernel.dot(key_j, queries[i][0..kd]));
                weight *= decays[j];
            }

            const gate = self.z[run.first + i][h * vd ..][0..vd];
            const out = self.gated[run.first + i][h * vd ..][0..vd];
            const inv = 1.0 / @sqrt(kernel.sumSquares(core[0..vd]) / @as(f32, @floatFromInt(vd)) + self.shape.eps);
            var r: usize = 0;
            while (r + lanes <= vd) : (r += lanes) {
                const o: Vec = core[r..][0..lanes].*;
                const wv: Vec = self.w.norm[r..][0..lanes].*;
                out[r..][0..lanes].* = o * @as(Vec, @splat(inv)) * wv * kernel.sigmoidVec(gate[r..][0..lanes].*);
            }
            while (r < vd) : (r += 1) out[r] = core[r] * inv * self.w.norm[r] * kernel.sigmoid(gate[r]);
        }
    }
};

/// A run of `n` tokens does not fit beside the pending updates of the state.
fn needsFlush(state: *const State, n: usize) bool {
    return state.pending + n > max_pending;
}

/// Columns of `v` that one tile of the matrix holds. A tile is `k_dim` rows of this width one
/// after the other, so a sweep over it reads one block of memory.
fn tileWidth(vd: usize) usize {
    if (vd % (2 * lanes) == 0) return 2 * lanes;
    if (vd % lanes == 0) return lanes;
    return vd;
}

/// `s[k][v] = s[k][v] * decay + key[k] * delta[v]` for each update. Each caller has a copy of its own,
/// so that `settleWith` does not change the code of `Heads.range`.
fn applyGeneric(comptime _: enum { settle, pass }, s: []f32, kd: usize, vd: usize, p: Pending) void {
    const t = tileWidth(vd);
    for (0..p.count) |e| {
        const c: Vec = @splat(p.decay[e]);
        var c0: usize = 0;
        while (c0 < vd) : (c0 += t) {
            const tile = s[c0 / t * kd * t ..][0 .. kd * t];
            const d = p.deltas[e * vd + c0 ..][0..t];
            for (0..kd) |k| {
                const row = tile[k * t ..][0..t];
                const kv: Vec = @splat(p.keys[e * kd + k]);
                var i: usize = 0;
                while (i + lanes <= t) : (i += lanes) {
                    row[i..][0..lanes].* = @mulAdd(Vec, kv, d[i..][0..lanes].*, @as(Vec, row[i..][0..lanes].*) * c);
                }
                while (i < t) : (i += 1) row[i] = row[i] * p.decay[e] + p.keys[e * kd + k] * d[i];
            }
        }
    }
}

/// Vectors that the sweep holds as sums.
const sum_vecs = if (lanes == 16) 16 else 8;

/// `dots[slot][v] = sum over k of s[k][v] * slots[k][slot]`. With `pending`, the updates go into
/// `s` on the way, so `s` is read and written once.
fn pass(s: []f32, kd: usize, vd: usize, slots: []const f32, count: usize, pending: ?Pending, dots: [][max_head]f32) void {
    switch (tileWidth(vd)) {
        2 * lanes => sweepAll(2, s, kd, vd, slots, count, pending, dots),
        lanes => sweepAll(1, s, kd, vd, slots, count, pending, dots),
        else => {
            if (pending) |p| applyGeneric(.pass, s, kd, vd, p);
            for (0..count) |slot| for (0..vd) |v| {
                var sum: f32 = 0;
                for (0..kd) |k| sum += s[k * vd + v] * slots[k * count + slot];
                dots[slot][v] = sum;
            };
        },
    }
}

/// The tiles one by one. Each is read from memory once, and the slots come in groups so that the
/// sums stay in registers.
fn sweepAll(comptime nv: usize, s: []f32, kd: usize, vd: usize, slots: []const f32, count: usize, pending: ?Pending, dots: [][max_head]f32) void {
    const group = sum_vecs / nv;
    var c0: usize = 0;
    while (c0 < vd) : (c0 += nv * lanes) {
        const tile = s[c0 / (nv * lanes) * kd * nv * lanes ..][0 .. kd * nv * lanes];
        var first: usize = 0;
        while (first < count) {
            const left = count - first;
            const p = if (first == 0) pending else null;
            if (left >= group) {
                sweep(nv, group, tile, kd, vd, c0, slots, count, first, p, dots);
                first += group;
            } else {
                inline for (1..group) |g| if (left == g) sweep(nv, g, tile, kd, vd, c0, slots, count, first, p, dots);
                first += left;
            }
        }
    }
}

fn sweep(comptime nv: usize, comptime g: usize, tile: []f32, kd: usize, vd: usize, c0: usize, slots: []const f32, count: usize, first: usize, pending: ?Pending, dots: [][max_head]f32) void {
    const zero: Vec = @splat(0);
    var sums: [g][nv]Vec = @splat(@splat(zero));
    for (0..kd) |k| {
        var seg: [nv]Vec = undefined;
        inline for (0..nv) |j| seg[j] = tile[k * nv * lanes + j * lanes ..][0..lanes].*;
        if (pending) |p| {
            for (0..p.count) |e| {
                const c: Vec = @splat(p.decay[e]);
                const kv: Vec = @splat(p.keys[e * kd + k]);
                inline for (0..nv) |j| seg[j] = @mulAdd(Vec, kv, p.deltas[e * vd + c0 + j * lanes ..][0..lanes].*, seg[j] * c);
            }
            inline for (0..nv) |j| tile[k * nv * lanes + j * lanes ..][0..lanes].* = seg[j];
        }
        inline for (0..g) |i| {
            const b: Vec = @splat(slots[k * count + first + i]);
            inline for (0..nv) |j| sums[i][j] = @mulAdd(Vec, seg[j], b, sums[i][j]);
        }
    }
    inline for (0..g) |i| inline for (0..nv) |j| {
        dots[first + i][c0 + j * lanes ..][0..lanes].* = sums[i][j];
    };
}

/// `out = x * scale / sqrt(sum(x^2) + eps)`.
fn l2(out: []f32, x: []const f32, scale: f32) void {
    const inv = scale / @sqrt(kernel.sumSquares(x) + l2_eps);
    const s: Vec = @splat(inv);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) out[i..][0..lanes].* = @as(Vec, x[i..][0..lanes].*) * s;
    while (i < x.len) : (i += 1) out[i] = x[i] * inv;
}

fn softplus(x: f32) f32 {
    return if (x <= 20.0) std.math.log1p(@exp(x)) else x;
}

/// The four input projections of the rows `xs`, up to `batch.project` of them in one call. Each
/// row depends on its own input only.
pub fn projectIn(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.DeltaWeights,
    xs: []const []const f32,
) Error!void {
    const n = xs.len;
    if (n == 0 or n > batch.project) return error.Malformed;
    for (xs) |x| if (x.len != batch.shape.hidden) return error.Malformed;
    const projections = [_]struct { tensor: augur_weights.Tensor, rows: [][]f32 }{
        .{ .tensor = w.in_proj_qkv, .rows = batch.qkv },
        .{ .tensor = w.in_proj_z, .rows = batch.z },
        .{ .tensor = w.in_proj_a, .rows = batch.a },
        .{ .tensor = w.in_proj_b, .rows = batch.b },
    };
    var items: [4]gemv.BatchProjection = undefined;
    for (&items, projections, &batch.outs) |*item, p, *column| {
        for (column[0..n], p.rows[0..n]) |*view, row| view.* = row;
        item.* = .{ .outs = column[0..n], .tensor = p.tensor, .xs = xs };
    }
    try gemv.projectBatchMany(exec, &items, scratch);
}

/// The part between the projections, for the rows `at` and on of the projections that `projectIn`
/// made. Calls follow each other in the order of the rows, because each keeps the state of its chat.
fn coreAt(
    exec: *const Context,
    states: []const *State,
    spares: ?[]const *Spare,
    batch: *Batch,
    w: loader.DeltaWeights,
    at: usize,
) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or at + n > batch.project) return error.Malformed;
    if (spares) |s| if (s.len != n) return error.Malformed;
    const shape = batch.shape;
    for (states) |s| if (!std.meta.eql(s.shape, shape)) return error.Malformed;

    var held: [max_rows]gdp.Run = undefined;
    const runs = gdp.runsOf(states, &held);
    if (spares) |s| for (runs) |r| {
        if (r.last - r.first > s[r.first].inputs.len / shape.channels()) return error.Malformed;
    };
    if (spares) |s| for (runs) |r| {
        const spare = s[r.first];
        spare.tokens = r.last - r.first;
        spare.base = if (needsFlush(states[r.first], spare.tokens)) 0 else states[r.first].pending;
    };

    var qkv: [max_rows][]const f32 = undefined;
    var conv_out: [max_rows][]const f32 = undefined;
    var z: [max_rows][]const f32 = undefined;
    var a: [max_rows][]const f32 = undefined;
    var b: [max_rows][]const f32 = undefined;
    for (0..n) |t| {
        qkv[t] = batch.qkv[at + t];
        conv_out[t] = batch.conv_out[t];
        z[t] = batch.z[at + t];
        a[t] = batch.a[at + t];
        b[t] = batch.b[at + t];
    }
    var conv: Convolve = .{ .shape = shape, .taps = w.conv, .states = states, .runs = runs, .spares = spares, .qkv = qkv[0..n], .out = batch.conv_out[0..n] };
    const blocks = (shape.channels() + conv_block - 1) / conv_block;
    exec.run(runs.len * blocks, runs.len * blocks, &conv, Convolve.range);

    var heads: Heads = .{ .shape = shape, .w = w, .states = states, .runs = runs, .conv_out = conv_out[0..n], .z = z[0..n], .a = a[0..n], .b = b[0..n], .gated = batch.gated[at..][0..n] };
    const units = runs.len * shape.delta.n_v_heads;
    exec.run(units, units, &heads, Heads.range);
    for (runs) |r| {
        const state = states[r.first];
        state.pending = (if (needsFlush(state, r.last - r.first)) 0 else state.pending) + r.last - r.first;
    }
}

/// The part of `stepRows` between the projections, for the rows `at` and on of the projections that
/// `projectIn` made.
pub fn stepCore(
    exec: *const Context,
    states: []const *State,
    batch: *Batch,
    w: loader.DeltaWeights,
    at: usize,
) Error!void {
    return coreAt(exec, states, null, batch, w, at);
}

/// The output projection of the rows `outs`, which `core` filled in the same order.
pub fn projectOut(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: loader.DeltaWeights,
    outs: []const []f32,
) Error!void {
    const n = outs.len;
    if (n == 0 or n > batch.project) return error.Malformed;
    for (outs) |o| if (o.len != batch.shape.hidden) return error.Malformed;
    for (batch.ins[0..n], batch.gated[0..n]) |*view, row| view.* = row;
    try gemv.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.out_proj, .xs = batch.ins[0..n] }}, scratch);
}

fn process(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    states: []const *State,
    spares: ?[]const *Spare,
    batch: *Batch,
    w: loader.DeltaWeights,
    xs: []const []const f32,
    outs: []const []f32,
) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or xs.len != n or outs.len != n) return error.Malformed;
    try projectIn(exec, scratch, batch, w, xs);
    try coreAt(exec, states, spares, batch, w, 0);
    try projectOut(exec, scratch, batch, w, outs);
}

/// One token in each row. Rows with the same state are tokens of one chat in order, and rows of
/// different chats do not see each other. Two calls of `projectBatchMany`: the four inputs, and
/// the output projection. `xs[t]` is the block input and `outs[t]` receives the block output.
pub fn stepRows(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    states: []const *State,
    batch: *Batch,
    w: loader.DeltaWeights,
    xs: []const []const f32,
    outs: []const []f32,
) Error!void {
    return process(exec, scratch, states, null, batch, w, xs, outs);
}

/// `stepRows` that can give back tokens. `spares[t]` belongs to the state of row `t`. Each run
/// of a state may have as many tokens as the spare has rows. `keep` then cuts the run short.
pub fn verifyRows(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    states: []const *State,
    spares: []const *Spare,
    batch: *Batch,
    w: loader.DeltaWeights,
    xs: []const []const f32,
    outs: []const []f32,
) Error!void {
    return process(exec, scratch, states, spares, batch, w, xs, outs);
}

/// Makes the state the one after the first `k` tokens of the last `verifyRows` for this state,
/// where `k` is at least one.
pub fn keep(state: *State, spare: *Spare, k: usize) void {
    const n = spare.tokens;
    std.debug.assert(k >= 1 and k <= n);
    state.pending = spare.base + k;
    if (k == n) return;
    const channels = state.shape.channels();
    const rows = state.shape.delta.conv_kernel - 1;
    for (0..rows) |r| {
        const at = k + r;
        const dst = state.conv[r * channels ..][0..channels];
        if (at < rows) {
            @memcpy(dst, spare.conv[at * channels ..][0..channels]);
        } else {
            @memcpy(dst, spare.inputs[(at - rows) * channels ..][0..channels]);
        }
    }
}
