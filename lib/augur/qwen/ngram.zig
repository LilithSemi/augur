//! The n-gram embedding of Qwen3.8-Flash-Next. A hash of the last tokens picks rows of a large
//! table. The rows go through two projections and a gate, and the sum is added to the residual
//! before one layer.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Config = @import("Config.zig");
const NgramWeights = @import("loader.zig").NgramWeights;
const Context = @import("../Context.zig").Context;
const gemv_mod = @import("../gemv.zig");
const kernel = @import("kernel.zig");

pub const Error = augur_weights.Error;

pub const max_heads = Config.max_heads;
pub const max_order = Config.max_order;

/// Hash numbers that the checkpoint also stores. `Spec.init` calculates them from the sizes
/// in the config, and the loader compares them with the tensors.
pub const Spec = struct {
    order: u32,
    n_heads: u32,
    heads_per_order: u32,
    eos_id: u32,
    multipliers: [max_order]u64,
    sizes: [max_heads]u64,
    offsets: [max_heads]u64,
    /// Rows of the whole table, rounded up so that every shard has the same count.
    padded_rows: u64,

    pub fn init(c: Config.Config) Spec {
        const g = c.ngram;
        const half: u64 = @max(1, (std.math.maxInt(i64) / @as(u64, c.vocab)) / 2);
        const seed: u64 = 1234 +% 10007 *% @as(u64, g.table_index);
        var s: Spec = .{
            .order = g.order,
            .n_heads = @intCast(g.heads()),
            .heads_per_order = g.heads_per_order,
            .eos_id = c.eos_id,
            .multipliers = @splat(0),
            .sizes = @splat(0),
            .offsets = @splat(0),
            .padded_rows = 0,
        };
        for (s.multipliers[0..g.order], 0..) |*m, i| {
            m.* = 2 * (splitmix64(seed +% golden *% (i + 1)) % half) + 1;
        }
        // Each table takes the next `heads` primes after the tables before it.
        const skip = @as(u64, g.table_index) * g.heads();
        var prime: u64 = g.vocab_base;
        var total: u64 = 0;
        var n: u64 = 0;
        while (n < skip + g.heads()) : (n += 1) {
            while (!isPrime(prime)) prime += 1;
            if (n >= skip) {
                const head = n - skip;
                s.sizes[head] = prime;
                s.offsets[head] = total;
                total += prime;
            }
            prime += 1;
        }
        s.padded_rows = std.mem.alignForward(u64, total, g.divisible_by);
        return s;
    }

    /// The row numbers for `token` after the tokens in `history`, one for each head.
    pub fn rows(self: Spec, history: History, token: u32) [max_heads]u64 {
        // A token before an end mark is not part of the context.
        const eos = self.eos_id;
        const t1: u64 = history.prev[0];
        const t2: u64 = if (history.prev[0] == eos) eos else history.prev[1];
        const seen = [max_order]u64{ token, t1, t2 };
        var out: [max_heads]u64 = @splat(0);
        var head: usize = 0;
        for (2..self.order + 1) |n| {
            var m: u64 = seen[0] *% self.multipliers[0];
            for (1..n) |q| m ^= seen[q] *% self.multipliers[q];
            for (0..self.heads_per_order) |_| {
                out[head] = m % self.sizes[head] + self.offsets[head];
                head += 1;
            }
        }
        return out;
    }
};

/// The two tokens before the current one, the newest first. A new text starts with two end marks.
pub const History = struct {
    prev: [2]u32,

    pub fn init(eos_id: u32) History {
        return .{ .prev = .{ eos_id, eos_id } };
    }

    pub fn push(self: *History, token: u32) void {
        const newest = self.prev[0];
        self.prev = .{ token, newest };
    }
};

const golden: u64 = 0x9E3779B97F4A7C15;

fn splitmix64(value: u64) u64 {
    var v = value +% golden;
    v = (v ^ (v >> 30)) *% 0xBF58476D1CE4E5B9;
    v = (v ^ (v >> 27)) *% 0x94D049BB133111EB;
    return v ^ (v >> 31);
}

fn isPrime(n: u64) bool {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    var d: u64 = 3;
    while (d * d <= n) : (d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

/// What one chat keeps between tokens: the last two ids and the input of the convolution.
pub const State = struct {
    history: History,
    /// The newest `stateRows` rows of the normed gated value, in a ring.
    ring: []f32,
    /// Slot that holds the oldest row.
    at: usize,
    width: usize,

    pub fn init(gpa: std.mem.Allocator, w: *const NgramWeights) error{OutOfMemory}!State {
        const width: usize = @intCast(w.key_proj.dims[0]);
        const rows = ringRows(w);
        const ring = try gpa.alloc(f32, rows * width);
        @memset(ring, 0);
        return .{ .history = History.init(w.spec.eos_id), .ring = ring, .at = 0, .width = width };
    }

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        gpa.free(self.ring);
        self.* = undefined;
    }

    pub fn reset(self: *State, eos_id: u32) void {
        self.history = History.init(eos_id);
        @memset(self.ring, 0);
        self.at = 0;
    }

    /// Takes the content of `other`, which has the same sizes.
    pub fn copyFrom(self: *State, other: *const State) void {
        self.history = other.history;
        @memcpy(self.ring, other.ring);
        self.at = other.at;
    }

    /// Goes back to the state after `tokens`, the first of the `count` tokens that came since the
    /// copy `before` was made.
    pub fn keep(self: *State, before: *const State, tokens: []const u32, count: usize) void {
        const rows = self.ring.len / self.width;
        std.debug.assert(count <= rows and tokens.len <= count);
        for (tokens.len..count) |i| {
            const slot = (before.at + i) % rows;
            @memcpy(self.ring[slot * self.width ..][0..self.width], before.ring[slot * self.width ..][0..self.width]);
        }
        self.at = (before.at + tokens.len) % rows;
        self.history = before.history;
        for (tokens) |token| self.history.push(token);
    }
};

fn ringRows(w: *const NgramWeights) usize {
    const taps = w.conv.len / @as(usize, @intCast(w.key_proj.dims[0]));
    return (taps - 1) * w.spec.order;
}

/// Room for the rows of one call of `stepRows`.
pub const Scratch = struct {
    width: usize,
    emb: [][]f32,
    emb_views: [][]const f32,
    key: [][]f32,
    value: [][]f32,
    key_normed: [][]f32,
    query: [][]f32,
    gated: [][]f32,
    normed: [][]f32,
    /// The taps of the convolution with the channels next to each other: tap `k` of channel `c`
    /// is at `k * channels + c`.
    conv: []f32,
    /// The ids of the table rows of each row.
    ids: [][max_heads]u64,
    /// The ring slot that each row writes.
    at: []usize,
    gemv: gemv_mod.BatchScratch,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, w: *const NgramWeights, width: usize) Error!Scratch {
        if (width == 0) return error.Malformed;
        const stream_width: usize = @intCast(w.key_proj.dims[0]);
        const hidden: usize = @intCast(w.value_proj.dims[0]);
        const embed: usize = @intCast(w.key_proj.dims[1]);
        var self: Scratch = std.mem.zeroInit(Scratch, .{ .width = width });
        errdefer self.deinit(gpa);
        self.emb = try rows(gpa, width, embed);
        self.key = try rows(gpa, width, stream_width);
        self.value = try rows(gpa, width, hidden);
        self.key_normed = try rows(gpa, width, stream_width);
        self.query = try rows(gpa, width, stream_width);
        self.gated = try rows(gpa, width, stream_width);
        self.normed = try rows(gpa, width, stream_width);
        self.emb_views = try gpa.alloc([]const f32, width);
        for (self.emb_views, self.emb) |*view, row| view.* = row;
        const kernel_len = w.conv.len / stream_width;
        self.conv = try gpa.alloc(f32, w.conv.len);
        for (0..stream_width) |c| {
            for (0..kernel_len) |tap| self.conv[tap * stream_width + c] = w.conv[c * kernel_len + tap];
        }
        self.ids = try gpa.alloc([max_heads]u64, width);
        self.at = try gpa.alloc(usize, width);
        self.gemv = try gemv_mod.BatchScratch.alloc(gpa, exec, width, embed);
        return self;
    }

    pub fn deinit(self: *Scratch, gpa: std.mem.Allocator) void {
        if (self.gemv.quant.len > 0) self.gemv.free(gpa);
        if (self.at.len > 0) gpa.free(self.at);
        if (self.ids.len > 0) gpa.free(self.ids);
        if (self.conv.len > 0) gpa.free(self.conv);
        if (self.emb_views.len > 0) gpa.free(self.emb_views);
        for ([_][][]f32{ self.normed, self.gated, self.query, self.key_normed, self.value, self.key, self.emb }) |list| freeRows(gpa, list);
        self.* = undefined;
    }

    fn rows(gpa: std.mem.Allocator, count: usize, len: usize) error{OutOfMemory}![][]f32 {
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

    fn freeRows(gpa: std.mem.Allocator, list: [][]f32) void {
        if (list.len == 0) return;
        for (list) |row| gpa.free(row);
        gpa.free(list);
    }
};

/// `x * rsqrt(mean(x^2) + eps) * (1 + w)` over the whole of `x`.
fn groupNorm(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    const scale = 1.0 / @sqrt(kernel.sumSquares(x) / @as(f32, @floatFromInt(x.len)) + eps);
    const s: kernel.Vec = @splat(scale);
    const one: kernel.Vec = @splat(1);
    var i: usize = 0;
    while (i + kernel.lanes <= x.len) : (i += kernel.lanes) {
        const xv: kernel.Vec = x[i..][0..kernel.lanes].*;
        const wv: kernel.Vec = w[i..][0..kernel.lanes].*;
        out[i..][0..kernel.lanes].* = xv * s * (one + wv);
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * scale * (1.0 + w[i]);
}

/// Channels that one range of the convolution covers.
const conv_block = 128;

const Work = struct {
    w: *const NgramWeights,
    scratch: *Scratch,
    states: []const *State,
    residuals: []const []f32,
    n: usize,
    hidden: usize,
    streams: usize,
    width: usize,
    kernel_len: usize,
    ring_rows: usize,

    fn readRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Work = @ptrCast(@alignCast(ctx));
        const heads = self.w.spec.n_heads;
        const row_width: usize = @intCast(self.w.row_width);
        for (first..last) |unit| {
            const t = unit / heads;
            const head = unit % heads;
            const emb = self.scratch.emb[t];
            self.w.readRow(self.scratch.ids[t][head], emb[head * row_width ..][0..row_width]);
        }
    }

    /// One stream of one row: norms, gate and the gated value.
    fn gateRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Work = @ptrCast(@alignCast(ctx));
        const s = self.scratch;
        const w = self.w;
        const hidden = self.hidden;
        const inv_root = 1.0 / @sqrt(@as(f32, @floatFromInt(hidden)));
        for (first..last) |unit| {
            const t = unit / self.streams;
            const at = (unit % self.streams) * hidden;
            const key = s.key_normed[t][at..][0..hidden];
            const query = s.query[t][at..][0..hidden];
            const gated = s.gated[t][at..][0..hidden];
            groupNorm(key, s.key[t][at..][0..hidden], w.norm_key[at..][0..hidden], w.eps);
            groupNorm(query, self.residuals[t][at..][0..hidden], w.norm_query[at..][0..hidden], w.eps);
            const g = kernel.dot(key, query) * inv_root;
            const sign: f32 = if (g > 0) 1 else if (g < 0) -1 else 0;
            const gate = kernel.sigmoid(@sqrt(@max(@abs(g), 1e-6)) * sign);
            const gv: kernel.Vec = @splat(gate);
            var i: usize = 0;
            while (i + kernel.lanes <= hidden) : (i += kernel.lanes) {
                const vv: kernel.Vec = s.value[t][i..][0..kernel.lanes].*;
                gated[i..][0..kernel.lanes].* = gv * vv;
            }
            while (i < hidden) : (i += 1) gated[i] = gate * s.value[t][i];
            groupNorm(s.normed[t][at..][0..hidden], gated, w.norm_conv[at..][0..hidden], w.eps);
        }
    }

    /// A block of channels of every row, in the order of the rows. Tap `k` of the kernel reads
    /// the row that came `(kernel - 1 - k) * order` tokens earlier. The row that came `ring_rows`
    /// tokens earlier sits in the slot that the row writes.
    fn convRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Work = @ptrCast(@alignCast(ctx));
        const s = self.scratch;
        const width = self.width;
        const taps = self.kernel_len;
        const order = self.w.spec.order;
        for (first..last) |block| {
            const c0 = block * conv_block;
            const c1 = @min(c0 + conv_block, width);
            for (0..self.n) |t| {
                const state = self.states[t];
                const at = s.at[t];
                const residual = self.residuals[t];
                var c = c0;
                while (c + kernel.lanes <= c1) : (c += kernel.lanes) {
                    var sum: kernel.Vec = @splat(0);
                    for (0..taps - 1) |tap| {
                        const back = (taps - 1 - tap) * order;
                        const slot = (at + self.ring_rows - back) % self.ring_rows;
                        sum = @mulAdd(kernel.Vec, s.conv[tap * width + c ..][0..kernel.lanes].*, state.ring[slot * width + c ..][0..kernel.lanes].*, sum);
                    }
                    const now: kernel.Vec = s.normed[t][c..][0..kernel.lanes].*;
                    sum = @mulAdd(kernel.Vec, s.conv[(taps - 1) * width + c ..][0..kernel.lanes].*, now, sum);
                    const silu = sum * kernel.sigmoidVec(sum);
                    const old: kernel.Vec = residual[c..][0..kernel.lanes].*;
                    const gate: kernel.Vec = s.gated[t][c..][0..kernel.lanes].*;
                    residual[c..][0..kernel.lanes].* = old + gate + silu;
                }
                while (c < c1) : (c += 1) {
                    var sum: f32 = 0;
                    for (0..taps - 1) |tap| {
                        const back = (taps - 1 - tap) * order;
                        const slot = (at + self.ring_rows - back) % self.ring_rows;
                        sum += s.conv[tap * width + c] * state.ring[slot * width + c];
                    }
                    sum += s.conv[(taps - 1) * width + c] * s.normed[t][c];
                    residual[c] += s.gated[t][c] + kernel.silu(sum);
                }
                @memcpy(state.ring[at * width + c0 ..][0 .. c1 - c0], s.normed[t][c0..c1]);
            }
        }
    }
};

/// Adds the n-gram sum to each residual row. Row t holds the token `tokens[t]` of the chat in
/// `states[t]`. The rows of one chat must be next to each other and in the order of the text.
/// The weights are read once for all rows.
pub fn stepRows(
    exec: *const Context,
    w: *const NgramWeights,
    states: []const *State,
    tokens: []const u32,
    residuals: []const []f32,
    scratch: *Scratch,
) Error!void {
    const n = states.len;
    if (n == 0 or n > scratch.width or tokens.len != n or residuals.len != n) return error.Malformed;
    const heads = w.spec.n_heads;
    const row_width: usize = @intCast(w.row_width);
    std.debug.assert(scratch.emb[0].len == row_width * heads);
    for (states, tokens, scratch.ids[0..n]) |state, token, *ids| {
        ids.* = w.spec.rows(state.history, token);
        state.history.push(token);
    }

    const width = scratch.query[0].len;
    const hidden: usize = @intCast(w.value_proj.dims[0]);
    const kernel_len = w.conv.len / width;
    const ring_rows = (kernel_len - 1) * w.spec.order;
    var work: Work = .{
        .w = w,
        .scratch = scratch,
        .states = states,
        .residuals = residuals,
        .n = n,
        .hidden = hidden,
        .streams = width / hidden,
        .width = width,
        .kernel_len = kernel_len,
        .ring_rows = ring_rows,
    };
    exec.run(n * heads, n * heads, &work, Work.readRange);
    try gemv_mod.projectBatchMany(exec, &.{
        .{ .outs = scratch.key[0..n], .tensor = w.key_proj, .xs = scratch.emb_views[0..n] },
        .{ .outs = scratch.value[0..n], .tensor = w.value_proj, .xs = scratch.emb_views[0..n] },
    }, scratch.gemv);

    exec.run(n * work.streams, n * work.streams, &work, Work.gateRange);

    var local: usize = 0;
    for (states, 0..) |state, t| {
        local = if (t > 0 and states[t - 1] == state) local + 1 else 0;
        scratch.at[t] = (state.at + local) % ring_rows;
    }
    const blocks = (width + conv_block - 1) / conv_block;
    exec.run(blocks, blocks, &work, Work.convRange);
    for (states, 0..) |state, t| {
        if (t + 1 == n or states[t + 1] != state) state.at = (scratch.at[t] + 1) % ring_rows;
    }
}
