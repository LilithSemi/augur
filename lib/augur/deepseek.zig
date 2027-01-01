//! The DeepSeek V4.1 Flash decoder. Each layer attends to the last tokens in a sliding window and
//! to entries picked from a compressed history, which groups of layers share.

const std = @import("std");
const augur_weights = @import("augur-weights");
const quant = augur_weights.quant;
const Tensor = augur_weights.Tensor;
const Context = @import("Context.zig").Context;
const config_mod = @import("DeepseekConfig.zig");
const experts = @import("deepseek_experts.zig");
const gemv = @import("gemv.zig");
const loader = @import("deepseek_loader.zig");
const low_bit = @import("host_low_bit.zig");
const mhc = @import("mhc.zig");
const ops = @import("ops.zig");
const profile = @import("profile.zig");
const small_float = @import("small_float.zig");
const DeepseekConfig = config_mod.DeepseekConfig;
const Engram = DeepseekConfig.Engram;

pub const Error = loader.Error || error{ComputeFailed};

const streams = config_mod.streams;

/// Wall clock time of each phase, summed over the tokens fed.
pub const Timing = struct {
    ns: std.EnumArray(Phase, u64) = .initFill(0),
    last: u64 = 0,

    /// `streams` covers what reads and writes the four streams, `project` the matrices of the
    /// attention, `heads` its scores and sums, and `history` the compressed entries.
    pub const Phase = enum { streams, engram, project, history, heads, router, shared, experts, head };
};

/// Ends a phase, which began where the one before it ended.
fn lap(state: *State, phase: Timing.Phase) void {
    const t = state.timing orelse return;
    const now = profile.now();
    t.ns.getPtr(phase).* += now - t.last;
    t.last = now;
}

/// The entries that one source layer has written.
const History = struct {
    ratio: usize,
    entries: []f32,
    keys: []f32,
    /// The tokens of the group that is not complete yet, `[ratio][dim]`.
    held: []f32,
    held_scores: []f32,
};

pub const State = struct {
    arena: std.heap.ArenaAllocator,
    /// What it points at must outlive the state.
    exec: Context,
    config: *const DeepseekConfig,
    window: usize,
    /// Tokens fed since the last reset.
    pos: usize,
    logits: []f32,
    /// Runs the experts when it is set and takes their format.
    kernels: ?*const low_bit.Kernels = null,
    options: gemv.Options = .{ .q6_integer = true },
    /// When set, `forward` adds the time of each phase to it.
    timing: ?*Timing = null,
    /// When set, every layer copies its four streams here, `[layer][4][hidden]`.
    snapshot: ?[]f32 = null,

    residual: []f32,
    rebuilt: []f32,
    /// How the next sublayer reads the streams. Each sublayer makes it for the one after it.
    read: [streams]f32,
    mix: mhc.State,
    mix_shape: mhc.Shape,
    input: []f32,
    normed: []f32,
    output: []f32,
    scratch: []f32,

    /// The last keys of each layer, `[layer][window][dim]`, as a ring.
    recent: []f32,
    histories: []History,
    /// The entries that the last index layer picked, in order.
    picks: []u32,
    picked: usize,
    /// The blocks that later index layers can pick from.
    allowed: []bool,
    block_scores: []f32,
    index_scores: []f32,
    index_query: []f32,
    index_weights: []f32,
    ranked: []Ranked,

    query_low: []f32,
    query: []f32,
    rows: []f32,
    scores: []f32,
    heads: []f32,
    reduced: []f32,

    router: []f32,
    choices: []ops.Choice,
    gate: []f32,
    up: []f32,
    act: []f32,
    part: []f32,

    /// Shared token ids of the last tokens, the newest first.
    tail: [Engram.reach]u32,
    engram_rows: []f32,
    engram_kv: []f32,

    turns: Turns,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, config: *const DeepseekConfig, window: usize) Error!State {
        if (window == 0) return error.Malformed;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const hidden: usize = config.hidden;
        const dim: usize = config.head_dim;
        const heads: usize = config.heads;
        const index_dim: usize = config.index_dim;
        const width: usize = config.moe.width;
        const engram_in = config.engram.columns() * config.engram.dim;

        const histories = try a.alloc(History, config.kv_sources.len);
        var most: usize = 0;
        for (histories, config.kv_sources) |*h, layer| {
            const ratio: usize = config.ratios[layer];
            const count = window / ratio;
            most = @max(most, count);
            h.* = .{
                .ratio = ratio,
                .entries = try a.alloc(f32, count * dim),
                .keys = try a.alloc(f32, count * index_dim),
                .held = try a.alloc(f32, ratio * dim),
                .held_scores = try a.alloc(f32, ratio * dim),
            };
        }
        const rows = config.window + config.index_top;
        const shape: mhc.Shape = .{
            .hidden = config.hidden,
            .streams = streams,
            .rms_eps = config.norm_eps,
            .hc_eps = config.hyper.eps,
            .post_mult = 2,
            .sinkhorn_repeat = config.hyper.repeat,
        };
        const widest = @max(streams * hidden, heads * dim / config.o_groups, @as(usize, config.o_groups) * config.o_rank, engram_in, width);
        var state: State = .{
            .exec = exec.*,
            .config = config,
            .window = window,
            .pos = 0,
            .logits = try a.alloc(f32, config.vocab),
            .residual = try a.alloc(f32, streams * hidden),
            .rebuilt = try a.alloc(f32, streams * hidden),
            .read = undefined,
            .mix = try mhc.State.alloc(a, exec, shape),
            .mix_shape = shape,
            .input = try a.alloc(f32, hidden),
            .normed = try a.alloc(f32, hidden),
            .output = try a.alloc(f32, hidden),
            .scratch = try a.alloc(f32, gemv.scratchLen(exec, widest)),
            .recent = try a.alloc(f32, config.layers * config.window * dim),
            .histories = histories,
            .picks = try a.alloc(u32, config.index_top),
            .picked = 0,
            .allowed = try a.alloc(bool, most / config.candidate_width + 1),
            .block_scores = try a.alloc(f32, most / config.candidate_width + 1),
            .index_scores = try a.alloc(f32, most),
            .index_query = try a.alloc(f32, config.index_heads * index_dim),
            .index_weights = try a.alloc(f32, config.index_heads),
            .ranked = try a.alloc(Ranked, @max(config.index_top, config.candidate_blocks)),
            .query_low = try a.alloc(f32, config.q_rank),
            .query = try a.alloc(f32, heads * dim),
            .rows = try a.alloc(f32, rows * dim),
            .scores = try a.alloc(f32, heads * rows),
            .heads = try a.alloc(f32, heads * dim),
            .reduced = try a.alloc(f32, @as(usize, config.o_groups) * config.o_rank),
            .router = try a.alloc(f32, config.moe.experts),
            .choices = try a.alloc(ops.Choice, config.moe.used),
            .gate = try a.alloc(f32, width),
            .up = try a.alloc(f32, width),
            .act = try a.alloc(f32, width),
            .part = try a.alloc(f32, hidden),
            .tail = undefined,
            .engram_rows = try a.alloc(f32, engram_in),
            .engram_kv = try a.alloc(f32, (streams + 1) * hidden),
            .turns = try .alloc(a, config),
            .arena = undefined,
        };
        state.arena = arena;
        state.reset();
        return state;
    }

    pub fn free(self: *State) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.pos = 0;
        self.picked = 0;
        self.tail = @splat(self.config.engram.token_map[self.config.engram.pad]);
    }

    /// Makes this state equal to `src`, which must come from the same model and have at most as
    /// much room.
    pub fn copyFrom(self: *State, src: *const State) void {
        self.pos = src.pos;
        self.tail = src.tail;
        @memcpy(self.logits, src.logits);
        @memcpy(self.recent, src.recent);
        for (self.histories, src.histories) |*to, *from| {
            const used = src.pos / from.ratio;
            const entries = used * self.config.head_dim;
            const keys = used * self.config.index_dim;
            @memcpy(to.entries[0..entries], from.entries[0..entries]);
            @memcpy(to.keys[0..keys], from.keys[0..keys]);
            @memcpy(to.held, from.held);
            @memcpy(to.held_scores, from.held_scores);
        }
    }
};

/// The parts of a state that a later token overwrites. The entries before it stay as they are.
pub const Mark = struct {
    pos: usize,
    tail: [Engram.reach]u32,
    /// The logits, the ring and the open groups, one after the other.
    values: []f32,

    pub fn alloc(gpa: std.mem.Allocator, state: *State) error{OutOfMemory}!Mark {
        var count: usize = 0;
        var it: Parts = .{ .state = state };
        while (it.next()) |part| count += part.len;
        return .{ .pos = 0, .tail = undefined, .values = try gpa.alloc(f32, count) };
    }

    pub fn free(self: *Mark, gpa: std.mem.Allocator) void {
        gpa.free(self.values);
        self.* = undefined;
    }

    pub fn save(self: *Mark, state: *State) void {
        self.pos = state.pos;
        self.tail = state.tail;
        var at: usize = 0;
        var it: Parts = .{ .state = state };
        while (it.next()) |part| : (at += part.len) @memcpy(self.values[at..][0..part.len], part);
    }

    pub fn restore(self: *const Mark, state: *State) void {
        state.pos = self.pos;
        state.tail = self.tail;
        var at: usize = 0;
        var it: Parts = .{ .state = state };
        while (it.next()) |part| : (at += part.len) @memcpy(part, self.values[at..][0..part.len]);
    }

    const Parts = struct {
        state: *State,
        index: usize = 0,

        fn next(self: *Parts) ?[]f32 {
            defer self.index += 1;
            if (self.index == 0) return self.state.logits;
            if (self.index == 1) return self.state.recent;
            const at = self.index - 2;
            if (at / 2 >= self.state.histories.len) return null;
            const history = &self.state.histories[at / 2];
            return if (at % 2 == 0) history.held else history.held_scores;
        }
    };
};

/// The rotations of one position. A layer without entries uses `window` and the others
/// `compressed`.
const Turns = struct {
    window_rates: []f64,
    compressed_rates: []f64,
    window: []Turn,
    compressed: []Turn,
    /// For the first token of a group.
    group: []Turn,

    const Turn = struct { cos: f32, sin: f32 };

    fn alloc(a: std.mem.Allocator, config: *const DeepseekConfig) error{OutOfMemory}!Turns {
        const rope = config.rope;
        const half = rope.dim / 2;
        const self: Turns = .{
            .window_rates = try a.alloc(f64, half),
            .compressed_rates = try a.alloc(f64, half),
            .window = try a.alloc(Turn, half),
            .compressed = try a.alloc(Turn, half),
            .group = try a.alloc(Turn, half),
        };
        const dim: f64 = @floatFromInt(rope.dim);
        const bounds: [2]f64 = .{
            @max(@floor(turnsAt(rope, rope.beta_fast)), 0),
            @min(@ceil(turnsAt(rope, rope.beta_slow)), dim - 1),
        };
        for (self.window_rates, self.compressed_rates, 0..) |*w, *c, i| {
            const at: f64 = @floatFromInt(i);
            w.* = std.math.pow(f64, rope.window_base, -2 * at / dim);
            // Slow rotations are stretched for a context longer than that of the training.
            const keep = 1 - std.math.clamp((at - bounds[0]) / @max(bounds[1] - bounds[0], 1e-3), 0, 1);
            const rate = std.math.pow(f64, rope.compressed_base, -2 * at / dim);
            c.* = rate / rope.factor * (1 - keep) + rate * keep;
        }
        return self;
    }

    /// The place in the vector whose rate makes `count` turns over the training context.
    fn turnsAt(rope: DeepseekConfig.Rope, count: f64) f64 {
        const context: f64 = @floatFromInt(rope.original_context);
        const dim: f64 = @floatFromInt(rope.dim);
        return dim * @log(context / (count * 2 * std.math.pi)) / (2 * @log(@as(f64, rope.compressed_base)));
    }

    fn set(out: []Turn, rates: []const f64, pos: usize) void {
        for (out, rates) |*t, rate| {
            const angle = rate * @as(f64, @floatFromInt(pos));
            t.* = .{ .cos = @floatCast(@cos(angle)), .sin = @floatCast(@sin(angle)) };
        }
    }

    /// Rotates the end of each vector of `x`. `back` turns the other way.
    fn apply(turns: []const Turn, x: []f32, width: usize, back: bool) void {
        const size = 2 * turns.len;
        var end = width;
        while (end <= x.len) : (end += width) {
            const part = x[end - size .. end];
            for (turns, 0..) |t, i| {
                const sin = if (back) -t.sin else t.sin;
                const re = part[2 * i];
                const im = part[2 * i + 1];
                part[2 * i] = re * t.cos - im * sin;
                part[2 * i + 1] = re * sin + im * t.cos;
            }
        }
    }
};

/// Feeds one token and returns the logits of the next one. The slice stays valid until the next call.
pub fn forward(state: *State, model: *const loader.Model, token: u32) Error![]const f32 {
    const config = state.config;
    if (token >= config.vocab or state.pos >= state.window) return error.Malformed;
    const hidden: usize = config.hidden;
    if (state.timing) |t| t.last = profile.now();

    try embed(state.residual[0..hidden], model.embedding, token);
    for (1..streams) |s| @memcpy(state.residual[s * hidden ..][0..hidden], state.residual[0..hidden]);
    state.read = .{ 1, 0, 0, 0 };
    std.mem.copyBackwards(u32, state.tail[1..], state.tail[0 .. Engram.reach - 1]);
    state.tail[0] = config.engram.token_map[token];
    Turns.set(state.turns.window, state.turns.window_rates, state.pos);
    Turns.set(state.turns.compressed, state.turns.compressed_rates, state.pos);

    for (model.layers, 0..) |*layer, i| {
        if (layer.engram) |*engram| {
            lap(state, .streams);
            try addEngram(state, engram, i);
            lap(state, .engram);
        }
        try sublayer(state, layer, i, .attention);
        try sublayer(state, layer, i, .ffn);
        if (state.snapshot) |snap| @memcpy(snap[i * state.residual.len ..][0..state.residual.len], state.residual);
    }

    collapse(state, state.input);
    ops.rmsNorm(state.normed, state.input, model.norm, config.norm_eps);
    lap(state, .streams);
    try multiply(state, state.logits, model.head, state.normed);
    lap(state, .head);
    state.pos += 1;
    return state.logits;
}

/// Feeds the tokens in order and returns the logits after the last one.
pub fn prefill(state: *State, model: *const loader.Model, tokens: []const u32) Error![]const f32 {
    if (tokens.len == 0) return error.Malformed;
    for (tokens) |token| _ = try forward(state, model, token);
    return state.logits;
}

fn multiply(state: *State, out: []f32, matrix: Tensor, x: []const f32) Error!void {
    return gemv.gemvWith(&state.exec, state.options, out, matrix.data, matrix.quant, @intCast(matrix.dims[0]), @intCast(matrix.dims[1]), x, state.scratch);
}

fn embed(out: []f32, table: Tensor, row: u64) Error!void {
    const size: usize = @intCast(try quant.rowBytes(table.quant, out.len));
    const start = std.math.mul(usize, @intCast(row), size) catch return error.Malformed;
    if (start + size > table.data.len) return error.Malformed;
    try quant.dequantize(table.quant, table.data[start..][0..size], out);
}

fn sublayer(state: *State, layer: *const loader.Layer, i: usize, comptime kind: enum { attention, ffn }) Error!void {
    const weights = if (kind == .attention) layer.attention_mix else layer.ffn_mix;
    const norm = if (kind == .attention) layer.attention_norm else layer.ffn_norm;
    try mhc.pre(&state.exec, &state.mix, state.residual, state.mix_shape, weights);
    collapse(state, state.input);
    @memcpy(&state.read, state.mix.pre_mix_debug);
    ops.rmsNorm(state.normed, state.input, norm, state.config.norm_eps);
    lap(state, .streams);
    switch (kind) {
        .attention => try attend(state, &layer.attention, i),
        .ffn => try feed(state, &layer.moe),
    }
    mhc.postBatch(&state.exec, state.residual, state.rebuilt, state.mix.comb_debug, state.mix.post_mix_debug, state.output, state.mix_shape);
}

fn collapse(state: *State, out: []f32) void {
    if (gemv.layerInput(&state.exec, out, state.residual, &state.read)) return;
    @memset(out, 0);
    for (state.read, 0..) |w, s| {
        for (out, state.residual[s * out.len ..][0..out.len]) |*o, v| o.* += w * v;
    }
}

fn addEngram(state: *State, weights: *const loader.Engram, i: usize) Error!void {
    const e = state.config.engram;
    const hidden: usize = state.config.hidden;
    const slot = std.mem.indexOfScalar(u32, e.layers, @intCast(i)).?;
    const cells = slot * e.columns();
    const factors = e.multipliers[slot * Engram.reach ..][0..Engram.reach];

    var hash = state.tail[0] *% factors[0];
    for (1..Engram.reach) |back| {
        hash ^= state.tail[back] *% factors[back];
        for (0..e.heads) |h| {
            const column = (back - 1) * e.heads + h;
            const row = hash % e.primes[cells + column] + e.offsets[cells + column];
            try embed(state.engram_rows[column * e.dim ..][0..e.dim], weights.table, row);
        }
    }
    try multiply(state, state.engram_kv, weights.kv, state.engram_rows);

    const value = state.engram_kv[streams * hidden ..];
    const root = @sqrt(@as(f32, @floatFromInt(hidden)));
    for (0..streams) |s| {
        const x = state.residual[s * hidden ..][0..hidden];
        const key = state.engram_kv[s * hidden ..][0..hidden];
        var xx: f32 = 0;
        var kk: f32 = 0;
        var xk: f32 = 0;
        for (x, key, weights.gate[s * hidden ..][0..hidden]) |a, k, g| {
            xx += a * a;
            kk += k * k;
            xk += a * g * k;
        }
        const count: f32 = @floatFromInt(hidden);
        const eps = state.config.norm_eps;
        const match = xk / @sqrt(xx / count + eps) / @sqrt(kk / count + eps) / root;
        const open = ops.sigmoid(std.math.copysign(@sqrt(@max(@abs(match), 1e-6)), match));
        for (x, value) |*a, v| a.* += open * v;
    }
}

fn attend(state: *State, w: *const loader.Attention, i: usize) Error!void {
    const config = state.config;
    const exec = &state.exec;
    const x = state.normed;
    const dim: usize = config.head_dim;
    const ratio: usize = config.ratios[i];
    const turns = if (ratio == 0) state.turns.window else state.turns.compressed;

    try multiply(state, state.query_low, w.q_a, x);
    ops.rmsNorm(state.query_low, state.query_low, w.q_norm, config.norm_eps);
    try multiply(state, state.query, w.q_b, state.query_low);
    Turns.apply(turns, state.query, dim, false);

    const ring = state.recent[i * config.window * dim ..][0 .. config.window * dim];
    const own = ring[state.pos % config.window * dim ..][0..dim];
    try multiply(state, own, w.kv, x);
    ops.rmsNorm(own, own, w.kv_norm, config.norm_eps);
    Turns.apply(turns, own, dim, false);
    small_float.roundFp8(own);

    var count = @min(state.pos + 1, config.window);
    @memcpy(state.rows[0 .. count * dim], ring[0 .. count * dim]);
    lap(state, .project);
    if (ratio != 0) {
        const history = &state.histories[sourceOf(config, i)];
        if (w.compressor) |*c| try compress(state, history, c);
        if (w.index) |*index| try pick(state, history, index, i);
        for (state.picks[0..state.picked]) |id| {
            @memcpy(state.rows[count * dim ..][0..dim], history.entries[id * dim ..][0..dim]);
            count += 1;
        }
    }

    lap(state, .history);
    var work: Heads = .{ .state = state, .sinks = w.sinks, .count = count, .dim = dim };
    exec.run(config.heads, exec.workers(), &work, Heads.run);

    Turns.apply(turns, state.heads, dim, true);
    small_float.roundFp8(state.heads);
    lap(state, .heads);
    const wide = state.heads.len / config.o_groups;
    for (w.o_a, 0..) |matrix, g| {
        try multiply(state, state.reduced[g * config.o_rank ..][0..config.o_rank], matrix, state.heads[g * wide ..][0..wide]);
    }
    try multiply(state, state.output, w.o_b, state.reduced);
    lap(state, .project);
}

/// The last source at or before layer `i`.
fn sourceOf(config: *const DeepseekConfig, i: usize) usize {
    var found: usize = 0;
    for (config.kv_sources, 0..) |layer, s| {
        if (layer <= i) found = s;
    }
    return found;
}

const Heads = struct {
    state: *State,
    sinks: []const f32,
    count: usize,
    dim: usize,

    fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *Heads = @ptrCast(@alignCast(ctx));
        const s = self.state;
        const stride = s.scores.len / self.sinks.len;
        const all: [max_rows]bool = @splat(true);
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(self.dim)));
        for (first..last) |h| {
            const scores = s.scores[h * stride ..][0..self.count];
            var at: usize = 0;
            while (at < scores.len) : (at += max_rows) {
                const n = @min(max_rows, scores.len - at);
                gemv.attentionScores(&s.exec, scores[at..][0..n], s.query[h * self.dim ..][0..self.dim], s.rows[at * self.dim ..], all[0..n], scale);
            }
            var top = scores[0];
            for (scores) |v| top = @max(top, v);
            var sum = @exp(self.sinks[h] - top);
            for (scores) |*v| {
                v.* = @exp(v.* - top);
                sum += v.*;
            }
            for (scores) |*v| v.* /= sum;
            gemv.attentionValues(&s.exec, s.heads[h * self.dim ..][0..self.dim], scores, s.rows);
        }
    }

    const max_rows = 256;
};

/// Holds the token until its group is complete, then writes the entry and its index key.
fn compress(state: *State, history: *History, w: *const loader.Compressor) Error!void {
    const config = state.config;
    const dim: usize = config.head_dim;
    const ratio = history.ratio;
    const place = state.pos % ratio;
    try multiply(state, history.held[place * dim ..][0..dim], w.kv, state.normed);
    if (w.gate) |gate| try multiply(state, history.held_scores[place * dim ..][0..dim], gate, state.normed);
    if (place + 1 != ratio) return;

    const n = state.pos / ratio;
    const entry = history.entries[n * dim ..][0..dim];
    if (w.gate == null) {
        @memcpy(entry, history.held[0..dim]);
    } else for (entry, 0..) |*out, d| {
        var top = -std.math.inf(f32);
        for (0..ratio) |t| top = @max(top, history.held_scores[t * dim + d]);
        var sum: f32 = 0;
        var value: f32 = 0;
        for (0..ratio) |t| {
            const p = @exp(history.held_scores[t * dim + d] - top);
            sum += p;
            value += p * history.held[t * dim + d];
        }
        out.* = value / sum;
    }
    ops.rmsNorm(entry, entry, w.norm, config.norm_eps);

    // An entry stands at the first token of its group.
    Turns.set(state.turns.group, state.turns.compressed_rates, n * ratio);
    const key = history.keys[n * config.index_dim ..][0..config.index_dim];
    try multiply(state, key, w.index_key, entry);
    ops.rmsNorm(key, key, w.index_norm, config.norm_eps);
    Turns.apply(state.turns.group, key, key.len, false);
    small_float.roundFp4(key);
    Turns.apply(state.turns.group, entry, dim, false);
    small_float.roundFp4Fine(entry);
}

fn pick(state: *State, history: *const History, w: *const loader.Index, i: usize) Error!void {
    const config = state.config;
    const count = (state.pos + 1) / history.ratio;
    state.picked = 0;
    if (count == 0) return;

    const dim: usize = config.index_dim;
    try multiply(state, state.index_query, w.query, state.query_low);
    Turns.apply(state.turns.compressed, state.index_query, dim, false);
    small_float.roundFp4(state.index_query);
    try multiply(state, state.index_weights, w.weights, state.normed);
    const scale = 1 / @sqrt(@as(f32, @floatFromInt(dim * config.index_heads)));
    for (state.index_weights) |*v| v.* *= scale;

    var work: IndexScores = .{ .state = state, .keys = history.keys, .dim = dim };
    state.exec.run(count, state.exec.workers(), &work, IndexScores.run);
    const scores = state.index_scores[0..count];
    if (i == config.candidate_source) allowBlocks(state, scores);
    const allowed: ?[]const bool = if (i > config.candidate_source) state.allowed else null;

    const top = rank(state.ranked[0..@min(count, config.index_top)], scores, allowed, config.candidate_width);
    for (top, state.picks[0..top.len]) |r, *id| id.* = r.id;
    std.mem.sortUnstable(u32, state.picks[0..top.len], {}, std.sort.asc(u32));
    state.picked = top.len;
}

const IndexScores = struct {
    state: *State,
    keys: []const f32,
    dim: usize,

    const tile = 64;

    fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *IndexScores = @ptrCast(@alignCast(ctx));
        const s = self.state;
        const all: [tile]bool = @splat(true);
        var part: [tile]f32 = undefined;
        var at = first;
        while (at < last) : (at += tile) {
            const n = @min(tile, last - at);
            const out = s.index_scores[at..][0..n];
            @memset(out, 0);
            for (s.index_weights, 0..) |weight, h| {
                gemv.attentionScores(&s.exec, part[0..n], s.index_query[h * self.dim ..][0..self.dim], self.keys[at * self.dim ..], all[0..n], 1);
                for (out, part[0..n]) |*o, v| o.* += @max(v, 0) * weight;
            }
        }
    }
};

/// Keeps the blocks with the best entries, and always the newest block.
fn allowBlocks(state: *State, scores: []const f32) void {
    const width: usize = state.config.candidate_width;
    const blocks = (scores.len + width - 1) / width;
    const best = state.block_scores[0..blocks];
    for (best, 0..) |*b, n| {
        b.* = -std.math.inf(f32);
        for (scores[n * width .. @min(scores.len, (n + 1) * width)]) |v| b.* = @max(b.*, v);
    }
    best[blocks - 1] = std.math.inf(f32);
    @memset(state.allowed, false);
    for (rank(state.ranked[0..@min(blocks, state.config.candidate_blocks)], best, null, 1)) |r| state.allowed[r.id] = true;
}

const Ranked = struct { score: f32, id: u32 };

/// Fills `out` with the highest scores of the allowed blocks, in no order.
fn rank(out: []Ranked, scores: []const f32, allowed: ?[]const bool, width: usize) []Ranked {
    var n: usize = 0;
    for (scores, 0..) |score, id| {
        if (allowed) |a| if (!a[id / width]) continue;
        const new: Ranked = .{ .score = score, .id = @intCast(id) };
        if (n < out.len) {
            out[n] = new;
            n += 1;
            if (n == out.len) {
                var from = n / 2;
                while (from > 0) {
                    from -= 1;
                    sink(out, from);
                }
            }
        } else if (score > out[0].score) {
            out[0] = new;
            sink(out, 0);
        }
    }
    return out[0..n];
}

/// Restores a heap that has its lowest score first.
fn sink(heap: []Ranked, from: usize) void {
    var at = from;
    while (2 * at + 1 < heap.len) {
        var least = 2 * at + 1;
        if (least + 1 < heap.len and heap[least + 1].score < heap[least].score) least += 1;
        if (heap[at].score <= heap[least].score) return;
        std.mem.swap(Ranked, &heap[at], &heap[least]);
        at = least;
    }
}

fn feed(state: *State, w: *const loader.Moe) Error!void {
    const moe = state.config.moe;
    try multiply(state, state.router, w.router, state.normed);
    // The square root of the softplus.
    for (state.router) |*v| v.* = @sqrt(@max(v.*, 0) + std.math.log1p(@exp(-@abs(v.*))));
    const choices = try ops.routeScores(state.choices, state.router, w.bias, .{ .top_k = moe.used, .normalize = true, .scale = moe.scale });

    lap(state, .router);
    try expert(state, &w.shared, 1, state.output);
    lap(state, .shared);
    defer lap(state, .experts);
    if (state.kernels) |kernels| if (experts.supports(w, moe.used)) {
        return experts.run(&state.exec, kernels, w, choices, state.normed, moe.limit, state.output);
    };
    for (choices) |c| {
        try expert(state, &w.experts[c.id], c.weight, state.part);
        for (state.output, state.part) |*o, v| o.* += v;
    }
}

fn expert(state: *State, w: *const loader.Expert, weight: f32, out: []f32) Error!void {
    try multiply(state, state.gate, w.gate, state.normed);
    try multiply(state, state.up, w.up, state.normed);
    ops.swigluClamp(state.act, state.gate, state.up, 1, state.config.moe.limit);
    for (state.act) |*v| v.* *= weight;
    try multiply(state, out, w.down, state.act);
}

test "ranking keeps the highest scores of the allowed blocks" {
    const scores = [_]f32{ 5, 1, 4, 9, 2, 8, 3, 7 };
    var out: [3]Ranked = undefined;
    var sum: u32 = 0;
    for (rank(&out, &scores, null, 2)) |r| sum += @as(u32, 1) << @intCast(r.id);
    try std.testing.expectEqual(1 << 3 | 1 << 5 | 1 << 7, sum);

    sum = 0;
    for (rank(&out, &scores, &.{ true, false, true, false }, 2)) |r| sum += @as(u32, 1) << @intCast(r.id);
    try std.testing.expectEqual(1 << 0 | 1 << 4 | 1 << 5, sum);
    try std.testing.expectEqual(2, rank(&out, &scores, &.{ false, false, false, true }, 2).len);
}
