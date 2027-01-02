//! The DeepSeek V4.1 Flash decoder. Each layer attends to the last tokens in a sliding window and
//! to entries picked from a compressed history, which groups of layers share.
//!
//! This file has the chat memory of the model. `Pass` runs the layers.

const std = @import("std");
const config_mod = @import("DeepseekConfig.zig");
const loader = @import("deepseek_loader.zig");
const pass_mod = @import("deepseek_pass.zig");
const DeepseekConfig = config_mod.DeepseekConfig;
const Engram = DeepseekConfig.Engram;

pub const Error = loader.Error || error{ComputeFailed};
pub const Pass = pass_mod.Pass;
pub const Timing = pass_mod.Timing;

/// The entries that one source layer has written.
pub const History = struct {
    ratio: usize,
    entries: []f32,
    keys: []f32,
    /// The tokens of the group that is not complete yet, `[ratio][dim]`.
    held: []f32,
    held_scores: []f32,

    /// Makes entry `n` of the held tokens. `scored` says that they have scores.
    pub fn join(self: *History, n: usize, dim: usize, scored: bool) void {
        const entry = self.entries[n * dim ..][0..dim];
        if (!scored) return @memcpy(entry, self.held[0..dim]);
        for (entry, 0..) |*out, d| {
            var top = -std.math.inf(f32);
            for (0..self.ratio) |t| top = @max(top, self.held_scores[t * dim + d]);
            var sum: f32 = 0;
            var value: f32 = 0;
            for (0..self.ratio) |t| {
                const p = @exp(self.held_scores[t * dim + d] - top);
                sum += p;
                value += p * self.held[t * dim + d];
            }
            out.* = value / sum;
        }
    }
};

/// The memory of one chat.
pub const State = struct {
    arena: std.heap.ArenaAllocator,
    config: *const DeepseekConfig,
    window: usize,
    /// Tokens fed since the last reset.
    pos: usize,
    logits: []f32,
    /// What the head makes the logits of.
    last: []f32,
    /// The last keys of each layer, `[layer][window][dim]`, as a ring.
    recent: []f32,
    histories: []History,
    /// Shared token ids of the last tokens, the newest first.
    tail: [Engram.reach]u32,

    pub fn alloc(gpa: std.mem.Allocator, config: *const DeepseekConfig, window: usize) Error!State {
        if (window == 0) return error.Malformed;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const dim: usize = config.head_dim;
        const histories = try a.alloc(History, config.kv_sources.len);
        for (histories, config.kv_sources) |*h, layer| {
            const ratio: usize = config.ratios[layer];
            const count = window / ratio;
            h.* = .{
                .ratio = ratio,
                .entries = try a.alloc(f32, count * dim),
                .keys = try a.alloc(f32, count * config.index_dim),
                .held = try a.alloc(f32, ratio * dim),
                .held_scores = try a.alloc(f32, ratio * dim),
            };
        }
        var state: State = .{
            .config = config,
            .window = window,
            .pos = 0,
            .logits = try a.alloc(f32, config.vocab),
            .last = try a.alloc(f32, config.hidden),
            .recent = try a.alloc(f32, config.layers * config.window * dim),
            .histories = histories,
            .tail = undefined,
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
        self.tail = @splat(self.config.engram.token_map[self.config.engram.pad]);
    }

    /// The keys of the last tokens in one layer, `[window][dim]`.
    pub fn ring(self: *const State, layer: usize) []f32 {
        const size = @as(usize, self.config.window) * self.config.head_dim;
        return self.recent[layer * size ..][0..size];
    }

    /// Makes this state equal to `src`, which must come from the same model and have at most as
    /// much room.
    pub fn copyFrom(self: *State, src: *const State) void {
        self.pos = src.pos;
        self.tail = src.tail;
        @memcpy(self.logits, src.logits);
        @memcpy(self.last, src.last);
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
    /// The logits with their input, the ring and the open groups, one after the other.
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
            if (self.index == 1) return self.state.last;
            if (self.index == 2) return self.state.recent;
            const at = self.index - 3;
            if (at / 2 >= self.state.histories.len) return null;
            const history = &self.state.histories[at / 2];
            return if (at % 2 == 0) history.held else history.held_scores;
        }
    };
};

/// The rotations of one position.
pub const Turns = struct {
    pub const Turn = struct { cos: f32, sin: f32 };

    /// Most rotations of a vector.
    pub const max_half = DeepseekConfig.max_head_dim / 2;

    /// The angle that each position adds. A layer without entries uses `window` and the others
    /// `compressed`.
    pub const Rates = struct {
        window: []f64,
        compressed: []f64,

        pub fn alloc(a: std.mem.Allocator, config: *const DeepseekConfig) error{OutOfMemory}!Rates {
            const rope = config.rope;
            const half = rope.dim / 2;
            const self: Rates = .{ .window = try a.alloc(f64, half), .compressed = try a.alloc(f64, half) };
            const dim: f64 = @floatFromInt(rope.dim);
            const bounds: [2]f64 = .{
                @max(@floor(turnsAt(rope, rope.beta_fast)), 0),
                @min(@ceil(turnsAt(rope, rope.beta_slow)), dim - 1),
            };
            for (self.window, self.compressed, 0..) |*w, *c, i| {
                const at: f64 = @floatFromInt(i);
                w.* = std.math.pow(f64, rope.window_base, -2 * at / dim);
                // Slow rotations are stretched for a context longer than that of the training.
                const keep = 1 - std.math.clamp((at - bounds[0]) / @max(bounds[1] - bounds[0], 1e-3), 0, 1);
                const rate = std.math.pow(f64, rope.compressed_base, -2 * at / dim);
                c.* = rate / rope.factor * (1 - keep) + rate * keep;
            }
            return self;
        }
    };

    /// The place in the vector whose rate makes `count` turns over the training context.
    fn turnsAt(rope: DeepseekConfig.Rope, count: f64) f64 {
        const context: f64 = @floatFromInt(rope.original_context);
        const dim: f64 = @floatFromInt(rope.dim);
        return dim * @log(context / (count * 2 * std.math.pi)) / (2 * @log(@as(f64, rope.compressed_base)));
    }

    pub fn set(out: []Turn, rates: []const f64, pos: usize) void {
        for (out, rates) |*t, rate| {
            const angle = rate * @as(f64, @floatFromInt(pos));
            t.* = .{ .cos = @floatCast(@cos(angle)), .sin = @floatCast(@sin(angle)) };
        }
    }

    /// Rotates the end of each vector of `x`. `back` turns the other way.
    pub fn apply(turns: []const Turn, x: []f32, width: usize, back: bool) void {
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

/// Feeds one token and returns the logits of the next one. The slice stays valid until the next
/// call for this state.
pub fn forward(pass: *Pass, state: *State, model: *const loader.Model, token: u32) Error![]const f32 {
    try pass.step(&.{state}, model, &.{token});
    return state.logits;
}

/// Feeds the tokens in order and returns the logits after the last one.
pub fn prefill(pass: *Pass, state: *State, model: *const loader.Model, tokens: []const u32) Error![]const f32 {
    if (tokens.len == 0) return error.Malformed;
    try pass.advance(state, model, tokens);
    try pass.finish(&.{state}, model);
    return state.logits;
}

/// Keeps the blocks with the best entries, and always the newest block. `best` and `ranked` are
/// scratch.
pub fn allowBlocks(config: *const DeepseekConfig, allowed: []bool, best: []f32, ranked: []Ranked, scores: []const f32) void {
    const width: usize = config.candidate_width;
    const blocks = (scores.len + width - 1) / width;
    const tops = best[0..blocks];
    for (tops, 0..) |*b, n| {
        b.* = -std.math.inf(f32);
        for (scores[n * width .. @min(scores.len, (n + 1) * width)]) |v| b.* = @max(b.*, v);
    }
    tops[blocks - 1] = std.math.inf(f32);
    @memset(allowed, false);
    for (rank(ranked[0..@min(blocks, config.candidate_blocks)], tops, null, 1)) |r| allowed[r.id] = true;
}

pub const Ranked = struct { score: f32, id: u32 };

/// Fills `out` with the highest scores of the allowed blocks, in no order.
pub fn rank(out: []Ranked, scores: []const f32, allowed: ?[]const bool, width: usize) []Ranked {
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
