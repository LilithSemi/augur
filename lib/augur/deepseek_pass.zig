//! One pass of the DeepSeek V4.1 Flash decoder over the tokens of a block. All tokens go
//! through a layer together, so the weights are read once for the block.
//!
//! A token sees the same window, entries and picks as when it comes alone, and every kernel gives
//! the same bits for any block. The result does not depend on how a prompt is cut.

const std = @import("std");
const augur_weights = @import("augur-weights");
const config_mod = @import("DeepseekConfig.zig");
const deepseek = @import("deepseek.zig");
const experts = @import("deepseek_experts.zig");
const four = @import("host_four.zig");
const gemv = @import("gemv.zig");
const loader = @import("deepseek_loader.zig");
const many = @import("many_gemv.zig");
const mhc = @import("mhc.zig");
const ops = @import("ops.zig");
const profile = @import("profile.zig");
const small_float = @import("small_float.zig");
const Context = @import("Context.zig").Context;
const DeepseekConfig = config_mod.DeepseekConfig;
const Engram = DeepseekConfig.Engram;
const Error = deepseek.Error;
const Inputs = many.Inputs;
const Product = many.Product;
const Ranked = deepseek.Ranked;
const State = deepseek.State;
const Turns = deepseek.Turns;
const quant = augur_weights.quant;

const streams = config_mod.streams;

/// Wall clock time of each phase, summed over the passes.
pub const Timing = struct {
    ns: std.EnumArray(Phase, u64) = .initFill(0),
    last: u64 = 0,

    /// `streams` covers what reads and writes the four streams, `project` the matrices of the
    /// attention, `heads` its scores and sums, and `history` the compressed entries.
    pub const Phase = enum { streams, engram, project, history, heads, router, shared, experts, head };
};

/// Keys that the index scores in one task, and the tokens that do it.
const index_tile = 64;
const index_tokens = 16;
/// Keys whose scores one kernel call makes.
const lanes = 16;

/// One token of a pass.
const Seat = struct {
    state: *State,
    pos: usize,
    /// The place in the pass of the first token for the same state.
    first: usize,
    token: u32,
    /// Shared token ids of the last tokens, the newest first.
    tail: [Engram.reach]u32,
    /// How the next sublayer reads the streams. Each sublayer makes it for the one after it.
    read: [streams]f32,
    comb: [streams * streams]f32,
    post: [streams]f32,
    /// Entries that the last index layer picked.
    picked: usize,
};

/// What one worker needs for itself.
const Room = struct {
    mix: mhc.State,
    /// `[heads][rows]`
    scores: []f32,
    /// Where each row that a head reads stands.
    rows: [][*]const f32,
    ranked: []Ranked,
    block_scores: []f32,
};

/// Working room for a block. It holds nothing between two passes.
pub const Pass = struct {
    arena: std.heap.ArenaAllocator,
    /// What it points at must outlive the pass.
    exec: Context,
    config: *const DeepseekConfig,
    /// The most tokens in a block.
    width: usize,
    /// The longest state that it takes.
    window: usize,
    kernels: ?*const experts.Kernels = null,
    /// When set, every pass adds the time of each phase to it.
    timing: ?*Timing = null,
    /// When set, every layer copies the four streams of the last token here,
    /// `[layer][4][hidden]`.
    snapshot: ?[]f32 = null,

    count: usize = 0,
    failed: std.atomic.Value(bool) = .init(false),
    /// Whether the last sublayer still has to add its output to the streams.
    pending: bool = false,
    mix_shape: mhc.Shape,
    rates: Turns.Rates,
    rooms: []Room,
    unpacked: many.Rooms,

    seats: []Seat,
    /// `[token][4][hidden]`
    residual: []f32,
    normed: Inputs,
    output: []f32,
    window_turns: []Turns.Turn,
    compressed_turns: []Turns.Turn,

    query_low: Inputs,
    query: []f32,
    /// The keys that the tokens add to the window of this layer.
    own: []f32,
    heads: Inputs,
    reduced: Inputs,

    held: []f32,
    held_scores: []f32,
    /// `[token][index_top]`
    picks: []u32,
    /// The blocks that later index layers can pick from.
    allowed: []bool,
    index_query: []f32,
    index_weights: []f32,
    index_scores: []f32,

    router: []f32,
    choices: []ops.Choice,
    gate: []f32,
    up: []f32,
    act: Inputs,
    routed: experts.Work,

    engram_rows: Inputs,
    engram_kv: []f32,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, config: *const DeepseekConfig, width: usize, window: usize) Error!Pass {
        if (width == 0 or window == 0) return error.Malformed;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        const hidden: usize = config.hidden;
        const dim: usize = config.head_dim;
        const heads: usize = config.heads;
        const reduced = @as(usize, config.o_groups) * config.o_rank;
        const engram_in = config.engram.columns() * config.engram.dim;
        const inner: usize = config.moe.width;
        const half = config.rope.dim / 2;
        const workers = exec.workers();

        var most: usize = 0;
        for (config.kv_sources) |layer| most = @max(most, window / config.ratios[layer]);
        const blocks = most / config.candidate_width + 1;
        const shape: mhc.Shape = .{
            .hidden = config.hidden,
            .streams = streams,
            .rms_eps = config.norm_eps,
            .hc_eps = config.hyper.eps,
            .post_mult = 2,
            .sinkhorn_repeat = config.hyper.repeat,
        };
        const rooms = try a.alloc(Room, workers);
        const rows = config.window + config.index_top;
        // Only the first room serves a token that has all workers.
        const alone: Context = .{};
        for (rooms, 0..) |*room, i| room.* = .{
            .mix = try mhc.State.alloc(a, if (i == 0) exec else &alone, shape),
            .scores = try a.alloc(f32, heads * rows),
            .rows = try a.alloc([*]const f32, rows),
            .ranked = try a.alloc(Ranked, @max(config.index_top, config.candidate_blocks)),
            .block_scores = try a.alloc(f32, blocks),
        };
        const widest = @max(hidden, config.q_rank, heads * dim / config.o_groups, reduced, engram_in, inner);

        var pass: Pass = .{
            .exec = exec.*,
            .config = config,
            .width = width,
            .window = window,
            .mix_shape = shape,
            .rates = try .alloc(a, config),
            .rooms = rooms,
            .unpacked = try .alloc(a, workers, widest),
            .seats = try a.alloc(Seat, width),
            .residual = try a.alloc(f32, width * streams * hidden),
            .normed = try .alloc(a, width, hidden),
            .output = try a.alloc(f32, width * hidden),
            .window_turns = try a.alloc(Turns.Turn, width * half),
            .compressed_turns = try a.alloc(Turns.Turn, width * half),
            .query_low = try .alloc(a, width, config.q_rank),
            .query = try a.alloc(f32, width * heads * dim),
            .own = try a.alloc(f32, width * dim),
            .heads = try .alloc(a, width, heads * dim),
            .reduced = try .alloc(a, width, reduced),
            .held = try a.alloc(f32, width * dim),
            .held_scores = try a.alloc(f32, width * dim),
            .picks = try a.alloc(u32, width * config.index_top),
            .allowed = try a.alloc(bool, width * blocks),
            .index_query = try a.alloc(f32, width * config.index_heads * config.index_dim),
            .index_weights = try a.alloc(f32, width * config.index_heads),
            .index_scores = try a.alloc(f32, width * most),
            .router = try a.alloc(f32, width * config.moe.experts),
            .choices = try a.alloc(ops.Choice, width * config.moe.used),
            .gate = try a.alloc(f32, width * inner),
            .up = try a.alloc(f32, width * inner),
            .act = try .alloc(a, width, inner),
            .routed = try .alloc(a, workers, config.moe, hidden, width),
            .engram_rows = try .alloc(a, width, engram_in),
            .engram_kv = try a.alloc(f32, width * (streams + 1) * hidden),
            .arena = undefined,
        };
        pass.arena = arena;
        return pass;
    }

    pub fn free(self: *Pass) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Feeds the tokens in order, as many passes as they need. It leaves the logits of the state as
    /// they were, and `finish` makes the new ones.
    pub fn advance(self: *Pass, state: *State, model: *const loader.Model, tokens: []const u32) Error!void {
        if (tokens.len > state.window - state.pos) return error.Malformed;
        for (tokens) |token| if (token >= self.config.vocab) return error.Malformed;
        var at: usize = 0;
        while (at < tokens.len) {
            self.count = @min(self.width, tokens.len - at);
            for (self.seats[0..self.count], tokens[at..][0..self.count], 0..) |*s, token, i| self.sit(s, state, token, i, 0);
            try self.run(model);
            at += self.count;
        }
    }

    /// Feeds one token into each state in one pass and makes their logits.
    pub fn step(self: *Pass, states: []const *State, model: *const loader.Model, tokens: []const u32) Error!void {
        std.debug.assert(states.len == tokens.len and states.len <= self.width);
        for (states, tokens) |state, token| if (token >= self.config.vocab or state.pos >= state.window) return error.Malformed;
        self.count = states.len;
        for (self.seats[0..self.count], states, tokens, 0..) |*s, state, token, i| self.sit(s, state, token, i, i);
        try self.run(model);
        try self.finish(states, model);
    }

    /// Makes the logits after the last token of each state.
    pub fn finish(self: *Pass, states: []const *State, model: *const loader.Model) Error!void {
        std.debug.assert(states.len <= self.width);
        var outs: [many.token_tile][]f32 = undefined;
        if (self.timing) |t| t.last = profile.now();
        var at: usize = 0;
        while (at < states.len) {
            const part = states[at..@min(states.len, at + outs.len)];
            for (part, outs[0..part.len], 0..) |state, *out, t| {
                @memcpy(self.normed.row(t), state.last);
                self.normed.round(&self.exec, t);
                out.* = state.logits;
            }
            try self.multiply(&.{.{ .matrix = model.head, .in = &self.normed, .out = .{ .list = outs[0..part.len] } }}, part.len);
            at += part.len;
        }
        self.lap(.head);
    }

    fn sit(self: *Pass, out: *Seat, state: *State, token: u32, index: usize, first: usize) void {
        std.debug.assert(state.window <= self.window);
        std.mem.copyBackwards(u32, state.tail[1..], state.tail[0 .. Engram.reach - 1]);
        state.tail[0] = self.config.engram.token_map[token];
        out.* = .{
            .state = state,
            .pos = state.pos + index - first,
            .first = first,
            .token = token,
            .tail = state.tail,
            .read = .{ 1, 0, 0, 0 },
            .comb = undefined,
            .post = undefined,
            .picked = 0,
        };
    }

    fn run(self: *Pass, model: *const loader.Model) Error!void {
        if (self.timing) |t| t.last = profile.now();
        self.failed.store(false, .monotonic);
        self.pending = false;
        self.each(model, begin);
        for (model.layers, 0..) |*layer, i| {
            if (layer.engram) |*engram| {
                self.flush();
                self.lap(.streams);
                try self.addEngram(engram, i);
                self.lap(.engram);
            }
            self.prepare(&.{ .mix = layer.attention_mix, .norm = layer.attention_norm });
            try self.attend(&layer.attention, i);
            self.pending = true;
            self.prepare(&.{ .mix = layer.ffn_mix, .norm = layer.ffn_norm });
            try self.feed(&layer.moe);
            self.pending = true;
            if (self.snapshot) |snap| {
                self.flush();
                const size = streams * self.config.hidden;
                @memcpy(snap[i * size ..][0..size], self.streamsOf(self.count - 1));
            }
            if (self.failed.load(.monotonic)) return error.Malformed;
        }
        self.flush();
        for (self.seats[0..self.count], 0..) |*s, t| {
            s.state.pos = s.pos + 1;
            if (t + 1 < self.count and self.seats[t + 1].first == s.first) continue;
            const x = self.normed.row(t);
            self.collapse(x, t);
            ops.rmsNorm(s.state.last, x, model.norm, self.config.norm_eps);
        }
        self.lap(.streams);
    }

    /// Ends a phase, which began where the one before it ended.
    fn lap(self: *Pass, phase: Timing.Phase) void {
        const t = self.timing orelse return;
        const now = profile.now();
        t.ns.getPtr(phase).* += now - t.last;
        t.last = now;
    }

    fn fail(self: *Pass) void {
        self.failed.store(true, .monotonic);
    }

    /// Calls `f` for each of `total` places, spread over the workers. One place runs here, so that
    /// the kernels in it can use all workers.
    fn spread(self: *Pass, total: usize, args: anytype, comptime f: fn (*Pass, @TypeOf(args), usize, *Room) void) void {
        const Work = struct {
            pass: *Pass,
            args: @TypeOf(args),

            fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
                const work: *@This() = @ptrCast(@alignCast(ctx));
                for (first..last) |i| f(work.pass, work.args, i, &work.pass.rooms[slot]);
            }
        };
        if (total == 1) return f(self, args, 0, &self.rooms[0]);
        var work: Work = .{ .pass = self, .args = args };
        self.exec.runChunked(total, self.exec.workers(), 16, &work, Work.run, null);
    }

    /// Calls `f` for each token.
    fn each(self: *Pass, args: anytype, comptime f: fn (*Pass, @TypeOf(args), usize, *Room) void) void {
        self.spread(self.count, args, f);
    }

    fn multiply(self: *Pass, products: []const Product, count: usize) Error!void {
        const kernels = if (self.kernels) |k| &k.four else null;
        return many.multiply(&self.exec, kernels, products, count, &self.unpacked);
    }

    fn streamsOf(self: *const Pass, t: usize) []f32 {
        const size = streams * self.config.hidden;
        return self.residual[t * size ..][0..size];
    }

    fn outputOf(self: *const Pass, t: usize) []f32 {
        return self.output[t * self.config.hidden ..][0..self.config.hidden];
    }

    fn turnsOf(self: *const Pass, compressed: bool, t: usize) []const Turns.Turn {
        const half = self.config.rope.dim / 2;
        return (if (compressed) self.compressed_turns else self.window_turns)[t * half ..][0..half];
    }

    fn begin(self: *Pass, model: *const loader.Model, t: usize, _: *Room) void {
        const s = &self.seats[t];
        const hidden: usize = self.config.hidden;
        const x = self.streamsOf(t);
        embed(x[0..hidden], model.embedding, s.token) catch return self.fail();
        for (1..streams) |i| @memcpy(x[i * hidden ..][0..hidden], x[0..hidden]);
        const half = self.config.rope.dim / 2;
        Turns.set(self.window_turns[t * half ..][0..half], self.rates.window, s.pos);
        Turns.set(self.compressed_turns[t * half ..][0..half], self.rates.compressed, s.pos);
    }

    /// Adds the output of the last sublayer to the streams.
    fn flush(self: *Pass) void {
        if (self.pending) self.each({}, post);
        self.pending = false;
    }

    fn post(self: *Pass, _: void, t: usize, _: *Room) void {
        const s = &self.seats[t];
        // The shape has no need for scratch.
        mhc.postBatch(&self.exec, self.streamsOf(t), &.{}, &s.comb, &s.post, self.outputOf(t), self.mix_shape);
    }

    fn collapse(self: *Pass, out: []f32, t: usize) void {
        const x = self.streamsOf(t);
        const read = &self.seats[t].read;
        if (gemv.layerInput(&self.exec, out, x, read)) return;
        @memset(out, 0);
        for (read, 0..) |w, s| {
            for (out, x[s * out.len ..][0..out.len]) |*o, v| o.* += w * v;
        }
    }

    const Sublayer = struct { mix: mhc.Weights, norm: []const f32 };

    /// Reads the streams into `normed` and finds how the output of this sublayer goes back.
    fn prepare(self: *Pass, sub: *const Sublayer) void {
        const tile = std.math.clamp(self.count / (2 * self.exec.workers()), 1, 8);
        self.spread((self.count + tile - 1) / tile, .{ sub, tile }, prepareTile);
        self.pending = false;
        self.lap(.streams);
    }

    fn prepareTile(self: *Pass, args: struct { *const Sublayer, usize }, index: usize, room: *Room) void {
        const sub, const tile = args;
        const first = index * tile;
        const last = @min(self.count, first + tile);
        if (self.pending) for (first..last) |t| self.post({}, t, room);

        var pairs: [8]mhc.Pair = undefined;
        var xs: [8][]const f32 = undefined;
        for (xs[0 .. last - first], first..) |*x, t| x.* = self.streamsOf(t);
        const sums = (last - first > 1 or self.exec.workers() == 1) and mhc.projectSome(&self.exec, pairs[0 .. last - first], xs[0 .. last - first], self.mix_shape, sub.mix);
        for (first..last) |t| {
            const pair = if (sums) &pairs[t - first] else null;
            mhc.preProjected(&self.exec, &room.mix, self.streamsOf(t), self.mix_shape, sub.mix, pair, 0) catch return self.fail();
            const s = &self.seats[t];
            const x = self.normed.row(t);
            self.collapse(x, t);
            @memcpy(&s.read, room.mix.pre_mix_debug);
            @memcpy(&s.comb, room.mix.comb_debug);
            @memcpy(&s.post, room.mix.post_mix_debug);
            ops.rmsNorm(x, x, sub.norm, self.config.norm_eps);
            self.normed.round(&self.exec, t);
        }
    }

    fn addEngram(self: *Pass, weights: *const loader.Engram, i: usize) Error!void {
        const e = self.config.engram;
        const slot = std.mem.indexOfScalar(u32, e.layers, @intCast(i)).?;
        // The table is read from the disk, so the workers wait for its pages side by side.
        self.spread(self.count * e.columns(), .{ weights, slot }, engramRow);
        self.each({}, struct {
            fn f(pass: *Pass, _: void, t: usize, _: *Room) void {
                pass.engram_rows.round(&pass.exec, t);
            }
        }.f);
        const stride = (streams + 1) * @as(usize, self.config.hidden);
        try self.multiply(&.{.{ .matrix = weights.kv, .in = &self.engram_rows, .out = .{ .rows = .{ .base = self.engram_kv, .stride = stride } } }}, self.count);
        self.each(weights, addEngramTo);
    }

    fn engramRow(self: *Pass, args: struct { *const loader.Engram, usize }, index: usize, _: *Room) void {
        const weights, const slot = args;
        const e = self.config.engram;
        const column = index % e.columns();
        const factors = e.multipliers[slot * Engram.reach ..][0..Engram.reach];
        const tail = &self.seats[index / e.columns()].tail;
        var hash = tail[0] *% factors[0];
        for (1..column / e.heads + 2) |back| hash ^= tail[back] *% factors[back];
        const cell = slot * e.columns() + column;
        const row = self.engram_rows.row(index / e.columns());
        embed(row[column * e.dim ..][0..e.dim], weights.table, hash % e.primes[cell] + e.offsets[cell]) catch self.fail();
    }

    fn addEngramTo(self: *Pass, weights: *const loader.Engram, t: usize, _: *Room) void {
        const hidden: usize = self.config.hidden;
        const kv = self.engram_kv[t * (streams + 1) * hidden ..][0 .. (streams + 1) * hidden];
        const value = kv[streams * hidden ..];
        const count: f32 = @floatFromInt(hidden);
        const eps = self.config.norm_eps;
        for (0..streams) |s| {
            const x = self.streamsOf(t)[s * hidden ..][0..hidden];
            var xx: f32 = 0;
            var kk: f32 = 0;
            var xk: f32 = 0;
            for (x, kv[s * hidden ..][0..hidden], weights.gate[s * hidden ..][0..hidden]) |a, k, g| {
                xx += a * a;
                kk += k * k;
                xk += a * g * k;
            }
            const match = xk / @sqrt(xx / count + eps) / @sqrt(kk / count + eps) / @sqrt(count);
            const open = ops.sigmoid(std.math.copysign(@sqrt(@max(@abs(match), 1e-6)), match));
            for (x, value) |*a, v| a.* += open * v;
        }
    }

    fn attend(self: *Pass, w: *const loader.Attention, i: usize) Error!void {
        const config = self.config;
        const dim: usize = config.head_dim;
        const in = &self.normed;
        var products: [many.max_products]Product = undefined;
        products[0] = .{ .matrix = w.q_a, .in = in, .out = .{ .rows = .{ .base = self.query_low.values, .stride = config.q_rank } } };
        products[1] = .{ .matrix = w.kv, .in = in, .out = .{ .rows = .{ .base = self.own, .stride = dim } } };
        var n: usize = 2;
        if (w.compressor) |*c| {
            products[n] = .{ .matrix = c.kv, .in = in, .out = .{ .rows = .{ .base = self.held, .stride = dim } } };
            n += 1;
            if (c.gate) |gate| {
                products[n] = .{ .matrix = gate, .in = in, .out = .{ .rows = .{ .base = self.held_scores, .stride = dim } } };
                n += 1;
            }
        }
        if (w.index) |*index| {
            products[n] = .{ .matrix = index.weights, .in = in, .out = .{ .rows = .{ .base = self.index_weights, .stride = config.index_heads } } };
            n += 1;
        }
        try self.multiply(products[0..n], self.count);

        const compressed = config.ratios[i] != 0;
        self.each(.{ w, compressed }, struct {
            fn f(pass: *Pass, args: struct { *const loader.Attention, bool }, t: usize, _: *Room) void {
                const eps = pass.config.norm_eps;
                const low = pass.query_low.row(t);
                ops.rmsNorm(low, low, args[0].q_norm, eps);
                pass.query_low.round(&pass.exec, t);
                const size = pass.config.head_dim;
                const own = pass.own[t * size ..][0..size];
                ops.rmsNorm(own, own, args[0].kv_norm, eps);
                Turns.apply(pass.turnsOf(args[1], t), own, size, false);
                small_float.roundFp8(own);
            }
        }.f);

        const all = config.heads * dim;
        products[0] = .{ .matrix = w.q_b, .in = &self.query_low, .out = .{ .rows = .{ .base = self.query, .stride = all } } };
        n = 1;
        if (w.index) |*index| {
            products[1] = .{ .matrix = index.query, .in = &self.query_low, .out = .{ .rows = .{ .base = self.index_query, .stride = config.index_heads * config.index_dim } } };
            n = 2;
        }
        try self.multiply(products[0..n], self.count);
        self.lap(.project);

        const source = sourceOf(config, i);
        if (w.compressor) |*c| try self.compress(source, c);
        if (w.index != null) self.pick(source, i);
        self.lap(.history);

        // Each task finds the rows of a token again, so it takes as many heads as the workers allow.
        const some = std.math.clamp(self.count * config.heads / (2 * self.exec.workers()), 1, config.heads);
        const parts = (config.heads + some - 1) / some;
        self.spread(self.count * parts, Heads{ .sinks = w.sinks, .layer = i, .source = source, .some = some, .parts = parts }, readHeads);
        self.keepWindow(i);
        self.lap(.heads);

        const grouped = self.heads.cut(config.o_groups);
        std.debug.assert(w.o_a.len <= products.len);
        for (w.o_a, 0..) |matrix, g| products[g] = .{
            .matrix = matrix,
            .in = &grouped,
            .first = g,
            .step = config.o_groups,
            .out = .{ .rows = .{ .base = self.reduced.values[g * config.o_rank ..], .stride = self.reduced.cols } },
        };
        try self.multiply(products[0..w.o_a.len], self.count);
        self.each({}, struct {
            fn f(pass: *Pass, _: void, t: usize, _: *Room) void {
                pass.reduced.round(&pass.exec, t);
            }
        }.f);
        try self.multiply(&.{.{ .matrix = w.o_b, .in = &self.reduced, .out = .{ .rows = .{ .base = self.output, .stride = config.hidden } } }}, self.count);
        self.lap(.project);
    }

    const Heads = struct { sinks: []const f32, layer: usize, source: usize, some: usize, parts: usize };

    fn readHeads(self: *Pass, h: Heads, index: usize, room: *Room) void {
        const config = self.config;
        const dim: usize = config.head_dim;
        const t = index / h.parts;
        const first = index % h.parts * h.some;
        const count = @min(h.some, config.heads - first);
        const turns = self.turnsOf(config.ratios[h.layer] != 0, t);
        const queries = self.query[(t * config.heads + first) * dim ..][0 .. count * dim];
        Turns.apply(turns, queries, dim, false);

        const rows = self.rowsOf(t, h.layer, h.source, room.rows);
        const scores = room.scores[0 .. count * rows.len];
        gemv.scoreRows(&self.exec, scores, queries, rows, dim, 1 / @sqrt(@as(f32, @floatFromInt(dim))));
        for (0..count) |n| {
            const part = scores[n * rows.len ..][0..rows.len];
            var top = part[0];
            for (part) |v| top = @max(top, v);
            var sum = @exp(h.sinks[first + n] - top);
            for (part) |*v| {
                v.* = @exp(v.* - top);
                sum += v.*;
            }
            for (part) |*v| v.* /= sum;
        }
        const out = self.heads.row(t)[first * dim ..][0 .. count * dim];
        gemv.sumRows(&self.exec, out, scores, rows, dim);
        Turns.apply(turns, out, dim, true);
        small_float.roundFp8(out);
        self.heads.roundPart(&self.exec, t, first * dim, out);
    }

    /// Lists the rows that token `t` attends to: its window in the order of the ring, then its
    /// picks. A key of this pass stands in `own`, because the ring still has the older one there
    /// that an earlier token of the pass reads.
    fn rowsOf(self: *const Pass, t: usize, layer: usize, source: usize, out: [][*]const f32) [][*]const f32 {
        const s = &self.seats[t];
        const dim: usize = self.config.head_dim;
        const window: usize = self.config.window;
        const ring = s.state.ring(layer);
        const start = s.pos - (t - s.first);
        var count = @min(s.pos + 1, window);
        for (out[0..count], 0..) |*row, place| {
            const back = (s.pos + window - place) % window;
            row.* = if (back <= s.pos - start) self.own[(t - back) * dim ..].ptr else ring[place * dim ..].ptr;
        }
        if (self.config.ratios[layer] != 0) {
            const entries = s.state.histories[source].entries;
            for (self.picks[t * self.config.index_top ..][0..s.picked]) |id| {
                out[count] = entries[id * dim ..].ptr;
                count += 1;
            }
        }
        return out[0..count];
    }

    /// Moves the keys of this pass to the ring of their state.
    fn keepWindow(self: *Pass, layer: usize) void {
        const dim: usize = self.config.head_dim;
        for (self.seats[0..self.count], 0..) |*s, t| {
            @memcpy(s.state.ring(layer)[s.pos % self.config.window * dim ..][0..dim], self.own[t * dim ..][0..dim]);
        }
    }

    /// Holds each token until its group is complete, then writes the entry and its index key.
    fn compress(self: *Pass, source: usize, w: *const loader.Compressor) Error!void {
        const dim: usize = self.config.head_dim;
        for (self.seats[0..self.count], 0..) |*s, t| {
            const history = &s.state.histories[source];
            const ratio = history.ratio;
            const place = s.pos % ratio;
            @memcpy(history.held[place * dim ..][0..dim], self.held[t * dim ..][0..dim]);
            if (w.gate != null) @memcpy(history.held_scores[place * dim ..][0..dim], self.held_scores[t * dim ..][0..dim]);
            if (place + 1 == ratio) history.join(s.pos / ratio, dim, w.gate != null);
        }
        self.each(.{ source, w }, finishEntry);
    }

    fn finishEntry(self: *Pass, args: struct { usize, *const loader.Compressor }, t: usize, _: *Room) void {
        const source, const w = args;
        const config = self.config;
        const s = &self.seats[t];
        const history = &s.state.histories[source];
        if ((s.pos + 1) % history.ratio != 0) return;
        const n = s.pos / history.ratio;
        const entry = history.entries[n * config.head_dim ..][0..config.head_dim];
        ops.rmsNorm(entry, entry, w.norm, config.norm_eps);
        const key = history.keys[n * config.index_dim ..][0..config.index_dim];
        gemv.gemvWith(&self.exec, .{ .q6_integer = true }, key, w.index_key.data, w.index_key.quant, key.len, entry.len, entry, entry) catch return self.fail();
        ops.rmsNorm(key, key, w.index_norm, config.norm_eps);

        // An entry stands at the first token of its group.
        var turns: [Turns.max_half]Turns.Turn = undefined;
        const group = turns[0 .. config.rope.dim / 2];
        Turns.set(group, self.rates.compressed, n * history.ratio);
        Turns.apply(group, key, key.len, false);
        small_float.roundFp4(key);
        Turns.apply(group, entry, entry.len, false);
        small_float.roundFp4Fine(entry);
    }

    fn pick(self: *Pass, source: usize, layer: usize) void {
        self.each({}, struct {
            fn f(pass: *Pass, _: void, t: usize, _: *Room) void {
                const c = pass.config;
                const size = @as(usize, c.index_heads) * c.index_dim;
                const query = pass.index_query[t * size ..][0..size];
                Turns.apply(pass.turnsOf(true, t), query, c.index_dim, false);
                small_float.roundFp4(query);
                const scale = 1 / @sqrt(@as(f32, @floatFromInt(size)));
                for (pass.index_weights[t * c.index_heads ..][0..c.index_heads]) |*v| v.* *= scale;
            }
        }.f);
        var most: usize = 0;
        for (self.seats[0..self.count]) |*s| most = @max(most, visible(s, source));
        const groups = (self.count + index_tokens - 1) / index_tokens;
        if (most != 0) self.spread((most + index_tile - 1) / index_tile * groups, .{ source, groups }, scoreKeys);
        self.each(.{ source, layer }, pickEntries);
    }

    /// The entries that were complete when this token came.
    fn visible(s: *const Seat, source: usize) usize {
        return (s.pos + 1) / s.state.histories[source].ratio;
    }

    fn scoresOf(self: *const Pass, t: usize) []f32 {
        const size = self.index_scores.len / self.width;
        return self.index_scores[t * size ..][0..size];
    }

    fn scoreKeys(self: *Pass, args: struct { usize, usize }, index: usize, _: *Room) void {
        const source, const groups = args;
        const dim: usize = self.config.index_dim;
        const heads: usize = self.config.index_heads;
        const from = index / groups * index_tile;
        const first = index % groups * index_tokens;
        var tile: gemv.KeyTile = .{};
        for (0..index_tile / lanes) |part| {
            const at = from + part * lanes;
            var loaded: ?*const State = null;
            for (self.seats[first..@min(self.count, first + index_tokens)], first..) |*s, t| {
                const count = @min(lanes, visible(s, source) -| at);
                if (count == 0) continue;
                if (loaded != s.state) {
                    // The last token of the state sees the most keys.
                    const end = s.state.histories[source].keys;
                    tile.fill(end[at * dim ..], @min(lanes, end.len / dim - at), dim);
                    loaded = s.state;
                }
                var total: @Vector(lanes, f32) = @splat(0);
                for (self.index_weights[t * heads ..][0..heads], 0..) |weight, h| {
                    const query = self.index_query[(t * heads + h) * dim ..][0..dim];
                    total += @max(tile.scores(&self.exec, query), @as(@Vector(lanes, f32), @splat(0))) * @as(@Vector(lanes, f32), @splat(weight));
                }
                const values: [lanes]f32 = total;
                @memcpy(self.scoresOf(t)[at..][0..count], values[0..count]);
            }
        }
    }

    fn pickEntries(self: *Pass, args: struct { usize, usize }, t: usize, room: *Room) void {
        const source, const layer = args;
        const config = self.config;
        const s = &self.seats[t];
        const count = visible(s, source);
        s.picked = 0;
        if (count == 0) return;
        const scores = self.scoresOf(t)[0..count];
        const size = self.allowed.len / self.width;
        const allowed = self.allowed[t * size ..][0..size];
        if (layer == config.candidate_source) deepseek.allowBlocks(config, allowed, room.block_scores, room.ranked, scores);
        const limits: ?[]const bool = if (layer > config.candidate_source) allowed else null;
        const top = deepseek.rank(room.ranked[0..@min(count, config.index_top)], scores, limits, config.candidate_width);
        const picks = self.picks[t * config.index_top ..][0..top.len];
        for (top, picks) |r, *id| id.* = r.id;
        std.mem.sortUnstable(u32, picks, {}, std.sort.asc(u32));
        s.picked = top.len;
    }

    fn feed(self: *Pass, w: *const loader.Moe) Error!void {
        const moe = self.config.moe;
        const inner: usize = moe.width;
        try self.multiply(&.{
            .{ .matrix = w.router, .in = &self.normed, .out = .{ .rows = .{ .base = self.router, .stride = moe.experts } } },
            .{ .matrix = w.shared.gate, .in = &self.normed, .out = .{ .rows = .{ .base = self.gate, .stride = inner } } },
            .{ .matrix = w.shared.up, .in = &self.normed, .out = .{ .rows = .{ .base = self.up, .stride = inner } } },
        }, self.count);
        self.each(w, route);
        if (self.failed.load(.monotonic)) return error.ComputeFailed;
        self.lap(.router);
        try self.multiply(&.{.{ .matrix = w.shared.down, .in = &self.act, .out = .{ .rows = .{ .base = self.output, .stride = self.config.hidden } } }}, self.count);
        self.lap(.shared);
        try self.routed.run(&self.exec, self.kernels, w, self.choices[0 .. self.count * moe.used], &self.normed, self.output, &self.unpacked);
        self.lap(.experts);
    }

    fn route(self: *Pass, w: *const loader.Moe, t: usize, _: *Room) void {
        const moe = self.config.moe;
        const scores = self.router[t * moe.experts ..][0..moe.experts];
        // The square root of the softplus.
        for (scores) |*v| v.* = @sqrt(@max(v.*, 0) + std.math.log1p(@exp(-@abs(v.*))));
        _ = ops.routeScores(self.choices[t * moe.used ..][0..moe.used], scores, w.bias, .{ .top_k = moe.used, .normalize = true, .scale = moe.scale }) catch return self.fail();
        const act = self.act.row(t);
        ops.swigluClamp(act, self.gate[t * act.len ..][0..act.len], self.up[t * act.len ..][0..act.len], 1, moe.limit);
        self.act.round(&self.exec, t);
    }
};

fn embed(out: []f32, table: augur_weights.Tensor, row: u64) Error!void {
    const size: usize = @intCast(try quant.rowBytes(table.quant, out.len));
    const start = std.math.mul(usize, @intCast(row), size) catch return error.Malformed;
    if (start + size > table.data.len) return error.Malformed;
    try quant.dequantize(table.quant, table.data[start..][0..size], out);
}

/// The last source at or before layer `i`.
fn sourceOf(config: *const DeepseekConfig, i: usize) usize {
    var found: usize = 0;
    for (config.kv_sources, 0..) |layer, s| {
        if (layer <= i) found = s;
    }
    return found;
}
