//! Small complete models with random weights, against a second implementation in plain f64
//! loops. The second implementation has no cache and no blocks: it runs the whole sequence
//! through each layer, as the reference code of the Hugging Face models does.
//!
//! The tolerance is fixed here, before any run: an error of at most 2e-4 of the larger of 1 and
//! the reference value, in every value that is compared.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Context = @import("../Context.zig").Context;
const pool_mod = @import("../pool.zig");
const config_mod = @import("Config.zig");
const forward = @import("forward.zig");
const Weights = @import("Weights.zig").Weights;
const Layer = @import("Weights.zig").Layer;

const Config = config_mod.Config;
const Tensor = augur_weights.Tensor;
const testing = std.testing;
const Rope = @import("Rope.zig");

const tolerance = 2e-4;

fn expectClose(what: []const u8, want: []const f64, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        const allowed = tolerance * @max(1.0, @abs(w));
        if (!(@abs(w - @as(f64, g)) <= allowed)) {
            std.debug.print("{s}[{d}]: want {d}, got {d}\n", .{ what, i, w, g });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

/// The weights of a model as plain arrays, and the `Weights` that views them.
pub const Tiny = struct {
    arena: std.heap.ArenaAllocator,
    config: Config,
    weights: Weights,

    const Raw = struct {
        embed: []f32,
        head: []f32,
        output_norm: []f32,
        layers: []RawLayer,
    };
    const RawLayer = struct {
        attn_norm: []f32,
        ffn_norm: []f32,
        wq: []f32,
        wk: []f32,
        wv: []f32,
        wo: []f32,
        gate: []f32,
        up: []f32,
        down: []f32,
        bq: ?[]f32,
        bk: ?[]f32,
        bv: ?[]f32,
        q_norm: ?[]f32,
        k_norm: ?[]f32,
    };

    fn fill(a: std.mem.Allocator, random: std.Random, n: usize, scale: f32, center: f32) ![]f32 {
        const out = try a.alloc(f32, n);
        for (out) |*v| v.* = center + scale * random.floatNorm(f32);
        return out;
    }

    fn tensor(a: std.mem.Allocator, data: []f32, rows: u64, cols: u64) !Tensor {
        const dims = try a.alloc(u64, 2);
        dims[0] = rows;
        dims[1] = cols;
        return .{ .name = "", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
    }

    pub fn init(gpa: std.mem.Allocator, config: Config, seed: u64) !*Tiny {
        const self = try gpa.create(Tiny);
        errdefer gpa.destroy(self);
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        const hidden: usize = config.hidden;
        const q: usize = config.qWidth();
        const kv: usize = config.kvWidth();
        const ffn: usize = config.ffn;
        const embed = try fill(a, random, config.vocab * hidden, 0.6, 0);
        const layers = try a.alloc(Layer, config.layers);
        for (layers) |*l| {
            l.* = .{
                .attn_norm = try fill(a, random, hidden, 0.1, 1.0),
                .ffn_norm = try fill(a, random, hidden, 0.1, 1.0),
                .wq = try tensor(a, try fill(a, random, q * hidden, 0.35, 0), q, hidden),
                .wk = try tensor(a, try fill(a, random, kv * hidden, 0.35, 0), kv, hidden),
                .wv = try tensor(a, try fill(a, random, kv * hidden, 0.35, 0), kv, hidden),
                .wo = try tensor(a, try fill(a, random, hidden * q, 0.35, 0), hidden, q),
                .gate = try tensor(a, try fill(a, random, ffn * hidden, 0.35, 0), ffn, hidden),
                .up = try tensor(a, try fill(a, random, ffn * hidden, 0.35, 0), ffn, hidden),
                .down = try tensor(a, try fill(a, random, hidden * ffn, 0.35, 0), hidden, ffn),
                .bq = if (config.qkv_bias) try fill(a, random, q, 0.2, 0) else null,
                .bk = if (config.qkv_bias) try fill(a, random, kv, 0.2, 0) else null,
                .bv = if (config.qkv_bias) try fill(a, random, kv, 0.2, 0) else null,
                .bo = null,
                .q_norm = if (config.qk_norm) try fill(a, random, config.head_dim, 0.2, 1.0) else null,
                .k_norm = if (config.qk_norm) try fill(a, random, config.head_dim, 0.2, 1.0) else null,
            };
        }
        const embed_tensor = try tensor(a, embed, config.vocab, hidden);
        self.config = config;
        self.weights = .{
            .arena = .init(gpa),
            .embed = embed_tensor,
            .output_norm = try fill(a, random, hidden, 0.1, 1.0),
            .head = if (config.tied) embed_tensor else try tensor(a, try fill(a, random, config.vocab * hidden, 0.6, 0), config.vocab, hidden),
            .layers = layers,
            .rope_factors = null,
        };
        return self;
    }

    pub fn deinit(self: *Tiny, gpa: std.mem.Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }
};

pub fn floats(t: Tensor) []const f32 {
    return @alignCast(std.mem.bytesAsSlice(f32, t.data));
}

// The reference. It reads the same weights as f64 and follows the published formulas.

const Ref = struct {
    gpa: std.mem.Allocator,
    /// Residual stream of every position after the embedding, and after each half of each layer.
    embedded: [][]f64 = &.{},
    attention: [][][]f64 = &.{},
    block: [][][]f64 = &.{},
    /// Keys after the rope, `[layer][position][kv head * head_dim]`.
    keys: [][][]f64 = &.{},
    logits: [][]f64 = &.{},

    fn freq(config: Config, i: usize) f64 {
        const hd: f64 = @floatFromInt(config.head_dim);
        var f = 1.0 / std.math.pow(f64, config.rope.theta, @as(f64, @floatFromInt(2 * i)) / hd);
        switch (config.rope.scaling) {
            .llama3 => |s| {
                const original: f64 = @floatFromInt(s.original_context);
                const low_wavelen = original / s.low_freq_factor;
                const high_wavelen = original / s.high_freq_factor;
                const wavelen = 2.0 * std.math.pi / f;
                const scaled = if (wavelen > low_wavelen) f / s.factor else f;
                const smooth = (original / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor);
                const smoothed = (1 - smooth) * scaled / s.factor + smooth * scaled;
                const medium = !(wavelen < high_wavelen) and !(wavelen > low_wavelen);
                f = if (medium) smoothed else scaled;
            },
            else => {},
        }
        return @as(f32, @floatCast(f));
    }

    fn rmsNorm(out: []f64, x: []const f64, w: []const f32, eps: f32) void {
        var sum: f64 = 0;
        for (x) |v| sum += v * v;
        const inv = 1.0 / @sqrt(sum / @as(f64, @floatFromInt(x.len)) + eps);
        for (out, x, w) |*o, v, ww| o.* = v * inv * ww;
    }

    fn matvec(out: []f64, w: Tensor, x: []const f64) void {
        const cols: usize = @intCast(w.dims[1]);
        const data = floats(w);
        for (out, 0..) |*o, r| {
            var sum: f64 = 0;
            for (x, data[r * cols ..][0..cols]) |a, b| sum += a * b;
            o.* = sum;
        }
    }

    fn bf16(x: f64) f64 {
        const f: f32 = @floatCast(x);
        const bits: u32 = @bitCast(f);
        const rounded = (bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000;
        return @as(f32, @bitCast(rounded));
    }

    fn rotate(config: Config, head: []f64, pos: usize) void {
        const half = head.len / 2;
        var copy: [64]f64 = undefined;
        @memcpy(copy[0..head.len], head);
        for (0..half) |i| {
            const angle = @as(f64, @floatFromInt(pos)) * freq(config, i);
            const c = @cos(angle);
            const s = @sin(angle);
            // Rotate half: the first half of the output takes minus the second half of the input.
            head[i] = copy[i] * c - copy[i + half] * s;
            head[i + half] = copy[i + half] * c + copy[i] * s;
        }
    }

    fn run(gpa: std.mem.Allocator, tiny: *const Tiny, round_kv: bool, tokens: []const u32) !Ref {
        var self: Ref = .{ .gpa = gpa };
        const c = tiny.config;
        const w = &tiny.weights;
        const t = tokens.len;
        const hidden: usize = c.hidden;
        const hd: usize = c.head_dim;
        const a = gpa;
        self.embedded = try a.alloc([]f64, t);
        self.attention = try a.alloc([][]f64, c.layers);
        self.block = try a.alloc([][]f64, c.layers);
        self.keys = try a.alloc([][]f64, c.layers);
        self.logits = try a.alloc([]f64, t);

        const x = try a.alloc([]f64, t);
        defer {
            for (x) |row| a.free(row);
            a.free(x);
        }
        for (x, 0..) |*row, i| {
            row.* = try a.alloc(f64, hidden);
            const data = floats(w.embed);
            for (row.*, data[tokens[i] * hidden ..][0..hidden]) |*o, v| o.* = v;
            self.embedded[i] = try a.dupe(f64, row.*);
        }

        for (w.layers, 0..) |layer, li| {
            const q_all = try a.alloc([]f64, t);
            defer a.free(q_all);
            const k_all = try a.alloc([]f64, t);
            const v_all = try a.alloc([]f64, t);
            defer a.free(v_all);
            for (0..t) |i| {
                const h = try a.alloc(f64, hidden);
                defer a.free(h);
                rmsNorm(h, x[i], layer.attn_norm, c.norm_eps);
                const q = try a.alloc(f64, c.qWidth());
                const k = try a.alloc(f64, c.kvWidth());
                const v = try a.alloc(f64, c.kvWidth());
                matvec(q, layer.wq, h);
                matvec(k, layer.wk, h);
                matvec(v, layer.wv, h);
                if (layer.bq) |b| for (q, b) |*o, bb| {
                    o.* += bb;
                };
                if (layer.bk) |b| for (k, b) |*o, bb| {
                    o.* += bb;
                };
                if (layer.bv) |b| for (v, b) |*o, bb| {
                    o.* += bb;
                };
                if (layer.q_norm) |nw| for (0..c.heads) |hh| rmsNorm(q[hh * hd ..][0..hd], q[hh * hd ..][0..hd], nw, c.norm_eps);
                if (layer.k_norm) |nw| for (0..c.kv_heads) |hh| rmsNorm(k[hh * hd ..][0..hd], k[hh * hd ..][0..hd], nw, c.norm_eps);
                for (0..c.heads) |hh| rotate(c, q[hh * hd ..][0..hd], i);
                for (0..c.kv_heads) |hh| rotate(c, k[hh * hd ..][0..hd], i);
                if (round_kv) {
                    for (k) |*o| o.* = bf16(o.*);
                    for (v) |*o| o.* = bf16(o.*);
                }
                q_all[i] = q;
                k_all[i] = k;
                v_all[i] = v;
            }
            self.keys[li] = k_all;
            self.attention[li] = try a.alloc([]f64, t);
            for (0..t) |i| {
                const out = try a.alloc(f64, c.qWidth());
                defer a.free(out);
                for (0..c.heads) |hh| {
                    const kv = hh / c.group();
                    const scores = try a.alloc(f64, i + 1);
                    defer a.free(scores);
                    var top: f64 = -std.math.inf(f64);
                    for (0..i + 1) |s| {
                        var dot: f64 = 0;
                        for (q_all[i][hh * hd ..][0..hd], k_all[s][kv * hd ..][0..hd]) |p, r| dot += p * r;
                        scores[s] = dot / @sqrt(@as(f64, @floatFromInt(hd)));
                        top = @max(top, scores[s]);
                    }
                    var total: f64 = 0;
                    for (scores) |*sc| {
                        sc.* = @exp(sc.* - top);
                        total += sc.*;
                    }
                    for (0..hd) |d| {
                        var acc: f64 = 0;
                        for (0..i + 1) |s| acc += scores[s] / total * v_all[s][kv * hd + d];
                        out[hh * hd + d] = acc;
                    }
                }
                const o = try a.alloc(f64, hidden);
                defer a.free(o);
                matvec(o, layer.wo, out);
                for (x[i], o) |*xv, ov| xv.* += ov;
                self.attention[li][i] = try a.dupe(f64, x[i]);
            }
            for (0..t) |i| {
                a.free(q_all[i]);
                a.free(v_all[i]);
            }
            self.block[li] = try a.alloc([]f64, t);
            for (0..t) |i| {
                const h = try a.alloc(f64, hidden);
                defer a.free(h);
                rmsNorm(h, x[i], layer.ffn_norm, c.norm_eps);
                const g = try a.alloc(f64, c.ffn);
                defer a.free(g);
                const u = try a.alloc(f64, c.ffn);
                defer a.free(u);
                matvec(g, layer.gate, h);
                matvec(u, layer.up, h);
                for (g, u) |*gv, uv| gv.* = gv.* / (1.0 + @exp(-gv.*)) * uv;
                const d = try a.alloc(f64, hidden);
                defer a.free(d);
                matvec(d, layer.down, g);
                for (x[i], d) |*xv, dv| xv.* += dv;
                self.block[li][i] = try a.dupe(f64, x[i]);
            }
        }
        for (0..t) |i| {
            const h = try a.alloc(f64, hidden);
            defer a.free(h);
            rmsNorm(h, x[i], w.output_norm, c.norm_eps);
            self.logits[i] = try a.alloc(f64, c.vocab);
            matvec(self.logits[i], w.head, h);
        }
        return self;
    }

    fn deinit(self: *Ref) void {
        const a = self.gpa;
        for (self.embedded) |r| a.free(r);
        a.free(self.embedded);
        for (self.attention, self.block, self.keys) |att, blk, keys| {
            for (att, blk, keys) |x, y, z| {
                a.free(x);
                a.free(y);
                a.free(z);
            }
            a.free(att);
            a.free(blk);
            a.free(keys);
        }
        a.free(self.attention);
        a.free(self.block);
        a.free(self.keys);
        for (self.logits) |r| a.free(r);
        a.free(self.logits);
    }
};

/// Collects what the probe sees: one residual stream for each position of each state.
const Recorder = struct {
    /// The state that the recorded positions belong to, by address.
    states: []const *forward.State,
    /// The sequence of each state in the reference: which reference to compare with.
    refs: []const *const Ref,
    failed: bool = false,

    fn call(ctx: *anyopaque, stage: forward.Stage, layer: usize, rows: []const forward.Row, x: []const []const f32) void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        for (rows, x) |row, values| {
            const which = for (self.states, 0..) |s, i| {
                if (s == row.state) break i;
            } else unreachable;
            const ref = self.refs[which];
            const want = switch (stage) {
                .normalized => continue, // The reference checks the logits after the final norm.
                .embedded => ref.embedded[row.pos],
                .attention => ref.attention[layer][row.pos],
                .block => ref.block[layer][row.pos],
            };
            expectClose(@tagName(stage), want, values) catch {
                self.failed = true;
            };
        }
    }
};

pub const lama: Config = .{
    .layers = 2,
    .hidden = 64,
    .ffn = 96,
    .heads = 4,
    .kv_heads = 2,
    .head_dim = 40,
    .vocab = 53,
    .norm_eps = 1e-5,
    .rope = .{ .theta = 1000.0, .scaling = .{ .llama3 = .{ .factor = 8.0, .low_freq_factor = 1.0, .high_freq_factor = 4.0, .original_context = 256 } } },
    .tied = false,
    .qkv_bias = false,
    .o_bias = false,
    .qk_norm = false,
    .source = .hugging_face,
    .context = 64,
    .bos = null,
};

pub const qwen: Config = .{
    .layers = 3,
    .hidden = 48,
    .ffn = 80,
    .heads = 6,
    .kv_heads = 2,
    .head_dim = 6,
    .vocab = 41,
    .norm_eps = 1e-6,
    .rope = .{ .theta = 10000.0 },
    .tied = true,
    .qkv_bias = true,
    .o_bias = false,
    .qk_norm = true,
    .source = .hugging_face,
    .context = 64,
    .bos = null,
};

pub const sequence = [_]u32{ 7, 3, 19, 40, 2, 11, 30, 5, 22, 1, 14 };
pub const other = [_]u32{ 12, 9, 33, 6, 6, 27, 18, 2, 40, 15, 4 };

fn checkStates(exec: *const Context, tiny: *Tiny, format: forward.KvFormat, rows: usize, ways: []const []const u32) !void {
    const gpa = testing.allocator;
    const n = ways.len;
    var refs: [2]Ref = undefined;
    var ref_ptrs: [2]*const Ref = undefined;
    var states: [2]forward.State = undefined;
    var state_ptrs: [2]*forward.State = undefined;
    for (ways, 0..) |tokens, i| {
        refs[i] = try Ref.run(gpa, tiny, format == .bf16, tokens);
        ref_ptrs[i] = &refs[i];
        states[i] = try forward.State.alloc(gpa, exec, &tiny.config, &tiny.weights, 32, format, rows);
        state_ptrs[i] = &states[i];
    }
    defer for (0..n) |i| {
        refs[i].deinit();
        states[i].free();
    };
    var recorder: Recorder = .{ .states = state_ptrs[0..n], .refs = ref_ptrs[0..n] };
    const probe: forward.Probe = .{ .ctx = &recorder, .call = Recorder.call };

    // Each pass takes one token of each state, so the passes hold two chats.
    const t = ways[0].len;
    var at: usize = 0;
    while (at < t) : (at += 1) {
        var list: [2]forward.Row = undefined;
        for (0..n) |i| list[i] = .{ .state = &states[i], .token = ways[i][at], .pos = @intCast(at), .logits = true };
        try forward.run(exec, &tiny.weights, &tiny.config, list[0..n], probe);
        for (0..n) |i| {
            states[i].len += 1;
            try expectClose("logits", refs[i].logits[at], states[i].logits);
        }
    }
    try testing.expect(!recorder.failed);
    // The cache holds the rotated keys.
    const c = tiny.config;
    for (0..n) |i| {
        for (0..c.layers) |l| for (0..c.kv_heads) |h| for (0..t) |p| {
            const base = ((l * c.kv_heads + h) * states[i].window + p) * c.head_dim;
            const want = refs[i].keys[l][p][h * c.head_dim ..][0..c.head_dim];
            switch (format) {
                .f32 => try expectClose("key", want, states[i].keys[base..][0..c.head_dim]),
                .bf16 => for (want, states[i].keys16[base..][0..c.head_dim]) |w, k| {
                    const narrow: f32 = @bitCast(@as(u32, k) << 16);
                    try testing.expect(@abs(w - narrow) <= tolerance * @max(1.0, @abs(w)));
                },
            }
        };
    }
}

fn checkBlocks(exec: *const Context, tiny: *Tiny, format: forward.KvFormat, rows: usize, blocks: []const usize) !void {
    const gpa = testing.allocator;
    var ref = try Ref.run(gpa, tiny, format == .bf16, &sequence);
    defer ref.deinit();
    var state = try forward.State.alloc(gpa, exec, &tiny.config, &tiny.weights, 32, format, rows);
    defer state.free();
    var states = [_]*forward.State{&state};
    var refs = [_]*const Ref{&ref};
    var recorder: Recorder = .{ .states = &states, .refs = &refs };
    const probe: forward.Probe = .{ .ctx = &recorder, .call = Recorder.call };
    var at: usize = 0;
    for (blocks) |size| {
        var list: [16]forward.Row = undefined;
        for (0..size) |i| list[i] = .{ .state = &state, .token = sequence[at + i], .pos = @intCast(at + i), .logits = i + 1 == size };
        try forward.run(exec, &tiny.weights, &tiny.config, list[0..size], probe);
        at += size;
        state.len = at;
        try expectClose("logits", ref.logits[at - 1], state.logits);
    }
    try testing.expect(!recorder.failed);
}

test "a Llama like model: one token at a time, two chats in one pass" {
    const tiny = try Tiny.init(testing.allocator, lama, 1);
    defer tiny.deinit(testing.allocator);
    const exec: Context = .{};
    try checkStates(&exec, tiny, .f32, 4, &.{&sequence});
    try checkStates(&exec, tiny, .f32, 4, &.{ &sequence, &other });
}

test "a Llama like model: blocks of a prompt give the same streams as single tokens" {
    const tiny = try Tiny.init(testing.allocator, lama, 1);
    defer tiny.deinit(testing.allocator);
    const exec: Context = .{};
    try checkBlocks(&exec, tiny, .f32, 16, &.{11});
    try checkBlocks(&exec, tiny, .f32, 16, &.{ 5, 1, 4, 1 });
    try checkBlocks(&exec, tiny, .f32, 4, &.{ 4, 4, 3 });
}

test "a model with tied embeddings, biases and norms on the query and the key" {
    const tiny = try Tiny.init(testing.allocator, qwen, 2);
    defer tiny.deinit(testing.allocator);
    const exec: Context = .{};
    try checkStates(&exec, tiny, .f32, 4, &.{ &sequence, &other });
    try checkBlocks(&exec, tiny, .f32, 16, &.{ 7, 4 });
}

test "a cache in bf16 holds rounded keys and values" {
    const tiny = try Tiny.init(testing.allocator, lama, 3);
    defer tiny.deinit(testing.allocator);
    const exec: Context = .{};
    try checkStates(&exec, tiny, .bf16, 4, &.{ &sequence, &other });
    try checkBlocks(&exec, tiny, .bf16, 16, &.{ 6, 5 });
}

test "a pool of threads gives the same streams" {
    const pool = try pool_mod.Pool.init(testing.allocator, 3);
    defer pool.deinit(testing.allocator);
    const exec: Context = .{ .pool = pool, .ways = pool.slots() };
    const tiny = try Tiny.init(testing.allocator, lama, 4);
    defer tiny.deinit(testing.allocator);
    try checkStates(&exec, tiny, .f32, 4, &.{ &sequence, &other });
    try checkBlocks(&exec, tiny, .f32, 16, &.{ 6, 5 });
}

/// llama.cpp writes the rows of the query and the key of a Llama model in this order: the row
/// `i` of the first half of a head and the row `i` of the second half become neighbours.
fn permuteRows(a: std.mem.Allocator, t: Tensor, heads: usize) !Tensor {
    const rows: usize = @intCast(t.dims[0]);
    const cols: usize = @intCast(t.dims[1]);
    const hd = rows / heads;
    const src = floats(t);
    const out = try a.alloc(f32, src.len);
    for (0..heads) |h| for (0..hd / 2) |i| for (0..2) |j| {
        const to = h * hd + i * 2 + j;
        const from = h * hd + j * (hd / 2) + i;
        @memcpy(out[to * cols ..][0..cols], src[from * cols ..][0..cols]);
    };
    return .{ .name = t.name, .dims = t.dims, .quant = .f32, .data = std.mem.sliceAsBytes(out) };
}

test "a model with the rows that llama.cpp permutes gives the same scores with the interleaved pairing" {
    const gpa = testing.allocator;
    const tiny = try Tiny.init(gpa, lama, 5);
    defer tiny.deinit(gpa);
    const a = tiny.arena.allocator();
    const layers = try a.alloc(Layer, tiny.weights.layers.len);
    for (layers, tiny.weights.layers) |*to, from| {
        to.* = from;
        to.wq = try permuteRows(a, from.wq, lama.heads);
        to.wk = try permuteRows(a, from.wk, lama.kv_heads);
    }
    var permuted = tiny.weights;
    permuted.layers = layers;
    var config = lama;
    config.rope.pairing = .interleaved;
    config.source = .gguf;

    const exec: Context = .{};
    var plain = try forward.State.alloc(gpa, &exec, &lama, &tiny.weights, 32, .f32, 16);
    defer plain.free();
    var moved = try forward.State.alloc(gpa, &exec, &config, &permuted, 32, .f32, 16);
    defer moved.free();
    var ref = try Ref.run(gpa, tiny, false, &sequence);
    defer ref.deinit();
    for ([_]usize{ 6, 5 }, 0..) |size, step| {
        const at: usize = if (step == 0) 0 else 6;
        var list: [16]forward.Row = undefined;
        for (0..size) |i| list[i] = .{ .state = &plain, .token = sequence[at + i], .pos = @intCast(at + i), .logits = i + 1 == size };
        try forward.run(&exec, &tiny.weights, &lama, list[0..size], null);
        plain.len = at + size;
        for (0..size) |i| list[i] = .{ .state = &moved, .token = sequence[at + i], .pos = @intCast(at + i), .logits = i + 1 == size };
        try forward.run(&exec, &permuted, &config, list[0..size], null);
        moved.len = at + size;
        try expectClose("plain", ref.logits[at + size - 1], plain.logits);
        try expectClose("permuted", ref.logits[at + size - 1], moved.logits);
    }
    // The same rows with the wrong pairing must not give the scores of the reference.
    var wrong = try forward.State.alloc(gpa, &exec, &lama, &permuted, 32, .f32, 16);
    defer wrong.free();
    var list: [16]forward.Row = undefined;
    for (0..11) |i| list[i] = .{ .state = &wrong, .token = sequence[i], .pos = @intCast(i), .logits = i == 10 };
    try forward.run(&exec, &permuted, &lama, list[0..11], null);
    for (ref.logits[10], wrong.logits) |expected, got| {
        if (@abs(expected - got) > tolerance * @max(1.0, @abs(expected))) break;
    } else return error.TestExpectedDifference;
}

test "a position past the window is refused" {
    const tiny = try Tiny.init(testing.allocator, lama, 1);
    defer tiny.deinit(testing.allocator);
    const exec: Context = .{};
    var state = try forward.State.alloc(testing.allocator, &exec, &tiny.config, &tiny.weights, 4, .f32, 4);
    defer state.free();
    const row: forward.Row = .{ .state = &state, .token = 1, .pos = 4, .logits = true };
    try testing.expectError(error.Full, forward.run(&exec, &tiny.weights, &tiny.config, &.{row}, null));
}

test "a pass reads weight bytes only for the embedding row, and every product goes through gemv" {
    // The source is the evidence: a direct read of a matrix needs one of these names.
    const source = @embedFile("forward.zig");
    const direct = [_][]const u8{ ".data", "dequantize", "rowBytes", "rowDot", "quant.", ".dims", "@ptrCast(tensor" };
    for (direct) |word| try testing.expect(std.mem.indexOf(u8, source, word) == null);
    try testing.expect(std.mem.indexOf(u8, source, "gemv.projectBlocks") != null);
    try testing.expect(std.mem.indexOf(u8, source, "weights.embedRow") != null);
}

test "the divisors of a file divide the frequencies" {
    var config = lama;
    config.head_dim = 4;
    config.rope = .{ .theta = 100.0, .scaling = .factors };
    var out: [2]f32 = undefined;
    Rope.frequencies(&out, &config, &.{ 2.0, 4.0 });
    try testing.expectApproxEqRel(@as(f32, 0.5), out[0], 1e-6);
    try testing.expectApproxEqRel(@as(f32, 0.025), out[1], 1e-6);
}
