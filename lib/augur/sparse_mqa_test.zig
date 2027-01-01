const std = @import("std");
const augur_weights = @import("augur-weights");
const sparse = @import("sparse_mqa.zig");
const Context = @import("Context.zig").Context;
const ops = @import("ops.zig");
const gemv = @import("gemv.zig");
const pool = @import("pool.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const SparseWeights = @import("nemo_loader.zig").SparseWeights;

const Tensor = augur_weights.Tensor;
const gpa = std.testing.allocator;

const fixture_text = @embedFile("testdata/nemo_attn_ref.json");
const params_text = @embedFile("testdata/nemo_params.json");

const tolerance = 1e-4;

fn hexArray(a: std.mem.Allocator, value: std.json.Value) ![]f32 {
    const items = value.array.items;
    const out = try a.alloc(f32, items.len);
    for (items, out) |item, *o| {
        o.* = switch (item) {
            .string => |s| @floatCast(try std.fmt.parseFloat(f64, s)),
            else => return error.Malformed,
        };
    }
    return out;
}

fn indexArray(a: std.mem.Allocator, value: std.json.Value) ![]u32 {
    const items = value.array.items;
    const out = try a.alloc(u32, items.len);
    for (items, out) |item, *o| o.* = @intCast(item.integer);
    return out;
}

fn closeEnough(want: f32, got: f32) bool {
    return @abs(want - got) <= tolerance * @max(@abs(want), 1.0);
}

fn countMismatches(want: []const f32, got: []const f32) usize {
    std.debug.assert(want.len == got.len);
    var bad: usize = 0;
    for (want, got) |w, g| {
        if (!closeEnough(w, g)) bad += 1;
    }
    return bad;
}

fn expectClose(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |w, g, i| {
        if (closeEnough(w, g)) continue;
        std.debug.print("element {d}: expected {d} got {d}\n", .{ i, w, g });
        return error.TestExpectedEqual;
    }
}

fn f32Matrix(data: []const f32, dims: *const [2]u64) Tensor {
    return .{ .name = "w", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
}

/// Weights and sizes of the synthetic case, with every array borrowed from `arena`.
const Synthetic = struct {
    arena: std.heap.ArenaAllocator,
    root: std.json.ObjectMap,
    weights: SparseWeights,
    dims: sparse.Dims,
    normed: []const f32,
    tokens: usize,
    wq_dims: [2]u64,
    wk_dims: [2]u64,
    wv_dims: [2]u64,
    wo_dims: [2]u64,
    iwq_dims: [2]u64,
    iwk_dims: [2]u64,
    iwp_dims: [2]u64,

    fn init(self: *Synthetic) !void {
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, fixture_text, .{});
        const root = parsed.object;
        self.root = root;

        const dim: u32 = @intCast(root.get("dim").?.integer);
        const heads: u32 = @intCast(root.get("heads").?.integer);
        const head_dim: u32 = @intCast(root.get("head_dim").?.integer);
        const index_heads: u32 = @intCast(root.get("index_heads").?.integer);
        const index_dim: u32 = @intCast(root.get("index_dim").?.integer);
        self.tokens = @intCast(root.get("tokens").?.integer);
        self.dims = .{
            .dim = dim,
            .heads = heads,
            .head_dim = head_dim,
            .index_heads = index_heads,
            .index_dim = index_dim,
            .topk = 0,
            .index_eps = @floatCast(root.get("layernorm_eps").?.float),
        };
        self.normed = try hexArray(a, root.get("normed").?);

        self.wq_dims = .{ heads * head_dim, dim };
        self.wk_dims = .{ head_dim, dim };
        self.wv_dims = .{ head_dim, dim };
        self.wo_dims = .{ dim, heads * head_dim };
        self.iwq_dims = .{ index_heads * index_dim, dim };
        self.iwk_dims = .{ index_dim, dim };
        self.iwp_dims = .{ index_heads, dim };

        self.weights = .{
            .attention_norm = &.{},
            .wq = f32Matrix(try hexArray(a, root.get("wq").?), &self.wq_dims),
            .wk = f32Matrix(try hexArray(a, root.get("wk").?), &self.wk_dims),
            .wv = f32Matrix(try hexArray(a, root.get("wv").?), &self.wv_dims),
            .wo = f32Matrix(try hexArray(a, root.get("wo").?), &self.wo_dims),
            .indexer = .{
                .wq_b = f32Matrix(try hexArray(a, root.get("iwq").?), &self.iwq_dims),
                .wk = f32Matrix(try hexArray(a, root.get("iwk").?), &self.iwk_dims),
                .weights_proj = f32Matrix(try hexArray(a, root.get("iwp").?), &self.iwp_dims),
                .q_input_norm_weight = try hexArray(a, root.get("qn_w").?),
                .q_input_norm_bias = try hexArray(a, root.get("qn_b").?),
                .k_norm_weight = try hexArray(a, root.get("kn_w").?),
                .k_norm_bias = try hexArray(a, root.get("kn_b").?),
            },
            .connection = undefined,
        };
    }

    fn deinit(self: *Synthetic) void {
        self.arena.deinit();
    }
};

fn caseTopk(root: std.json.ObjectMap, name: []const u8) u32 {
    return @intCast(root.get(name).?.object.get("topk").?.integer);
}

fn runCase(syn: *Synthetic, name: []const u8, topk_override: ?u32, batched: bool) !void {
    const a = syn.arena.allocator();
    const case = syn.root.get(name).?.object;
    var dims = syn.dims;
    dims.topk = topk_override orelse caseTopk(syn.root, name);

    var state = try sparse.State.alloc(gpa, &.{}, dims, syn.tokens);
    defer state.free(gpa);

    const want = try hexArray(a, case.get("mixer").?);
    const got = try a.alloc(f32, want.len);
    const dim = dims.dim;
    if (batched) {
        try sparse.chunk(&.{}, &state, &syn.weights, syn.normed, 0, got);
    } else {
        for (0..syn.tokens) |t| {
            try sparse.step(&.{}, &state, &syn.weights, syn.normed[t * dim ..][0..dim], t, got[t * dim ..][0..dim]);
            var key_buf: [16]u8 = undefined;
            const key = try std.fmt.bufPrint(&key_buf, "sel_idx_t{d}", .{t});
            const sel = try indexArray(a, case.get(key).?);
            if (topk_override == null) try std.testing.expectEqualSlices(u32, sel, state.chosen[0..state.picked]);
        }
    }
    if (topk_override == null) {
        try expectClose(want, got);
    } else {
        try std.testing.expect(countMismatches(want, got) > 0);
    }
}

test "sparse mqa matches the dense case when topk covers every token" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    try runCase(&syn, "k4", null, false);
}

test "sparse mqa drops exactly one token in the topk 3 case and keeps the right ones" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    try runCase(&syn, "k3", null, false);
}

test "sparse mqa matches the topk 2 case" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    try runCase(&syn, "k2", null, false);
}

test "sparse mqa chunk form equals the fixture and the one token form" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    try runCase(&syn, "k3", null, true);
    try runCase(&syn, "k2", null, true);
}

test "sparse mqa fixture tolerance rejects a topk that is one too small" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    try runCase(&syn, "k3", 2, false);
    try runCase(&syn, "k4", 3, false);
}

test "sparse mqa fixture tolerance rejects a scaled answer" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    const a = syn.arena.allocator();
    const want = try hexArray(a, syn.root.get("k3").?.object.get("mixer").?);
    const off = try a.alloc(f32, want.len);
    for (want, off) |w, *o| o.* = w * 1.002;
    try std.testing.expect(countMismatches(want, off) > 0);
    try std.testing.expectEqual(@as(usize, 0), countMismatches(want, want));
}

test "sparse mqa reset lets the same state replay a sequence" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    const a = syn.arena.allocator();
    var dims = syn.dims;
    dims.topk = 3;
    var state = try sparse.State.alloc(gpa, &.{}, dims, syn.tokens);
    defer state.free(gpa);
    const first = try a.alloc(f32, syn.tokens * dims.dim);
    const second = try a.alloc(f32, first.len);
    try sparse.chunk(&.{}, &state, &syn.weights, syn.normed, 0, first);
    try std.testing.expectEqual(syn.tokens, state.len());
    state.reset();
    try std.testing.expectEqual(@as(usize, 0), state.len());
    try sparse.chunk(&.{}, &state, &syn.weights, syn.normed, 0, second);
    try std.testing.expectEqualSlices(f32, first, second);
}

test "sparse mqa refuses a token past the cache capacity" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    const a = syn.arena.allocator();
    var dims = syn.dims;
    dims.topk = 3;
    var state = try sparse.State.alloc(gpa, &.{}, dims, 2);
    defer state.free(gpa);
    const out = try a.alloc(f32, dims.dim);
    const dim = dims.dim;
    try sparse.step(&.{}, &state, &syn.weights, syn.normed[0..dim], 0, out);
    try sparse.step(&.{}, &state, &syn.weights, syn.normed[dim .. 2 * dim], 1, out);
    try std.testing.expectError(error.Full, sparse.step(&.{}, &state, &syn.weights, syn.normed[2 * dim .. 3 * dim], 2, out));
}

fn realSection(syn: *Synthetic) std.json.ObjectMap {
    return syn.root.get("real").?.object;
}

test "sparse mqa indexer pieces match real layer 5 values" {
    var syn: Synthetic = undefined;
    try syn.init();
    defer syn.deinit();
    const a = syn.arena.allocator();
    const real = realSection(&syn);

    const normed = try hexArray(a, real.get("normed").?);
    const iwp = try hexArray(a, real.get("iwp").?);
    const iwk = try hexArray(a, real.get("iwk_first2").?);
    const ik_raw = try hexArray(a, real.get("ik_raw").?);
    const iw_want = try hexArray(a, real.get("iw").?);
    const ik_want = try hexArray(a, real.get("ik").?);
    const kn_w = try hexArray(a, real.get("kn_w").?);
    const kn_b = try hexArray(a, real.get("kn_b").?);
    const iq = try hexArray(a, real.get("iq").?);
    const scores_want = try hexArray(a, real.get("index_scores").?);
    const ik_raw_first2 = try hexArray(a, real.get("ik_raw_first2").?);

    const dims: sparse.Dims = .{
        .dim = 3072,
        .heads = 16,
        .head_dim = 256,
        .index_heads = 4,
        .index_dim = 128,
        .topk = 2048,
        .index_eps = 1e-6,
    };
    const tokens = 4;
    const scratch = try a.alloc(f32, gemv.scratchLen(&.{}, 3072));

    // The head weights and the first two key rows are read from `normed`, not from a layer norm of it.
    const iwp_dims = [2]u64{ 4, 3072 };
    const iwk_dims = [2]u64{ 2, 3072 };
    var iw: [tokens * 4]f32 = undefined;
    var first2: [tokens * 2]f32 = undefined;
    for (0..tokens) |t| {
        const x = normed[t * 3072 ..][0..3072];
        try gemv.gemvTensor(&.{}, iw[t * 4 ..][0..4], f32Matrix(iwp, &iwp_dims), x, scratch);
        try gemv.gemvTensor(&.{}, first2[t * 2 ..][0..2], f32Matrix(iwk, &iwk_dims), x, scratch);
    }
    try expectClose(iw_want, &iw);
    try expectClose(ik_raw_first2, &first2);

    var ik: [tokens * 128]f32 = undefined;
    for (0..tokens) |t| {
        ops.layerNorm(ik[t * 128 ..][0..128], ik_raw[t * 128 ..][0..128], kn_w, kn_b, dims.index_eps);
    }
    try expectClose(ik_want, &ik);

    var scores: [tokens * tokens]f32 = @splat(0);
    for (0..tokens) |t| {
        sparse.indexScores(&.{}, dims, iq[t * 512 ..][0..512], iw_want[t * 4 ..][0..4], ik_want[0 .. (t + 1) * 128], scores[t * tokens ..][0 .. t + 1]);
    }
    for (0..tokens) |t| {
        try expectClose(scores_want[t * tokens ..][0 .. t + 1], scores[t * tokens ..][0 .. t + 1]);
    }

    // A score built with the wrong constant must fail the same comparison.
    var wrong = dims;
    wrong.index_heads = 2;
    var wrong_scores: [tokens]f32 = undefined;
    sparse.indexScores(&.{}, wrong, iq[3 * 512 ..][0..512], iw_want[3 * 4 ..][0..4], ik_want[0..512], &wrong_scores);
    try std.testing.expect(countMismatches(scores_want[3 * tokens ..][0..tokens], &wrong_scores) > 0);

    // And so must the input mixed up for the key projection.
    var qin_like: [128]f32 = undefined;
    ops.layerNorm(&qin_like, ik_raw[0..128], kn_w, kn_b, 1e-3);
    try std.testing.expect(countMismatches(ik_want[0..128], &qin_like) > 0);
}

fn bruteForceTopK(a: std.mem.Allocator, scores: []const f32, k: usize) ![]u32 {
    const n = scores.len;
    const all = try a.alloc(u32, n);
    for (all, 0..) |*v, i| v.* = @intCast(i);
    const Ctx = struct {
        scores: []const f32,
        fn lessThan(self: @This(), x: u32, y: u32) bool {
            if (self.scores[x] != self.scores[y]) return self.scores[x] > self.scores[y];
            return x < y;
        }
    };
    std.mem.sort(u32, all, Ctx{ .scores = scores }, Ctx.lessThan);
    const take = @min(k, n);
    const picked = try a.dupe(u32, all[0..take]);
    std.mem.sort(u32, picked, {}, std.sort.asc(u32));
    return picked;
}

/// A selector that sends ties to the higher index, used to show a test can tell the difference.
fn wrongTieTopK(a: std.mem.Allocator, scores: []const f32, k: usize) ![]u32 {
    const n = scores.len;
    const all = try a.alloc(u32, n);
    for (all, 0..) |*v, i| v.* = @intCast(i);
    const Ctx = struct {
        scores: []const f32,
        fn lessThan(self: @This(), x: u32, y: u32) bool {
            if (self.scores[x] != self.scores[y]) return self.scores[x] > self.scores[y];
            return x > y;
        }
    };
    std.mem.sort(u32, all, Ctx{ .scores = scores }, Ctx.lessThan);
    const picked = try a.dupe(u32, all[0..@min(k, n)]);
    std.mem.sort(u32, picked, {}, std.sort.asc(u32));
    return picked;
}

fn expectSelection(scores: []const f32, k: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const order = try a.alloc(u32, scores.len);
    const out = try a.alloc(u32, @min(k, scores.len));
    const got = sparse.selectTopK(scores, k, order, out);
    const want = try bruteForceTopK(a, scores, k);
    try std.testing.expectEqualSlices(u32, want, got);
}

test "sparse mqa selection sends ties to the lower index" {
    // Index 5 and 900 share the lowest score, so 900 is the one dropped.
    var scores: [2049]f32 = undefined;
    for (&scores, 0..) |*s, i| s.* = 1.0 + @as(f32, @floatFromInt(i)) * 1e-3;
    scores[5] = -1.0;
    scores[900] = -1.0;

    var order: [2049]u32 = undefined;
    var out: [2048]u32 = undefined;
    const got = sparse.selectTopK(&scores, 2048, &order, &out);
    try std.testing.expectEqual(@as(usize, 2048), got.len);
    try std.testing.expect(std.mem.indexOfScalar(u32, got, 5) != null);
    try std.testing.expect(std.mem.indexOfScalar(u32, got, 900) == null);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const wrong = try wrongTieTopK(arena.allocator(), &scores, 2048);
    try std.testing.expect(std.mem.indexOfScalar(u32, wrong, 900) != null);
    try std.testing.expect(!std.mem.eql(u32, wrong, got));
}

test "sparse mqa selection of all equal scores keeps the first k indices" {
    const scores: [2049]f32 = @splat(0.25);
    var order: [2049]u32 = undefined;
    var out: [2048]u32 = undefined;
    const got = sparse.selectTopK(&scores, 2048, &order, &out);
    for (got, 0..) |g, i| try std.testing.expectEqual(@as(u32, @intCast(i)), g);
}

test "sparse mqa selection equals a full sort on long contexts" {
    var prng = std.Random.DefaultPrng.init(77);
    const rand = prng.random();
    for ([_]usize{ 2047, 2048, 2049, 4096, 4097, 20000 }) |n| {
        const scores = try gpa.alloc(f32, n);
        defer gpa.free(scores);
        // Quantised values make many ties, a plain random fill would make none.
        for (scores) |*s| s.* = @floatFromInt(rand.intRangeAtMost(i32, -40, 40));
        try expectSelection(scores, 2048);
        for (scores) |*s| s.* = rand.floatNorm(f32);
        try expectSelection(scores, 2048);
    }
    var ascending: [5000]f32 = undefined;
    for (&ascending, 0..) |*s, i| s.* = @floatFromInt(i);
    try expectSelection(&ascending, 2048);
    var descending: [5000]f32 = undefined;
    for (&descending, 0..) |*s, i| s.* = @floatFromInt(5000 - i);
    try expectSelection(&descending, 2048);
}

const Random = struct {
    arena: std.heap.ArenaAllocator,
    weights: SparseWeights,
    dims: sparse.Dims,
    inputs: []f32,
    shapes: [7][2]u64,

    fn matrix(self: *Random, rand: std.Random, slot: usize, rows: u64, cols: u64, scale: f32) !Tensor {
        const a = self.arena.allocator();
        const data = try a.alloc(f32, rows * cols);
        for (data) |*v| v.* = rand.floatNorm(f32) * scale;
        self.shapes[slot] = .{ rows, cols };
        return f32Matrix(data, &self.shapes[slot]);
    }

    fn vector(self: *Random, rand: std.Random, n: usize, base: f32) ![]f32 {
        const v = try self.arena.allocator().alloc(f32, n);
        for (v) |*x| x.* = base + rand.floatNorm(f32) * 0.1;
        return v;
    }

    fn init(self: *Random, dims: sparse.Dims, tokens: usize, seed: u64) !void {
        self.arena = .init(gpa);
        errdefer self.arena.deinit();
        var prng = std.Random.DefaultPrng.init(seed);
        const rand = prng.random();
        self.dims = dims;
        const q_rows = @as(u64, dims.heads) * dims.head_dim;
        const iq_rows = @as(u64, dims.index_heads) * dims.index_dim;
        const dim: u64 = dims.dim;
        const s = 1.0 / @sqrt(@as(f32, @floatFromInt(dims.dim)));
        self.weights = .{
            .attention_norm = &.{},
            .wq = try self.matrix(rand, 0, q_rows, dim, s),
            .wk = try self.matrix(rand, 1, dims.head_dim, dim, s),
            .wv = try self.matrix(rand, 2, dims.head_dim, dim, s),
            .wo = try self.matrix(rand, 3, dim, q_rows, s),
            .indexer = .{
                .wq_b = try self.matrix(rand, 4, iq_rows, dim, s),
                .wk = try self.matrix(rand, 5, dims.index_dim, dim, s),
                .weights_proj = try self.matrix(rand, 6, dims.index_heads, dim, s),
                .q_input_norm_weight = try self.vector(rand, dims.dim, 1.0),
                .q_input_norm_bias = try self.vector(rand, dims.dim, 0.0),
                .k_norm_weight = try self.vector(rand, dims.index_dim, 1.0),
                .k_norm_bias = try self.vector(rand, dims.index_dim, 0.0),
            },
            .connection = undefined,
        };
        self.inputs = try self.arena.allocator().alloc(f32, tokens * dims.dim);
        for (self.inputs) |*v| v.* = rand.floatNorm(f32);
    }

    fn deinit(self: *Random) void {
        self.arena.deinit();
    }
};

fn smallDims(topk: u32) sparse.Dims {
    return .{
        .dim = 16,
        .heads = 2,
        .head_dim = 8,
        .index_heads = 2,
        .index_dim = 8,
        .topk = topk,
        .index_eps = 1e-6,
    };
}

/// Reference for the last token in double precision, from the cache the state holds.
fn referenceLastToken(a: std.mem.Allocator, state: *const sparse.State, w: *const SparseWeights, normed: []const f32) !struct { sel: []u32, attn: []f64 } {
    const d = state.dims;
    const n = state.len();
    const scratch = try a.alloc(f32, gemv.scratchLen(&.{}, d.dim));
    const iq = try a.alloc(f32, d.index_heads * d.index_dim);
    const qin = try a.alloc(f32, d.dim);
    ops.layerNorm(qin, normed, w.indexer.q_input_norm_weight, w.indexer.q_input_norm_bias, d.index_eps);
    try gemv.gemvTensor(&.{}, iq, w.indexer.wq_b, qin, scratch);
    const iw = try a.alloc(f32, d.index_heads);
    try gemv.gemvTensor(&.{}, iw, w.indexer.weights_proj, normed, scratch);

    const index_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d.index_dim * d.index_heads)));
    const scores = try a.alloc(f32, n);
    for (scores, 0..) |*sc, s| {
        var total: f64 = 0;
        for (0..d.index_heads) |h| {
            var acc: f64 = 0;
            for (0..d.index_dim) |i| acc += @as(f64, iq[h * d.index_dim + i]) * state.ik[s * d.index_dim + i];
            total += @as(f64, iw[h]) * index_scale * @max(acc, 0);
        }
        sc.* = @floatCast(total);
    }
    const sel = try bruteForceTopK(a, scores, d.topk);

    const q = try a.alloc(f32, d.heads * d.head_dim);
    try gemv.gemvTensor(&.{}, q, w.wq, normed, scratch);
    const attn = try a.alloc(f64, d.heads * d.head_dim);
    const probs = try a.alloc(f64, sel.len);
    const keys = state.kv.keys();
    const values = state.kv.values();
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(d.head_dim)));
    for (0..d.heads) |h| {
        var peak: f64 = -std.math.inf(f64);
        for (sel, probs) |s, *p| {
            var acc: f64 = 0;
            for (0..d.head_dim) |i| acc += @as(f64, q[h * d.head_dim + i]) * keys[s * d.head_dim + i];
            p.* = acc * scale;
            peak = @max(peak, p.*);
        }
        var sum: f64 = 0;
        for (probs) |*p| {
            p.* = @exp(p.* - peak);
            sum += p.*;
        }
        for (0..d.head_dim) |i| {
            var acc: f64 = 0;
            for (sel, probs) |s, p| acc += p * values[s * d.head_dim + i];
            attn[h * d.head_dim + i] = acc / sum;
        }
    }
    return .{ .sel = sel, .attn = attn };
}

fn expectBoundary(tokens: usize, config_dims: sparse.Dims) !void {
    var rnd: Random = undefined;
    try rnd.init(config_dims, tokens, 4242);
    defer rnd.deinit();
    const d = config_dims;
    var state = try sparse.State.alloc(gpa, &.{}, d, tokens);
    defer state.free(gpa);

    const out = try gpa.alloc(f32, d.dim);
    defer gpa.free(out);
    for (0..tokens) |t| try sparse.step(&.{}, &state, &rnd.weights, rnd.inputs[t * d.dim ..][0..d.dim], t, out);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const last = rnd.inputs[(tokens - 1) * d.dim ..][0..d.dim];
    const ref = try referenceLastToken(a, &state, &rnd.weights, last);

    const want_count = @min(tokens, d.topk);
    try std.testing.expectEqual(want_count, state.picked);
    try std.testing.expectEqualSlices(u32, ref.sel, state.chosen[0..state.picked]);
    for (ref.attn, state.attn) |w, g| {
        try std.testing.expect(@abs(w - g) <= 1e-4 * @max(@abs(w), 1.0));
    }
}

test "sparse mqa keeps every token at 2047 and 2048 positions" {
    const base = try checkpointDims();
    var d = smallDims(base.topk);
    try std.testing.expectEqual(@as(u32, 2048), d.topk);
    try expectBoundary(2047, d);
    d = smallDims(base.topk);
    try expectBoundary(2048, d);
}

test "sparse mqa drops exactly the lowest scoring token at 2049 positions" {
    const base = try checkpointDims();
    const d = smallDims(base.topk);
    try expectBoundary(2049, d);

    // The same data at 2049 positions must attend to one row fewer than it has.
    var rnd: Random = undefined;
    try rnd.init(d, 2049, 4242);
    defer rnd.deinit();
    var state = try sparse.State.alloc(gpa, &.{}, d, 2049);
    defer state.free(gpa);
    const out = try gpa.alloc(f32, d.dim);
    defer gpa.free(out);
    for (0..2049) |t| try sparse.step(&.{}, &state, &rnd.weights, rnd.inputs[t * d.dim ..][0..d.dim], t, out);
    try std.testing.expectEqual(@as(usize, 2048), state.picked);
    var missing: usize = 0;
    for (0..2049) |i| {
        if (std.mem.indexOfScalar(u32, state.chosen[0..state.picked], @intCast(i)) == null) missing += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), missing);
}

test "sparse mqa the boundary check rejects a topk of 2047" {
    var d = smallDims(2047);
    var rnd: Random = undefined;
    try rnd.init(d, 2048, 4242);
    defer rnd.deinit();
    var state = try sparse.State.alloc(gpa, &.{}, d, 2048);
    defer state.free(gpa);
    const out = try gpa.alloc(f32, d.dim);
    defer gpa.free(out);
    for (0..2048) |t| try sparse.step(&.{}, &state, &rnd.weights, rnd.inputs[t * d.dim ..][0..d.dim], t, out);
    try std.testing.expect(state.picked != 2048);
    d.topk = 2048;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    state.dims = d;
    const ref = try referenceLastToken(arena.allocator(), &state, &rnd.weights, rnd.inputs[2047 * d.dim ..][0..d.dim]);
    try std.testing.expect(!std.mem.eql(u32, ref.sel, state.chosen[0..state.picked]));
}

fn checkpointDims() !sparse.Dims {
    var cfg = try NemoConfig.fromParams(gpa, params_text);
    defer cfg.deinit();
    return sparse.Dims.fromConfig(cfg);
}

test "sparse mqa dims come from the checkpoint parameters" {
    const d = try checkpointDims();
    try std.testing.expectEqual(@as(u32, 3072), d.dim);
    try std.testing.expectEqual(@as(u32, 16), d.heads);
    try std.testing.expectEqual(@as(u32, 256), d.head_dim);
    try std.testing.expectEqual(@as(u32, 4), d.index_heads);
    try std.testing.expectEqual(@as(u32, 128), d.index_dim);
    try std.testing.expectEqual(@as(u32, 2048), d.topk);
}

test "sparse mqa parallel heads and scan equal the serial result bit for bit" {
    const d: sparse.Dims = .{
        .dim = 32,
        .heads = 4,
        .head_dim = 32,
        .index_heads = 4,
        .index_dim = 16,
        .topk = 256,
        .index_eps = 1e-6,
    };
    const tokens = 700;
    var rnd: Random = undefined;
    try rnd.init(d, tokens, 99);
    defer rnd.deinit();

    const serial = try gpa.alloc(f32, tokens * d.dim);
    defer gpa.free(serial);
    const parallel = try gpa.alloc(f32, tokens * d.dim);
    defer gpa.free(parallel);

    {
        var state = try sparse.State.alloc(gpa, &.{}, d, tokens);
        defer state.free(gpa);
        try sparse.chunk(&.{}, &state, &rnd.weights, rnd.inputs, 0, serial);
    }

    const p = try pool.Pool.init(gpa, 3);
    defer p.deinit(gpa);
    const exec: Context = .{ .pool = p, .ways = p.slots() };
    {
        var state = try sparse.State.alloc(gpa, &exec, d, tokens);
        defer state.free(gpa);
        try std.testing.expect(state.slots > 1);
        try sparse.chunk(&exec, &state, &rnd.weights, rnd.inputs, 0, parallel);
    }
    try std.testing.expectEqualSlices(f32, serial, parallel);
}

const RowsCase = struct {
    dims: sparse.Dims,
    /// Positions every chat holds before the rows arrive.
    before: usize,
    rows: []const usize,
};

const wide_dims: sparse.Dims = .{
    .dim = 32,
    .heads = 4,
    .head_dim = 32,
    .index_heads = 4,
    .index_dim = 16,
    .topk = 256,
    .index_eps = 1e-6,
};

/// Feeds the rows of every chat through `stepRows`, or through `stepBatch` for one chat, and
/// compares with the same tokens fed one at a time.
fn expectRowsEqualSingles(exec: *const Context, case: RowsCase, use_batch: bool) !void {
    const d = case.dims;
    const chats = case.rows.len;
    var most: usize = 0;
    for (case.rows) |r| most = @max(most, r);
    const tokens = case.before + most + 5 * chats;
    var rnd: Random = undefined;
    try rnd.init(d, tokens, 321);
    defer rnd.deinit();
    const a = rnd.arena.allocator();

    const max_ctx = case.before + most;
    const want = try gpa.alloc(sparse.State, chats);
    defer gpa.free(want);
    const got = try gpa.alloc(sparse.State, chats);
    defer gpa.free(got);
    for (want, got) |*w, *g| {
        w.* = try sparse.State.alloc(gpa, exec, d, max_ctx);
        g.* = try sparse.State.alloc(gpa, exec, d, max_ctx);
    }
    defer for (want, got) |*w, *g| {
        w.free(gpa);
        g.free(gpa);
    };

    var states: [sparse.max_block]*sparse.State = undefined;
    var xs: [sparse.max_block][]const f32 = undefined;
    var outs: [sparse.max_block][]f32 = undefined;
    var wants: [sparse.max_block][]f32 = undefined;
    var row: usize = 0;
    for (case.rows, 0..) |count, c| {
        const base = c * 5;
        const sink = try a.alloc(f32, d.dim);
        for (0..case.before) |t| {
            const x = rnd.inputs[(base + t) * d.dim ..][0..d.dim];
            try sparse.step(exec, &want[c], &rnd.weights, x, t, sink);
            try sparse.step(exec, &got[c], &rnd.weights, x, t, sink);
        }
        for (0..count) |j| {
            const x = rnd.inputs[(base + case.before + j) * d.dim ..][0..d.dim];
            wants[row] = try a.alloc(f32, d.dim);
            outs[row] = try a.alloc(f32, d.dim);
            try sparse.step(exec, &want[c], &rnd.weights, x, case.before + j, wants[row]);
            states[row] = &got[c];
            xs[row] = x;
            row += 1;
        }
    }

    var batch = try sparse.Batch.alloc(gpa, d, @max(row, 32));
    defer batch.free(gpa);
    const widest = @max(d.dim, d.heads * d.head_dim, d.index_heads * d.index_dim);
    const scratch = try gemv.BatchScratch.alloc(gpa, exec, 32, widest);
    defer scratch.free(gpa);
    if (use_batch) {
        try std.testing.expectEqual(@as(usize, 1), chats);
        try sparse.stepBatch(exec, &got[0], &batch, scratch, &rnd.weights, xs[0..row], case.before, outs[0..row]);
    } else {
        try sparse.stepRows(exec, states[0..row], &batch, scratch, &rnd.weights, xs[0..row], outs[0..row]);
    }

    for (wants[0..row], outs[0..row]) |w, o| try std.testing.expectEqualSlices(f32, w, o);
    for (want, got) |w, g| {
        try std.testing.expectEqual(w.len(), g.len());
        try std.testing.expectEqual(w.picked, g.picked);
        try std.testing.expectEqualSlices(u32, w.chosen[0..w.picked], g.chosen[0..g.picked]);
        const used = w.len();
        try std.testing.expectEqualSlices(f32, w.kv.k[0 .. used * w.kv.stride()], g.kv.k[0 .. used * g.kv.stride()]);
        try std.testing.expectEqualSlices(f32, w.kv.v[0 .. used * w.kv.stride()], g.kv.v[0 .. used * g.kv.stride()]);
        try std.testing.expectEqualSlices(f32, w.ik[0 .. used * d.index_dim], g.ik[0 .. used * d.index_dim]);
        try std.testing.expectEqualSlices(f32, w.attn, g.attn);
        try std.testing.expectEqualSlices(f32, w.q, g.q);
    }
}

test "sparse mqa rows of one chat equal single tokens without a pool" {
    for ([_]usize{ 1, 2, 3, 31, 32 }) |n| {
        // Below topk, across it and well above it.
        for ([_]usize{ 10, 240, 300 }) |before| {
            try expectRowsEqualSingles(&.{}, .{ .dims = wide_dims, .before = before, .rows = &.{n} }, true);
            try expectRowsEqualSingles(&.{}, .{ .dims = wide_dims, .before = before, .rows = &.{n} }, false);
        }
    }
}

test "sparse mqa rows of one chat equal single tokens with a pool" {
    // Seven threads let a few rows split their heads, three put them beside each other.
    for ([_]usize{ 3, 7 }) |threads| {
        const p = try pool.Pool.init(gpa, threads);
        defer p.deinit(gpa);
        const exec: Context = .{ .pool = p, .ways = p.slots() };
        for ([_]usize{ 1, 2, 3, 31, 32 }) |n| {
            for ([_]usize{ 10, 300, 650 }) |before| {
                try expectRowsEqualSingles(&exec, .{ .dims = wide_dims, .before = before, .rows = &.{n} }, true);
                try expectRowsEqualSingles(&exec, .{ .dims = wide_dims, .before = before, .rows = &.{n} }, false);
            }
        }
    }
}

test "sparse mqa rows of several chats equal single tokens" {
    const p = try pool.Pool.init(gpa, 7);
    defer p.deinit(gpa);
    const exec: Context = .{ .pool = p, .ways = p.slots() };
    const shapes = [_][]const usize{ &.{ 3, 1 }, &.{ 2, 5, 3 }, &.{ 8, 8, 8, 8 }, &.{ 1, 1, 1, 1, 1, 1 } };
    for (shapes) |rows| {
        for ([_]usize{ 20, 300 }) |before| {
            try expectRowsEqualSingles(&exec, .{ .dims = wide_dims, .before = before, .rows = rows }, false);
            try expectRowsEqualSingles(&.{}, .{ .dims = wide_dims, .before = before, .rows = rows }, false);
        }
    }
}

test "sparse mqa blocks of many rows equal single tokens" {
    const p = try pool.Pool.init(gpa, 5);
    defer p.deinit(gpa);
    const exec: Context = .{ .pool = p, .ways = p.slots() };
    // One chat and several, from an empty cache, across the largest choice and far above it. A group of
    // rows ends inside a tile of positions.
    for ([_][]const usize{ &.{33}, &.{100}, &.{256}, &.{ 40, 3, 30 }, &.{ 1, 64 } }) |rows| {
        for ([_]usize{ 0, 13, 230, 500 }) |before| {
            try expectRowsEqualSingles(&exec, .{ .dims = wide_dims, .before = before, .rows = rows }, false);
        }
    }
    var three = wide_dims;
    three.index_heads = 3;
    try expectRowsEqualSingles(&.{}, .{ .dims = three, .before = 250, .rows = &.{70} }, false);
}

test "sparse mqa a full cache refuses rows and keeps its length" {
    const d = smallDims(4);
    var rnd: Random = undefined;
    try rnd.init(d, 8, 5);
    defer rnd.deinit();
    var state = try sparse.State.alloc(gpa, &.{}, d, 5);
    defer state.free(gpa);
    var batch = try sparse.Batch.alloc(gpa, d, 8);
    defer batch.free(gpa);
    const scratch = try gemv.BatchScratch.alloc(gpa, &.{}, 8, d.dim);
    defer scratch.free(gpa);
    var states: [4]*sparse.State = @splat(&state);
    var xs: [4][]const f32 = undefined;
    var buf: [4][16]f32 = undefined;
    var outs: [4][]f32 = undefined;
    for (&xs, &outs, &buf, 0..) |*x, *o, *b, t| {
        x.* = rnd.inputs[t * d.dim ..][0..d.dim];
        o.* = b;
    }
    try sparse.stepRows(&.{}, states[0..3], &batch, scratch, &rnd.weights, xs[0..3], outs[0..3]);
    try std.testing.expectError(error.Full, sparse.stepRows(&.{}, states[0..3], &batch, scratch, &rnd.weights, xs[0..3], outs[0..3]));
    try std.testing.expectEqual(@as(usize, 3), state.len());
}

test "sparse mqa selection equals a full sort with many ties and extreme values" {
    var prng = std.Random.DefaultPrng.init(5150);
    const rand = prng.random();
    for ([_]usize{ 1, 7, 8, 9, 63, 300, 2049, 6700 }) |n| {
        const scores = try gpa.alloc(f32, n);
        defer gpa.free(scores);
        for ([_]usize{ 1, 2, 5, 8, 100, 2048 }) |k| {
            for (scores) |*s| s.* = @floatFromInt(rand.intRangeAtMost(i32, -3, 3));
            try expectSelection(scores, k);
            for (scores) |*s| s.* = switch (rand.intRangeAtMost(u8, 0, 5)) {
                0 => 0.0,
                1 => -0.0,
                2 => std.math.floatMin(f32) * rand.floatNorm(f32),
                3 => std.math.inf(f32),
                4 => -std.math.inf(f32),
                else => rand.floatNorm(f32) * 1e20,
            };
            try expectSelection(scores, k);
            @memset(scores, 0.5);
            try expectSelection(scores, k);
        }
    }
}

test "sparse mqa selection treats both zeros as equal" {
    var scores = [_]f32{ 0.0, -0.0, 0.0, -0.0, -1.0, 1.0 };
    try expectSelection(&scores, 3);
    try expectSelection(&scores, 4);
}
