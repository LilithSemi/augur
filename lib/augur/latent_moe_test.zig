const std = @import("std");
const augur_weights = @import("augur-weights");
const Tensor = augur_weights.Tensor;
const lm = @import("latent_moe.zig");
const Context = @import("Context.zig").Context;
const loader = @import("nemo_loader.zig");
const ops = @import("ops.zig");
const mxfp4 = @import("mxfp4_gemv.zig");
const slices = @import("mxfp4_gemv_slices.zig");
const pool_mod = @import("pool.zig");

const testing = std.testing;
const moe_text = @embedFile("testdata/nemo_moe_ref.json");
const dense_text = @embedFile("testdata/nemo_dense_ref.json");

const synthetic_tolerance = 1e-5;
const real_tolerance = 1e-4;

fn hexArray(a: std.mem.Allocator, obj: std.json.ObjectMap, key: []const u8) ![]f32 {
    const items = obj.get(key).?.array.items;
    const out = try a.alloc(f32, items.len);
    for (items, out) |item, *o| o.* = @floatCast(try std.fmt.parseFloat(f64, item.string));
    return out;
}

fn intArray(a: std.mem.Allocator, obj: std.json.ObjectMap, key: []const u8) ![]u32 {
    const items = obj.get(key).?.array.items;
    const out = try a.alloc(u32, items.len);
    for (items, out) |item, *o| o.* = @intCast(item.integer);
    return out;
}

fn triple(a: std.mem.Allocator, obj: std.json.ObjectMap, key: []const u8) ![3]f32 {
    const v = try hexArray(a, obj, key);
    return .{ v[0], v[1], v[2] };
}

fn count(obj: std.json.ObjectMap, key: []const u8) usize {
    return @intCast(obj.get(key).?.integer);
}

fn maxAbs(v: []const f32) f32 {
    var m: f32 = 0;
    for (v) |x| m = @max(m, @abs(x));
    return m;
}

/// Error against the largest magnitude of the expected vector, so a near zero element does
/// not turn a rounding difference into a large relative error.
fn expectClose(want: []const f32, got: []const f32, tolerance: f32) !void {
    try testing.expectEqual(want.len, got.len);
    const bound = tolerance * maxAbs(want);
    for (want, got, 0..) |w, g, i| {
        if (!(@abs(w - g) <= bound)) {
            std.debug.print("element {d}: expected {d} got {d}, bound {d}\n", .{ i, w, g, bound });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

fn expectFar(want: []const f32, got: []const f32, tolerance: f32) !void {
    try testing.expectError(error.TestExpectedApproxEqAbs, expectClose(want, got, tolerance));
}

fn f32Tensor(data: []const f32, dims: []const u64) Tensor {
    return .{ .name = "t", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
}

const idle_connection: loader.Connection = .{ .read = @splat(0), .write = @splat(0), .retention = @splat(0) };

/// Experts held as float matrices, `w1` is `[experts][hidden][latent]`.
const FloatExperts = struct {
    w1: []const f32,
    w2: []const f32,
    latent: usize,
    hidden: usize,

    fn experts(self: *const FloatExperts) lm.Experts {
        return .{ .ctx = self, .run = run };
    }

    fn run(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) lm.Error!void {
        const self: *const FloatExperts = @ptrCast(@alignCast(ctx));
        const w1 = self.w1[e * self.hidden * self.latent ..][0 .. self.hidden * self.latent];
        const w2 = self.w2[e * self.hidden * self.latent ..][0 .. self.hidden * self.latent];
        for (hidden, 0..) |*h, r| h.* = dot(w1[r * self.latent ..][0..self.latent], x);
        ops.reluSquaredClamp(hidden, hidden);
        for (y, 0..) |*o, r| o.* = dot(w2[r * self.hidden ..][0..self.hidden], hidden);
    }

    fn splitExperts(self: *const FloatExperts, calls: *Calls) lm.Experts {
        calls.owner = self;
        return .{ .ctx = calls, .run = runCounted, .rows = rows };
    }

    fn runCounted(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) lm.Error!void {
        const calls: *const Calls = @ptrCast(@alignCast(ctx));
        return run(calls.owner, e, x, y, hidden);
    }

    fn rows(ctx: *const anyopaque, e: usize, part: lm.Part, first: usize, last: usize, x: []const f32, y: []f32) lm.Error!void {
        const calls: *Calls = @ptrCast(@alignCast(@constCast(ctx)));
        const self = calls.owner;
        _ = calls.tasks.fetchAdd(1, .monotonic);
        const matrix = switch (part) {
            .w1 => self.w1,
            .w2 => self.w2,
        };
        const cols = if (part == .w1) self.latent else self.hidden;
        const w = matrix[e * self.hidden * self.latent ..][0 .. self.hidden * self.latent];
        for (first..last) |r| {
            y[r] = dot(w[r * cols ..][0..cols], x);
            _ = calls.rows.fetchAdd(1, .monotonic);
        }
    }

    const Calls = struct {
        owner: *const FloatExperts = undefined,
        tasks: std.atomic.Value(usize) = .init(0),
        rows: std.atomic.Value(usize) = .init(0),
    };

    fn dot(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0;
        for (a, b) |p, q| sum += p * q;
        return sum;
    }
};

const Synthetic = struct {
    obj: std.json.ObjectMap,
    shape: lm.Shape,
    tokens: usize,
    streams_in: []f32,
    ffn_in: []f32,
    gate: []f32,
    bias: []f32,
    down: []f32,
    up: []f32,
    shared_w1: []f32,
    shared_w2: []f32,
    routed_norm: []f32,
    shortcut_norm: []f32,
    ffn_norm: []f32,
    float_experts: FloatExperts,
    dims_gate: [2]u64,
    dims_down: [2]u64,
    dims_up: [2]u64,
    dims_shared_w1: [2]u64,
    dims_shared_w2: [2]u64,
    reader: [3]f32,

    fn init(a: std.mem.Allocator, obj: std.json.ObjectMap) !*Synthetic {
        const self = try a.create(Synthetic);
        const dim = count(obj, "dim");
        const experts = count(obj, "experts");
        const latent = count(obj, "latent");
        const expert_hidden = count(obj, "expert_hidden");
        const shared_hidden = count(obj, "shared_hidden");
        self.* = .{
            .obj = obj,
            .shape = .{
                .dim = dim,
                .experts = experts,
                .top_k = count(obj, "topk"),
                .latent = latent,
                .expert_hidden = expert_hidden,
                .shared_hidden = shared_hidden,
                .dense_hidden = 0,
                .eps = @floatCast(obj.get("eps").?.float),
                .routed_scale = @floatCast(obj.get("routed_scale").?.float),
            },
            .tokens = count(obj, "tokens"),
            .streams_in = try hexArray(a, obj, "streams_in"),
            .ffn_in = try hexArray(a, obj, "ffn_in"),
            .gate = try hexArray(a, obj, "gate"),
            .bias = try hexArray(a, obj, "router_bias"),
            .down = try hexArray(a, obj, "down"),
            .up = try hexArray(a, obj, "up"),
            .shared_w1 = try hexArray(a, obj, "shared_w1"),
            .shared_w2 = try hexArray(a, obj, "shared_w2"),
            .routed_norm = try hexArray(a, obj, "routed_norm"),
            .shortcut_norm = try hexArray(a, obj, "shortcut_norm"),
            .ffn_norm = try hexArray(a, obj, "ffn_norm"),
            .float_experts = .{
                .w1 = try hexArray(a, obj, "w1"),
                .w2 = try hexArray(a, obj, "w2"),
                .latent = latent,
                .hidden = expert_hidden,
            },
            .dims_gate = .{ experts, dim },
            .dims_down = .{ latent, dim },
            .dims_up = .{ dim, latent },
            .dims_shared_w1 = .{ shared_hidden, dim },
            .dims_shared_w2 = .{ dim, shared_hidden },
            .reader = try triple(a, obj, "shortcut_read_logit"),
        };
        return self;
    }

    fn weights(self: *const Synthetic) loader.MoeWeights {
        return .{
            .checkpoint_layer = 0,
            .ffn_norm = self.ffn_norm,
            .connection = idle_connection,
            .gate = f32Tensor(self.gate, &self.dims_gate),
            .router_biases = self.bias,
            .down_proj = f32Tensor(self.down, &self.dims_down),
            .up_proj = f32Tensor(self.up, &self.dims_up),
            .routed_norm = self.routed_norm,
            .shortcut_pre_norm = self.shortcut_norm,
            .shortcut_reader = self.reader,
            .shared_w1 = f32Tensor(self.shared_w1, &self.dims_shared_w1),
            .shared_w2 = f32Tensor(self.shared_w2, &self.dims_shared_w2),
        };
    }

    fn token(self: *const Synthetic, comptime field: []const u8, t: usize, width: usize) []const f32 {
        return @field(self, field)[t * width ..][0..width];
    }
};

const Expected = struct {
    shortcut: []f32,
    logits: []f32,
    topk_idx: []u32,
    topk_w: []f32,
    routed_in: []f32,
    routed_latent: []f32,
    routed_latent_normed: []f32,
    routed: []f32,
    shared: []f32,
    update: []f32,

    fn init(a: std.mem.Allocator, obj: std.json.ObjectMap) !Expected {
        return .{
            .shortcut = try hexArray(a, obj, "shortcut"),
            .logits = try hexArray(a, obj, "logits"),
            .topk_idx = try intArray(a, obj, "topk_idx"),
            .topk_w = try hexArray(a, obj, "topk_w"),
            .routed_in = try hexArray(a, obj, "routed_in"),
            .routed_latent = try hexArray(a, obj, "routed_latent"),
            .routed_latent_normed = try hexArray(a, obj, "routed_latent_normed"),
            .routed = try hexArray(a, obj, "routed"),
            .shared = try hexArray(a, obj, "shared"),
            .update = try hexArray(a, obj, "update"),
        };
    }
};

/// Compares the routed set and the weights of one token. The reference orders by score and the
/// engine by expert id, so the reference side is put in id order first.
fn expectRoute(want_idx: []const u32, want_w: []const f32, choices: []const ops.Choice, tolerance: f32) !void {
    try testing.expectEqual(want_idx.len, choices.len);
    var order: [16]usize = undefined;
    for (want_idx, 0..) |_, i| order[i] = i;
    std.mem.sort(usize, order[0..want_idx.len], want_idx, struct {
        fn less(c: []const u32, p: usize, q: usize) bool {
            return c[p] < c[q];
        }
    }.less);
    var want_sorted: [16]f32 = undefined;
    var got: [16]f32 = undefined;
    for (order[0..want_idx.len], choices, 0..) |at, choice, i| {
        try testing.expectEqual(want_idx[at], choice.id);
        want_sorted[i] = want_w[at];
        got[i] = choice.weight;
    }
    try expectClose(want_sorted[0..want_idx.len], got[0..want_idx.len], tolerance);
}

/// Runs every token and checks each intermediate the fixture names. A mutated weight set or
/// input must make this fail, which the callers use to show the check rejects wrong answers.
fn checkMoe(a: std.mem.Allocator, syn: *const Synthetic, want: Expected, w: loader.MoeWeights, normed: []const f32) !void {
    const shape = syn.shape;
    var state = try lm.State.alloc(a, &.{}, shape);
    defer state.free(a);
    const out = try a.alloc(f32, shape.dim);
    defer a.free(out);

    for (0..syn.tokens) |t| {
        try lm.moeStep(&.{}, &state, w, syn.float_experts.experts(), syn.token("streams_in", t, 3 * shape.dim), normed[t * shape.dim ..][0..shape.dim], out);
        const k = shape.top_k;
        try expectClose(want.shortcut[t * shape.dim ..][0..shape.dim], state.shortcut, synthetic_tolerance);
        try expectClose(want.logits[t * shape.experts ..][0..shape.experts], state.logits, synthetic_tolerance);
        try expectRoute(want.topk_idx[t * k ..][0..k], want.topk_w[t * k ..][0..k], state.choices, synthetic_tolerance);
        try expectClose(want.routed_in[t * shape.latent ..][0..shape.latent], state.latent_in, synthetic_tolerance);
        try expectClose(want.routed_latent[t * shape.latent ..][0..shape.latent], state.latent_sum, synthetic_tolerance);
        try expectClose(want.routed_latent_normed[t * shape.latent ..][0..shape.latent], state.latent_normed, synthetic_tolerance);
        try expectClose(want.routed[t * shape.dim ..][0..shape.dim], state.routed, synthetic_tolerance);
        try expectClose(want.shared[t * shape.dim ..][0..shape.dim], state.shared, synthetic_tolerance);
        try expectClose(want.update[t * shape.dim ..][0..shape.dim], out, synthetic_tolerance);
    }
}

const Fixture = struct {
    parsed: std.json.Parsed(std.json.Value),
    arena: std.heap.ArenaAllocator,
    syn: *Synthetic,
    want: Expected,

    fn open() !Fixture {
        var self: Fixture = undefined;
        self.parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, moe_text, .{});
        errdefer self.parsed.deinit();
        self.arena = std.heap.ArenaAllocator.init(testing.allocator);
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        self.syn = try Synthetic.init(a, self.parsed.value.object);
        self.want = try Expected.init(a, self.parsed.value.object);
        return self;
    }

    fn close(self: *Fixture) void {
        self.arena.deinit();
        self.parsed.deinit();
    }
};

test "latent moe matches the synthetic fixture stage by stage" {
    var fx = try Fixture.open();
    defer fx.close();
    try checkMoe(testing.allocator, fx.syn, fx.want, fx.syn.weights(), fx.syn.ffn_in);
}

test "latent moe rejects routing on the biased weights" {
    var fx = try Fixture.open();
    defer fx.close();
    const syn = fx.syn;
    const a = fx.arena.allocator();

    // With no bias the expert set differs for at least one token, and the weights differ.
    var w = syn.weights();
    w.router_biases = try a.alloc(f32, syn.bias.len);
    @memset(@constCast(w.router_biases), 0);
    try expectRejected(checkMoe(testing.allocator, syn, fx.want, w, syn.ffn_in));

    // Weighting with the biased scores changes the weights beyond the tolerance.
    var state = try lm.State.alloc(testing.allocator, &.{}, syn.shape);
    defer state.free(testing.allocator);
    var out: [32]f32 = undefined;
    try lm.moeStep(&.{}, &state, syn.weights(), syn.float_experts.experts(), syn.token("streams_in", 0, 96), syn.token("ffn_in", 0, 32), &out);
    var biased: [3]f32 = undefined;
    var engine: [3]f32 = undefined;
    var total: f32 = 0;
    for (state.choices, &biased, &engine) |c, *b, *e| {
        b.* = ops.sigmoid(state.logits[c.id]) + syn.bias[c.id];
        e.* = c.weight;
        total += b.*;
    }
    for (&biased) |*b| b.* = b.* / total * syn.shape.routed_scale;
    try expectFar(&engine, &biased, synthetic_tolerance);
}

fn expectRejected(result: anyerror!void) !void {
    if (result) |_| return error.TestUnexpectedResult else |_| {}
}

test "latent moe rejects a wrong routed scale" {
    var fx = try Fixture.open();
    defer fx.close();
    fx.syn.shape.routed_scale = 3.0;
    try expectRejected(checkMoe(testing.allocator, fx.syn, fx.want, fx.syn.weights(), fx.syn.ffn_in));
}

test "latent moe rejects a skipped routed expert norm" {
    var fx = try Fixture.open();
    defer fx.close();
    const syn = fx.syn;
    const a = fx.arena.allocator();

    // A norm weight of one stands in for a missing norm: the weights are not near one.
    var w = syn.weights();
    const ones = try a.alloc(f32, syn.routed_norm.len);
    @memset(ones, 1);
    w.routed_norm = ones;
    try expectRejected(checkMoe(testing.allocator, syn, fx.want, w, syn.ffn_in));
}

test "latent moe rejects the shortcut as the shared expert input" {
    var fx = try Fixture.open();
    defer fx.close();
    try expectRejected(checkMoe(testing.allocator, fx.syn, fx.want, fx.syn.weights(), fx.want.shortcut));
}

test "latent moe gives zero routed weights, not nan, when every selected score underflows" {
    var fx = try Fixture.open();
    defer fx.close();
    const syn = fx.syn;
    const a = fx.arena.allocator();
    const shape = syn.shape;

    var state = try lm.State.alloc(a, &.{}, shape);
    var out: [32]f32 = undefined;
    const streams_0 = syn.token("streams_in", 0, 3 * shape.dim);
    const normed_0 = syn.token("ffn_in", 0, shape.dim);
    try lm.moeStep(&.{}, &state, syn.weights(), syn.float_experts.experts(), streams_0, normed_0, &out);

    // Each gate row becomes -200 times the unit direction of the shortcut, so every logit is -200.
    var norm_sq: f32 = 0;
    for (state.shortcut) |v| norm_sq += v * v;
    const gate = try a.alloc(f32, syn.gate.len);
    for (0..shape.experts) |e| {
        for (state.shortcut, 0..) |v, d| gate[e * shape.dim + d] = -200.0 * v / norm_sq;
    }
    var w = syn.weights();
    w.gate = f32Tensor(gate, &syn.dims_gate);
    try lm.moeStep(&.{}, &state, w, syn.float_experts.experts(), streams_0, normed_0, &out);

    for (state.logits) |l| try testing.expect(l < -190);
    for (state.choices) |c| try testing.expectEqual(@as(f32, 0), c.weight);
    for (out, state.shared) |o, s| try testing.expectEqual(s, o);
}

test "latent moe expert major equals serial over the pool" {
    var fx = try Fixture.open();
    defer fx.close();
    const syn = fx.syn;
    const a = fx.arena.allocator();

    const p = try pool_mod.Pool.init(testing.allocator, 5);
    defer p.deinit(testing.allocator);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    var parallel = try lm.State.alloc(a, &exec, syn.shape);
    var serial = try lm.State.alloc(a, &exec, syn.shape);
    serial.serial_experts = true;
    var out_p: [32]f32 = undefined;
    var out_s: [32]f32 = undefined;
    for (0..syn.tokens) |t| {
        const streams_t = syn.token("streams_in", t, 96);
        const normed_t = syn.token("ffn_in", t, 32);
        for (0..8) |_| {
            try lm.moeStep(&exec, &parallel, syn.weights(), syn.float_experts.experts(), streams_t, normed_t, &out_p);
            try lm.moeStep(&exec, &serial, syn.weights(), syn.float_experts.experts(), streams_t, normed_t, &out_s);
            try testing.expectEqualSlices(f32, &out_s, &out_p);
        }
    }
}

test "latent moe split expert rows equal the one way path bit for bit and cover every row once" {
    var fx = try Fixture.open();
    defer fx.close();
    const syn = fx.syn;
    const a = fx.arena.allocator();

    const p = try pool_mod.Pool.init(testing.allocator, 5);
    defer p.deinit(testing.allocator);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    var whole = try lm.State.alloc(a, &exec, syn.shape);
    whole.expert_ways = 1;
    var split = try lm.State.alloc(a, &exec, syn.shape);
    var out_w: [32]f32 = undefined;
    var out_s: [32]f32 = undefined;
    for (0..syn.tokens) |t| {
        const streams_t = syn.token("streams_in", t, 96);
        const normed_t = syn.token("ffn_in", t, 32);
        try lm.moeStep(&exec, &whole, syn.weights(), syn.float_experts.experts(), streams_t, normed_t, &out_w);
        for ([_]usize{ 2, 3, 4, 6, 8, 12 }) |ways| {
            split.expert_ways = ways;
            var calls: FloatExperts.Calls = .{};
            @memset(&out_s, 0);
            try lm.moeStep(&exec, &split, syn.weights(), syn.float_experts.splitExperts(&calls), streams_t, normed_t, &out_s);
            try testing.expectEqualSlices(f32, &out_w, &out_s);
            try testing.expectEqual(2 * syn.shape.top_k * ways, calls.tasks.load(.monotonic));
            try testing.expectEqual(syn.shape.top_k * (syn.shape.expert_hidden + syn.shape.latent), calls.rows.load(.monotonic));
        }
    }
}

test "dense ffn matches the synthetic fixture" {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, dense_text, .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const obj = parsed.value.object;

    const dim = count(obj, "dim");
    const hidden = count(obj, "hidden");
    const tokens = count(obj, "tokens");
    const w1 = try hexArray(a, obj, "w1");
    const w2 = try hexArray(a, obj, "w2");
    const ffn_in = try hexArray(a, obj, "ffn_in");
    const act = try hexArray(a, obj, "act");
    const update = try hexArray(a, obj, "update");
    const dims_w1 = [2]u64{ hidden, dim };
    const dims_w2 = [2]u64{ dim, hidden };
    const w: loader.DenseWeights = .{
        .ffn_norm = try hexArray(a, obj, "ffn_norm"),
        .connection = idle_connection,
        .w1 = f32Tensor(w1, &dims_w1),
        .w2 = f32Tensor(w2, &dims_w2),
    };
    const shape: lm.Shape = .{
        .dim = dim,
        .experts = 1,
        .top_k = 1,
        .latent = 1,
        .expert_hidden = 1,
        .shared_hidden = 1,
        .dense_hidden = hidden,
        .eps = @floatCast(obj.get("eps").?.float),
        .routed_scale = 1,
    };
    var state = try lm.State.alloc(a, &.{}, shape);
    const out = try a.alloc(f32, dim);
    const wrong = try a.alloc(f32, dim);

    for (0..tokens) |t| {
        try lm.denseStep(&.{}, &state, w, ffn_in[t * dim ..][0..dim], out);
        try expectClose(act[t * hidden ..][0..hidden], state.hidden[0..hidden], synthetic_tolerance);
        try expectClose(update[t * dim ..][0..dim], out, synthetic_tolerance);

        // The same input one unit off in one element must fail the same check.
        var nudged: [48]f32 = undefined;
        @memcpy(nudged[0..dim], ffn_in[t * dim ..][0..dim]);
        nudged[0] += 0.01;
        try lm.denseStep(&.{}, &state, w, nudged[0..dim], wrong);
        try expectFar(update[t * dim ..][0..dim], wrong, synthetic_tolerance);
    }
}

test "dense ffn clamp engages in the fixture weights" {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, dense_text, .{});
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h = try hexArray(a, parsed.value.object, "h");
    var large: usize = 0;
    for (h) |v| {
        if (@abs(v) > 16) large += 1;
    }
    try testing.expect(large > 0);
}

const real_section = "real";

test "router picks the experts and weights of real layer 12 from its logits" {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, moe_text, .{});
    defer parsed.deinit();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const section = parsed.value.object.get(real_section).?.object;
    const logits = try hexArray(a, section, "logits");
    const bias = try hexArray(a, section, "router_bias");
    const want_idx = try intArray(a, section, "topk_idx");
    const want_w = try hexArray(a, section, "topk_w");
    const experts = 512;
    const top_k = 10;
    const scale: f32 = @floatCast(section.get("routed_scale").?.float);
    try testing.expectEqual(@as(usize, 4 * experts), logits.len);

    var choices: [top_k]ops.Choice = undefined;
    var unbiased: [top_k]ops.Choice = undefined;
    var differs = false;
    for (0..4) |t| {
        const row = logits[t * experts ..][0..experts];
        _ = try ops.route(&choices, row, bias, .{ .top_k = top_k, .normalize = true, .scale = scale });
        try expectRoute(want_idx[t * top_k ..][0..top_k], want_w[t * top_k ..][0..top_k], &choices, real_tolerance);

        // Selecting without the bias changes the expert set of at least one token.
        _ = try ops.route(&unbiased, row, null, .{ .top_k = top_k, .normalize = true, .scale = scale });
        for (choices, unbiased) |c, u| {
            if (c.id != u.id) differs = true;
        }
    }
    try testing.expect(differs);
}

test "routed expert norm of real layer 12 matches the reference latent" {
    var parsed = try std.json.parseFromSlice(std.json.Value, testing.allocator, moe_text, .{});
    defer parsed.deinit();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const section = parsed.value.object.get(real_section).?.object;
    const latent = try hexArray(a, section, "routed_latent");
    const want = try hexArray(a, section, "routed_latent_normed");
    const norm = try hexArray(a, section, "routed_norm");
    const eps: f32 = 1e-5;

    const got = try a.alloc(f32, latent.len);
    for (0..4) |t| ops.rmsNorm(got[t * 768 ..][0..768], latent[t * 768 ..][0..768], norm, eps);
    try expectClose(want, got, real_tolerance);

    for (0..4) |t| ops.rmsNorm(got[t * 768 ..][0..768], latent[t * 768 ..][0..768], norm, 1e-2);
    try expectFar(want, got, real_tolerance);
}

test "routed expert 0 first w1 rows through the clamped squared activation match numpy" {
    var x: [768]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatCast(@sin(0.37 * @as(f64, @floatFromInt(i))));
    const dims_w = [2]u64{ 8, 384 };
    const dims_s = [2]u64{ 8, 24 };
    const s = &slices.expert_0;
    const view: mxfp4.ExpertView = .{
        .w = .{ .name = "w", .dims = &dims_w, .quant = .fp4x2, .data = &s.weights },
        .scale = .{ .name = "s", .dims = &dims_s, .quant = .f8_e8m0, .data = &s.scales },
    };
    var hidden: [8]f32 = undefined;
    var scratch: [1]f32 = undefined;
    try mxfp4.gemv(&.{}, &hidden, view, 8, 768, &x, &scratch);
    ops.reluSquaredClamp(&hidden, &hidden);
    var want: [8]f32 = undefined;
    for (&want, s.act) |*w, v| w.* = @floatCast(v);
    try expectClose(&want, &hidden, real_tolerance);

    // A relu without the square must leave the tolerance.
    var plain: [8]f32 = undefined;
    try mxfp4.gemv(&.{}, &plain, view, 8, 768, &x, &scratch);
    for (&plain) |*v| v.* = @max(v.*, 0);
    try expectFar(&want, &plain, real_tolerance);
}
