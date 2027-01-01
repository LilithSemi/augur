const std = @import("std");
const augur_weights = @import("augur-weights");
const Tensor = augur_weights.Tensor;
const dense_quant = @import("dense_quant.zig");
const Context = @import("Context.zig").Context;
const gpu_dot = @import("gpu_dot.zig");
const jit = @import("jit.zig");
const latent_moe = @import("latent_moe.zig");
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const ops = @import("ops.zig");
const pool_mod = @import("pool.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Sublayer = @import("NemoConfig.zig").Sublayer;

const testing = std.testing;

/// Largest logit difference, as a fraction of the root mean square of the bf16 logits, that
/// the q8 model may show over the five tokens. The measured value is 0.037.
const tolerance = 0.05;
const tokens = [_]u32{ 3, 7, 1, 9, 4 };
const kinds = [_]Sublayer{ .gdp, .moe, .dense, .sparse_attn, .moe, .gdp };

// Every matrix has a column count that is a multiple of 32, as a q8_0 row needs.
const dim = 32;
const vocab = 11;
const heads = 2;
const qk_dim = 16;
const v_dim = 16;
const steps = 2;
const kernel = 4;
const head_dim = 16;
const index_heads = 2;
const index_dim = 16;
const experts = 4;
const latent = 32;
const expert_hidden = 32;
const dense_hidden = 32;

fn uni(r: std.Random, lo: f32, hi: f32) f32 {
    return lo + (hi - lo) * r.float(f32);
}

fn mat(a: std.mem.Allocator, r: std.Random, rows: u64, cols: u64) !Tensor {
    const data = try a.alloc(u8, rows * cols * 2);
    const s = 1.5 / @sqrt(@as(f32, @floatFromInt(cols)));
    for (0..rows * cols) |i| {
        const bits: u32 = @bitCast(uni(r, -s, s));
        std.mem.writeInt(u16, data[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    const dims = try a.alloc(u64, 2);
    dims[0] = rows;
    dims[1] = cols;
    return .{ .name = "t", .dims = dims, .quant = .bf16, .data = data };
}

fn vec(a: std.mem.Allocator, r: std.Random, n: usize, lo: f32, hi: f32) ![]f32 {
    const out = try a.alloc(f32, n);
    for (out) |*o| o.* = uni(r, lo, hi);
    return out;
}

fn trip(r: std.Random) [3]f32 {
    return .{ uni(r, -1, 1), uni(r, -1, 1), uni(r, -1, 1) };
}

fn connection(r: std.Random) loader.Connection {
    return .{ .read = trip(r), .write = trip(r), .retention = trip(r) };
}

const FloatExperts = struct {
    w1: []const f32,
    w2: []const f32,

    fn provider(self: *const FloatExperts) nemo.ExpertProvider {
        return .{ .ctx = self, .get = get };
    }

    fn get(ctx: *const anyopaque, moe_slot: usize) latent_moe.Experts {
        _ = moe_slot;
        return .{ .ctx = ctx, .run = run };
    }

    fn run(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) latent_moe.Error!void {
        const self: *const FloatExperts = @ptrCast(@alignCast(ctx));
        const w1 = self.w1[e * expert_hidden * latent ..][0 .. expert_hidden * latent];
        const w2 = self.w2[e * expert_hidden * latent ..][0 .. expert_hidden * latent];
        for (hidden, 0..) |*h, r| h.* = dot(w1[r * latent ..][0..latent], x);
        ops.reluSquaredClamp(hidden, hidden);
        for (y, 0..) |*o, r| o.* = dot(w2[r * expert_hidden ..][0..expert_hidden], hidden);
    }

    fn dot(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0;
        for (a, b) |p, q| sum += p * q;
        return sum;
    }
};

/// Same seed, same weights: two builds are two identical models.
pub const Wide = struct {
    arena: std.heap.ArenaAllocator,
    config: NemoConfig,
    model: loader.NemoModel,
    float_experts: FloatExperts,

    pub fn create(gpa: std.mem.Allocator, seed: u64) !*Wide {
        const self = try gpa.create(Wide);
        errdefer gpa.destroy(self);
        self.arena = std.heap.ArenaAllocator.init(gpa);
        errdefer self.arena.deinit();
        try self.build(gpa, seed);
        return self;
    }

    pub fn destroy(self: *Wide, gpa: std.mem.Allocator) void {
        self.model.deinit();
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn build(self: *Wide, gpa: std.mem.Allocator, seed: u64) !void {
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();

        const kind_slice = try a.dupe(Sublayer, &kinds);
        const slot_of = try a.alloc(u32, kinds.len);
        var counts: [4]u32 = @splat(0);
        for (kinds, slot_of) |k, *s| {
            s.* = counts[@backingInt(k)];
            counts[@backingInt(k)] += 1;
        }
        self.config = .{
            .allocator = a,
            .n_layers = kinds.len,
            .dim = dim,
            .ffn_hidden_dim = dense_hidden,
            .n_heads = heads,
            .n_kv_heads = 1,
            .head_dim = head_dim,
            .vocab_size = vocab,
            .norm_eps = 1e-5,
            .gdp = .{
                .n_qk_heads = heads,
                .n_v_heads = heads,
                .qk_head_dim = qk_dim,
                .v_head_dim = v_dim,
                .conv_kernel_size = kernel,
                .num_householder = steps,
            },
            .moe = .{
                .num_experts = experts,
                .num_experts_per_tok = 2,
                .num_shared_experts = 1,
                .expert_hidden_dim = expert_hidden,
                .expert_latent_dim = latent,
                .routed_scale = 3.16,
            },
            .dsa = .{ .topk = 3, .n_heads = index_heads, .head_dim = index_dim },
            .mtp = .{ .n_layers = 0, .depth = 0 },
            .kinds = kind_slice,
            .checkpoint_layer = try a.alloc(u32, 0),
            .by_kind = try a.alloc(u32, 0),
            .kind_offsets = @splat(0),
        };

        const gdp_w = try a.alloc(loader.GdpWeights, counts[@backingInt(Sublayer.gdp)]);
        for (gdp_w) |*w| w.* = .{
            .attention_norm = try vec(a, r, dim, 0.8, 1.2),
            .wq = try mat(a, r, heads * qk_dim, dim),
            .wk = try mat(a, r, heads * qk_dim * steps, dim),
            .wv = try mat(a, r, heads * v_dim * steps, dim),
            .wo = try mat(a, r, dim, heads * v_dim),
            .wo_gate = try mat(a, r, heads * v_dim, dim),
            .w_beta = try mat(a, r, heads * steps, dim),
            .w_decay = try mat(a, r, heads, dim),
            .a_log = try vec(a, r, heads, -1, 0.5),
            .dt_bias = try vec(a, r, heads, -0.5, 0.5),
            .q_conv = try vec(a, r, heads * qk_dim * kernel, -0.7, 0.7),
            .k_conv = try vec(a, r, heads * qk_dim * steps * kernel, -0.7, 0.7),
            .v_conv = try vec(a, r, heads * v_dim * steps * kernel, -0.7, 0.7),
            .o_norm = try vec(a, r, heads * v_dim, 0.8, 1.2),
            .connection = connection(r),
        };

        const sparse_w = try a.alloc(loader.SparseWeights, counts[@backingInt(Sublayer.sparse_attn)]);
        for (sparse_w) |*w| w.* = .{
            .attention_norm = try vec(a, r, dim, 0.8, 1.2),
            .wq = try mat(a, r, heads * head_dim, dim),
            .wk = try mat(a, r, head_dim, dim),
            .wv = try mat(a, r, head_dim, dim),
            .wo = try mat(a, r, dim, heads * head_dim),
            .indexer = .{
                .wq_b = try mat(a, r, index_heads * index_dim, dim),
                .wk = try mat(a, r, index_dim, dim),
                .weights_proj = try mat(a, r, index_heads, dim),
                .q_input_norm_weight = try vec(a, r, dim, 0.8, 1.2),
                .q_input_norm_bias = try vec(a, r, dim, -0.2, 0.2),
                .k_norm_weight = try vec(a, r, index_dim, 0.8, 1.2),
                .k_norm_bias = try vec(a, r, index_dim, -0.2, 0.2),
            },
            .connection = connection(r),
        };

        const moe_w = try a.alloc(loader.MoeWeights, counts[@backingInt(Sublayer.moe)]);
        for (moe_w) |*w| w.* = .{
            .checkpoint_layer = 0,
            .ffn_norm = try vec(a, r, dim, 0.8, 1.2),
            .connection = connection(r),
            .gate = try mat(a, r, experts, dim),
            .router_biases = try vec(a, r, experts, -0.3, 0.3),
            .down_proj = try mat(a, r, latent, dim),
            .up_proj = try mat(a, r, dim, latent),
            .routed_norm = try vec(a, r, latent, 0.8, 1.2),
            .shortcut_pre_norm = try vec(a, r, dim, 0.8, 1.2),
            .shortcut_reader = trip(r),
            .shared_w1 = try mat(a, r, expert_hidden, dim),
            .shared_w2 = try mat(a, r, dim, expert_hidden),
        };

        const dense_w = try a.alloc(loader.DenseWeights, counts[@backingInt(Sublayer.dense)]);
        for (dense_w) |*w| w.* = .{
            .ffn_norm = try vec(a, r, dim, 0.8, 1.2),
            .connection = connection(r),
            .w1 = try mat(a, r, dense_hidden, dim),
            .w2 = try mat(a, r, dim, dense_hidden),
        };

        self.float_experts = .{
            .w1 = try vec(a, r, experts * expert_hidden * latent, -0.4, 0.4),
            .w2 = try vec(a, r, experts * expert_hidden * latent, -0.4, 0.4),
        };

        self.model = .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .store = undefined,
            .num_experts = experts,
            .tok_embeddings = try mat(a, r, vocab, dim),
            .norm = try vec(a, r, dim, 0.8, 1.2),
            .readout_logit = trip(r),
            .output = try mat(a, r, vocab, dim),
            .gdp = gdp_w,
            .sparse = sparse_w,
            .moe = moe_w,
            .dense = dense_w,
            .slot_of = slot_of,
            .claimed = &.{},
        };
    }

    pub fn alloc(self: *Wide, gpa: std.mem.Allocator, exec: *const Context) !nemo.State {
        var state = try nemo.State.alloc(gpa, exec, &self.model, self.config, 16);
        state.expert_provider = self.float_experts.provider();
        return state;
    }
};

const TestPool = struct {
    pool: *pool_mod.Pool,
    exec: Context,

    fn start() !TestPool {
        const pool = try pool_mod.Pool.init(testing.allocator, 3);
        return .{ .pool = pool, .exec = .{ .pool = pool, .ways = pool.slots() } };
    }

    fn stop(self: TestPool) void {
        self.pool.deinit(testing.allocator);
    }
};

/// Logits of every token, one slice per token.
fn forwardAll(gpa: std.mem.Allocator, exec: *const Context, wide: *Wide) ![tokens.len][]f32 {
    var state = try wide.alloc(gpa, exec);
    defer state.free();
    var out: [tokens.len][]f32 = undefined;
    for (tokens, &out) |tok, *o| o.* = try gpa.dupe(f32, try nemo.forward(&state, &wide.model, tok));
    return out;
}

fn freeAll(gpa: std.mem.Allocator, logits: [tokens.len][]f32) void {
    for (logits) |l| gpa.free(l);
}

test "dense quant off keeps every matrix and every logit" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const plain = try Wide.create(gpa, 0x71);
    defer plain.destroy(gpa);
    const off = try Wide.create(gpa, 0x71);
    defer off.destroy(gpa);

    const before = off.model.gdp[0].wq.data.ptr;
    const stats = try loader.quantizeDense(gpa, &tp.exec, testing.io, &off.model, .none, 0);
    try testing.expectEqual(@as(usize, 0), stats.tensors);
    try testing.expect(off.model.quantized == null);
    try testing.expect(off.model.gdp[0].wq.data.ptr == before);
    try testing.expect(off.model.gdp[0].wq.quant == .bf16);

    const want = try forwardAll(gpa, &tp.exec, plain);
    defer freeAll(gpa, want);
    const got = try forwardAll(gpa, &tp.exec, off);
    defer freeAll(gpa, got);
    for (want, got) |w, g| try testing.expectEqualSlices(f32, w, g);
}

test "dense quant q8 converts the listed matrices and keeps the rest" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const wide = try Wide.create(gpa, 0x71);
    defer wide.destroy(gpa);

    const stats = try loader.quantizeDense(gpa, &tp.exec, testing.io, &wide.model, .q8, 0);
    // Five per mixer, five per sparse layer, four per MoE layer and two per dense layer.
    try testing.expectEqual(@as(usize, 2 * 5 + 5 + 2 * 4 + 2), stats.tensors);
    try testing.expectEqual(stats.source_bytes / 64 * 34, stats.bytes);

    const g = wide.model.gdp[0];
    for ([_]Tensor{ g.wq, g.wk, g.wv, g.wo, g.wo_gate }) |t| {
        try testing.expect(t.quant == .q8_0);
        try testing.expectEqual(t.dims[0] * dense_quant.rowBytes(@intCast(t.dims[1])), t.data.len);
    }
    for ([_]Tensor{ g.w_beta, g.w_decay, wide.model.moe[0].gate, wide.model.sparse[0].indexer.wk, wide.model.sparse[0].indexer.weights_proj, wide.model.output, wide.model.tok_embeddings }) |t| {
        try testing.expect(t.quant == .bf16);
    }
    try testing.expect(wide.model.sparse[0].indexer.wq_b.quant == .q8_0);
    try testing.expect(wide.model.moe[1].shared_w2.quant == .q8_0);
    try testing.expect(wide.model.dense[0].w1.quant == .q8_0);

    // A second call finds the model already converted.
    const again = try loader.quantizeDense(gpa, &tp.exec, testing.io, &wide.model, .q8, 0);
    try testing.expectEqual(@as(usize, 0), again.tensors);
    try testing.expect(!wide.model.four_bit);
}

test "dense quant q8 plus head also converts the output head" {
    const gpa = testing.allocator;
    const wide = try Wide.create(gpa, 0x71);
    defer wide.destroy(gpa);
    const stats = try loader.quantizeDense(gpa, &.{}, testing.io, &wide.model, .q8_head, 0);
    try testing.expectEqual(@as(usize, 2 * 5 + 5 + 2 * 4 + 2 + 1), stats.tensors);
    try testing.expect(wide.model.output.quant == .q8_0);
    try testing.expect(wide.model.tok_embeddings.quant == .bf16);
}

test "dense quant keeps matrices under the size floor" {
    const gpa = testing.allocator;
    const wide = try Wide.create(gpa, 0x71);
    defer wide.destroy(gpa);
    const stats = try loader.quantizeDense(gpa, &.{}, testing.io, &wide.model, .q8, 1 << 20);
    try testing.expectEqual(@as(usize, 0), stats.tensors);
    try testing.expect(wide.model.quantized == null);
    try testing.expect(wide.model.gdp[0].wq.quant == .bf16);
}

test "dense quant q8 logits stay within the stated tolerance of bf16" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const plain = try Wide.create(gpa, 0x71);
    defer plain.destroy(gpa);
    const quantized = try Wide.create(gpa, 0x71);
    defer quantized.destroy(gpa);
    _ = try loader.quantizeDense(gpa, &tp.exec, testing.io, &quantized.model, .q8_head, 0);

    const want = try forwardAll(gpa, &tp.exec, plain);
    defer freeAll(gpa, want);
    const got = try forwardAll(gpa, &tp.exec, quantized);
    defer freeAll(gpa, got);

    var worst: f64 = 0;
    var changed = false;
    for (want, got) |w, g| {
        var sum: f64 = 0;
        for (w) |v| sum += @as(f64, v) * v;
        const rms = @sqrt(sum / @as(f64, @floatFromInt(w.len)));
        for (w, g) |a, b| {
            worst = @max(worst, @abs(@as(f64, a) - b) / rms);
            if (a != b) changed = true;
        }
    }
    try testing.expect(changed);
    try testing.expect(worst < tolerance);
}

test "NVIDIA: q8 matrices placed after resident placement are not copied again" {
    const gpa = testing.allocator;
    const wide = try Wide.create(gpa, 0x71);
    defer wide.destroy(gpa);
    _ = try loader.quantizeDense(gpa, &.{}, testing.io, &wide.model, .q8, 0);
    const wq = wide.model.gdp[0].wq.data.ptr;
    const bytes = try loader.placeResident(gpa, testing.io, &wide.model);
    try testing.expect(bytes > 0);
    try testing.expect(wide.model.gdp[0].wq.data.ptr == wq);
    try testing.expect(wide.model.gdp[0].w_beta.quant == .bf16);
    try testing.expect(wide.model.output.data.ptr != wq);
}

/// Quantizes an activation in blocks of 32 the way the kernels expect.
fn quantizeActivation(x: []const f32, q: []i8, d: []f32) void {
    for (d, 0..) |*scale, b| {
        var peak: f32 = 0;
        for (x[b * 32 ..][0..32]) |v| peak = @max(peak, @abs(v));
        scale.* = peak / 127;
        for (x[b * 32 ..][0..32], q[b * 32 ..][0..32]) |v, *out| {
            out.* = if (scale.* == 0) 0 else @intFromFloat(@round(v / scale.*));
        }
    }
}

/// Dot of one q8_0 row with a quantized activation, block by block as the kernel does.
fn referenceDot(row: []const u8, q: []const i8, d: []const f32) f32 {
    var total: f32 = 0;
    for (d, 0..) |dx, b| {
        const blk = row[b * dense_quant.block_bytes ..][0..dense_quant.block_bytes];
        const dw: f32 = @as(f16, @bitCast(std.mem.readInt(u16, blk[0..2], .little)));
        var sum: i32 = 0;
        for (blk[2..], q[b * 32 ..][0..32]) |w, x| sum += @as(i32, @as(i8, @bitCast(w))) * x;
        total += dw * dx * @as(f32, @floatFromInt(sum));
    }
    return total;
}

fn randomQ8(a: std.mem.Allocator, rand: std.Random, rows: usize, cols: usize) ![]u8 {
    const src = try a.alloc(u8, rows * cols * 2);
    defer a.free(src);
    for (0..rows * cols) |i| {
        const bits: u32 = @bitCast(uni(rand, -1, 1));
        std.mem.writeInt(u16, src[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    const out = try a.alloc(u8, rows * dense_quant.rowBytes(cols));
    try dense_quant.quantizeMatrix(out, src, rows, cols);
    return out;
}

fn openDevice(a: std.mem.Allocator) !jit.Compute {
    try @import("card_test.zig").need();
    return jit.Compute.initNamed(a, "nvidia", 0);
}

test "NVIDIA: device q8 items with two inputs match single launches with one synchronize" {
    const a = testing.allocator;
    var engine = try openDevice(a);
    defer engine.deinit();

    const cols = [_]usize{ 128, 64 };
    const rows = [_]usize{ 40, 33, 8 };
    const which = [_]usize{ 0, 1, 0 };
    var rand = std.Random.DefaultPrng.init(5);
    var xs: [2][128]f32 = undefined;
    var xq: [2][128]i8 = undefined;
    var xd: [2][4]f32 = undefined;
    for (0..2) |i| {
        for (xs[i][0..cols[i]]) |*v| v.* = uni(rand.random(), -1, 1);
        quantizeActivation(xs[i][0..cols[i]], xq[i][0..cols[i]], xd[i][0 .. cols[i] / 32]);
    }
    var weights: [3][]u8 = undefined;
    var grouped: [3][40]f32 = undefined;
    var single: [3][40]f32 = undefined;
    var items: [3]jit.Compute.Q8Item = undefined;
    for (rows, which, 0..) |n, w, i| {
        weights[i] = try randomQ8(a, rand.random(), n, cols[w]);
        try engine.q8Prepare(weights[i]);
        items[i] = .{ .out = grouped[i][0..n], .weight = weights[i], .xq = xq[w][0..cols[w]], .xd = xd[w][0 .. cols[w] / 32] };
    }
    defer for (weights) |w| a.free(w);
    try engine.q8Items(&items);
    try testing.expectEqual(@as(u64, 1), engine.syncs);
    try testing.expectEqual(@as(u64, 1), engine.launches);
    for (items, 0..) |item, i| {
        var one = item;
        one.out = single[i][0..item.out.len];
        try engine.q8Items(&.{one});
        try testing.expectEqualSlices(f32, single[i][0..item.out.len], item.out);
        for (item.out, 0..) |got, r| {
            const row = item.weight[r * dense_quant.rowBytes(item.xq.len) ..][0..dense_quant.rowBytes(item.xq.len)];
            const want = referenceDot(row, item.xq, item.xd);
            try testing.expect(@abs(got - want) <= 1e-4 * @abs(want) + 1e-4);
        }
    }
    try testing.expectEqual(@as(u64, 4), engine.syncs);
}

test "NVIDIA: device mixed bf16 and q8 items cost one synchronize" {
    const a = testing.allocator;
    var engine = try openDevice(a);
    defer engine.deinit();

    const cols = 64;
    var rand = std.Random.DefaultPrng.init(9);
    var x: [cols]f32 = undefined;
    var xq: [cols]i8 = undefined;
    var xd: [cols / 32]f32 = undefined;
    for (&x) |*v| v.* = uni(rand.random(), -1, 1);
    quantizeActivation(&x, &xq, &xd);

    const q8_weight = try randomQ8(a, rand.random(), 24, cols);
    defer a.free(q8_weight);
    try engine.q8Prepare(q8_weight);
    var bf_weight: [16 * cols * 2]u8 = undefined;
    for (0..16 * cols) |i| {
        const bits: u32 = @bitCast(uni(rand.random(), -1, 1));
        std.mem.writeInt(u16, bf_weight[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    try engine.bf16Prepare(&bf_weight);

    var q8_out: [24]f32 = undefined;
    var bf_out: [16]f32 = undefined;
    try engine.mixedItems(
        &.{.{ .out = &bf_out, .weight = &bf_weight, .x = &x }},
        &.{.{ .out = &q8_out, .weight = q8_weight, .xq = &xq, .xd = &xd }},
    );
    try testing.expectEqual(@as(u64, 1), engine.syncs);
    for (q8_out, 0..) |got, r| {
        const want = referenceDot(q8_weight[r * dense_quant.rowBytes(cols) ..][0..dense_quant.rowBytes(cols)], &xq, &xd);
        try testing.expect(@abs(got - want) <= 1e-4 * @abs(want) + 1e-4);
    }
    for (bf_out, 0..) |got, r| {
        var want: f64 = 0;
        for (0..cols) |c| {
            const bits = std.mem.readInt(u16, bf_weight[(r * cols + c) * 2 ..][0..2], .little);
            const w: f32 = @bitCast(@as(u32, bits) << 16);
            want += @as(f64, w) * x[c];
        }
        try testing.expect(@abs(got - want) <= 1e-4 * @abs(want) + 1e-4);
    }
}

test "the grouped q8 kernel compiles for NVIDIA and takes two more arguments" {
    const gpa = testing.allocator;
    const target = @import("vulcan-target");
    const ir = @import("vulcan-ir");
    const abi: @import("vulcan-gpu").Abi = .{
        .param_base = 0,
        .pointer_bytes = 8,
        .param_align = 4,
        .max_shared_bytes = 48 * 1024,
        .linear_thread_id = false,
    };
    var plain_ir = ir.function.Function.init(gpa);
    defer plain_ir.deinit();
    try gpu_dot.build(&plain_ir, .q8_0);
    var plain = try target.nvidia.isel.compileKernel(gpa, &plain_ir, abi);
    defer plain.deinit(gpa);
    var group_ir = ir.function.Function.init(gpa);
    defer group_ir.deinit();
    try gpu_dot.buildQ8Group(&group_ir);
    var grouped = try target.nvidia.isel.compileKernel(gpa, &group_ir, abi);
    defer grouped.deinit(gpa);
    try testing.expectEqual(plain.launch.params.len + 2, grouped.launch.params.len);
    try testing.expect(grouped.code.len > 0);
}

test "the many activation kernels compile for NVIDIA and take one more argument" {
    const gpa = testing.allocator;
    const target = @import("vulcan-target");
    const ir = @import("vulcan-ir");
    const abi: @import("vulcan-gpu").Abi = .{
        .param_base = 0,
        .pointer_bytes = 8,
        .param_align = 4,
        .max_shared_bytes = 48 * 1024,
        .linear_thread_id = false,
    };
    inline for (.{ 1, 4 }) |k| {
        var single_ir = ir.function.Function.init(gpa);
        defer single_ir.deinit();
        try gpu_dot.buildBf16(&single_ir, k);
        var single = try target.nvidia.isel.compileKernel(gpa, &single_ir, abi);
        defer single.deinit(gpa);
        inline for (.{ 2, 3, 4 }) |acts| {
            var many_ir = ir.function.Function.init(gpa);
            defer many_ir.deinit();
            try gpu_dot.buildBf16Many(&many_ir, k, acts);
            var many = try target.nvidia.isel.compileKernel(gpa, &many_ir, abi);
            defer many.deinit(gpa);
            try testing.expectEqual(single.launch.params.len + 1, many.launch.params.len);
            try testing.expect(many.code.len > single.code.len);
        }
    }
    var group_ir = ir.function.Function.init(gpa);
    defer group_ir.deinit();
    try gpu_dot.buildQ8Group(&group_ir);
    var group = try target.nvidia.isel.compileKernel(gpa, &group_ir, abi);
    defer group.deinit(gpa);
    inline for (.{ 2, 3, 4 }) |acts| {
        var many_ir = ir.function.Function.init(gpa);
        defer many_ir.deinit();
        try gpu_dot.buildQ8Many(&many_ir, acts);
        var many = try target.nvidia.isel.compileKernel(gpa, &many_ir, abi);
        defer many.deinit(gpa);
        try testing.expectEqual(group.launch.params.len + 1, many.launch.params.len);
    }
}

fn randomBf16(a: std.mem.Allocator, rand: std.Random, rows: usize, cols: usize) ![]u8 {
    const out = try a.alloc(u8, rows * cols * 2);
    for (0..rows * cols) |i| {
        const bits: u32 = @bitCast(uni(rand, -1, 1));
        std.mem.writeInt(u16, out[i * 2 ..][0..2], @intCast(bits >> 16), .little);
    }
    return out;
}

test "NVIDIA: device grouped items for 2 and 3 activations equal single runs bit for bit with one synchronize" {
    const a = testing.allocator;
    var engine = try openDevice(a);
    defer engine.deinit();

    inline for (.{ 2, 3 }) |acts| {
        var rand = std.Random.DefaultPrng.init(21 + acts);
        const bf_cols = [_]usize{ 64, 12 };
        const bf_rows = [_]usize{ 40, 17 };
        const q_cols = [_]usize{ 128, 64 };
        const q_rows = [_]usize{ 33, 9 };
        var xs: [2][acts][128]f32 = undefined;
        for (&xs) |*set| for (set) |*x| for (x) |*v| {
            v.* = uni(rand.random(), -1, 1);
        };
        var bf_weights: [2][]u8 = undefined;
        var q_weights: [2][]u8 = undefined;
        for (0..2) |i| {
            bf_weights[i] = try randomBf16(a, rand.random(), bf_rows[i], bf_cols[i]);
            try engine.bf16Prepare(bf_weights[i]);
            q_weights[i] = try randomQ8(a, rand.random(), q_rows[i], q_cols[i]);
            try engine.q8Prepare(q_weights[i]);
        }
        defer for (0..2) |i| {
            a.free(bf_weights[i]);
            a.free(q_weights[i]);
        };
        var xq: [2][acts][128]i8 = undefined;
        var xd: [2][acts][4]f32 = undefined;
        for (0..2) |p| for (0..acts) |v| quantizeActivation(xs[p][v][0..q_cols[p]], xq[p][v][0..q_cols[p]], xd[p][v][0 .. q_cols[p] / 32]);

        var got_bf: [2][acts][40]f32 = undefined;
        var got_q: [2][acts][33]f32 = undefined;
        var bf_items: [2]jit.Compute.Bf16ManyItem = undefined;
        var q_items: [2]jit.Compute.Q8ManyItem = undefined;
        for (0..2) |i| {
            bf_items[i] = .{ .outs = @splat(&.{}), .weight = bf_weights[i], .xs = @splat(&.{}) };
            q_items[i] = .{ .outs = @splat(&.{}), .weight = q_weights[i], .xq = @splat(&.{}), .xd = @splat(&.{}) };
            for (0..acts) |v| {
                bf_items[i].outs[v] = got_bf[i][v][0..bf_rows[i]];
                bf_items[i].xs[v] = xs[i][v][0..bf_cols[i]];
                q_items[i].outs[v] = got_q[i][v][0..q_rows[i]];
                q_items[i].xq[v] = xq[i][v][0..q_cols[i]];
                q_items[i].xd[v] = xd[i][v][0 .. q_cols[i] / 32];
            }
        }
        const before = engine.syncs;
        try engine.mixedManyItems(acts, &bf_items, &q_items);
        try testing.expectEqual(before + 1, engine.syncs);

        for (bf_items) |item| for (0..acts) |v| {
            var want: [40]f32 = undefined;
            try engine.bf16Items(&.{.{ .out = want[0..item.outs[v].len], .weight = item.weight, .x = item.xs[v] }});
            try testing.expectEqualSlices(f32, want[0..item.outs[v].len], item.outs[v]);
        };
        for (q_items) |item| for (0..acts) |v| {
            var want: [33]f32 = undefined;
            try engine.q8Items(&.{.{ .out = want[0..item.outs[v].len], .weight = item.weight, .xq = item.xq[v], .xd = item.xd[v] }});
            try testing.expectEqualSlices(f32, want[0..item.outs[v].len], item.outs[v]);
        };
    }
}

test "NVIDIA: device grouped bf16 with the narrow variant equals single runs for 3 activations" {
    const a = testing.allocator;
    var engine = try openDevice(a);
    defer engine.deinit();
    engine.bf16_wide = false;
    var rand = std.Random.DefaultPrng.init(23);
    const weight = try randomBf16(a, rand.random(), 37, 96);
    defer a.free(weight);
    try engine.bf16Prepare(weight);
    var x: [3][96]f32 = undefined;
    for (&x) |*v| for (v) |*e| {
        e.* = uni(rand.random(), -1, 1);
    };
    var got: [3][37]f32 = undefined;
    var item: jit.Compute.Bf16ManyItem = .{ .outs = @splat(&.{}), .weight = weight, .xs = @splat(&.{}) };
    for (0..3) |v| {
        item.outs[v] = &got[v];
        item.xs[v] = &x[v];
    }
    try engine.mixedManyItems(3, &.{item}, &.{});
    for (0..3) |v| {
        var want: [37]f32 = undefined;
        try engine.bf16Items(&.{.{ .out = &want, .weight = weight, .x = &x[v] }});
        try testing.expectEqualSlices(f32, &want, &got[v]);
    }
}

test "dense quant q4 gives four bit codes to all but the indexer and the head" {
    const gpa = testing.allocator;
    const wide = try Wide.create(gpa, 0x71);
    defer wide.destroy(gpa);
    const plain = try Wide.create(gpa, 0x71);
    defer plain.destroy(gpa);
    const stats = try loader.quantizeDense(gpa, &.{}, testing.io, &wide.model, .q4_head, 0);
    const other = try loader.quantizeDense(gpa, &.{}, testing.io, &plain.model, .q8_head, 0);
    try testing.expectEqual(other.tensors, stats.tensors);
    try testing.expect(wide.model.four_bit);
    const m = &wide.model;
    for ([_]Tensor{ m.gdp[0].wq, m.gdp[1].wo_gate, m.sparse[0].wo, m.moe[0].down_proj, m.moe[1].shared_w2, m.dense[0].w1 }) |t| {
        try testing.expect(t.quant == .q8_0);
        try testing.expectEqual(@as(u8, 7), widest(t));
    }
    // These hold the same bytes as in the eight bit mode.
    try testing.expectEqualSlices(u8, plain.model.sparse[0].indexer.wq_b.data, m.sparse[0].indexer.wq_b.data);
    try testing.expectEqualSlices(u8, plain.model.output.data, m.output.data);
}

fn widest(t: Tensor) u8 {
    var peak: u8 = 0;
    for (t.data, 0..) |v, i| {
        if (i % dense_quant.block_bytes >= 2) peak = @max(peak, @abs(@as(i8, @bitCast(v))));
    }
    return peak;
}

fn randomQ4(a: std.mem.Allocator, rand: std.Random, rows: usize, cols: usize) ![]u8 {
    const src = try randomBf16(a, rand, rows, cols);
    defer a.free(src);
    const out = try a.alloc(u8, rows * dense_quant.rowBytes(cols));
    for (0..rows) |r| try dense_quant.quantizeRow4(out[r * dense_quant.rowBytes(cols) ..][0..dense_quant.rowBytes(cols)], src[r * cols * 2 ..][0 .. cols * 2]);
    return out;
}

test "nibble blocks give back the codes and the scale" {
    const a = testing.allocator;
    var rand = std.Random.DefaultPrng.init(5);
    const rows = 32;
    const cols = 64;
    const weight = try randomQ4(a, rand.random(), rows, cols);
    defer a.free(weight);
    var small: [rows * cols / 32 * gpu_dot.nibble_block]u8 = undefined;
    try gpu_dot.packNibbles(&small, weight);
    var wide: [rows * cols / 32 * gpu_dot.packed_block]u8 = undefined;
    gpu_dot.packQ8(&wide, weight);
    for (0..rows * cols / 32) |j| {
        const from = small[j / 32 * 640 + j % 32 * 4 ..];
        const to = wide[j / 32 * 1152 + j % 32 * 4 ..];
        const scale: f32 = @bitCast(std.mem.readInt(u32, from[0..4], .little));
        try testing.expectEqual(@as(f32, @bitCast(std.mem.readInt(u32, to[0..4], .little))), scale * 16);
        for (0..8) |k| {
            const word = std.mem.readInt(u32, from[(k / 2 + 1) * 128 ..][0..4], .little);
            const high: [4]i8 = @bitCast(if (k % 2 == 0) (word << 4) & 0xf0f0f0f0 else word & 0xf0f0f0f0);
            for (high, to[(k + 1) * 128 ..][0..4]) |got, want| try testing.expectEqual(@as(i32, @as(i8, @bitCast(want))) * 16, got);
        }
    }
    weight[2] = 8;
    try testing.expectError(error.OutOfRange, gpu_dot.packNibbles(&small, weight));
}

test "NVIDIA: nibble kernel gives the results of the eight bit kernel" {
    try @import("card_test.zig").need();
    const a = testing.allocator;
    const anvil = @import("anvil");
    const ir = @import("vulcan-ir");
    var device = try anvil.nvidia.createDevice(a, 0);
    defer device.deinit();
    var session = try device.createSession(a, try anvil.TenantId.init(1));
    defer session.deinit();
    const rows = 40;
    const cols = 160;
    const blocks = cols / 32;
    var rand = std.Random.DefaultPrng.init(9);
    // The last tile of the packed form is whole, so it needs a multiple of 32 blocks.
    const padded = 64;
    const weight = try randomQ4(a, rand.random(), padded, cols);
    defer a.free(weight);

    inline for (.{ 1, 2, 3, 8 }) |acts| {
        var input: [acts * blocks * 36]u8 = undefined;
        var words = std.mem.bytesAsSlice(u32, &input);
        for (0..acts) |v| for (0..blocks) |b| {
            const base = words[v * blocks * 9 ..];
            for (0..8) |k| base[k * blocks + b] = rand.random().int(u32) & 0x7f7f7f7f;
            base[8 * blocks + b] = @bitCast(uni(rand.random(), 0.01, 0.02));
        };
        var got: [2][acts * rows]f32 = undefined;
        inline for (.{ false, true }, 0..) |nibbles, i| {
            var f = ir.function.Function.init(a);
            defer f.deinit();
            if (nibbles) try gpu_dot.buildQ4Many(&f, acts) else try gpu_dot.buildQ8Many(&f, acts);
            var program = try session.compile(&f);
            defer program.deinit(session) catch unreachable;
            const packed_bytes = try a.alloc(u8, padded * blocks * @as(usize, if (nibbles) gpu_dot.nibble_block else gpu_dot.packed_block));
            defer a.free(packed_bytes);
            if (nibbles) try gpu_dot.packNibbles(packed_bytes, weight) else gpu_dot.packQ8(packed_bytes, weight);
            var w = try session.createBuffer(u8, packed_bytes.len, .device_local);
            defer w.deinit(session) catch unreachable;
            var x = try session.createBuffer(u8, input.len, .device_local);
            defer x.deinit(session) catch unreachable;
            var y = try session.createBuffer(f32, acts * rows, .device_local);
            defer y.deinit(session) catch unreachable;
            try w.upload(session, 0, packed_bytes);
            try x.upload(session, 0, &input);
            const values = [_]u32{ blocks, rows, 0, 0, 0, rows };
            var args: [12]anvil.Argument = undefined;
            args[0..6].* = .{ y.argument(), w.argument(), x.argument(), y.argument(), y.argument(), y.argument() };
            for (args[6..], &values) |*arg, *v| arg.* = anvil.Argument.value(u32, v);
            const launch = [_]anvil.Launch{.{ .kernel = &program, .grid = try anvil.Dim3.init(rows / 2, 1, 1), .arguments = &args }};
            try session.submitAlongside(&launch, null);
            try y.download(session, 0, &got[i]);
        }
        try testing.expectEqualSlices(f32, &got[0], &got[1]);
    }
}
