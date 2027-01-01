//! A tiny DeepSeek model against a numpy port of the published reference code, which made the
//! expected logits from the same weights.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Context = @import("Context.zig").Context;
const DeepseekConfig = @import("DeepseekConfig.zig").DeepseekConfig;
const Scope = @import("host_scope_test.zig").Scope;
const deepseek = @import("deepseek.zig");
const engine_deepseek = @import("engine_deepseek.zig");
const files = @import("loader_test.zig");
const loader = @import("deepseek_loader.zig");

const testing = std.testing;

const vocab = 16;
const hidden = 64;
const heads = 4;
const dim = 32;
const q_rank = 10;
const groups = 2;
const o_rank = 6;
const index_heads = 2;
const width = 8;
const experts = 5;
const ratios = [_]i32{ 0, 2, 2, 1, 1, 1 };
const kv_sources = [_]i32{ 1, 3 };
const index_sources = [_]i32{ 1, 3, 4 };
const engram_layers = [_]i32{ 0, 2 };
const primes = [_]i32{ 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53 };
const offsets = [_]i32{ 0, 11, 24, 41, 60, 83, 0, 31, 68, 109, 152, 199 };

/// Fills tensors from one sequence of numbers, in the order of the calls.
const Source = struct {
    writer: files.Writer,
    seed: u32 = 1,
    layer: usize = 0,

    fn put(self: *Source, name: []const u8, dims: []const u64, base: f64, span: f64) !void {
        var count: usize = 1;
        for (dims) |d| count *= d;
        const values = try testing.allocator.alloc(f32, count);
        defer testing.allocator.free(values);
        for (values) |*v| {
            self.seed = self.seed *% 1664525 +% 1013904223;
            v.* = @floatCast(base + span * (@as(f64, @floatFromInt(self.seed >> 8)) / (1 << 23) - 1));
        }
        try self.writer.floats(name, dims, values);
    }

    fn blk(self: *Source, name: []const u8, dims: []const u64, base: f64, span: f64) !void {
        var buffer: [96]u8 = undefined;
        try self.put(try std.fmt.bufPrint(&buffer, "blk.{d}.{s}.weight", .{ self.layer, name }), dims, base, span);
    }
};

fn writeMetadata(w: *files.Writer) !void {
    const tokens: [vocab][]const u8 = @splat("t");
    var map: [vocab]i32 = undefined;
    for (&map, 0..) |*m, i| m.* = @intCast(if (i < 12) i else i - 8);
    try w.metaStr("general.architecture", "deepseek41");
    try w.metaStrArray("tokenizer.ggml.tokens", &tokens);
    inline for (.{
        .{ "block_count", ratios.len },
        .{ "context_length", 1024 },
        .{ "embedding_length", hidden },
        .{ "attention.head_count", heads },
        .{ "attention.key_length", dim },
        .{ "attention.q_lora_rank", q_rank },
        .{ "attention.output_lora_rank", o_rank },
        .{ "attention.output_group_count", groups },
        .{ "attention.sliding_window", 4 },
        .{ "attention.indexer.head_count", index_heads },
        .{ "attention.indexer.key_length", dim },
        .{ "attention.indexer.top_k", 3 },
        .{ "attention.indexer.candidate_source_layer", 3 },
        .{ "attention.indexer.candidate_top_k_blocks", 2 },
        .{ "attention.indexer.candidate_block_size", 2 },
        .{ "rope.dimension_count", 8 },
        .{ "rope.scaling.original_context_length", 8 },
        .{ "expert_count", experts },
        .{ "expert_used_count", 2 },
        .{ "expert_feed_forward_length", width },
        .{ "hyper_connection.count", 4 },
        .{ "hyper_connection.sinkhorn_iterations", 20 },
        .{ "engram.max_ngram_size", 4 },
        .{ "engram.head_count", 2 },
        .{ "engram.head_dim", 4 },
        .{ "engram.pad_token_id", 2 },
    }) |pair| try w.metaU32("deepseek41." ++ pair[0], pair[1]);
    inline for (.{
        .{ "attention.layer_norm_rms_epsilon", 1e-20 },
        .{ "attention.compress_rope_freq_base", 160000 },
        .{ "rope.freq_base", 10000 },
        .{ "rope.scaling.factor", 16 },
        .{ "rope.scaling.yarn_beta_fast", 4 },
        .{ "rope.scaling.yarn_beta_slow", 1 },
        .{ "expert_weights_scale", 1.5 },
        .{ "hyper_connection.epsilon", 1e-6 },
    }) |pair| try w.metaF32("deepseek41." ++ pair[0], pair[1]);
    try w.metaF32Array("deepseek41.swiglu_clamp_exp", &@as([ratios.len]f32, @splat(10)));
    try w.metaI32Array("deepseek41.attention.compress_ratios", &ratios);
    try w.metaI32Array("deepseek41.attention.kv_source_layers", &kv_sources);
    try w.metaI32Array("deepseek41.attention.indexer.source_layers", &index_sources);
    try w.metaI32Array("deepseek41.engram.layers", &engram_layers);
    try w.metaI32Array("deepseek41.engram.token_map", &map);
    try w.metaI32Array("deepseek41.engram.multipliers", &.{ 7, 11, 101, 1009, 13, 3, 57, 2001 });
    try w.metaI32Array("deepseek41.engram.primes", &primes);
    try w.metaI32Array("deepseek41.engram.offsets", &offsets);
}

fn has(list: []const i32, i: usize) bool {
    return std.mem.indexOfScalar(i32, list, @intCast(i)) != null;
}

fn writeLayer(s: *Source, i: usize) !void {
    s.layer = i;
    try s.blk("attn_norm", &.{hidden}, 1, 0.5);
    try s.blk("ffn_norm", &.{hidden}, 1, 0.5);
    inline for (.{ "attn", "ffn" }) |k| {
        try s.blk("hc_" ++ k ++ "_fn", &.{ 4 * hidden, 24 }, 0, 0.2);
        try s.blk("hc_" ++ k ++ "_scale", &.{3}, 1, 0.5);
        try s.blk("hc_" ++ k ++ "_base", &.{24}, 0, 1);
    }
    try s.blk("attn_q_a", &.{ hidden, q_rank }, 0, 0.3);
    try s.blk("attn_q_a_norm", &.{q_rank}, 1, 0.5);
    try s.blk("attn_q_b", &.{ q_rank, heads * dim }, 0, 0.6);
    try s.blk("attn_kv", &.{ hidden, dim }, 0, 0.3);
    try s.blk("attn_kv_a_norm", &.{dim}, 1, 0.5);
    try s.blk("attn_output_a", &.{ heads * dim / groups, groups * o_rank }, 0, 0.3);
    try s.blk("attn_output_b", &.{ groups * o_rank, hidden }, 0, 0.6);
    try s.blk("attn_sinks", &.{heads}, 0, 2);
    if (has(&kv_sources, i)) {
        try s.blk("attn_compressor_kv", &.{ hidden, dim }, 0, 0.3);
        if (ratios[i] > 1) try s.blk("attn_compressor_gate", &.{ hidden, dim }, 0, 0.3);
        try s.blk("attn_compressor_norm", &.{dim}, 1, 0.5);
        try s.blk("indexer.attn_k", &.{ dim, dim }, 0, 0.3);
        try s.blk("indexer.k_norm", &.{dim}, 1, 0.5);
    }
    if (has(&index_sources, i)) {
        try s.blk("indexer.attn_q_b", &.{ q_rank, index_heads * dim }, 0, 0.6);
        try s.blk("indexer.proj", &.{ hidden, index_heads }, 0, 0.3);
    }
    try s.blk("ffn_gate_inp", &.{ hidden, experts }, 0, 0.3);
    var name: [32]u8 = undefined;
    try s.put(try std.fmt.bufPrint(&name, "blk.{d}.exp_probs_b.bias", .{i}), &.{experts}, 0, 0.3);
    try s.blk("ffn_gate_exps", &.{ hidden, width, experts }, 0, 0.6);
    try s.blk("ffn_up_exps", &.{ hidden, width, experts }, 0, 0.6);
    try s.blk("ffn_down_exps", &.{ width, hidden, experts }, 0, 0.6);
    try s.blk("ffn_gate_shexp", &.{ hidden, width }, 0, 0.6);
    try s.blk("ffn_up_shexp", &.{ hidden, width }, 0, 0.6);
    try s.blk("ffn_down_shexp", &.{ width, hidden }, 0, 0.6);
    if (std.mem.indexOfScalar(i32, &engram_layers, @intCast(i))) |slot| {
        try s.blk("engram_embd", &.{ 4, @intCast(offsets[slot * 6 + 5] + primes[slot * 6 + 5]) }, 0, 1);
        try s.blk("engram_kv", &.{ 24, 5 * hidden }, 0, 0.3);
        try s.blk("engram_gate", &.{ hidden, 4 }, 0, 1);
    }
}

pub const Tiny = struct {
    tmp: testing.TmpDir,
    store: augur_weights.Store,
    config: DeepseekConfig,
    model: loader.Model,

    pub fn init(self: *Tiny) !void {
        var s: Source = .{ .writer = .{ .allocator = testing.allocator } };
        defer s.writer.deinit();
        try writeMetadata(&s.writer);
        try s.put("token_embd.weight", &.{ hidden, vocab }, 0, 1);
        for (0..ratios.len) |i| try writeLayer(&s, i);
        try s.put("output_norm.weight", &.{hidden}, 1, 0.5);
        try s.put("output.weight", &.{ hidden, vocab }, 0, 0.3);
        try testing.expectEqual(796711071, s.seed);
        const bytes = try s.writer.finish();
        defer testing.allocator.free(bytes);

        self.tmp = testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try files.writeShard(&self.tmp, "tiny.gguf", bytes);
        const path = try files.tmpPath(&self.tmp, "tiny.gguf");
        defer testing.allocator.free(path);
        self.store = try augur_weights.Store.open(testing.allocator, testing.io, path, .{});
        errdefer self.store.deinit();
        self.config = try DeepseekConfig.fromStore(testing.allocator, &self.store);
        errdefer self.config.deinit();
        self.model = try loader.load(testing.allocator, &self.store, &self.config);
    }

    pub fn deinit(self: *Tiny) void {
        self.model.deinit();
        self.config.deinit();
        self.store.deinit();
        self.tmp.cleanup();
    }
};

const prompt = [_]u32{ 3, 14, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8 };

/// The window is full from position 4, and from position 6 on some entries are left out.
const expected = [_]struct { usize, [vocab]f32 }{
    .{ 0, .{ 0.061390, -0.751319, -1.118802, 1.448409, 1.859971, -0.158658, -0.988905, -1.780942, -1.521945, 1.193710, 0.486761, -2.419756, -3.651453, -0.242874, -1.004915, 0.651754 } },
    .{ 1, .{ -1.361392, -2.405515, 1.700490, 4.044766, 3.449765, 0.853449, 2.075051, -0.636950, 1.313565, -0.099112, 0.769392, -1.358766, -0.462228, -1.421278, 1.511464, 0.095490 } },
    .{ 4, .{ -0.955664, -0.960532, 1.101137, 2.636595, 1.066072, -0.131853, -0.557999, -1.363657, 1.486258, -2.919707, -0.705772, 1.581247, 0.318684, -2.256682, -0.843634, 0.257817 } },
    .{ 9, .{ 2.225190, 0.485510, 1.397940, 1.677901, 0.317530, -0.994763, 2.228393, -1.110507, 1.087253, -1.340751, 0.496695, 2.340544, 1.068258, -0.418353, -0.903227, 1.023353 } },
    .{ 17, .{ -1.844638, 0.037950, 0.948729, -1.088071, 2.457316, 0.448707, -2.523594, -0.190758, -0.923807, 0.859313, 1.106626, -0.520193, -0.132422, -2.077474, -0.335026, 3.354076 } },
};

/// The four bit rounding inside the model turns an input error of 1e-6 into about this much.
const tolerance = 2e-2;

test "a tiny DeepSeek model gives the logits of the reference" {
    var tiny: Tiny = undefined;
    try tiny.init();
    defer tiny.deinit();
    var scope = try Scope.init(testing.allocator);
    defer scope.deinit();
    const exec: Context = .{ .compute = &scope.engine };
    var state = try deepseek.State.alloc(testing.allocator, &exec, &tiny.config, prompt.len);
    defer state.free();
    // The second round shows that a reset leaves nothing behind.
    for (0..2) |_| {
        state.reset();
        var next: usize = 0;
        for (prompt, 0..) |token, t| {
            const got = try deepseek.forward(&state, &tiny.model, token);
            if (next == expected.len or expected[next][0] != t) continue;
            for (expected[next][1], got) |want, v| try testing.expectApproxEqAbs(want, v, tolerance);
            next += 1;
        }
        try testing.expectEqual(expected.len, next);
        try testing.expectError(error.Malformed, deepseek.forward(&state, &tiny.model, 1));
    }
}

test "a rewound and a copied DeepSeek state go on as the first one did" {
    var tiny: Tiny = undefined;
    try tiny.init();
    defer tiny.deinit();
    var scope = try Scope.init(testing.allocator);
    defer scope.deinit();
    var model: engine_deepseek.Deepseek = .{ .exec = .{ .compute = &scope.engine }, .config = &tiny.config, .model = &tiny.model };
    const api = model.interface();
    const gpa = testing.allocator;
    const state = try api.create(gpa, prompt.len);
    defer api.destroy(gpa, state);
    const other = try api.create(gpa, prompt.len + 4);
    defer api.destroy(gpa, other);
    const mark = try api.markCreate(gpa, state);
    defer api.markDestroy(gpa, mark);

    // An odd length leaves a group open.
    api.reset(state);
    try api.prefill(state, prompt[0..9]);
    api.markSave(mark, state);
    try api.copy(other, state);
    try testing.expectEqualSlices(f32, api.logits(state), api.logits(other));
    try api.prefill(state, prompt[9..]);
    const want = try gpa.dupe(f32, api.logits(state));
    defer gpa.free(want);

    try api.prefill(other, prompt[9..]);
    try testing.expectEqualSlices(f32, want, api.logits(other));
    api.markRestore(mark, state);
    try api.prefill(state, &.{ 1, 1, 1, 1 });
    api.markRestore(mark, state);
    try api.prefill(state, prompt[9..]);
    try testing.expectEqualSlices(f32, want, api.logits(state));
}
