//! A tiny DeepSeek model against a numpy port of the published reference code, which made the
//! expected logits from the same weights.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Context = @import("Context.zig").Context;
const Pool = @import("pool.zig").Pool;
const DeepseekConfig = @import("DeepseekConfig.zig").DeepseekConfig;
const Scope = @import("host_scope_test.zig").Scope;
const deepseek = @import("deepseek.zig");
const engine = @import("engine.zig");
const fast = @import("deepseek_experts.zig");
const host_four = @import("host_four.zig");
const engine_deepseek = @import("engine_deepseek.zig");
const files = @import("loader_test.zig");
const loader = @import("deepseek_loader.zig");

const testing = std.testing;

const vocab = 16;
const heads = 4;
const dim = 32;
const q_rank = 10;
const groups = 2;
const o_rank = 6;
const index_heads = 2;
const experts = 5;
const ratios = [_]i32{ 0, 2, 2, 1, 1, 1 };
const kv_sources = [_]i32{ 1, 3 };
const index_sources = [_]i32{ 1, 3, 4 };
const engram_layers = [_]i32{ 0, 2 };
const primes = [_]i32{ 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53 };
const offsets = [_]i32{ 0, 11, 24, 41, 60, 83, 0, 31, 68, 109, 152, 199 };

const Size = struct {
    hidden: u32,
    width: u32,
    /// Stores matrices in the formats that a Q4_K_M file mixes.
    mixed: bool = false,
};

/// The one that the reference ran.
const small: Size = .{ .hidden = 64, .width = 8 };
const wide: Size = .{ .hidden = 256, .width = 256, .mixed = true };

fn kindOf(name: []const u8) augur_weights.QuantType {
    for ([_]struct { []const u8, augur_weights.QuantType }{
        .{ "gate_exps", .q4_k },  .{ "up_exps", .q4_k },       .{ "down_exps", .q6_k },
        .{ "gate_shexp", .q4_k }, .{ "up_shexp", .q4_k },      .{ "down_shexp", .q6_k },
        .{ "attn_q_a.", .q4_k },  .{ "attn_kv.", .q8_0 },      .{ "attn_compressor_kv", .q8_0 },
        .{ "token_embd", .q4_k }, .{ "output.weight", .q6_k },
    }) |pair| if (std.mem.indexOf(u8, name, pair[0]) != null) return pair[1];
    return .f32;
}

/// Fills tensors from one sequence of numbers, in the order of the calls.
const Source = struct {
    writer: files.Writer,
    size: Size,
    seed: u32 = 1,
    layer: usize = 0,

    fn put(self: *Source, name: []const u8, dims: []const u64, base: f64, span: f64) !void {
        var count: usize = 1;
        for (dims) |d| count *= d;
        const kind: augur_weights.QuantType = if (self.size.mixed) kindOf(name) else .f32;
        if (kind != .f32) {
            const data = try testing.allocator.alloc(u8, @intCast(try augur_weights.quant.rowBytes(kind, count)));
            defer testing.allocator.free(data);
            self.seed +%= 1;
            var prng = std.Random.DefaultPrng.init(self.seed);
            host_four.sample(prng.random(), kind, data);
            return self.writer.blocks(name, dims, kind, data);
        }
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

fn writeMetadata(w: *files.Writer, size: Size) !void {
    const tokens: [vocab][]const u8 = @splat("t");
    var map: [vocab]i32 = undefined;
    for (&map, 0..) |*m, i| m.* = @intCast(if (i < 12) i else i - 8);
    try w.metaStr("general.architecture", "deepseek41");
    try w.metaStrArray("tokenizer.ggml.tokens", &tokens);
    inline for (.{
        .{ "block_count", ratios.len },
        .{ "context_length", 1024 },
        .{ "embedding_length", size.hidden },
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
        .{ "expert_feed_forward_length", size.width },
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
    const hidden = s.size.hidden;
    const width = s.size.width;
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

    pub fn init(self: *Tiny, size: Size) !void {
        const hidden = size.hidden;
        var s: Source = .{ .writer = .{ .allocator = testing.allocator }, .size = size };
        defer s.writer.deinit();
        try writeMetadata(&s.writer, size);
        try s.put("token_embd.weight", &.{ hidden, vocab }, 0, 1);
        for (0..ratios.len) |i| try writeLayer(&s, i);
        try s.put("output_norm.weight", &.{hidden}, 1, 0.5);
        try s.put("output.weight", &.{ hidden, vocab }, 0, 0.3);
        if (!size.mixed) try testing.expectEqual(796711071, s.seed);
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
    try tiny.init(small);
    defer tiny.deinit();
    var scope = try Scope.init(testing.allocator);
    defer scope.deinit();
    const exec: Context = .{ .compute = &scope.engine };
    var pass = try deepseek.Pass.alloc(testing.allocator, &exec, &tiny.config, 1, prompt.len);
    defer pass.free();
    var state = try deepseek.State.alloc(testing.allocator, &tiny.config, prompt.len);
    defer state.free();
    // The second round shows that a reset leaves nothing behind.
    for (0..2) |_| {
        state.reset();
        var next: usize = 0;
        for (prompt, 0..) |token, t| {
            const got = try deepseek.forward(&pass, &state, &tiny.model, token);
            if (next == expected.len or expected[next][0] != t) continue;
            for (expected[next][1], got) |want, v| try testing.expectApproxEqAbs(want, v, tolerance);
            next += 1;
        }
        try testing.expectEqual(expected.len, next);
        try testing.expectError(error.Malformed, deepseek.forward(&pass, &state, &tiny.model, 1));
        try testing.expectError(error.Malformed, deepseek.prefill(&pass, &state, &tiny.model, &.{1}));
    }
}

/// Everything that a later token can read.
fn expectSame(want: *const deepseek.State, got: *const deepseek.State) !void {
    try testing.expectEqual(want.pos, got.pos);
    try testing.expectEqual(want.tail, got.tail);
    try testing.expectEqualSlices(f32, want.last, got.last);
    const rows = @min(want.pos, want.config.window);
    for (0..want.config.layers) |i| try testing.expectEqualSlices(f32, want.ring(i)[0 .. rows * dim], got.ring(i)[0 .. rows * dim]);
    for (want.histories, got.histories) |a, b| {
        const entries = want.pos / a.ratio;
        try testing.expectEqualSlices(f32, a.entries[0 .. entries * dim], b.entries[0 .. entries * dim]);
        try testing.expectEqualSlices(f32, a.keys[0 .. entries * dim], b.keys[0 .. entries * dim]);
        const open = want.pos % a.ratio * dim;
        try testing.expectEqualSlices(f32, a.held[0..open], b.held[0..open]);
        try testing.expectEqualSlices(f32, a.held_scores[0..open], b.held_scores[0..open]);
    }
}

test "a DeepSeek prompt gives the same bits however it is cut into blocks" {
    try checkBlocks(small, &.{ 2, 3, 5, 7, 13, prompt.len });
}

test "a DeepSeek file with the formats of Q4_K_M loads and reads in blocks" {
    try checkBlocks(wide, &.{ 4, 11, prompt.len });
}

fn checkBlocks(model_size: Size, widths: []const usize) !void {
    const gpa = testing.allocator;
    var tiny: Tiny = undefined;
    try tiny.init(model_size);
    defer tiny.deinit();
    try testing.expectEqual(model_size.mixed, fast.supports(&tiny.model.layers[0].moe));
    var scope = try Scope.init(gpa);
    defer scope.deinit();
    const pool = try Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    var kernels = (try fast.Kernels.init(gpa, null)).?;
    defer kernels.deinit();
    const exec: Context = .{ .compute = &scope.engine, .pool = pool, .ways = pool.slots() };
    var single = try deepseek.Pass.alloc(gpa, &exec, &tiny.config, 1, prompt.len);
    defer single.free();
    single.kernels = &kernels;
    var want = try deepseek.State.alloc(gpa, &tiny.config, prompt.len);
    defer want.free();
    var got = try deepseek.State.alloc(gpa, &tiny.config, prompt.len);
    defer got.free();

    for (widths) |size| {
        var pass = try deepseek.Pass.alloc(gpa, &exec, &tiny.config, size, prompt.len);
        defer pass.free();
        pass.kernels = &kernels;
        // The first tokens come alone, so that the blocks start at every kind of position.
        for (0..5) |start| {
            want.reset();
            got.reset();
            for (prompt[0..start]) |token| {
                _ = try deepseek.forward(&single, &want, &tiny.model, token);
                _ = try deepseek.forward(&pass, &got, &tiny.model, token);
            }
            var at = start;
            while (at < prompt.len) {
                const end = @min(prompt.len, at + size);
                for (prompt[at..end]) |token| _ = try deepseek.forward(&single, &want, &tiny.model, token);
                const logits = try deepseek.prefill(&pass, &got, &tiny.model, prompt[at..end]);
                for (logits) |v| try testing.expect(std.math.isFinite(v));
                try testing.expectEqualSlices(f32, want.logits, logits);
                try expectSame(&want, &got);
                at = end;
            }
        }
    }
}

test "DeepSeek chats that share a pass end as they do alone" {
    const gpa = testing.allocator;
    var tiny: Tiny = undefined;
    try tiny.init(small);
    defer tiny.deinit();
    var scope = try Scope.init(gpa);
    defer scope.deinit();
    var model: engine_deepseek.Deepseek = .{ .gpa = gpa, .exec = .{ .compute = &scope.engine }, .config = &tiny.config, .model = &tiny.model, .width = 3 };
    defer model.deinit();
    const api = model.interface();
    try testing.expect(api.info.capabilities.batch and api.info.capabilities.chunked);
    var shared: [3]*engine.State = undefined;
    var alone: [3]*engine.State = undefined;
    for (&shared, &alone, 0..) |*a, *b, i| {
        a.* = try api.create(gpa, prompt.len);
        b.* = try api.create(gpa, prompt.len);
        for ([_]*engine.State{ a.*, b.* }) |state| {
            api.reset(state);
            try api.prefill(state, prompt[i .. 4 * i + 2]);
        }
    }
    defer for (shared, alone) |a, b| {
        api.destroy(gpa, a);
        api.destroy(gpa, b);
    };
    for (0..4) |round| {
        const tokens = [_]u32{ prompt[round], prompt[round + 5], prompt[round + 9] };
        try api.stepBatch(&shared, &tokens);
        for (shared, alone, tokens) |a, b, token| {
            try api.step(b, token);
            try testing.expectEqualSlices(f32, api.logits(b), api.logits(a));
        }
    }
}

test "a rewound and a copied DeepSeek state go on as the first one did" {
    var tiny: Tiny = undefined;
    try tiny.init(small);
    defer tiny.deinit();
    var scope = try Scope.init(testing.allocator);
    defer scope.deinit();
    var model: engine_deepseek.Deepseek = .{ .gpa = testing.allocator, .exec = .{ .compute = &scope.engine }, .config = &tiny.config, .model = &tiny.model, .width = 4 };
    defer model.deinit();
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

    // The server feeds chunks and asks for the logits at the end.
    api.markRestore(mark, state);
    var at: usize = 9;
    while (at < prompt.len) : (at += 3) try api.advance(state, prompt[at..@min(prompt.len, at + 3)]);
    try api.finish(state);
    try testing.expectEqualSlices(f32, want, api.logits(state));
}
