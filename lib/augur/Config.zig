const std = @import("std");
const weights = @import("augur-weights");
const gguf = weights.gguf;
const Value = weights.gguf_value.Value;
const Array = weights.gguf_value.Array;

pub const Error = error{ MissingKey, Malformed, UnsupportedArchitecture, OutOfMemory };

pub const AttentionKind = enum { linear, sparse };

pub const MlpKind = enum { dense, sparse };

pub const Attention = struct {
    head_count: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    key_length: u32,
    value_length: u32,
    key_length_mla: u32,
    value_length_mla: u32,
    rms_eps: f32,
    eps: f32,
};

pub const Indexer = struct {
    head_count: u32,
    key_length: u32,
    top_k: u32,
    kpool: u32,
};

pub const Kda = struct {
    head_dim: u32,
    gate_lower_bound: f32,
    conv_kernel: u32,
};

pub const Moe = struct {
    expert_count: u32,
    used_count: u32,
    shared_count: u32,
    group_count: u32,
    group_used_count: u32,
    gating_func: u32,
    feed_forward_length: u32,
    shared_feed_forward_length: u32,
    weights_scale: f32,
    weights_norm: bool,
    leading_dense_blocks: u32,
};

pub const HyperConnection = struct {
    streams: u32,
    epsilon: f32,
    sinkhorn_iterations: u32,
};

pub const Config = struct {
    allocator: std.mem.Allocator,
    architecture: []const u8,
    block_count: u32,
    context_length: u64,
    embedding_length: u32,
    feed_forward_length: u32,
    vocab_size: u32,
    nextn_predict_layers: u32,
    rope_dimension_count: u32,

    attention: Attention,
    indexer: Indexer,
    kda: Kda,
    moe: Moe,
    hyper_connection: HyperConnection,

    attention_kinds: []const AttentionKind,
    mlp_kinds: []const MlpKind,
    swiglu_clamp_exp: []const f32,
    swiglu_clamp_shexp: []const f32,

    pub fn fromGguf(allocator: std.mem.Allocator, file: *const gguf.File) Error!Config {
        return fromSource(allocator, gguf.File, file);
    }

    /// Same as `fromGguf`, over an already opened `Store` rather than a single `gguf.File`.
    /// A `Store` may span several shards, which is how a real checkpoint splits its weights.
    pub fn fromStore(allocator: std.mem.Allocator, store: *const weights.Store) Error!Config {
        return fromSource(allocator, weights.Store, store);
    }

    fn fromSource(allocator: std.mem.Allocator, comptime Source: type, file: *const Source) Error!Config {
        const arch_value = file.metadata("general.architecture") orelse return error.MissingKey;
        const arch = arch_value.asString() orelse return error.Malformed;
        var keys = Keys(Source){ .file = file, .arch = arch };

        const block_count = try keys.requiredU32("block_count");
        if (block_count == 0 or block_count > max_blocks) return error.Malformed;
        const embedding_length = try keys.requiredU32("embedding_length");
        const vocab_size = try keys.requiredU32("vocab_size");
        const head_count = try keys.requiredU32("attention.head_count");

        const leading_dense_blocks = try keys.optionalU32("leading_dense_block_count");

        var attention_kinds = try allocator.alloc(AttentionKind, block_count);
        errdefer allocator.free(attention_kinds);
        if (try keys.array("attention.head_count_kv", block_count)) |kv| {
            // A KV head count of zero means the layer keeps no KV cache, which is how the
            // checkpoint marks a linear attention layer.
            for (0..block_count) |i| {
                const heads = kv.elem(u64, i) orelse return error.Malformed;
                attention_kinds[i] = if (heads == 0) .linear else .sparse;
            }
        } else {
            @memset(attention_kinds, .sparse);
        }

        // Derived, not stored. A reader looking for a key will not find one.
        var mlp_kinds = try allocator.alloc(MlpKind, block_count);
        errdefer allocator.free(mlp_kinds);
        for (0..block_count) |i| {
            mlp_kinds[i] = if (i < leading_dense_blocks) .dense else .sparse;
        }

        const swiglu_clamp_exp = try keys.floatArray(allocator, "swiglu_clamp_exp", block_count);
        errdefer allocator.free(swiglu_clamp_exp);
        const swiglu_clamp_shexp = try keys.floatArray(allocator, "swiglu_clamp_shexp", block_count);
        errdefer allocator.free(swiglu_clamp_shexp);

        return Config{
            .allocator = allocator,
            .architecture = arch,
            .block_count = block_count,
            .context_length = try keys.optionalU64("context_length"),
            .embedding_length = embedding_length,
            .feed_forward_length = try keys.optionalU32("feed_forward_length"),
            .vocab_size = vocab_size,
            .nextn_predict_layers = try keys.optionalU32("nextn_predict_layers"),
            .rope_dimension_count = try keys.optionalU32("rope.dimension_count"),
            .attention = .{
                .head_count = head_count,
                .q_lora_rank = try keys.optionalU32("attention.q_lora_rank"),
                .kv_lora_rank = try keys.optionalU32("attention.kv_lora_rank"),
                .key_length = try keys.optionalU32("attention.key_length"),
                .value_length = try keys.optionalU32("attention.value_length"),
                .key_length_mla = try keys.optionalU32("attention.key_length_mla"),
                .value_length_mla = try keys.optionalU32("attention.value_length_mla"),
                .rms_eps = try keys.optionalF32("attention.layer_norm_rms_epsilon"),
                .eps = try keys.optionalF32("attention.layer_norm_epsilon"),
            },
            .indexer = .{
                .head_count = try keys.optionalU32("attention.indexer.head_count"),
                .key_length = try keys.optionalU32("attention.indexer.key_length"),
                .top_k = try keys.optionalU32("attention.indexer.top_k"),
                .kpool = try keys.optionalU32("attention.indexer.kpool"),
            },
            .kda = .{
                .head_dim = try keys.optionalU32("kda.head_dim"),
                .gate_lower_bound = try keys.optionalF32("kda.gate_lower_bound"),
                .conv_kernel = try keys.optionalU32("ssm.conv_kernel"),
            },
            .moe = .{
                .expert_count = try keys.optionalU32("expert_count"),
                .used_count = try keys.optionalU32("expert_used_count"),
                .shared_count = try keys.optionalU32("expert_shared_count"),
                .group_count = try keys.optionalU32("expert_group_count"),
                .group_used_count = try keys.optionalU32("expert_group_used_count"),
                .gating_func = try keys.optionalU32("expert_gating_func"),
                .feed_forward_length = try keys.optionalU32("expert_feed_forward_length"),
                .shared_feed_forward_length = try keys.optionalU32("expert_shared_feed_forward_length"),
                .weights_scale = try keys.optionalF32("expert_weights_scale"),
                .weights_norm = try keys.optionalBool("expert_weights_norm"),
                .leading_dense_blocks = leading_dense_blocks,
            },
            .hyper_connection = .{
                .streams = try keys.optionalU32("hyper_connection.count"),
                .epsilon = try keys.optionalF32("hyper_connection.epsilon"),
                .sinkhorn_iterations = try keys.optionalU32("hyper_connection.sinkhorn_iterations"),
            },
            .attention_kinds = attention_kinds,
            .mlp_kinds = mlp_kinds,
            .swiglu_clamp_exp = swiglu_clamp_exp,
            .swiglu_clamp_shexp = swiglu_clamp_shexp,
        };
    }

    pub fn deinit(self: *Config) void {
        self.allocator.free(self.attention_kinds);
        self.allocator.free(self.mlp_kinds);
        self.allocator.free(self.swiglu_clamp_exp);
        self.allocator.free(self.swiglu_clamp_shexp);
    }

    pub fn attentionAt(self: Config, block: usize) Error!AttentionKind {
        if (block >= self.attention_kinds.len) return error.Malformed;
        return self.attention_kinds[block];
    }

    pub fn mlpAt(self: Config, block: usize) Error!MlpKind {
        if (block >= self.mlp_kinds.len) return error.Malformed;
        return self.mlp_kinds[block];
    }

    pub fn countAttention(self: Config, kind: AttentionKind) usize {
        var count: usize = 0;
        for (self.attention_kinds) |k| {
            if (k == kind) count += 1;
        }
        return count;
    }
};

fn makeKey(buf: *[128]u8, arch: []const u8, suffix: []const u8) Error![]const u8 {
    const needed = arch.len + 1 + suffix.len;
    if (needed > buf.len) @panic("key too long for buffer");

    var pos: usize = 0;
    @memcpy(buf[pos..][0..arch.len], arch);
    pos += arch.len;
    buf[pos] = '.';
    pos += 1;
    @memcpy(buf[pos..][0..suffix.len], suffix);
    pos += suffix.len;

    return buf[0..pos];
}

test "minimal config with only required keys" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 1 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectEqual(@as(u32, 1), config.block_count);
    try std.testing.expectEqual(@as(u32, 4096), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 154880), config.vocab_size);
    try std.testing.expectEqual(@as(u64, 0), config.context_length);
    try std.testing.expectEqual(@as(u32, 0), config.feed_forward_length);
}

test "full config reads every scalar exactly" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 46 } },
            .{ "glm5next.context_length", Value{ .u64 = 1048576 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.feed_forward_length", Value{ .u32 = 12288 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.attention.q_lora_rank", Value{ .u32 = 1536 } },
            .{ "glm5next.attention.kv_lora_rank", Value{ .u32 = 512 } },
            .{ "glm5next.attention.key_length", Value{ .u32 = 512 } },
            .{ "glm5next.attention.value_length", Value{ .u32 = 512 } },
            .{ "glm5next.attention.key_length_mla", Value{ .u32 = 256 } },
            .{ "glm5next.attention.value_length_mla", Value{ .u32 = 256 } },
            .{ "glm5next.attention.layer_norm_rms_epsilon", Value{ .f32 = 1e-05 } },
            .{ "glm5next.attention.layer_norm_epsilon", Value{ .f32 = 1e-06 } },
            .{ "glm5next.attention.indexer.head_count", Value{ .u32 = 32 } },
            .{ "glm5next.attention.indexer.key_length", Value{ .u32 = 128 } },
            .{ "glm5next.attention.indexer.top_k", Value{ .u32 = 2048 } },
            .{ "glm5next.attention.indexer.kpool", Value{ .u32 = 4 } },
            .{ "glm5next.rope.dimension_count", Value{ .u32 = 0 } },
            .{ "glm5next.ssm.conv_kernel", Value{ .u32 = 4 } },
            .{ "glm5next.kda.head_dim", Value{ .u32 = 128 } },
            .{ "glm5next.kda.gate_lower_bound", Value{ .f32 = -5.0 } },
            .{ "glm5next.expert_count", Value{ .u32 = 288 } },
            .{ "glm5next.expert_used_count", Value{ .u32 = 8 } },
            .{ "glm5next.expert_shared_count", Value{ .u32 = 1 } },
            .{ "glm5next.expert_group_count", Value{ .u32 = 1 } },
            .{ "glm5next.expert_group_used_count", Value{ .u32 = 1 } },
            .{ "glm5next.expert_gating_func", Value{ .u32 = 2 } },
            .{ "glm5next.expert_feed_forward_length", Value{ .u32 = 2048 } },
            .{ "glm5next.expert_shared_feed_forward_length", Value{ .u32 = 2048 } },
            .{ "glm5next.expert_weights_scale", Value{ .f32 = 2.5 } },
            .{ "glm5next.expert_weights_norm", Value{ .bool = true } },
            .{ "glm5next.leading_dense_block_count", Value{ .u32 = 3 } },
            .{ "glm5next.nextn_predict_layers", Value{ .u32 = 1 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectEqual(@as(u32, 46), config.block_count);
    try std.testing.expectEqual(@as(u64, 1048576), config.context_length);
    try std.testing.expectEqual(@as(u32, 4096), config.embedding_length);
    try std.testing.expectEqual(@as(u32, 12288), config.feed_forward_length);
    try std.testing.expectEqual(@as(u32, 154880), config.vocab_size);
    try std.testing.expectEqual(@as(u32, 64), config.attention.head_count);
    try std.testing.expectEqual(@as(u32, 1536), config.attention.q_lora_rank);
    try std.testing.expectEqual(@as(u32, 512), config.attention.kv_lora_rank);
    try std.testing.expectEqual(@as(u32, 512), config.attention.key_length);
    try std.testing.expectEqual(@as(u32, 512), config.attention.value_length);
    try std.testing.expectEqual(@as(u32, 256), config.attention.key_length_mla);
    try std.testing.expectEqual(@as(u32, 256), config.attention.value_length_mla);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-05), config.attention.rms_eps, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-06), config.attention.eps, 1e-13);
    try std.testing.expectEqual(@as(u32, 32), config.indexer.head_count);
    try std.testing.expectEqual(@as(u32, 128), config.indexer.key_length);
    try std.testing.expectEqual(@as(u32, 2048), config.indexer.top_k);
    try std.testing.expectEqual(@as(u32, 4), config.indexer.kpool);
    try std.testing.expectEqual(@as(u32, 0), config.rope_dimension_count);
    try std.testing.expectEqual(@as(u32, 4), config.kda.conv_kernel);
    try std.testing.expectEqual(@as(u32, 128), config.kda.head_dim);
    try std.testing.expectApproxEqAbs(@as(f32, -5.0), config.kda.gate_lower_bound, 1e-12);
    try std.testing.expectEqual(@as(u32, 288), config.moe.expert_count);
    try std.testing.expectEqual(@as(u32, 8), config.moe.used_count);
    try std.testing.expectEqual(@as(u32, 1), config.moe.shared_count);
    try std.testing.expectEqual(@as(u32, 1), config.moe.group_count);
    try std.testing.expectEqual(@as(u32, 1), config.moe.group_used_count);
    try std.testing.expectEqual(@as(u32, 2), config.moe.gating_func);
    try std.testing.expectEqual(@as(u32, 2048), config.moe.feed_forward_length);
    try std.testing.expectEqual(@as(u32, 2048), config.moe.shared_feed_forward_length);
    try std.testing.expectApproxEqAbs(@as(f32, 2.5), config.moe.weights_scale, 1e-12);
    try std.testing.expectEqual(true, config.moe.weights_norm);
    try std.testing.expectEqual(@as(u32, 3), config.moe.leading_dense_blocks);
    try std.testing.expectEqual(@as(u32, 1), config.nextn_predict_layers);
}

test "attention_kinds from head_count_kv array" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const hc_kv = [_]i32{ 0, 0, 0, 1, 0, 0, 0, 1 };
    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 8 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.attention.head_count_kv", gguf.I32Array{ .items = &hc_kv } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectEqual(AttentionKind.linear, config.attention_kinds[0]);
    try std.testing.expectEqual(AttentionKind.linear, config.attention_kinds[1]);
    try std.testing.expectEqual(AttentionKind.linear, config.attention_kinds[2]);
    try std.testing.expectEqual(AttentionKind.sparse, config.attention_kinds[3]);
    try std.testing.expectEqual(AttentionKind.linear, config.attention_kinds[4]);
    try std.testing.expectEqual(AttentionKind.linear, config.attention_kinds[5]);
    try std.testing.expectEqual(AttentionKind.linear, config.attention_kinds[6]);
    try std.testing.expectEqual(AttentionKind.sparse, config.attention_kinds[7]);

    try std.testing.expectEqual(@as(usize, 2), config.countAttention(.sparse));
    try std.testing.expectEqual(@as(usize, 6), config.countAttention(.linear));
}

test "missing head_count_kv makes every block sparse" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 4 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    for (0..4) |i| {
        try std.testing.expectEqual(AttentionKind.sparse, config.attention_kinds[i]);
    }
}

test "mlp_kinds with leading_dense_blocks" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 8 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.leading_dense_block_count", Value{ .u32 = 3 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectEqual(MlpKind.dense, config.mlp_kinds[0]);
    try std.testing.expectEqual(MlpKind.dense, config.mlp_kinds[1]);
    try std.testing.expectEqual(MlpKind.dense, config.mlp_kinds[2]);
    try std.testing.expectEqual(MlpKind.sparse, config.mlp_kinds[3]);
    try std.testing.expectEqual(MlpKind.sparse, config.mlp_kinds[4]);
    try std.testing.expectEqual(MlpKind.sparse, config.mlp_kinds[5]);
    try std.testing.expectEqual(MlpKind.sparse, config.mlp_kinds[6]);
    try std.testing.expectEqual(MlpKind.sparse, config.mlp_kinds[7]);
}

test "leading_dense_blocks zero and at_or_above block_count" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 8 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.leading_dense_block_count", Value{ .u32 = 0 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    for (0..8) |i| {
        try std.testing.expectEqual(MlpKind.sparse, config.mlp_kinds[i]);
    }

    builder.buf.clearRetainingCapacity();
    builder.type_fields.clearRetainingCapacity();
    builder.offset_fields.clearRetainingCapacity();
    builder.dim_count_fields.clearRetainingCapacity();

    const bytes2 = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 8 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.leading_dense_block_count", Value{ .u32 = 8 } },
        },
        .{},
    );

    var file2 = try gguf.File.parse(std.testing.allocator, bytes2);
    defer file2.deinit();

    var config2 = try Config.fromGguf(std.testing.allocator, &file2);
    defer config2.deinit();

    for (0..8) |i| {
        try std.testing.expectEqual(MlpKind.dense, config2.mlp_kinds[i]);
    }
}

test "missing required key error" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.MissingKey, Config.fromGguf(std.testing.allocator, &file));

    builder.buf.clearRetainingCapacity();
    builder.type_fields.clearRetainingCapacity();
    builder.offset_fields.clearRetainingCapacity();
    builder.dim_count_fields.clearRetainingCapacity();

    const bytes2 = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 1 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file2 = try gguf.File.parse(std.testing.allocator, bytes2);
    defer file2.deinit();

    try std.testing.expectError(error.MissingKey, Config.fromGguf(std.testing.allocator, &file2));

    builder.buf.clearRetainingCapacity();
    builder.type_fields.clearRetainingCapacity();
    builder.offset_fields.clearRetainingCapacity();
    builder.dim_count_fields.clearRetainingCapacity();

    const bytes3 = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 1 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file3 = try gguf.File.parse(std.testing.allocator, bytes3);
    defer file3.deinit();

    try std.testing.expectError(error.MissingKey, Config.fromGguf(std.testing.allocator, &file3));

    builder.buf.clearRetainingCapacity();
    builder.type_fields.clearRetainingCapacity();
    builder.offset_fields.clearRetainingCapacity();
    builder.dim_count_fields.clearRetainingCapacity();

    const bytes4 = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 1 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
        },
        .{},
    );

    var file4 = try gguf.File.parse(std.testing.allocator, bytes4);
    defer file4.deinit();

    try std.testing.expectError(error.MissingKey, Config.fromGguf(std.testing.allocator, &file4));
}

test "head_count_kv wrong length is malformed" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const hc_kv = [_]i32{ 1, 1 };
    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 8 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.attention.head_count_kv", gguf.I32Array{ .items = &hc_kv } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.Malformed, Config.fromGguf(std.testing.allocator, &file));
}

test "swiglu_clamp arrays wrong length" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const exp_arr = [_]i32{ 10, 10 };
    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 8 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.swiglu_clamp_exp", gguf.I32Array{ .items = &exp_arr } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.Malformed, Config.fromGguf(std.testing.allocator, &file));
}

test "block_count zero and above 1024 is malformed" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 0 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.Malformed, Config.fromGguf(std.testing.allocator, &file));

    builder.buf.clearRetainingCapacity();
    builder.type_fields.clearRetainingCapacity();
    builder.offset_fields.clearRetainingCapacity();
    builder.dim_count_fields.clearRetainingCapacity();

    const bytes2 = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 2000 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file2 = try gguf.File.parse(std.testing.allocator, bytes2);
    defer file2.deinit();

    try std.testing.expectError(error.Malformed, Config.fromGguf(std.testing.allocator, &file2));
}

test "attentionAt and mlpAt past end" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 4 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectError(error.Malformed, config.attentionAt(4));
    try std.testing.expectError(error.Malformed, config.mlpAt(4));
}

test "integer widths not assumed" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 1 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4096 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 154880 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 64 } },
            .{ "glm5next.expert_count", Value{ .i32 = 288 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectEqual(@as(u32, 288), config.moe.expert_count);
}

test "architecture prefix from file" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "llama" } },
            .{ "llama.block_count", Value{ .u32 = 1 } },
            .{ "llama.embedding_length", Value{ .u32 = 4096 } },
            .{ "llama.vocab_size", Value{ .u32 = 32000 } },
            .{ "llama.attention.head_count", Value{ .u32 = 32 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var config = try Config.fromGguf(std.testing.allocator, &file);
    defer config.deinit();

    try std.testing.expectEqualStrings("llama", config.architecture);
    try std.testing.expectEqual(@as(u32, 1), config.block_count);
}

/// A bound on how many blocks a config may declare, so a corrupt count cannot drive a huge
/// allocation.
const max_blocks = 1024;

/// Reads architecture-prefixed metadata. Every model key is `<architecture>.<suffix>`, so the
/// prefix comes from the file and is never hardcoded. Generic over the metadata source so the
/// same reader works over a single `gguf.File` or a multi shard `Store`.
fn Keys(comptime Source: type) type {
    return struct {
        file: *const Source,
        arch: []const u8,
        buf: [128]u8 = undefined,

        const Self = @This();

        fn get(self: *Self, suffix: []const u8) ?Value {
            // A suffix long enough to overflow this is a bug in the caller, not bad input.
            std.debug.assert(self.arch.len + 1 + suffix.len <= self.buf.len);
            const key = std.fmt.bufPrint(&self.buf, "{s}.{s}", .{ self.arch, suffix }) catch unreachable;
            return self.file.metadata(key);
        }

        fn requiredU32(self: *Self, suffix: []const u8) Error!u32 {
            const value = self.get(suffix) orelse return error.MissingKey;
            return narrow(value);
        }

        fn optionalU32(self: *Self, suffix: []const u8) Error!u32 {
            const value = self.get(suffix) orelse return 0;
            return narrow(value);
        }

        fn optionalU64(self: *Self, suffix: []const u8) Error!u64 {
            const value = self.get(suffix) orelse return 0;
            return value.asU64() orelse error.Malformed;
        }

        fn optionalF32(self: *Self, suffix: []const u8) Error!f32 {
            const value = self.get(suffix) orelse return 0;
            return @floatCast(value.asF64() orelse return error.Malformed);
        }

        fn optionalBool(self: *Self, suffix: []const u8) Error!bool {
            const value = self.get(suffix) orelse return false;
            return value.asBool() orelse error.Malformed;
        }

        /// An array that must have exactly `expected` entries when present.
        fn array(self: *Self, suffix: []const u8, expected: usize) Error!?Array {
            const value = self.get(suffix) orelse return null;
            const found = value.asArray() orelse return error.Malformed;
            if (found.count != expected) return error.Malformed;
            return found;
        }

        fn floatArray(self: *Self, allocator: std.mem.Allocator, suffix: []const u8, expected: usize) Error![]f32 {
            const out = try allocator.alloc(f32, expected);
            errdefer allocator.free(out);
            if (try self.array(suffix, expected)) |found| {
                for (0..expected) |i| {
                    out[i] = @floatCast(found.elem(f64, i) orelse return error.Malformed);
                }
            } else {
                @memset(out, 0);
            }
            return out;
        }

        fn narrow(value: Value) Error!u32 {
            const raw = value.asU64() orelse return error.Malformed;
            return std.math.cast(u32, raw) orelse error.Malformed;
        }
    };
}
