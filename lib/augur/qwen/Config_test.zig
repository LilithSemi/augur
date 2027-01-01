const std = @import("std");
const Config = @import("Config.zig").Config;
const LayerKind = @import("Config.zig").LayerKind;

const testing = std.testing;

const group =
    \\"linear_attention","linear_attention","linear_attention","full_attention"
;

/// The text of `config.json` with the sizes of the real model. `types` is the layer list.
fn jsonWith(a: std.mem.Allocator, types: []const u8) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"architectures": ["Qwen4ExpForConditionalGeneration"], "text_config": {{
        \\"bos_token_id": 248044, "eos_token_id": 248044, "full_attention_interval": 4,
        \\"hc_count": 4, "hc_lowrank": 320, "head_dim": 256, "heads_per_ngram": 8,
        \\"hidden_size": 2560, "indexer_budget": 2048, "indexer_compress_ratio": 4,
        \\"indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4,
        \\"layer_types": [{s}],
        \\"linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,
        \\"linear_num_value_heads": 48, "linear_value_head_dim": 128,
        \\"make_ngram_vocab_size_divisible_by": 128,
        \\"moe_intermediate_size": 640,
        \\"mtp": {{"hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000}},
        \\"mtp_num_hidden_layers": 1, "ngram_size": 3, "ngram_vocab_size_base": 20000000,
        \\"num_attention_heads": 24, "num_experts": 512, "num_experts_per_tok": 10,
        \\"num_hidden_layers": 48, "num_key_value_heads": 2, "partial_rotary_factor": 0.25,
        \\"ple_conv_kernel_size": 4, "ple_embed_dim": 2560, "ple_layer_ids": [2],
        \\"rms_norm_eps": 1e-06,
        \\"rope_parameters": {{"mrope_interleaved": true, "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"}},
        \\"shared_expert_intermediate_size": 640, "split_ngram_parts": 128, "vocab_size": 248320
        \\}}, "vision_config": {{"depth": 27}}}}
    , .{types});
}

fn realTypes(a: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (0..12) |i| {
        if (i != 0) try out.append(a, ',');
        try out.appendSlice(a, group);
    }
    return out.toOwnedSlice(a);
}

test "the real config gives the sizes of the model" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try jsonWith(a, try realTypes(a));

    var c = try Config.fromJson(testing.allocator, text);
    defer c.deinit();
    try testing.expectEqual(@as(u32, 48), c.n_layers);
    try testing.expectEqual(@as(u32, 2560), c.hidden);
    try testing.expectEqual(@as(u32, 248320), c.vocab);
    try testing.expectEqual(@as(usize, 10240), c.residualWidth());
    try testing.expectEqual(@as(u32, 320), c.hyper_rank);
    try testing.expectEqual(@as(f32, 1e-6), c.norm_eps);
    try testing.expectEqual(@as(usize, 36), c.count(.delta_net));
    try testing.expectEqual(@as(usize, 12), c.count(.attention));
    for (0..48) |l| try testing.expectEqual(if (l % 4 == 3) LayerKind.attention else .delta_net, c.kindOf(l));

    try testing.expectEqual(@as(usize, 10240), c.delta.convChannels());
    try testing.expectEqual(@as(usize, 6144), c.delta.vWidth());
    try testing.expectEqual(@as(u32, 24), c.attention.n_heads);
    try testing.expectEqual(@as(usize, 6144), c.attention.qWidth());
    try testing.expectEqual(@as(usize, 512), c.attention.kvWidth());
    try testing.expectEqual(@as(usize, 640), c.attention.indexRows());
    try testing.expectEqual(@as(u32, 64), c.attention.rope_dim);
    try testing.expectEqual(@as(f32, 1e7), c.attention.rope_theta);
    try testing.expectEqual(@as(u32, 2048), c.attention.index_budget);
    try testing.expectEqual(@as(u32, 10), c.experts.per_token);
    try testing.expectEqual(@as(u32, 640), c.experts.hidden);
    try testing.expectEqual(@as(u32, 1), c.ngram.layer);
    try testing.expectEqual(@as(usize, 16), c.ngram.heads());
    try testing.expectEqual(@as(usize, 9), c.ngram.stateRows());
    try testing.expectEqual(@as(u32, 248044), c.eos_id);
}

test "a config with bad layers or sizes is refused with a clear error" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const real = try realTypes(a);
    const text = try jsonWith(a, real);

    try testing.expectError(error.LayerTypesLength, Config.fromJson(testing.allocator, try jsonWith(a, group)));
    const unknown = try std.mem.replaceOwned(u8, a, real, "\"full_attention\"", "\"sliding_attention\"");
    try testing.expectError(error.UnknownLayerType, Config.fromJson(testing.allocator, try jsonWith(a, unknown)));
    // Layer 0 would hold attention.
    const shifted = try std.mem.replaceOwned(u8, a, real, "\"linear_attention\"", "\"full_attention\"");
    try testing.expectError(error.LayerPattern, Config.fromJson(testing.allocator, try jsonWith(a, shifted)));

    const edits = [_]struct { anyerror, []const u8, []const u8 }{
        .{ error.HeadRatio, "\"linear_num_value_heads\": 48", "\"linear_num_value_heads\": 40" },
        .{ error.PleLayer, "\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [2, 3]" },
        .{ error.MissingField, "\"hc_count\": 4,", "" },
        .{ error.BadSize, "\"num_experts\": 512", "\"num_experts\": 0" },
        .{ error.BadSize, "\"partial_rotary_factor\": 0.25, \"rope_theta\"", "\"partial_rotary_factor\": 0.3, \"rope_theta\"" },
        .{ error.Unsupported, "\"layer_types\": [\"full_attention\"]", "\"layer_types\": [\"linear_attention\"]" },
    };
    for (edits) |edit| {
        const changed = try std.mem.replaceOwned(u8, a, text, edit[1], edit[2]);
        try testing.expect(!std.mem.eql(u8, changed, text));
        try testing.expectError(edit[0], Config.fromJson(testing.allocator, changed));
    }
    try testing.expectError(error.Malformed, Config.fromJson(testing.allocator, "[1, 2"));
}
