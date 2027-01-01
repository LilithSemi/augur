const std = @import("std");
const nemo = @import("NemoConfig.zig");

const NemoConfig = nemo.NemoConfig;

const params_json = @embedFile("testdata/nemo_params.json");

test "real params.json yields 72 sublayers in the expected kind counts" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqual(@as(usize, 72), cfg.kinds.len);
    try std.testing.expectEqual(@as(usize, 32), cfg.indicesOf(.gdp).len);
    try std.testing.expectEqual(@as(usize, 8), cfg.indicesOf(.sparse_attn).len);
    try std.testing.expectEqual(@as(usize, 28), cfg.indicesOf(.moe).len);
    try std.testing.expectEqual(@as(usize, 4), cfg.indicesOf(.dense).len);
}

test "sparse attention sublayers sit at the pattern positions" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqualSlices(u32, &.{ 5, 12, 21, 30, 39, 48, 57, 64 }, cfg.indicesOf(.sparse_attn));
}

test "dense ffn sublayers sit at the pattern positions" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 69, 71 }, cfg.indicesOf(.dense));
}

test "moe sublayers sit at the pattern positions" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqualSlices(u32, &.{
        6,  8,  10, 13, 15, 17, 19, 22, 24, 26, 28, 31, 33, 35, 37, 40,
        42, 44, 46, 49, 51, 53, 55, 58, 60, 62, 65, 67,
    }, cfg.indicesOf(.moe));
}

test "gdp sublayers sit at the pattern positions" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqualSlices(u32, &.{
        0,  2,  4,  7,  9,  11, 14, 16, 18, 20, 23, 25, 27, 29, 32, 34,
        36, 38, 41, 43, 45, 47, 50, 52, 54, 56, 59, 61, 63, 66, 68, 70,
    }, cfg.indicesOf(.gdp));
}

test "moe sublayers read tensors from the preceding mixer" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqual(@as(u32, 5), cfg.checkpoint_layer[6]);
    try std.testing.expectEqual(@as(u32, 7), cfg.checkpoint_layer[8]);
    try std.testing.expectEqual(@as(u32, 12), cfg.checkpoint_layer[13]);
    try std.testing.expectEqual(@as(u32, 5), cfg.checkpoint_layer[5]);
    try std.testing.expectEqual(@as(u32, 1), cfg.checkpoint_layer[1]);
}

test "real params.json dimensions" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqual(@as(u32, 72), cfg.n_layers);
    try std.testing.expectEqual(@as(u32, 3072), cfg.dim);
    try std.testing.expectEqual(@as(u32, 12288), cfg.ffn_hidden_dim);
    try std.testing.expectEqual(@as(u32, 16), cfg.n_heads);
    try std.testing.expectEqual(@as(u32, 1), cfg.n_kv_heads);
    try std.testing.expectEqual(@as(u32, 256), cfg.head_dim);
    try std.testing.expectEqual(@as(u32, 262144), cfg.vocab_size);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-5), cfg.norm_eps, 1e-10);

    try std.testing.expectEqual(@as(u32, 24), cfg.gdp.n_qk_heads);
    try std.testing.expectEqual(@as(u32, 24), cfg.gdp.n_v_heads);
    try std.testing.expectEqual(@as(u32, 128), cfg.gdp.qk_head_dim);
    try std.testing.expectEqual(@as(u32, 64), cfg.gdp.v_head_dim);
    try std.testing.expectEqual(@as(u32, 4), cfg.gdp.conv_kernel_size);
    try std.testing.expectEqual(@as(u32, 3), cfg.gdp.num_householder);

    try std.testing.expectEqual(@as(u32, 512), cfg.moe.num_experts);
    try std.testing.expectEqual(@as(u32, 10), cfg.moe.num_experts_per_tok);
    try std.testing.expectEqual(@as(u32, 1), cfg.moe.num_shared_experts);
    try std.testing.expectEqual(@as(u32, 4096), cfg.moe.expert_hidden_dim);
    try std.testing.expectEqual(@as(u32, 768), cfg.moe.expert_latent_dim);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16), cfg.moe.routed_scale, 1e-6);

    try std.testing.expectEqual(@as(u32, 2048), cfg.dsa.topk);
    try std.testing.expectEqual(@as(u32, 4), cfg.dsa.n_heads);
    try std.testing.expectEqual(@as(u32, 128), cfg.dsa.head_dim);

    try std.testing.expectEqual(@as(u32, 1), cfg.mtp.n_layers);
    try std.testing.expectEqual(@as(u32, 3), cfg.mtp.depth);
}

fn replaced(allocator: std.mem.Allocator, needle: []const u8, replacement: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, allocator, params_json, needle, replacement);
}

test "an unknown pattern letter is rejected" {
    const bad = try replaced(std.testing.allocator, "\"hybrid_layer_pattern\": \"M", "\"hybrid_layer_pattern\": \"Q");
    defer std.testing.allocator.free(bad);

    try std.testing.expectError(error.UnknownSublayer, NemoConfig.fromParams(std.testing.allocator, bad));
}

test "a pattern length that differs from n_layers is rejected" {
    const bad = try replaced(std.testing.allocator, "\"n_layers\": 72,", "\"n_layers\": 71,");
    defer std.testing.allocator.free(bad);

    try std.testing.expectError(error.PatternLength, NemoConfig.fromParams(std.testing.allocator, bad));
}

test "truncated json is rejected" {
    try std.testing.expectError(error.Malformed, NemoConfig.fromParams(std.testing.allocator, params_json[0 .. params_json.len / 2]));
}

test "a missing field is rejected" {
    const bad = try replaced(std.testing.allocator, "\"norm_eps\": 1e-05,", "");
    defer std.testing.allocator.free(bad);

    try std.testing.expectError(error.MissingField, NemoConfig.fromParams(std.testing.allocator, bad));
}

test "a deliberately wrong expectation does not match the helper" {
    var cfg = try NemoConfig.fromParams(std.testing.allocator, params_json);
    defer cfg.deinit();

    const wrong = [_]u32{ 5, 12, 21, 30, 39, 48, 57, 65 };
    try std.testing.expect(!std.mem.eql(u32, &wrong, cfg.indicesOf(.sparse_attn)));
    try std.testing.expect(std.mem.eql(u32, &.{ 5, 12, 21, 30, 39, 48, 57, 64 }, cfg.indicesOf(.sparse_attn)));
}

test "isParams accepts the nemo params and refuses other json" {
    try std.testing.expect(NemoConfig.isParams(params_json));
    try std.testing.expect(!NemoConfig.isParams("{\"dim\": 3072}"));
    try std.testing.expect(!NemoConfig.isParams(""));
}
