//! A small model with the shape of the real one, for tests.

const std = @import("std");
const Config = @import("Config.zig").Config;

pub const json =
    \\{"text_config": {
    \\"eos_token_id": 7, "full_attention_interval": 4,
    \\"hc_count": 4, "hc_lowrank": 4, "head_dim": 8, "heads_per_ngram": 2,
    \\"hidden_size": 8, "indexer_budget": 8, "indexer_compress_ratio": 4,
    \\"indexer_head_dim": 4, "indexer_n_heads": 4,
    \\"layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    \\"linear_conv_kernel_dim": 4, "linear_key_head_dim": 4, "linear_num_key_heads": 2,
    \\"linear_num_value_heads": 4, "linear_value_head_dim": 4,
    \\"make_ngram_vocab_size_divisible_by": 8, "moe_intermediate_size": 6,
    \\"mtp": {"layer_types": ["full_attention"]}, "mtp_num_hidden_layers": 1,
    \\"ngram_size": 3, "ngram_vocab_size_base": 50,
    \\"num_attention_heads": 4, "num_experts": 4, "num_experts_per_tok": 2,
    \\"num_hidden_layers": 4, "num_key_value_heads": 2,
    \\"ple_conv_kernel_size": 4, "ple_embed_dim": 8, "ple_layer_ids": [2], "rms_norm_eps": 1e-06,
    \\"rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000.0},
    \\"shared_expert_intermediate_size": 6, "split_ngram_parts": 2, "vocab_size": 40}}
;

pub fn config(gpa: std.mem.Allocator) !Config {
    return Config.fromJson(gpa, json);
}
