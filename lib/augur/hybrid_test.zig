const std = @import("std");
const augur_weights = @import("augur-weights");
const block = @import("block.zig");
const Context = @import("Context.zig").Context;
const kda = @import("kda.zig");
const mla = @import("mla.zig");
const indexer = @import("indexer.zig");
const hybrid = @import("hybrid.zig");

const Tensor = augur_weights.Tensor;

const fixture_text = @embedFile("testdata/hybrid_ref.json");

fn parseF32(hex_str: []const u8) !f32 {
    return @floatCast(try std.fmt.parseFloat(f64, std.mem.trim(u8, hex_str, " \r")));
}

fn parseJsonArray(comptime T: type, obj: std.json.ObjectMap, key: []const u8, allocator: std.mem.Allocator) ![]T {
    const arr = (obj.get(key) orelse return error.MissingKey).array;
    const result = try allocator.alloc(T, arr.items.len);

    for (arr.items, 0..) |item, i| {
        if (T == f32) {
            result[i] = try parseF32(item.string);
        } else if (T == u32) {
            result[i] = @intCast(item.integer);
        } else if (T == i32) {
            result[i] = @intCast(item.integer);
        } else {
            @compileError("unsupported type");
        }
    }
    return result;
}

fn getU32(obj: std.json.ObjectMap, key: []const u8) !u32 {
    return @intCast((obj.get(key) orelse return error.MissingKey).integer);
}

fn getF32(obj: std.json.ObjectMap, key: []const u8) !f32 {
    return parseF32((obj.get(key) orelse return error.MissingKey).string);
}

fn expectVectorClose(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);

    for (expected, actual, 0..) |want, got, i| {
        const diff = @abs(want - got);
        const threshold = @max(1e-4 * @abs(want), 1e-5);
        if (diff <= threshold) continue;
        std.debug.print(
            "element {d}: expected {d} got {d}, diff {d} exceeds {d}\n",
            .{ i, want, got, diff, threshold },
        );
        return error.TestExpectedEqual;
    }
}

// Loads the two layer hybrid fixture and builds every hybrid.zig type it names,
// tracking every heap allocation it makes so deinit can undo them.
pub const Fixture = struct {
    parsed: std.json.Parsed(std.json.Value),
    owned_f32: std.ArrayList([]f32),
    owned_u64: std.ArrayList([]u64),

    hidden: u32,
    vocab: u32,
    streams: u32,

    embed: []f32,
    embed_dims: []const u64,
    final_norm: []f32,
    lm_head: []f32,
    lm_head_dims: []const u64,
    layers: []hybrid.Layer,

    tokens: []u32,
    steps: std.json.Array,

    fn ownF32(self: *Fixture, allocator: std.mem.Allocator, slice: []f32) !void {
        try self.owned_f32.append(allocator, slice);
    }

    fn dims(self: *Fixture, allocator: std.mem.Allocator, values: []const u64) ![]const u64 {
        const buf = try allocator.alloc(u64, values.len);
        @memcpy(buf, values);
        try self.owned_u64.append(allocator, buf);
        return buf;
    }

    fn arr(self: *Fixture, allocator: std.mem.Allocator, obj: std.json.ObjectMap, key: []const u8) ![]f32 {
        const slice = try parseJsonArray(f32, obj, key, allocator);
        try self.ownF32(allocator, slice);
        return slice;
    }

    pub fn load(allocator: std.mem.Allocator) !Fixture {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, fixture_text, .{});
        errdefer parsed.deinit();

        const root = parsed.value.object;

        var self = Fixture{
            .parsed = parsed,
            .owned_f32 = .empty,
            .owned_u64 = .empty,
            .hidden = try getU32(root, "hidden"),
            .vocab = try getU32(root, "vocab"),
            .streams = try getU32(root, "streams"),
            .embed = undefined,
            .embed_dims = undefined,
            .final_norm = undefined,
            .lm_head = undefined,
            .lm_head_dims = undefined,
            .layers = undefined,
            .tokens = undefined,
            .steps = root.get("steps").?.array,
        };
        errdefer self.owned_f32.deinit(allocator);
        errdefer self.owned_u64.deinit(allocator);

        const hidden = self.hidden;
        const hidden64: u64 = hidden;

        const norm_eps = try getF32(root, "norm_eps");
        const swiglu_limit = try getF32(root, "swiglu_limit");

        self.embed = try self.arr(allocator, root, "embed");
        self.embed_dims = try self.dims(allocator, &.{ @as(u64, self.vocab), hidden64 });
        self.final_norm = try self.arr(allocator, root, "final_norm");
        self.lm_head = try self.arr(allocator, root, "lm_head");
        self.lm_head_dims = try self.dims(allocator, &.{ @as(u64, self.vocab), hidden64 });
        self.tokens = try parseJsonArray(u32, root, "tokens", allocator);

        const kda_obj = root.get("kda").?.object;
        const kda_heads = try getU32(kda_obj, "heads");
        const kda_head_dim = try getU32(kda_obj, "head_dim");
        const kda_conv_kernel = try getU32(kda_obj, "conv_kernel");
        const kda_shape = kda.Shape{
            .hidden = hidden,
            .heads = kda_heads,
            .head_dim = kda_head_dim,
            .conv_kernel = kda_conv_kernel,
            .eps = norm_eps,
            .lower_bound = try getF32(kda_obj, "lower_bound"),
        };

        // The fixture ships one fused in_proj and one fused conv, matching the
        // real checkpoint's separate q/k/v/beta/f_a/g_a and per-gate conv tensors
        // only once split by row. See kda_test.zig for the same layout.
        const heads_us: usize = kda_heads;
        const head_dim_us: usize = kda_head_dim;
        const conv_kernel_us: usize = kda_conv_kernel;
        const hidden_us: usize = hidden;
        const p_us: usize = heads_us * head_dim_us;

        const kda_in_proj = try self.arr(allocator, root, "l0_in_proj");
        const kda_f_b = try self.arr(allocator, root, "l0_f_b");
        const kda_g_b = try self.arr(allocator, root, "l0_g_b");
        const kda_conv = try self.arr(allocator, root, "l0_conv");

        const w_q_data = kda_in_proj[0 .. p_us * hidden_us];
        const w_k_data = kda_in_proj[p_us * hidden_us .. 2 * p_us * hidden_us];
        const w_v_data = kda_in_proj[2 * p_us * hidden_us .. 3 * p_us * hidden_us];
        const w_beta_data = kda_in_proj[3 * p_us * hidden_us .. (3 * p_us + heads_us) * hidden_us];
        const w_f_a_data = kda_in_proj[(3 * p_us + heads_us) * hidden_us .. (3 * p_us + heads_us + head_dim_us) * hidden_us];
        const w_g_a_data = kda_in_proj[(3 * p_us + heads_us + head_dim_us) * hidden_us .. (3 * p_us + heads_us + 2 * head_dim_us) * hidden_us];

        const conv_q_data = kda_conv[0 .. p_us * conv_kernel_us];
        const conv_k_data = kda_conv[p_us * conv_kernel_us .. 2 * p_us * conv_kernel_us];
        const conv_v_data = kda_conv[2 * p_us * conv_kernel_us .. 3 * p_us * conv_kernel_us];

        const w_p_dims = try self.dims(allocator, &.{ @as(u64, p_us), hidden64 });
        const w_beta_dims = try self.dims(allocator, &.{ @as(u64, heads_us), hidden64 });
        const w_a_dims = try self.dims(allocator, &.{ @as(u64, head_dim_us), hidden64 });
        const w_fgb_dims = try self.dims(allocator, &.{ @as(u64, p_us), @as(u64, head_dim_us) });
        const w_o_proj_dims = try self.dims(allocator, &.{ hidden64, @as(u64, p_us) });

        const kda_weights = kda.Weights{
            .w_q = .{ .name = "l0_w_q", .dims = w_p_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_q_data) },
            .w_k = .{ .name = "l0_w_k", .dims = w_p_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_k_data) },
            .w_v = .{ .name = "l0_w_v", .dims = w_p_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_v_data) },
            .w_beta = .{ .name = "l0_w_beta", .dims = w_beta_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_beta_data) },
            .w_f_a = .{ .name = "l0_w_f_a", .dims = w_a_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_f_a_data) },
            .w_f_b = .{ .name = "l0_f_b", .dims = w_fgb_dims, .quant = .f32, .data = std.mem.sliceAsBytes(kda_f_b) },
            .w_g_a = .{ .name = "l0_w_g_a", .dims = w_a_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_g_a_data) },
            .w_g_b = .{ .name = "l0_g_b", .dims = w_fgb_dims, .quant = .f32, .data = std.mem.sliceAsBytes(kda_g_b) },
            .conv_q = conv_q_data,
            .conv_k = conv_k_data,
            .conv_v = conv_v_data,
            .a_log = try self.arr(allocator, root, "l0_a_log"),
            .dt_bias = try self.arr(allocator, root, "l0_dt_bias"),
            .o_norm = try self.arr(allocator, root, "l0_o_norm"),
            .o_proj = .{ .name = "l0_o_proj", .dims = w_o_proj_dims, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l0_o_proj")) },
        };

        const mla_obj = root.get("mla").?.object;
        const q_lora_rank = try getU32(mla_obj, "q_lora_rank");
        const mla_heads = try getU32(mla_obj, "heads");
        const kv_lora_rank = try getU32(mla_obj, "kv_lora_rank");
        const qk_head_dim = try getU32(mla_obj, "qk_head_dim");
        const v_head_dim = try getU32(mla_obj, "v_head_dim");
        const mla_shape = mla.Shape{
            .hidden = hidden,
            .heads = mla_heads,
            .q_lora_rank = q_lora_rank,
            .kv_lora_rank = kv_lora_rank,
            .qk_head_dim = qk_head_dim,
            .v_head_dim = v_head_dim,
            .eps = norm_eps,
            .sm_scale = try getF32(mla_obj, "sm_scale"),
        };

        const l1_w_q_a = try self.arr(allocator, root, "l1_w_q_a");
        const l1_ln_q_a = try self.arr(allocator, root, "l1_ln_q_a");
        const l1_w_q_b = try self.arr(allocator, root, "l1_w_q_b");
        const l1_w_kv_a = try self.arr(allocator, root, "l1_w_kv_a");
        const l1_ln_kv_a = try self.arr(allocator, root, "l1_ln_kv_a");
        const w_uk_arr = try self.arr(allocator, root, "w_uk");
        const w_uv_arr = try self.arr(allocator, root, "w_uv");
        const l1_w_o = try self.arr(allocator, root, "l1_w_o");

        const w_q_a_dims = try self.dims(allocator, &.{ @as(u64, q_lora_rank), hidden64 });
        const w_q_b_dims = try self.dims(allocator, &.{ @as(u64, mla_heads) * qk_head_dim, @as(u64, q_lora_rank) });
        const w_kv_a_dims = try self.dims(allocator, &.{ @as(u64, kv_lora_rank), hidden64 });
        const w_uk_dims = try self.dims(allocator, &.{ @as(u64, mla_heads) * kv_lora_rank, @as(u64, qk_head_dim) });
        const w_uv_dims = try self.dims(allocator, &.{ @as(u64, mla_heads) * v_head_dim, @as(u64, kv_lora_rank) });
        const w_o_dims = try self.dims(allocator, &.{ hidden64, @as(u64, mla_heads) * v_head_dim });

        const w_q_a_tensor = Tensor{ .name = "l1_w_q_a", .dims = w_q_a_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_w_q_a) };

        const mla_weights = mla.Weights{
            .w_q_a = w_q_a_tensor,
            .ln_q_a = l1_ln_q_a,
            .w_q_b = .{ .name = "l1_w_q_b", .dims = w_q_b_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_w_q_b) },
            .w_kv_a = .{ .name = "l1_w_kv_a", .dims = w_kv_a_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_w_kv_a) },
            .ln_kv_a = l1_ln_kv_a,
            .w_uk = .{ .name = "w_uk", .dims = w_uk_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_uk_arr) },
            .w_uv = .{ .name = "w_uv", .dims = w_uv_dims, .quant = .f32, .data = std.mem.sliceAsBytes(w_uv_arr) },
            .w_o = .{ .name = "l1_w_o", .dims = w_o_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_w_o) },
        };

        const idx_obj = root.get("indexer").?.object;
        const idx_n_heads = try getU32(idx_obj, "n_heads");
        const idx_head_dim = try getU32(idx_obj, "head_dim");
        const indexer_shape = indexer.Shape{
            .hidden = hidden,
            .q_lora_rank = q_lora_rank,
            .index_n_heads = idx_n_heads,
            .index_head_dim = idx_head_dim,
            .index_kpool = try getU32(idx_obj, "kpool"),
            .index_topk = try getU32(idx_obj, "topk"),
            .eps = norm_eps,
            .w_scale = try getF32(idx_obj, "w_scale"),
        };

        const l1_idx_q_b = try self.arr(allocator, root, "l1_idx_q_b");
        const l1_idx_k = try self.arr(allocator, root, "l1_idx_k");
        const l1_idx_gate = try self.arr(allocator, root, "l1_idx_gate");

        const idx_q_b_dims = try self.dims(allocator, &.{ @as(u64, idx_n_heads) * idx_head_dim, @as(u64, q_lora_rank) });
        const idx_k_dims = try self.dims(allocator, &.{ @as(u64, idx_head_dim), hidden64 });

        const indexer_weights = indexer.Weights{
            .w_q_b_idx = .{ .name = "l1_idx_q_b", .dims = idx_q_b_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_idx_q_b) },
            .w_k = .{ .name = "l1_idx_k", .dims = idx_k_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_idx_k) },
            .k_norm_w = try self.arr(allocator, root, "l1_idx_k_norm_w"),
            .k_norm_b = try self.arr(allocator, root, "l1_idx_k_norm_b"),
            .w_weights = try self.arr(allocator, root, "l1_idx_weights"),
            .w_gate = .{ .name = "l1_idx_gate", .dims = idx_k_dims, .quant = .f32, .data = std.mem.sliceAsBytes(l1_idx_gate) },
            .ape = try self.arr(allocator, root, "l1_idx_ape"),
        };

        const mlp_obj = root.get("mlp").?.object;
        const dense_inter: u64 = try getU32(mlp_obj, "dense_inter");
        const n_experts: u64 = try getU32(mlp_obj, "n_experts");
        const moe_inter: u64 = try getU32(mlp_obj, "moe_inter");
        const top_k = try getU32(mlp_obj, "top_k");
        const route_scale = try getF32(mlp_obj, "route_scale");
        const dims_ffn_hidden = try self.dims(allocator, &.{ dense_inter, hidden64 });
        const dims_hidden_ffn = try self.dims(allocator, &.{ hidden64, dense_inter });

        const dense_ffn = block.DenseFfn{
            .norm_weight = try self.arr(allocator, root, "l0_mlp_norm"),
            .gate = .{ .name = "l0_gate", .dims = dims_ffn_hidden, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l0_gate")) },
            .up = .{ .name = "l0_up", .dims = dims_ffn_hidden, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l0_up")) },
            .down = .{ .name = "l0_down", .dims = dims_hidden_ffn, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l0_down")) },
        };
        const dense_ffn_params = block.FfnParams{ .eps = norm_eps, .swiglu_limit = swiglu_limit };

        const dims_router = try self.dims(allocator, &.{ n_experts, hidden64 });
        const dims_exp_ffn_hidden = try self.dims(allocator, &.{ n_experts, moe_inter, hidden64 });
        const dims_exp_hidden_ffn = try self.dims(allocator, &.{ n_experts, hidden64, moe_inter });
        const dims_moe_ffn_hidden = try self.dims(allocator, &.{ moe_inter, hidden64 });
        const dims_moe_hidden_ffn = try self.dims(allocator, &.{ hidden64, moe_inter });

        const sparse_ffn = block.SparseFfn{
            .norm_weight = try self.arr(allocator, root, "l1_mlp_norm"),
            .router = .{ .name = "l1_router", .dims = dims_router, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_router")) },
            .router_bias = try self.arr(allocator, root, "l1_router_bias"),
            .gate_exps = .{ .name = "l1_gate_exps", .dims = dims_exp_ffn_hidden, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_gate_exps")) },
            .up_exps = .{ .name = "l1_up_exps", .dims = dims_exp_ffn_hidden, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_up_exps")) },
            .down_exps = .{ .name = "l1_down_exps", .dims = dims_exp_hidden_ffn, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_down_exps")) },
            .shared = .{
                .gate = .{ .name = "l1_sh_gate", .dims = dims_moe_ffn_hidden, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_sh_gate")) },
                .up = .{ .name = "l1_sh_up", .dims = dims_moe_ffn_hidden, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_sh_up")) },
                .down = .{ .name = "l1_sh_down", .dims = dims_moe_hidden_ffn, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_sh_down")) },
            },
        };
        const moe_params = block.MoeParams{
            .ffn = .{ .eps = norm_eps, .swiglu_limit = swiglu_limit },
            .router = .{ .top_k = top_k, .normalize = true, .scale = route_scale },
        };

        const layers = try allocator.alloc(hybrid.Layer, 2);
        errdefer allocator.free(layers);

        // Every layer shares one hyperconnection shape, so one fn_w tensor shape
        // (mixes_len rows by streams * hidden columns) covers all four fn_w tensors.
        const streams64: u64 = self.streams;
        const mixes_len: u64 = streams64 * 2 + streams64 * streams64;
        const fn_w_dims = try self.dims(allocator, &.{ mixes_len, streams64 * hidden64 });

        layers[0] = .{
            .attn_norm = try self.arr(allocator, root, "l0_in_norm"),
            .attn = .{ .kda = .{ .shape = kda_shape, .weights = kda_weights } },
            .mlp = .{ .dense = .{ .weights = dense_ffn, .params = dense_ffn_params } },
            .hc_attn = .{
                .fn_w = .{ .name = "l0_attn_fn", .dims = fn_w_dims, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l0_attn_fn")) },
                .hc_scale = try self.arr(allocator, root, "l0_attn_scale"),
                .hc_base = try self.arr(allocator, root, "l0_attn_base"),
            },
            .hc_ffn = .{
                .fn_w = .{ .name = "l0_ffn_fn", .dims = fn_w_dims, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l0_ffn_fn")) },
                .hc_scale = try self.arr(allocator, root, "l0_ffn_scale"),
                .hc_base = try self.arr(allocator, root, "l0_ffn_base"),
            },
        };

        layers[1] = .{
            .attn_norm = try self.arr(allocator, root, "l1_in_norm"),
            .attn = .{ .mla = .{
                .shape = mla_shape,
                .weights = mla_weights,
                .index_shape = indexer_shape,
                .index_weights = indexer_weights,
                .w_q_a = w_q_a_tensor,
                .ln_q_a = l1_ln_q_a,
            } },
            .mlp = .{ .sparse = .{ .weights = sparse_ffn, .params = moe_params } },
            .hc_attn = .{
                .fn_w = .{ .name = "l1_attn_fn", .dims = fn_w_dims, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_attn_fn")) },
                .hc_scale = try self.arr(allocator, root, "l1_attn_scale"),
                .hc_base = try self.arr(allocator, root, "l1_attn_base"),
            },
            .hc_ffn = .{
                .fn_w = .{ .name = "l1_ffn_fn", .dims = fn_w_dims, .quant = .f32, .data = std.mem.sliceAsBytes(try self.arr(allocator, root, "l1_ffn_fn")) },
                .hc_scale = try self.arr(allocator, root, "l1_ffn_scale"),
                .hc_base = try self.arr(allocator, root, "l1_ffn_base"),
            },
        };

        self.layers = layers;

        return self;
    }

    pub fn deinit(self: *Fixture, allocator: std.mem.Allocator) void {
        for (self.owned_f32.items) |slice| allocator.free(slice);
        self.owned_f32.deinit(allocator);
        for (self.owned_u64.items) |slice| allocator.free(slice);
        self.owned_u64.deinit(allocator);
        allocator.free(self.layers);
        allocator.free(self.tokens);
        self.parsed.deinit();
    }

    pub fn shape(self: Fixture) hybrid.Shape {
        const root = self.parsed.value.object;
        return .{
            .streams = self.streams,
            .hidden = self.hidden,
            .vocab = self.vocab,
            .norm_eps = getF32(root, "norm_eps") catch unreachable,
            .rms_eps = getF32(root, "rms_eps") catch unreachable,
            .hc_eps = getF32(root, "hc_eps") catch unreachable,
            .post_mult = getF32(root, "post_mult") catch unreachable,
            .sinkhorn_repeat = getU32(root, "sinkhorn_repeat") catch unreachable,
        };
    }

    pub fn weights(self: Fixture) hybrid.Weights {
        return .{
            .embed = .{ .name = "embed", .dims = self.embed_dims, .quant = .f32, .data = std.mem.sliceAsBytes(self.embed) },
            .layers = self.layers,
            .final_norm = self.final_norm,
            .lm_head = .{ .name = "lm_head", .dims = self.lm_head_dims, .quant = .f32, .data = std.mem.sliceAsBytes(self.lm_head) },
        };
    }
};

test "layer 0 is KDA and layer 1 is MLA" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    try std.testing.expectEqual(.kda, std.meta.activeTag(fixture.layers[0].attn));
    try std.testing.expectEqual(.mla, std.meta.activeTag(fixture.layers[1].attn));
    try std.testing.expectEqual(.dense, std.meta.activeTag(fixture.layers[0].mlp));
    try std.testing.expectEqual(.sparse, std.meta.activeTag(fixture.layers[1].mlp));
}

test "running all 8 steps in order reproduces every step's logits" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const token: u32 = @intCast(step_obj.get("token").?.integer);
        const expected_logits = try parseJsonArray(f32, step_obj, "logits", allocator);
        defer allocator.free(expected_logits);

        try hybrid.forward(&state, token, shape, weights);
        try expectVectorClose(expected_logits, state.logits);
    }
}

test "running all 8 steps in order reproduces every step's hidden" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const token: u32 = @intCast(step_obj.get("token").?.integer);
        const expected_hidden = try parseJsonArray(f32, step_obj, "hidden", allocator);
        defer allocator.free(expected_hidden);

        try hybrid.forward(&state, token, shape, weights);
        try expectVectorClose(expected_hidden, state.x);
    }
}

test "running all 8 steps reproduces every step's selected exactly" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const token: u32 = @intCast(step_obj.get("token").?.integer);
        const expected_selected = try parseJsonArray(i32, step_obj, "selected", allocator);
        defer allocator.free(expected_selected);

        try hybrid.forward(&state, token, shape, weights);

        const selected = state.layers[1].attn.mla.selected;
        try std.testing.expectEqualSlices(i32, expected_selected, selected);
    }
}

test "running all 8 steps reproduces every step's experts exactly" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const token: u32 = @intCast(step_obj.get("token").?.integer);
        const expected_experts = try parseJsonArray(u32, step_obj, "experts", allocator);
        defer allocator.free(expected_experts);
        const expected_weights = try parseJsonArray(f32, step_obj, "expert_weights", allocator);
        defer allocator.free(expected_weights);

        try hybrid.forward(&state, token, shape, weights);

        const choices = state.layers[1].mlp.sparse.choices;
        try std.testing.expectEqual(expected_experts.len, choices.len);
        const ids = try allocator.alloc(u32, choices.len);
        defer allocator.free(ids);
        const wts = try allocator.alloc(f32, choices.len);
        defer allocator.free(wts);
        for (choices, 0..) |choice, i| {
            ids[i] = choice.id;
            wts[i] = choice.weight;
        }
        try std.testing.expectEqualSlices(u32, expected_experts, ids);
        try expectVectorClose(expected_weights, wts);
    }
}

test "generate from a one token prompt reproduces the full tokens array" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    const out = try allocator.alloc(u32, fixture.tokens.len);
    defer allocator.free(out);

    const prompt = [_]u32{fixture.tokens[0]};
    const produced = try hybrid.generate(out, &state, &prompt, shape, weights);

    try std.testing.expectEqualSlices(u32, fixture.tokens, produced);
}

test "reset makes a second full run reproduce step 0 bit identically" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    const first_token: u32 = @intCast(fixture.steps.items[0].object.get("token").?.integer);

    try hybrid.forward(&state, first_token, shape, weights);
    const first_logits = try allocator.dupe(f32, state.logits);
    defer allocator.free(first_logits);

    // Advance further so the recurrent state is not still fresh.
    for (fixture.steps.items[1..]) |step_val| {
        const token: u32 = @intCast(step_val.object.get("token").?.integer);
        try hybrid.forward(&state, token, shape, weights);
    }

    state.reset();
    try hybrid.forward(&state, first_token, shape, weights);

    try std.testing.expectEqualSlices(f32, first_logits, state.logits);
}

test "the two residual buffers alternate without aliasing across a reset rerun" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    const first_run = try allocator.alloc(f32, fixture.steps.items.len * fixture.vocab);
    defer allocator.free(first_run);

    for (fixture.steps.items, 0..) |step_val, i| {
        const token: u32 = @intCast(step_val.object.get("token").?.integer);
        try hybrid.forward(&state, token, shape, weights);
        @memcpy(first_run[i * fixture.vocab .. i * fixture.vocab + fixture.vocab], state.logits);
    }

    state.reset();

    for (fixture.steps.items, 0..) |step_val, i| {
        const token: u32 = @intCast(step_val.object.get("token").?.integer);
        try hybrid.forward(&state, token, shape, weights);
        const want = first_run[i * fixture.vocab .. i * fixture.vocab + fixture.vocab];
        try std.testing.expectEqualSlices(f32, want, state.logits);
    }
}

test "step 7 attends exactly 2 of the 8 cached positions" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const token: u32 = @intCast(step_val.object.get("token").?.integer);
        try hybrid.forward(&state, token, shape, weights);
    }

    const selected = state.layers[1].attn.mla.selected;
    var count: usize = 0;
    for (selected) |pick| {
        if (pick >= 0) count += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), count);

    const mla_state = state.layers[1].attn.mla.mla;
    const seq_len = mla_state.len;
    const row = mla_state.probs_debug[0 * mla_state.capacity ..][0..seq_len];
    var nonzero: usize = 0;
    for (row) |p| {
        if (p != 0.0) nonzero += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), nonzero);
}

test "a zero streams shape returns error.Malformed" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();
    shape.streams = 0;
    const weights = fixture.weights();

    try std.testing.expectError(error.Malformed, hybrid.State.alloc(allocator, &exec, shape, weights, 9));
}

test "a zero hidden shape returns error.Malformed" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();
    shape.hidden = 0;
    const weights = fixture.weights();

    try std.testing.expectError(error.Malformed, hybrid.State.alloc(allocator, &exec, shape, weights, 9));
}

test "empty layers returns error.Malformed" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();
    weights.layers = &[_]hybrid.Layer{};

    try std.testing.expectError(error.Malformed, hybrid.State.alloc(allocator, &exec, shape, weights, 9));
}

/// Holds the batched prefill to the one token path EXACTLY.
///
/// Both run the same kernels over the same values in the same order, so any difference is a
/// bug rather than rounding. This is the gate on a second implementation of the decoder: the
/// one real correctness disaster in this engine came from two implementations of one thing
/// disagreeing while the tests sided with the wrong one.
fn expectChunkMatchesSequential(exec: *const Context, width: usize) !void {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    const prompt = try allocator.alloc(u32, fixture.tokens.len);
    defer allocator.free(prompt);
    for (prompt, fixture.tokens) |*dst, src| dst.* = @intCast(src);

    var one = try hybrid.State.alloc(allocator, exec, shape, weights, max_seq);
    defer one.free(allocator);
    one.reset();
    try hybrid.prefill(&one, prompt, shape, weights);

    const want = try allocator.dupe(f32, one.logits);
    defer allocator.free(want);
    const want_hidden = try allocator.dupe(f32, one.x);
    defer allocator.free(want_hidden);

    var many = try hybrid.State.alloc(allocator, exec, shape, weights, max_seq);
    defer many.free(allocator);
    many.reset();

    var chunk = try hybrid.Chunk.alloc(allocator, exec, shape, weights, width);
    defer chunk.free(allocator);

    try hybrid.prefillChunked(&many, &chunk, prompt, shape, weights);

    std.testing.expectEqualSlices(f32, want_hidden, many.x) catch |err| {
        std.debug.print("final hidden differs at width {d}\n", .{width});
        return err;
    };
    std.testing.expectEqualSlices(f32, want, many.logits) catch |err| {
        std.debug.print("logits differ at width {d}\n", .{width});
        return err;
    };
}

test "a chunk of one matches the one token path" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectChunkMatchesSequential(&exec, 1);
}

test "a chunk of two matches the one token path" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectChunkMatchesSequential(&exec, 2);
}

test "a chunk of three matches the one token path" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectChunkMatchesSequential(&exec, 3);
}

test "a chunk wider than the prompt matches the one token path" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectChunkMatchesSequential(&exec, 32);
}

test "a chunk that does not divide the prompt matches the one token path" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    // Nine tokens in chunks of four leaves a tail of one, which is where an off by one in the
    // chunk walk would show.
    try expectChunkMatchesSequential(&exec, 4);
}

/// Several replies sharing one pass must each get exactly what they would have got alone.
/// The states are given different histories first, so a pass that mixed them up would show.
fn expectBatchMatchesAlone(exec: *const Context, count: usize) !void {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);
    try std.testing.expect(fixture.tokens.len > count);

    const alone = try allocator.alloc(hybrid.State, count);
    defer allocator.free(alone);
    const together = try allocator.alloc(hybrid.State, count);
    defer allocator.free(together);
    const views = try allocator.alloc(*hybrid.State, count);
    defer allocator.free(views);
    const next = try allocator.alloc(u32, count);
    defer allocator.free(next);

    var made: usize = 0;
    defer for (0..made) |i| {
        alone[i].free(allocator);
        together[i].free(allocator);
    };
    for (0..count) |i| {
        alone[i] = try hybrid.State.alloc(allocator, exec, shape, weights, max_seq);
        together[i] = try hybrid.State.alloc(allocator, exec, shape, weights, max_seq);
        made += 1;
        alone[i].reset();
        together[i].reset();
        views[i] = &together[i];

        // A history of its own, so no two states are in the same place.
        const seen: u32 = @intCast(fixture.tokens[i]);
        try hybrid.forward(&alone[i], seen, shape, weights);
        try hybrid.forward(&together[i], seen, shape, weights);
        next[i] = @intCast(fixture.tokens[i + 1]);
    }

    for (0..count) |i| try hybrid.forward(&alone[i], next[i], shape, weights);

    var chunk = try hybrid.Chunk.alloc(allocator, exec, shape, weights, count);
    defer chunk.free(allocator);
    try hybrid.advanceBatch(views, &chunk, next, shape, weights);
    try hybrid.batchLogits(views, &chunk, shape, weights);

    for (0..count) |i| {
        std.testing.expectEqualSlices(f32, alone[i].logits, together[i].logits) catch |err| {
            std.debug.print("logits differ for reply {d} of {d}\n", .{ i, count });
            return err;
        };
        std.testing.expectEqualSlices(f32, alone[i].x, together[i].x) catch |err| {
            std.debug.print("hidden differs for reply {d} of {d}\n", .{ i, count });
            return err;
        };
    }
}

test "one reply in a batch matches running it alone" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectBatchMatchesAlone(&exec, 1);
}

test "two replies in a batch each match running them alone" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectBatchMatchesAlone(&exec, 2);
}

test "four replies in a batch each match running them alone" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectBatchMatchesAlone(&exec, 4);
}

test "the carried state after a batch is the same as after running alone" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var alone = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer alone.free(allocator);
    var other = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer other.free(allocator);
    var together = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer together.free(allocator);
    alone.reset();
    other.reset();
    together.reset();

    var chunk = try hybrid.Chunk.alloc(allocator, &exec, shape, weights, 2);
    defer chunk.free(allocator);

    // Three tokens each, one of them alone and one of them always sharing a pass with a
    // second reply, which is the case a leaked carried state would break.
    for (fixture.tokens[0..3]) |raw| {
        const token: u32 = @intCast(raw);
        try hybrid.forward(&alone, token, shape, weights);

        const views = [_]*hybrid.State{ &together, &other };
        const tokens = [_]u32{ token, @intCast(fixture.tokens[4]) };
        try hybrid.advanceBatch(&views, &chunk, &tokens, shape, weights);
        try hybrid.batchLogits(&views, &chunk, shape, weights);
    }

    try std.testing.expectEqualSlices(f32, alone.logits, together.logits);
    for (alone.layers, together.layers) |want, got| {
        switch (want.attn) {
            .kda => |k| try std.testing.expectEqualSlices(f32, k.delta.s, got.attn.kda.delta.s),
            .mla => |m| {
                const seen = m.mla.len;
                try std.testing.expectEqual(seen, got.attn.mla.mla.len);
                try std.testing.expectEqualSlices(
                    f32,
                    m.mla.cache[0..seen],
                    got.attn.mla.mla.cache[0..seen],
                );
            },
        }
    }
}

test "the carried attention state is the same after a batched prefill" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    const prompt = try allocator.alloc(u32, fixture.tokens.len);
    defer allocator.free(prompt);
    for (prompt, fixture.tokens) |*dst, src| dst.* = @intCast(src);

    var one = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer one.free(allocator);
    one.reset();
    try hybrid.prefill(&one, prompt, shape, weights);

    var many = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer many.free(allocator);
    many.reset();
    var chunk = try hybrid.Chunk.alloc(allocator, &exec, shape, weights, 3);
    defer chunk.free(allocator);
    try hybrid.prefillChunked(&many, &chunk, prompt, shape, weights);

    // The state is what a later token conditions on, so it matters as much as the logits.
    for (one.layers, many.layers, 0..) |a, b, i| {
        switch (a.attn) {
            .kda => |ka| {
                const kb = b.attn.kda;
                std.testing.expectEqualSlices(f32, ka.delta.s, kb.delta.s) catch |err| {
                    std.debug.print("layer {d} recurrent state differs\n", .{i});
                    return err;
                };
                try std.testing.expectEqualSlices(f32, ka.conv, kb.conv);
            },
            .mla => |ma| {
                const mb = b.attn.mla;
                try std.testing.expectEqual(ma.mla.len, mb.mla.len);
                std.testing.expectEqualSlices(
                    f32,
                    ma.mla.cache[0 .. ma.mla.len * ma.mla.cache.len / ma.mla.capacity],
                    mb.mla.cache[0 .. mb.mla.len * mb.mla.cache.len / mb.mla.capacity],
                ) catch |err| {
                    std.debug.print("layer {d} latent cache differs\n", .{i});
                    return err;
                };
            },
        }
    }
}

test "a batched prefill of one token still produces logits" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, 4);
    defer state.free(allocator);
    state.reset();
    var chunk = try hybrid.Chunk.alloc(allocator, &exec, shape, weights, 4);
    defer chunk.free(allocator);

    try hybrid.prefillChunked(&state, &chunk, &.{@intCast(fixture.tokens[0])}, shape, weights);
    var finite = false;
    for (state.logits) |v| {
        if (v != 0.0 and std.math.isFinite(v)) finite = true;
    }
    try std.testing.expect(finite);
}

test "an empty prompt is rejected by both prefill paths" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, 4);
    defer state.free(allocator);
    state.reset();
    var chunk = try hybrid.Chunk.alloc(allocator, &exec, shape, weights, 2);
    defer chunk.free(allocator);

    try std.testing.expectError(error.Malformed, hybrid.prefill(&state, &.{}, shape, weights));
    try std.testing.expectError(
        error.Malformed,
        hybrid.prefillChunked(&state, &chunk, &.{}, shape, weights),
    );
}

test "a snapshot restores the stack exactly" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len + 2);

    const prompt = try allocator.alloc(u32, fixture.tokens.len);
    defer allocator.free(prompt);
    for (prompt, fixture.tokens) |*dst, src| dst.* = @intCast(src);

    // Where the reference run ends up after the prompt and one more token.
    var want = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer want.free(allocator);
    want.reset();
    try hybrid.prefill(&want, prompt, shape, weights);
    try hybrid.forward(&want, prompt[0], shape, weights);
    const want_logits = try allocator.dupe(f32, want.logits);
    defer allocator.free(want_logits);

    // The same, but with a wrong token taken and then undone in between.
    var got = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer got.free(allocator);
    got.reset();
    try hybrid.prefill(&got, prompt, shape, weights);

    var snapshot = try hybrid.Snapshot.alloc(allocator, &got);
    defer snapshot.free(allocator);
    snapshot.save(&got);

    try hybrid.forward(&got, prompt[1], shape, weights);
    snapshot.restore(&got);
    try hybrid.forward(&got, prompt[0], shape, weights);

    try std.testing.expectEqualSlices(f32, want_logits, got.logits);
}

test "a snapshot restores every carried state, not only the logits" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len + 2);

    const prompt = try allocator.alloc(u32, fixture.tokens.len);
    defer allocator.free(prompt);
    for (prompt, fixture.tokens) |*dst, src| dst.* = @intCast(src);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();
    try hybrid.prefill(&state, prompt, shape, weights);

    var before = try hybrid.Snapshot.alloc(allocator, &state);
    defer before.free(allocator);
    before.save(&state);

    // Copies of the carried state as it stands, to compare against after the undo.
    const kept_delta = try allocator.alloc([]f32, state.layers.len);
    defer {
        for (kept_delta) |row| if (row.len > 0) allocator.free(row);
        allocator.free(kept_delta);
    }
    for (state.layers, kept_delta) |layer, *row| {
        row.* = switch (layer.attn) {
            .kda => |k| try allocator.dupe(f32, k.delta.s),
            .mla => &.{},
        };
    }

    try hybrid.forward(&state, prompt[1], shape, weights);
    before.restore(&state);

    for (state.layers, kept_delta, 0..) |layer, row, i| {
        switch (layer.attn) {
            .kda => |k| {
                std.testing.expectEqualSlices(f32, row, k.delta.s) catch |err| {
                    std.debug.print("layer {d} recurrent state not restored\n", .{i});
                    return err;
                };
            },
            .mla => |m| {
                try std.testing.expectEqual(before.mla_len[i], m.mla.len);
                try std.testing.expectEqual(before.index_len[i], m.indexer.len);
            },
        }
    }
}

test "verification preserves both positions and can undo only the draft" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const a = std.testing.allocator;
    var fixture = try Fixture.load(a);
    defer fixture.deinit(a);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const capacity: u32 = @intCast(fixture.tokens.len + 2);
    var serial = try hybrid.State.alloc(a, &exec, shape, weights, capacity);
    defer serial.free(a);
    var pair = try hybrid.State.alloc(a, &exec, shape, weights, capacity);
    defer pair.free(a);
    var save = try hybrid.Snapshot.alloc(a, &pair);
    defer save.free(a);
    var chunk = try hybrid.Chunk.alloc(a, &exec, shape, weights, 2);
    defer chunk.free(a);
    const first = try a.alloc(f32, shape.vocab);
    defer a.free(first);
    serial.reset();
    pair.reset();
    for (fixture.tokens, 0..) |token, i| {
        const confirmed: u32 = @intCast(token);
        const draft: u32 = @intCast(fixture.tokens[(i + 1) % fixture.tokens.len]);
        try hybrid.forward(&serial, confirmed, shape, weights);
        try hybrid.verifyPair(&pair, &chunk, .{ confirmed, draft }, shape, weights, &save);
        try hybrid.chunkLogitsPair(first, pair.logits, &pair, &chunk, shape, weights);
        try std.testing.expectEqualSlices(f32, serial.logits, first);
        try std.testing.expectEqualSlices(f32, serial.pre_norm, chunk.h_ffn[0]);
        try std.testing.expectEqualSlices(f32, serial.x, chunk.attn_h[0]);
        if (i + 1 == fixture.tokens.len) {
            try hybrid.forward(&serial, draft, shape, weights);
            try std.testing.expectEqualSlices(f32, serial.logits, pair.logits);
        } else {
            const confirmed_ptr = save.delta[0].ptr;
            save.takeConfirmed(&pair);
            try std.testing.expectEqual(confirmed_ptr, pair.layers[0].attn.kda.delta.s.ptr);
        }
        for (serial.layers, pair.layers) |expected, actual| switch (expected.attn) {
            .kda => |k| {
                try std.testing.expectEqualSlices(f32, k.delta.s, actual.attn.kda.delta.s);
                try std.testing.expectEqualSlices(f32, k.conv, actual.attn.kda.conv);
            },
            .mla => |m| {
                try std.testing.expectEqual(m.mla.len, actual.attn.mla.mla.len);
                try std.testing.expectEqual(m.indexer.len, actual.attn.mla.indexer.len);
                try std.testing.expectEqual(m.indexer.n_pools, actual.attn.mla.indexer.n_pools);
            },
        };
    }
}

test "consuming a snapshot from another allocator keeps buffer ownership" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const a = std.testing.allocator;
    var fixture = try Fixture.load(a);
    defer fixture.deinit(a);
    var state = try hybrid.State.alloc(a, &exec, fixture.shape(), fixture.weights(), 4);
    defer state.free(a);
    state.reset();

    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var snapshot = try hybrid.Snapshot.alloc(arena.allocator(), &state);
    defer snapshot.free(arena.allocator());
    const live = state.layers[0].attn.kda.delta.s;
    live[0] = 1.25;
    snapshot.save(&state);
    live[0] = -1;
    snapshot.takeConfirmed(&state);
    try std.testing.expectEqual(live.ptr, state.layers[0].attn.kda.delta.s.ptr);
    try std.testing.expectEqual(@as(f32, 1.25), live[0]);
}

test "state options reach every layer reader and the chunk that carries the state" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const max_seq: u32 = @intCast(fixture.tokens.len);

    var state = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer state.free(allocator);
    state.reset();
    var chunk = try hybrid.Chunk.alloc(allocator, &exec, shape, weights, 2);
    defer chunk.free(allocator);

    const given = @import("gemv.zig").Options{ .host_batch = false, .q6_integer = true };
    try std.testing.expect(state.usesOptions(.{}));
    try std.testing.expect(chunk.usesOptions(.{}));
    state.setOptions(given);
    try std.testing.expect(state.usesOptions(given));
    try std.testing.expect(!state.usesOptions(.{}));

    const tokens = [2]u32{ @intCast(fixture.tokens[0]), @intCast(fixture.tokens[1]) };
    try hybrid.advanceChunk(&state, &chunk, &tokens, shape, weights);
    try std.testing.expect(chunk.usesOptions(given));

    var other = try hybrid.State.alloc(allocator, &exec, shape, weights, max_seq);
    defer other.free(allocator);
    try std.testing.expectError(error.Malformed, hybrid.advanceBatch(&.{ &state, &other }, &chunk, &tokens, shape, weights));
}
