const std = @import("std");
const augur_weights = @import("augur-weights");
const gguf = augur_weights.gguf;
const Value = augur_weights.gguf_value.Value;
const quant = augur_weights.quant;
const Store = augur_weights.Store;
const Config = @import("Config.zig").Config;
const loader = @import("loader.zig");

const testing = std.testing;

/// A path under the test temporary directory, relative to the working directory, because
/// `Store` resolves through `Io.Dir.cwd()`. Mirrors the helper `Store.zig`'s own tests use.
pub fn tmpPath(tmp: *const testing.TmpDir, name: []const u8) ![]u8 {
    return testing.allocator.print(".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

pub fn writeShard(tmp: *const testing.TmpDir, name: []const u8, bytes: []const u8) !void {
    const file = try tmp.dir.createFile(testing.io, name, .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, bytes, 0);
}

/// Metadata for a one block, all-required-keys-only fixture, used by the tests that check
/// a missing or malformed tensor rather than a full successful load.
const minimal_kvs = .{
    .{ "general.architecture", Value{ .string = "glm5next" } },
    .{ "glm5next.block_count", Value{ .u32 = 1 } },
    .{ "glm5next.embedding_length", Value{ .u32 = 4 } },
    .{ "glm5next.vocab_size", Value{ .u32 = 5 } },
    .{ "glm5next.attention.head_count", Value{ .u32 = 1 } },
    .{ "glm5next.hyper_connection.count", Value{ .u32 = 3 } },
};

/// Sizes of the miniature model. Every value differs from the others, so a swapped
/// dimension in the loader turns into `error.Malformed`. Rows of quantized tensors run
/// along `hidden`, which is the one length that is a whole number of blocks of every type.
pub const mini = struct {
    pub const blocks = 9;
    pub const main_layers = 8;
    pub const hidden = 256;
    pub const vocab = 11;
    const heads = 2;
    const kda_head_dim = 8;
    const p = heads * kda_head_dim;
    const conv_kernel = 3;
    const q_lora = 6;
    const kv_lora = 4;
    const qk_head_dim = 16;
    const v_head_dim = 8;
    const idx_heads = 2;
    const idx_dim = 32;
    const idx_kpool = 2;
    const idx_topk = 10;
    const dense_ffn = 7;
    const experts = 4;
    const moe_ffn = 3;
    const shared_ffn = 5;
    const streams = 3;
    const mixes = 2 * streams + streams * streams;
    const streams_hidden = streams * hidden;
};

fn isMla(block: usize) bool {
    return block % 4 == 3 or block == mini.blocks - 1;
}

/// A GGUF v3 writer for the miniature model. It takes plain runtime lists, so a layer
/// loop can name its tensors, and float arrays that `gguf.Builder` cannot write.
pub const Writer = struct {
    allocator: std.mem.Allocator,
    kv: std.ArrayList(u8) = .empty,
    infos: std.ArrayList(u8) = .empty,
    data: std.ArrayList(u8) = .empty,
    kv_count: u64 = 0,
    tensor_count: u64 = 0,
    /// A tensor with this exact name is left out, to model a checkpoint that lacks it.
    skip: ?[]const u8 = null,

    pub fn deinit(self: *Writer) void {
        self.kv.deinit(self.allocator);
        self.infos.deinit(self.allocator);
        self.data.deinit(self.allocator);
    }

    fn put(self: *Writer, list: *std.ArrayList(u8), comptime T: type, value: T) !void {
        var bytes: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &bytes, value, .little);
        try list.appendSlice(self.allocator, &bytes);
    }

    fn putStr(self: *Writer, list: *std.ArrayList(u8), s: []const u8) !void {
        try self.put(list, u64, s.len);
        try list.appendSlice(self.allocator, s);
    }

    fn key(self: *Writer, name: []const u8, value_type: u32) !void {
        try self.putStr(&self.kv, name);
        try self.put(&self.kv, u32, value_type);
        self.kv_count += 1;
    }

    pub fn metaStr(self: *Writer, name: []const u8, v: []const u8) !void {
        try self.key(name, 8);
        try self.putStr(&self.kv, v);
    }

    pub fn metaStrArray(self: *Writer, name: []const u8, items: []const []const u8) !void {
        try self.key(name, 9);
        try self.put(&self.kv, u32, 8);
        try self.put(&self.kv, u64, items.len);
        for (items) |v| try self.putStr(&self.kv, v);
    }

    pub fn metaU32(self: *Writer, name: []const u8, v: u32) !void {
        try self.key(name, 4);
        try self.put(&self.kv, u32, v);
    }

    pub fn metaF32(self: *Writer, name: []const u8, v: f32) !void {
        try self.key(name, 6);
        try self.put(&self.kv, u32, @bitCast(v));
    }

    fn metaBool(self: *Writer, name: []const u8, v: bool) !void {
        try self.key(name, 7);
        try self.kv.append(self.allocator, @intFromBool(v));
    }

    pub fn metaI32Array(self: *Writer, name: []const u8, items: []const i32) !void {
        try self.key(name, 9);
        try self.put(&self.kv, u32, 5);
        try self.put(&self.kv, u64, items.len);
        for (items) |v| try self.put(&self.kv, u32, @bitCast(v));
    }

    pub fn metaF32Array(self: *Writer, name: []const u8, items: []const f32) !void {
        try self.key(name, 9);
        try self.put(&self.kv, u32, 6);
        try self.put(&self.kv, u64, items.len);
        for (items) |v| try self.put(&self.kv, u32, @bitCast(v));
    }

    /// An `f32` tensor of `dims` in GGUF order.
    pub fn floats(self: *Writer, name: []const u8, dims: []const u64, values: []const f32) !void {
        const start = self.data.items.len;
        try self.tensor(name, dims, .f32, 0);
        if (self.data.items.len == start) return;
        const bytes = std.mem.sliceAsBytes(values);
        @memcpy(self.data.items[self.data.items.len - bytes.len ..], bytes);
    }

    /// A tensor of `dims` in GGUF order with these bytes.
    pub fn blocks(self: *Writer, name: []const u8, dims: []const u64, q: quant.QuantType, data: []const u8) !void {
        try self.tensor(name, dims, q, 0);
        @memcpy(self.data.items[self.data.items.len - data.len ..], data);
    }

    /// A tensor of `dims` in GGUF order. `f32` tensors hold `fill` in every element, any
    /// other type holds a byte pattern that is never all zero.
    fn tensor(self: *Writer, name: []const u8, dims: []const u64, q: quant.QuantType, fill: f32) !void {
        if (self.skip) |skipped| if (std.mem.eql(u8, skipped, name)) return;

        var elems: u64 = 1;
        for (dims) |d| elems *= d;
        const size: usize = @intCast(try quant.rowBytes(q, elems));

        try self.data.appendNTimes(self.allocator, 0, std.mem.alignForward(usize, self.data.items.len, 32) - self.data.items.len);
        try self.putStr(&self.infos, name);
        try self.put(&self.infos, u32, @intCast(dims.len));
        for (dims) |d| try self.put(&self.infos, u64, d);
        try self.put(&self.infos, u32, @backingInt(q));
        try self.put(&self.infos, u64, self.data.items.len);
        self.tensor_count += 1;

        if (q == .f32) {
            for (0..@intCast(elems)) |_| try self.put(&self.data, u32, @bitCast(fill));
        } else {
            for (0..size) |i| try self.data.append(self.allocator, @truncate(i *% 7 +% 1));
        }
    }

    fn named(self: *Writer, comptime fmt: []const u8, args: anytype, dims: []const u64, q: quant.QuantType, fill: f32) !void {
        var buf: [96]u8 = undefined;
        try self.tensor(try std.fmt.bufPrint(&buf, fmt, args), dims, q, fill);
    }

    pub fn finish(self: *Writer) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);
        try out.appendSlice(self.allocator, "GGUF");
        try self.put(&out, u32, 3);
        try self.put(&out, u64, self.tensor_count);
        try self.put(&out, u64, self.kv_count);
        try out.appendSlice(self.allocator, self.kv.items);
        try out.appendSlice(self.allocator, self.infos.items);
        try out.appendNTimes(self.allocator, 0, std.mem.alignForward(usize, out.items.len, 32) - out.items.len);
        try out.appendSlice(self.allocator, self.data.items);
        return out.toOwnedSlice(self.allocator);
    }
};

fn writeMetadata(w: *Writer) !void {
    const kv_heads = comptime blk: {
        var items: [mini.blocks]i32 = undefined;
        for (&items, 0..) |*v, i| v.* = if (isMla(i)) 1 else 0;
        break :blk items;
    };
    const clamp_exp = comptime blk: {
        var items: [mini.blocks]f32 = undefined;
        for (&items, 0..) |*v, i| v.* = 10.0 + @as(f32, @floatFromInt(i));
        break :blk items;
    };
    const clamp_shexp = comptime blk: {
        var items: [mini.blocks]f32 = undefined;
        for (&items, 0..) |*v, i| v.* = 20.0 + @as(f32, @floatFromInt(i));
        break :blk items;
    };

    try w.metaStr("general.architecture", "glm5next");
    try w.metaU32("glm5next.block_count", mini.blocks);
    try w.metaU32("glm5next.embedding_length", mini.hidden);
    try w.metaU32("glm5next.feed_forward_length", mini.dense_ffn);
    try w.metaU32("glm5next.vocab_size", mini.vocab);
    try w.metaU32("glm5next.leading_dense_block_count", 3);
    try w.metaU32("glm5next.nextn_predict_layers", 1);
    try w.metaU32("glm5next.attention.head_count", mini.heads);
    try w.metaI32Array("glm5next.attention.head_count_kv", &kv_heads);
    try w.metaU32("glm5next.attention.q_lora_rank", mini.q_lora);
    try w.metaU32("glm5next.attention.kv_lora_rank", mini.kv_lora);
    try w.metaU32("glm5next.attention.key_length_mla", mini.qk_head_dim);
    try w.metaU32("glm5next.attention.value_length_mla", mini.v_head_dim);
    try w.metaF32("glm5next.attention.layer_norm_rms_epsilon", 1e-5);
    try w.metaF32("glm5next.attention.layer_norm_epsilon", 1e-6);
    try w.metaU32("glm5next.attention.indexer.head_count", mini.idx_heads);
    try w.metaU32("glm5next.attention.indexer.key_length", mini.idx_dim);
    try w.metaU32("glm5next.attention.indexer.top_k", mini.idx_topk);
    try w.metaU32("glm5next.attention.indexer.kpool", mini.idx_kpool);
    try w.metaU32("glm5next.ssm.conv_kernel", mini.conv_kernel);
    try w.metaU32("glm5next.kda.head_dim", mini.kda_head_dim);
    try w.metaF32("glm5next.kda.gate_lower_bound", -5.0);
    try w.metaU32("glm5next.expert_count", mini.experts);
    try w.metaU32("glm5next.expert_used_count", 2);
    try w.metaU32("glm5next.expert_feed_forward_length", mini.moe_ffn);
    try w.metaU32("glm5next.expert_shared_feed_forward_length", mini.shared_ffn);
    try w.metaF32("glm5next.expert_weights_scale", 2.5);
    try w.metaBool("glm5next.expert_weights_norm", true);
    try w.metaU32("glm5next.hyper_connection.count", mini.streams);
    try w.metaF32("glm5next.hyper_connection.epsilon", 1e-6);
    try w.metaU32("glm5next.hyper_connection.sinkhorn_iterations", 20);
    try w.metaF32Array("glm5next.swiglu_clamp_exp", &clamp_exp);
    try w.metaF32Array("glm5next.swiglu_clamp_shexp", &clamp_shexp);
}

fn writeKda(w: *Writer, i: usize) !void {
    const h: u64 = mini.hidden;
    const p: u64 = mini.p;
    const d: u64 = mini.kda_head_dim;
    try w.named("blk.{d}.attn_q.weight", .{i}, &.{ h, p }, .q8_0, 0);
    try w.named("blk.{d}.attn_k.weight", .{i}, &.{ h, p }, .q8_0, 0);
    try w.named("blk.{d}.attn_v.weight", .{i}, &.{ h, p }, .q8_0, 0);
    try w.named("blk.{d}.ssm_beta.weight", .{i}, &.{ h, mini.heads }, .q8_0, 0);
    try w.named("blk.{d}.ssm_f_a.weight", .{i}, &.{ h, d }, .q8_0, 0);
    try w.named("blk.{d}.ssm_f_b.weight", .{i}, &.{ d, p }, .f32, 0.5);
    try w.named("blk.{d}.ssm_g_a.weight", .{i}, &.{ h, d }, .q8_0, 0);
    try w.named("blk.{d}.ssm_g_b.weight", .{i}, &.{ d, p }, .f32, 0.5);
    try w.named("blk.{d}.attn_output.weight", .{i}, &.{ p, h }, .f32, 0.5);
    inline for (.{ "q", "k", "v" }) |which| {
        try w.named("blk.{d}.ssm_conv1d_" ++ which ++ ".weight", .{i}, &.{ mini.conv_kernel, 1, p }, .f32, 0.5);
    }
    try w.named("blk.{d}.ssm_a", .{i}, &.{mini.heads}, .f32, -0.25);
    try w.named("blk.{d}.ssm_dt.bias", .{i}, &.{p}, .f32, 0.125);
    try w.named("blk.{d}.ssm_norm.weight", .{i}, &.{d}, .f32, 0.375);
}

fn writeMla(w: *Writer, i: usize) !void {
    const h: u64 = mini.hidden;
    const heads_qk: u64 = mini.heads * mini.qk_head_dim;
    const heads_v: u64 = mini.heads * mini.v_head_dim;
    const idx_total: u64 = mini.idx_heads * mini.idx_dim;
    try w.named("blk.{d}.attn_q_a.weight", .{i}, &.{ h, mini.q_lora }, .q8_0, 0);
    try w.named("blk.{d}.attn_q_a_norm.weight", .{i}, &.{mini.q_lora}, .f32, 0.5);
    try w.named("blk.{d}.attn_q_b.weight", .{i}, &.{ mini.q_lora, heads_qk }, .f32, 0.5);
    try w.named("blk.{d}.attn_kv_a_mqa.weight", .{i}, &.{ h, mini.kv_lora }, .q8_0, 0);
    try w.named("blk.{d}.attn_kv_a_norm.weight", .{i}, &.{mini.kv_lora}, .f32, 0.5);
    try w.named("blk.{d}.attn_output.weight", .{i}, &.{ heads_v, h }, .f32, 0.5);
    try w.named("blk.{d}.attn_k_b.weight", .{i}, &.{ mini.qk_head_dim, mini.kv_lora, mini.heads }, .f32, 0.5);
    try w.named("blk.{d}.attn_v_b.weight", .{i}, &.{ mini.kv_lora, mini.v_head_dim, mini.heads }, .f32, 0.5);
    try w.named("blk.{d}.indexer.attn_q_b.weight", .{i}, &.{ mini.q_lora, idx_total }, .f32, 0.5);
    try w.named("blk.{d}.indexer.attn_k.weight", .{i}, &.{ h, mini.idx_dim }, .q8_0, 0);
    try w.named("blk.{d}.indexer.k_norm.weight", .{i}, &.{mini.idx_dim}, .f32, 0.5);
    try w.named("blk.{d}.indexer.k_norm.bias", .{i}, &.{mini.idx_dim}, .f32, 0.5);
    try w.named("blk.{d}.indexer.proj.weight", .{i}, &.{ h, mini.idx_heads }, .f32, 0.5);
    try w.named("blk.{d}.indexer_compressor_gate.weight", .{i}, &.{ h, mini.idx_dim }, .iq4_xs, 0);
    try w.named("blk.{d}.indexer_compressor_ape.weight", .{i}, &.{ mini.idx_dim, mini.idx_kpool }, .f32, 0.3125);
}

fn writeDense(w: *Writer, i: usize) !void {
    const h: u64 = mini.hidden;
    try w.named("blk.{d}.ffn_norm.weight", .{i}, &.{h}, .f32, 1.125);
    try w.named("blk.{d}.ffn_gate.weight", .{i}, &.{ h, mini.dense_ffn }, .q8_0, 0);
    try w.named("blk.{d}.ffn_up.weight", .{i}, &.{ h, mini.dense_ffn }, .q8_0, 0);
    try w.named("blk.{d}.ffn_down.weight", .{i}, &.{ mini.dense_ffn, h }, .f32, 0.5);
}

fn writeSparse(w: *Writer, i: usize) !void {
    const h: u64 = mini.hidden;
    try w.named("blk.{d}.ffn_norm.weight", .{i}, &.{h}, .f32, 1.125);
    try w.named("blk.{d}.ffn_gate_inp.weight", .{i}, &.{ h, mini.experts }, .f32, 0.5);
    try w.named("blk.{d}.exp_probs_b.bias", .{i}, &.{mini.experts}, .f32, 0.4375);
    try w.named("blk.{d}.ffn_gate_exps.weight", .{i}, &.{ h, mini.moe_ffn, mini.experts }, .iq3_s, 0);
    try w.named("blk.{d}.ffn_up_exps.weight", .{i}, &.{ h, mini.moe_ffn, mini.experts }, .iq3_s, 0);
    try w.named("blk.{d}.ffn_down_exps.weight", .{i}, &.{ mini.moe_ffn, h, mini.experts }, .f32, 0.5);
    try w.named("blk.{d}.ffn_gate_shexp.weight", .{i}, &.{ h, mini.shared_ffn }, .q8_0, 0);
    try w.named("blk.{d}.ffn_up_shexp.weight", .{i}, &.{ h, mini.shared_ffn }, .q8_0, 0);
    try w.named("blk.{d}.ffn_down_shexp.weight", .{i}, &.{ mini.shared_ffn, h }, .f32, 0.5);
}

fn writeHc(w: *Writer, i: usize, comptime prefix: []const u8, scale: f32, base: f32) !void {
    try w.named("blk.{d}." ++ prefix ++ "_fn.weight", .{i}, &.{ mini.streams_hidden, mini.mixes }, .f32, 0.5);
    try w.named("blk.{d}." ++ prefix ++ "_scale.weight", .{i}, &.{3}, .f32, scale);
    try w.named("blk.{d}." ++ prefix ++ "_base.weight", .{i}, &.{mini.mixes}, .f32, base);
}

/// Eight main blocks and one drafting block with the layout of the real checkpoint: every
/// fourth block from 3 is MLA, the rest KDA, blocks 0 to 2 dense, the rest sparse.
pub fn buildMiniModel(w: *Writer) !void {
    const h: u64 = mini.hidden;
    try writeMetadata(w);
    for (0..mini.main_layers) |i| {
        try w.named("blk.{d}.attn_norm.weight", .{i}, &.{h}, .f32, 1.0 + @as(f32, @floatFromInt(i)));
        if (isMla(i)) try writeMla(w, i) else try writeKda(w, i);
        if (i < 3) try writeDense(w, i) else try writeSparse(w, i);
        try writeHc(w, i, "hc_attn", 0.75, 0.0625);
        try writeHc(w, i, "hc_ffn", 0.875, 0.1875);
    }

    const m = mini.main_layers;
    try w.named("blk.{d}.attn_norm.weight", .{m}, &.{h}, .f32, 2.0);
    try writeMla(w, m);
    try writeSparse(w, m);
    try w.named("blk.{d}.nextn.enorm.weight", .{m}, &.{h}, .f32, 0.5);
    try w.named("blk.{d}.nextn.hnorm.weight", .{m}, &.{h}, .f32, 0.5);
    try w.named("blk.{d}.nextn.eh_proj.weight", .{m}, &.{ 2 * h, h }, .q8_0, 0);
    try w.named("blk.{d}.nextn.shared_head_norm.weight", .{m}, &.{h}, .f32, 0.5);

    try w.tensor("token_embd.weight", &.{ h, mini.vocab }, .q8_0, 0);
    try w.tensor("output_norm.weight", &.{h}, .f32, 1.0625);
    try w.tensor("output.weight", &.{ h, mini.vocab }, .q6_k, 0);
}

/// Owns the file, the store and the config of one miniature model.
const Fixture = struct {
    tmp: testing.TmpDir,
    store: Store,
    config: Config,

    fn open(skip: ?[]const u8) !Fixture {
        var w = Writer{ .allocator = testing.allocator, .skip = skip };
        defer w.deinit();
        try buildMiniModel(&w);
        const bytes = try w.finish();
        defer testing.allocator.free(bytes);

        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        try writeShard(&tmp, "mini.gguf", bytes);
        const path = try tmpPath(&tmp, "mini.gguf");
        defer testing.allocator.free(path);

        var store = try Store.open(testing.allocator, testing.io, path, .{});
        errdefer store.deinit();
        const config = try Config.fromStore(testing.allocator, &store);
        return .{ .tmp = tmp, .store = store, .config = config };
    }

    fn deinit(self: *Fixture) void {
        self.config.deinit();
        self.store.deinit();
        self.tmp.cleanup();
    }
};

test "the miniature model loads and its drafting head is present" {
    var fx = try Fixture.open(null);
    defer fx.deinit();

    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();
    try testing.expect(model.mtp != null);
}

test "a checkpoint without one drafting tensor still loads, with no drafting head" {
    var fx = try Fixture.open("blk.8.nextn.eh_proj.weight");
    defer fx.deinit();

    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();
    try testing.expect(model.mtp_present);
    try testing.expect(model.mtp == null);
    try testing.expectEqual(@as(usize, 8), model.weights.layers.len);
}

test "shape matches the config" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    try testing.expectEqual(@as(u32, 256), model.shape.hidden);
    try testing.expectEqual(@as(u32, 3), model.shape.streams);
    try testing.expectEqual(@as(u32, 11), model.shape.vocab);
    try testing.expectEqual(@as(usize, 8), model.weights.layers.len);
    try testing.expect(model.mtp_present);
}

test "kda and mla layers land at the indices head_count_kv names" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    var kda_count: usize = 0;
    var mla_count: usize = 0;
    for (model.weights.layers, 0..) |layer, i| {
        switch (layer.attn) {
            .kda => kda_count += 1,
            .mla => {
                mla_count += 1;
                try testing.expect(i == 3 or i == 7);
            },
        }
    }
    try testing.expectEqual(@as(usize, 6), kda_count);
    try testing.expectEqual(@as(usize, 2), mla_count);
}

test "exactly 3 dense layers at 0, 1 and 2, and 5 sparse layers" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    var dense_count: usize = 0;
    var sparse_count: usize = 0;
    for (model.weights.layers, 0..) |layer, i| {
        switch (layer.mlp) {
            .dense => {
                dense_count += 1;
                try testing.expect(i < 3);
            },
            .sparse => sparse_count += 1,
        }
    }
    try testing.expectEqual(@as(usize, 3), dense_count);
    try testing.expectEqual(@as(usize, 5), sparse_count);
}

test "every resolved tensor carries the dims the config implies" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    const kda_weights = model.weights.layers[0].attn.kda.weights;
    try testing.expectEqualSlices(u64, &.{ 16, 256 }, kda_weights.w_q.dims);
    try testing.expectEqualSlices(u64, &.{ 16, 8 }, kda_weights.w_f_b.dims);
    try testing.expectEqual(quant.QuantType.q8_0, kda_weights.w_q.quant);

    const mla_weights = model.weights.layers[3].attn.mla.weights;
    try testing.expectEqualSlices(u64, &.{ 2 * 4, 16 }, mla_weights.w_uk.dims);
    try testing.expectEqualSlices(u64, &.{ 2 * 8, 4 }, mla_weights.w_uv.dims);

    try testing.expectEqualSlices(u64, &.{ 15, 768 }, model.weights.layers[0].hc_attn.fn_w.dims);

    const sparse = model.weights.layers[3].mlp.sparse.weights;
    try testing.expectEqualSlices(u64, &.{ 4, 256 }, sparse.router.dims);
    try testing.expectEqualSlices(u64, &.{ 4, 3, 256 }, sparse.gate_exps.dims);
    try testing.expectEqual(quant.QuantType.iq3_s, sparse.gate_exps.quant);

    try testing.expectEqualSlices(u64, &.{ 11, 256 }, model.weights.embed.dims);
    try testing.expectEqual(quant.QuantType.q6_k, model.weights.lm_head.quant);
    try testing.expectEqualSlices(u64, &.{ 256, 512 }, model.mtp.?.eh_proj.dims);
}

test "f32 vectors come from the tensor of their own block and name" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    for (model.weights.layers, 0..) |layer, i| {
        try testing.expectEqual(@as(usize, 256), layer.attn_norm.len);
        try testing.expectEqual(1.0 + @as(f32, @floatFromInt(i)), layer.attn_norm[0]);
        try testing.expectEqual(@as(usize, 3), layer.hc_attn.hc_scale.len);
        try testing.expectEqual(@as(usize, 15), layer.hc_attn.hc_base.len);
        try testing.expectEqual(@as(f32, 0.75), layer.hc_attn.hc_scale[2]);
        try testing.expectEqual(@as(f32, 0.0625), layer.hc_attn.hc_base[14]);
        try testing.expectEqual(@as(f32, 0.875), layer.hc_ffn.hc_scale[0]);
        try testing.expectEqual(@as(f32, 0.1875), layer.hc_ffn.hc_base[0]);
    }

    const kda_weights = model.weights.layers[0].attn.kda.weights;
    try testing.expectEqual(@as(usize, 2), kda_weights.a_log.len);
    try testing.expectEqual(@as(usize, 16), kda_weights.dt_bias.len);
    try testing.expectEqual(@as(usize, 8), kda_weights.o_norm.len);
    // ssm_a holds -exp(A_log), so the loader takes the log of its magnitude. ln(0.25).
    try testing.expectEqual(@as(f32, -0x1.62e430p+0), kda_weights.a_log[0]);
    try testing.expectEqual(@as(f32, 0.125), kda_weights.dt_bias[15]);
    try testing.expectEqual(@as(f32, 0.375), kda_weights.o_norm[7]);

    const ape = model.weights.layers[3].attn.mla.index_weights.ape;
    try testing.expectEqual(@as(usize, 64), ape.len);
    try testing.expectEqual(@as(f32, 0.3125), ape[63]);
    try testing.expectEqual(@as(f32, 0.4375), model.weights.layers[3].mlp.sparse.weights.router_bias.?[3]);
    try testing.expectEqual(@as(f32, 1.0625), model.weights.final_norm[255]);
}

test "a missing tensor gives error.MissingTensor" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var builder = gguf.Builder.init(testing.allocator);
    defer builder.deinit();
    const bytes = try builder.build(minimal_kvs, .{});
    try writeShard(&tmp, "missing.gguf", bytes);

    const path = try tmpPath(&tmp, "missing.gguf");
    defer testing.allocator.free(path);

    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    var config = try Config.fromStore(testing.allocator, &store);
    defer config.deinit();

    try testing.expectError(error.MissingTensor, loader.load(testing.allocator, &store, config));
}

test "a tensor present with the wrong dims gives error.Malformed" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var builder = gguf.Builder.init(testing.allocator);
    defer builder.deinit();
    const bytes = try builder.build(minimal_kvs, .{
        .{ "blk.0.attn_norm.weight", [_]u64{999}, quant.QuantType.f32 },
    });
    try writeShard(&tmp, "wrongdims.gguf", bytes);

    const path = try tmpPath(&tmp, "wrongdims.gguf");
    defer testing.allocator.free(path);

    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    var config = try Config.fromStore(testing.allocator, &store);
    defer config.deinit();

    try testing.expectError(error.Malformed, loader.load(testing.allocator, &store, config));
}

test "deinit frees every allocation the loader made" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var builder = gguf.Builder.init(testing.allocator);
    defer builder.deinit();
    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 1 } },
            .{ "glm5next.embedding_length", Value{ .u32 = 4 } },
            .{ "glm5next.vocab_size", Value{ .u32 = 5 } },
            .{ "glm5next.attention.head_count", Value{ .u32 = 1 } },
            .{ "glm5next.attention.head_count_kv", gguf.I32Array{ .items = &[_]i32{0} } },
            .{ "glm5next.leading_dense_block_count", Value{ .u32 = 1 } },
            .{ "glm5next.kda.head_dim", Value{ .u32 = 2 } },
            .{ "glm5next.kda.gate_lower_bound", Value{ .f32 = -1.0 } },
            .{ "glm5next.ssm.conv_kernel", Value{ .u32 = 3 } },
            .{ "glm5next.feed_forward_length", Value{ .u32 = 6 } },
            .{ "glm5next.hyper_connection.count", Value{ .u32 = 3 } },
            .{ "glm5next.hyper_connection.epsilon", Value{ .f32 = 1e-6 } },
            .{ "glm5next.hyper_connection.sinkhorn_iterations", Value{ .u32 = 1 } },
            .{ "glm5next.attention.layer_norm_rms_epsilon", Value{ .f32 = 1e-5 } },
            .{ "glm5next.attention.layer_norm_epsilon", Value{ .f32 = 1e-6 } },
        },
        .{
            .{ "blk.0.attn_norm.weight", [_]u64{4}, quant.QuantType.f32 },
            .{ "blk.0.attn_q.weight", [_]u64{ 4, 2 }, quant.QuantType.f32 },
            .{ "blk.0.attn_k.weight", [_]u64{ 4, 2 }, quant.QuantType.f32 },
            .{ "blk.0.attn_v.weight", [_]u64{ 4, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_beta.weight", [_]u64{ 4, 1 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_f_a.weight", [_]u64{ 4, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_f_b.weight", [_]u64{ 2, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_g_a.weight", [_]u64{ 4, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_g_b.weight", [_]u64{ 2, 2 }, quant.QuantType.f32 },
            .{ "blk.0.attn_output.weight", [_]u64{ 2, 4 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_conv1d_q.weight", [_]u64{ 3, 1, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_conv1d_k.weight", [_]u64{ 3, 1, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_conv1d_v.weight", [_]u64{ 3, 1, 2 }, quant.QuantType.f32 },
            .{ "blk.0.ssm_a", [_]u64{1}, quant.QuantType.f32 },
            .{ "blk.0.ssm_dt.bias", [_]u64{2}, quant.QuantType.f32 },
            .{ "blk.0.ssm_norm.weight", [_]u64{2}, quant.QuantType.f32 },
            .{ "blk.0.ffn_norm.weight", [_]u64{4}, quant.QuantType.f32 },
            .{ "blk.0.ffn_gate.weight", [_]u64{ 4, 6 }, quant.QuantType.f32 },
            .{ "blk.0.ffn_up.weight", [_]u64{ 4, 6 }, quant.QuantType.f32 },
            .{ "blk.0.ffn_down.weight", [_]u64{ 6, 4 }, quant.QuantType.f32 },
            .{ "blk.0.hc_attn_fn.weight", [_]u64{ 12, 15 }, quant.QuantType.f32 },
            .{ "blk.0.hc_attn_scale.weight", [_]u64{3}, quant.QuantType.f32 },
            .{ "blk.0.hc_attn_base.weight", [_]u64{15}, quant.QuantType.f32 },
            .{ "blk.0.hc_ffn_fn.weight", [_]u64{ 12, 15 }, quant.QuantType.f32 },
            .{ "blk.0.hc_ffn_scale.weight", [_]u64{3}, quant.QuantType.f32 },
            .{ "blk.0.hc_ffn_base.weight", [_]u64{15}, quant.QuantType.f32 },
            .{ "token_embd.weight", [_]u64{ 4, 5 }, quant.QuantType.f32 },
            .{ "output_norm.weight", [_]u64{4}, quant.QuantType.f32 },
            .{ "output.weight", [_]u64{ 4, 5 }, quant.QuantType.f32 },
        },
    );
    try writeShard(&tmp, "ok.gguf", bytes);

    const path = try tmpPath(&tmp, "ok.gguf");
    defer testing.allocator.free(path);

    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    var config = try Config.fromStore(testing.allocator, &store);
    defer config.deinit();

    var model = try loader.load(testing.allocator, &store, config);
    defer model.deinit();
    const embed = model.weights.embed.data;
    const gate = model.weights.layers[0].mlp.dense.weights.gate.data;
    try testing.expect(try model.placeActive(&.{}, null, false) > 0);
    try testing.expectEqual(0, try model.placeActive(&.{}, null, false));
    try testing.expect(embed.ptr != model.weights.embed.data.ptr);
    try testing.expect(gate.ptr != model.weights.layers[0].mlp.dense.weights.gate.data.ptr);
    try testing.expectEqualSlices(u8, embed, model.weights.embed.data);
    try testing.expectEqualSlices(u8, gate, model.weights.layers[0].mlp.dense.weights.gate.data);

    try testing.expectEqual(@as(usize, 1), config.block_count);
}

test "an architecture other than glm5next gives error.UnsupportedArchitecture" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var builder = gguf.Builder.init(testing.allocator);
    defer builder.deinit();
    const bytes = try builder.build(
        .{
            .{ "general.architecture", Value{ .string = "llama" } },
            .{ "llama.block_count", Value{ .u32 = 1 } },
            .{ "llama.embedding_length", Value{ .u32 = 4 } },
            .{ "llama.vocab_size", Value{ .u32 = 4 } },
            .{ "llama.attention.head_count", Value{ .u32 = 1 } },
        },
        .{},
    );
    try writeShard(&tmp, "wrongarch.gguf", bytes);

    const path = try tmpPath(&tmp, "wrongarch.gguf");
    defer testing.allocator.free(path);

    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    var config = try Config.fromStore(testing.allocator, &store);
    defer config.deinit();

    try testing.expectError(error.UnsupportedArchitecture, loader.load(testing.allocator, &store, config));
}

// The scalars below have no tensor to check them against, and several have no metadata key
// at all, so a wrong derivation loads happily and produces quiet nonsense. Pin every one.
test "the derived scalars are the values the reference uses" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    // The GGUF states no post multiplier, so this is the reference default. It is NOT
    // (streams - 1) / streams, which would be 2/3 here.
    try testing.expectEqual(@as(f32, 2.0), model.shape.post_mult);
    try testing.expectEqual(@as(u32, 20), model.shape.sinkhorn_repeat);

    // Every RMS norm takes the rms epsilon. Only the indexer key norm, which is a real
    // LayerNorm, takes the other one.
    try testing.expectEqual(@as(f32, 1.0e-5), model.shape.norm_eps);
    try testing.expectEqual(@as(f32, 1.0e-5), model.shape.rms_eps);
    try testing.expectEqual(@as(f32, 1.0e-6), model.shape.hc_eps);

    const k = model.weights.layers[0].attn.kda;
    try testing.expectEqual(@as(f32, 1.0e-5), k.shape.eps);
    try testing.expectEqual(@as(f32, -5.0), k.shape.lower_bound);
    try testing.expectEqual(@as(u32, 2), k.shape.heads);
    try testing.expectEqual(@as(u32, 8), k.shape.head_dim);
    try testing.expectEqual(@as(u32, 3), k.shape.conv_kernel);

    const m = model.weights.layers[3].attn.mla;
    try testing.expectEqual(@as(f32, 1.0e-5), m.shape.eps);
    // 16 wide heads, so the attention scale is one quarter.
    try testing.expectEqual(@as(f32, 0.25), m.shape.sm_scale);
    try testing.expectEqual(@as(u32, 4), m.shape.kv_lora_rank);
    try testing.expectEqual(@as(u32, 16), m.shape.qk_head_dim);
    try testing.expectEqual(@as(u32, 8), m.shape.v_head_dim);

    try testing.expectEqual(@as(f32, 1.0e-6), m.index_shape.eps);
    // 2 heads of 32, so the indexer weight scale is one eighth.
    try testing.expectEqual(@as(f32, 0.125), m.index_shape.w_scale);
    try testing.expectEqual(@as(u32, 2), m.index_shape.index_kpool);
    try testing.expectEqual(@as(u32, mini.idx_topk), m.index_shape.index_topk);
}

test "the router and swiglu parameters match the metadata" {
    var fx = try Fixture.open(null);
    defer fx.deinit();
    var model = try loader.load(testing.allocator, &fx.store, fx.config);
    defer model.deinit();

    // The clamp array holds 10 + block index, so each layer shows which entry it read.
    for (model.weights.layers, 0..) |layer, i| {
        const want: f32 = 10.0 + @as(f32, @floatFromInt(i));
        switch (layer.mlp) {
            .sparse => |s| {
                try testing.expectEqual(@as(u32, 2), s.params.router.top_k);
                try testing.expect(s.params.router.normalize);
                try testing.expectEqual(@as(f32, 2.5), s.params.router.scale);
                try testing.expectEqual(@as(f32, 1.0e-5), s.params.ffn.eps);
                try testing.expectEqual(want, s.params.ffn.swiglu_limit.?);
            },
            .dense => |d| {
                try testing.expectEqual(@as(f32, 1.0e-5), d.params.eps);
                try testing.expectEqual(want, d.params.swiglu_limit.?);
            },
        }
    }
    try testing.expectEqual(@as(f32, 18.0), model.mtp.?.mlp_params.ffn.swiglu_limit.?);
}
