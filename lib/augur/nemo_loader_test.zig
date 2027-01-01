const std = @import("std");
const augur_weights = @import("augur-weights");
const Store = augur_weights.Store;
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const loader = @import("nemo_loader.zig");

const testing = std.testing;
const params_json = @embedFile("testdata/nemo_params.json");

pub const tiny_params =
    \\{"n_layers": 5, "dim": 8, "hidden_dim": 16, "n_heads": 2, "n_kv_heads": 1,
    \\ "head_dim": 4, "vocab_size": 6, "norm_eps": 1e-5, "hybrid_layer_pattern": "MM*E-",
    \\ "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 4, "v_head_dim": 2,
    \\         "conv_kernel_size": 4, "num_householder": 2},
    \\ "moe": {"num_experts": 2, "num_experts_per_tok": 1, "num_shared_experts": 1,
    \\         "expert_hidden_dim": 6, "expert_latent_dim": 4, "routed_scale": 1.5},
    \\ "dsa": {"topk": 4, "n_heads": 2, "head_dim": 4},
    \\ "mtp": {"n_layers": 1, "depth": 3}}
;

pub const Entry = struct {
    name: []const u8,
    dims: []const u64,
    dtype: []const u8 = "BF16",
    /// Stored bytes, or null for a filler of ones.
    bytes: ?[]const u8 = null,
};

const Table = struct {
    arena: std.mem.Allocator,
    entries: std.ArrayList(Entry) = .empty,

    fn add(self: *Table, comptime fmt: []const u8, args: anytype, dims: []const u64) !void {
        const name = try self.arena.print(fmt, args);
        try self.entries.append(self.arena, .{ .name = name, .dims = try self.arena.dupe(u64, dims) });
    }

    fn addAs(self: *Table, dtype: []const u8, comptime fmt: []const u8, args: anytype, dims: []const u64) !void {
        try self.add(fmt, args, dims);
        self.entries.items[self.entries.items.len - 1].dtype = dtype;
    }

    fn connection(self: *Table, layer: u32, comptime prefix: []const u8) !void {
        const f = "layers.{d}." ++ prefix;
        try self.add(f ++ ".reader.read_logit", .{layer}, &.{3});
        try self.add(f ++ ".writer.write_logit", .{layer}, &.{3});
        try self.add(f ++ ".writer.discount.retention_logit", .{layer}, &.{3});
    }
};

/// Every non expert tensor the loader must bind, derived from the config dimensions only.
pub fn expectedTable(arena: std.mem.Allocator, c: NemoConfig) !std.ArrayList(Entry) {
    var t: Table = .{ .arena = arena };
    const dim: u64 = c.dim;
    const vocab: u64 = c.vocab_size;
    try t.add("tok_embeddings.weight", .{}, &.{ vocab, dim });
    try t.add("norm.weight", .{}, &.{dim});
    try t.add("wide_residual_readout.read_logit", .{}, &.{3});
    try t.add("output.weight", .{}, &.{ vocab, dim });

    const g = c.gdp;
    const q_ch: u64 = g.n_qk_heads * g.qk_head_dim;
    const k_ch: u64 = q_ch * g.num_householder;
    const v_ch: u64 = g.n_v_heads * g.num_householder * g.v_head_dim;
    const o_ch: u64 = g.n_v_heads * g.v_head_dim;
    const att_rows: u64 = c.n_heads * c.head_dim;
    const kv_rows: u64 = c.n_kv_heads * c.head_dim;
    const idx_rows: u64 = c.dsa.n_heads * c.dsa.head_dim;
    const idx_dim: u64 = c.dsa.head_dim;
    const latent: u64 = c.moe.expert_latent_dim;
    const hidden: u64 = c.moe.expert_hidden_dim;
    const experts: u64 = c.moe.num_experts;

    for (c.kinds, c.checkpoint_layer) |kind, l| {
        switch (kind) {
            .gdp => {
                try t.add("layers.{d}.attention_norm.weight", .{l}, &.{dim});
                try t.add("layers.{d}.attention.wq.weight", .{l}, &.{ q_ch, dim });
                try t.add("layers.{d}.attention.wk.weight", .{l}, &.{ k_ch, dim });
                try t.add("layers.{d}.attention.wv.weight", .{l}, &.{ v_ch, dim });
                try t.add("layers.{d}.attention.wo.weight", .{l}, &.{ dim, o_ch });
                try t.add("layers.{d}.attention.wo_gate.weight", .{l}, &.{ o_ch, dim });
                try t.add("layers.{d}.attention.w_beta.weight", .{l}, &.{ g.n_v_heads * g.num_householder, dim });
                try t.add("layers.{d}.attention.w_decay.weight", .{l}, &.{ g.n_v_heads, dim });
                try t.add("layers.{d}.attention.decay.A_log", .{l}, &.{g.n_v_heads});
                try t.add("layers.{d}.attention.decay.dt_bias", .{l}, &.{g.n_v_heads});
                try t.add("layers.{d}.attention.q_conv1d.weight", .{l}, &.{ q_ch, g.conv_kernel_size });
                try t.add("layers.{d}.attention.k_conv1d.weight", .{l}, &.{ k_ch, g.conv_kernel_size });
                try t.add("layers.{d}.attention.v_conv1d.weight", .{l}, &.{ v_ch, g.conv_kernel_size });
                try t.add("layers.{d}.attention.o_norm.weight", .{l}, &.{o_ch});
                try t.connection(l, "attention_connection");
            },
            .sparse_attn => {
                try t.add("layers.{d}.attention_norm.weight", .{l}, &.{dim});
                try t.add("layers.{d}.attention.wq.weight", .{l}, &.{ att_rows, dim });
                try t.add("layers.{d}.attention.wk.weight", .{l}, &.{ kv_rows, dim });
                try t.add("layers.{d}.attention.wv.weight", .{l}, &.{ kv_rows, dim });
                try t.add("layers.{d}.attention.wo.weight", .{l}, &.{ dim, att_rows });
                try t.add("layers.{d}.attention.indexer.wq_b.weight", .{l}, &.{ idx_rows, dim });
                try t.add("layers.{d}.attention.indexer.wk.weight", .{l}, &.{ idx_dim, dim });
                try t.add("layers.{d}.attention.indexer.weights_proj.weight", .{l}, &.{ c.dsa.n_heads, dim });
                try t.add("layers.{d}.attention.indexer.q_input_norm.weight", .{l}, &.{dim});
                try t.add("layers.{d}.attention.indexer.q_input_norm.bias", .{l}, &.{dim});
                try t.add("layers.{d}.attention.indexer.k_norm.weight", .{l}, &.{idx_dim});
                try t.add("layers.{d}.attention.indexer.k_norm.bias", .{l}, &.{idx_dim});
                try t.connection(l, "attention_connection");
            },
            .moe => {
                try t.add("layers.{d}.ffn_norm.weight", .{l}, &.{dim});
                try t.connection(l, "ffn_connection");
                try t.add("layers.{d}.gate.weight", .{l}, &.{ experts, dim });
                try t.addAs("F32", "layers.{d}.router_biases", .{l}, &.{experts});
                try t.add("layers.{d}.routed_expert_down_proj.weight", .{l}, &.{ latent, dim });
                try t.add("layers.{d}.routed_expert_up_proj.weight", .{l}, &.{ dim, latent });
                try t.add("layers.{d}.routed_expert_norm.weight", .{l}, &.{latent});
                try t.add("layers.{d}.shortcut_moe_pre_norm.weight", .{l}, &.{dim});
                try t.add("layers.{d}.shortcut_moe_reader.read_logit", .{l}, &.{3});
                try t.add("layers.{d}.shared_experts.w1.weight", .{l}, &.{ hidden, dim });
                try t.add("layers.{d}.shared_experts.w2.weight", .{l}, &.{ dim, hidden });
            },
            .dense => {
                try t.add("layers.{d}.ffn_norm.weight", .{l}, &.{dim});
                try t.connection(l, "ffn_connection");
                try t.add("layers.{d}.ffn.ffn.w1.weight", .{l}, &.{ c.ffn_hidden_dim, dim });
                try t.add("layers.{d}.ffn.ffn.w2.weight", .{l}, &.{ dim, c.ffn_hidden_dim });
            },
        }
    }
    return t.entries;
}

fn tmpPath(allocator: std.mem.Allocator, tmp: *const testing.TmpDir, name: []const u8) ![]u8 {
    return allocator.print(".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

/// Writes a safetensors file. Entries without bytes hold ones in their own dtype.
fn writeTiny(tmp: *const testing.TmpDir, entries: []const Entry) !void {
    return writeShard(tmp, "tiny.safetensors", entries);
}

pub fn writeShard(tmp: *const testing.TmpDir, file_name: []const u8, entries: []const Entry) !void {
    const gpa = testing.allocator;
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(gpa);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(gpa);

    try header.append(gpa, '{');
    for (entries, 0..) |entry, i| {
        var count: usize = 1;
        for (entry.dims) |d| count *= d;
        const start = data.items.len;
        if (entry.bytes) |bytes| {
            try testing.expectEqual(count * elementBytes(entry.dtype), bytes.len);
            try data.appendSlice(gpa, bytes);
        } else {
            const one: []const u8 = if (std.mem.eql(u8, entry.dtype, "BF16"))
                &.{ 0x80, 0x3F }
            else if (std.mem.eql(u8, entry.dtype, "F32"))
                &.{ 0, 0, 0x80, 0x3F }
            else
                &.{0};
            for (0..count) |_| try data.appendSlice(gpa, one);
        }
        if (i != 0) try header.append(gpa, ',');
        try header.print(gpa, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ entry.name, entry.dtype });
        for (entry.dims, 0..) |d, k| {
            if (k != 0) try header.append(gpa, ',');
            try header.print(gpa, "{d}", .{d});
        }
        try header.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try header.append(gpa, '}');

    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    const file = try tmp.dir.createFile(testing.io, file_name, .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, &len, 0);
    try file.writePositionalAll(testing.io, header.items, 8);
    try file.writePositionalAll(testing.io, data.items, 8 + header.items.len);
}

fn elementBytes(dtype: []const u8) usize {
    if (std.mem.eql(u8, dtype, "BF16")) return 2;
    if (std.mem.eql(u8, dtype, "F32")) return 4;
    return 1;
}

/// Replaces the filler of the named tensor with bytes cut from the checkpoint.
fn setBytes(entries: []Entry, name: []const u8, bytes: []const u8) !void {
    for (entries) |*entry| {
        if (std.mem.eql(u8, entry.name, name)) {
            entry.bytes = bytes;
            return;
        }
    }
    return error.TestUnexpectedResult;
}

fn openTiny(tmp: *const testing.TmpDir) !Store {
    const path = try tmpPath(testing.allocator, tmp, "tiny.safetensors");
    defer testing.allocator.free(path);
    return Store.open(testing.allocator, testing.io, path, .{});
}

fn endsWithCount(names: []const []const u8, suffix: []const u8) usize {
    var n: usize = 0;
    for (names) |name| {
        if (std.mem.endsWith(u8, name, suffix)) n += 1;
    }
    return n;
}

/// Asserts the claimed names are unique and equal to `want` as sets.
fn expectClaimed(arena: std.mem.Allocator, claimed: []const []const u8, want: []const Entry) !void {
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    for (claimed) |name| {
        const slot = try seen.getOrPut(arena, name);
        if (slot.found_existing) {
            std.debug.print("claimed twice: {s}\n", .{name});
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(want.len, claimed.len);
    for (want) |entry| {
        if (!seen.contains(entry.name)) {
            std.debug.print("not claimed: {s}\n", .{entry.name});
            return error.TestUnexpectedResult;
        }
    }
}

// Bytes of layers.0 tensors cut from the checkpoint. The values in the test are the numpy
// float32 conversion of the same bytes.
const l0_read = [_]u8{ 0x3d, 0xc0, 0x3d, 0xc0, 0x3d, 0xc0 };
const l0_write = [_]u8{ 0x95, 0xc0, 0x9b, 0xc1, 0x5b, 0xc0 };
const l0_retention = [_]u8{ 0xaa, 0xc0, 0xb8, 0xc0, 0x6d, 0xbf };
const l0_a_log = [_]u8{ 0x17, 0x40, 0x3e, 0x40 };
const l0_dt_bias = [_]u8{ 0x87, 0xc0, 0x25, 0xc0 };
// Four bytes of a F32 router bias: 1.5 and -2.0.
const bias_bytes = [_]u8{ 0x00, 0x00, 0xc0, 0x3f, 0x00, 0x00, 0x00, 0xc0 };

test "tiny checkpoint binds every tensor of every kind" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);
    try setBytes(table.items, "layers.0.attention_connection.reader.read_logit", &l0_read);
    try setBytes(table.items, "layers.0.attention_connection.writer.write_logit", &l0_write);
    try setBytes(table.items, "layers.0.attention_connection.writer.discount.retention_logit", &l0_retention);
    try setBytes(table.items, "layers.0.attention.decay.A_log", &l0_a_log);
    try setBytes(table.items, "layers.0.attention.decay.dt_bias", &l0_dt_bias);
    try setBytes(table.items, "layers.2.router_biases", &bias_bytes);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTiny(&tmp, table.items);
    var store = try openTiny(&tmp);
    defer store.deinit();

    var model = try loader.load(testing.allocator, &store, cfg);
    defer model.deinit();

    try testing.expectEqual(@as(usize, 2), model.gdp.len);
    try testing.expectEqual(@as(usize, 1), model.sparse.len);
    try testing.expectEqual(@as(usize, 1), model.moe.len);
    try testing.expectEqual(@as(usize, 1), model.dense.len);
    try testing.expectEqual(@as(usize, 3), endsWithCount(model.claimed, "attention_norm.weight"));
    try testing.expectEqual(@as(usize, 2), endsWithCount(model.claimed, "ffn_norm.weight"));
    try expectClaimed(arena, model.claimed, table.items);

    try testing.expectEqualSlices(u32, &.{ 0, 1, 0, 0, 0 }, model.slot_of);
    try testing.expectEqual(@as(u32, 2), model.moe[0].checkpoint_layer);
    try testing.expectEqual(@as(usize, 8), model.moe[0].ffn_norm.len);
    try testing.expectEqualSlices(f32, &.{ 1.5, -2.0 }, model.moe[0].router_biases);
    try testing.expectEqual(@as(usize, 32), model.gdp[1].q_conv.len);
    try testing.expectEqual([3]f32{ -0x1.7ap+1, -0x1.7ap+1, -0x1.7ap+1 }, model.gdp[0].connection.read);
    try testing.expectEqual([3]f32{ -0x1.2ap+2, -0x1.36p+4, -0x1.b6p+1 }, model.gdp[0].connection.write);
    try testing.expectEqual([3]f32{ -0x1.54p+2, -0x1.7p+2, -0x1.dap-1 }, model.gdp[0].connection.retention);
    try testing.expectEqualSlices(f32, &.{ 0x1.2ep+1, 0x1.7cp+1 }, model.gdp[0].a_log);
    try testing.expectEqualSlices(f32, &.{ -0x1.0ep+2, -0x1.4ap+1 }, model.gdp[0].dt_bias);
    try testing.expectEqual([3]f32{ 1, 1, 1 }, model.gdp[1].connection.retention);
    try testing.expectEqual(@as(u64, 4), model.moe[0].down_proj.dims[0]);
    try testing.expect(model.moe[0].gate.quant == .bf16);

    try testing.expectError(error.MissingTensor, model.expert(0, 0, .w1));
    try testing.expectError(error.MissingTensor, model.expert(0, 2, .w1));
}

test "tiny checkpoint missing a tensor names the error" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);

    for ([_][]const u8{ "layers.2.gate.weight", "layers.0.attention.decay.A_log", "output.weight" }) |gone| {
        var kept: std.ArrayList(Entry) = .empty;
        for (table.items) |entry| {
            if (!std.mem.eql(u8, entry.name, gone)) try kept.append(arena, entry);
        }
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTiny(&tmp, kept.items);
        var store = try openTiny(&tmp);
        defer store.deinit();

        try testing.expectError(error.MissingTensor, loader.load(testing.allocator, &store, cfg));
    }
}

test "tiny checkpoint with a wrong shape is malformed" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);
    for (table.items) |*entry| {
        if (std.mem.eql(u8, entry.name, "layers.2.routed_expert_up_proj.weight")) entry.dims = &.{ 4, 8 };
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTiny(&tmp, table.items);
    var store = try openTiny(&tmp);
    defer store.deinit();

    try testing.expectError(error.Malformed, loader.load(testing.allocator, &store, cfg));
}

test "tiny config that points a moe sublayer at an empty layer is rejected" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTiny(&tmp, table.items);
    var store = try openTiny(&tmp);
    defer store.deinit();

    cfg.checkpoint_layer[3] = 3;
    try testing.expectError(error.MissingTensor, loader.load(testing.allocator, &store, cfg));
}

// Names, shapes and dtypes copied from the checkpoint headers for layers 0 (gdp mixer),
// 1 (dense) and 5 (sparse attention, which also stores the tensors of the moe after it).
const real_layers = [_]Entry{
    .{ .name = "layers.0.attention.decay.A_log", .dims = &.{24}, .dtype = "BF16" },
    .{ .name = "layers.0.attention.decay.dt_bias", .dims = &.{24}, .dtype = "BF16" },
    .{ .name = "layers.0.attention.k_conv1d.weight", .dims = &.{ 9216, 4 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.o_norm.weight", .dims = &.{1536}, .dtype = "BF16" },
    .{ .name = "layers.0.attention.q_conv1d.weight", .dims = &.{ 3072, 4 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.v_conv1d.weight", .dims = &.{ 4608, 4 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.w_beta.weight", .dims = &.{ 72, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.w_decay.weight", .dims = &.{ 24, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.wk.weight", .dims = &.{ 9216, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.wo.weight", .dims = &.{ 3072, 1536 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.wo_gate.weight", .dims = &.{ 1536, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.wq.weight", .dims = &.{ 3072, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention.wv.weight", .dims = &.{ 4608, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.0.attention_connection.reader.read_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.0.attention_connection.writer.discount.retention_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.0.attention_connection.writer.write_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.0.attention_norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.1.ffn.ffn.w1.weight", .dims = &.{ 12288, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.1.ffn.ffn.w2.weight", .dims = &.{ 3072, 12288 }, .dtype = "BF16" },
    .{ .name = "layers.1.ffn_connection.reader.read_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.1.ffn_connection.writer.discount.retention_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.1.ffn_connection.writer.write_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.1.ffn_norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.k_norm.bias", .dims = &.{128}, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.k_norm.weight", .dims = &.{128}, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.q_input_norm.bias", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.q_input_norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.weights_proj.weight", .dims = &.{ 4, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.wk.weight", .dims = &.{ 128, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention.indexer.wq_b.weight", .dims = &.{ 512, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention.wk.weight", .dims = &.{ 256, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention.wo.weight", .dims = &.{ 3072, 4096 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention.wq.weight", .dims = &.{ 4096, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention.wv.weight", .dims = &.{ 256, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.attention_connection.reader.read_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.5.attention_connection.writer.discount.retention_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.5.attention_connection.writer.write_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.5.attention_norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.5.ffn_connection.reader.read_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.5.ffn_connection.writer.discount.retention_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.5.ffn_connection.writer.write_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "layers.5.ffn_norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.5.gate.weight", .dims = &.{ 512, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.routed_expert_down_proj.weight", .dims = &.{ 768, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.routed_expert_norm.weight", .dims = &.{768}, .dtype = "BF16" },
    .{ .name = "layers.5.routed_expert_up_proj.weight", .dims = &.{ 3072, 768 }, .dtype = "BF16" },
    .{ .name = "layers.5.router_biases", .dims = &.{512}, .dtype = "F32" },
    .{ .name = "layers.5.shared_experts.w1.weight", .dims = &.{ 4096, 3072 }, .dtype = "BF16" },
    .{ .name = "layers.5.shared_experts.w2.weight", .dims = &.{ 3072, 4096 }, .dtype = "BF16" },
    .{ .name = "layers.5.shortcut_moe_pre_norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "layers.5.shortcut_moe_reader.read_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "tok_embeddings.weight", .dims = &.{ 262144, 3072 }, .dtype = "BF16" },
    .{ .name = "norm.weight", .dims = &.{3072}, .dtype = "BF16" },
    .{ .name = "wide_residual_readout.read_logit", .dims = &.{3}, .dtype = "BF16" },
    .{ .name = "output.weight", .dims = &.{ 262144, 3072 }, .dtype = "BF16" },
};

fn countPrefix(entries: []const Entry, prefix: []const u8) usize {
    var n: usize = 0;
    for (entries) |entry| {
        if (std.mem.startsWith(u8, entry.name, prefix)) n += 1;
    }
    return n;
}

test "real config table has the names, shapes and dtypes of the checkpoint headers" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, params_json);
    defer cfg.deinit();
    try testing.expectEqual(@as(usize, 32), cfg.indicesOf(.gdp).len);
    try testing.expectEqual(@as(usize, 8), cfg.indicesOf(.sparse_attn).len);
    try testing.expectEqual(@as(usize, 28), cfg.indicesOf(.moe).len);
    try testing.expectEqual(@as(usize, 4), cfg.indicesOf(.dense).len);
    try testing.expect(cfg.kinds[5] == .sparse_attn);
    try testing.expect(cfg.kinds[12] == .sparse_attn);
    for (cfg.kinds, cfg.checkpoint_layer, 0..) |kind, layer, i| {
        if (kind == .moe) try testing.expectEqual(@as(u32, @intCast(i - 1)), layer);
    }

    const table = try expectedTable(arena, cfg);
    var by_name: std.StringHashMapUnmanaged(Entry) = .empty;
    for (table.items) |entry| {
        const slot = try by_name.getOrPut(arena, entry.name);
        try testing.expect(!slot.found_existing);
        slot.value_ptr.* = entry;
    }
    for (real_layers) |want| {
        const got = by_name.get(want.name) orelse {
            std.debug.print("table lacks the checkpoint tensor {s}\n", .{want.name});
            return error.TestUnexpectedResult;
        };
        try testing.expectEqualSlices(u64, want.dims, got.dims);
        try testing.expectEqualStrings(want.dtype, got.dtype);
    }
    for ([_][]const u8{ "layers.0.", "layers.1.", "layers.5." }) |prefix| {
        try testing.expectEqual(countPrefix(&real_layers, prefix), countPrefix(table.items, prefix));
    }
    // Index of the checkpoint holds 1056 tensors outside the experts, mtp, qscale and vision names.
    try testing.expectEqual(@as(usize, 1056), table.items.len);
}

const expert_names = [_][]const u8{
    "layers.2.experts.0.w1.weight",
    "layers.2.experts.0.w1.weight_scale",
    "layers.2.experts.0.w2.weight",
    "layers.2.experts.0.w2.weight_scale",
    "layers.2.experts.1.w1.weight",
    "layers.2.experts.1.w1.weight_scale",
    "layers.2.experts.1.w2.weight",
    "layers.2.experts.1.w2.weight_scale",
};

const skipped = [_]Entry{
    .{ .name = "layers.2.attention.wq.qscale_weight", .dims = &.{ 8, 1 }, .dtype = "F32" },
    .{ .name = "layers.4.ffn.ffn.w1.qscale_weight", .dims = &.{ 16, 1 }, .dtype = "F32" },
    .{ .name = "mtp_linear.weight", .dims = &.{ 8, 16 } },
    .{ .name = "mtp_norm_e.weight", .dims = &.{8} },
    .{ .name = "mtp_layers.0.attention.indexer.k_norm.bias", .dims = &.{4} },
    .{ .name = "vision_encoder.ln_pre.weight", .dims = &.{4} },
    .{ .name = "patch_merger.merging_layer.weight", .dims = &.{ 4, 8 } },
    .{ .name = "pre_mm_projector_norm.weight", .dims = &.{4} },
    .{ .name = "vision_language_adapter.w_in.weight", .dims = &.{ 8, 4 } },
};

/// The model tensors, the skipped groups and the experts stored under `expert_layer`.
fn withExtras(arena: std.mem.Allocator, base: []const Entry, expert_layer: u32, without: ?[]const u8) ![]Entry {
    var all: std.ArrayList(Entry) = .empty;
    try all.appendSlice(arena, base);
    try all.appendSlice(arena, &skipped);
    for (expert_names) |name| {
        const renamed = try arena.print("layers.{d}{s}", .{ expert_layer, name["layers.2".len..] });
        if (without) |gone| {
            if (std.mem.eql(u8, renamed, gone)) continue;
        }
        try all.append(arena, .{ .name = renamed, .dims = &.{ 2, 3 }, .dtype = "U8" });
    }
    return all.items;
}

const Group = struct {
    fn of(name: []const u8) []const u8 {
        if (std.mem.indexOf(u8, name, ".experts.") != null) return "expert";
        if (std.mem.endsWith(u8, name, ".qscale_weight")) return "qscale";
        if (std.mem.startsWith(u8, name, "mtp_")) return "mtp";
        for ([_][]const u8{ "vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter." }) |p| {
            if (std.mem.startsWith(u8, name, p)) return "vision";
        }
        return "unexpected";
    }
};

test "unclaimed tensors are exactly the expert, qscale, mtp and vision names" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);
    const all = try withExtras(arena, table.items, 2, null);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeTiny(&tmp, all);
    var store = try openTiny(&tmp);
    defer store.deinit();
    var model = try loader.load(testing.allocator, &store, cfg);
    defer model.deinit();
    try expectClaimed(arena, model.claimed, table.items);

    var claimed: std.StringHashMapUnmanaged(void) = .empty;
    for (model.claimed) |name| try claimed.put(arena, name, {});
    var counts: std.StringArrayHashMapUnmanaged(usize) = .empty;
    var bound: usize = 0;
    for (0..store.tensorCount()) |i| {
        const name = (try store.tensorAt(i)).name;
        if (claimed.contains(name)) {
            bound += 1;
            continue;
        }
        const slot = try counts.getOrPutValue(arena, Group.of(name), 0);
        slot.value_ptr.* += 1;
    }
    try testing.expectEqual(table.items.len, bound);
    try testing.expectEqual(@as(usize, 0), counts.get("unexpected") orelse 0);
    try testing.expectEqual(@as(usize, 8), counts.get("expert").?);
    try testing.expectEqual(@as(usize, 2), counts.get("qscale").?);
    try testing.expectEqual(@as(usize, 3), counts.get("mtp").?);
    try testing.expectEqual(@as(usize, 4), counts.get("vision").?);
    try testing.expectEqualStrings("unexpected", Group.of("layers.0.attention.wqq.weight"));
}

test "every tensor the loader binds is needed, and a renamed one is missing" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);

    for (table.items, 0..) |entry, at| {
        var kept: std.ArrayList(Entry) = .empty;
        try kept.appendSlice(arena, table.items);
        kept.items[at].name = try arena.print("{s}_", .{entry.name});
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTiny(&tmp, kept.items);
        var store = try openTiny(&tmp);
        defer store.deinit();
        var model = loader.load(testing.allocator, &store, cfg) catch |err| {
            try testing.expect(err == error.MissingTensor);
            continue;
        };
        model.deinit();
        std.debug.print("renamed tensor was still loaded: {s}\n", .{entry.name});
        return error.TestUnexpectedResult;
    }
}

test "expert view reads the tensors stored under the checkpoint index before the moe" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg = try NemoConfig.fromParams(testing.allocator, tiny_params);
    defer cfg.deinit();
    const table = try expectedTable(arena, cfg);
    try testing.expectEqual(@as(u32, 3), cfg.indicesOf(.moe)[0]);

    // Stored under index 2, the shape check runs and rejects the tiny matrices.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTiny(&tmp, try withExtras(arena, table.items, 2, null));
        var store = try openTiny(&tmp);
        defer store.deinit();
        var model = try loader.load(testing.allocator, &store, cfg);
        defer model.deinit();
        for (expert_names) |name| _ = try store.tensorByName(name);
        for (0..2) |e| {
            try testing.expectError(error.Malformed, model.expert(0, e, .w1));
            try testing.expectError(error.Malformed, model.expert(0, e, .w2));
        }
        try testing.expectError(error.MissingTensor, model.expert(0, 2, .w1));
    }
    // Stored under the index of the moe sublayer itself, nothing is found.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTiny(&tmp, try withExtras(arena, table.items, 3, null));
        var store = try openTiny(&tmp);
        defer store.deinit();
        var model = try loader.load(testing.allocator, &store, cfg);
        defer model.deinit();
        for (0..2) |e| try testing.expectError(error.MissingTensor, model.expert(0, e, .w1));
    }
    // A missing weight or scale tensor of one expert stops only that expert matrix.
    for ([_][]const u8{ "layers.2.experts.1.w2.weight_scale", "layers.2.experts.1.w2.weight" }) |gone| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeTiny(&tmp, try withExtras(arena, table.items, 2, gone));
        var store = try openTiny(&tmp);
        defer store.deinit();
        var model = try loader.load(testing.allocator, &store, cfg);
        defer model.deinit();
        try testing.expectError(error.MissingTensor, model.expert(0, 1, .w2));
        try testing.expectError(error.Malformed, model.expert(0, 1, .w1));
        try testing.expectError(error.Malformed, model.expert(0, 0, .w2));
    }
}
