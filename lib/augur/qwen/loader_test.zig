const std = @import("std");
const augur_weights = @import("augur-weights");
const Store = augur_weights.Store;
const Config = @import("Config.zig").Config;
const loader = @import("loader.zig");
const ngram = @import("ngram.zig");
const tiny = @import("tiny.zig");

const testing = std.testing;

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

    fn hyper(self: *Table, comptime prefix: []const u8, args: anytype, c: Config, inject: bool) !void {
        const width: u64 = c.residualWidth();
        const rank: u64 = c.hyper_rank;
        try self.add(prefix ++ ".hc_norm.weight", args, &.{width});
        try self.add(prefix ++ ".input_mix_weight_down.weight", args, &.{ rank, width });
        try self.add(prefix ++ ".input_mix_weight_up.weight", args, &.{ width, rank });
        if (inject) try self.add(prefix ++ ".block_inject_weight.weight", args, &.{ c.streams, width });
    }

    /// One layer. `root` is a format with the layer number and ends in a dot.
    fn layer(self: *Table, comptime root: []const u8, args: anytype, kind: @import("Config.zig").LayerKind, c: Config) !void {
        const hidden: u64 = c.hidden;
        try self.hyper(root ++ "attn_hyper_connection", args, c, true);
        try self.hyper(root ++ "mlp_hyper_connection", args, c, true);
        switch (kind) {
            .delta_net => {
                const d = c.delta;
                try self.add(root ++ "linear_attn.in_proj_qkv.weight", args, &.{ d.convChannels(), hidden });
                try self.add(root ++ "linear_attn.in_proj_z.weight", args, &.{ d.vWidth(), hidden });
                try self.add(root ++ "linear_attn.in_proj_a.weight", args, &.{ d.n_v_heads, hidden });
                try self.add(root ++ "linear_attn.in_proj_b.weight", args, &.{ d.n_v_heads, hidden });
                try self.add(root ++ "linear_attn.out_proj.weight", args, &.{ hidden, d.vWidth() });
                try self.add(root ++ "linear_attn.conv1d.weight", args, &.{ d.convChannels(), 1, d.conv_kernel });
                try self.add(root ++ "linear_attn.A_log", args, &.{d.n_v_heads});
                try self.add(root ++ "linear_attn.dt_bias", args, &.{d.n_v_heads});
                try self.add(root ++ "linear_attn.norm.weight", args, &.{d.v_dim});
            },
            .attention => {
                const a = c.attention;
                try self.add(root ++ "self_attn.q_proj.weight", args, &.{ 2 * a.qWidth(), hidden });
                try self.add(root ++ "self_attn.k_proj.weight", args, &.{ a.kvWidth(), hidden });
                try self.add(root ++ "self_attn.v_proj.weight", args, &.{ a.kvWidth(), hidden });
                try self.add(root ++ "self_attn.o_proj.weight", args, &.{ hidden, a.qWidth() });
                try self.add(root ++ "self_attn.q_norm.weight", args, &.{a.head_dim});
                try self.add(root ++ "self_attn.k_norm.weight", args, &.{a.head_dim});
                try self.add(root ++ "self_attn.indexer.index_qk_proj.weight", args, &.{ a.indexRows(), hidden });
                try self.add(root ++ "self_attn.indexer.q_layernorm.weight", args, &.{a.index_head_dim});
                try self.add(root ++ "self_attn.indexer.k_layernorm.weight", args, &.{a.index_head_dim});
            },
        }
        const e = c.experts;
        try self.add(root ++ "mlp.gate.weight", args, &.{ e.count, hidden });
        try self.add(root ++ "mlp.experts.gate_up_proj", args, &.{ e.count, 2 * @as(u64, e.hidden), hidden });
        try self.add(root ++ "mlp.experts.down_proj", args, &.{ e.count, hidden, e.hidden });
        try self.add(root ++ "mlp.shared_expert.gate_proj.weight", args, &.{ e.shared_hidden, hidden });
        try self.add(root ++ "mlp.shared_expert.up_proj.weight", args, &.{ e.shared_hidden, hidden });
        try self.add(root ++ "mlp.shared_expert.down_proj.weight", args, &.{ hidden, e.shared_hidden });
        try self.add(root ++ "mlp.shared_expert_gate.weight", args, &.{ 1, hidden });
    }
};

const L = "model.language_model.";

/// Every tensor of a checkpoint of the small model, vision tensors too. The first entries
/// before `mtp_start` belong to the main model and the next ones to the drafting layer.
pub fn checkpoint(arena: std.mem.Allocator, c: Config, mtp_start: *usize, vision_start: *usize) ![]Entry {
    var t: Table = .{ .arena = arena };
    const hidden: u64 = c.hidden;
    const width: u64 = c.residualWidth();
    const embed: u64 = c.ngram.embed_dim;
    try t.add(L ++ "embed_tokens.weight", .{}, &.{ c.vocab, hidden });
    try t.add("lm_head.weight", .{}, &.{ c.vocab, hidden });
    try t.hyper(L ++ "hyper_connection_mixer", .{}, c, false);
    for (c.kinds, 0..) |kind, i| try t.layer(L ++ "layers.{d}.", .{i}, kind, c);
    const ple = L ++ "layers.1.ple.";
    try t.add(ple ++ "key_proj.weight", .{}, &.{ width, embed });
    try t.add(ple ++ "value_proj.weight", .{}, &.{ hidden, embed });
    try t.add(ple ++ "norm_key.weight", .{}, &.{width});
    try t.add(ple ++ "norm_query.weight", .{}, &.{width});
    try t.add(ple ++ "norm_conv.weight", .{}, &.{width});
    try t.add(ple ++ "conv1d.weight", .{}, &.{ width, 1, c.ngram.conv_kernel });
    try t.add(ple ++ "ple_embedding.layer_multipliers", .{}, &.{3});
    try t.add(ple ++ "ple_embedding.ngram_heads_vocab_sizes", .{}, &.{4});
    try t.add(ple ++ "ple_embedding.ngram_heads_offsets", .{}, &.{4});
    for (0..2) |i| try t.add(ple ++ "ple_embedding.ngram_embedding.shard_{d}.weight", .{i}, &.{ 120, 2 });
    const hashed = t.entries.items[t.entries.items.len - 5 ..][0..3];
    for (hashed) |*entry| entry.dtype = "I64";
    const spec = ngram.Spec.init(c);
    hashed[0].bytes = std.mem.sliceAsBytes(try arena.dupe(u64, spec.multipliers[0..3]));
    hashed[1].bytes = std.mem.sliceAsBytes(try arena.dupe(u64, spec.sizes[0..4]));
    hashed[2].bytes = std.mem.sliceAsBytes(try arena.dupe(u64, spec.offsets[0..4]));
    mtp_start.* = t.entries.items.len;

    try t.add("mtp.fc_embedding.weight", .{}, &.{ hidden, hidden });
    try t.add("mtp.fc_hidden.weight", .{}, &.{ hidden, hidden });
    try t.add("mtp.pre_fc_norm_embedding.weight", .{}, &.{hidden});
    try t.add("mtp.pre_fc_norm_hidden.weight", .{}, &.{width});
    try t.hyper("mtp.hyper_connection_mixer", .{}, c, false);
    try t.layer("mtp.layers.0.", .{}, .attention, c);
    vision_start.* = t.entries.items.len;

    try t.add("model.visual.patch_embed.proj.weight", .{}, &.{ 3, 5 });
    try t.add("model.visual.blocks.0.attn.qkv.weight", .{}, &.{ 7, 2 });
    return t.entries.items;
}

fn elementBytes(dtype: []const u8) usize {
    if (std.mem.eql(u8, dtype, "BF16")) return 2;
    if (std.mem.eql(u8, dtype, "I64")) return 8;
    return 4;
}

/// Writes one safetensors file. An entry without bytes holds ones in its dtype.
pub fn writeFile(tmp: *const testing.TmpDir, entries: []const Entry) !void {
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
            for (0..count) |_| {
                const one: []const u8 = if (std.mem.eql(u8, entry.dtype, "BF16"))
                    &.{ 0x80, 0x3F }
                else if (std.mem.eql(u8, entry.dtype, "F32"))
                    &.{ 0, 0, 0x80, 0x3F }
                else
                    &.{ 1, 0, 0, 0, 0, 0, 0, 0 };
                try data.appendSlice(gpa, one);
            }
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
    const file = try tmp.dir.createFile(testing.io, "tiny.safetensors", .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, &len, 0);
    try file.writePositionalAll(testing.io, header.items, 8);
    try file.writePositionalAll(testing.io, data.items, 8 + header.items.len);
}

pub fn openTiny(tmp: *const testing.TmpDir) !Store {
    const path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/tiny.safetensors", .{tmp.sub_path});
    defer testing.allocator.free(path);
    return Store.open(testing.allocator, testing.io, path, .{});
}

fn entryNamed(entries: []Entry, name: []const u8) !*Entry {
    for (entries) |*entry| {
        if (std.mem.eql(u8, entry.name, name)) return entry;
    }
    std.debug.print("no entry {s}\n", .{name});
    return error.TestUnexpectedResult;
}

/// A set of tensors that must be exactly the claimed names.
fn expectClaimed(arena: std.mem.Allocator, claimed: []const []const u8, want: []const Entry) !void {
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    for (claimed) |name| {
        const slot = try seen.getOrPut(arena, name);
        if (slot.found_existing) {
            std.debug.print("claimed twice: {s}\n", .{name});
            return error.TestUnexpectedResult;
        }
    }
    for (want) |entry| {
        if (!seen.contains(entry.name)) {
            std.debug.print("not claimed: {s}\n", .{entry.name});
            return error.TestUnexpectedResult;
        }
    }
    try testing.expectEqual(want.len, claimed.len);
}

fn bf16Bytes(arena: std.mem.Allocator, values: []const u16) ![]const u8 {
    return arena.dupe(u8, std.mem.sliceAsBytes(values));
}

fn bf16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Raw bits that count up from `from`, so a view can be told from every other one.
fn counting(arena: std.mem.Allocator, count: usize, from: u16) ![]const u8 {
    const bits = try arena.alloc(u16, count);
    for (bits, 0..) |*b, i| b.* = from + @as(u16, @intCast(i));
    return std.mem.sliceAsBytes(bits);
}

test "the small checkpoint binds every tensor of the model and of the drafting layer" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var c = try tiny.config(testing.allocator);
    defer c.deinit();
    var mtp_start: usize = 0;
    var vision_start: usize = 0;
    const entries = try checkpoint(arena, c, &mtp_start, &vision_start);

    // Values that the checks below read.
    const a_log = [_]u16{ 0x3fc0, 0xc000, 0x3f00, 0x4100 };
    (try entryNamed(entries, L ++ "layers.0.linear_attn.A_log")).bytes = try bf16Bytes(arena, &a_log);
    (try entryNamed(entries, L ++ "layers.0.linear_attn.conv1d.weight")).bytes = try counting(arena, 32 * 4, 0x4000);
    (try entryNamed(entries, L ++ "layers.2.mlp.experts.gate_up_proj")).bytes = try counting(arena, 4 * 12 * 8, 0);
    (try entryNamed(entries, L ++ "layers.2.mlp.experts.down_proj")).bytes = try counting(arena, 4 * 8 * 6, 0);
    (try entryNamed(entries, L ++ "layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight")).bytes = try counting(arena, 120 * 2, 0x4000);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeFile(&tmp, entries);
    var store = try openTiny(&tmp);
    defer store.deinit();

    var model = try loader.Model.load(testing.allocator, &store, c);
    defer model.deinit();
    var draft = try loader.Draft.load(testing.allocator, &store, c);
    defer draft.deinit();

    // The vision tensors stay unread.
    try expectClaimed(arena, model.claimed, entries[0..mtp_start]);
    try expectClaimed(arena, draft.claimed, entries[mtp_start..vision_start]);

    try testing.expectEqual(@as(usize, 4), model.layers.len);
    try testing.expect(model.layers[0].token_mixer == .delta_net);
    try testing.expect(model.layers[3].token_mixer == .attention);
    try testing.expect(draft.layer.token_mixer == .attention);
    try testing.expectEqual(@as(usize, 32), model.mixer.norm.len);
    try testing.expectEqual(@as(u64, 4), model.layers[0].attn_hyper.inject.dims[0]);
    try testing.expectEqual(@as(u64, 32), model.layers[0].attn_hyper.inject.dims[1]);
    try testing.expectEqual(@as(u64, 40), model.embed.dims[0]);
    try testing.expectEqual(@as(usize, 8), draft.norm_embedding.len);
    try testing.expectEqual(@as(usize, 32), draft.norm_hidden.len);

    // Small vectors come out as f32. The taps of a channel are next to each other.
    const delta = model.layers[0].token_mixer.delta_net;
    try testing.expectEqualSlices(f32, &.{ 1.5, -2.0, 0.5, 8.0 }, delta.a_log);
    try testing.expectEqual(@as(usize, 128), delta.conv.len);
    try testing.expectEqual(bf16(0x4000 + 5), delta.conv[5]);
    try testing.expectEqual(bf16(0x4000 + 127), delta.conv[127]);
    try testing.expectEqual(@as(u64, 32), delta.in_proj_qkv.dims[0]);
    try testing.expect(delta.in_proj_qkv.quant == .bf16);

    // One expert out of the stacked tensors, without a copy.
    const experts = &model.layers[2].experts;
    const view = experts.expert(2);
    try testing.expectEqualSlices(u64, &.{ 12, 8 }, view.gate_up.dims);
    try testing.expectEqualSlices(u64, &.{ 6, 8 }, view.gate.dims);
    try testing.expectEqualSlices(u64, &.{ 6, 8 }, view.up.dims);
    try testing.expectEqualSlices(u64, &.{ 8, 6 }, view.down.dims);
    try testing.expectEqual(experts.gate_up.data.ptr + 2 * 96 * 2, view.gate_up.data.ptr);
    try testing.expectEqual(@as(u16, 2 * 96), std.mem.readInt(u16, view.gate.data[0..2], .little));
    try testing.expectEqual(@as(u16, 2 * 96 + 48), std.mem.readInt(u16, view.up.data[0..2], .little));
    try testing.expectEqual(@as(usize, 6 * 8 * 2), view.up.data.len);
    try testing.expectEqual(@as(u16, 3 * 48), std.mem.readInt(u16, experts.expert(3).down.data[0..2], .little));
    try testing.expectEqual(@as(u16, 48 - 1), std.mem.readInt(u16, experts.expert(0).down.data[94..96], .little));

    // Rows of the n-gram table: the second shard starts at row 120.
    const table = &model.ngram;
    try testing.expectEqual(@as(usize, 2), table.shards.len);
    var row: [2]f32 = undefined;
    table.readRow(120 + 7, &row);
    try testing.expectEqual(bf16(0x4000 + 14), row[0]);
    try testing.expectEqual(bf16(0x4000 + 15), row[1]);
    try testing.expectEqual(@as(usize, 4), table.row(239).len);
    try testing.expectEqual(table.spec.padded_rows, 240);
}

fn expectLoadFails(want: anyerror, name: []const u8, entries: []const Entry, c: Config) !void {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeFile(&tmp, entries);
    var store = try openTiny(&tmp);
    defer store.deinit();
    var failed: loader.Failed = .{};
    try testing.expectError(want, loader.Model.loadNamed(testing.allocator, &store, c, &failed));
    try testing.expectEqualStrings(name, failed.name());
}

test "a missing tensor, a wrong shape and a wrong type name the tensor" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var c = try tiny.config(testing.allocator);
    defer c.deinit();
    var mtp_start: usize = 0;
    var vision_start: usize = 0;
    const entries = try checkpoint(arena, c, &mtp_start, &vision_start);

    for ([_][]const u8{
        L ++ "layers.2.mlp.gate.weight",
        L ++ "layers.3.self_attn.indexer.k_layernorm.weight",
        L ++ "layers.1.ple.key_proj.weight",
        "lm_head.weight",
    }) |gone| {
        var kept: std.ArrayList(Entry) = .empty;
        for (entries) |entry| {
            if (!std.mem.eql(u8, entry.name, gone)) try kept.append(arena, entry);
        }
        try expectLoadFails(error.MissingTensor, gone, kept.items, c);
    }

    const shape_name = L ++ "layers.0.linear_attn.in_proj_qkv.weight";
    const shaped = try arena.dupe(Entry, entries);
    (try entryNamed(shaped, shape_name)).dims = &.{ 8, 32 };
    try expectLoadFails(error.WrongShape, shape_name, shaped, c);

    const type_name = L ++ "layers.0.attn_hyper_connection.hc_norm.weight";
    const typed = try arena.dupe(Entry, entries);
    (try entryNamed(typed, type_name)).dtype = "F32";
    try expectLoadFails(error.WrongShape, type_name, typed, c);

    // An expert stack with fewer experts than the config says.
    const stack_name = L ++ "layers.1.mlp.experts.down_proj";
    const stacked = try arena.dupe(Entry, entries);
    (try entryNamed(stacked, stack_name)).dims = &.{ 3, 8, 6 };
    try expectLoadFails(error.WrongShape, stack_name, stacked, c);
}

test "hash numbers that differ from the tensors are refused by name" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var c = try tiny.config(testing.allocator);
    defer c.deinit();
    var mtp_start: usize = 0;
    var vision_start: usize = 0;
    const entries = try checkpoint(arena, c, &mtp_start, &vision_start);
    const spec = ngram.Spec.init(c);
    const ple = L ++ "layers.1.ple.ple_embedding.";
    const wrong = [4]u64{ spec.sizes[0] + 1, spec.sizes[1], spec.sizes[2], spec.sizes[3] };
    const names = [_][]const u8{ ple ++ "layer_multipliers", ple ++ "ngram_heads_vocab_sizes", ple ++ "ngram_heads_offsets" };
    for (names) |name| {
        const changed = try arena.dupe(Entry, entries);
        const count: usize = if (std.mem.endsWith(u8, name, "layer_multipliers")) 3 else 4;
        (try entryNamed(changed, name)).bytes = std.mem.sliceAsBytes(try arena.dupe(u64, wrong[0..count]));
        try expectLoadFails(error.WrongShape, name, changed, c);
    }
}

test "a checkpoint without the drafting layer loads the model and names the first drafting tensor" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var c = try tiny.config(testing.allocator);
    defer c.deinit();
    var mtp_start: usize = 0;
    var vision_start: usize = 0;
    const entries = try checkpoint(arena, c, &mtp_start, &vision_start);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeFile(&tmp, entries[0..mtp_start]);
    var store = try openTiny(&tmp);
    defer store.deinit();

    var model = try loader.Model.load(testing.allocator, &store, c);
    model.deinit();
    var failed: loader.Failed = .{};
    try testing.expectError(error.MissingTensor, loader.Draft.loadNamed(testing.allocator, &store, c, &failed));
    try testing.expectEqualStrings("mtp.fc_embedding.weight", failed.name());
}
