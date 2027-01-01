//! An overlay must give the resident pack the same input as a checkpoint that holds the change.

const std = @import("std");
const weights_mod = @import("augur-weights");
const fixture = @import("nemo_loader_test.zig");
const loader = @import("nemo_loader.zig");
const nemo_model = @import("nemo_model.zig");
const Context = @import("Context.zig").Context;
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Workers = @import("Workers.zig").Workers;

const Store = weights_mod.Store;
const Mxfp4 = weights_mod.Mxfp4;
const Tensor = weights_mod.Tensor;
const Entry = fixture.Entry;
const testing = std.testing;
const gpa = testing.allocator;

/// Wide enough for every matrix that the real model packs as q8_0 to become q8_0 here.
const params =
    \\{"n_layers": 5, "dim": 32, "hidden_dim": 64, "n_heads": 2, "n_kv_heads": 1,
    \\ "head_dim": 16, "vocab_size": 6, "norm_eps": 1e-5, "hybrid_layer_pattern": "MM*E-",
    \\ "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 16,
    \\         "conv_kernel_size": 4, "num_householder": 2},
    \\ "moe": {"num_experts": 1, "num_experts_per_tok": 1, "num_shared_experts": 1,
    \\         "expert_hidden_dim": 64, "expert_latent_dim": 32, "routed_scale": 1.5},
    \\ "dsa": {"topk": 4, "n_heads": 2, "head_dim": 16},
    \\ "mtp": {"n_layers": 1, "depth": 3}}
;

const head = [_]Entry{
    .{ .name = "mtp_linear.weight", .dims = &.{ 32, 64 } },
    .{ .name = "mtp_norm_e.weight", .dims = &.{32} },
    .{ .name = "mtp_norm_h.weight", .dims = &.{32} },
    .{ .name = "mtp_norm.weight", .dims = &.{32} },
    .{ .name = "mtp_layers.0.attention_norm.weight", .dims = &.{32} },
    .{ .name = "mtp_layers.0.attention.wq.weight", .dims = &.{ 32, 32 } },
    .{ .name = "mtp_layers.0.attention.wk.weight", .dims = &.{ 16, 32 } },
    .{ .name = "mtp_layers.0.attention.wv.weight", .dims = &.{ 16, 32 } },
    .{ .name = "mtp_layers.0.attention.wo.weight", .dims = &.{ 32, 32 } },
    .{ .name = "mtp_layers.0.attention.indexer.wq_b.weight", .dims = &.{ 32, 32 } },
    .{ .name = "mtp_layers.0.attention.indexer.wk.weight", .dims = &.{ 16, 32 } },
    .{ .name = "mtp_layers.0.attention.indexer.weights_proj.weight", .dims = &.{ 2, 32 } },
    .{ .name = "mtp_layers.0.attention.indexer.q_input_norm.weight", .dims = &.{32} },
    .{ .name = "mtp_layers.0.attention.indexer.q_input_norm.bias", .dims = &.{32} },
    .{ .name = "mtp_layers.0.attention.indexer.k_norm.weight", .dims = &.{16} },
    .{ .name = "mtp_layers.0.attention.indexer.k_norm.bias", .dims = &.{16} },
    .{ .name = "mtp_layers.0.ffn_norm.weight", .dims = &.{32} },
    .{ .name = "mtp_layers.0.gate.weight", .dims = &.{ 1, 32 } },
    .{ .name = "mtp_layers.0.router_biases", .dims = &.{1}, .dtype = "F32" },
    .{ .name = "mtp_layers.0.routed_expert_down_proj.weight", .dims = &.{ 32, 32 } },
    .{ .name = "mtp_layers.0.routed_expert_up_proj.weight", .dims = &.{ 32, 32 } },
    .{ .name = "mtp_layers.0.routed_expert_norm.weight", .dims = &.{32} },
    .{ .name = "mtp_layers.0.shortcut_moe_pre_norm.weight", .dims = &.{32} },
    .{ .name = "mtp_layers.0.shared_experts.w1.weight", .dims = &.{ 64, 32 } },
    .{ .name = "mtp_layers.0.shared_experts.w2.weight", .dims = &.{ 32, 64 } },
};

/// The expert of the main model and of the head, in the only shape that the loader takes.
const experts = [_]Entry{
    .{ .name = "layers.2.experts.0.w1.weight", .dims = &.{ 4096, 384 }, .dtype = "U8" },
    .{ .name = "layers.2.experts.0.w1.weight_scale", .dims = &.{ 4096, 24 }, .dtype = "U8" },
    .{ .name = "layers.2.experts.0.w2.weight", .dims = &.{ 768, 2048 }, .dtype = "U8" },
    .{ .name = "layers.2.experts.0.w2.weight_scale", .dims = &.{ 768, 128 }, .dtype = "U8" },
    .{ .name = "mtp_layers.0.experts.0.w1.weight", .dims = &.{ 4096, 384 }, .dtype = "U8" },
    .{ .name = "mtp_layers.0.experts.0.w1.weight_scale", .dims = &.{ 4096, 24 }, .dtype = "U8" },
    .{ .name = "mtp_layers.0.experts.0.w2.weight", .dims = &.{ 768, 2048 }, .dtype = "U8" },
    .{ .name = "mtp_layers.0.experts.0.w2.weight_scale", .dims = &.{ 768, 128 }, .dtype = "U8" },
};

/// Every tensor that the model reads, filled from `seed`.
fn table(arena: std.mem.Allocator, config: NemoConfig, seed: u64) ![]Entry {
    var all = try fixture.expectedTable(arena, config);
    try all.appendSlice(arena, &head);
    try all.appendSlice(arena, &experts);
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    for (all.items) |*entry| {
        var count: usize = 1;
        for (entry.dims) |n| count *= @intCast(n);
        if (std.mem.eql(u8, entry.dtype, "U8")) {
            const bytes = try arena.alloc(u8, count);
            // Not random, because a random scale can stand for no number.
            @memset(bytes, @intCast(0x70 + seed));
            entry.bytes = bytes;
        } else if (std.mem.eql(u8, entry.dtype, "F32")) {
            const values = try arena.alloc(f32, count);
            for (values) |*v| v.* = random.float(f32) * 2 - 1;
            entry.bytes = std.mem.sliceAsBytes(values);
        } else {
            const values = try arena.alloc(u16, count);
            for (values) |*v| v.* = @intCast(@as(u32, @bitCast(random.float(f32) * 2 - 1)) >> 16);
            entry.bytes = std.mem.sliceAsBytes(values);
        }
    }
    return all.items;
}

/// A loaded model with its q8_0 copies, as `resident.Model.init` gets it.
const Loaded = struct {
    config: NemoConfig,
    store: Store,
    model: loader.NemoModel,
    mtp: loader.MtpWeights,

    fn open(self: *Loaded, path: []const u8, overlay: ?[]const u8) !void {
        self.config = try .fromParams(gpa, params);
        errdefer self.config.deinit();
        self.store = try .open(gpa, testing.io, path, .{});
        errdefer self.store.deinit();
        if (overlay) |dir| try self.store.addOverlay(testing.io, dir);
        self.model = try loader.load(gpa, &self.store, self.config);
        errdefer self.model.deinit();
        const exec: Context = .{};
        const stats = try loader.quantizeDense(gpa, &exec, testing.io, &self.model, .q8, 0);
        try testing.expect(stats.tensors > 0);
        self.mtp = try loader.loadMtp(gpa, &self.store, self.config);
        errdefer self.mtp.deinit();
        _ = try loader.quantizeMtp(&exec, testing.io, &self.mtp, .q8, 0);
    }

    fn close(self: *Loaded) void {
        self.mtp.deinit();
        self.model.deinit();
        self.store.deinit();
        self.config.deinit();
    }

    /// All the bytes that the pack, the embedding and the experts read, in a fixed order.
    fn input(self: *const Loaded, arena: std.mem.Allocator) ![]const []const u8 {
        var list: std.ArrayList([]const u8) = .empty;
        try collect(arena, &list, &self.model);
        try collect(arena, &list, &self.mtp);
        for ([_]Mxfp4.Which{ .w1, .w2 }) |which| {
            for ([_]Mxfp4.ExpertView{ try self.model.expert(0, 0, which), try self.mtp.expert(0, which) }) |view| {
                try list.appendSlice(arena, &.{ view.w.data, view.scale.data });
            }
        }
        return list.items;
    }

    fn collect(arena: std.mem.Allocator, list: *std.ArrayList([]const u8), value: anytype) !void {
        const T = @typeInfo(@TypeOf(value)).pointer.child;
        if (T == Tensor) return list.append(arena, value.data);
        // The head has no hyper connections and holds zeros for them, which no file has.
        if (T == [3]f32 and std.mem.allEqual(f32, value, 0)) return;
        if (T == []const f32 or T == [3]f32) return list.append(arena, std.mem.sliceAsBytes(value.*[0..]));
        switch (@typeInfo(T)) {
            .@"struct" => inline for (comptime std.meta.fieldNames(T)) |name| {
                const skipped = [_][]const u8{ "arena", "store", "claimed", "slot_of", "resident", "quantized", "four_bit", "near", "num_experts", "checkpoint_layer" };
                const skip = comptime for (skipped) |other| {
                    if (std.mem.eql(u8, name, other)) break true;
                } else false;
                if (!skip) try collect(arena, list, &@field(value, name));
            },
            .pointer => for (value.*) |*item| try collect(arena, list, item),
            else => comptime unreachable,
        }
    }
};

fn writeOverlay(tmp: *const testing.TmpDir, arena: std.mem.Allocator, dir: []const u8, entries: []const Entry) ![]const u8 {
    try tmp.dir.createDirPath(testing.io, dir);
    try fixture.writeShard(tmp, try arena.print("{s}/new.safetensors", .{dir}), entries);
    var index: std.ArrayList(u8) = .empty;
    try index.appendSlice(arena, "{\"weight_map\":{");
    for (entries, 0..) |entry, i| try index.print(arena, "{s}\"{s}\":\"new.safetensors\"", .{ if (i > 0) "," else "", entry.name });
    try index.appendSlice(arena, "}}");
    const file = try tmp.dir.createFile(testing.io, try arena.print("{s}/model.safetensors.index.json", .{dir}), .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, index.items, 0);
    return arena.print(".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, dir });
}

test "an overlay of any tensor gives the pack the input of a merged checkpoint" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var config: NemoConfig = try .fromParams(gpa, params);
    defer config.deinit();
    const old = try table(arena, config, 1);
    const new = try table(arena, config, 2);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeShard(&tmp, "base.safetensors", old);
    try fixture.writeShard(&tmp, "merged.safetensors", new);
    const base_path = try arena.print(".zig-cache/tmp/{s}/base.safetensors", .{tmp.sub_path});
    var base: Loaded = undefined;
    try base.open(base_path, null);
    defer base.close();
    var merged: Loaded = undefined;
    try merged.open(try arena.print(".zig-cache/tmp/{s}/merged.safetensors", .{tmp.sub_path}), null);
    defer merged.close();
    const before = try base.input(arena);
    const after = try merged.input(arena);
    try testing.expectEqual(old.len, before.len);
    for (before, after) |a, b| try testing.expect(!std.mem.eql(u8, a, b));

    {
        var over: Loaded = undefined;
        try over.open(base_path, try writeOverlay(&tmp, arena, "all", new));
        defer over.close();
        for (after, try over.input(arena)) |want, got| try testing.expectEqualSlices(u8, want, got);
    }
    // One tensor at a time changes one input and leaves the others as they were.
    var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
    for (new, 0..) |entry, n| {
        errdefer std.debug.print("tensor {s}\n", .{entry.name});
        var over: Loaded = undefined;
        try over.open(base_path, try writeOverlay(&tmp, arena, try arena.print("one{d}", .{n}), &.{entry}));
        defer over.close();
        var changed: ?usize = null;
        for (try over.input(arena), before, after, 0..) |got, was, want, i| {
            if (std.mem.eql(u8, got, was)) continue;
            try testing.expectEqualSlices(u8, want, got);
            try testing.expectEqual(null, changed);
            changed = i;
        }
        try seen.putNoClobber(arena, changed.?, {});
        try testing.expectEqual(Mxfp4.isExpert(entry.name), over.store.replaces(Mxfp4.isExpert));
    }
    try testing.expectEqual(new.len, seen.count());
}

test "only the routed experts of the main layers keep block prefill from the shards" {
    for ([_][]const u8{ "layers.2.experts.0.w1.weight", "layers.37.experts.511.w2.weight_scale" }) |name| {
        try testing.expect(Mxfp4.isExpert(name));
    }
    for ([_][]const u8{ "mtp_layers.0.experts.0.w1.weight", "layers.5.shared_experts.w1.weight", "layers.2.gate.weight", "output.weight" }) |name| {
        try testing.expect(!Mxfp4.isExpert(name));
    }
}
