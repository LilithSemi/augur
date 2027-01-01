const std = @import("std");
const augur_weights = @import("augur-weights");
const Workers = @import("../Workers.zig").Workers;
const engine_test = @import("engine_test.zig");
const files = @import("loader_test.zig");
const model = @import("model.zig");
const synthetic = @import("synthetic_test.zig");
const tiny = @import("tiny.zig");
const Config = @import("Config.zig").Config;

const testing = std.testing;
const gpa = testing.allocator;

/// Writes the files of a small checkpoint directory. `without` names a tensor to leave out.
fn writeDirectory(tmp: *const testing.TmpDir, arena: std.mem.Allocator, without: ?[]const u8) !void {
    var config = try tiny.config(gpa);
    defer config.deinit();
    var mtp: usize = 0;
    var vision: usize = 0;
    const all = try files.checkpoint(arena, config, &mtp, &vision);
    var kept: std.ArrayList(files.Entry) = .empty;
    for (all, 0..) |entry, i| {
        if (without) |name| if (std.mem.eql(u8, entry.name, name)) continue;
        var copy = entry;
        if (std.mem.eql(u8, copy.dtype, "BF16")) copy.bytes = (try synthetic.matrix(arena, 100 + i, copy.dims, 0.4)).data;
        try kept.append(arena, copy);
    }
    try files.writeFile(tmp, kept.items);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = try std.mem.concat(arena, u8, &.{ "{\"model_type\":\"qwen4_exp\",", tiny.json[1..] }) });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "tokenizer.json", .data = try engine_test.tinyTokenizer(arena) });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"metadata\":{},\"weight_map\":{\"a\":\"tiny.safetensors\"}}" });
}

fn directoryPath(arena: std.mem.Allocator, tmp: *const testing.TmpDir) ![]u8 {
    return std.fmt.allocPrint(arena, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

const Seen = struct {
    steps: std.EnumSet(model.Step) = .empty,

    fn call(ctx: *anyopaque, _: *const model.Report, step: model.Step) void {
        const self: *Seen = @ptrCast(@alignCast(ctx));
        self.steps.insert(step);
    }
};

test "a checkpoint directory opens as a model with a tokenizer" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    const path = try directoryPath(arena, &tmp);

    const config = model.readConfig(gpa, testing.io, path) orelse return error.TestUnexpectedResult;
    gpa.free(config);

    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch {};
    var seen: Seen = .{};
    var report: model.Report = .{};
    const opened = try model.Model.open(gpa, testing.io, path, &workers, .{ .window = 32, .slots = 2, .watch = .{ .ctx = &seen, .call = Seen.call } }, &report);
    defer opened.close();
    try testing.expect(seen.steps.contains(.config) and seen.steps.contains(.tokenizer) and seen.steps.contains(.files) and seen.steps.contains(.layers) and seen.steps.contains(.rows));
    try testing.expect(!seen.steps.contains(.cards));
    try testing.expectEqual(@as(usize, 4), report.layers);
    try testing.expectEqual(@as(usize, 0), opened.cardList().len);
    try testing.expectEqual(@as(u32, 32), opened.serveWindow());

    const e = opened.engine();
    try testing.expectEqual(@as(u32, 2), e.info.chunk_width);
    const t = opened.text().?;
    const ids = try t.prompt(gpa, .{ .text = "Hello", .effort = .high });
    defer gpa.free(ids);
    try testing.expect(ids.len > 8);
    // The byte tokens of the small tokenizer are above the vocabulary of the small model, so the
    // prompt is read as ids that fit.
    var small_ids: [6]u32 = undefined;
    for (&small_ids, 0..) |*id, i| id.* = @intCast(i + 3);
    const state = try e.create(gpa, 32);
    defer e.destroy(gpa, state);
    try e.prefill(state, &small_ids);
    for (e.logits(state)) |v| try testing.expect(std.math.isFinite(v));
}

test "a model without its tokenizer has no text" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .tokenizer = false, .window = 16 }, &report);
    defer opened.close();
    try testing.expect(opened.text() == null);
}

test "a directory of another model, or a bad option, is refused" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"llama\"}" });
    const path = try directoryPath(arena, &tmp);
    try testing.expect(model.readConfig(gpa, testing.io, path) == null);
    try testing.expect(model.readConfig(gpa, testing.io, "no/such/directory") == null);
    try testing.expect(model.isConfig(gpa, "{\"model_type\":\"qwen4_exp\"}"));
    try testing.expect(model.isConfig(gpa, "{\"text_config\":{\"model_type\":\"qwen4_exp_text\"}}"));
    try testing.expect(!model.isConfig(gpa, "[1]"));
    try testing.expect(!model.isConfig(gpa, "{"));

    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    try testing.expectError(error.NotACheckpoint, model.Model.open(gpa, testing.io, path, &workers, .{}, &report));
    try testing.expectEqual(model.Step.config, report.step);
    try testing.expectError(error.Malformed, model.Model.open(gpa, testing.io, path, &workers, .{ .slots = 0 }, &report));
    try testing.expectError(error.Malformed, model.Model.open(gpa, testing.io, path, &workers, .{ .slots = model.max_slots + 1 }, &report));
}

test "a missing tensor stops the open and the report names it" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const gone = "model.language_model.layers.2.mlp.gate.weight";
    try writeDirectory(&tmp, arena, gone);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    try testing.expectError(error.MissingTensor, model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .window = 16 }, &report));
    try testing.expectEqual(model.Step.layers, report.step);
    try testing.expectEqualStrings(gone, report.fault());
}

fn matrix(dims: []const u64, quant: augur_weights.quant.QuantType) augur_weights.Tensor {
    return .{ .name = "fake", .dims = dims, .quant = quant, .data = &.{} };
}

test "a group goes on the cards only when every matrix fits" {
    const big_a = matrix(&.{ 320, 10240 }, .bf16);
    const big_b = matrix(&.{ 4, 10240 }, .bf16);
    var group: model.Group = .{};
    var a = big_a;
    var b = big_b;
    group.tensors[0] = &a;
    group.tensors[1] = &b;
    try testing.expect(group.fitsCards());
    try testing.expectEqual(@as(u64, 320 * 10240 + 4 * 10240), group.values());

    // The inputs are not a multiple of 32.
    var odd = matrix(&.{ 320, 10241 }, .bf16);
    group.tensors[1] = &odd;
    try testing.expect(!group.fitsCards());
    // One matrix that is not bf16 keeps the whole group on the host.
    var quantized = matrix(&.{ 320, 10240 }, .q8_0);
    group.tensors[1] = &quantized;
    try testing.expect(!group.fitsCards());
    // A group that is tiny stays on the host.
    var small: model.Group = .{};
    var s = matrix(&.{ 8, 64 }, .bf16);
    small.tensors[0] = &s;
    try testing.expect(!small.fitsCards());
    // A matrix with three dims is not a projection.
    var cube = matrix(&.{ 4, 512, 512 }, .bf16);
    small.tensors[0] = &cube;
    try testing.expect(!small.fitsCards());
}

test "the plan of the small model leaves every matrix on the host" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .window = 16 }, &report);
    defer opened.close();
    var plan = try model.plan(gpa, &opened.weights);
    defer plan.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), plan.cards);
    try testing.expectEqual(@as(u64, 0), plan.need);
    // Mixer 2, head 1, n-gram 2, then per layer hyper 2 and 2 with 4 inject, mixers and experts.
    // The delta layers have 5 and the attention layer 5, and each has 4 for the experts.
    try testing.expectEqual(@as(usize, 2 + 1 + 2 + 4 * (2 * 2 + 2 + 5 + 1)), plan.host);
}

test "a model opened with drafts loads the drafting layer and drafts" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .window = 32, .slots = 2, .drafts = 2 }, &report);
    defer opened.close();
    const e = opened.engine();
    try testing.expectEqual(@as(u32, 2), e.info.max_drafts);
    try testing.expect(e.info.capabilities.speculate and e.info.capabilities.speculate_batch);

    const state = try e.create(gpa, 32);
    defer e.destroy(gpa, state);
    try e.prefill(state, &.{ 3, 9, 1, 7, 22 });
    var out: [2]u32 = undefined;
    const got = try e.stepMany(state, 5, 2, &out);
    try testing.expect(got <= 2);

    var plain = try model.plan(gpa, &opened.weights);
    defer plain.deinit(gpa);
    var with = try model.planWith(gpa, &opened.weights, &opened.draft.?);
    defer with.deinit(gpa);
    // Two fusion matrices, two of the mixer, and the twelve of an attention layer.
    try testing.expectEqual(plain.host + 16, with.host);
}

test "a checkpoint without the drafting layer opens without drafts and fails with them" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, "mtp.fc_embedding.weight");
    const path = try directoryPath(arena, &tmp);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const plain = try model.Model.open(gpa, testing.io, path, &workers, .{ .window = 16 }, &report);
    plain.close();
    try testing.expectError(error.MissingTensor, model.Model.open(gpa, testing.io, path, &workers, .{ .window = 16, .drafts = 1 }, &report));
    try testing.expectEqual(model.Step.layers, report.step);
    try testing.expectEqualStrings("mtp.fc_embedding.weight", report.fault());
    try testing.expectError(error.Malformed, model.Model.open(gpa, testing.io, path, &workers, .{ .window = 16, .drafts = 99 }, &report));
}

test "the slab is 256 with cards and 32 without, and an explicit value wins" {
    try testing.expectEqual(@as(u32, 32), model.slabFor(.{}));
    try testing.expectEqual(@as(u32, 256), model.slabFor(.{ .device = .{ .cards = .{} } }));
    try testing.expectEqual(@as(u32, 128), model.slabFor(.{ .slab = 128 }));
    try testing.expectEqual(@as(u32, 32), model.slabFor(.{ .slab = 32, .device = .{ .cards = .{} } }));
}

test "a model opens with a slab, and a slab under 32 rows is refused" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    const path = try directoryPath(arena, &tmp);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    try testing.expectError(error.Malformed, model.Model.open(gpa, testing.io, path, &workers, .{ .window = 16, .slab = 31 }, &report));
    try testing.expectError(error.Malformed, model.Model.open(gpa, testing.io, path, &workers, .{ .window = 16, .slab = 257 }, &report));
    const opened = try model.Model.open(gpa, testing.io, path, &workers, .{ .window = 16, .slab = 256 }, &report);
    defer opened.close();
    try testing.expectEqual(@as(u32, 256), opened.promptRows());
    // Without cards the matrices are not copied, so a call takes 32 rows.
    try testing.expectEqual(@as(usize, 32), opened.rows.project);
}

test "the matrices that reading uses are marked for a copy on every card" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .window = 16 }, &report);
    defer opened.close();
    var list: std.ArrayList(model.Group) = .empty;
    defer list.deinit(gpa);
    try model.groups(gpa, &opened.weights, &list);
    var reads: usize = 0;
    for (list.items) |group| {
        if (!group.reads) continue;
        reads += 1;
        // The input projections, the output projection and the router, but never the hyper connections.
        try testing.expect(group.slice().len == 1 or group.slice().len == 4);
    }
    // Each of the four layers has the input projections, the output projection and the router.
    try testing.expectEqual(@as(usize, 4 * 3), reads);
}

test "the hyper connections go on the cards only when the slab, the model and the memory allow it" {
    var config = try tiny.config(gpa);
    defer config.deinit();
    const place = model.hyperPlace;
    try testing.expectEqual(model.HyperPlace.shape, place(config, 4, 119, 256, 0, 0));
    config.hidden = 2560;
    config.hyper_rank = 320;
    config.n_layers = 48;
    try testing.expectEqual(model.HyperPlace.cards, place(config, 4, 119, 256, 0, 0));
    try testing.expectEqual(model.HyperPlace.cards, place(config, 1, 119, 64, 0, 0));
    try testing.expectEqual(model.HyperPlace.slab, place(config, 3, 119, 256, 0, 0));
    try testing.expectEqual(model.HyperPlace.slab, place(config, 4, 119, 32, 0, 0));
    try testing.expectEqual(model.HyperPlace.shape, place(config, 4, 100, 256, 0, 0));
    // 96 connections of 9 MiB on each of four cards, and five percent on top of everything.
    const need = model.hyperBytes(config, 4);
    try testing.expectEqual(@as(u64, 96 * 4 * 9 << 20), need);
    const gib = 1 << 30;
    try testing.expectEqual(model.HyperPlace.cards, place(config, 4, 119, 256, 80 * gib, 128 * gib));
    try testing.expectEqual(model.HyperPlace.memory, place(config, 4, 119, 256, 120 * gib, 128 * gib));
}

test "the hyper connections of a model have the order that a pass asks for" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    // Without cards the option changes nothing.
    const opened = try model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .window = 16, .hyper = true }, &report);
    defer opened.close();
    try testing.expectEqual(model.HyperPlace.off, report.hyper);
    try testing.expect(opened.rows.cards == null);
    const list = try model.hyperSources(gpa, &opened.weights);
    defer gpa.free(list);
    try testing.expectEqual(2 * opened.weights.layers.len, list.len);
    for (opened.weights.layers, 0..) |layer, l| {
        for ([_]@TypeOf(layer.attn_hyper){ layer.attn_hyper, layer.mlp_hyper }, list[2 * l ..][0..2]) |w, s| {
            try testing.expectEqual(w.norm.ptr, s.norm.ptr);
            try testing.expectEqual(w.down.data.ptr, s.down.ptr);
            try testing.expectEqual(w.inject.data.ptr, s.inject.ptr);
            try testing.expectEqual(w.up.data.ptr, s.up.ptr);
        }
    }
}

/// A config with the sizes of the real model for what the cards look at.
fn largeConfig() !Config {
    var config = try tiny.config(gpa);
    config.hidden = 2560;
    config.hyper_rank = 320;
    config.delta = .{ .n_qk_heads = 16, .n_v_heads = 48, .k_dim = 128, .v_dim = 128, .conv_kernel = 4 };
    return config;
}

test "the delta nets go on the cards only with the hyper connections, four cards, the model and the memory" {
    var config = try largeConfig();
    defer config.deinit();
    const place = model.deltaPlace;
    try testing.expectEqual(model.DeltaPlace.cards, place(config, 4, .cards, 0, 0));
    try testing.expectEqual(model.DeltaPlace.hyper, place(config, 4, .memory, 0, 0));
    try testing.expectEqual(model.DeltaPlace.hyper, place(config, 4, .off, 0, 0));
    try testing.expectEqual(model.DeltaPlace.count, place(config, 3, .cards, 0, 0));
    // The three layers of the small model with a delta net, on each of four cards.
    try testing.expectEqual(@as(u64, 3 * 4 * 28 << 20), model.deltaBytes(config, 4));
    const mixer = @import("vulcan-target").tensix.mixer;
    try testing.expect(8 * @as(u64, mixer.Pages.layerBytes(.{})) <= 28 << 20);
    const gib = 1 << 30;
    try testing.expectEqual(model.DeltaPlace.cards, place(config, 4, .cards, 80 * gib, 128 * gib));
    try testing.expectEqual(model.DeltaPlace.memory, place(config, 4, .cards, 122 * gib, 128 * gib));
    config.delta.v_dim = 64;
    try testing.expectEqual(model.DeltaPlace.shape, place(config, 4, .cards, 0, 0));
}

test "delta nets on the cards take only their matrices out of the copies, and without them nothing changes" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var config = try largeConfig();
    defer config.deinit();
    // The plan reads the sizes of the tensors, so the data has no pages of its own.
    var tensors: [3]augur_weights.Tensor = undefined;
    const large = try arena.alloc(u8, 1 << 20);
    for (&tensors) |*t| t.* = .{ .name = "made up", .dims = &.{ 512, 1024 }, .quant = .bf16, .data = large };
    var held: model.Plan = .{ .need = 60 << 30 };
    try held.groups.append(arena, .{ .tensors = .{ &tensors[0], null, null, null }, .reads = true, .delta = true });
    try held.groups.append(arena, .{ .tensors = .{ &tensors[1], null, null, null }, .reads = true });
    try held.groups.append(arena, .{ .tensors = .{ &tensors[2], null, null, null } });
    held.setDeltaCopies(true);
    const one = (1 << 19) / 1024 * 1088;
    try testing.expectEqual(@as(u64, 2 * one), held.reading_need);

    const cards: model.Device = .{ .cards = .{} };
    var got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .hyper = true }, 128 << 30);
    try testing.expectEqual(model.Reading{ .copies = true, .hyper = .cards, .delta = .off }, got);
    try testing.expectEqual(@as(u64, 2 * one), held.reading_need);
    // On the host for a reason, the copies stay.
    got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .delta = true }, 128 << 30);
    try testing.expectEqual(model.Reading{ .copies = true, .hyper = .off, .delta = .hyper }, got);
    got = model.readingOn(&held, config, 2, 119, .{ .device = cards, .hyper = true, .delta = true, .slab = 128 }, 128 << 30);
    try testing.expectEqual(model.Reading{ .copies = true, .hyper = .cards, .delta = .count }, got);
    try testing.expect(held.groups.items[0].reads);
    try testing.expectEqual(@as(u64, 2 * one), held.reading_need);

    got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .hyper = true, .delta = true }, 128 << 30);
    try testing.expectEqual(model.Reading{ .copies = true, .hyper = .cards, .delta = .cards }, got);
    got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .hyper = true, .delta = true, .slab_experts = true }, 128 << 30);
    try testing.expectEqual(model.Reading{ .copies = true, .hyper = .cards, .delta = .cards, .experts = .cards }, got);
    got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .hyper = true, .delta = true, .slab_experts = true, .copies = false }, 128 << 30);
    try testing.expectEqual(model.ExpertsPlace.copies, got.experts);
    got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .slab_experts = true }, 128 << 30);
    try testing.expectEqual(model.ExpertsPlace.hyper, got.experts);
    got = model.readingOn(&held, config, 4, 119, .{ .device = cards, .hyper = true, .delta = true }, 128 << 30);
    try testing.expect(!held.groups.items[0].reads and held.groups.items[1].reads and !held.groups.items[2].reads);
    try testing.expectEqual(@as(u64, one), held.reading_need);
}

test "the delta nets of a model go to the cards in the order of the layers" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, arena, null);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 1 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    // Without cards the option changes nothing.
    const opened = try model.Model.open(gpa, testing.io, try directoryPath(arena, &tmp), &workers, .{ .window = 16, .hyper = true, .delta = true }, &report);
    defer opened.close();
    try testing.expectEqual(model.DeltaPlace.off, report.delta);
    var plan: std.ArrayList(model.Group) = .empty;
    defer plan.deinit(gpa);
    try model.groups(gpa, &opened.weights, &plan);
    var marked: usize = 0;
    for (plan.items) |group| marked += @intFromBool(group.delta);
    try testing.expectEqual(@as(usize, 3 * 2), marked);
    const list = try model.deltaSources(arena, &opened.weights);
    try testing.expectEqual(@as(usize, 3), list.len);
    for (list, opened.weights.layers[0..3]) |s, layer| {
        const w = layer.token_mixer.delta_net;
        try testing.expectEqual(w.in_proj_qkv.data.ptr, s.in_qkv.ptr);
        try testing.expectEqual(w.in_proj_z.data.ptr, s.in_z.ptr);
        try testing.expectEqual(w.in_proj_a.data.ptr, s.in_a.ptr);
        try testing.expectEqual(w.in_proj_b.data.ptr, s.in_b.ptr);
        try testing.expectEqual(w.out_proj.data.ptr, s.out.ptr);
        try testing.expectEqual(w.a_log.ptr, s.a_log.ptr);
        try testing.expectEqual(w.dt_bias.ptr, s.dt_bias.ptr);
        try testing.expectEqual(w.norm.ptr, s.norm.ptr);
        for (w.conv, 0..) |v, i| try testing.expectEqual(v, @import("kernel.zig").fromBf16(std.mem.readInt(u16, s.conv[2 * i ..][0..2], .little)));
    }
}
