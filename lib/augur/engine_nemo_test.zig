const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const Context = @import("Context.zig").Context;
const engine = @import("engine.zig");
const engine_nemo = @import("engine_nemo.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const nemo_spec = @import("nemo_spec.zig");
const base = @import("nemo_test.zig");
const mtp_test = @import("nemo_mtp_test.zig");
const sample = @import("sample.zig");

const testing = std.testing;

fn make(tiny: *base.Tiny, exec: Context) engine_nemo.Nemo {
    var model = engine_nemo.Nemo.init(exec, &tiny.model, tiny.config, null, 0, 77);
    model.experts = tiny.float_experts.provider();
    return model;
}

test "a Nemo engine reports what it can do" {
    const tiny = try base.Tiny.create(testing.allocator, 0x5eed);
    defer tiny.destroy(testing.allocator);
    var model = make(tiny, .{});
    const info = model.interface().info;
    try testing.expectEqual(base.vocab, info.vocab);
    try testing.expectEqual(@as(u64, 77), info.context);
    try testing.expect(info.capabilities.rewind and info.capabilities.copy);
    try testing.expect(!info.capabilities.batch and !info.capabilities.chunked and !info.capabilities.speculate);
}

test "stepping and prefill through the engine equal direct nemo calls" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var model = make(tiny, tp.exec);
    const api = model.interface();
    const handle = try api.create(gpa, 16);
    defer api.destroy(gpa, handle);
    api.reset(handle);

    var direct = try tiny.alloc(gpa, &tp.exec);
    defer direct.free();
    for (base.tokens) |token| {
        try api.step(handle, token);
        try testing.expectEqualSlices(f32, try nemo.forward(&direct, &tiny.model, token), api.logits(handle));
    }

    api.reset(handle);
    direct.reset();
    try api.prefill(handle, &base.tokens);
    const want = try nemo.prefill(&direct, &tiny.model, &base.tokens);
    try testing.expectEqualSlices(f32, want, api.logits(handle));
}

test "a mark puts the state back and a copy makes an equal state" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var model = make(tiny, tp.exec);
    const api = model.interface();

    const want = try api.create(gpa, 16);
    defer api.destroy(gpa, want);
    api.reset(want);
    try api.prefill(want, base.tokens[0..3]);
    try api.step(want, base.tokens[3]);

    const got = try api.create(gpa, 16);
    defer api.destroy(gpa, got);
    api.reset(got);
    try api.prefill(got, base.tokens[0..3]);
    const mark = try api.markCreate(gpa, got);
    defer api.markDestroy(gpa, mark);
    api.markSave(mark, got);
    try api.step(got, base.tokens[0]);
    api.markRestore(mark, got);
    try api.step(got, base.tokens[3]);
    try testing.expectEqualSlices(f32, api.logits(want), api.logits(got));

    const twin = try api.create(gpa, 16);
    defer api.destroy(gpa, twin);
    try api.copy(twin, got);
    try testing.expectEqualSlices(f32, api.logits(got), api.logits(twin));
    try api.step(twin, base.tokens[1]);
    try api.step(got, base.tokens[1]);
    try testing.expectEqualSlices(f32, api.logits(got), api.logits(twin));
}

test "an engine without a head cannot speculate" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var model = make(tiny, tp.exec);
    const api = model.interface();
    const handle = try api.create(gpa, 16);
    defer api.destroy(gpa, handle);
    var out: [1]u32 = undefined;
    try testing.expectError(error.Unsupported, api.stepMany(handle, 1, 0, &out));
}

test "the Nemo text asks for a holdback, offers tools and reasoning and stops at the end token" {
    var holder: engine_nemo.NemoText = .{ .tekken = undefined };
    const text = holder.text();
    try testing.expect(text.holdback and !text.reasoning_opens);
    try testing.expect(text.features.tools and text.features.reasoning);
    try testing.expectEqual(chat.stream.Dialect.mistral, text.dialect);
    try testing.expect(text.isStop(tokenizer.Tekken.eos_id) and !text.isStop(3));
}

const fixture = chat.template_nemo_test;

fn wantIds(gpa: std.mem.Allocator, source: []const u8) ![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(gpa);
    var fields = std.mem.tokenizeScalar(u8, std.mem.trim(u8, source, " \r\n"), ',');
    while (fields.next()) |f| try list.append(gpa, try std.fmt.parseInt(u32, f, 10));
    return list.toOwnedSlice(gpa);
}

test "Nemo text gives the ids mistral-common gave for each conversation" {
    const gpa = testing.allocator;
    const json = try fixture.miniJson(gpa);
    defer gpa.free(json);
    var tekken = try tokenizer.Tekken.init(gpa, json);
    defer tekken.deinit();
    var impl = engine_nemo.NemoText.init(&tekken);
    const text = impl.text();

    for (fixture.fixtures, fixture.conversations) |case, conversation| {
        const want = try wantIds(gpa, case.ids);
        defer gpa.free(want);

        const rendered = try text.render(gpa, conversation, true);
        defer gpa.free(rendered);
        const got = try text.tokenize(gpa, rendered);
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);

        var shown: std.ArrayList(u8) = .empty;
        defer shown.deinit(gpa);
        for (got) |id| try text.decodeToken(id, true, &shown, gpa);
        try testing.expectEqualStrings(case.text, shown.items);
        const whole = try tekken.decode(gpa, got);
        defer gpa.free(whole);
        try testing.expectEqualStrings(whole, shown.items);

        var plain: std.ArrayList(u8) = .empty;
        defer plain.deinit(gpa);
        for (got) |id| try text.decodeToken(id, false, &plain, gpa);
        try testing.expect(std.mem.indexOf(u8, plain.items, "[INST]") == null);
    }
}

test "Nemo text builds a one turn prompt the way a single request did" {
    const gpa = testing.allocator;
    const json = try fixture.miniJson(gpa);
    defer gpa.free(json);
    var tekken = try tokenizer.Tekken.init(gpa, json);
    defer tekken.deinit();
    var impl = engine_nemo.NemoText.init(&tekken);
    const text = impl.text();

    const one = try wantIds(gpa, fixture.fixtures[0].ids);
    defer gpa.free(one);
    const got = try text.prompt(gpa, .{ .text = "Hello, how are you?", .mode = .chat, .effort = .high });
    defer gpa.free(got);
    try testing.expectEqualSlices(u32, one, got);

    const sys = try wantIds(gpa, fixture.fixtures[1].ids);
    defer gpa.free(sys);
    const with_system = try text.prompt(gpa, .{ .text = "What is 2+2?", .system = "You are helpful.", .mode = .chat, .effort = .high });
    defer gpa.free(with_system);
    try testing.expectEqualSlices(u32, sys, with_system);

    const raw = try text.prompt(gpa, .{ .text = "Hello", .mode = .raw });
    defer gpa.free(raw);
    const direct = try tekken.encode(gpa, "Hello", .{ .bos = true });
    defer gpa.free(direct);
    try testing.expectEqualSlices(u32, direct, raw);
    try testing.expectEqual(@as(u32, 1), raw[0]);
}

test "Nemo text shows the reasoning and call markers and hides the other control tokens" {
    const gpa = testing.allocator;
    const json = try fixture.miniJson(gpa);
    defer gpa.free(json);
    var tekken = try tokenizer.Tekken.init(gpa, json);
    defer tekken.deinit();
    var impl = engine_nemo.NemoText.init(&tekken);
    const text = impl.text();

    const ids = try text.tokenize(gpa, "[THINK]a[/THINK]b[TOOL_CALLS]f[ARGS]{}[INST]</s>");
    defer gpa.free(ids);
    var shown: std.ArrayList(u8) = .empty;
    defer shown.deinit(gpa);
    for (ids) |id| try text.decodeToken(id, false, &shown, gpa);
    try testing.expectEqualStrings("[THINK]a[/THINK]b[TOOL_CALLS]f[ARGS]{}", shown.items);
}

fn greedyIds(gpa: std.mem.Allocator, api: engine.Engine, prompt: []const u32, count: usize, drafting: bool, stats: *nemo_spec.Stats) ![]u32 {
    const handle = try api.create(gpa, 96);
    defer api.destroy(gpa, handle);
    api.reset(handle);
    try api.prefill(handle, prompt);

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var drafts: [8]u32 = undefined;
    var owed = sample.argmaxWide(api.logits(handle));
    while (true) {
        try out.append(gpa, owed);
        if (out.items.len == count) break;
        if (drafting) {
            const room = @min(count - out.items.len - 1, api.info.max_drafts);
            const accepted = try api.stepMany(handle, owed, room, &drafts);
            for (drafts[0..accepted]) |draft| try out.append(gpa, draft);
        } else {
            try api.step(handle, owed);
        }
        owed = sample.argmaxWide(api.logits(handle));
    }
    if (engine_nemo.Nemo.speculator(handle)) |spec| stats.* = spec.stats;
    return out.toOwnedSlice(gpa);
}

test "drafting through the engine gives the ids of plain stepping" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try mtp_test.tinyHead(gpa, arena.allocator(), 0x4ead);

    const prompt = [_]u32{ 3, 7, 1 };
    var saw_accept = false;
    var stats: nemo_spec.Stats = .{};
    var plain = make(tiny, tp.exec);
    const want = try greedyIds(gpa, plain.interface(), &prompt, 48, false, &stats);
    defer gpa.free(want);

    for (1..nemo_spec.max_depth + 1) |depth| {
        var model = engine_nemo.Nemo.init(tp.exec, &tiny.model, tiny.config, &weights, depth, 96);
        model.experts = tiny.float_experts.provider();
        model.head_experts = .{ .ctx = &tiny.float_experts, .run = base.FloatExperts.run };
        const api = model.interface();
        try testing.expect(api.info.capabilities.speculate and !api.info.capabilities.copy);
        try testing.expectEqual(@as(u32, @intCast(depth)), api.info.max_drafts);

        const got = try greedyIds(gpa, api, &prompt, 48, true, &stats);
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expect(stats.drafts > 0);
        if (stats.accepted > 0) saw_accept = true;
    }
    try testing.expect(saw_accept);
}

test "drafting on shared rows gives the ids of plain stepping after a long prompt" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try mtp_test.tinyHead(gpa, arena.allocator(), 0x4ead);
    var shape = try tiny.alloc(gpa, &tp.exec);
    defer shape.free();
    var rows = try nemo_batch.Batch.alloc(gpa, &shape, tiny.config, 32);
    defer rows.free();

    var prompt: [40]u32 = undefined;
    for (&prompt, 0..) |*id, i| id.* = @intCast((i * 5 + 3) % base.vocab);
    var stats: nemo_spec.Stats = .{};
    var plain = make(tiny, tp.exec);
    const want = try greedyIds(gpa, plain.interface(), &prompt, 40, false, &stats);
    defer gpa.free(want);

    for (1..nemo_spec.max_depth + 1) |depth| {
        var model = engine_nemo.Nemo.init(tp.exec, &tiny.model, tiny.config, &weights, depth, 96);
        model.experts = tiny.float_experts.provider();
        model.head_experts = .{ .ctx = &tiny.float_experts, .run = base.FloatExperts.run };
        model.useRows(&rows, 1);
        const api = model.interface();
        try testing.expect(api.info.capabilities.speculate and !api.info.capabilities.batch);
        const got = try greedyIds(gpa, api, &prompt, 40, true, &stats);
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expect(stats.drafts > 0);
    }
}
