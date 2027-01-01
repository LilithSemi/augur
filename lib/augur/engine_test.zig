const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const engine = @import("engine.zig");
const Context = @import("Context.zig").Context;
const engine_glm = @import("engine_glm.zig");
const hybrid = @import("hybrid.zig");
const hybrid_test = @import("hybrid_test.zig");
const host_scope = @import("host_scope_test.zig");

const testing = std.testing;

fn promptOf(allocator: std.mem.Allocator, fixture: hybrid_test.Fixture) ![]u32 {
    const prompt = try allocator.alloc(u32, fixture.tokens.len);
    for (prompt, fixture.tokens) |*dst, src| dst.* = @intCast(src);
    return prompt;
}

test "a GLM engine reports what it can do" {
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var plain = engine_glm.Glm.init(allocator, .{}, fixture.shape(), fixture.weights(), 77, 0);
    defer plain.deinit();
    const info = plain.interface().info;
    try testing.expectEqual(fixture.vocab, info.vocab);
    try testing.expectEqual(@as(u64, 77), info.context);
    try testing.expect(info.capabilities.rewind and !info.capabilities.copy);
    try testing.expect(!info.capabilities.batch and !info.capabilities.chunked);

    var chunked = engine_glm.Glm.init(allocator, .{}, fixture.shape(), fixture.weights(), 0, 4);
    defer chunked.deinit();
    const wide = chunked.interface().info;
    try testing.expectEqual(@as(u32, 4), wide.chunk_width);
    try testing.expect(wide.capabilities.batch and wide.capabilities.chunked);
}

test "stepping through the engine equals calling hybrid forward" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const window: u32 = @intCast(fixture.tokens.len);

    var model = engine_glm.Glm.init(allocator, exec, shape, weights, 0, 0);
    defer model.deinit();
    const api = model.interface();
    const state = try api.create(allocator, window);
    defer api.destroy(allocator, state);
    api.reset(state);

    var direct = try hybrid.State.alloc(allocator, &exec, shape, weights, window);
    defer direct.free(allocator);
    direct.reset();

    for (fixture.tokens) |token| {
        try api.step(state, @intCast(token));
        try hybrid.forward(&direct, @intCast(token), shape, weights);
        try testing.expectEqualSlices(f32, direct.logits, api.logits(state));
    }
}

fn expectPrefillMatches(exec: *const Context, width: u32) !void {
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const window: u32 = @intCast(fixture.tokens.len);
    const prompt = try promptOf(allocator, fixture);
    defer allocator.free(prompt);

    var model = engine_glm.Glm.init(allocator, exec.*, shape, weights, 0, width);
    defer model.deinit();
    const api = model.interface();
    const state = try api.create(allocator, window);
    defer api.destroy(allocator, state);
    api.reset(state);
    try api.prefill(state, prompt);

    var direct = try hybrid.State.alloc(allocator, exec, shape, weights, window);
    defer direct.free(allocator);
    direct.reset();
    if (width > 1) {
        var chunk = try hybrid.Chunk.alloc(allocator, exec, shape, weights, width);
        defer chunk.free(allocator);
        try hybrid.prefillChunked(&direct, &chunk, prompt, shape, weights);
    } else {
        try hybrid.prefill(&direct, prompt, shape, weights);
    }
    try testing.expectEqualSlices(f32, direct.logits, api.logits(state));
    try testing.expectEqualSlices(f32, direct.x, engine_glm.Glm.concrete(state).x);
}

test "prefill through the engine equals the direct call without a chunk" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectPrefillMatches(&exec, 0);
}

test "prefill through the engine equals the direct call with a chunk" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    try expectPrefillMatches(&exec, 3);
}

test "advance and finish equal one prefill" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const window: u32 = @intCast(fixture.tokens.len);
    const prompt = try promptOf(allocator, fixture);
    defer allocator.free(prompt);

    var model = engine_glm.Glm.init(allocator, exec, fixture.shape(), fixture.weights(), 0, 3);
    defer model.deinit();
    const api = model.interface();
    const whole = try api.create(allocator, window);
    defer api.destroy(allocator, whole);
    const parts = try api.create(allocator, window);
    defer api.destroy(allocator, parts);
    api.reset(whole);
    api.reset(parts);

    try api.prefill(whole, prompt);
    var at: usize = 0;
    while (at < prompt.len) {
        const end = @min(at + api.info.chunk_width, prompt.len);
        try api.advance(parts, prompt[at..end]);
        at = end;
    }
    try api.finish(parts);
    try testing.expectEqualSlices(f32, api.logits(whole), api.logits(parts));
}

test "a batch step equals the direct batch calls" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const window: u32 = @intCast(fixture.tokens.len);

    var model = engine_glm.Glm.init(allocator, exec, shape, weights, 0, 2);
    defer model.deinit();
    const api = model.interface();

    var states: [2]*engine.State = undefined;
    var direct: [2]hybrid.State = undefined;
    var views: [2]*hybrid.State = undefined;
    for (0..2) |i| {
        states[i] = try api.create(allocator, window);
        api.reset(states[i]);
        direct[i] = try hybrid.State.alloc(allocator, &exec, shape, weights, window);
        direct[i].reset();
        views[i] = &direct[i];
        const seen: u32 = @intCast(fixture.tokens[i]);
        try api.step(states[i], seen);
        try hybrid.forward(&direct[i], seen, shape, weights);
    }
    defer for (0..2) |i| {
        api.destroy(allocator, states[i]);
        direct[i].free(allocator);
    };

    const next = [2]u32{ @intCast(fixture.tokens[2]), @intCast(fixture.tokens[3]) };
    try api.stepBatch(&states, &next);

    var chunk = try hybrid.Chunk.alloc(allocator, &exec, shape, weights, 2);
    defer chunk.free(allocator);
    try hybrid.advanceBatch(&views, &chunk, &next, shape, weights);
    try hybrid.batchLogits(&views, &chunk, shape, weights);
    for (0..2) |i| {
        try testing.expectEqualSlices(f32, direct[i].logits, api.logits(states[i]));
    }
}

test "restoring a mark undoes the steps taken after it" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const window: u32 = @intCast(fixture.tokens.len + 2);
    const prompt = try promptOf(allocator, fixture);
    defer allocator.free(prompt);

    var model = engine_glm.Glm.init(allocator, exec, shape, weights, 0, 0);
    defer model.deinit();
    const api = model.interface();

    const want = try api.create(allocator, window);
    defer api.destroy(allocator, want);
    api.reset(want);
    try api.prefill(want, prompt);
    try api.step(want, prompt[0]);

    const got = try api.create(allocator, window);
    defer api.destroy(allocator, got);
    api.reset(got);
    try api.prefill(got, prompt);
    const mark = try api.markCreate(allocator, got);
    defer api.markDestroy(allocator, mark);
    api.markSave(mark, got);
    try api.step(got, prompt[1]);
    api.markRestore(mark, got);
    try api.step(got, prompt[0]);

    try testing.expectEqualSlices(f32, api.logits(want), api.logits(got));
}

test "an engine says what it cannot do" {
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var model = engine_glm.Glm.init(allocator, .{}, fixture.shape(), fixture.weights(), 0, 0);
    defer model.deinit();
    const api = model.interface();
    const state = try api.create(allocator, 4);
    defer api.destroy(allocator, state);
    try testing.expectError(error.Unsupported, api.copy(state, state));
    try testing.expectError(error.Unsupported, api.finish(state));
    try testing.expectError(error.Unsupported, api.advance(state, &.{0}));
    try testing.expectError(error.Unsupported, api.stepBatch(&.{state}, &.{0}));
}

const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz:";

fn tinyVocab(gpa: std.mem.Allocator) !tokenizer.Vocab {
    const named = [_][]const u8{ "<s>", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<think>", "<|endoftext|>", "\u{0120}" };
    const texts = try gpa.alloc([]const u8, named.len + letters.len);
    const types = try gpa.alloc(tokenizer.TokenType, texts.len);
    for (named, 0..) |name, i| {
        texts[i] = name;
        types[i] = if (i == named.len - 1) .normal else .control;
    }
    for (letters, 0..) |_, i| {
        texts[named.len + i] = letters[i .. i + 1];
        types[named.len + i] = .normal;
    }
    return .{
        .texts = texts,
        .types = types,
        .specials = .{ .bos = 0, .eos = 6 },
        .model = "gpt2",
        .pre = "",
        .allocator = gpa,
    };
}

test "the GLM text builds the chat prompt in the documented order" {
    const gpa = testing.allocator;
    var vocab = try tinyVocab(gpa);
    defer gpa.free(vocab.texts);
    defer gpa.free(vocab.types);
    var encoder: tokenizer.Encoder = .{
        .vocab = &vocab,
        .text_to_id = .init(gpa),
        .merge_ranks = .init(gpa),
        .markers = try .init(gpa, &vocab),
        .allocator = gpa,
    };
    defer encoder.deinit();
    for (vocab.texts, 0..) |text, id| try encoder.text_to_id.put(text, @intCast(id));

    var glm = try engine_glm.GlmText.init(gpa, &vocab, &encoder);
    defer glm.deinit(gpa);
    const text = glm.text();
    try testing.expect(text.reasoning_opens);

    const chat_ids = try text.prompt(gpa, .{ .text = "Hi", .mode = .chat, .effort = .low });
    defer gpa.free(chat_ids);
    const head = [_]u32{ 0, 1, 2 };
    try testing.expectEqualSlices(u32, &head, chat_ids[0..3]);
    try testing.expectEqual(@as(u32, 3), chat_ids[chat_ids.len - 5]);
    try testing.expectEqual(@as(u32, 4), chat_ids[chat_ids.len - 2]);
    try testing.expectEqual(@as(u32, 5), chat_ids[chat_ids.len - 1]);

    const done = try text.prompt(gpa, .{ .text = "Hi", .mode = .completion, .prefill = "A" });
    defer gpa.free(done);
    try testing.expectEqual(@as(u32, 0), done[0]);
    try testing.expectEqual(@as(u32, 1), done[1]);
    try testing.expectEqual(@as(usize, 5), done.len);

    const raw = try text.prompt(gpa, .{ .text = "Hi", .mode = .raw });
    defer gpa.free(raw);
    try testing.expectEqual(@as(usize, 2), raw.len);

    try testing.expectError(error.Unsupported, text.prompt(gpa, .{ .text = "Hi", .mode = .raw, .system = "be brief" }));
    try testing.expect(text.isStop(6));
    try testing.expect(!text.isStop(8));

    var piece: std.ArrayList(u8) = .empty;
    defer piece.deinit(gpa);
    try text.decodeToken(9, false, &piece, gpa);
    try text.decodeToken(1, false, &piece, gpa);
    try testing.expectEqualStrings("B", piece.items);
    try text.decodeToken(1, true, &piece, gpa);
    try testing.expectEqualStrings("B<sop>", piece.items);

    const ids = try text.tokenize(gpa, "<|user|>Hi");
    defer gpa.free(ids);
    try testing.expectEqual(@as(u32, 3), ids[0]);

    const rendered = try text.render(gpa, .{ .messages = &.{.{ .role = .user, .content = "Hi" }}, .effort = .max }, true);
    defer gpa.free(rendered);
    try testing.expect(std.mem.endsWith(u8, rendered, "<|assistant|><think>"));
}

test "each engine runs on its own compute context" {
    var host = try host_scope.Scope.init(testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = testing.allocator;
    var fixture = try hybrid_test.Fixture.load(allocator);
    defer fixture.deinit(allocator);
    const shape = fixture.shape();
    const weights = fixture.weights();
    const token: u32 = @intCast(fixture.tokens[0]);

    var first = engine_glm.Glm.init(allocator, exec, shape, weights, 0, 0);
    defer first.deinit();
    const a = try first.interface().create(allocator, 2);
    defer first.interface().destroy(allocator, a);
    first.interface().reset(a);
    {
        var other = try host_scope.Scope.init(allocator);
        defer other.deinit();
        var second = engine_glm.Glm.init(allocator, .{ .compute = &other.engine }, shape, weights, 0, 0);
        defer second.deinit();
        const b = try second.interface().create(allocator, 2);
        defer second.interface().destroy(allocator, b);
        second.interface().reset(b);
        try first.interface().step(a, token);
        try second.interface().step(b, token);
        try testing.expectEqualSlices(f32, first.interface().logits(a), second.interface().logits(b));
    }
    try first.interface().step(a, token);

    // GLM needs the host kernels, so a state without a context must not find those of `first`.
    var bare = engine_glm.Glm.init(allocator, .{}, shape, weights, 0, 0);
    defer bare.deinit();
    const c = try bare.interface().create(allocator, 2);
    defer bare.interface().destroy(allocator, c);
    bare.interface().reset(c);
    try testing.expectError(error.ComputeFailed, bare.interface().step(c, token));
}
