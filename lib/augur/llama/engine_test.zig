const std = @import("std");
const api = @import("../engine.zig");
const Context = @import("../Context.zig").Context;
const engine_mod = @import("engine.zig");
const forward_test = @import("forward_test.zig");

const testing = std.testing;
const Tiny = forward_test.Tiny;

fn expectSame(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expect(@abs(w - g) <= 2e-4 * @max(1.0, @abs(w)));
}

test "blocks, single tokens and the other calls of the interface give the same scores" {
    const gpa = testing.allocator;
    const tiny = try Tiny.init(gpa, forward_test.lama, 7);
    defer tiny.deinit(gpa);
    const exec: Context = .{};
    var engine: engine_mod.Engine = .{ .exec = &exec, .config = &tiny.config, .weights = &tiny.weights, .format = .f32, .rows = 4 };
    const e = engine.interface();
    try testing.expect(e.info.capabilities.batch and e.info.capabilities.chunked and e.info.capabilities.rewind and !e.info.capabilities.speculate);
    try testing.expectEqual(@as(u32, 4), e.info.chunk_width);
    try testing.expectEqual(@as(u32, 53), e.info.vocab);
    const seq = forward_test.sequence;
    const other = forward_test.other;

    const whole = try e.create(gpa, 32);
    defer e.destroy(gpa, whole);
    const single = try e.create(gpa, 32);
    defer e.destroy(gpa, single);
    try e.prefill(whole, &seq);
    for (seq) |t| try e.step(single, t);
    try expectSame(e.logits(single), e.logits(whole));

    // Chunks and the finish call.
    const chunked = try e.create(gpa, 32);
    defer e.destroy(gpa, chunked);
    try e.advance(chunked, seq[0..4]);
    try e.advance(chunked, seq[4..8]);
    try e.advance(chunked, seq[8..]);
    try e.finish(chunked);
    try expectSame(e.logits(whole), e.logits(chunked));

    // Two chats in one pass give what each gives alone.
    const a = try e.create(gpa, 32);
    defer e.destroy(gpa, a);
    const b = try e.create(gpa, 32);
    defer e.destroy(gpa, b);
    const alone = try e.create(gpa, 32);
    defer e.destroy(gpa, alone);
    try e.prefill(a, seq[0..6]);
    try e.prefill(b, other[0..3]);
    try e.prefill(alone, other[0..3]);
    try e.stepBatch(&.{ a, b }, &.{ seq[6], other[3] });
    try e.step(alone, other[3]);
    try expectSame(e.logits(alone), e.logits(b));
    const a_alone = try e.create(gpa, 32);
    defer e.destroy(gpa, a_alone);
    try e.prefill(a_alone, seq[0..7]);
    try expectSame(e.logits(a_alone), e.logits(a));

    // A mark brings a state back, with its scores.
    const mark = try e.markCreate(gpa, whole);
    defer e.markDestroy(gpa, mark);
    e.markSave(mark, whole);
    const saved = try gpa.dupe(f32, e.logits(whole));
    defer gpa.free(saved);
    try e.step(whole, 5);
    try e.step(whole, 6);
    e.markRestore(mark, whole);
    try expectSame(saved, e.logits(whole));
    try e.step(whole, 9);
    try e.step(single, 9);
    try expectSame(e.logits(single), e.logits(whole));

    // A copy goes on as its source does.
    const copy = try e.create(gpa, 40);
    defer e.destroy(gpa, copy);
    try e.copy(copy, single);
    try expectSame(e.logits(single), e.logits(copy));
    try e.step(copy, 3);
    try e.step(single, 3);
    try expectSame(e.logits(single), e.logits(copy));

    // A reset forgets everything.
    e.reset(copy);
    try e.prefill(copy, seq[0..3]);
    const three = try e.create(gpa, 32);
    defer e.destroy(gpa, three);
    try e.prefill(three, seq[0..3]);
    try expectSame(e.logits(three), e.logits(copy));
}

test "a chat that is full says so" {
    const gpa = testing.allocator;
    const tiny = try Tiny.init(gpa, forward_test.lama, 7);
    defer tiny.deinit(gpa);
    const exec: Context = .{};
    var engine: engine_mod.Engine = .{ .exec = &exec, .config = &tiny.config, .weights = &tiny.weights, .format = .bf16, .rows = 4 };
    const e = engine.interface();
    const state = try e.create(gpa, 5);
    defer e.destroy(gpa, state);
    // Invalid input must not leave a prefix in the cache, even across block boundaries.
    try testing.expectError(error.Full, e.prefill(state, forward_test.sequence[0..6]));
    try testing.expectError(error.Malformed, e.prefill(state, &.{ 1, 2, 3, 4, tiny.config.vocab }));
    try testing.expectError(error.Malformed, e.stepBatch(&.{ state, state }, &.{ 1, 2 }));
    try e.prefill(state, forward_test.sequence[0..5]);
    try testing.expectError(error.Full, e.step(state, 1));
}
