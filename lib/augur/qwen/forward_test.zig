const std = @import("std");
const augur_weights = @import("augur-weights");
const forward = @import("forward.zig");
const loader = @import("loader.zig");
const files = @import("loader_test.zig");
const synthetic = @import("synthetic_test.zig");
const tiny = @import("tiny.zig");
const Config = @import("Config.zig").Config;

const testing = std.testing;
const gpa = testing.allocator;
const max_ctx = 40;

/// Scores of rows together and of one row at a time sum in another order, so the last bits differ.
/// The difference to the largest score stays under 2e-5.
pub fn expectNear(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    var peak: f32 = 0;
    var worst: f32 = 0;
    for (want, got) |w, g| {
        peak = @max(peak, @abs(w));
        worst = @max(worst, @abs(w - g));
    }
    if (worst > 2e-5 * peak) {
        std.debug.print("largest difference {e} against the largest score {e}\n", .{ worst, peak });
        return error.TestUnexpectedResult;
    }
}

/// The small model with random weights.
const Small = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    config: Config,
    store: augur_weights.Store,
    model: loader.Model,

    fn init(self: *Small) !void {
        self.tmp = testing.tmpDir(.{});
        self.arena = .init(gpa);
        const arena = self.arena.allocator();
        self.config = try tiny.config(gpa);
        var mtp: usize = 0;
        var vision: usize = 0;
        const entries = try files.checkpoint(arena, self.config, &mtp, &vision);
        for (entries, 0..) |*entry, i| {
            if (std.mem.eql(u8, entry.dtype, "BF16")) entry.bytes = (try synthetic.matrix(arena, 100 + i, entry.dims, 0.4)).data;
        }
        try files.writeFile(&self.tmp, entries);
        self.store = try files.openTiny(&self.tmp);
        self.model = try .load(gpa, &self.store, self.config);
    }

    fn deinit(self: *Small) void {
        self.model.deinit();
        self.store.deinit();
        self.config.deinit();
        self.arena.deinit();
        self.tmp.cleanup();
    }
};

const text = [_]u32{ 3, 9, 1, 7, 22, 4, 4, 15, 30, 2, 9, 1, 7, 5, 38, 11, 12, 13, 3, 9, 1, 0 };

test "rows of one chat and of several give the scores of one token at a time" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    for ([_]usize{ 0, 3 }) |threads| {
        var rig: synthetic.Rig = try .init(gpa, threads);
        defer rig.deinit(gpa);
        const exec = &rig.exec;
        var batch: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 8, max_ctx);
        defer batch.free();
        var states: [3]forward.State = undefined;
        for (&states) |*s| s.* = try .alloc(gpa, &small.model, small.config, max_ctx);
        defer for (&states) |*s| s.free();

        for (text) |token| try forward.forwardRows(exec, &batch, &.{&states[0]}, null, &small.model, &.{token}, &.{true});
        try forward.prefill(exec, &batch, &states[1], &small.model, &text);
        try testing.expectEqual(text.len, states[1].pos);
        try expectNear(states[0].logits, states[1].logits);

        // Two chats in one pass, one with three tokens and one with one.
        states[1].reset();
        try forward.prefill(exec, &batch, &states[1], &small.model, text[0 .. text.len - 3]);
        states[2].copyFrom(&states[0]);
        const a = &states[1];
        const b = &states[2];
        try forward.forwardRows(exec, &batch, &.{ a, a, a, b }, null, &small.model, &.{ text[19], text[20], text[21], 6 }, &.{ false, false, true, true });
        try expectNear(states[0].logits, a.logits);
        try forward.forwardRows(exec, &batch, &.{&states[0]}, null, &small.model, &.{6}, &.{true});
        try expectNear(states[0].logits, b.logits);
    }
}

test "tokens that are taken back leave no trace" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    var rig: synthetic.Rig = try .init(gpa, 2);
    defer rig.deinit(gpa);
    const exec = &rig.exec;
    var batch: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 8, max_ctx);
    defer batch.free();
    var plain: forward.State = try .alloc(gpa, &small.model, small.config, max_ctx);
    defer plain.free();
    var cut: forward.State = try .alloc(gpa, &small.model, small.config, max_ctx);
    defer cut.free();
    var spare: forward.Spare = try .alloc(gpa, &small.model, small.config, 5);
    defer spare.free();
    for (1..6) |kept| {
        plain.reset();
        cut.reset();
        try forward.prefill(exec, &batch, &plain, &small.model, text[0..12]);
        cut.copyFrom(&plain);
        // The tokens after the kept ones are wrong drafts, one of them ends the text.
        var run = text[12..17].*;
        for (run[kept..]) |*token| token.* = 7;
        try forward.forwardRows(exec, &batch, &@as([5]*forward.State, @splat(&cut)), &@as([5]*forward.Spare, @splat(&spare)), &small.model, &run, &.{ false, false, false, false, true });
        forward.keep(&cut, &spare, kept);
        try testing.expectEqual(12 + kept, cut.pos);
        for ([_][]const u32{text[12 .. 12 + kept]}) |tokens| try forward.prefill(exec, &batch, &plain, &small.model, tokens);
        for (text[17..]) |token| {
            try forward.forwardRows(exec, &batch, &.{&plain}, null, &small.model, &.{token}, &.{true});
            try forward.forwardRows(exec, &batch, &.{&cut}, null, &small.model, &.{token}, &.{true});
            try expectNear(plain.logits, cut.logits);
        }
    }
}

pub fn sameBits(want: []const f32, got: []const f32) !void {
    try testing.expectEqualSlices(u32, @ptrCast(want), @ptrCast(got));
}

/// Whether the caches and the states of the two chats hold the same bits.
pub fn sameChat(a: *const forward.State, b: *const forward.State) !void {
    try testing.expectEqual(a.pos, b.pos);
    try sameBits(a.logits, b.logits);
    for (a.mixers, b.mixers) |x, y| switch (x) {
        .delta_net => |d| {
            const e = y.delta_net;
            try testing.expectEqual(d.pending, e.pending);
            inline for (.{ "s", "conv", "decay", "keys", "deltas" }) |name| try sameBits(@field(d, name), @field(e, name));
        },
        .attention => |p| {
            const q = y.attention;
            try testing.expectEqual(p.len, q.len);
            inline for (.{ "keys", "values", "raw", "pooled" }) |name| try sameBits(@field(p, name), @field(q, name));
        },
    };
}

test "a slab of 256 rows leaves the same chat as blocks of 32" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    const window = 640;
    var rig: synthetic.Rig = try .init(gpa, 3);
    defer rig.deinit(gpa);
    const exec = &rig.exec;
    var blocks: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 32, window);
    defer blocks.free();
    var slab: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 256, window);
    defer slab.free();
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5 + 3) % 40);
    var want: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer want.free();
    var got: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer got.free();
    for ([_]usize{ 1, 31, 32, 33, 255, 256, 257, 600 }) |len| {
        want.reset();
        try forward.prefill(exec, &blocks, &want, &small.model, tokens[0..len]);
        // The experts of the slab as one call and as one call for each block.
        for ([_]usize{ 32, 256 }) |experts_rows| {
            got.reset();
            slab.experts_rows = experts_rows;
            try forward.prefill(exec, &slab, &got, &small.model, tokens[0..len]);
            try sameChat(&want, &got);
        }
        // Both chats go on with one token and stay equal.
        try forward.forwardRows(exec, &blocks, &.{&want}, null, &small.model, &.{9}, &.{true});
        try forward.forwardRows(exec, &slab, &.{&got}, null, &small.model, &.{9}, &.{true});
        try sameChat(&want, &got);
    }
}

test "blocks of a slab in another order give another chat" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    const window = 300;
    var rig: synthetic.Rig = try .init(gpa, 2);
    defer rig.deinit(gpa);
    const exec = &rig.exec;
    var batch: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 32, window);
    defer batch.free();
    var tokens: [128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5 + 3) % 40);
    var right: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer right.free();
    var wrong: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer wrong.free();
    try forward.prefill(exec, &batch, &right, &small.model, &tokens);
    // The second block of 32 rows comes before the first.
    var swapped = tokens;
    @memcpy(swapped[0..32], tokens[32..64]);
    @memcpy(swapped[32..64], tokens[0..32]);
    try forward.prefill(exec, &batch, &wrong, &small.model, &swapped);
    try testing.expectError(error.TestExpectedEqual, sameChat(&right, &wrong));
}

test "a slab refuses the scores of each row and tokens that are taken back" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    var rig: synthetic.Rig = try .init(gpa, 0);
    defer rig.deinit(gpa);
    const exec = &rig.exec;
    var batch: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 64, 80);
    defer batch.free();
    try batch.allocScores(small.config.vocab);
    var state: forward.State = try .alloc(gpa, &small.model, small.config, 80);
    defer state.free();
    const states: [40]*forward.State = @splat(&state);
    var tokens: [40]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i % 40);
    const wanted: [40]bool = @splat(false);
    try testing.expectError(error.Malformed, forward.forwardRowsScored(exec, &batch, &states, null, &small.model, &tokens, &wanted));
    var spares: [40]*forward.Spare = undefined;
    try testing.expectError(error.Malformed, forward.forwardRows(exec, &batch, &states, &spares, &small.model, &tokens, &wanted));
}

test "projections of 128 rows leave the same chat as blocks of 32" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    const window = 640;
    var rig: synthetic.Rig = try .init(gpa, 3);
    defer rig.deinit(gpa);
    const exec = &rig.exec;
    var blocks: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 32, window);
    defer blocks.free();
    var tokens: [600]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5 + 3) % 40);
    var want: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer want.free();
    var got: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer got.free();
    for ([_]usize{ 32, 64, 128 }) |project| {
        var wide: forward.Batch = try .allocProject(gpa, exec, &small.model, small.config, 256, window, project);
        defer wide.free();
        for ([_]usize{ 1, 31, 32, 33, 127, 128, 129, 256, 257, 600 }) |len| {
            want.reset();
            try forward.prefill(exec, &blocks, &want, &small.model, tokens[0..len]);
            // The experts of a slab as one call and as one call for each block.
            for ([_]usize{ 32, 256 }) |experts_rows| {
                got.reset();
                wide.experts_rows = experts_rows;
                try forward.prefill(exec, &wide, &got, &small.model, tokens[0..len]);
                try sameChat(&want, &got);
            }
        }
    }
}

test "blocks of a wide pass in another order give another chat" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    const window = 300;
    var rig: synthetic.Rig = try .init(gpa, 2);
    defer rig.deinit(gpa);
    const exec = &rig.exec;
    var batch: forward.Batch = try .allocProject(gpa, exec, &small.model, small.config, 128, window, 128);
    defer batch.free();
    var tokens: [128]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5 + 3) % 40);
    var right: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer right.free();
    var wrong: forward.State = try .alloc(gpa, &small.model, small.config, window);
    defer wrong.free();
    try forward.prefill(exec, &batch, &right, &small.model, &tokens);
    // The third block of 32 rows comes before the second, inside one projection of 128 rows.
    var swapped = tokens;
    @memcpy(swapped[32..64], tokens[64..96]);
    @memcpy(swapped[64..96], tokens[32..64]);
    try forward.prefill(exec, &batch, &wrong, &small.model, &swapped);
    try testing.expectError(error.TestExpectedEqual, sameChat(&right, &wrong));
}
