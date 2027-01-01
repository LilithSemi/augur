const std = @import("std");
const augur_weights = @import("augur-weights");
const forward = @import("forward.zig");
const loader = @import("loader.zig");
const files = @import("loader_test.zig");
const ngram = @import("ngram.zig");
const prefetch = @import("prefetch.zig");
const synthetic = @import("synthetic_test.zig");
const tiny = @import("tiny.zig");
const Config = @import("Config.zig").Config;

const testing = std.testing;
const gpa = testing.allocator;
const max_ctx = 40;

const text = [_]u32{ 3, 9, 1, 7, 22, 4, 4, 15, 30, 2, 9, 1, 7, 5, 38, 11, 12, 13, 3, 9, 1, 0 };

/// A table of 16 heads and 320 byte rows in untouched anonymous memory.
const Big = struct {
    memory: []align(std.heap.page_size_min) u8,
    shard: [1]augur_weights.Tensor,
    weights: loader.NgramWeights,

    const head_rows = 50_000;
    const row_bytes = 320;

    fn init(self: *Big, c: Config) !void {
        var spec = ngram.Spec.init(c);
        spec.n_heads = 16;
        spec.heads_per_order = 8;
        for (0..16) |h| {
            spec.sizes[h] = head_rows + h;
            spec.offsets[h] = h * (head_rows + 16);
        }
        const rows = 16 * (head_rows + 16);
        self.memory = try std.posix.mmap(null, rows * row_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0);
        self.shard[0] = .{ .name = "table", .dims = &.{ rows, 160 }, .quant = .bf16, .data = self.memory };
        self.weights = undefined;
        self.weights.spec = spec;
        self.weights.shards = &self.shard;
        self.weights.rows_per_shard = rows;
        self.weights.row_width = 160;
    }

    fn deinit(self: *Big) void {
        std.posix.munmap(self.memory);
    }
};

fn waitFor(p: *prefetch.Prefetch) !void {
    for (0..5000) |_| {
        const s = p.stats();
        if (s.touched == s.asked) return;
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    return error.TestUnexpectedResult;
}

test "the helpers touch each page that is asked for and a page is asked for once" {
    var config = try tiny.config(gpa);
    defer config.deinit();
    var big: Big = undefined;
    try big.init(config);
    defer big.deinit();
    const p = (try prefetch.Prefetch.start(gpa, testing.io, &big.weights, null, 3)).?;
    defer p.deinit();

    var history: ngram.History = .init(0);
    var tokens: [200]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast(i * 7 + 1);
    var again = history;
    p.request(&history, &tokens);
    const first = p.stats();
    try testing.expect(first.asked >= 200 * 16 / 2);
    try waitFor(p);
    p.request(&again, &tokens);
    const second = p.stats();
    try testing.expectEqual(first.asked, second.asked);
    try testing.expect(second.repeated >= 200 * 16);
    try testing.expectEqual(0, second.dropped);
    try waitFor(p);
}

test "helpers start and stop without a leak, also with requests that wait" {
    var config = try tiny.config(gpa);
    defer config.deinit();
    var big: Big = undefined;
    try big.init(config);
    defer big.deinit();
    for (0..40) |round| {
        const helpers: u32 = @intCast(1 + round % 4);
        const p = (try prefetch.Prefetch.start(gpa, testing.io, &big.weights, null, helpers)).?;
        var history: ngram.History = .init(0);
        var tokens: [64]u32 = undefined;
        for (&tokens, 0..) |*t, i| t.* = @intCast(round * 1000 + i);
        p.request(&history, &tokens);
        p.deinit();
    }
    try testing.expectEqual(null, try prefetch.Prefetch.start(gpa, testing.io, &big.weights, null, 0));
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

test "scores are the same with and without the helpers" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    var rig: synthetic.Rig = try .init(gpa, 2);
    defer rig.deinit(gpa);
    const exec = &rig.exec;

    var plain: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 8, max_ctx);
    defer plain.free();
    var helped: forward.Batch = try .alloc(gpa, exec, &small.model, small.config, 8, max_ctx);
    defer helped.free();
    const p = (try prefetch.Prefetch.start(gpa, testing.io, &small.model.ngram, null, 2)).?;
    defer p.deinit();
    helped.prefetch = p;

    var a: [2]forward.State = undefined;
    var b: [2]forward.State = undefined;
    for (&a) |*s| s.* = try .alloc(gpa, &small.model, small.config, max_ctx);
    defer for (&a) |*s| s.free();
    for (&b) |*s| s.* = try .alloc(gpa, &small.model, small.config, max_ctx);
    defer for (&b) |*s| s.free();

    try forward.prefill(exec, &plain, &a[0], &small.model, text[0..13]);
    try forward.prefill(exec, &helped, &b[0], &small.model, text[0..13]);
    try testing.expectEqualSlices(f32, a[0].logits, b[0].logits);
    a[1].copyFrom(&a[0]);
    b[1].copyFrom(&b[0]);
    const tail = text[13..];
    try forward.forwardRows(exec, &plain, &.{ &a[0], &a[0], &a[1] }, null, &small.model, &.{ tail[0], tail[1], 6 }, &.{ false, true, true });
    try forward.forwardRows(exec, &helped, &.{ &b[0], &b[0], &b[1] }, null, &small.model, &.{ tail[0], tail[1], 6 }, &.{ false, true, true });
    try testing.expectEqualSlices(f32, a[0].logits, b[0].logits);
    try testing.expectEqualSlices(f32, a[1].logits, b[1].logits);
    for (tail[2..]) |token| {
        try forward.forwardRows(exec, &plain, &.{&a[0]}, null, &small.model, &.{token}, &.{true});
        try forward.forwardRows(exec, &helped, &.{&b[0]}, null, &small.model, &.{token}, &.{true});
        try testing.expectEqualSlices(f32, a[0].logits, b[0].logits);
    }
    const s = p.stats();
    try testing.expect(s.asked + s.repeated > 0);
}
