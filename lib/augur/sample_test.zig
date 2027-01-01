const std = @import("std");
const sample = @import("sample.zig");

const Sampler = sample.Sampler;

fn fixed(value: u64) std.Random.Xoshiro256 {
    return std.Random.DefaultPrng.init(value);
}

test "argmax finds the highest logit" {
    try std.testing.expectEqual(@as(u32, 2), sample.argmax(&.{ -1.0, 0.5, 9.0, 8.0 }));
    try std.testing.expectEqual(@as(u32, 0), sample.argmax(&.{7.0}));
}

test "argmax keeps the first of a tie" {
    try std.testing.expectEqual(@as(u32, 1), sample.argmax(&.{ 0.0, 3.0, 3.0 }));
}

test "temperature zero is argmax" {
    var prng = fixed(1);
    var sampler = try Sampler.init(std.testing.allocator, .{ .temperature = 0 }, 4, prng.random());
    defer sampler.deinit(std.testing.allocator);

    for (0..16) |_| {
        try std.testing.expectEqual(@as(u32, 3), sampler.pick(&.{ 1.0, 2.0, 0.0, 5.0 }));
    }
}

test "a dominant logit wins every draw" {
    var prng = fixed(2);
    var sampler = try Sampler.init(std.testing.allocator, .{}, 4, prng.random());
    defer sampler.deinit(std.testing.allocator);

    for (0..64) |_| {
        try std.testing.expectEqual(@as(u32, 1), sampler.pick(&.{ 0.0, 40.0, 0.0, 0.0 }));
    }
}

test "top_k keeps only the best k ids" {
    var prng = fixed(3);
    var sampler = try Sampler.init(
        std.testing.allocator,
        .{ .top_k = 2, .top_p = 1.0 },
        6,
        prng.random(),
    );
    defer sampler.deinit(std.testing.allocator);

    const logits = [_]f32{ 1.0, 5.0, 2.0, 4.9, 0.0, 3.0 };
    for (0..256) |_| {
        const id = sampler.pick(&logits);
        try std.testing.expect(id == 1 or id == 3);
    }
}

test "top_k larger than the row is harmless" {
    var prng = fixed(4);
    var sampler = try Sampler.init(
        std.testing.allocator,
        .{ .top_k = 99, .top_p = 1.0 },
        3,
        prng.random(),
    );
    defer sampler.deinit(std.testing.allocator);

    for (0..64) |_| {
        const id = sampler.pick(&.{ 1.0, 2.0, 3.0 });
        try std.testing.expect(id < 3);
    }
}

test "top_p cuts the tail off" {
    var prng = fixed(5);
    var sampler = try Sampler.init(
        std.testing.allocator,
        .{ .top_p = 0.5, .top_k = 0 },
        4,
        prng.random(),
    );
    defer sampler.deinit(std.testing.allocator);

    // Softmax of this row is about 0.64, 0.24, 0.09, 0.03, so the nucleus is the first entry
    // on its own.
    for (0..128) |_| {
        try std.testing.expectEqual(@as(u32, 0), sampler.pick(&.{ 3.0, 2.0, 1.0, 0.0 }));
    }
}

test "draws follow the softmax of the row" {
    var prng = fixed(6);
    var sampler = try Sampler.init(
        std.testing.allocator,
        .{ .temperature = 1.0, .top_p = 1.0, .top_k = 0 },
        2,
        prng.random(),
    );
    defer sampler.deinit(std.testing.allocator);

    const rounds = 20000;
    var hits: usize = 0;
    for (0..rounds) |_| {
        if (sampler.pick(&.{ 0.0, @log(3.0) }) == 1) hits += 1;
    }

    // The second entry should win three draws in four.
    const share = @as(f64, @floatFromInt(hits)) / rounds;
    try std.testing.expect(share > 0.72 and share < 0.78);
}

test "temperature spreads the draws out" {
    const logits = [_]f32{ 0.0, 1.0 };

    var cold = fixed(7);
    var sharp = try Sampler.init(
        std.testing.allocator,
        .{ .temperature = 0.1, .top_p = 1.0, .top_k = 0 },
        2,
        cold.random(),
    );
    defer sharp.deinit(std.testing.allocator);

    var hot = fixed(7);
    var flat = try Sampler.init(
        std.testing.allocator,
        .{ .temperature = 10.0, .top_p = 1.0, .top_k = 0 },
        2,
        hot.random(),
    );
    defer flat.deinit(std.testing.allocator);

    const rounds = 4000;
    var sharp_hits: usize = 0;
    var flat_hits: usize = 0;
    for (0..rounds) |_| {
        if (sharp.pick(&logits) == 0) sharp_hits += 1;
        if (flat.pick(&logits) == 0) flat_hits += 1;
    }

    try std.testing.expect(sharp_hits < rounds / 20);
    try std.testing.expect(flat_hits > rounds * 2 / 5);
}

test "the same seed gives the same tokens" {
    const logits = [_]f32{ 1.0, 1.1, 0.9, 1.05, 0.95 };

    var first: [32]u32 = undefined;
    var second: [32]u32 = undefined;
    for ([_]*[32]u32{ &first, &second }) |out| {
        var prng = fixed(99);
        var sampler = try Sampler.init(std.testing.allocator, .{}, logits.len, prng.random());
        defer sampler.deinit(std.testing.allocator);
        for (out) |*slot| slot.* = sampler.pick(&logits);
    }
    try std.testing.expectEqualSlices(u32, &first, &second);
}

test "a long row keeps every one of the best k" {
    const allocator = std.testing.allocator;
    const vocab = 4096;
    const logits = try allocator.alloc(f32, vocab);
    defer allocator.free(logits);

    var prng = fixed(11);
    const random = prng.random();
    for (logits) |*slot| slot.* = random.float(f32);

    // Plant eight unmistakable winners away from the start of the row.
    const planted = [_]u32{ 7, 100, 999, 1500, 2048, 3000, 3333, 4095 };
    for (planted) |id| logits[id] = 50.0 + @as(f32, @floatFromInt(id % 3));

    var sampler = try Sampler.init(
        allocator,
        .{ .top_k = planted.len, .top_p = 1.0 },
        vocab,
        random,
    );
    defer sampler.deinit(allocator);

    var seen: usize = 0;
    for (0..20000) |_| {
        const id = sampler.pick(logits);
        try std.testing.expect(std.mem.indexOfScalar(u32, &planted, id) != null);
        seen |= @as(usize, 1) << @intCast(std.mem.indexOfScalar(u32, &planted, id).?);
    }
    try std.testing.expectEqual((@as(usize, 1) << planted.len) - 1, seen);
}
