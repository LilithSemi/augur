const std = @import("std");
const lookup = @import("lookup.zig");

test "a window that never appeared again drafts nothing" {
    var out: [4]u32 = undefined;
    const seen = [_]u32{ 1, 2, 3, 4, 5 };
    try std.testing.expectEqual(@as(usize, 0), lookup.draft(&seen, 3, &out).len);
}

test "a repeated window drafts what followed it" {
    var out: [4]u32 = undefined;
    const seen = [_]u32{ 7, 8, 9, 40, 41, 7, 8, 9 };
    const got = lookup.draft(&seen, 3, &out);
    try std.testing.expectEqualSlices(u32, &.{ 40, 41, 7, 8 }, got);
}

test "the latest occurrence wins" {
    var out: [2]u32 = undefined;
    // 1,2 appears twice before the window; the draft follows the second.
    const seen = [_]u32{ 1, 2, 50, 1, 2, 60, 61, 1, 2 };
    const got = lookup.draft(&seen, 2, &out);
    try std.testing.expectEqualSlices(u32, &.{ 60, 61 }, got);
}

test "a draft is cut to the room it is given" {
    var out: [1]u32 = undefined;
    const seen = [_]u32{ 7, 8, 40, 41, 42, 7, 8 };
    const got = lookup.draft(&seen, 2, &out);
    try std.testing.expectEqualSlices(u32, &.{40}, got);
}

test "a window its own copy runs straight into drafts the repeat" {
    var out: [4]u32 = undefined;
    // The earlier 5,6 is immediately before the window, so reading on from it reads the
    // window itself. That is the right answer: this text has a period of two, and a
    // repeated pattern is exactly what carries on.
    const seen = [_]u32{ 5, 6, 5, 6 };
    try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, lookup.draft(&seen, 2, &out));
}

test "a history no longer than the window drafts nothing" {
    var out: [4]u32 = undefined;
    const seen = [_]u32{ 1, 2, 3 };
    try std.testing.expectEqual(@as(usize, 0), lookup.draft(&seen, 3, &out).len);
}

test "an order of zero or no room drafts nothing" {
    var out: [4]u32 = undefined;
    var none: [0]u32 = undefined;
    const seen = [_]u32{ 1, 2, 3, 1, 2, 3 };
    try std.testing.expectEqual(@as(usize, 0), lookup.draft(&seen, 0, &out).len);
    try std.testing.expectEqual(@as(usize, 0), lookup.draft(&seen, 3, &none).len);
}

test "agreement counts up to the first mistake" {
    try std.testing.expectEqual(@as(usize, 2), lookup.agreement(&.{ 1, 2, 3 }, &.{ 1, 2, 9, 3 }));
    try std.testing.expectEqual(@as(usize, 3), lookup.agreement(&.{ 1, 2, 3 }, &.{ 1, 2, 3 }));
    try std.testing.expectEqual(@as(usize, 0), lookup.agreement(&.{9}, &.{1}));
    try std.testing.expectEqual(@as(usize, 1), lookup.agreement(&.{ 1, 2 }, &.{1}));
}
