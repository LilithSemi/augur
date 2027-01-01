//! Checks the encoder against reference ids from HuggingFace `tokenizers` on a small vocabulary.

const std = @import("std");
const mini = @import("mini_vocab.zig");
const TokenId = @import("Vocab.zig").TokenId;

const Case = struct { text: []const u8, ids: []const TokenId };

const reference = [_]Case{
    .{ .text = "Hello world", .ids = &.{ 310, 313 } },
    .{ .text = "Hello, world!", .ids = &.{ 310, 44, 313, 33 } },
    .{ .text = "it's IT'S don't we've they'll I'd I'm", .ids = &.{ 364, 317, 272, 84, 314, 309, 110, 318, 258, 101, 320, 312, 121, 319, 272, 315, 272, 316 } },
    .{ .text = "1234567 42 007", .ids = &.{ 327, 51, 330, 54, 55, 32, 329, 32, 326, 55 } },
    .{ .text = "a\n\nb\tc  d", .ids = &.{ 97, 10, 10, 98, 9, 99, 32, 273 } },
    .{ .text = "The quick brown fox jumps over the lazy dog.", .ids = &.{ 341, 101, 32, 285, 365, 32, 347, 376, 110, 274, 377, 32, 368, 370, 115, 298, 270, 114, 312, 32, 267, 390, 309, 103, 46 } },
    .{ .text = "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{3067}\u{3059}\u{3002}", .ids = &.{ 230, 151, 393, 156, 396, 395, 271, 397, 134, 294, 173, 294, 405, 136, 271, 394, 153, 227, 128, 130 } },
    .{ .text = "h\u{e9}llo na\u{ef}ve caf\u{e9}", .ids = &.{ 360, 277, 32, 374, 398, 302, 358 } },
    .{ .text = "def f(x):\n    return x ** 2  # square\n", .ids = &.{ 351, 102, 274, 321, 322, 10, 307, 32, 286, 287, 383, 32, 120, 32, 323, 32, 50, 32, 32, 35, 275, 285, 346, 10 } },
    .{ .text = "\u{417}\u{434}\u{440}\u{430}\u{432}\u{441}\u{442}\u{432}\u{443}\u{439}, \u{43c}\u{438}\u{440}! \u{393}\u{3b5}\u{3b9}\u{3ac} \u{3c3}\u{3bf}\u{3c5} \u{3ba}\u{3cc}\u{3c3}\u{3bc}\u{3b5}!", .ids = &.{ 208, 151, 208, 400, 208, 399, 129, 209, 130, 292, 131, 208, 185, 44, 32, 208, 188, 208, 403, 33, 300, 147, 290, 206, 404, 172, 32, 311, 191, 207, 133, 300, 186, 207, 140, 311, 188, 290, 33 } },
    .{ .text = "emoji: \u{1f600} \u{1f680} mixed with text", .ids = &.{ 354, 379, 58, 304, 152, 128, 304, 154, 128, 32, 371, 305, 299, 355, 116 } },
    .{ .text = "   leading and trailing   ", .ids = &.{ 259, 303, 353, 276, 299, 385, 369, 307 } },
    .{ .text = "MixedCASE_with-punct/and\\slashes|pipes", .ids = &.{ 337, 333, 69, 343, 266, 324, 388, 325, 342, 267, 386, 391, 282 } },
    .{ .text = "3.14159 and 1e-9 and 0xFF", .ids = &.{ 51, 46, 328, 49, 331, 276, 32, 49, 101, 45, 57, 276, 32, 48, 389 } },
    .{ .text = "\u{d55c}\u{ad6d}\u{c5b4} \u{d14c}\u{c2a4}\u{d2b8}\u{c785}\u{b2c8}\u{b2e4}", .ids = &.{ 237, 149, 156, 234, 401, 236, 150, 180, 32, 237, 133, 140, 236, 138, 392, 138, 402, 158, 133, 296, 136, 296, 164 } },
};

test "the encoder agrees with HuggingFace on every reference case" {
    const a = std.testing.allocator;
    var loaded: mini.Loaded = undefined;
    try loaded.init(a, null);
    defer loaded.deinit(a);

    for (reference) |case| {
        const got = try loaded.encoder.encode(a, case.text, false);
        defer a.free(got);
        std.testing.expectEqualSlices(TokenId, case.ids, got) catch |err| {
            std.debug.print("case <{s}>\n", .{case.text});
            return err;
        };

        const back = try loaded.vocab.decode(a, got, false);
        defer a.free(back);
        try std.testing.expectEqualStrings(case.text, back);
    }
}

test "a vocabulary missing one merge gives other ids for the same text" {
    const a = std.testing.allocator;
    var loaded: mini.Loaded = undefined;
    // Merge 54 makes token 310, which is the whole of "Hello".
    try loaded.init(a, 54);
    defer loaded.deinit(a);

    const got = try loaded.encoder.encode(a, "Hello world", false);
    defer a.free(got);
    try std.testing.expect(!std.mem.eql(TokenId, &.{ 310, 313 }, got));
    const back = try loaded.vocab.decode(a, got, false);
    defer a.free(back);
    try std.testing.expectEqualStrings("Hello world", back);
}
