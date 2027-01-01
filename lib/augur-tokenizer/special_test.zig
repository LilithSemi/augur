const std = @import("std");
const special = @import("special.zig");
const mini = @import("mini_vocab.zig");
const TokenId = @import("Vocab.zig").TokenId;

fn expectIds(want: []const TokenId, text: []const u8) !void {
    const a = std.testing.allocator;
    var loaded: mini.Loaded = undefined;
    try loaded.init(a, null);
    defer loaded.deinit(a);

    const got = try special.encode(a, &loaded.encoder, loaded.markers, text);
    defer a.free(got);
    try std.testing.expectEqualSlices(TokenId, want, got);
}

// Every expected sequence below came from HuggingFace `tokenizers` reading the same merges
// and markers, so a disagreement here is a disagreement with the reference.

test "a rendered chat prompt tokenizes to what HuggingFace produces" {
    try expectIds(
        &.{ 406, 407, 408, 340, 387, 32, 334, 357, 116, 58, 32, 279, 120, 409, 335, 381, 256, 32, 338, 339, 305, 302, 116, 275, 380, 107, 32, 40, 373, 97, 41, 410, 411 },
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>Explain NixOS with cat speak (nya)<|assistant|><think>",
    );
}

test "a marker on its own is one token" {
    try expectIds(&.{409}, "<|user|>");
    try expectIds(&.{411}, "<think>");
    try expectIds(&.{412}, "</think>");
}

test "two markers in a row are two tokens" {
    try expectIds(&.{ 409, 409 }, "<|user|><|user|>");
}

test "the start of a marker with no end is plain text" {
    try expectIds(&.{ 97, 60, 124, 117, 115, 101, 114 }, "a<|user");
}

test "text with no marker is unchanged by the special pass" {
    const a = std.testing.allocator;
    var loaded: mini.Loaded = undefined;
    try loaded.init(a, null);
    defer loaded.deinit(a);

    const text = "Machine learning is a field of study.";
    const plain = try loaded.encoder.encode(a, text, false);
    defer a.free(plain);
    const got = try special.encode(a, &loaded.encoder, loaded.markers, text);
    defer a.free(got);
    try std.testing.expectEqualSlices(TokenId, plain, got);
    try std.testing.expectEqualSlices(TokenId, &.{ 279, 348, 256, 101, 303, 384, 32, 363, 32, 97, 274, 366, 298, 102, 275, 287, 352, 46 }, got);
}

test "a marker is matched at the very start and the very end" {
    try expectIds(&.{ 407, 372, 409 }, "<sop>mid<|user|>");
}

test "an empty string gives no tokens" {
    try expectIds(&.{}, "");
}

test "the longest marker wins over a shorter one sharing its start" {
    // `<|begin_of_` is also a marker and is a prefix of the longer one.
    try expectIds(&.{413}, "<|begin_of_image|>");
    try expectIds(&.{414}, "<|begin_of_");
}

test "markers are sorted longest first" {
    const a = std.testing.allocator;
    var loaded: mini.Loaded = undefined;
    try loaded.init(a, null);
    defer loaded.deinit(a);

    try std.testing.expectEqual(mini.markers.len, loaded.markers.entries.len);
    for (loaded.markers.entries[1..], 0..) |entry, i| {
        try std.testing.expect(loaded.markers.entries[i].text.len >= entry.text.len);
    }
}
