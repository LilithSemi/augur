const std = @import("std");
const arguments = @import("arguments.zig");

fn pairsFrom(gpa: std.mem.Allocator, body: []const u8) !struct {
    parsed: std.json.Parsed(std.json.Value),
    arena: std.heap.ArenaAllocator,
    pairs: []const @import("augur-chat").Conversation.ToolCall.Argument,
} {
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, body, .{});
    errdefer parsed.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const pairs = try arguments.fromObject(arena.allocator(), parsed.value.object);
    return .{ .parsed = parsed, .arena = arena, .pairs = pairs };
}

test "a string argument keeps its text unquoted" {
    var got = try pairsFrom(std.testing.allocator, "{\"city\": \"Osaka\"}");
    defer got.parsed.deinit();
    defer got.arena.deinit();

    try std.testing.expectEqual(@as(usize, 1), got.pairs.len);
    try std.testing.expectEqualStrings("city", got.pairs[0].key);
    try std.testing.expectEqualStrings("Osaka", got.pairs[0].value);
}

test "a number argument becomes its JSON text" {
    var got = try pairsFrom(std.testing.allocator, "{\"count\": 3}");
    defer got.parsed.deinit();
    defer got.arena.deinit();
    try std.testing.expectEqualStrings("3", got.pairs[0].value);
}

test "an object argument becomes its JSON text" {
    var got = try pairsFrom(std.testing.allocator, "{\"body\": {\"a\": 1}}");
    defer got.parsed.deinit();
    defer got.arena.deinit();
    try std.testing.expectEqualStrings("{\"a\":1}", got.pairs[0].value);
}

test "an array argument becomes its JSON text" {
    var got = try pairsFrom(std.testing.allocator, "{\"ids\": [1, 2]}");
    defer got.parsed.deinit();
    defer got.arena.deinit();
    try std.testing.expectEqualStrings("[1,2]", got.pairs[0].value);
}

test "a boolean argument becomes its JSON text" {
    var got = try pairsFrom(std.testing.allocator, "{\"force\": true}");
    defer got.parsed.deinit();
    defer got.arena.deinit();
    try std.testing.expectEqualStrings("true", got.pairs[0].value);
}

test "several arguments keep the order of the object" {
    var got = try pairsFrom(std.testing.allocator, "{\"a\": \"1\", \"b\": \"2\", \"c\": \"3\"}");
    defer got.parsed.deinit();
    defer got.arena.deinit();
    try std.testing.expectEqual(@as(usize, 3), got.pairs.len);
    try std.testing.expectEqualStrings("a", got.pairs[0].key);
    try std.testing.expectEqualStrings("c", got.pairs[2].key);
    try std.testing.expectEqualStrings("3", got.pairs[2].value);
}

test "an empty object gives no pairs" {
    var got = try pairsFrom(std.testing.allocator, "{}");
    defer got.parsed.deinit();
    defer got.arena.deinit();
    try std.testing.expectEqual(@as(usize, 0), got.pairs.len);
}

fn expectObject(want: []const u8, pairs: []const @import("augur-chat").Conversation.ToolCall.Argument) !void {
    const got = try arguments.toObject(std.testing.allocator, pairs);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings(want, got);
}

test "plain text becomes a quoted string" {
    try expectObject("{\"city\": \"Osaka\"}", &.{.{ .key = "city", .value = "Osaka" }});
}

test "a number passes through unquoted" {
    try expectObject("{\"count\": 3}", &.{.{ .key = "count", .value = "3" }});
}

test "an object passes through unchanged" {
    try expectObject(
        "{\"body\": {\"a\": 1}}",
        &.{.{ .key = "body", .value = "{\"a\": 1}" }},
    );
}

test "an array passes through unchanged" {
    try expectObject("{\"ids\": [1, 2]}", &.{.{ .key = "ids", .value = "[1, 2]" }});
}

test "a keyword passes through unquoted" {
    try expectObject("{\"force\": true}", &.{.{ .key = "force", .value = "true" }});
    try expectObject("{\"x\": null}", &.{.{ .key = "x", .value = "null" }});
}

test "text that only starts like JSON is quoted" {
    try expectObject(
        "{\"note\": \"{not json\"}",
        &.{.{ .key = "note", .value = "{not json" }},
    );
}

test "already quoted text stays a string, keeping its quotes" {
    try expectObject(
        "{\"note\": \"\\\"hi\\\"\"}",
        &.{.{ .key = "note", .value = "\"hi\"" }},
    );
}

test "a value needing escapes is escaped" {
    try expectObject(
        "{\"path\": \"a\\\\b\\nc\"}",
        &.{.{ .key = "path", .value = "a\\b\nc" }},
    );
}

test "two pairs are separated" {
    try expectObject(
        "{\"a\": \"one\", \"b\": 2}",
        &.{ .{ .key = "a", .value = "one" }, .{ .key = "b", .value = "2" } },
    );
}

test "a value that reads as a number is reported as one" {
    // The model writes every argument unquoted, so nothing in the text says whether `1` was
    // meant as a number or as the string "1". Both APIs get the number.
    try expectObject("{\"a\": 1}", &.{.{ .key = "a", .value = "1" }});
}

test "no pairs gives an empty object" {
    try expectObject("{}", &.{});
}

test "an empty value is a quoted empty string" {
    try expectObject("{\"a\": \"\"}", &.{.{ .key = "a", .value = "" }});
}

test "a key needing escapes is escaped" {
    try expectObject("{\"a\\\"b\": \"x\"}", &.{.{ .key = "a\"b", .value = "x" }});
}

test "a round trip through both directions keeps a string and an object" {
    var got = try pairsFrom(std.testing.allocator, "{\"city\": \"Osaka\", \"body\": {\"a\": 1}}");
    defer got.parsed.deinit();
    defer got.arena.deinit();

    const back = try arguments.toObject(std.testing.allocator, got.pairs);
    defer std.testing.allocator.free(back);
    try std.testing.expectEqualStrings("{\"city\": \"Osaka\", \"body\": {\"a\":1}}", back);
}
