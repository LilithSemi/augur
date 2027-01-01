//! Tool call arguments between the HTTP shape and the pair list, and JSON text in the layout
//! Python's `json.dumps` gives, which is what the Mistral format writes.

const std = @import("std");
const Conversation = @import("Conversation.zig");

pub const Error = error{OutOfMemory};

const Argument = Conversation.ToolCall.Argument;

/// Turns a parsed JSON arguments object into pairs. A string value keeps its text; anything
/// else is written back out as JSON.
pub fn fromObject(arena: std.mem.Allocator, object: std.json.ObjectMap) Error![]Argument {
    const out = try arena.alloc(Argument, object.count());
    var it = object.iterator();
    var i: usize = 0;
    while (it.next()) |entry| : (i += 1) {
        const value = entry.value_ptr.*;
        out[i] = .{
            .key = try arena.dupe(u8, entry.key_ptr.*),
            .value = switch (value) {
                .string => |text| try arena.dupe(u8, text),
                else => try std.json.Stringify.valueAlloc(arena, value, .{}),
            },
        };
    }
    return out;
}

/// Writes pairs back as one JSON object, which is how both APIs report a call.
///
/// A value that is already valid JSON for a container, a number or a keyword goes through
/// unchanged, because that is what the model meant by writing it that way. Everything else
/// becomes a JSON string, including text that merely begins with a quote: unwrapping that
/// would lose a level whenever the argument really is quoted prose.
pub fn toObject(gpa: std.mem.Allocator, pairs: []const Argument) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.append(gpa, '{');
    for (pairs, 0..) |pair, i| {
        if (i > 0) try out.appendSlice(gpa, ", ");
        try writeString(&out, gpa, pair.key);
        try out.appendSlice(gpa, ": ");
        if (isStructuredJson(gpa, pair.value)) {
            try out.appendSlice(gpa, pair.value);
        } else {
            try writeString(&out, gpa, pair.value);
        }
    }
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

/// Whether the text is JSON other than a string.
pub fn isStructuredJson(gpa: std.mem.Allocator, text: []const u8) bool {
    const trimmed = std.mem.trim(u8, text, " \t\r\n");
    if (trimmed.len == 0) return false;

    var parsed = std.json.parseFromSlice(std.json.Value, gpa, trimmed, .{}) catch return false;
    defer parsed.deinit();
    return switch (parsed.value) {
        .object, .array, .integer, .float, .number_string, .bool, .null => true,
        .string => false,
    };
}

fn writeString(out: *std.ArrayList(u8), gpa: std.mem.Allocator, text: []const u8) Error!void {
    const quoted = try std.json.Stringify.valueAlloc(gpa, text, .{});
    defer gpa.free(quoted);
    try out.appendSlice(gpa, quoted);
}

/// Writes JSON text again with `, ` between items and `: ` after a key, the layout of
/// Python's `json.dumps(value, ensure_ascii=False)`. Key order and number text stay as they
/// were. Text that is not JSON comes back as it is.
pub fn python(gpa: std.mem.Allocator, text: []const u8) Error![]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{ .parse_numbers = false }) catch
        return gpa.dupe(u8, text);
    defer parsed.deinit();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try writeValue(&out, gpa, parsed.value);
    return out.toOwnedSlice(gpa);
}

fn writeValue(out: *std.ArrayList(u8), gpa: std.mem.Allocator, value: std.json.Value) Error!void {
    switch (value) {
        .null => try out.appendSlice(gpa, "null"),
        .bool => |b| try out.appendSlice(gpa, if (b) "true" else "false"),
        .integer => |n| try out.print(gpa, "{d}", .{n}),
        .float => |n| try out.print(gpa, "{d}", .{n}),
        .number_string => |s| try out.appendSlice(gpa, s),
        .string => |s| try quote(out, gpa, s),
        .array => |items| {
            try out.append(gpa, '[');
            for (items.items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(gpa, ", ");
                try writeValue(out, gpa, item);
            }
            try out.append(gpa, ']');
        },
        .object => |object| {
            try out.append(gpa, '{');
            var it = object.iterator();
            var i: usize = 0;
            while (it.next()) |entry| : (i += 1) {
                if (i > 0) try out.appendSlice(gpa, ", ");
                try quote(out, gpa, entry.key_ptr.*);
                try out.appendSlice(gpa, ": ");
                try writeValue(out, gpa, entry.value_ptr.*);
            }
            try out.append(gpa, '}');
        },
    }
}

pub fn quote(out: *std.ArrayList(u8), gpa: std.mem.Allocator, text: []const u8) Error!void {
    try out.append(gpa, '"');
    for (text) |c| switch (c) {
        '"' => try out.appendSlice(gpa, "\\\""),
        '\\' => try out.appendSlice(gpa, "\\\\"),
        '\n' => try out.appendSlice(gpa, "\\n"),
        '\r' => try out.appendSlice(gpa, "\\r"),
        '\t' => try out.appendSlice(gpa, "\\t"),
        0x08 => try out.appendSlice(gpa, "\\b"),
        0x0c => try out.appendSlice(gpa, "\\f"),
        0...0x07, 0x0b, 0x0e...0x1f => try out.print(gpa, "\\u{x:0>4}", .{c}),
        else => try out.append(gpa, c),
    };
    try out.append(gpa, '"');
}

test "python layout puts a space after every comma and colon" {
    const got = try python(std.testing.allocator, "{\"a\":[1,2.50,\"x\"],\"b\":{\"c\":null}}");
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("{\"a\": [1, 2.50, \"x\"], \"b\": {\"c\": null}}", got);
}

test "python layout keeps non ASCII text and escapes control characters" {
    const got = try python(std.testing.allocator, "{\"k\":\"日本\\u0001\\n\"}");
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("{\"k\": \"日本\\u0001\\n\"}", got);
}

test "text that is not JSON comes back as it was" {
    const got = try python(std.testing.allocator, "not json");
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("not json", got);
}
