//! A conversation as the HTTP APIs describe it, before it becomes tokens.
//!
//! This is the shape both the OpenAI and the Anthropic request bodies decode into, so the
//! template and the tool parser only ever see one kind of input.

const std = @import("std");

pub const Role = enum {
    system,
    user,
    assistant,
    tool,
};

/// One call the model asked for. `arguments` holds the argument names and values in the order
/// the model produced them, because the template writes them back out in that order.
pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments: []const Argument = &.{},

    pub const Argument = struct {
        key: []const u8,
        value: []const u8,
    };

    pub fn argument(self: ToolCall, key: []const u8) ?[]const u8 {
        for (self.arguments) |pair| {
            if (std.mem.eql(u8, pair.key, key)) return pair.value;
        }
        return null;
    }
};

/// An assistant turn carries its reasoning separately, because the template puts it inside
/// `<think>` and the APIs report it in their own field. A tool result carries the id of the
/// call it answers.
pub const Message = struct {
    role: Role,
    content: []const u8 = "",
    reasoning: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
    tool_call_id: ?[]const u8 = null,
};

/// `parameters` is a JSON schema, carried as the raw text the caller sent. The template writes
/// it through unchanged, so parsing and reserialising it would only risk changing it.
pub const Tool = struct {
    name: []const u8,
    description: ?[]const u8 = null,
    parameters: ?[]const u8 = null,
};

/// How hard to tell the model to think. The template takes these three words only and
/// capitalises whichever it is given.
pub const Effort = enum {
    low,
    high,
    max,

    pub fn label(self: Effort) []const u8 {
        return switch (self) {
            .low => "Low",
            .high => "High",
            .max => "Max",
        };
    }
};

messages: []const Message,
tools: []const Tool = &.{},
/// Null takes the default of the model.
effort: ?Effort = null,
/// Whether the model reasons before it answers. Off ends the prompt in an empty think block.
/// Only templates that have a switch for it read this.
thinking: bool = true,

const Conversation = @This();

/// Whether the model should be left inside an open `<think>` block, which is what the
/// template's own generation prompt does.
pub fn lastRole(self: Conversation) ?Role {
    if (self.messages.len == 0) return null;
    return self.messages[self.messages.len - 1].role;
}

test "an argument is found by name" {
    const call: ToolCall = .{
        .name = "get_weather",
        .arguments = &.{ .{ .key = "city", .value = "Osaka" }, .{ .key = "unit", .value = "C" } },
    };
    try std.testing.expectEqualStrings("Osaka", call.argument("city").?);
    try std.testing.expectEqualStrings("C", call.argument("unit").?);
    try std.testing.expect(call.argument("missing") == null);
}

test "effort labels match the template's capitalisation" {
    try std.testing.expectEqualStrings("Low", Effort.low.label());
    try std.testing.expectEqualStrings("High", Effort.high.label());
    try std.testing.expectEqualStrings("Max", Effort.max.label());
}

test "lastRole reports the turn the prompt ends on" {
    const empty: Conversation = .{ .messages = &.{} };
    try std.testing.expect(empty.lastRole() == null);

    const one: Conversation = .{ .messages = &.{.{ .role = .user, .content = "hi" }} };
    try std.testing.expectEqual(Role.user, one.lastRole().?);
}
