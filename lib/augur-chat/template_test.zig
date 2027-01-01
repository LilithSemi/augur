const std = @import("std");
const Conversation = @import("Conversation.zig");
const template = @import("template.zig");

const Message = Conversation.Message;
const Tool = Conversation.Tool;
const ToolCall = Conversation.ToolCall;

const weather: Tool = .{
    .name = "get_weather",
    .description = "Look up the weather for a city",
    .parameters =
    \\{"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    ,
};

const search: Tool = .{
    .name = "search",
    .description = "Search the web",
    .parameters =
    \\{"type": "object", "properties": {"q": {"type": "string"}}}
    ,
};

/// Compares against the real template's own output. Each fixture was produced by rendering
/// `tokenizer.chat_template` out of the checkpoint with jinja2, so a difference here means the
/// renderer disagrees with the model, not with my reading of it.
fn expectFixture(comptime name: []const u8, conversation: Conversation) !void {
    const want = @embedFile("testdata/tmpl_" ++ name ++ ".txt");
    const got = try template.render(std.testing.allocator, conversation, true);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings(want, got);
}

test "one user turn" {
    try expectFixture("one_user", .{
        .messages = &.{.{ .role = .user, .content = "What is 2+2?" }},
    });
}

test "a system message becomes a second system block" {
    try expectFixture("system_user", .{
        .messages = &.{
            .{ .role = .system, .content = "You are terse." },
            .{ .role = .user, .content = "What is 2+2?" },
        },
    });
}

test "an assistant turn carries its reasoning inside think" {
    try expectFixture("multi_turn", .{
        .messages = &.{
            .{ .role = .user, .content = "Hello" },
            .{ .role = .assistant, .reasoning = "Short greeting.", .content = "Hi there." },
            .{ .role = .user, .content = "And now?" },
        },
    });
}

test "an assistant turn with no reasoning still gets an empty think block" {
    try expectFixture("assistant_no_think", .{
        .messages = &.{
            .{ .role = .user, .content = "Hello" },
            .{ .role = .assistant, .content = "Hi there." },
            .{ .role = .user, .content = "And now?" },
        },
    });
}

test "the effort word reaches the system block" {
    try expectFixture("effort_low", .{
        .messages = &.{.{ .role = .user, .content = "What is 2+2?" }},
        .effort = .low,
    });
}

test "one tool renders the whole tools block" {
    try expectFixture("tools", .{
        .messages = &.{.{ .role = .user, .content = "Weather in Osaka?" }},
        .tools = &.{weather},
    });
}

test "two tools repeat the separator correctly" {
    try expectFixture("two_tools", .{
        .messages = &.{.{ .role = .user, .content = "Hi" }},
        .tools = &.{ weather, search },
    });
}

test "a tool call and its result round trip" {
    try expectFixture("tool_roundtrip", .{
        .messages = &.{
            .{ .role = .user, .content = "Weather in Osaka?" },
            .{
                .role = .assistant,
                .content = "",
                .tool_calls = &.{.{
                    .id = "call_1",
                    .name = "get_weather",
                    .arguments = &.{.{ .key = "city", .value = "Osaka" }},
                }},
            },
            .{ .role = .tool, .tool_call_id = "call_1", .content = "18C and raining" },
            .{ .role = .user, .content = "Thanks" },
        },
        .tools = &.{weather},
    });
}

test "two calls and two results share one observation marker" {
    try expectFixture("two_calls", .{
        .messages = &.{
            .{ .role = .user, .content = "Weather in Osaka and Kyoto?" },
            .{
                .role = .assistant,
                .content = "Checking both.",
                .tool_calls = &.{
                    .{
                        .id = "a",
                        .name = "get_weather",
                        .arguments = &.{
                            .{ .key = "city", .value = "Osaka" },
                            .{ .key = "unit", .value = "C" },
                        },
                    },
                    .{
                        .id = "b",
                        .name = "get_weather",
                        .arguments = &.{.{ .key = "city", .value = "Kyoto" }},
                    },
                },
            },
            .{ .role = .tool, .tool_call_id = "a", .content = "18C" },
            .{ .role = .tool, .tool_call_id = "b", .content = "20C" },
        },
        .tools = &.{weather},
    });
}

test "without a generation prompt the turn is left closed" {
    const got = try template.render(
        std.testing.allocator,
        .{ .messages = &.{.{ .role = .user, .content = "hi" }} },
        false,
    );
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi", got);
}

test "a tool name and description are escaped as JSON strings" {
    const got = try template.render(std.testing.allocator, .{
        .messages = &.{.{ .role = .user, .content = "hi" }},
        .tools = &.{.{ .name = "we\"ird", .description = "a\nb\tc\\d" }},
    }, false);
    defer std.testing.allocator.free(got);
    try std.testing.expect(std.mem.indexOf(u8, got, "{\"name\": \"we\\\"ird\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, got, "\"description\": \"a\\nb\\tc\\\\d\"") != null);
}

test "a control character becomes a unicode escape" {
    const got = try template.render(std.testing.allocator, .{
        .messages = &.{.{ .role = .user, .content = "hi" }},
        .tools = &.{.{ .name = "a\x01b" }},
    }, false);
    defer std.testing.allocator.free(got);
    try std.testing.expect(std.mem.indexOf(u8, got, "\"a\\u0001b\"") != null);
}

test "a tool with no description or schema writes only its name" {
    const got = try template.render(std.testing.allocator, .{
        .messages = &.{.{ .role = .user, .content = "hi" }},
        .tools = &.{.{ .name = "ping" }},
    }, false);
    defer std.testing.allocator.free(got);
    try std.testing.expect(std.mem.indexOf(u8, got, "{\"name\": \"ping\"}") != null);
}

test "assistant content is trimmed the way the template strips it" {
    const got = try template.render(std.testing.allocator, .{
        .messages = &.{
            .{ .role = .user, .content = "hi" },
            .{ .role = .assistant, .content = "  spaced  " },
        },
    }, false);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings(
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi<|assistant|><think></think>spaced",
        got,
    );
}

test "an empty conversation still carries the prefix and the effort block" {
    const got = try template.render(std.testing.allocator, .{ .messages = &.{} }, true);
    defer std.testing.allocator.free(got);
    try std.testing.expectEqualStrings(
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|assistant|><think>",
        got,
    );
}
