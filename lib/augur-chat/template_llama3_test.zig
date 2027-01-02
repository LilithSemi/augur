const std = @import("std");
const Conversation = @import("Conversation.zig");
const template = @import("template_llama3.zig");

const testing = std.testing;

const Case = struct { conversation: Conversation, text: []const u8 };

// Rendered by jinja2 from the `chat_template` of tokenizer_config.json of Llama 3.1 8B Instruct.
const cases = [_]Case{
    .{
        .conversation = .{ .messages = &.{.{ .role = .user, .content = "What is 2+2?" }} },
        .text = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWhat is 2+2?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    .{
        .conversation = .{ .messages = &.{
            .{ .role = .system, .content = "  You are terse.\n" },
            .{ .role = .user, .content = " Hi " },
        } },
        .text = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nYou are terse.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    .{
        .conversation = .{ .messages = &.{
            .{ .role = .system, .content = "Be kind." },
            .{ .role = .user, .content = "Hi" },
            .{ .role = .assistant, .content = "Hello!  " },
            .{ .role = .user, .content = "Bye" },
        } },
        .text = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\nBe kind.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    },
};

test "the llama 3 template renders what jinja2 renders" {
    for (cases) |case| {
        const got = try template.render(testing.allocator, case.conversation, true);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(case.text, got);
    }
}

test "without the generation prompt the text ends after the last turn" {
    const got = try template.render(testing.allocator, cases[0].conversation, false);
    defer testing.allocator.free(got);
    try testing.expect(std.mem.endsWith(u8, got, "What is 2+2?<|eot_id|>"));
}

test "tools and tool results are refused" {
    const tools: []const Conversation.Tool = &.{.{ .name = "f" }};
    try testing.expectError(error.Unsupported, template.render(testing.allocator, .{ .messages = cases[0].conversation.messages, .tools = tools }, true));
    try testing.expectError(error.Unsupported, template.render(testing.allocator, .{ .messages = &.{.{ .role = .tool, .content = "x" }} }, true));
}
