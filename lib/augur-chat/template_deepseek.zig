//! Renders a conversation the way `encoding/encoding.py` of DeepSeek V4.1 does, in its thinking
//! mode. The text still holds the names of the control tokens.

const std = @import("std");
const Conversation = @import("Conversation.zig");
const arguments = @import("arguments.zig");

const Message = Conversation.Message;
const Writer = std.ArrayList(u8);

pub const Error = std.mem.Allocator.Error;

pub const start = "<｜begin▁of▁sentence｜>";
const end = "<｜end▁of▁sentence｜>";
const system = "<｜System｜>";

/// Messages that share one header. Tool results and user text next to each other are one turn of
/// the user.
const Turn = struct {
    role: enum { system, user, assistant },
    messages: []const Message,

    /// Tool results alone do not begin a new request.
    fn asks(self: Turn) bool {
        for (self.messages) |m| if (m.role == .user) return true;
        return false;
    }
};

pub fn render(gpa: std.mem.Allocator, conversation: Conversation, generation_prompt: bool) Error![]u8 {
    var turns: std.ArrayList(Turn) = .empty;
    defer turns.deinit(gpa);
    try group(gpa, conversation.messages, &turns);

    const tools = conversation.tools;
    // The tools need a system turn to stand in.
    const opened = turns.items.len > 0 and turns.items[0].role == .system;
    var latest: ?usize = null;
    for (turns.items, 0..) |turn, i| {
        const asks = if (turn.role == .system) i > 0 or (!opened and tools.len > 0) else turn.asks();
        if (asks) latest = i;
    }

    var out: Writer = .empty;
    errdefer out.deinit(gpa);
    const budget: u32 = switch (conversation.effort orelse .high) {
        .low => 50,
        .high => 75,
        .max => 100,
    };
    try out.print(gpa, start ++ system ++ "Reasoning Effort: {d} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", .{budget});
    if (opened) try out.appendSlice(gpa, turns.items[0].messages[0].content);
    if (tools.len > 0) try writeTools(&out, gpa, tools);

    // Earlier reasoning is left out, unless there are tools.
    const drops = tools.len == 0;
    var calls: []const Conversation.ToolCall = &.{};
    for (turns.items, 0..) |turn, i| {
        if (i == 0 and opened) continue;
        const current = !drops or latest == null or i >= latest.?;
        switch (turn.role) {
            .system => {
                try out.appendSlice(gpa, system);
                try out.appendSlice(gpa, turn.messages[0].content);
            },
            .user => try writeUser(&out, gpa, turn.messages, calls),
            .assistant => {
                const message = turn.messages[0];
                if (current) {
                    try out.appendSlice(gpa, message.reasoning orelse "");
                    try out.appendSlice(gpa, "</think>");
                }
                try out.appendSlice(gpa, message.content);
                if (message.tool_calls.len > 0) {
                    calls = message.tool_calls;
                    try writeCalls(&out, gpa, calls);
                }
                try out.appendSlice(gpa, end);
                continue;
            },
        }
        const last = i + 1 == turns.items.len;
        if (if (last) !generation_prompt else turns.items[i + 1].role != .assistant) continue;
        try out.appendSlice(gpa, "<｜Assistant｜>");
        try out.appendSlice(gpa, if (current) "<think>" else "</think>");
    }
    return out.toOwnedSlice(gpa);
}

fn group(gpa: std.mem.Allocator, messages: []const Message, turns: *std.ArrayList(Turn)) Error!void {
    var i: usize = 0;
    while (i < messages.len) {
        const from = i;
        i += 1;
        const role = messages[from].role;
        if (role == .user or role == .tool) {
            while (i < messages.len and (messages[i].role == .user or messages[i].role == .tool)) i += 1;
        }
        try turns.append(gpa, .{
            .role = switch (role) {
                .system => .system,
                .user, .tool => .user,
                .assistant => .assistant,
            },
            .messages = messages[from..i],
        });
    }
}

/// Writes the results in the order of `calls`, whatever order they came in.
fn writeUser(out: *Writer, gpa: std.mem.Allocator, messages: []const Message, calls: []const Conversation.ToolCall) Error!void {
    var results: std.ArrayList(*const Message) = .empty;
    defer results.deinit(gpa);
    for (messages) |*m| if (m.role == .tool) try results.append(gpa, m);
    std.mem.sort(*const Message, results.items, calls, earlier);

    try out.appendSlice(gpa, "<｜User｜>");
    var next: usize = 0;
    for (messages, 0..) |m, i| {
        if (i > 0) try out.appendSlice(gpa, "\n\n");
        if (m.role == .user) {
            try out.appendSlice(gpa, m.content);
            continue;
        }
        try out.appendSlice(gpa, "<tool_result>");
        try out.appendSlice(gpa, results.items[next].content);
        try out.appendSlice(gpa, "</tool_result>");
        next += 1;
    }
}

fn earlier(calls: []const Conversation.ToolCall, a: *const Message, b: *const Message) bool {
    return placeOf(calls, a) < placeOf(calls, b);
}

fn placeOf(calls: []const Conversation.ToolCall, result: *const Message) usize {
    const id = result.tool_call_id orelse return 0;
    for (calls, 0..) |call, i| if (call.id.len > 0 and std.mem.eql(u8, call.id, id)) return i;
    return 0;
}

fn writeCalls(out: *Writer, gpa: std.mem.Allocator, calls: []const Conversation.ToolCall) Error!void {
    try out.appendSlice(gpa, "\n\n<｜DSML｜ calls>\n");
    for (calls) |call| {
        try out.print(gpa, "<｜DSML｜ invoke name=\"{s}\">\n", .{call.name});
        for (call.arguments, 0..) |pair, i| {
            if (i > 0) try out.append(gpa, '\n');
            const text = !arguments.isStructuredJson(gpa, pair.value);
            try out.print(gpa, "<｜DSML｜ parameter name=\"{s}\" string=\"{}\">", .{ pair.key, text });
            if (text) try out.appendSlice(gpa, pair.value) else {
                const spaced = try arguments.python(gpa, pair.value);
                defer gpa.free(spaced);
                try out.appendSlice(gpa, spaced);
            }
            try out.appendSlice(gpa, "</｜DSML｜ parameter>");
        }
        try out.appendSlice(gpa, "\n</｜DSML｜ invoke>\n");
    }
    try out.appendSlice(gpa, "</｜DSML｜ calls>");
}

fn writeTools(out: *Writer, gpa: std.mem.Allocator, tools: []const Conversation.Tool) Error!void {
    try out.appendSlice(gpa, "\n\n" ++ tools_head);
    for (tools) |tool| {
        try out.appendSlice(gpa, "{\"name\": ");
        try arguments.quote(out, gpa, tool.name);
        if (tool.description) |description| {
            try out.appendSlice(gpa, ", \"description\": ");
            try arguments.quote(out, gpa, description);
        }
        if (tool.parameters) |parameters| {
            try out.appendSlice(gpa, ", \"parameters\": ");
            const spaced = try arguments.python(gpa, parameters);
            defer gpa.free(spaced);
            try out.appendSlice(gpa, spaced);
        }
        try out.appendSlice(gpa, "}\n");
    }
    try out.appendSlice(gpa, "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
}

const tools_head =
    \\## Tools
    \\
    \\You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:
    \\
    \\<｜DSML｜ calls>
    \\<｜DSML｜ invoke name="$TOOL_NAME">
    \\<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
    \\...
    \\</｜DSML｜ invoke>
    \\<｜DSML｜ invoke name="$TOOL_NAME2">
    \\...
    \\</｜DSML｜ invoke>
    \\</｜DSML｜ calls>
    \\
    \\String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.
    \\
    \\If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.
    \\
    \\Otherwise, output directly after </think> with tool calls or final response.
    \\
    \\### Available Tool Schemas
    \\
    \\
;

const testing = std.testing;

const effort_line = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

fn expectRender(want: []const u8, conversation: Conversation, generation_prompt: bool) !void {
    const got = try render(testing.allocator, conversation, generation_prompt);
    defer testing.allocator.free(got);
    try testing.expectEqualStrings(want, got);
}

const weather: Conversation.Tool = .{
    .name = "get_weather",
    .description = "Get the weather",
    .parameters = "{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"}},\"required\":[\"location\"]}",
};

test "earlier reasoning is dropped and the last request opens the thinking" {
    try expectRender(
        "<｜begin▁of▁sentence｜><｜System｜>" ++ effort_line ++ "Be brief.<｜User｜>Hello<｜Assistant｜></think>Hi!<｜end▁of▁sentence｜><｜User｜>And now?\n\nPlease.<｜Assistant｜><think>",
        .{ .messages = &.{
            .{ .role = .system, .content = "Be brief." },
            .{ .role = .user, .content = "Hello" },
            .{ .role = .assistant, .reasoning = "A greeting.", .content = "Hi!" },
            .{ .role = .user, .content = "And now?" },
            .{ .role = .user, .content = "Please." },
        } },
        true,
    );
    try expectRender(
        "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\n<｜User｜>Hi<｜Assistant｜><think>Well.</think>Hello<｜end▁of▁sentence｜>",
        .{ .effort = .max, .messages = &.{
            .{ .role = .user, .content = "Hi" },
            .{ .role = .assistant, .reasoning = "Well.", .content = "Hello" },
        } },
        true,
    );
}

test "tool results follow the order of the calls and tools keep all reasoning" {
    const got = try render(testing.allocator, .{ .tools = &.{weather}, .messages = &.{
        .{ .role = .user, .content = "Weather in Osaka?" },
        .{ .role = .assistant, .reasoning = "Two calls.", .tool_calls = &.{
            .{ .id = "a", .name = "get_weather", .arguments = &.{ .{ .key = "location", .value = "Osaka" }, .{ .key = "days", .value = "[1,2]" } } },
            .{ .id = "b", .name = "get_weather" },
        } },
        .{ .role = .tool, .tool_call_id = "b", .content = "rain" },
        .{ .role = .tool, .tool_call_id = "a", .content = "sun" },
        .{ .role = .assistant, .reasoning = "Done.", .content = "Sun." },
        .{ .role = .system, .content = "Be kind." },
    } }, true);
    defer testing.allocator.free(got);
    try testing.expectStringStartsWith(got, "<｜begin▁of▁sentence｜><｜System｜>" ++ effort_line ++ "\n\n## Tools\n\nYou have access");
    const tail =
        "### Available Tool Schemas\n\n{\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"location\": {\"type\": \"string\"}}, \"required\": [\"location\"]}}\n" ++
        "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n" ++
        "<｜User｜>Weather in Osaka?<｜Assistant｜><think>Two calls.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n" ++
        "<｜DSML｜ parameter name=\"location\" string=\"true\">Osaka</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">[1, 2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"get_weather\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>" ++
        "<｜User｜><tool_result>sun</tool_result>\n\n<tool_result>rain</tool_result><｜Assistant｜><think>Done.</think>Sun.<｜end▁of▁sentence｜>" ++
        "<｜System｜>Be kind.<｜Assistant｜><think>";
    try testing.expectStringEndsWith(got, tail);
}
