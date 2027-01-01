const std = @import("std");
const chat = @import("augur-chat");
const openai = @import("openai.zig");

fn parse(body: []const u8) !openai.Request {
    return openai.parseRequest(std.testing.allocator, body);
}

test "a plain request becomes a conversation" {
    var request = try parse(
        \\{"model":"glm","messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();

    try std.testing.expectEqualStrings("glm", request.options.model);
    try std.testing.expect(!request.options.stream);
    try std.testing.expectEqual(@as(usize, 1), request.conversation.messages.len);
    try std.testing.expectEqual(chat.Role.user, request.conversation.messages[0].role);
    try std.testing.expectEqualStrings("hi", request.conversation.messages[0].content);
}

test "sampling options are read when present" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"stream":true,
        \\ "temperature":0.5,"top_p":0.9,"top_k":20,"max_tokens":64}
    );
    defer request.deinit();

    try std.testing.expect(request.options.stream);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), request.options.temperature.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), request.options.top_p.?, 1e-6);
    try std.testing.expectEqual(@as(usize, 20), request.options.top_k.?);
    try std.testing.expectEqual(@as(u32, 64), request.options.max_tokens.?);
}

test "absent options stay null so the server can default them" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();

    try std.testing.expect(request.options.temperature == null);
    try std.testing.expect(request.options.top_p == null);
    try std.testing.expect(request.options.max_tokens == null);
}

test "max_completion_tokens is accepted as well" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":32}
    );
    defer request.deinit();
    try std.testing.expectEqual(@as(u32, 32), request.options.max_tokens.?);
}

test "an integer temperature is accepted" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"temperature":1}
    );
    defer request.deinit();
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), request.options.temperature.?, 1e-6);
}

test "content given as parts is joined" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":[
        \\ {"type":"text","text":"one "},{"type":"text","text":"two"}]}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings("one two", request.conversation.messages[0].content);
}

test "a null content becomes empty" {
    var request = try parse(
        \\{"messages":[{"role":"assistant","content":null}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings("", request.conversation.messages[0].content);
}

test "the developer role is treated as system" {
    var request = try parse(
        \\{"messages":[{"role":"developer","content":"be terse"}]}
    );
    defer request.deinit();
    try std.testing.expectEqual(chat.Role.system, request.conversation.messages[0].role);
}

test "unknown fields are ignored rather than rejected" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi","name":"bob"}],
        \\ "frequency_penalty":0.2,"logit_bias":{},"user":"x","seed":1}
    );
    defer request.deinit();
    try std.testing.expectEqual(@as(usize, 1), request.conversation.messages.len);
}

test "a tool definition carries its schema through unchanged" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"tools":[
        \\ {"type":"function","function":{"name":"get_weather",
        \\  "description":"look it up","parameters":{"type":"object"}}}]}
    );
    defer request.deinit();

    try std.testing.expectEqual(@as(usize, 1), request.conversation.tools.len);
    const tool = request.conversation.tools[0];
    try std.testing.expectEqualStrings("get_weather", tool.name);
    try std.testing.expectEqualStrings("look it up", tool.description.?);
    try std.testing.expectEqualStrings("{\"type\":\"object\"}", tool.parameters.?);
}

test "a tool with no parameters leaves the schema absent" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"tools":[
        \\ {"type":"function","function":{"name":"ping"}}]}
    );
    defer request.deinit();
    try std.testing.expect(request.conversation.tools[0].parameters == null);
}

test "an assistant tool call with string arguments parses into pairs" {
    var request = try parse(
        \\{"messages":[{"role":"assistant","content":"","tool_calls":[
        \\ {"id":"c1","type":"function","function":{"name":"get_weather",
        \\  "arguments":"{\"city\": \"Osaka\", \"n\": 2}"}}]}]}
    );
    defer request.deinit();

    const call = request.conversation.messages[0].tool_calls[0];
    try std.testing.expectEqualStrings("c1", call.id);
    try std.testing.expectEqualStrings("get_weather", call.name);
    try std.testing.expectEqual(@as(usize, 2), call.arguments.len);
    try std.testing.expectEqualStrings("Osaka", call.argument("city").?);
    try std.testing.expectEqualStrings("2", call.argument("n").?);
}

test "arguments sent as an object instead of a string also parse" {
    var request = try parse(
        \\{"messages":[{"role":"assistant","tool_calls":[
        \\ {"id":"c1","function":{"name":"f","arguments":{"city":"Kyoto"}}}]}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings(
        "Kyoto",
        request.conversation.messages[0].tool_calls[0].argument("city").?,
    );
}

test "empty arguments give no pairs" {
    var request = try parse(
        \\{"messages":[{"role":"assistant","tool_calls":[
        \\ {"id":"c1","function":{"name":"f","arguments":""}}]}]}
    );
    defer request.deinit();
    try std.testing.expectEqual(
        @as(usize, 0),
        request.conversation.messages[0].tool_calls[0].arguments.len,
    );
}

test "a tool result keeps the id of the call it answers" {
    var request = try parse(
        \\{"messages":[{"role":"tool","tool_call_id":"c1","content":"18C"}]}
    );
    defer request.deinit();

    const message = request.conversation.messages[0];
    try std.testing.expectEqual(chat.Role.tool, message.role);
    try std.testing.expectEqualStrings("c1", message.tool_call_id.?);
    try std.testing.expectEqualStrings("18C", message.content);
}

test "reasoning on an assistant turn is read back" {
    var request = try parse(
        \\{"messages":[{"role":"assistant","content":"hi","reasoning_content":"thought"}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings("thought", request.conversation.messages[0].reasoning.?);
}

test "an effort level keeps its name and medium takes high" {
    const cases = [_]struct { sent: []const u8, want: chat.Effort }{
        .{ .sent = "low", .want = .low },
        .{ .sent = "medium", .want = .high },
        .{ .sent = "high", .want = .high },
        .{ .sent = "max", .want = .max },
    };
    for (cases) |case| {
        const body = try std.testing.allocator.print(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"reasoning_effort\":\"{s}\"}}",
            .{case.sent},
        );
        defer std.testing.allocator.free(body);

        var request = try parse(body);
        defer request.deinit();
        try std.testing.expectEqual(@as(?chat.Effort, case.want), request.conversation.effort);
    }
}

test "an unstated effort is left to the model" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();
    try std.testing.expectEqual(null, request.conversation.effort);
}

test "a body that is not JSON is rejected" {
    try std.testing.expectError(error.Invalid, parse("not json"));
}

test "a body with no messages is rejected" {
    try std.testing.expectError(error.Invalid, parse("{\"model\":\"x\"}"));
}

test "a message with an unknown role is rejected" {
    try std.testing.expectError(
        error.Invalid,
        parse("{\"messages\":[{\"role\":\"wizard\",\"content\":\"hi\"}]}"),
    );
}

test "a completion reports the content and the reason it stopped" {
    const body = try openai.completion(std.testing.allocator, "id1", "glm", 7, .{
        .reasoning = null,
        .content = "hello",
        .tool_calls = &.{},
    }, .stop, .{ .prompt_tokens = 3, .completion_tokens = 2, .total_tokens = 5 }, null);
    defer std.testing.allocator.free(body);

    try std.testing.expect(std.mem.indexOf(u8, body, "\"object\":\"chat.completion\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"content\":\"hello\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"stop\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"total_tokens\":5") != null);
    // Absent optional fields are left out rather than sent as null.
    try std.testing.expect(std.mem.indexOf(u8, body, "reasoning_content") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "tool_calls") == null);
}

test "a completion carrying calls reports them with JSON arguments" {
    var calls = [_]chat.ToolCall{.{
        .id = "call_0",
        .name = "get_weather",
        .arguments = &.{.{ .key = "city", .value = "Osaka" }},
    }};
    const body = try openai.completion(std.testing.allocator, "id1", "glm", 7, .{
        .reasoning = "thought",
        .content = "",
        .tool_calls = &calls,
    }, .tool_calls, .{ .prompt_tokens = 1, .completion_tokens = 1, .total_tokens = 2 }, null);
    defer std.testing.allocator.free(body);

    try std.testing.expect(std.mem.indexOf(u8, body, "\"reasoning_content\":\"thought\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"tool_calls\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"name\":\"get_weather\"") != null);
    // The arguments travel as a JSON string, so the braces arrive escaped.
    try std.testing.expect(
        std.mem.indexOf(u8, body, "\"arguments\":\"{\\\"city\\\": \\\"Osaka\\\"}\"") != null,
    );
    try std.testing.expect(std.mem.indexOf(u8, body, "\"content\":\"\"") != null);
}

test "the opening chunk announces the role" {
    const body = try openai.chunk(std.testing.allocator, "id1", "glm", 7, .role);
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"object\":\"chat.completion.chunk\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"role\":\"assistant\"") != null);
}

test "a content chunk carries only the delta text" {
    const body = try openai.chunk(std.testing.allocator, "id1", "glm", 7, .{ .content = "ab" });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"delta\":{\"content\":\"ab\"}") != null);
}

test "a reasoning chunk uses the reasoning field" {
    const body = try openai.chunk(std.testing.allocator, "id1", "glm", 7, .{ .reasoning = "hm" });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"reasoning_content\":\"hm\"") != null);
}

test "a finish chunk carries the reason and an empty delta" {
    const body = try openai.chunk(std.testing.allocator, "id1", "glm", 7, .{ .finish = .length });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"length\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"delta\":{}") != null);
}

test "a tool call chunk carries an index for the client to assemble on" {
    const body = try openai.chunk(std.testing.allocator, "id1", "glm", 7, .{
        .tool_calls = &.{.{ .id = "c0", .name = "f", .arguments = &.{} }},
    });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"index\":0") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"type\":\"function\"") != null);
}

test "the model list names the served model" {
    const body = try openai.models(std.testing.allocator, &.{"glm-5.3"}, 7);
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"object\":\"list\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"id\":\"glm-5.3\"") != null);
}

test "an error body carries a message and a type" {
    const body = try openai.errorBody(std.testing.allocator, "bad request", "invalid_request_error");
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"message\":\"bad request\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"type\":\"invalid_request_error\"") != null);
}

test "a completion carries timings with the llama.cpp field names when given" {
    const body = try openai.completion(std.testing.allocator, "id1", "m", 7, .{
        .reasoning = null,
        .content = "x",
        .tool_calls = &.{},
    }, .stop, .{ .prompt_tokens = 3, .completion_tokens = 128, .total_tokens = 131 }, .{
        .cache_n = 32,
        .prompt_n = 1,
        .prompt_ms = 2.5,
        .predicted_n = 128,
        .predicted_ms = 2581.5,
        .predicted_per_token_ms = 20.3,
        .predicted_per_second = 49.2,
    });
    defer std.testing.allocator.free(body);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"timings\":{\"cache_n\":32,\"prompt_n\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "\"predicted_per_second\":49.2") != null);
}

test "stream options turn the usage chunk on" {
    const gpa = std.testing.allocator;
    inline for (.{
        .{ "{\"messages\":[],\"stream_options\":{\"include_usage\":true}}", true },
        .{ "{\"messages\":[],\"stream_options\":{\"include_usage\":false}}", false },
        .{ "{\"messages\":[],\"stream_options\":null}", false },
        .{ "{\"messages\":[]}", false },
    }) |case| {
        var parsed = try openai.parseRequest(gpa, case[0]);
        defer parsed.deinit();
        try std.testing.expectEqual(case[1], parsed.options.include_usage);
    }
}

test "reasoning is on unless the request turns it off" {
    const on = [_][]const u8{
        \\{"messages":[{"role":"user","content":"hi"}]}
        ,
        \\{"messages":[{"role":"user","content":"hi"}],"enable_thinking":true,"reasoning_effort":"high"}
        ,
    };
    for (on) |body| {
        var request = try parse(body);
        defer request.deinit();
        try std.testing.expect(request.conversation.thinking);
        try std.testing.expect(request.options.thinking);
    }
    const off = [_][]const u8{
        \\{"messages":[{"role":"user","content":"hi"}],"enable_thinking":false}
        ,
        \\{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}
        ,
        \\{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"}
        ,
    };
    for (off) |body| {
        var request = try parse(body);
        defer request.deinit();
        try std.testing.expect(!request.conversation.thinking);
        try std.testing.expect(!request.options.thinking);
        try std.testing.expectEqual(null, request.conversation.effort);
    }
}
