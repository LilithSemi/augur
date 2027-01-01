const std = @import("std");
const chat = @import("augur-chat");
const anthropic = @import("anthropic.zig");

fn parse(body: []const u8) !anthropic.Request {
    return anthropic.parseRequest(std.testing.allocator, body);
}

fn has(body: []const u8, needle: []const u8) !void {
    if (std.mem.indexOf(u8, body, needle) == null) {
        std.debug.print("missing {s}\nin {s}\n", .{ needle, body });
        return error.TestExpectedEqual;
    }
}

test "a plain request becomes a conversation" {
    var request = try parse(
        \\{"model":"glm","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();

    try std.testing.expectEqualStrings("glm", request.options.model);
    try std.testing.expectEqual(@as(u32, 64), request.options.max_tokens.?);
    try std.testing.expectEqual(@as(usize, 1), request.conversation.messages.len);
    try std.testing.expectEqualStrings("hi", request.conversation.messages[0].content);
}

test "the top level system prompt becomes a leading system message" {
    var request = try parse(
        \\{"system":"be terse","messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();

    try std.testing.expectEqual(@as(usize, 2), request.conversation.messages.len);
    try std.testing.expectEqual(chat.Role.system, request.conversation.messages[0].role);
    try std.testing.expectEqualStrings("be terse", request.conversation.messages[0].content);
    try std.testing.expectEqual(chat.Role.user, request.conversation.messages[1].role);
}

test "a system prompt given as blocks is joined" {
    var request = try parse(
        \\{"system":[{"type":"text","text":"a "},{"type":"text","text":"b"}],
        \\ "messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings("a b", request.conversation.messages[0].content);
}

test "an empty system prompt adds no message" {
    var request = try parse(
        \\{"system":"","messages":[{"role":"user","content":"hi"}]}
    );
    defer request.deinit();
    try std.testing.expectEqual(@as(usize, 1), request.conversation.messages.len);
}

test "user text blocks are joined" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":[
        \\ {"type":"text","text":"one "},{"type":"text","text":"two"}]}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings("one two", request.conversation.messages[0].content);
}

test "an assistant turn splits thinking, text and tool use" {
    var request = try parse(
        \\{"messages":[{"role":"assistant","content":[
        \\ {"type":"thinking","thinking":"hmm"},
        \\ {"type":"text","text":"checking"},
        \\ {"type":"tool_use","id":"t1","name":"get_weather","input":{"city":"Osaka"}}]}]}
    );
    defer request.deinit();

    const message = request.conversation.messages[0];
    try std.testing.expectEqual(chat.Role.assistant, message.role);
    try std.testing.expectEqualStrings("hmm", message.reasoning.?);
    try std.testing.expectEqualStrings("checking", message.content);
    try std.testing.expectEqual(@as(usize, 1), message.tool_calls.len);
    try std.testing.expectEqualStrings("t1", message.tool_calls[0].id);
    try std.testing.expectEqualStrings("Osaka", message.tool_calls[0].argument("city").?);
}

test "a tool result block becomes a tool message carrying the call id" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":[
        \\ {"type":"tool_result","tool_use_id":"t1","content":"18C"}]}]}
    );
    defer request.deinit();

    try std.testing.expectEqual(@as(usize, 1), request.conversation.messages.len);
    const message = request.conversation.messages[0];
    try std.testing.expectEqual(chat.Role.tool, message.role);
    try std.testing.expectEqualStrings("t1", message.tool_call_id.?);
    try std.testing.expectEqualStrings("18C", message.content);
}

test "a tool result whose content is blocks is joined" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":[
        \\ {"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"18C"}]}]}]}
    );
    defer request.deinit();
    try std.testing.expectEqualStrings("18C", request.conversation.messages[0].content);
}

test "two tool results in one turn become two tool messages in order" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":[
        \\ {"type":"tool_result","tool_use_id":"a","content":"18C"},
        \\ {"type":"tool_result","tool_use_id":"b","content":"20C"}]}]}
    );
    defer request.deinit();

    try std.testing.expectEqual(@as(usize, 2), request.conversation.messages.len);
    try std.testing.expectEqualStrings("a", request.conversation.messages[0].tool_call_id.?);
    try std.testing.expectEqualStrings("20C", request.conversation.messages[1].content);
}

test "tool results come before the text of the same turn" {
    // The template closes an observation block before the next user turn opens, so the
    // results have to be emitted first even though the API sent them in one message.
    var request = try parse(
        \\{"messages":[{"role":"user","content":[
        \\ {"type":"tool_result","tool_use_id":"a","content":"18C"},
        \\ {"type":"text","text":"and now?"}]}]}
    );
    defer request.deinit();

    try std.testing.expectEqual(@as(usize, 2), request.conversation.messages.len);
    try std.testing.expectEqual(chat.Role.tool, request.conversation.messages[0].role);
    try std.testing.expectEqual(chat.Role.user, request.conversation.messages[1].role);
    try std.testing.expectEqualStrings("and now?", request.conversation.messages[1].content);
}

test "a whole tool round trip renders the prompt the template expects" {
    var request = try parse(
        \\{"messages":[
        \\ {"role":"user","content":"Weather in Osaka?"},
        \\ {"role":"assistant","content":[
        \\  {"type":"tool_use","id":"t1","name":"get_weather","input":{"city":"Osaka"}}]},
        \\ {"role":"user","content":[
        \\  {"type":"tool_result","tool_use_id":"t1","content":"18C and raining"}]}],
        \\ "tools":[{"name":"get_weather","description":"Look up the weather for a city",
        \\  "input_schema":{"type":"object"}}]}
    );
    defer request.deinit();

    const prompt = try chat.template.render(std.testing.allocator, request.conversation, true);
    defer std.testing.allocator.free(prompt);

    try has(prompt, "<|user|>Weather in Osaka?");
    try has(prompt, "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Osaka</arg_value></tool_call>");
    try has(prompt, "<|observation|><tool_response>18C and raining</tool_response>");
    try std.testing.expect(std.mem.endsWith(u8, prompt, "<|assistant|><think>"));
}

test "a tool definition carries its input schema through" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],
        \\ "tools":[{"name":"ping","description":"check","input_schema":{"type":"object"}}]}
    );
    defer request.deinit();

    const tool = request.conversation.tools[0];
    try std.testing.expectEqualStrings("ping", tool.name);
    try std.testing.expectEqualStrings("check", tool.description.?);
    try std.testing.expectEqualStrings("{\"type\":\"object\"}", tool.parameters.?);
}

test "sampling options are read when present" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"stream":true,
        \\ "temperature":0.5,"top_p":0.9,"top_k":20}
    );
    defer request.deinit();

    try std.testing.expect(request.options.stream);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), request.options.temperature.?, 1e-6);
    try std.testing.expectEqual(@as(usize, 20), request.options.top_k.?);
}

test "disabled thinking asks for the lowest effort the template offers" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}}
    );
    defer request.deinit();
    try std.testing.expectEqual(chat.Effort.low, request.conversation.effort);
}

test "enabled thinking leaves the effort to the model" {
    var request = try parse(
        \\{"messages":[{"role":"user","content":"hi"}],
        \\ "thinking":{"type":"enabled","budget_tokens":1024}}
    );
    defer request.deinit();
    try std.testing.expectEqual(null, request.conversation.effort);
}

test "a body that is not JSON is rejected" {
    try std.testing.expectError(error.Invalid, parse("nope"));
}

test "a body with no messages is rejected" {
    try std.testing.expectError(error.Invalid, parse("{\"model\":\"x\"}"));
}

test "a message with the tool role is rejected, since results are blocks" {
    try std.testing.expectError(
        error.Invalid,
        parse("{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}"),
    );
}

test "a message with no content is rejected" {
    try std.testing.expectError(
        error.Invalid,
        parse("{\"messages\":[{\"role\":\"user\"}]}"),
    );
}

test "a message reports thinking, text and calls as separate blocks" {
    var calls = [_]chat.ToolCall{.{
        .id = "t1",
        .name = "get_weather",
        .arguments = &.{.{ .key = "city", .value = "Osaka" }},
    }};
    const body = try anthropic.message(std.testing.allocator, "msg1", "glm", .{
        .reasoning = "hmm",
        .content = "here",
        .tool_calls = &calls,
    }, .tool_use, .{ .input_tokens = 3, .output_tokens = 4 });
    defer std.testing.allocator.free(body);

    try has(body, "\"type\":\"message\"");
    try has(body, "\"role\":\"assistant\"");
    try has(body, "{\"type\":\"thinking\",\"thinking\":\"hmm\"}");
    try has(body, "{\"type\":\"text\",\"text\":\"here\"}");
    try has(body, "\"type\":\"tool_use\",\"id\":\"t1\",\"name\":\"get_weather\"");
    // The input is a real object here, not a JSON string as OpenAI sends it.
    try has(body, "\"input\":{\"city\": \"Osaka\"}");
    try has(body, "\"stop_reason\":\"tool_use\"");
    try has(body, "\"input_tokens\":3");
}

test "a message with only text has one block" {
    const body = try anthropic.message(std.testing.allocator, "msg1", "glm", .{
        .reasoning = null,
        .content = "hello",
        .tool_calls = &.{},
    }, .end_turn, .{ .input_tokens = 1, .output_tokens = 1 });
    defer std.testing.allocator.free(body);

    try has(body, "\"content\":[{\"type\":\"text\",\"text\":\"hello\"}]");
    try has(body, "\"stop_reason\":\"end_turn\"");
}

test "a message with nothing to say has no blocks" {
    const body = try anthropic.message(std.testing.allocator, "msg1", "glm", .{
        .reasoning = null,
        .content = "",
        .tool_calls = &.{},
    }, .max_tokens, .{ .input_tokens = 1, .output_tokens = 0 });
    defer std.testing.allocator.free(body);

    try has(body, "\"content\":[]");
    try has(body, "\"stop_reason\":\"max_tokens\"");
}

test "message_start announces the message and the input count" {
    const body = try anthropic.messageStart(std.testing.allocator, "msg1", "glm", .init(12, 5, 0));
    defer std.testing.allocator.free(body);

    try has(body, "\"type\":\"message_start\"");
    try has(body, "\"input_tokens\":7");
    try has(body, "\"cache_read_input_tokens\":5");
    try has(body, "\"output_tokens\":0");
    try has(body, "\"content\":[]");
}

test "a text block opens empty" {
    const body = try anthropic.blockStart(std.testing.allocator, 0, .text, null);
    defer std.testing.allocator.free(body);
    try has(body, "\"type\":\"content_block_start\"");
    try has(body, "\"content_block\":{\"type\":\"text\",\"text\":\"\"}");
}

test "a thinking block opens empty" {
    const body = try anthropic.blockStart(std.testing.allocator, 0, .thinking, null);
    defer std.testing.allocator.free(body);
    try has(body, "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}");
}

test "a tool use block opens with its id and an empty input object" {
    const body = try anthropic.blockStart(std.testing.allocator, 2, .tool_use, .{
        .id = "t1",
        .name = "f",
        .arguments = &.{},
    });
    defer std.testing.allocator.free(body);

    try has(body, "\"index\":2");
    try has(body, "\"id\":\"t1\"");
    try has(body, "\"input\":{}");
}

test "a tool use block with no call is an error" {
    try std.testing.expectError(
        error.Invalid,
        anthropic.blockStart(std.testing.allocator, 0, .tool_use, null),
    );
}

test "each block kind uses its own delta type" {
    const cases = [_]struct { kind: anthropic.Block, needle: []const u8 }{
        .{ .kind = .text, .needle = "\"type\":\"text_delta\",\"text\":\"ab\"" },
        .{ .kind = .thinking, .needle = "\"type\":\"thinking_delta\",\"thinking\":\"ab\"" },
        .{ .kind = .tool_use, .needle = "\"type\":\"input_json_delta\",\"partial_json\":\"ab\"" },
    };
    for (cases) |case| {
        const body = try anthropic.blockDelta(std.testing.allocator, 1, case.kind, "ab");
        defer std.testing.allocator.free(body);
        try has(body, "\"index\":1");
        try has(body, case.needle);
    }
}

test "a block stop names its index" {
    const body = try anthropic.blockStop(std.testing.allocator, 3);
    defer std.testing.allocator.free(body);
    try has(body, "\"type\":\"content_block_stop\"");
    try has(body, "\"index\":3");
}

test "the message delta carries the stop reason and the output count" {
    const body = try anthropic.messageDelta(std.testing.allocator, .end_turn, 9);
    defer std.testing.allocator.free(body);
    try has(body, "\"type\":\"message_delta\"");
    try has(body, "\"stop_reason\":\"end_turn\"");
    try has(body, "\"output_tokens\":9");
}

test "the message stop event is bare" {
    const body = try anthropic.messageStop(std.testing.allocator);
    defer std.testing.allocator.free(body);
    try std.testing.expectEqualStrings("{\"type\":\"message_stop\"}", body);
}

test "an error body carries the type and message Anthropic clients read" {
    const body = try anthropic.errorBody(std.testing.allocator, "bad", "invalid_request_error");
    defer std.testing.allocator.free(body);
    try has(body, "\"type\":\"error\"");
    try has(body, "\"type\":\"invalid_request_error\"");
    try has(body, "\"message\":\"bad\"");
}

test "a disabled thinking block turns reasoning off and asks for the lowest effort" {
    var off = try parse(
        \\{"model":"m","max_tokens":8,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]}
    );
    defer off.deinit();
    try std.testing.expect(!off.conversation.thinking and !off.options.thinking);
    try std.testing.expectEqual(chat.Effort.low, off.conversation.effort.?);

    var on = try parse(
        \\{"model":"m","max_tokens":8,"thinking":{"type":"enabled","budget_tokens":100},"messages":[{"role":"user","content":"hi"}]}
    );
    defer on.deinit();
    try std.testing.expect(on.conversation.thinking and on.options.thinking);
}
