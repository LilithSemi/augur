const std = @import("std");
const Conversation = @import("Conversation.zig");
const reply = @import("reply.zig");

const Reply = reply.Reply;
const parse = reply.parse;

test "a reply that never closes think was cut off while reasoning" {
    // The prompt ends with an open `<think>`, so the model starts inside the block. Text with
    // no `</think>` after it is unfinished reasoning, not an answer.
    const text = "Hello there";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Hello there", result.reasoning.?);
    try std.testing.expectEqualStrings("", result.content);
    try std.testing.expectEqual(@as(usize, 0), result.tool_calls.len);
}

test "text with </think> splits reasoning from content" {
    const text = "Thinking about it</think>Here is my answer";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Thinking about it", result.reasoning.?);
    try std.testing.expectEqualStrings("Here is my answer", result.content);
    try std.testing.expectEqual(@as(usize, 0), result.tool_calls.len);
}

test "reasoning is trimmed of surrounding whitespace" {
    const text = "  \t\nThinking  \r\n</think>Content";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Thinking", result.reasoning.?);
}

test "content is trimmed of surrounding whitespace" {
    const text = "</think>  \t\nContent  \r\n";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Content", result.content);
}

test "a single tool call with one argument parses name, key and value" {
    const text = "<tool_call>ping<arg_key>city</arg_key><arg_value>Osaka</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    try std.testing.expectEqualStrings("ping", result.tool_calls[0].name);
    try std.testing.expectEqual(@as(usize, 1), result.tool_calls[0].arguments.len);
    try std.testing.expectEqualStrings("city", result.tool_calls[0].arguments[0].key);
    try std.testing.expectEqualStrings("Osaka", result.tool_calls[0].arguments[0].value);
}

test "a tool call with two arguments keeps both, in order" {
    const text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Osaka</arg_value><arg_key>unit</arg_key><arg_value>C</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", result.tool_calls[0].name);
    try std.testing.expectEqual(@as(usize, 2), result.tool_calls[0].arguments.len);
    try std.testing.expectEqualStrings("city", result.tool_calls[0].arguments[0].key);
    try std.testing.expectEqualStrings("Osaka", result.tool_calls[0].arguments[0].value);
    try std.testing.expectEqualStrings("unit", result.tool_calls[0].arguments[1].key);
    try std.testing.expectEqualStrings("C", result.tool_calls[0].arguments[1].value);
}

test "a tool call with zero arguments parses with an empty arguments slice" {
    const text = "<tool_call>ping</tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    try std.testing.expectEqualStrings("ping", result.tool_calls[0].name);
    try std.testing.expectEqual(@as(usize, 0), result.tool_calls[0].arguments.len);
}

test "two tool calls in one reply both parse, in order" {
    const text = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Osaka</arg_value></tool_call><tool_call>get_time<arg_key>zone</arg_key><arg_value>JST</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 2), result.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", result.tool_calls[0].name);
    try std.testing.expectEqualStrings("get_time", result.tool_calls[1].name);
    try std.testing.expectEqualStrings("JST", result.tool_calls[1].arguments[0].value);
}

test "text before and after a tool call both end up in content, with the markup removed" {
    const text = "</think>Before the call <tool_call>ping</tool_call> and after";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Before the call  and after", result.content);
    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
}

test "a tool call inside a reply that also has reasoning parses both" {
    const text = "Thinking</think>Content <tool_call>ping</tool_call> more";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("Thinking", result.reasoning.?);
    try std.testing.expectEqualStrings("Content  more", result.content);
    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
}

test "an unterminated <tool_call> produces no calls and leaves the text in content" {
    const text = "</think>Text <tool_call>ping<arg_key>x</arg_key><arg_value>y";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 0), result.tool_calls.len);
    try std.testing.expectEqualStrings("Text <tool_call>ping<arg_key>x</arg_key><arg_value>y", result.content);
}

test "an <arg_key> with no closing tag keeps the earlier arguments and stops there" {
    const text = "<tool_call>ping<arg_key>city<arg_value>Osaka</arg_value><arg_key>unit</arg_key><arg_value>C</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    try std.testing.expectEqual(@as(usize, 0), result.tool_calls[0].arguments.len);
}

test "an <arg_value> with no closing tag keeps the earlier arguments and stops there" {
    const text = "<tool_call>ping<arg_key>city</arg_key><arg_value>Osaka<arg_key>unit</arg_key><arg_value>C</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    try std.testing.expectEqual(@as(usize, 0), result.tool_calls[0].arguments.len);
}

test "empty input gives empty content, null reasoning, no calls" {
    const text = "";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(result.reasoning == null);
    try std.testing.expectEqualStrings("", result.content);
    try std.testing.expectEqual(@as(usize, 0), result.tool_calls.len);
}

test "an argument value containing JSON survives intact" {
    const text = "<tool_call>process<arg_key>data</arg_key><arg_value>{\"a\": 1, \"b\": 2}</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    try std.testing.expectEqualStrings("{\"a\": 1, \"b\": 2}", result.tool_calls[0].arguments[0].value);
}

test "a reply that is only a tool call leaves content empty" {
    const text = "<tool_call>ping</tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("", result.content);
    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
}

test "an argument value containing a less-than sign survives" {
    // A value's end is the closing tag, not the next `<`. Code, generics and markup all
    // carry `<`, so looking for the next tag start drops the argument and every one after it.
    const text = "</think><tool_call>edit" ++
        "<arg_key>code</arg_key><arg_value>if (a < b) return;</arg_value>" ++
        "<arg_key>path</arg_key><arg_value>main.zig</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqual(@as(usize, 1), result.tool_calls.len);
    const call = result.tool_calls[0];
    try std.testing.expectEqual(@as(usize, 2), call.arguments.len);
    try std.testing.expectEqualStrings("if (a < b) return;", call.arguments[0].value);
    try std.testing.expectEqualStrings("path", call.arguments[1].key);
    try std.testing.expectEqualStrings("main.zig", call.arguments[1].value);
}

test "an argument value holding markup survives" {
    const text = "</think><tool_call>write<arg_key>html</arg_key>" ++
        "<arg_value><div class=\"x\">hi</div></arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings(
        "<div class=\"x\">hi</div>",
        result.tool_calls[0].arguments[0].value,
    );
}

test "an argument key containing a less-than sign survives" {
    const text = "</think><tool_call>f<arg_key>a<b</arg_key><arg_value>1</arg_value></tool_call>";
    var result = try parse(std.testing.allocator, text);
    defer result.deinit(std.testing.allocator);

    try std.testing.expectEqualStrings("a<b", result.tool_calls[0].arguments[0].key);
    try std.testing.expectEqualStrings("1", result.tool_calls[0].arguments[0].value);
}

test "an empty think block leaves no reasoning" {
    var result = try parse(std.testing.allocator, "</think>just the answer");
    defer result.deinit(std.testing.allocator);

    try std.testing.expect(result.reasoning == null);
    try std.testing.expectEqualStrings("just the answer", result.content);
}

test "a mistral reply splits its think block, content and call" {
    const gpa = std.testing.allocator;
    var got = try reply.parseWith(
        gpa,
        "[THINK] Need the city. [/THINK]One moment.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Osaka\"}",
        false,
        .mistral,
    );
    defer got.deinit(gpa);
    try std.testing.expectEqualStrings(" Need the city.", got.reasoning.?);
    try std.testing.expectEqualStrings("One moment.", got.content);
    try std.testing.expectEqual(@as(usize, 1), got.tool_calls.len);
    try std.testing.expectEqualStrings("get_weather", got.tool_calls[0].name);
    try std.testing.expectEqualStrings("Osaka", got.tool_calls[0].argument("city").?);
}

test "a mistral reply keeps whitespace unless a tool call follows, as vllm does" {
    const gpa = std.testing.allocator;
    var plain = try reply.parseWith(gpa, "[THINK]r \n[/THINK]\n Hello \n", false, .mistral);
    defer plain.deinit(gpa);
    try std.testing.expectEqualStrings("r", plain.reasoning.?);
    try std.testing.expectEqualStrings("\n Hello \n", plain.content);

    var called = try reply.parseWith(gpa, "[THINK]r[/THINK]\n [TOOL_CALLS]f[ARGS]{}", false, .mistral);
    defer called.deinit(gpa);
    try std.testing.expectEqualStrings("", called.content);
    try std.testing.expectEqual(@as(usize, 1), called.tool_calls.len);

    var lead = try reply.parseWith(gpa, "\n  text \n[TOOL_CALLS]f[ARGS]{}", false, .mistral);
    defer lead.deinit(gpa);
    try std.testing.expectEqualStrings("text", lead.content);
}
