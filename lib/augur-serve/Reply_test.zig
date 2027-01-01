const std = @import("std");
const chat = @import("augur-chat");
const Reply = @import("Reply.zig");
const metrics = @import("metrics.zig");
const options_mod = @import("options.zig");

const Options = options_mod.Options;
const Ending = options_mod.Ending;

/// Replays a fixed reply one piece at a time, so the response layer can be tested with no
/// model behind it. Splitting the text at awkward places is the point: a marker landing
/// across two tokens is the normal case, not an edge case.
const Stub = struct {
    pieces: []const []const u8,
    at: usize = 0,
    ending: Ending = .stop,
    prompt_tokens: u32 = 5,
    /// The caller frees the prompt as soon as generation ends, so it is copied here.
    prompt_buffer: [512]u8 = undefined,
    prompt_len: usize = 0,
    outcomes: std.EnumArray(metrics.Outcome, u32) = .initFill(0),

    fn start(ptr: *anyopaque, prompt: []const u8, _: Options) anyerror!u32 {
        const self: *Stub = @ptrCast(@alignCast(ptr));
        @memcpy(self.prompt_buffer[0..prompt.len], prompt);
        self.prompt_len = prompt.len;
        self.at = 0;
        return self.prompt_tokens;
    }

    fn next(ptr: *anyopaque) anyerror!?[]const u8 {
        const self: *Stub = @ptrCast(@alignCast(ptr));
        if (self.at == self.pieces.len) return null;
        defer self.at += 1;
        return self.pieces[self.at];
    }

    fn ended(ptr: *anyopaque) Ending {
        const self: *Stub = @ptrCast(@alignCast(ptr));
        return self.ending;
    }

    fn count(_: *anyopaque, text: []const u8) anyerror!u32 {
        return @intCast(text.len);
    }

    fn cachedTokens(_: *anyopaque) u32 {
        return 3;
    }

    fn finished(ptr: *anyopaque, outcome: metrics.Outcome) void {
        const self: *Stub = @ptrCast(@alignCast(ptr));
        self.outcomes.getPtr(outcome).* += 1;
    }

    const vtable: Reply.Backend.VTable = .{
        .start = start,
        .next = next,
        .ending = ended,
        .count = count,
        .cached = cachedTokens,
        .finished = finished,
    };

    fn backend(self: *Stub) Reply.Backend {
        return .{ .ptr = self, .model = "glm", .window = 4096, .vtable = &vtable };
    }
};

const hello: chat.Conversation = .{
    .messages = &.{.{ .role = .user, .content = "hi" }},
};

fn has(body: []const u8, needle: []const u8) !void {
    if (std.mem.indexOf(u8, body, needle) == null) {
        std.debug.print("missing {s}\nin {s}\n", .{ needle, body });
        return error.TestExpectedEqual;
    }
}

fn hasNot(body: []const u8, needle: []const u8) !void {
    if (std.mem.indexOf(u8, body, needle) != null) {
        std.debug.print("unexpected {s}\nin {s}\n", .{ needle, body });
        return error.TestExpectedEqual;
    }
}

test "a buffered openai reply reports content and usage" {
    var stub: Stub = .{ .pieces = &.{ "thin", "king</thi", "nk>the ", "answer" } };
    const body = try Reply.whole(
        std.testing.allocator,
        stub.backend(),
        .openai,
        hello,
        .{},
        "id1",
        7,
    );
    defer std.testing.allocator.free(body);

    try has(body, "\"content\":\"the answer\"");
    try has(body, "\"reasoning_content\":\"thinking\"");
    try has(body, "\"finish_reason\":\"stop\"");
    try has(body, "\"prompt_tokens\":5");
    try has(body, "\"completion_tokens\":4");
    try has(body, "\"total_tokens\":9");
}

test "the prompt handed to the engine is the rendered template" {
    var stub: Stub = .{ .pieces = &.{"</think>hi"} };
    const body = try Reply.whole(
        std.testing.allocator,
        stub.backend(),
        .openai,
        hello,
        .{},
        "id1",
        7,
    );
    defer std.testing.allocator.free(body);

    try std.testing.expectEqualStrings(
        "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>hi<|assistant|><think>",
        stub.prompt_buffer[0..stub.prompt_len],
    );
}

test "a budget ending becomes length for openai and max_tokens for anthropic" {
    var stub: Stub = .{ .pieces = &.{"</think>cut off"}, .ending = .budget };
    const first = try Reply.whole(std.testing.allocator, stub.backend(), .openai, hello, .{}, "i", 7);
    defer std.testing.allocator.free(first);
    try has(first, "\"finish_reason\":\"length\"");

    const second = try Reply.whole(std.testing.allocator, stub.backend(), .anthropic, hello, .{}, "i", 7);
    defer std.testing.allocator.free(second);
    try has(second, "\"stop_reason\":\"max_tokens\"");
}

test "a buffered reply with a call gets an id and the tool finish reason" {
    var stub: Stub = .{ .pieces = &.{
        "</think>",
        "<tool_call>get_weather<arg_key>city</arg_key>",
        "<arg_value>Osaka</arg_value></tool_call>",
    } };
    const body = try Reply.whole(std.testing.allocator, stub.backend(), .openai, hello, .{}, "i", 7);
    defer std.testing.allocator.free(body);

    try has(body, "\"id\":\"call_0\"");
    try has(body, "\"name\":\"get_weather\"");
    try has(body, "\"finish_reason\":\"tool_calls\"");
}

test "two calls in a buffered reply get distinct ids" {
    var stub: Stub = .{ .pieces = &.{
        "</think><tool_call>a</tool_call><tool_call>b</tool_call>",
    } };
    const body = try Reply.whole(std.testing.allocator, stub.backend(), .anthropic, hello, .{}, "i", 7);
    defer std.testing.allocator.free(body);

    try has(body, "\"id\":\"call_0\"");
    try has(body, "\"id\":\"call_1\"");
    try has(body, "\"stop_reason\":\"tool_use\"");
}

fn streamTo(
    dialect: Reply.Dialect,
    stub: *Stub,
    out: *std.ArrayList(u8),
) !void {
    var buffer: [4096]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try Reply.streamed(
        std.testing.allocator,
        stub.backend(),
        dialect,
        hello,
        .{},
        "id1",
        7,
        .{ .out = &writer },
    );
    try out.appendSlice(std.testing.allocator, writer.buffered());
}

test "an openai stream opens with a role and closes with DONE" {
    var stub: Stub = .{ .pieces = &.{ "</think>ab", "cd" } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.openai, &stub, &sse);

    try has(sse.items, "data: ");
    try has(sse.items, "\"role\":\"assistant\"");
    try has(sse.items, "\"content\":\"ab\"");
    try has(sse.items, "\"content\":\"cd\"");
    try has(sse.items, "\"finish_reason\":\"stop\"");
    try std.testing.expect(std.mem.endsWith(u8, sse.items, "data: [DONE]\n\n"));
}

test "an openai stream reports reasoning separately from content" {
    var stub: Stub = .{ .pieces = &.{ "hmm", "</think>", "yes" } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.openai, &stub, &sse);

    try has(sse.items, "\"reasoning_content\":\"hmm\"");
    try has(sse.items, "\"content\":\"yes\"");
}

test "a marker split across tokens is never streamed as text" {
    var stub: Stub = .{ .pieces = &.{ "</think>a", "<tool_", "call>ping</tool_", "call>b" } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.openai, &stub, &sse);

    try hasNot(sse.items, "tool_call>");
    try has(sse.items, "\"content\":\"a\"");
    try has(sse.items, "\"content\":\"b\"");
    try has(sse.items, "\"name\":\"ping\"");
    try has(sse.items, "\"finish_reason\":\"tool_calls\"");
}

test "an anthropic stream wraps text in a block and names its events" {
    var stub: Stub = .{ .pieces = &.{ "</think>ab", "cd" } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.anthropic, &stub, &sse);

    try has(sse.items, "event: message_start\n");
    try has(sse.items, "event: content_block_start\n");
    try has(sse.items, "event: content_block_delta\n");
    try has(sse.items, "event: content_block_stop\n");
    try has(sse.items, "event: message_delta\n");
    try has(sse.items, "event: message_stop\n");
    try has(sse.items, "\"text_delta\",\"text\":\"ab\"");
    try has(sse.items, "\"stop_reason\":\"end_turn\"");
}

test "an anthropic stream closes the thinking block before opening the text one" {
    var stub: Stub = .{ .pieces = &.{ "hmm", "</think>", "yes" } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.anthropic, &stub, &sse);

    const thinking = std.mem.indexOf(u8, sse.items, "\"thinking_delta\"").?;
    const stop = std.mem.indexOf(u8, sse.items, "content_block_stop").?;
    const text = std.mem.indexOf(u8, sse.items, "\"text_delta\"").?;
    try std.testing.expect(thinking < stop);
    try std.testing.expect(stop < text);

    // The thinking block is index 0 and the text block is the next one.
    try has(sse.items, "\"index\":0");
    try has(sse.items, "\"index\":1");
}

test "two text deltas share one block rather than opening two" {
    var stub: Stub = .{ .pieces = &.{ "</think>ab", "cd" } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.anthropic, &stub, &sse);

    var count: usize = 0;
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, sse.items, at, "event: content_block_start\n")) |found| {
        count += 1;
        at = found + 1;
    }
    try std.testing.expectEqual(@as(usize, 1), count);
}

test "an anthropic tool call opens, fills and closes its own block" {
    var stub: Stub = .{ .pieces = &.{
        "</think><tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>",
    } };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.anthropic, &stub, &sse);

    try has(sse.items, "\"type\":\"tool_use\",\"id\":\"call_0\",\"name\":\"f\"");
    try has(sse.items, "\"input_json_delta\",\"partial_json\":\"{\\\"a\\\": 1}\"");
    try has(sse.items, "\"stop_reason\":\"tool_use\"");
}

test "two anthropic tool calls take separate block indices" {
    var stub: Stub = .{ .pieces = &.{"</think><tool_call>a</tool_call><tool_call>b</tool_call>"} };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.anthropic, &stub, &sse);

    try has(sse.items, "\"id\":\"call_0\",\"name\":\"a\"");
    try has(sse.items, "\"id\":\"call_1\",\"name\":\"b\"");
    try has(sse.items, "\"index\":0");
    try has(sse.items, "\"index\":1");
}

test "a reply with nothing in it still produces a well formed stream" {
    var stub: Stub = .{ .pieces = &.{} };
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamTo(.anthropic, &stub, &sse);

    try has(sse.items, "event: message_start\n");
    try has(sse.items, "event: message_stop\n");
    try hasNot(sse.items, "content_block_start");
}

test "a backend that fails is reported rather than panicking" {
    const Failing = struct {
        fn start(_: *anyopaque, _: []const u8, _: Options) anyerror!u32 {
            return error.Broken;
        }
        fn next(_: *anyopaque) anyerror!?[]const u8 {
            return null;
        }
        fn ended(_: *anyopaque) Ending {
            return .stop;
        }
        fn count(_: *anyopaque, _: []const u8) anyerror!u32 {
            return 0;
        }
        const vtable: Reply.Backend.VTable = .{
            .start = start,
            .next = next,
            .ending = ended,
            .count = count,
        };
    };
    var nothing: u8 = 0;
    const backend: Reply.Backend = .{
        .ptr = &nothing,
        .model = "glm",
        .window = 4096,
        .vtable = &Failing.vtable,
    };

    try std.testing.expectError(error.Backend, Reply.whole(
        std.testing.allocator,
        backend,
        .openai,
        hello,
        .{},
        "i",
        7,
    ));
}

/// Says the client has gone after a set number of asks.
const Hangup = struct {
    after: usize,
    asked: usize = 0,

    fn gone(ctx: *anyopaque) bool {
        const self: *Hangup = @ptrCast(@alignCast(ctx));
        defer self.asked += 1;
        return self.asked >= self.after;
    }
};

test "a stream stops when the client has gone" {
    var stub: Stub = .{ .pieces = &.{ "</think>a", "b", "c", "d", "e" } };
    var hangup: Hangup = .{ .after = 2 };

    var buffer: [4096]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try Reply.streamed(
        std.testing.allocator,
        stub.backend(),
        .openai,
        hello,
        .{},
        "id1",
        7,
        .{ .out = &writer, .cancel = .{ .ctx = &hangup, .gone = Hangup.gone } },
    );

    const sse = writer.buffered();
    try has(sse, "\"content\":\"a\"");
    try has(sse, "\"content\":\"b\"");
    // The third token was produced before the check that stopped the reply, and nothing
    // after it was.
    try hasNot(sse, "\"content\":\"d\"");
    // No finish chunk either: the reply was abandoned, not completed.
    try hasNot(sse, "[DONE]");
}

test "a stream that is never cancelled runs to the end" {
    var stub: Stub = .{ .pieces = &.{ "</think>a", "b", "c" } };
    var hangup: Hangup = .{ .after = 99 };

    var buffer: [4096]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try Reply.streamed(
        std.testing.allocator,
        stub.backend(),
        .openai,
        hello,
        .{},
        "id1",
        7,
        .{ .out = &writer, .cancel = .{ .ctx = &hangup, .gone = Hangup.gone } },
    );

    const sse = writer.buffered();
    try has(sse, "\"content\":\"c\"");
    try has(sse, "[DONE]");
}

test "a context that does not fit is told apart from a failure" {
    const TooLong = struct {
        fn start(_: *anyopaque, _: []const u8, _: Options) anyerror!u32 {
            return error.WindowTooSmall;
        }
        fn next(_: *anyopaque) anyerror!?[]const u8 {
            return null;
        }
        fn ended(_: *anyopaque) Ending {
            return .stop;
        }
        fn count(_: *anyopaque, _: []const u8) anyerror!u32 {
            return 0;
        }
        const vtable: Reply.Backend.VTable = .{
            .start = start,
            .next = next,
            .ending = ended,
            .count = count,
        };
    };
    var nothing: u8 = 0;
    const backend: Reply.Backend = .{
        .ptr = &nothing,
        .model = "glm",
        .window = 512,
        .vtable = &TooLong.vtable,
    };

    try std.testing.expectError(error.ContextTooLong, Reply.whole(
        std.testing.allocator,
        backend,
        .openai,
        hello,
        .{},
        "i",
        7,
    ));
}

/// Joins the text of every delta of a stream. A delta holds whatever was ready at the time,
/// so a word can be split across two of them and the raw events cannot be searched for it.
fn joined(gpa: std.mem.Allocator, sse: []const u8, field: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    const open = try gpa.print("\"{s}\":\"", .{field});
    defer gpa.free(open);

    var at: usize = 0;
    while (std.mem.indexOfPos(u8, sse, at, open)) |found| {
        var i = found + open.len;
        while (i < sse.len and sse[i] != '"') {
            if (sse[i] == '\\' and i + 1 < sse.len) {
                // Only the escapes these tests produce, which is enough to read them back.
                try out.append(gpa, switch (sse[i + 1]) {
                    'n' => '\n',
                    't' => '\t',
                    else => sse[i + 1],
                });
                i += 2;
                continue;
            }
            try out.append(gpa, sse[i]);
            i += 1;
        }
        at = i;
    }
    return out.toOwnedSlice(gpa);
}

fn streamWith(
    dialect: Reply.Dialect,
    stub: *Stub,
    options: @import("options.zig").Options,
    out: *std.ArrayList(u8),
) !void {
    var buffer: [4096]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try Reply.streamed(
        std.testing.allocator,
        stub.backend(),
        dialect,
        hello,
        options,
        "id1",
        7,
        .{ .out = &writer },
    );
    try out.appendSlice(std.testing.allocator, writer.buffered());
}

test "a buffered reply is cut at a stop sequence" {
    var stub: Stub = .{ .pieces = &.{"</think>alpha bravo charlie"} };
    const marks = [_][]const u8{"bravo"};
    const body = try Reply.whole(
        std.testing.allocator,
        stub.backend(),
        .openai,
        hello,
        .{ .stop = &marks },
        "i",
        7,
    );
    defer std.testing.allocator.free(body);

    try has(body, "alpha");
    try std.testing.expect(std.mem.indexOf(u8, body, "bravo") == null);
    try std.testing.expect(std.mem.indexOf(u8, body, "charlie") == null);
    try has(body, "\"finish_reason\":\"stop\"");
}

test "a stop sequence in the reasoning does not cut the reply" {
    var stub: Stub = .{ .pieces = &.{"thinking about bravo</think>alpha only"} };
    const marks = [_][]const u8{"bravo"};
    const body = try Reply.whole(
        std.testing.allocator,
        stub.backend(),
        .openai,
        hello,
        .{ .stop = &marks },
        "i",
        7,
    );
    defer std.testing.allocator.free(body);
    try has(body, "alpha only");
}

test "an anthropic reply cut at a stop sequence says so" {
    var stub: Stub = .{ .pieces = &.{"</think>alpha bravo"} };
    const marks = [_][]const u8{"bravo"};
    const body = try Reply.whole(
        std.testing.allocator,
        stub.backend(),
        .anthropic,
        hello,
        .{ .stop = &marks },
        "i",
        7,
    );
    defer std.testing.allocator.free(body);
    try has(body, "\"stop_reason\":\"stop_sequence\"");
}

test "a streamed reply is cut at a stop sequence straddling two tokens" {
    // The mark is split across the pieces, so nothing but a holdback finds it.
    var stub: Stub = .{ .pieces = &.{ "</think>alpha br", "avo charlie" } };
    const marks = [_][]const u8{"bravo"};
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamWith(.openai, &stub, .{ .stop = &marks }, &sse);

    const text = try joined(std.testing.allocator, sse.items, "content");
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("alpha ", text);
}

test "a streamed reply with no stop sequence hands on every byte" {
    var stub: Stub = .{ .pieces = &.{ "</think>alpha br", "avo" } };
    const marks = [_][]const u8{"zulu"};
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamWith(.openai, &stub, .{ .stop = &marks }, &sse);

    // The holdback must be given up at the end or the last few bytes are lost.
    const text = try joined(std.testing.allocator, sse.items, "content");
    defer std.testing.allocator.free(text);
    try std.testing.expectEqualStrings("alpha bravo", text);
}

test "a streamed anthropic reply cut at a stop sequence says so" {
    var stub: Stub = .{ .pieces = &.{"</think>alpha bravo"} };
    const marks = [_][]const u8{"bravo"};
    var sse: std.ArrayList(u8) = .empty;
    defer sse.deinit(std.testing.allocator);
    try streamWith(.anthropic, &stub, .{ .stop = &marks }, &sse);
    try has(sse.items, "\"stop_reason\":\"stop_sequence\"");
}

test "every reply reports once how it ended" {
    const gpa = std.testing.allocator;
    var stub: Stub = .{ .pieces = &.{ "</think>", "one", " two", " three" } };

    gpa.free(try Reply.whole(gpa, stub.backend(), .openai, hello, .{}, "x", 0));
    try std.testing.expectEqual(1, stub.outcomes.get(.stop));

    stub.ending = .budget;
    gpa.free(try Reply.whole(gpa, stub.backend(), .anthropic, hello, .{}, "x", 0));
    try std.testing.expectEqual(1, stub.outcomes.get(.length));

    gpa.free(try Reply.whole(gpa, stub.backend(), .openai, hello, .{ .stop = &.{"two"} }, "x", 0));
    try std.testing.expectEqual(1, stub.outcomes.get(.stop_sequence));

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try Reply.streamed(gpa, stub.backend(), .openai, hello, .{}, "x", 0, .{ .out = &out.writer });
    try std.testing.expectEqual(2, stub.outcomes.get(.length));

    const Gone = struct {
        fn gone(_: *anyopaque) bool {
            return true;
        }
    };
    try Reply.streamed(gpa, stub.backend(), .openai, hello, .{}, "x", 0, .{ .out = &out.writer, .cancel = .{ .ctx = &stub, .gone = Gone.gone } });
    try std.testing.expectEqual(1, stub.outcomes.get(.cancelled));

    var total: u32 = 0;
    for (stub.outcomes.values) |n| total += n;
    try std.testing.expectEqual(5, total);
}

test "a stream ends with the token counts when the request asks for them" {
    const gpa = std.testing.allocator;
    var stub: Stub = .{ .pieces = &.{ "</think>", "one" } };
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();

    try Reply.streamed(gpa, stub.backend(), .openai, hello, .{}, "x", 0, .{ .out = &out.writer });
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"usage\"") == null);

    out.clearRetainingCapacity();
    try Reply.streamed(gpa, stub.backend(), .openai, hello, .{ .include_usage = true }, "x", 0, .{ .out = &out.writer });
    try std.testing.expect(std.mem.endsWith(u8, out.written(), "\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7," ++
        "\"prompt_tokens_details\":{\"cached_tokens\":3},\"completion_tokens_details\":{\"reasoning_tokens\":0}}}\n\ndata: [DONE]\n\n"));
}

test "both dialects report cached prompt tokens in their own form" {
    const gpa = std.testing.allocator;
    var stub: Stub = .{ .pieces = &.{ "</think>", "one" } };

    const first = try Reply.whole(gpa, stub.backend(), .openai, hello, .{}, "x", 0);
    defer gpa.free(first);
    try std.testing.expect(std.mem.indexOf(u8, first, "\"prompt_tokens\":5") != null);
    try std.testing.expect(std.mem.indexOf(u8, first, "\"cached_tokens\":3") != null);

    const second = try Reply.whole(gpa, stub.backend(), .anthropic, hello, .{}, "x", 0);
    defer gpa.free(second);
    try std.testing.expect(std.mem.indexOf(u8, second, "\"input_tokens\":2,") != null);
    try std.testing.expect(std.mem.indexOf(u8, second, "\"cache_read_input_tokens\":3") != null);
}

test "usage counts the tokens of the thought, streamed or not" {
    const gpa = std.testing.allocator;
    const Case = struct { pieces: []const []const u8, dialect: chat.stream.Dialect, opens: bool, thought: u32 };
    const cases = [_]Case{
        .{ .pieces = &.{ "let", " me", " see", "</think>", "yes" }, .dialect = .glm, .opens = true, .thought = 3 },
        .{ .pieces = &.{ "</think>", "yes" }, .dialect = .glm, .opens = true, .thought = 0 },
        // The budget ends inside the thought.
        .{ .pieces = &.{ "let", " me" }, .dialect = .glm, .opens = true, .thought = 2 },
        .{ .pieces = &.{ "[THINK]", "let", "", " see", "[/THINK]", "yes", " sir" }, .dialect = .mistral, .opens = false, .thought = 3 },
        .{ .pieces = &.{ "[THINK]", "let" }, .dialect = .mistral, .opens = false, .thought = 1 },
        .{ .pieces = &.{ "yes", " sir" }, .dialect = .mistral, .opens = false, .thought = 0 },
    };
    for (cases) |case| {
        var stub: Stub = .{ .pieces = case.pieces, .ending = .budget };
        var backend = stub.backend();
        backend.dialect = case.dialect;
        backend.reasoning_opens = case.opens;
        const want = try gpa.print("\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":3}},\"completion_tokens_details\":{{\"reasoning_tokens\":{d}}}", .{ case.pieces.len, case.pieces.len + 5, case.thought });
        defer gpa.free(want);

        const body = try Reply.whole(gpa, backend, .openai, hello, .{}, "x", 0);
        defer gpa.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, want) != null);
        try std.testing.expect(std.mem.indexOf(u8, body, "\"finish_reason\":\"length\"") != null);

        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try Reply.streamed(gpa, backend, .openai, hello, .{ .include_usage = true }, "x", 0, .{ .out = &out.writer });
        try std.testing.expect(std.mem.indexOf(u8, out.written(), want) != null);
    }
}

test "a reply of a model with a reasoning switch starts as content when the request turns it off" {
    var stub: Stub = .{ .pieces = &.{ "the ", "answer" } };
    var backend = stub.backend();
    backend.thinking_switch = true;
    const body = try Reply.whole(std.testing.allocator, backend, .openai, hello, .{ .thinking = false }, "id1", 7);
    defer std.testing.allocator.free(body);
    try has(body, "\"content\":\"the answer\"");
    try std.testing.expect(std.mem.indexOf(u8, body, "reasoning_content") == null);

    // With reasoning on, the same text is the thought.
    var again: Stub = .{ .pieces = &.{ "the ", "thought</think>", "answer" } };
    var wanted = again.backend();
    wanted.thinking_switch = true;
    const reasoned = try Reply.whole(std.testing.allocator, wanted, .openai, hello, .{}, "id2", 7);
    defer std.testing.allocator.free(reasoned);
    try has(reasoned, "\"reasoning_content\":\"the thought\"");
    try has(reasoned, "\"content\":\"answer\"");
}
