const std = @import("std");
const stream = @import("stream.zig");

const Scanner = stream.Scanner;

/// Feeds the text in chunks of `step` bytes and collects the events, so a test can prove the
/// result does not depend on where the token boundaries fall.
const Collected = struct {
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,

    const Call = struct {
        name: []const u8,
        arguments: []const Argument,
    };
    const Argument = struct {
        key: []const u8,
        value: []const u8,
    };

    fn deinit(self: *Collected, gpa: std.mem.Allocator) void {
        self.reasoning.deinit(gpa);
        self.content.deinit(gpa);
        for (self.calls.items) |call| {
            gpa.free(call.name);
            for (call.arguments) |pair| {
                gpa.free(pair.key);
                gpa.free(pair.value);
            }
            gpa.free(call.arguments);
        }
        self.calls.deinit(gpa);
    }

    fn record(self: *Collected, gpa: std.mem.Allocator, event: stream.Event) !void {
        switch (event) {
            .reasoning => |text| try self.reasoning.appendSlice(gpa, text),
            .content => |text| try self.content.appendSlice(gpa, text),
            .tool_call => |call| {
                const arguments = try gpa.alloc(Argument, call.arguments.len);
                for (arguments, call.arguments) |*dst, src| {
                    dst.* = .{
                        .key = try gpa.dupe(u8, src.key),
                        .value = try gpa.dupe(u8, src.value),
                    };
                }
                try self.calls.append(gpa, .{
                    .name = try gpa.dupe(u8, call.name),
                    .arguments = arguments,
                });
            },
        }
    }
};

fn run(gpa: std.mem.Allocator, text: []const u8, step: usize) !Collected {
    var scanner: Scanner = .init(gpa);
    defer scanner.deinit();

    var out: Collected = .{};
    errdefer out.deinit(gpa);

    var at: usize = 0;
    while (at < text.len) {
        const end = @min(at + step, text.len);
        try scanner.push(text[at..end]);
        at = end;
        while (try scanner.next()) |event| try out.record(gpa, event);
    }
    while (try scanner.finish()) |event| try out.record(gpa, event);
    return out;
}

/// Runs the same text one byte at a time, in threes, and whole, because a marker split across
/// pushes is exactly what a real token stream does.
fn forEachStep(text: []const u8, check: fn (*Collected) anyerror!void) !void {
    for ([_]usize{ 1, 3, text.len }) |step| {
        if (step == 0) continue;
        var out = try run(std.testing.allocator, text, step);
        defer out.deinit(std.testing.allocator);
        check(&out) catch |err| {
            std.debug.print("failed at step {d}\n", .{step});
            return err;
        };
    }
}

test "text before the think marker is reasoning" {
    try forEachStep("thinking hard</think>the answer", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("thinking hard", out.reasoning.items);
            try std.testing.expectEqualStrings("the answer", out.content.items);
            try std.testing.expectEqual(@as(usize, 0), out.calls.items.len);
        }
    }.check);
}

test "a reply with no think marker is all reasoning" {
    try forEachStep("just talking", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("just talking", out.reasoning.items);
            try std.testing.expectEqualStrings("", out.content.items);
        }
    }.check);
}

test "an empty think block yields no reasoning" {
    try forEachStep("</think>answer", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("", out.reasoning.items);
            try std.testing.expectEqualStrings("answer", out.content.items);
        }
    }.check);
}

test "a tool call is never streamed as content" {
    try forEachStep("</think><tool_call>ping</tool_call>", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("", out.content.items);
            try std.testing.expectEqual(@as(usize, 1), out.calls.items.len);
            try std.testing.expectEqualStrings("ping", out.calls.items[0].name);
            try std.testing.expectEqual(@as(usize, 0), out.calls.items[0].arguments.len);
        }
    }.check);
}

test "a call with two arguments keeps both in order" {
    const text = "</think><tool_call>get_weather" ++
        "<arg_key>city</arg_key><arg_value>Osaka</arg_value>" ++
        "<arg_key>unit</arg_key><arg_value>C</arg_value></tool_call>";
    try forEachStep(text, struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqual(@as(usize, 1), out.calls.items.len);
            const call = out.calls.items[0];
            try std.testing.expectEqualStrings("get_weather", call.name);
            try std.testing.expectEqual(@as(usize, 2), call.arguments.len);
            try std.testing.expectEqualStrings("city", call.arguments[0].key);
            try std.testing.expectEqualStrings("Osaka", call.arguments[0].value);
            try std.testing.expectEqualStrings("unit", call.arguments[1].key);
            try std.testing.expectEqualStrings("C", call.arguments[1].value);
        }
    }.check);
}

test "two calls both arrive, in order" {
    const text = "</think><tool_call>first</tool_call><tool_call>second</tool_call>";
    try forEachStep(text, struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqual(@as(usize, 2), out.calls.items.len);
            try std.testing.expectEqualStrings("first", out.calls.items[0].name);
            try std.testing.expectEqualStrings("second", out.calls.items[1].name);
        }
    }.check);
}

test "text around a call stays content and the markup does not" {
    const text = "</think>before<tool_call>ping</tool_call>after";
    try forEachStep(text, struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("beforeafter", out.content.items);
            try std.testing.expectEqual(@as(usize, 1), out.calls.items.len);
        }
    }.check);
}

test "an argument value holding JSON survives" {
    const text = "</think><tool_call>run<arg_key>args</arg_key>" ++
        "<arg_value>{\"a\": 1, \"b\": [2, 3]}</arg_value></tool_call>";
    try forEachStep(text, struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings(
                "{\"a\": 1, \"b\": [2, 3]}",
                out.calls.items[0].arguments[0].value,
            );
        }
    }.check);
}

test "an unterminated call is flushed as content" {
    try forEachStep("</think>text<tool_call>half", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("text<tool_call>half", out.content.items);
            try std.testing.expectEqual(@as(usize, 0), out.calls.items.len);
        }
    }.check);
}

test "an unterminated think marker is flushed as reasoning" {
    try forEachStep("thinking</thin", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("thinking</thin", out.reasoning.items);
            try std.testing.expectEqualStrings("", out.content.items);
        }
    }.check);
}

test "an argument with no closing key tag keeps the earlier ones" {
    const text = "</think><tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value>" ++
        "<arg_key>b</tool_call>";
    try forEachStep(text, struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqual(@as(usize, 1), out.calls.items.len);
            const call = out.calls.items[0];
            try std.testing.expectEqual(@as(usize, 1), call.arguments.len);
            try std.testing.expectEqualStrings("a", call.arguments[0].key);
            try std.testing.expectEqualStrings("1", call.arguments[0].value);
        }
    }.check);
}

test "an argument with no closing value tag keeps the earlier ones" {
    const text = "</think><tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value>" ++
        "<arg_key>b</arg_key><arg_value>2</tool_call>";
    try forEachStep(text, struct {
        fn check(out: *Collected) !void {
            const call = out.calls.items[0];
            try std.testing.expectEqual(@as(usize, 1), call.arguments.len);
            try std.testing.expectEqualStrings("a", call.arguments[0].key);
        }
    }.check);
}

test "nothing at all yields nothing" {
    var out = try run(std.testing.allocator, "", 1);
    defer out.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings("", out.reasoning.items);
    try std.testing.expectEqualStrings("", out.content.items);
    try std.testing.expectEqual(@as(usize, 0), out.calls.items.len);
}

test "text that merely looks like a marker is still content" {
    try forEachStep("</think>a < b and x</arg_key> done", struct {
        fn check(out: *Collected) !void {
            try std.testing.expectEqualStrings("a < b and x</arg_key> done", out.content.items);
            try std.testing.expectEqual(@as(usize, 0), out.calls.items.len);
        }
    }.check);
}

test "a marker split across pushes is not emitted as text" {
    var scanner: Scanner = .init(std.testing.allocator);
    defer scanner.deinit();

    try scanner.push("abc</thi");
    var saw: std.ArrayList(u8) = .empty;
    defer saw.deinit(std.testing.allocator);
    while (try scanner.next()) |event| {
        try saw.appendSlice(std.testing.allocator, event.reasoning);
    }
    // The tail could still become `</think>`, so only `abc` is safe to emit.
    try std.testing.expectEqualStrings("abc", saw.items);

    try scanner.push("nk>rest");
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(std.testing.allocator);
    while (try scanner.next()) |event| {
        try content.appendSlice(std.testing.allocator, event.content);
    }
    try std.testing.expectEqualStrings("rest", content.items);
}

test "the mistral dialect splits reasoning, content and calls at every push size" {
    const text = "[THINK]Need the city.[/THINK]Looking it up.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Osa}ka\", \"days\": 2}" ++
        "[TOOL_CALLS]ping[ARGS]{}";
    var step: usize = 1;
    while (step <= text.len) : (step += 1) {
        var scanner: Scanner = .init(std.testing.allocator);
        defer scanner.deinit();
        scanner.dialect = .mistral;
        scanner.phase = .content;

        var reasoning: std.ArrayList(u8) = .empty;
        defer reasoning.deinit(std.testing.allocator);
        var content: std.ArrayList(u8) = .empty;
        defer content.deinit(std.testing.allocator);
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(std.testing.allocator);
        var city: []const u8 = "";
        var days: []const u8 = "";

        var at: usize = 0;
        while (at < text.len) : (at += step) {
            try scanner.push(text[at..@min(text.len, at + step)]);
            while (try scanner.next()) |event| switch (event) {
                .reasoning => |t| try reasoning.appendSlice(std.testing.allocator, t),
                .content => |t| try content.appendSlice(std.testing.allocator, t),
                .tool_call => |call| {
                    try names.append(std.testing.allocator, call.name);
                    for (call.arguments) |pair| {
                        if (std.mem.eql(u8, pair.key, "city")) city = pair.value;
                        if (std.mem.eql(u8, pair.key, "days")) days = pair.value;
                    }
                },
            };
        }
        try std.testing.expectEqual(@as(?stream.Event, null), try scanner.finish());
        try std.testing.expectEqualStrings("Need the city.", reasoning.items);
        try std.testing.expectEqualStrings("Looking it up.", content.items);
        try std.testing.expectEqual(@as(usize, 2), names.items.len);
        try std.testing.expectEqualStrings("get_weather", names.items[0]);
        try std.testing.expectEqualStrings("ping", names.items[1]);
        try std.testing.expectEqualStrings("Osa}ka", city);
        try std.testing.expectEqualStrings("2", days);
    }
}

test "the mistral dialect holds trailing reasoning whitespace and a blank start of the reply" {
    var scanner: Scanner = .init(std.testing.allocator);
    defer scanner.deinit();
    scanner.dialect = .mistral;
    scanner.phase = .content;

    var reasoning: std.ArrayList(u8) = .empty;
    defer reasoning.deinit(std.testing.allocator);
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(std.testing.allocator);
    for ([_][]const u8{ "[THINK]a", " ", "b \n", "[/THINK]", "\n", " hi" }) |piece| {
        try scanner.push(piece);
        while (try scanner.next()) |event| switch (event) {
            .reasoning => |t| try reasoning.appendSlice(std.testing.allocator, t),
            .content => |t| try content.appendSlice(std.testing.allocator, t),
            .tool_call => {},
        };
    }
    while (try scanner.finish()) |event| switch (event) {
        .content => |t| try content.appendSlice(std.testing.allocator, t),
        else => {},
    };
    try std.testing.expectEqualStrings("a b", reasoning.items);
    try std.testing.expectEqualStrings("\n hi", content.items);
}

test "a DeepSeek reply splits into reasoning, content and each call of the block" {
    const text = "Let me look.\n</think>One moment.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get\">\n" ++
        "<｜DSML｜ parameter name=\"city\" string=\"true\">Osaka \"<b>\"</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">[1, 2]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n" ++
        "<｜DSML｜ invoke name=\"now\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    // Pieces of any size give the same events.
    for ([_]usize{ 1, 2, 7, text.len }) |size| {
        const gpa = std.testing.allocator;
        var scanner: stream.Scanner = .init(gpa);
        defer scanner.deinit();
        scanner.dialect = .deepseek;
        var reasoning: std.ArrayList(u8) = .empty;
        defer reasoning.deinit(gpa);
        var content: std.ArrayList(u8) = .empty;
        defer content.deinit(gpa);
        var calls: usize = 0;
        var at: usize = 0;
        var over = false;
        while (true) {
            const event = (if (over) try scanner.finish() else try scanner.next()) orelse {
                if (over) break;
                if (at == text.len) {
                    over = true;
                    continue;
                }
                const end = @min(text.len, at + size);
                try scanner.push(text[at..end]);
                at = end;
                continue;
            };
            switch (event) {
                .reasoning => |part| try reasoning.appendSlice(gpa, part),
                .content => |part| try content.appendSlice(gpa, part),
                .tool_call => |call| {
                    try std.testing.expectEqualStrings(if (calls == 0) "get" else "now", call.name);
                    if (calls == 0) {
                        try std.testing.expectEqualStrings("Osaka \"<b>\"", call.argument("city").?);
                        try std.testing.expectEqualStrings("[1, 2]", call.argument("n").?);
                    } else try std.testing.expectEqual(0, call.arguments.len);
                    calls += 1;
                },
            }
        }
        try std.testing.expectEqual(2, calls);
        try std.testing.expectEqualStrings("Let me look.\n", reasoning.items);
        try std.testing.expectEqualStrings("One moment.", content.items);
    }
}
