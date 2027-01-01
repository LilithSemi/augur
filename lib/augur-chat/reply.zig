//! A whole reply, for a response that is not streamed.
//!
//! This runs the streaming scanner over the complete text rather than parsing the format a
//! second time, so a streamed reply and a buffered one can never disagree about where the
//! reasoning ends or what counts as a tool call.

const std = @import("std");
const Conversation = @import("Conversation.zig");
const stream = @import("stream.zig");

pub const Error = error{OutOfMemory};

/// Owns every string it points at.
pub const Reply = struct {
    reasoning: ?[]const u8,
    content: []const u8,
    tool_calls: []Conversation.ToolCall,

    pub fn deinit(self: *Reply, gpa: std.mem.Allocator) void {
        if (self.reasoning) |kept| gpa.free(kept);
        gpa.free(self.content);
        for (self.tool_calls) |call| {
            gpa.free(call.name);
            for (call.arguments) |pair| {
                gpa.free(pair.key);
                gpa.free(pair.value);
            }
            gpa.free(call.arguments);
        }
        gpa.free(self.tool_calls);
    }
};

/// Splits a reply into its reasoning, its content and the calls it asked for.
///
/// The prompt leaves the model inside an open `<think>`, so text before `</think>` is
/// reasoning and a reply with no `</think>` at all was cut off while still reasoning.
pub fn parse(gpa: std.mem.Allocator, text: []const u8) Error!Reply {
    return parseFrom(gpa, text, true);
}

/// As `parse`. When `opens_reasoning` is false the text starts in the reply, as it does for a
/// model whose template does not end inside a reasoning block.
pub fn parseFrom(gpa: std.mem.Allocator, text: []const u8, opens_reasoning: bool) Error!Reply {
    return parseWith(gpa, text, opens_reasoning, .glm);
}

/// As `parseFrom`, for text written in `dialect`.
pub fn parseWith(gpa: std.mem.Allocator, text: []const u8, opens_reasoning: bool, dialect: stream.Dialect) Error!Reply {
    var scanner: stream.Scanner = .init(gpa);
    defer scanner.deinit();
    scanner.dialect = dialect;
    if (!opens_reasoning) scanner.phase = .content;
    try scanner.push(text);

    var reasoning: std.ArrayList(u8) = .empty;
    defer reasoning.deinit(gpa);
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(gpa);
    var calls: std.ArrayList(Conversation.ToolCall) = .empty;
    defer {
        for (calls.items) |call| freeCall(gpa, call);
        calls.deinit(gpa);
    }

    while (try scanner.next()) |event| {
        try record(gpa, event, &reasoning, &content, &calls);
    }
    while (try scanner.finish()) |event| {
        try record(gpa, event, &reasoning, &content, &calls);
    }

    const mistral = dialect == .mistral;
    const trimmed_reasoning = if (mistral)
        std.mem.trimEnd(u8, reasoning.items, " \t\r\n")
    else
        std.mem.trim(u8, reasoning.items, " \t\r\n");
    const owned_reasoning: ?[]const u8 = if (trimmed_reasoning.len == 0)
        null
    else
        try gpa.dupe(u8, trimmed_reasoning);
    errdefer if (owned_reasoning) |kept| gpa.free(kept);

    // The Mistral parser strips the reply only when it holds tool calls.
    const shown_content = if (mistral and calls.items.len == 0) content.items else std.mem.trim(u8, content.items, " \t\r\n");
    const owned_content = try gpa.dupe(u8, shown_content);
    errdefer gpa.free(owned_content);

    return .{
        .reasoning = owned_reasoning,
        .content = owned_content,
        .tool_calls = try calls.toOwnedSlice(gpa),
    };
}

fn record(
    gpa: std.mem.Allocator,
    event: stream.Event,
    reasoning: *std.ArrayList(u8),
    content: *std.ArrayList(u8),
    calls: *std.ArrayList(Conversation.ToolCall),
) Error!void {
    switch (event) {
        .reasoning => |text| try reasoning.appendSlice(gpa, text),
        .content => |text| try content.appendSlice(gpa, text),
        // The scanner frees its own copy, so the call is duplicated here.
        .tool_call => |call| {
            const arguments = try gpa.alloc(Conversation.ToolCall.Argument, call.arguments.len);
            errdefer gpa.free(arguments);
            var filled: usize = 0;
            errdefer for (arguments[0..filled]) |pair| {
                gpa.free(pair.key);
                gpa.free(pair.value);
            };
            for (arguments, call.arguments) |*dst, src| {
                const key = try gpa.dupe(u8, src.key);
                errdefer gpa.free(key);
                dst.* = .{ .key = key, .value = try gpa.dupe(u8, src.value) };
                filled += 1;
            }
            const name = try gpa.dupe(u8, call.name);
            errdefer gpa.free(name);
            try calls.append(gpa, .{ .name = name, .arguments = arguments });
        },
    }
}

fn freeCall(gpa: std.mem.Allocator, call: Conversation.ToolCall) void {
    gpa.free(call.name);
    for (call.arguments) |pair| {
        gpa.free(pair.key);
        gpa.free(pair.value);
    }
    gpa.free(call.arguments);
}
