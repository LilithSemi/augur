//! Renders a conversation the way the chat template of Llama 3.1 does, as text that still holds
//! the names of the control tokens. The template fixes the date of its system turn when the
//! caller gives none, and this port fixes it the same way.

const std = @import("std");
const Conversation = @import("Conversation.zig");

pub const Error = error{Unsupported} || std.mem.Allocator.Error;

pub const start = "<|begin_of_text|>";

/// The date that the template writes when nobody gives one.
pub const date = "26 Jul 2024";

fn trim(text: []const u8) []const u8 {
    return std.mem.trim(u8, text, " \t\r\n\x0b\x0c");
}

fn header(out: *std.ArrayList(u8), gpa: std.mem.Allocator, role: []const u8) !void {
    try out.print(gpa, "<|start_header_id|>{s}<|end_header_id|>\n\n", .{role});
}

/// `generation_prompt` adds the opening of the assistant turn. Tools and tool results are not
/// part of this port and give `error.Unsupported`.
pub fn render(gpa: std.mem.Allocator, conversation: Conversation, generation_prompt: bool) Error![]u8 {
    if (conversation.tools.len > 0) return error.Unsupported;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, start);

    var messages = conversation.messages;
    const has_system = messages.len > 0 and messages[0].role == .system;
    const system = if (has_system) trim(messages[0].content) else "";
    if (has_system) messages = messages[1..];
    try header(&out, gpa, "system");
    try out.print(gpa, "Cutting Knowledge Date: December 2023\nToday Date: {s}\n\n{s}<|eot_id|>", .{ date, system });

    for (messages) |message| {
        if (message.tool_calls.len > 0) return error.Unsupported;
        const role = switch (message.role) {
            .user => "user",
            .assistant => "assistant",
            .system => "system",
            .tool => return error.Unsupported,
        };
        try header(&out, gpa, role);
        try out.print(gpa, "{s}<|eot_id|>", .{trim(message.content)});
    }
    if (generation_prompt) try header(&out, gpa, "assistant");
    return out.toOwnedSlice(gpa);
}
