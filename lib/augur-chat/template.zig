//! Renders a conversation the way the checkpoint's own chat template does.
//!
//! The template is a page of Jinja in the GGUF metadata under `tokenizer.chat_template`. This
//! is a transcription of what it produces, pinned byte for byte by fixtures in `testdata`
//! that were rendered with jinja2 from the real file. Guessing any of it is a mistake: the
//! tools block carries newlines that fall out of the loop tags, a user system message becomes
//! a SECOND system block after the reasoning effort one, and the generation prompt leaves an
//! open `<think>` that the model is expected to close itself.

const std = @import("std");
const Conversation = @import("Conversation.zig");

pub const Error = error{OutOfMemory};

const Writer = std.ArrayList(u8);

/// Renders the prompt text. `generation_prompt` adds the trailing `<|assistant|><think>` that
/// asks the model to answer.
pub fn render(
    gpa: std.mem.Allocator,
    conversation: Conversation,
    generation_prompt: bool,
) Error![]u8 {
    var out: Writer = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "[gMASK]<sop>");
    try out.appendSlice(gpa, "<|system|>Reasoning Effort: ");
    try out.appendSlice(gpa, (conversation.effort orelse Conversation.Effort.max).label());

    if (conversation.tools.len > 0) try writeTools(&out, gpa, conversation.tools);

    var i: usize = 0;
    while (i < conversation.messages.len) {
        const message = conversation.messages[i];
        switch (message.role) {
            .system => {
                try out.appendSlice(gpa, "<|system|>");
                try out.appendSlice(gpa, message.content);
                i += 1;
            },
            .user => {
                try out.appendSlice(gpa, "<|user|>");
                try out.appendSlice(gpa, message.content);
                i += 1;
            },
            .assistant => {
                try writeAssistant(&out, gpa, message);
                i += 1;
            },
            // A run of consecutive tool results shares one observation marker.
            .tool => {
                try out.appendSlice(gpa, "<|observation|>");
                while (i < conversation.messages.len and conversation.messages[i].role == .tool) : (i += 1) {
                    try out.appendSlice(gpa, "<tool_response>");
                    try out.appendSlice(gpa, conversation.messages[i].content);
                    try out.appendSlice(gpa, "</tool_response>");
                }
            },
        }
    }

    if (generation_prompt) try out.appendSlice(gpa, "<|assistant|><think>");
    return out.toOwnedSlice(gpa);
}

/// The reasoning block is always present, empty when the turn carried none, because the
/// template emits `<think></think>` rather than leaving it out.
fn writeAssistant(out: *Writer, gpa: std.mem.Allocator, message: Conversation.Message) Error!void {
    try out.appendSlice(gpa, "<|assistant|><think>");
    if (message.reasoning) |reasoning| try out.appendSlice(gpa, reasoning);
    try out.appendSlice(gpa, "</think>");

    const content = std.mem.trim(u8, message.content, " \t\r\n");
    try out.appendSlice(gpa, content);

    if (message.tool_calls.len == 0) return;

    try out.append(gpa, '\n');
    for (message.tool_calls) |call| {
        try out.appendSlice(gpa, "<tool_call>");
        try out.appendSlice(gpa, call.name);
        for (call.arguments) |pair| {
            try out.appendSlice(gpa, "<arg_key>");
            try out.appendSlice(gpa, pair.key);
            try out.appendSlice(gpa, "</arg_key><arg_value>");
            try out.appendSlice(gpa, pair.value);
            try out.appendSlice(gpa, "</arg_value>");
        }
        try out.appendSlice(gpa, "</tool_call>");
    }
    try out.append(gpa, '\n');
}

const tools_head =
    \\<|system|>
    \\# Tools
    \\
    \\You may call one or more functions to assist with the user query.
    \\
    \\You are provided with function signatures within <tools></tools> XML tags:
    \\<tools>
    \\
;

const tools_tail =
    \\
    \\</tools>
    \\
    \\For each function call, output the function name and arguments within the following XML format:
    \\<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>
;

fn writeTools(out: *Writer, gpa: std.mem.Allocator, tools: []const Conversation.Tool) Error!void {
    try out.appendSlice(gpa, tools_head);
    for (tools) |tool| {
        try out.append(gpa, '\n');
        try writeToolJson(out, gpa, tool);
        try out.appendSlice(gpa, "\n\n");
    }
    try out.appendSlice(gpa, tools_tail);
}

/// One tool as the template's own `tool_to_json` macro writes it: the fields in order,
/// separated by a comma and a space. `parameters` is already JSON and goes through unchanged,
/// so nothing here can reshape a caller's schema.
fn writeToolJson(out: *Writer, gpa: std.mem.Allocator, tool: Conversation.Tool) Error!void {
    try out.appendSlice(gpa, "{\"name\": ");
    try writeJsonString(out, gpa, tool.name);
    if (tool.description) |text| {
        try out.appendSlice(gpa, ", \"description\": ");
        try writeJsonString(out, gpa, text);
    }
    if (tool.parameters) |schema| {
        try out.appendSlice(gpa, ", \"parameters\": ");
        try out.appendSlice(gpa, schema);
    }
    try out.append(gpa, '}');
}

fn writeJsonString(out: *Writer, gpa: std.mem.Allocator, text: []const u8) Error!void {
    try out.append(gpa, '"');
    for (text) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => {
                if (c < 0x20) {
                    try out.print(gpa, "\\u{x:0>4}", .{c});
                } else {
                    try out.append(gpa, c);
                }
            },
        }
    }
    try out.append(gpa, '"');
}
