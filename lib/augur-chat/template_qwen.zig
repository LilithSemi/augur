//! Renders a conversation the way the chat template of Qwen3.8-Flash-Next does, as text that
//! still holds the names of the control tokens. The template is a page of Jinja in
//! `chat_template.jinja`. The tests pin this transcription to text that jinja2 made from it.

const std = @import("std");
const Conversation = @import("Conversation.zig");
const arguments = @import("arguments.zig");

pub const Error = error{Unsupported} || std.mem.Allocator.Error;

const Writer = std.ArrayList(u8);

const effort_high_text = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const effort_low_text = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";

/// The words that the template puts in front of the system text. `max` is its default, `xhigh`,
/// and `high` is its `medium`, which has no words.
fn reasoningText(conversation: Conversation) []const u8 {
    if (!conversation.thinking) return "";
    return switch (conversation.effort orelse .max) {
        .max => effort_high_text,
        .high => "",
        .low => effort_low_text,
    };
}

fn trim(text: []const u8) []const u8 {
    return std.mem.trim(u8, text, " \t\r\n\x0b\x0c");
}

/// `generation_prompt` adds the opening of the assistant turn: `<think>` and a line feed, or
/// an empty think block when the conversation has thinking off.
pub fn render(gpa: std.mem.Allocator, conversation: Conversation, generation_prompt: bool) Error![]u8 {
    const messages = conversation.messages;
    if (messages.len == 0) return error.Unsupported;
    var out: Writer = .empty;
    errdefer out.deinit(gpa);

    const reasoning = reasoningText(conversation);
    const first_system = messages[0].role == .system;
    const system_text = if (first_system) trim(messages[0].content) else "";
    if (conversation.tools.len > 0) {
        try out.appendSlice(gpa, "<|im_start|>system\n");
        if (reasoning.len > 0) try out.print(gpa, "{s}\n\n", .{reasoning});
        try writeTools(&out, gpa, conversation.tools);
        if (system_text.len > 0) try out.print(gpa, "\n\n{s}", .{system_text});
        try out.appendSlice(gpa, "<|im_end|>\n");
    } else if (system_text.len > 0) {
        try out.appendSlice(gpa, "<|im_start|>system\n");
        if (reasoning.len > 0) try out.print(gpa, "{s}\n\n", .{reasoning});
        try out.print(gpa, "{s}<|im_end|>\n", .{system_text});
    } else if (reasoning.len > 0) {
        try out.print(gpa, "<|im_start|>system\n{s}<|im_end|>\n", .{reasoning});
    }

    // A turn of tool results is not a question of the user. The template refuses a chat with
    // no question.
    var asked = false;
    for (messages) |message| {
        if (message.role != .user) continue;
        const text = trim(message.content);
        if (!(std.mem.startsWith(u8, text, "<tool_response>") and std.mem.endsWith(u8, text, "</tool_response>"))) asked = true;
    }
    if (!asked) return error.Unsupported;

    for (messages, 0..) |message, i| {
        const content = trim(message.content);
        switch (message.role) {
            .system => if (i != 0) return error.Unsupported,
            .user => try out.print(gpa, "<|im_start|>user\n{s}<|im_end|>\n", .{content}),
            .assistant => {
                try out.print(gpa, "<|im_start|>assistant\n<think>\n{s}\n</think>\n\n{s}", .{ trim(message.reasoning orelse ""), content });
                for (message.tool_calls, 0..) |call, k| {
                    if (k > 0) {
                        try out.appendSlice(gpa, "\n<tool_call>\n");
                    } else if (content.len > 0) {
                        try out.appendSlice(gpa, "\n\n<tool_call>\n");
                    } else {
                        try out.appendSlice(gpa, "<tool_call>\n");
                    }
                    try out.print(gpa, "<function={s}>\n", .{call.name});
                    for (call.arguments) |pair| {
                        try out.print(gpa, "<parameter={s}>\n", .{pair.key});
                        if (arguments.isStructuredJson(gpa, pair.value)) {
                            const spaced = try arguments.python(gpa, pair.value);
                            defer gpa.free(spaced);
                            try out.appendSlice(gpa, spaced);
                        } else {
                            try out.appendSlice(gpa, pair.value);
                        }
                        try out.appendSlice(gpa, "\n</parameter>\n");
                    }
                    try out.appendSlice(gpa, "</function>\n</tool_call>");
                }
                try out.appendSlice(gpa, "<|im_end|>\n");
            },
            .tool => {
                // Tool results in a row share one user turn.
                if (i > 0 and messages[i - 1].role != .tool) try out.appendSlice(gpa, "<|im_start|>user");
                try out.print(gpa, "\n<tool_response>\n{s}\n</tool_response>", .{content});
                if (i + 1 == messages.len or messages[i + 1].role != .tool) try out.appendSlice(gpa, "<|im_end|>\n");
            },
        }
    }

    if (generation_prompt) {
        try out.appendSlice(gpa, "<|im_start|>assistant\n");
        try out.appendSlice(gpa, if (conversation.thinking) "<think>\n" else "<think>\n\n</think>\n\n");
    }
    return out.toOwnedSlice(gpa);
}

const tools_open = "# Tools\n\nYou have access to the following functions:\n\n<tools>";

const tools_close =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" ++
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" ++
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n" ++
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" ++
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" ++
    "- Required parameters MUST be specified\n" ++
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" ++
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n" ++
    "</IMPORTANT>";

fn writeTools(out: *Writer, gpa: std.mem.Allocator, tools: []const Conversation.Tool) Error!void {
    try out.appendSlice(gpa, tools_open);
    for (tools) |tool| {
        try out.appendSlice(gpa, "\n{\"type\": \"function\", \"function\": {\"name\": ");
        try arguments.quote(out, gpa, tool.name);
        if (tool.description) |text| {
            try out.appendSlice(gpa, ", \"description\": ");
            try arguments.quote(out, gpa, text);
        }
        if (tool.parameters) |schema| {
            const spaced = try arguments.python(gpa, schema);
            defer gpa.free(spaced);
            try out.appendSlice(gpa, ", \"parameters\": ");
            try out.appendSlice(gpa, spaced);
        }
        try out.appendSlice(gpa, "}}");
    }
    try out.appendSlice(gpa, tools_close);
}
