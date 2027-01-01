//! Renders a conversation the way the Mistral chat format (version v15) does, as text that
//! still holds the control token names. The layout follows `mistral-common`,
//! `tokens/tokenizers/instruct.py`: `InstructTokenizerV7.encode_system_message`,
//! `InstructTokenizerV2.encode_user_message`, `InstructTokenizerV7.encode_assistant_message`,
//! `InstructTokenizerV13.encode_tool_message`, `.encode_think` and
//! `InstructTokenizerV15._encode_settings`. Fixtures in `testdata/nemo_tmpl_*` come from it.

const std = @import("std");
const Conversation = @import("Conversation.zig");
const arguments = @import("arguments.zig");

pub const Error = error{Unsupported} || std.mem.Allocator.Error;

/// The text ends at `[/INST]` after a user turn and at `[/TOOL_RESULTS]` after a tool result,
/// and both already ask for an answer, so `generation_prompt` changes nothing.
///
/// The tool list and the model settings go in front of the first user turn. A system message
/// is written where it stands, but not after a reply, which `mistral-common` refuses. A reasoning field is only valid on an assistant turn.
pub fn render(
    gpa: std.mem.Allocator,
    conversation: Conversation,
    generation_prompt: bool,
) Error![]u8 {
    _ = generation_prompt;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, "<s>");
    var first_user = true;
    var previous: ?Conversation.Role = null;
    for (conversation.messages) |message| {
        defer previous = message.role;
        if (message.role != .assistant and (message.reasoning != null or message.tool_calls.len > 0)) {
            return error.Unsupported;
        }
        switch (message.role) {
            .system => {
                if (previous == .assistant or previous == .tool) return error.Unsupported;
                try out.appendSlice(gpa, "[SYSTEM_PROMPT]");
                try out.appendSlice(gpa, message.content);
                try out.appendSlice(gpa, "[/SYSTEM_PROMPT]");
            },
            .user => {
                if (first_user) {
                    first_user = false;
                    try writeTools(&out, gpa, conversation.tools);
                    try out.appendSlice(gpa, "[MODEL_SETTINGS]{\"reasoning_effort\": \"");
                    try out.appendSlice(gpa, @tagName(conversation.effort orelse .high));
                    try out.appendSlice(gpa, "\"}[/MODEL_SETTINGS]");
                }
                try out.appendSlice(gpa, "[INST]");
                try out.appendSlice(gpa, message.content);
                try out.appendSlice(gpa, "[/INST]");
            },
            .assistant => {
                if (message.reasoning) |thinking| {
                    try out.appendSlice(gpa, "[THINK]");
                    try out.appendSlice(gpa, thinking);
                    try out.appendSlice(gpa, "[/THINK]");
                }
                try out.appendSlice(gpa, message.content);
                for (message.tool_calls) |call| {
                    try out.appendSlice(gpa, "[TOOL_CALLS]");
                    try out.appendSlice(gpa, call.name);
                    try out.appendSlice(gpa, "[ARGS]");
                    const object = try arguments.toObject(gpa, call.arguments);
                    defer gpa.free(object);
                    const spaced = try arguments.python(gpa, object);
                    defer gpa.free(spaced);
                    try out.appendSlice(gpa, spaced);
                }
                try out.appendSlice(gpa, "</s>");
            },
            .tool => {
                try out.appendSlice(gpa, "[TOOL_RESULTS]");
                try out.appendSlice(gpa, message.content);
                try out.appendSlice(gpa, "[/TOOL_RESULTS]");
            },
        }
    }
    return out.toOwnedSlice(gpa);
}

/// One entry is `{"type": "function", "function": {"name", "description", "parameters"}}`,
/// which is the `model_dump` of a `Tool` without `strict`.
fn writeTools(out: *std.ArrayList(u8), gpa: std.mem.Allocator, tools: []const Conversation.Tool) Error!void {
    if (tools.len == 0) return;
    try out.appendSlice(gpa, "[AVAILABLE_TOOLS][");
    for (tools, 0..) |tool, i| {
        if (i > 0) try out.appendSlice(gpa, ", ");
        try out.appendSlice(gpa, "{\"type\": \"function\", \"function\": {\"name\": ");
        try arguments.quote(out, gpa, tool.name);
        try out.appendSlice(gpa, ", \"description\": ");
        try arguments.quote(out, gpa, tool.description orelse "");
        try out.appendSlice(gpa, ", \"parameters\": ");
        const parameters = try arguments.python(gpa, tool.parameters orelse "{}");
        defer gpa.free(parameters);
        try out.appendSlice(gpa, parameters);
        try out.appendSlice(gpa, "}}");
    }
    try out.appendSlice(gpa, "][/AVAILABLE_TOOLS]");
}
