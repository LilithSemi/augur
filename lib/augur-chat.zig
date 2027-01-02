const std = @import("std");

pub const Conversation = @import("augur-chat/Conversation.zig");
pub const template = @import("augur-chat/template.zig");
pub const template_nemo = @import("augur-chat/template_nemo.zig");
pub const template_nemo_test = @import("augur-chat/template_nemo_test.zig");
pub const template_deepseek = @import("augur-chat/template_deepseek.zig");
pub const template_qwen = @import("augur-chat/template_qwen.zig");
pub const template_llama3 = @import("augur-chat/template_llama3.zig");
pub const stream = @import("augur-chat/stream.zig");
pub const reply = @import("augur-chat/reply.zig");
pub const stop = @import("augur-chat/stop.zig");

pub const Message = Conversation.Message;
pub const arguments = @import("augur-chat/arguments.zig");
pub const Role = Conversation.Role;
pub const Tool = Conversation.Tool;
pub const ToolCall = Conversation.ToolCall;
pub const Effort = Conversation.Effort;
pub const Reply = reply.Reply;

test {
    _ = Conversation;
    _ = arguments;
    _ = template_deepseek;
    _ = @import("augur-chat/template_qwen_test.zig");
    _ = @import("augur-chat/template_llama3_test.zig");
    _ = @import("augur-chat/template_test.zig");
    _ = @import("augur-chat/template_nemo_test.zig");
    _ = @import("augur-chat/stream_test.zig");
    _ = @import("augur-chat/reply_test.zig");
    _ = @import("augur-chat/stop_test.zig");
}
