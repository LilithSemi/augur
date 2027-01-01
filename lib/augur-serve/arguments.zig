//! Converting tool call arguments between the HTTP shape and the model's shape.
//!
//! The HTTP APIs carry arguments as one JSON object, and the model writes them as a list of
//! key and value pairs. The template's rule for a value is
//! `{{ v | tojson if v is not string else v }}`, so a string goes in unquoted and everything
//! else goes in as JSON. These two functions are that rule and its inverse.

const std = @import("std");
const chat = @import("augur-chat");
const Conversation = chat.Conversation;

pub const Error = error{OutOfMemory};

const Argument = Conversation.ToolCall.Argument;

/// Turns a parsed JSON arguments object into pairs. A string value keeps its text; anything
/// else is written back out as JSON.
pub fn fromObject(arena: std.mem.Allocator, object: std.json.ObjectMap) Error![]Argument {
    return chat.arguments.fromObject(arena, object);
}

/// Writes pairs back as one JSON object, which is how both APIs report a call.
pub fn toObject(gpa: std.mem.Allocator, pairs: []const Argument) Error![]u8 {
    return chat.arguments.toObject(gpa, pairs);
}
