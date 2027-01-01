//! The Anthropic messages dialect.
//!
//! It differs from the OpenAI one in more than field names. The system prompt is top level
//! rather than a message, a tool result is a block inside a USER message rather than its own
//! role, and a reply is a list of typed blocks rather than one string plus a call list. One
//! API message can therefore become several conversation messages.

const std = @import("std");
const openai = @import("openai.zig");
const chat = @import("augur-chat");
const arguments = @import("arguments.zig");

const Conversation = chat.Conversation;

pub const Error = error{ OutOfMemory, Invalid };

pub const Options = @import("options.zig").Options;

pub const Request = struct {
    arena: std.heap.ArenaAllocator,
    parsed: std.json.Parsed(std.json.Value),
    conversation: Conversation,
    options: Options,

    pub fn deinit(self: *Request) void {
        self.parsed.deinit();
        self.arena.deinit();
        self.* = undefined;
    }
};

pub fn parseRequest(gpa: std.mem.Allocator, body: []const u8) Error!Request {
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, body, .{}) catch return error.Invalid;
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.Invalid;
    const root = parsed.value.object;

    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    var messages: std.ArrayList(Conversation.Message) = .empty;

    if (root.get("system")) |value| {
        const text = try flatten(alloc, value);
        if (text.len > 0) try messages.append(alloc, .{ .role = .system, .content = text });
    }

    const raw = root.get("messages") orelse return error.Invalid;
    if (raw != .array) return error.Invalid;
    for (raw.array.items) |item| {
        if (item != .object) return error.Invalid;
        try readMessage(alloc, item.object, &messages);
    }

    var tools: std.ArrayList(Conversation.Tool) = .empty;
    if (root.get("tools")) |value| {
        if (value == .array) {
            for (value.array.items) |item| {
                if (item != .object) continue;
                if (try readTool(alloc, item.object)) |tool| try tools.append(alloc, tool);
            }
        }
    }

    const thinking = readThinking(root);
    return .{
        .arena = arena,
        .parsed = parsed,
        .conversation = .{
            .messages = try messages.toOwnedSlice(alloc),
            .tools = try tools.toOwnedSlice(alloc),
            .effort = readEffort(root),
            .thinking = thinking,
        },
        .options = .{
            .model = stringOf(root, "model") orelse "",
            .stream = boolOf(root, "stream") orelse false,
            .thinking = thinking,
            .stop = try openai.readStops(alloc, root, "stop_sequences"),
            .temperature = floatOf(root, "temperature"),
            .top_p = floatOf(root, "top_p"),
            .top_k = intOf(usize, root, "top_k"),
            .max_tokens = intOf(u32, root, "max_tokens"),
        },
    };
}

/// A user turn holding tool results becomes the results first and then any text, which is the
/// order the template wants: an observation block closes before the next user turn opens.
fn readMessage(
    alloc: std.mem.Allocator,
    object: std.json.ObjectMap,
    out: *std.ArrayList(Conversation.Message),
) Error!void {
    const role_text = stringOf(object, "role") orelse return error.Invalid;
    const role = std.meta.stringToEnum(Conversation.Role, role_text) orelse return error.Invalid;
    if (role == .tool) return error.Invalid;

    const content = object.get("content") orelse return error.Invalid;
    if (content == .string) {
        try out.append(alloc, .{ .role = role, .content = content.string });
        return;
    }
    if (content != .array) return error.Invalid;

    var text: std.ArrayList(u8) = .empty;
    var reasoning: std.ArrayList(u8) = .empty;
    var calls: std.ArrayList(Conversation.ToolCall) = .empty;

    for (content.array.items) |block| {
        if (block != .object) continue;
        const kind = stringOf(block.object, "type") orelse continue;

        if (std.mem.eql(u8, kind, "text")) {
            if (stringOf(block.object, "text")) |piece| try text.appendSlice(alloc, piece);
        } else if (std.mem.eql(u8, kind, "thinking")) {
            if (stringOf(block.object, "thinking")) |piece| try reasoning.appendSlice(alloc, piece);
        } else if (std.mem.eql(u8, kind, "tool_use")) {
            try calls.append(alloc, try readToolUse(alloc, block.object));
        } else if (std.mem.eql(u8, kind, "tool_result")) {
            try out.append(alloc, .{
                .role = .tool,
                .tool_call_id = stringOf(block.object, "tool_use_id"),
                .content = try flatten(alloc, block.object.get("content") orelse .null),
            });
        }
    }

    if (text.items.len == 0 and reasoning.items.len == 0 and calls.items.len == 0) return;
    try out.append(alloc, .{
        .role = role,
        .content = try text.toOwnedSlice(alloc),
        .reasoning = if (reasoning.items.len == 0) null else try reasoning.toOwnedSlice(alloc),
        .tool_calls = try calls.toOwnedSlice(alloc),
    });
}

/// Reduces a string, a block list or a missing value to plain text. Used for the system
/// prompt and for a tool result, both of which accept either shape.
fn flatten(alloc: std.mem.Allocator, value: std.json.Value) Error![]const u8 {
    switch (value) {
        .string => |text| return text,
        .null => return "",
        .array => |items| {
            var out: std.ArrayList(u8) = .empty;
            for (items.items) |item| {
                switch (item) {
                    .string => |text| try out.appendSlice(alloc, text),
                    .object => |object| {
                        if (stringOf(object, "text")) |text| try out.appendSlice(alloc, text);
                    },
                    else => {},
                }
            }
            return out.toOwnedSlice(alloc);
        },
        else => return "",
    }
}

fn readToolUse(alloc: std.mem.Allocator, object: std.json.ObjectMap) Error!Conversation.ToolCall {
    const name = stringOf(object, "name") orelse return error.Invalid;
    var pairs: []const Conversation.ToolCall.Argument = &.{};
    if (object.get("input")) |value| {
        if (value == .object) pairs = try arguments.fromObject(alloc, value.object);
    }
    return .{
        .id = stringOf(object, "id") orelse "",
        .name = name,
        .arguments = pairs,
    };
}

fn readTool(alloc: std.mem.Allocator, object: std.json.ObjectMap) Error!?Conversation.Tool {
    const name = stringOf(object, "name") orelse return null;
    var schema: ?[]const u8 = null;
    if (object.get("input_schema")) |value| {
        if (value != .null) {
            schema = std.json.Stringify.valueAlloc(alloc, value, .{}) catch return error.OutOfMemory;
        }
    }
    return .{
        .name = name,
        .description = stringOf(object, "description"),
        .parameters = schema,
    };
}

/// A model with a switch for reasoning turns it off for a disabled thinking block.
fn readThinking(root: std.json.ObjectMap) bool {
    const thinking = root.get("thinking") orelse return true;
    if (thinking != .object) return true;
    const kind = stringOf(thinking.object, "type") orelse return true;
    return !std.mem.eql(u8, kind, "disabled");
}

/// This model always reasons, so a disabled thinking block cannot be honoured exactly. The
/// nearest the template offers is its lowest effort.
fn readEffort(root: std.json.ObjectMap) ?Conversation.Effort {
    const thinking = root.get("thinking") orelse return null;
    if (thinking != .object) return null;
    const kind = stringOf(thinking.object, "type") orelse return null;
    if (std.mem.eql(u8, kind, "disabled")) return .low;
    return null;
}

fn stringOf(object: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const value = object.get(key) orelse return null;
    return switch (value) {
        .string => |text| text,
        else => null,
    };
}

fn boolOf(object: std.json.ObjectMap, key: []const u8) ?bool {
    const value = object.get(key) orelse return null;
    return switch (value) {
        .bool => |flag| flag,
        else => null,
    };
}

fn floatOf(object: std.json.ObjectMap, key: []const u8) ?f32 {
    const value = object.get(key) orelse return null;
    return switch (value) {
        .float => |x| @floatCast(x),
        .integer => |x| @floatFromInt(x),
        else => null,
    };
}

fn intOf(comptime T: type, object: std.json.ObjectMap, key: []const u8) ?T {
    const value = object.get(key) orelse return null;
    return switch (value) {
        .integer => |x| if (x < 0) null else std.math.cast(T, x),
        else => null,
    };
}

pub const Stop = enum {
    end_turn,
    max_tokens,
    tool_use,
    stop_sequence,

    pub fn label(self: Stop) []const u8 {
        return switch (self) {
            .end_turn => "end_turn",
            .max_tokens => "max_tokens",
            .tool_use => "tool_use",
            .stop_sequence => "stop_sequence",
        };
    }
};

/// The API keeps cached tokens out of `input_tokens`, so the whole prompt is the sum of the
/// three input counts. No tokens are billed for writing the cache, so that count stays zero.
pub const Usage = struct {
    input_tokens: u32,
    cache_creation_input_tokens: u32 = 0,
    cache_read_input_tokens: u32 = 0,
    output_tokens: u32,

    pub fn init(prompt: u32, cached: u32, output: u32) Usage {
        return .{ .input_tokens = prompt - cached, .cache_read_input_tokens = cached, .output_tokens = output };
    }
};

/// Which kind of content block a streamed event belongs to.
pub const Block = enum {
    thinking,
    text,
    tool_use,
};

const json_options: std.json.Stringify.Options = .{ .emit_null_optional_fields = false };

/// Keeps null fields. The message events carry `stop_reason` and `stop_sequence` whether or
/// not they have a value, and a client reading them should not have to tell absent from null.
const json_with_nulls: std.json.Stringify.Options = .{};

fn toJsonAll(gpa: std.mem.Allocator, value: anytype) Error![]u8 {
    return std.json.Stringify.valueAlloc(gpa, value, json_with_nulls) catch error.OutOfMemory;
}

fn toJson(gpa: std.mem.Allocator, value: anytype) Error![]u8 {
    return std.json.Stringify.valueAlloc(gpa, value, json_options) catch error.OutOfMemory;
}

/// A whole message, for a request that did not ask to stream. The blocks are built by hand
/// because they are a list of differing shapes, which no single Zig struct describes.
pub fn message(
    gpa: std.mem.Allocator,
    id: []const u8,
    model: []const u8,
    answer: chat.Reply,
    stop: Stop,
    usage: Usage,
) Error![]u8 {
    var blocks: std.ArrayList(u8) = .empty;
    defer blocks.deinit(gpa);

    try blocks.append(gpa, '[');
    var first = true;

    if (answer.reasoning) |text| {
        try comma(&blocks, gpa, &first);
        const piece = try toJson(gpa, .{ .type = "thinking", .thinking = text });
        defer gpa.free(piece);
        try blocks.appendSlice(gpa, piece);
    }
    if (answer.content.len > 0) {
        try comma(&blocks, gpa, &first);
        const piece = try toJson(gpa, .{ .type = "text", .text = answer.content });
        defer gpa.free(piece);
        try blocks.appendSlice(gpa, piece);
    }
    for (answer.tool_calls) |call| {
        try comma(&blocks, gpa, &first);
        const piece = try toolUseJson(gpa, call);
        defer gpa.free(piece);
        try blocks.appendSlice(gpa, piece);
    }
    try blocks.append(gpa, ']');

    const head = try toJson(gpa, .{
        .id = id,
        .type = "message",
        .role = "assistant",
        .model = model,
        .stop_reason = stop.label(),
        .stop_sequence = @as(?[]const u8, null),
        .usage = usage,
    });
    defer gpa.free(head);

    // The block list is spliced in rather than built as a value, so the head stays typed.
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, head[0 .. head.len - 1]);
    try out.appendSlice(gpa, ",\"content\":");
    try out.appendSlice(gpa, blocks.items);
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

fn comma(out: *std.ArrayList(u8), gpa: std.mem.Allocator, first: *bool) Error!void {
    if (first.*) {
        first.* = false;
        return;
    }
    try out.append(gpa, ',');
}

fn toolUseJson(gpa: std.mem.Allocator, call: Conversation.ToolCall) Error![]u8 {
    const input = try arguments.toObject(gpa, call.arguments);
    defer gpa.free(input);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const head = try toJson(gpa, .{
        .type = "tool_use",
        .id = call.id,
        .name = call.name,
    });
    defer gpa.free(head);

    try out.appendSlice(gpa, head[0 .. head.len - 1]);
    try out.appendSlice(gpa, ",\"input\":");
    try out.appendSlice(gpa, input);
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

pub fn messageStart(
    gpa: std.mem.Allocator,
    id: []const u8,
    model: []const u8,
    usage: Usage,
) Error![]u8 {
    return toJsonAll(gpa, .{
        .type = "message_start",
        .message = .{
            .id = id,
            .type = "message",
            .role = "assistant",
            .model = model,
            .content = [0]Empty{},
            .stop_reason = @as(?[]const u8, null),
            .stop_sequence = @as(?[]const u8, null),
            .usage = usage,
        },
    });
}

/// Opens a block. A tool use block announces its id and name here and its input arrives as a
/// delta, which is what the protocol expects even when the whole call is known at once.
pub fn blockStart(
    gpa: std.mem.Allocator,
    index: usize,
    kind: Block,
    call: ?Conversation.ToolCall,
) Error![]u8 {
    return switch (kind) {
        .thinking => toJson(gpa, .{
            .type = "content_block_start",
            .index = index,
            .content_block = .{ .type = "thinking", .thinking = "" },
        }),
        .text => toJson(gpa, .{
            .type = "content_block_start",
            .index = index,
            .content_block = .{ .type = "text", .text = "" },
        }),
        .tool_use => {
            const use = call orelse return error.Invalid;
            return toJson(gpa, .{
                .type = "content_block_start",
                .index = index,
                .content_block = .{
                    .type = "tool_use",
                    .id = use.id,
                    .name = use.name,
                    .input = Empty{},
                },
            });
        },
    };
}

const Empty = struct {};

pub fn blockDelta(
    gpa: std.mem.Allocator,
    index: usize,
    kind: Block,
    text: []const u8,
) Error![]u8 {
    return switch (kind) {
        .thinking => toJson(gpa, .{
            .type = "content_block_delta",
            .index = index,
            .delta = .{ .type = "thinking_delta", .thinking = text },
        }),
        .text => toJson(gpa, .{
            .type = "content_block_delta",
            .index = index,
            .delta = .{ .type = "text_delta", .text = text },
        }),
        .tool_use => toJson(gpa, .{
            .type = "content_block_delta",
            .index = index,
            .delta = .{ .type = "input_json_delta", .partial_json = text },
        }),
    };
}

pub fn blockStop(gpa: std.mem.Allocator, index: usize) Error![]u8 {
    return toJson(gpa, .{ .type = "content_block_stop", .index = index });
}

pub fn messageDelta(gpa: std.mem.Allocator, stop: Stop, output_tokens: u32) Error![]u8 {
    return toJsonAll(gpa, .{
        .type = "message_delta",
        .delta = .{
            .stop_reason = stop.label(),
            .stop_sequence = @as(?[]const u8, null),
        },
        .usage = .{ .output_tokens = output_tokens },
    });
}

pub fn messageStop(gpa: std.mem.Allocator) Error![]u8 {
    return toJson(gpa, .{ .type = "message_stop" });
}

pub fn errorBody(gpa: std.mem.Allocator, text: []const u8, kind: []const u8) Error![]u8 {
    return toJson(gpa, .{
        .type = "error",
        .@"error" = .{ .type = kind, .message = text },
    });
}
