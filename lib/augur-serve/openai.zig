//! The OpenAI chat completions dialect.
//!
//! Requests are read out of a parsed `std.json.Value` rather than into a typed struct, because
//! a harness sends plenty of fields we do not implement and a strict decode would reject the
//! whole request over one of them.

const std = @import("std");
const chat = @import("augur-chat");
const arguments = @import("arguments.zig");

const Conversation = chat.Conversation;

pub const Error = error{ OutOfMemory, Invalid };

pub const Options = @import("options.zig").Options;

/// Owns the conversation it hands out. Keep it alive for as long as the request runs.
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

    const raw = root.get("messages") orelse return error.Invalid;
    if (raw != .array) return error.Invalid;

    var messages: std.ArrayList(Conversation.Message) = .empty;
    for (raw.array.items) |item| {
        if (item != .object) return error.Invalid;
        try messages.append(alloc, try readMessage(alloc, item.object));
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
            .include_usage = wantsUsage(root),
            .thinking = thinking,
            .stop = try readStops(alloc, root, "stop"),
            .temperature = floatOf(root, "temperature"),
            .seed = try requestSeed(root),
            .max_thinking_tokens = try thinkingLimit(root),
            .top_p = floatOf(root, "top_p"),
            .min_p = floatOf(root, "min_p"),
            .top_k = intOf(usize, root, "top_k"),
            .max_tokens = intOf(u32, root, "max_tokens") orelse
                intOf(u32, root, "max_completion_tokens"),
        },
    };
}

fn wantsUsage(root: std.json.ObjectMap) bool {
    const value = root.get("stream_options") orelse return false;
    if (value != .object) return false;
    return boolOf(value.object, "include_usage") orelse false;
}

fn readMessage(alloc: std.mem.Allocator, object: std.json.ObjectMap) Error!Conversation.Message {
    const role_text = stringOf(object, "role") orelse return error.Invalid;
    const role = std.meta.stringToEnum(Conversation.Role, role_text) orelse
        if (std.mem.eql(u8, role_text, "developer")) Conversation.Role.system else return error.Invalid;

    var calls: std.ArrayList(Conversation.ToolCall) = .empty;
    if (object.get("tool_calls")) |value| {
        if (value == .array) {
            for (value.array.items) |item| {
                if (item != .object) continue;
                try calls.append(alloc, try readToolCall(alloc, item.object));
            }
        }
    }

    return .{
        .role = role,
        .content = try readContent(alloc, object),
        .reasoning = stringOf(object, "reasoning_content") orelse stringOf(object, "reasoning"),
        .tool_calls = try calls.toOwnedSlice(alloc),
        .tool_call_id = stringOf(object, "tool_call_id"),
    };
}

/// Content is either a string or a list of parts. Only the text parts are kept, because the
/// model this serves has no vision tower wired up yet.
fn readContent(alloc: std.mem.Allocator, object: std.json.ObjectMap) Error![]const u8 {
    const value = object.get("content") orelse return "";
    switch (value) {
        .string => |text| return text,
        .null => return "",
        .array => |parts| {
            var out: std.ArrayList(u8) = .empty;
            for (parts.items) |part| {
                if (part != .object) continue;
                if (stringOf(part.object, "text")) |text| try out.appendSlice(alloc, text);
            }
            return out.toOwnedSlice(alloc);
        },
        else => return error.Invalid,
    }
}

fn readToolCall(alloc: std.mem.Allocator, object: std.json.ObjectMap) Error!Conversation.ToolCall {
    const function = object.get("function") orelse return error.Invalid;
    if (function != .object) return error.Invalid;

    const name = stringOf(function.object, "name") orelse return error.Invalid;
    var pairs: []const Conversation.ToolCall.Argument = &.{};
    if (function.object.get("arguments")) |value| {
        switch (value) {
            // Both shapes turn up: the spec says a JSON string, some clients send the object.
            .string => |text| {
                if (text.len > 0) {
                    var inner = std.json.parseFromSlice(std.json.Value, alloc, text, .{}) catch
                        return error.Invalid;
                    defer inner.deinit();
                    if (inner.value == .object) pairs = try arguments.fromObject(alloc, inner.value.object);
                }
            },
            .object => |inner| pairs = try arguments.fromObject(alloc, inner),
            else => {},
        }
    }

    return .{
        .id = stringOf(object, "id") orelse "",
        .name = name,
        .arguments = pairs,
    };
}

fn readTool(alloc: std.mem.Allocator, object: std.json.ObjectMap) Error!?Conversation.Tool {
    const function = object.get("function") orelse return null;
    if (function != .object) return null;
    const name = stringOf(function.object, "name") orelse return null;

    var schema: ?[]const u8 = null;
    if (function.object.get("parameters")) |value| {
        if (value != .null) {
            schema = std.json.Stringify.valueAlloc(alloc, value, .{}) catch return error.OutOfMemory;
        }
    }

    return .{
        .name = name,
        .description = stringOf(function.object, "description"),
        .parameters = schema,
    };
}

/// Reasoning is off for `enable_thinking: false`, also inside `chat_template_kwargs`, and for
/// `reasoning_effort: "none"`.
fn readThinking(root: std.json.ObjectMap) bool {
    if (boolOf(root, "enable_thinking")) |flag| return flag;
    if (root.get("chat_template_kwargs")) |kwargs| {
        if (kwargs == .object) {
            if (boolOf(kwargs.object, "enable_thinking")) |flag| return flag;
        }
    }
    const text = stringOf(root, "reasoning_effort") orelse return true;
    return !std.mem.eql(u8, text, "none");
}

/// `medium` has no level of its own in the templates, so it takes the one above it.
fn readEffort(root: std.json.ObjectMap) ?Conversation.Effort {
    const text = stringOf(root, "reasoning_effort") orelse return null;
    if (std.mem.eql(u8, text, "medium")) return .high;
    return std.meta.stringToEnum(Conversation.Effort, text);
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

/// Reads a stop sequence field, which both dialects allow to be one string or a list of
/// them. Anything that is not a string is passed over rather than refused, because a caller
/// sending a stray null should still get its reply.
pub fn readStops(
    alloc: std.mem.Allocator,
    root: std.json.ObjectMap,
    name: []const u8,
) Error![]const []const u8 {
    const value = root.get(name) orelse return &.{};
    switch (value) {
        .string => |text| {
            const one = try alloc.alloc([]const u8, 1);
            one[0] = text;
            return one;
        },
        .array => |items| {
            var out: std.ArrayList([]const u8) = .empty;
            for (items.items) |item| {
                if (item == .string and item.string.len > 0) try out.append(alloc, item.string);
            }
            return out.toOwnedSlice(alloc);
        },
        else => return &.{},
    }
}

pub const Finish = enum {
    stop,
    length,
    tool_calls,

    pub fn label(self: Finish) []const u8 {
        return switch (self) {
            .stop => "stop",
            .length => "length",
            .tool_calls => "tool_calls",
        };
    }
};

pub const Usage = struct {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    prompt_tokens_details: PromptDetails = .{},
    completion_tokens_details: CompletionDetails = .{},

    /// `cached_tokens` are the prompt tokens the engine did not have to read again. They are
    /// a part of `prompt_tokens`.
    pub const PromptDetails = struct { cached_tokens: u32 = 0 };

    /// `reasoning_tokens` are the tokens between the marks of the thought. They are a part of
    /// `completion_tokens`.
    pub const CompletionDetails = struct { reasoning_tokens: u32 = 0 };

    pub fn init(prompt: u32, cached: u32, completed: u32, thought: u32) Usage {
        return .{
            .prompt_tokens = prompt,
            .completion_tokens = completed,
            .total_tokens = prompt + completed,
            .prompt_tokens_details = .{ .cached_tokens = cached },
            .completion_tokens_details = .{ .reasoning_tokens = thought },
        };
    }
};

/// Timing of one reply, with the field names `llama.cpp` clients already read. `predicted_ms`
/// runs from the first token to the last, so `predicted_per_second` counts `predicted_n - 1`
/// tokens.
pub const Timings = struct {
    cache_n: u32,
    prompt_n: u32,
    prompt_ms: f64,
    predicted_n: u32,
    predicted_ms: f64,
    predicted_per_token_ms: f64,
    predicted_per_second: f64,
};

const Function = struct {
    name: []const u8,
    arguments: []const u8,
};

const Call = struct {
    index: usize,
    id: []const u8,
    type: []const u8 = "function",
    function: Function,
};

/// Writes the calls as the API reports them, with the arguments as a JSON string.
fn renderCalls(gpa: std.mem.Allocator, calls: []const Conversation.ToolCall) Error![]Call {
    const out = try gpa.alloc(Call, calls.len);
    errdefer gpa.free(out);
    for (out, calls, 0..) |*dst, call, i| {
        dst.* = .{
            .index = i,
            .id = call.id,
            .function = .{
                .name = call.name,
                .arguments = try arguments.toObject(gpa, call.arguments),
            },
        };
    }
    return out;
}

fn freeCalls(gpa: std.mem.Allocator, calls: []Call) void {
    for (calls) |call| gpa.free(call.function.arguments);
    gpa.free(calls);
}

/// Null fields are left out rather than sent as null, so `reasoning_content` and `tool_calls`
/// only appear when there is something to report. `content` is the exception: it is always a
/// string, empty when the turn was only a tool call, because a client that concatenates
/// content should not have to handle a missing key.
const json_options: std.json.Stringify.Options = .{ .emit_null_optional_fields = false };

/// An object with no fields. A bare `.{}` is an empty tuple and would serialise as `[]`.
const Empty = struct {};

fn toJson(gpa: std.mem.Allocator, value: anytype) Error![]u8 {
    return std.json.Stringify.valueAlloc(gpa, value, json_options) catch error.OutOfMemory;
}

/// A whole completion, for a request that did not ask to stream.
pub fn completion(
    gpa: std.mem.Allocator,
    id: []const u8,
    model: []const u8,
    created: i64,
    answer: chat.Reply,
    finish: Finish,
    usage: Usage,
    timings: ?Timings,
) Error![]u8 {
    const calls = try renderCalls(gpa, answer.tool_calls);
    defer freeCalls(gpa, calls);

    return toJson(gpa, .{
        .id = id,
        .object = "chat.completion",
        .created = created,
        .model = model,
        .choices = .{.{
            .index = 0,
            .message = .{
                .role = "assistant",
                .content = answer.content,
                .reasoning_content = answer.reasoning,
                .tool_calls = if (calls.len == 0) null else calls,
            },
            .finish_reason = finish.label(),
        }},
        .usage = usage,
        .timings = timings,
    });
}

/// One piece of a streamed reply. Exactly one of the fields is set per chunk.
pub const Delta = union(enum) {
    reasoning: []const u8,
    content: []const u8,
    tool_calls: []const Conversation.ToolCall,
    /// Closes the stream, carrying the reason it stopped.
    finish: Finish,
    /// Opens the stream, so a client sees the role before any text.
    role,
    /// The token counts, sent last and without a choice.
    usage: Usage,
};

pub fn chunk(
    gpa: std.mem.Allocator,
    id: []const u8,
    model: []const u8,
    created: i64,
    delta: Delta,
) Error![]u8 {
    const head = .{
        .id = id,
        .object = "chat.completion.chunk",
        .created = created,
        .model = model,
    };

    switch (delta) {
        .role => return toJson(gpa, .{
            .id = head.id,
            .object = head.object,
            .created = head.created,
            .model = head.model,
            .choices = .{.{
                .index = 0,
                .delta = .{ .role = "assistant" },
                .finish_reason = @as(?[]const u8, null),
            }},
        }),
        .content => |text| return toJson(gpa, .{
            .id = head.id,
            .object = head.object,
            .created = head.created,
            .model = head.model,
            .choices = .{.{
                .index = 0,
                .delta = .{ .content = text },
                .finish_reason = @as(?[]const u8, null),
            }},
        }),
        .reasoning => |text| return toJson(gpa, .{
            .id = head.id,
            .object = head.object,
            .created = head.created,
            .model = head.model,
            .choices = .{.{
                .index = 0,
                .delta = .{ .reasoning_content = text },
                .finish_reason = @as(?[]const u8, null),
            }},
        }),
        .tool_calls => |calls| {
            const rendered = try renderCalls(gpa, calls);
            defer freeCalls(gpa, rendered);
            return toJson(gpa, .{
                .id = head.id,
                .object = head.object,
                .created = head.created,
                .model = head.model,
                .choices = .{.{
                    .index = 0,
                    .delta = .{ .tool_calls = rendered },
                    .finish_reason = @as(?[]const u8, null),
                }},
            });
        },
        .finish => |reason| return toJson(gpa, .{
            .id = head.id,
            .object = head.object,
            .created = head.created,
            .model = head.model,
            .choices = .{.{
                .index = 0,
                .delta = Empty{},
                .finish_reason = reason.label(),
            }},
        }),
        .usage => |usage| return toJson(gpa, .{
            .id = head.id,
            .object = head.object,
            .created = head.created,
            .model = head.model,
            .choices = [0]Empty{},
            .usage = usage,
        }),
    }
}

pub fn models(gpa: std.mem.Allocator, ids: []const []const u8, created: i64) Error![]u8 {
    const Entry = struct {
        id: []const u8,
        object: []const u8 = "model",
        created: i64,
        owned_by: []const u8 = "augur",
    };
    const data = try gpa.alloc(Entry, ids.len);
    defer gpa.free(data);
    for (data, ids) |*entry, id| entry.* = .{ .id = id, .created = created };
    return toJson(gpa, .{ .object = "list", .data = data });
}

pub fn errorBody(gpa: std.mem.Allocator, message: []const u8, kind: []const u8) Error![]u8 {
    return toJson(gpa, .{ .@"error" = .{
        .message = message,
        .type = kind,
    } });
}

fn requestSeed(root: std.json.ObjectMap) Error!?u64 {
    const value = root.get("seed") orelse return null;
    return switch (value) {
        .null => null,
        .integer => |x| @bitCast(x),
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch return error.Invalid,
        else => error.Invalid,
    };
}

fn thinkingLimit(root: std.json.ObjectMap) Error!?u32 {
    const value = root.get("max_thinking_tokens") orelse return null;
    if (value == .null) return null;
    return intOf(u32, root, "max_thinking_tokens") orelse error.Invalid;
}

test "OpenAI request seed and thinking limit are optional integers" {
    const a = std.testing.allocator;
    const start = "{\"messages\":[],";
    var zero = try parseRequest(a, start ++ "\"seed\":0,\"max_thinking_tokens\":0}");
    defer zero.deinit();
    try std.testing.expectEqual(0, zero.options.seed.?);
    try std.testing.expectEqual(0, zero.options.max_thinking_tokens.?);
    var absent = try parseRequest(a, start ++ "\"seed\":null,\"max_thinking_tokens\":null}");
    defer absent.deinit();
    try std.testing.expectEqual(null, absent.options.seed);
    try std.testing.expectEqual(null, absent.options.max_thinking_tokens);
    var signed = try parseRequest(a, start ++ "\"seed\":-1}");
    defer signed.deinit();
    try std.testing.expectEqual(std.math.maxInt(u64), signed.options.seed.?);
    inline for (.{ "\"seed\":0.5", "\"seed\":\"1\"", "\"seed\":18446744073709551616", "\"max_thinking_tokens\":-1", "\"max_thinking_tokens\":4294967296" }) |part|
        try std.testing.expectError(error.Invalid, parseRequest(a, start ++ part ++ "}"));
}
