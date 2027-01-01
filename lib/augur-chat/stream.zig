//! Turns generated text into events as it arrives, for a streaming response.
//!
//! A reply opens inside a `<think>` block and may contain tool calls, so raw token text cannot
//! go straight to the client. The scanner holds back any trailing text that could still turn
//! out to be the start of a marker, which is what stops half of a `<tool_call>` from being
//! streamed as content and then contradicted.

const std = @import("std");
const Conversation = @import("Conversation.zig");
const json_args = @import("arguments.zig");

pub const Error = error{OutOfMemory};

pub const think_end = "</think>";
const call_open = "<tool_call>";
const call_close = "</tool_call>";
const key_open = "<arg_key>";
const key_close = "</arg_key>";
const value_open = "<arg_value>";
const value_close = "</arg_value>";
const think_open_mistral = "[THINK]";
const think_close_mistral = "[/THINK]";
const calls_mistral = "[TOOL_CALLS]";
const args_mistral = "[ARGS]";
const calls_open_dsml = "<｜DSML｜ calls>";
const calls_close_dsml = "</｜DSML｜ calls>";
const call_open_dsml = "<｜DSML｜ invoke name=\"";
const call_close_dsml = "</｜DSML｜ invoke>";
const value_open_dsml = "<｜DSML｜ parameter name=\"";
const value_close_dsml = "</｜DSML｜ parameter>";

/// The markup a model writes its reasoning and tool calls in.
pub const Dialect = enum {
    /// `</think>` and `<tool_call>` blocks.
    glm,
    /// `[THINK]` blocks and `[TOOL_CALLS]name[ARGS]{...}` calls, as `mistral-common` writes them.
    mistral,
    /// `</think>` and a `<｜DSML｜ calls>` block that can hold several calls.
    deepseek,
};

/// Text belongs to the reasoning block until `</think>`, and to the reply after it.
pub const Event = union(enum) {
    reasoning: []const u8,
    content: []const u8,
    tool_call: Conversation.ToolCall,
};

pub const Scanner = struct {
    gpa: std.mem.Allocator,
    pending: std.ArrayList(u8),
    /// Backs the strings of completed calls, which live until `deinit`.
    calls: std.heap.ArenaAllocator,
    phase: Phase,
    dialect: Dialect = .glm,
    /// Whitespace that ended the reasoning text so far, kept back until more text shows it is not
    /// the end. Only the Mistral dialect uses it.
    held_reasoning: std.ArrayList(u8) = .empty,
    /// Whitespace that opened the reply, dropped if a tool call follows with nothing else.
    held_content: std.ArrayList(u8) = .empty,
    content_seen: bool = false,

    const Phase = enum { reasoning, content, calls };

    pub fn init(gpa: std.mem.Allocator) Scanner {
        return .{
            .gpa = gpa,
            .pending = .empty,
            .calls = .init(gpa),
            .phase = .reasoning,
        };
    }

    pub fn deinit(self: *Scanner) void {
        self.pending.deinit(self.gpa);
        self.held_reasoning.deinit(self.gpa);
        self.held_content.deinit(self.gpa);
        self.calls.deinit();
        self.* = undefined;
    }

    pub fn push(self: *Scanner, text: []const u8) Error!void {
        try self.pending.appendSlice(self.gpa, text);
    }

    /// Returns the next event, or null when nothing more can be decided without more text.
    /// Each event borrows from the scanner, so use it before the next call.
    ///
    /// A tool call is recognised in either phase. The template only ever puts one after
    /// `</think>`, but a model that calls a tool while still reasoning should not have the
    /// markup reported as prose.
    pub fn next(self: *Scanner) Error!?Event {
        if (self.dialect == .mistral) return self.nextMistral();
        if (self.dialect == .deepseek) return self.nextDeepseek();
        while (true) {
            const items = self.pending.items;
            if (items.len == 0) return null;

            if (std.mem.startsWith(u8, items, call_open)) {
                const close = std.mem.indexOf(u8, items, call_close) orelse return null;
                const call = try self.parseCall(items[call_open.len..close]);
                _ = try self.take(0, close + call_close.len);
                return .{ .tool_call = call };
            }

            if (self.phase == .reasoning and std.mem.startsWith(u8, items, think_end)) {
                _ = try self.take(0, think_end.len);
                self.phase = .content;
                continue;
            }

            var cut = items.len;
            if (std.mem.indexOf(u8, items, call_open)) |at| cut = @min(cut, at);
            if (self.phase == .reasoning) {
                if (std.mem.indexOf(u8, items, think_end)) |at| cut = @min(cut, at);
            }
            if (cut == items.len) cut = self.decidable();
            if (cut == 0) return null;

            const text = try self.take(cut, cut);
            return switch (self.phase) {
                .reasoning => .{ .reasoning = text },
                .content, .calls => .{ .content = text },
            };
        }
    }

    /// The DeepSeek dialect. The line breaks in front of a calls block belong to the block.
    fn nextDeepseek(self: *Scanner) Error!?Event {
        while (true) {
            const items = self.pending.items;
            if (items.len == 0) return null;

            if (self.phase == .calls) {
                const rest = std.mem.trimStart(u8, items, " \r\n");
                const skipped = items.len - rest.len;
                if (std.mem.startsWith(u8, rest, calls_close_dsml)) {
                    _ = try self.take(0, skipped + calls_close_dsml.len);
                    self.phase = .content;
                    continue;
                }
                if (std.mem.startsWith(u8, rest, call_open_dsml)) {
                    const close = std.mem.indexOf(u8, rest, call_close_dsml) orelse return null;
                    const call = try self.parseDeepseekCall(rest[call_open_dsml.len..close]);
                    _ = try self.take(0, skipped + close + call_close_dsml.len);
                    return .{ .tool_call = call };
                }
                if (std.mem.startsWith(u8, calls_close_dsml, rest) or std.mem.startsWith(u8, call_open_dsml, rest)) return null;
                self.phase = .content;
                continue;
            }

            const lead = items.len - std.mem.trimStart(u8, items, "\r\n").len;
            if (std.mem.startsWith(u8, items[lead..], calls_open_dsml)) {
                _ = try self.take(0, lead + calls_open_dsml.len);
                self.phase = .calls;
                continue;
            }
            if (self.phase == .reasoning and std.mem.startsWith(u8, items, think_end)) {
                _ = try self.take(0, think_end.len);
                self.phase = .content;
                continue;
            }

            var cut = items.len - self.holdback(calls_open_dsml);
            if (std.mem.indexOf(u8, items, calls_open_dsml)) |at| cut = at;
            cut = std.mem.trimEnd(u8, items[0..cut], "\r\n").len;
            if (self.phase == .reasoning) {
                if (std.mem.indexOf(u8, items, think_end)) |at| {
                    if (at <= cut or std.mem.trim(u8, items[cut..at], "\r\n").len == 0) cut = at;
                } else cut = @min(cut, items.len - self.holdback(think_end));
            }
            if (cut == 0) return null;
            const text = try self.take(cut, cut);
            return if (self.phase == .reasoning) .{ .reasoning = text } else .{ .content = text };
        }
    }

    /// `body` begins with the name of the call and ends with its last value.
    fn parseDeepseekCall(self: *Scanner, body: []const u8) Error!Conversation.ToolCall {
        const arena = self.calls.allocator();
        const name_end = std.mem.indexOf(u8, body, "\">") orelse body.len;
        var pairs: std.ArrayList(Conversation.ToolCall.Argument) = .empty;
        var rest = body[name_end..];
        while (std.mem.indexOf(u8, rest, value_open_dsml)) |at| {
            rest = rest[at + value_open_dsml.len ..];
            const key_end = std.mem.indexOf(u8, rest, "\" string=\"") orelse break;
            const value_at = (std.mem.indexOfPos(u8, rest, key_end, "\">") orelse break) + 2;
            const value_end = std.mem.indexOfPos(u8, rest, value_at, value_close_dsml) orelse break;
            try pairs.append(arena, .{
                .key = try arena.dupe(u8, rest[0..key_end]),
                .value = try arena.dupe(u8, rest[value_at..value_end]),
            });
            rest = rest[value_end + value_close_dsml.len ..];
        }
        return .{ .name = try arena.dupe(u8, body[0..name_end]), .arguments = try pairs.toOwnedSlice(arena) };
    }

    /// The Mistral dialect. The reply starts as content, `[THINK]` opens reasoning and
    /// `[/THINK]` closes it, and a stray marker of either kind is dropped. A call ends at the
    /// brace that closes its argument object.
    fn nextMistral(self: *Scanner) Error!?Event {
        while (true) {
            const items = self.pending.items;
            if (items.len == 0) return null;

            if (std.mem.startsWith(u8, items, calls_mistral)) {
                const args_at = std.mem.indexOf(u8, items, args_mistral) orelse return null;
                const body = items[args_at + args_mistral.len ..];
                const end = objectEnd(body) orelse return null;
                const call = try self.parseMistralCall(items[calls_mistral.len..args_at], body[0..end]);
                self.held_reasoning.clearRetainingCapacity();
                self.held_content.clearRetainingCapacity();
                self.content_seen = true;
                _ = try self.take(0, args_at + args_mistral.len + end);
                return .{ .tool_call = call };
            }
            if (std.mem.startsWith(u8, items, think_open_mistral)) {
                _ = try self.take(0, think_open_mistral.len);
                self.phase = .reasoning;
                continue;
            }
            if (std.mem.startsWith(u8, items, think_close_mistral)) {
                _ = try self.take(0, think_close_mistral.len);
                self.held_reasoning.clearRetainingCapacity();
                self.phase = .content;
                continue;
            }

            var cut = items.len;
            inline for (.{ calls_mistral, think_open_mistral, think_close_mistral }) |marker| {
                if (std.mem.indexOf(u8, items, marker)) |at| cut = @min(cut, at);
            }
            if (cut == items.len) {
                var hold: usize = 0;
                inline for (.{ calls_mistral, think_open_mistral, think_close_mistral }) |marker| {
                    hold = @max(hold, self.holdback(marker));
                }
                cut = items.len - hold;
            }
            if (cut == 0) return null;

            const text = try self.take(cut, cut);
            if (try self.settle(text)) |event| return event;
        }
    }

    /// Applies what vLLM does with whitespace: the end of the reasoning is trimmed, and a reply that
    /// opens with whitespace only waits for text that is not whitespace. Returns null when the
    /// text was kept back.
    fn settle(self: *Scanner, text: []const u8) Error!?Event {
        const arena = self.calls.allocator();
        const blanks = " \t\r\n";
        switch (self.phase) {
            .reasoning => {
                const combined = try std.mem.concat(arena, u8, &.{ self.held_reasoning.items, text });
                const trimmed = std.mem.trimEnd(u8, combined, blanks);
                self.held_reasoning.clearRetainingCapacity();
                try self.held_reasoning.appendSlice(self.gpa, combined[trimmed.len..]);
                if (trimmed.len == 0) return null;
                return .{ .reasoning = trimmed };
            },
            .content, .calls => {
                if (self.content_seen) return .{ .content = text };
                if (std.mem.trim(u8, text, blanks).len == 0) {
                    try self.held_content.appendSlice(self.gpa, text);
                    return null;
                }
                self.content_seen = true;
                const combined = try std.mem.concat(arena, u8, &.{ self.held_content.items, text });
                self.held_content.clearRetainingCapacity();
                return .{ .content = combined };
            },
        }
    }

    /// Where the JSON object at the start of `text` ends, as a length, or null while it is
    /// still open. A brace inside a string does not count.
    fn objectEnd(text: []const u8) ?usize {
        var depth: usize = 0;
        var in_string = false;
        var escaped = false;
        for (text, 0..) |c, i| {
            if (in_string) {
                if (escaped) {
                    escaped = false;
                } else if (c == '\\') {
                    escaped = true;
                } else if (c == '"') {
                    in_string = false;
                }
                continue;
            }
            switch (c) {
                '"' => in_string = true,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if (depth == 0) return i + 1;
                },
                else => {},
            }
        }
        return null;
    }

    fn parseMistralCall(self: *Scanner, name: []const u8, object: []const u8) Error!Conversation.ToolCall {
        const arena = self.calls.allocator();
        var pairs: []Conversation.ToolCall.Argument = &.{};
        if (std.json.parseFromSliceLeaky(std.json.Value, arena, object, .{})) |value| {
            if (value == .object) pairs = try json_args.fromObject(arena, value.object);
        } else |_| {}
        return .{ .name = try arena.dupe(u8, name), .arguments = pairs };
    }

    /// Flushes whatever is left once generation has stopped. Call it until it returns null.
    /// Any unterminated marker is just text at that point, because nothing more is coming to
    /// close it.
    pub fn finish(self: *Scanner) Error!?Event {
        if (try self.next()) |event| return event;
        if (self.dialect == .mistral and self.held_content.items.len > 0) {
            const text = try self.calls.allocator().dupe(u8, self.held_content.items);
            self.held_content.clearRetainingCapacity();
            self.content_seen = true;
            return .{ .content = text };
        }
        if (self.pending.items.len == 0) return null;

        const text = try self.take(self.pending.items.len, self.pending.items.len);
        return switch (self.phase) {
            .reasoning => .{ .reasoning = text },
            .content, .calls => .{ .content = text },
        };
    }

    /// Copies out `keep` bytes and drops `drop` from the front. The copy is needed because the
    /// caller reads it after the buffer has moved.
    fn take(self: *Scanner, keep: usize, drop: usize) Error![]const u8 {
        const text = try self.calls.allocator().dupe(u8, self.pending.items[0..keep]);
        const rest = self.pending.items[drop..];
        std.mem.copyForwards(u8, self.pending.items[0..rest.len], rest);
        self.pending.shrinkRetainingCapacity(rest.len);
        return text;
    }

    /// How much of the buffer is safe to emit as text. A tail that could still grow into a
    /// marker has to wait, so the longest such tail over every live marker is held back.
    fn decidable(self: *const Scanner) usize {
        const items = self.pending.items;
        var hold = self.holdback(call_open);
        if (self.phase == .reasoning) hold = @max(hold, self.holdback(think_end));
        return items.len - hold;
    }

    fn holdback(self: *const Scanner, marker: []const u8) usize {
        const items = self.pending.items;
        var hold = @min(marker.len - 1, items.len);
        while (hold > 0) {
            if (std.mem.eql(u8, items[items.len - hold ..], marker[0..hold])) break;
            hold -= 1;
        }
        return hold;
    }

    fn parseCall(self: *Scanner, body: []const u8) Error!Conversation.ToolCall {
        const arena = self.calls.allocator();
        const name_end = std.mem.indexOf(u8, body, key_open) orelse body.len;

        var arguments: std.ArrayList(Conversation.ToolCall.Argument) = .empty;
        var rest = body[name_end..];
        while (std.mem.indexOf(u8, rest, key_open)) |at| {
            rest = rest[at + key_open.len ..];
            const key_end = endOf(rest, key_close, value_open) orelse break;
            const key = rest[0..key_end];
            rest = rest[key_end + key_close.len ..];

            const value_at = std.mem.indexOf(u8, rest, value_open) orelse break;
            if (std.mem.indexOf(u8, rest, key_open)) |next_key| {
                if (next_key < value_at) break;
            }
            rest = rest[value_at + value_open.len ..];
            const value_end = endOf(rest, value_close, key_open) orelse break;
            const value = rest[0..value_end];
            rest = rest[value_end + value_close.len ..];

            try arguments.append(arena, .{
                .key = try arena.dupe(u8, key),
                .value = try arena.dupe(u8, value),
            });
        }

        return .{
            .name = try arena.dupe(u8, body[0..name_end]),
            .arguments = try arguments.toOwnedSlice(arena),
        };
    }

    /// Where the span ends, which is at `close`. A `barrier` before it means the span was
    /// never closed, so the argument is dropped rather than running on and swallowing the
    /// markup that follows. Looking for the next `<` instead would truncate every value that
    /// holds one, which code and markup both do.
    fn endOf(text: []const u8, close: []const u8, barrier: []const u8) ?usize {
        const at = std.mem.indexOf(u8, text, close) orelse return null;
        if (std.mem.indexOf(u8, text, barrier)) |stop| {
            if (stop < at) return null;
        }
        return at;
    }
};
