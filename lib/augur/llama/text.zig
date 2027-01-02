//! The tokenizer of a dense model behind `engine.Text`. A checkpoint of Hugging Face brings its
//! `tokenizer.json`, and a GGUF file brings the vocabulary in its metadata.

const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const api = @import("../engine.zig");

const Allocator = std.mem.Allocator;

pub const Source = union(enum) {
    hugging_face: *const tokenizer.HfBpe,
    gguf: struct { vocab: *const tokenizer.Vocab, encoder: *const tokenizer.Encoder },
};

/// The chat turns that a vocabulary can write.
pub const Template = enum { llama3 };

pub const Text = struct {
    source: Source,
    template: ?Template,
    bos: ?u32,
    stops: []const u32,

    /// `stops` must outlive the text.
    pub fn init(source: Source, bos: ?u32, stops: []const u32) Text {
        var self: Text = .{ .source = source, .template = null, .bos = bos, .stops = stops };
        const names = [_][]const u8{ "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>" };
        var all = true;
        for (names) |name| {
            if (self.find(name) == null) all = false;
        }
        if (all) self.template = .llama3;
        return self;
    }

    pub fn text(self: *Text) api.Text {
        return .{
            .ptr = self,
            .vtable = &text_vtable,
            .features = .{ .tools = false, .reasoning = false },
            .reasoning_opens = false,
            .holdback = true,
        };
    }

    /// The id of the token with this text, when the vocabulary has one.
    fn find(self: *const Text, name: []const u8) ?u32 {
        switch (self.source) {
            .hugging_face => |bpe| return bpe.addedId(name),
            .gguf => |g| {
                for (g.vocab.texts, 0..) |candidate, id| {
                    if (std.mem.eql(u8, candidate, name)) return @intCast(id);
                }
                return null;
            },
        }
    }

    fn selfOf(ptr: *anyopaque) *const Text {
        return @ptrCast(@alignCast(ptr));
    }

    fn mapped(err: anyerror) api.TextError {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidId, error.UnknownToken => error.UnknownToken,
            else => error.Malformed,
        };
    }

    fn encode(self: *const Text, gpa: Allocator, source: []const u8) api.TextError![]u32 {
        switch (self.source) {
            .hugging_face => |bpe| return bpe.encode(gpa, source) catch |err| return mapped(err),
            .gguf => |g| return g.encoder.encode(gpa, source, false) catch |err| return mapped(err),
        }
    }

    fn tokenize(ptr: *anyopaque, gpa: Allocator, source: []const u8) api.TextError![]u32 {
        return selfOf(ptr).encode(gpa, source);
    }

    fn prompt(ptr: *anyopaque, gpa: Allocator, request: api.Prompt) api.TextError![]u32 {
        const self = selfOf(ptr);
        if (request.system != null and request.mode != .chat) return error.Unsupported;
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(gpa);
        switch (request.mode) {
            .raw => {},
            .completion => if (self.bos) |id| try out.append(gpa, id),
            .chat => {
                _ = self.template orelse return error.Unsupported;
                const system: chat.Message = .{ .role = .system, .content = request.system orelse "" };
                const all = [_]chat.Message{ system, .{ .role = .user, .content = request.text } };
                const rendered = try chat.template_llama3.render(gpa, .{
                    .messages = if (request.system != null) &all else all[1..],
                }, true);
                defer gpa.free(rendered);
                const whole = try std.mem.concat(gpa, u8, &.{ rendered, request.prefill orelse "" });
                defer gpa.free(whole);
                const ids = try self.encode(gpa, whole);
                defer gpa.free(ids);
                try out.appendSlice(gpa, ids);
                return out.toOwnedSlice(gpa);
            },
        }
        const ids = try self.encode(gpa, request.text);
        defer gpa.free(ids);
        try out.appendSlice(gpa, ids);
        return out.toOwnedSlice(gpa);
    }

    /// A control token adds nothing unless `special` is set.
    fn decodeToken(ptr: *anyopaque, id: u32, special: bool, out: *std.ArrayList(u8), gpa: Allocator) api.TextError!void {
        switch (selfOf(ptr).source) {
            .hugging_face => |bpe| {
                if (!special and bpe.isSpecial(id)) return;
                try out.appendSlice(gpa, bpe.tokenBytes(id) catch |err| return mapped(err));
            },
            .gguf => |g| return g.vocab.decodeToken(id, special, out, gpa) catch |err| return mapped(err),
        }
    }

    fn isStop(ptr: *anyopaque, id: u32) bool {
        return std.mem.indexOfScalar(u32, selfOf(ptr).stops, id) != null;
    }

    fn render(ptr: *anyopaque, gpa: Allocator, conversation: chat.Conversation, generation_prompt: bool) api.TextError![]u8 {
        _ = selfOf(ptr).template orelse return error.Unsupported;
        return chat.template_llama3.render(gpa, conversation, generation_prompt);
    }

    const text_vtable: api.Text.VTable = .{
        .tokenize = tokenize,
        .prompt = prompt,
        .decode_token = decodeToken,
        .is_stop = isStop,
        .render = render,
    };
};
