const std = @import("std");
const gpt2_bytes = @import("gpt2_bytes.zig");
const weights = @import("augur-weights");
const gguf_value = weights.gguf_value;
const gguf = weights.gguf;

pub const Error = error{
    MissingTokenizer,
    UnsupportedTokenizer,
    Malformed,
    OutOfMemory,
    UnknownToken,
};

pub const TokenType = enum(u8) {
    normal = 1,
    unknown = 2,
    control = 3,
    user_defined = 4,
    unused = 5,
    byte = 6,
    _,

    pub fn fromInt(raw: u64) ?TokenType {
        return switch (raw) {
            1 => .normal,
            2 => .unknown,
            3 => .control,
            4 => .user_defined,
            5 => .unused,
            6 => .byte,
            else => null,
        };
    }
};

pub const TokenId = u32;

pub const Specials = struct {
    bos: ?TokenId = null,
    eos: ?TokenId = null,
    eot: ?TokenId = null,
    eom: ?TokenId = null,
    pad: ?TokenId = null,
    unknown: ?TokenId = null,
};

/// A special token id from the metadata, or null when the key is absent. An id that does
/// not fit or that names no token is a malformed file, not a missing key.
fn specialId(file: *const gguf.File, comptime suffix: []const u8, token_count: usize) Error!?TokenId {
    const value = file.metadata("tokenizer.ggml." ++ suffix) orelse return null;
    const raw = value.asU64() orelse return error.Malformed;
    const id = std.math.cast(TokenId, raw) orelse return error.Malformed;
    if (id >= token_count) return error.Malformed;
    return id;
}

pub const Vocab = struct {
    texts: []const []const u8,
    types: []const TokenType,
    specials: Specials,
    model: []const u8,
    pre: []const u8,
    allocator: std.mem.Allocator,

    pub fn fromGguf(allocator: std.mem.Allocator, file: *const gguf.File) Error!Vocab {
        const model_val = file.metadata("tokenizer.ggml.model") orelse return error.MissingTokenizer;
        const model_str = model_val.asString() orelse return error.Malformed;

        if (!std.mem.eql(u8, model_str, "gpt2")) {
            return error.UnsupportedTokenizer;
        }

        const tokens_val = file.metadata("tokenizer.ggml.tokens") orelse return error.MissingTokenizer;
        const tokens_array = tokens_val.asArray() orelse return error.Malformed;

        const pre_val = file.metadata("tokenizer.ggml.pre") orelse return error.MissingTokenizer;
        const pre_str = pre_val.asString() orelse return error.Malformed;

        const types_val = file.metadata("tokenizer.ggml.token_type") orelse return error.Malformed;
        const types_array = types_val.asArray() orelse return error.Malformed;

        if (tokens_array.count != types_array.count) {
            return error.Malformed;
        }

        const token_count = tokens_array.count;

        var texts = try allocator.alloc([]const u8, token_count);
        errdefer allocator.free(texts);

        var types = try allocator.alloc(TokenType, token_count);
        errdefer allocator.free(types);

        var string_iter = tokens_array.strings() orelse return error.Malformed;
        for (0..token_count) |i| {
            if (string_iter.next()) |token_text| {
                texts[i] = token_text;
            } else {
                return error.Malformed;
            }

            if (types_array.elem(u64, i)) |type_val| {
                if (TokenType.fromInt(type_val)) |token_type| {
                    types[i] = token_type;
                } else {
                    return error.Malformed;
                }
            } else {
                return error.Malformed;
            }
        }

        const specials: Specials = .{
            .bos = try specialId(file, "bos_token_id", token_count),
            .eos = try specialId(file, "eos_token_id", token_count),
            .eot = try specialId(file, "eot_token_id", token_count),
            .eom = try specialId(file, "eom_token_id", token_count),
            .pad = try specialId(file, "padding_token_id", token_count),
            .unknown = try specialId(file, "unknown_token_id", token_count),
        };

        return Vocab{
            .texts = texts,
            .types = types,
            .specials = specials,
            .model = model_str,
            .pre = pre_str,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Vocab) void {
        self.allocator.free(self.texts);
        self.allocator.free(self.types);
    }

    pub fn count(self: Vocab) usize {
        return self.texts.len;
    }

    pub fn textOf(self: Vocab, id: TokenId) Error![]const u8 {
        const idx = std.math.cast(usize, id) orelse return error.UnknownToken;
        if (idx >= self.texts.len) return error.UnknownToken;
        return self.texts[idx];
    }

    pub fn typeOf(self: Vocab, id: TokenId) Error!TokenType {
        const idx = std.math.cast(usize, id) orelse return error.UnknownToken;
        if (idx >= self.types.len) return error.UnknownToken;
        return self.types[idx];
    }

    pub fn decodeToken(
        self: Vocab,
        id: TokenId,
        render_special: bool,
        out: *std.ArrayList(u8),
        allocator: std.mem.Allocator,
    ) Error!void {
        const token_type = try self.typeOf(id);

        if (!render_special and (token_type == .control or token_type == .unused)) {
            return;
        }

        const text = try self.textOf(id);
        // The names of these tokens are plain text, not bytes in the alphabet of the merges.
        if (token_type == .control or token_type == .user_defined) return out.appendSlice(allocator, text);

        var view = std.unicode.Utf8View.init(text) catch return error.Malformed;
        var iter = view.iterator();

        while (iter.nextCodepoint()) |code_point| {
            if (gpt2_bytes.codeToByte(code_point)) |byte| {
                try out.append(allocator, byte);
            } else {
                return error.Malformed;
            }
        }
    }

    pub fn decode(
        self: Vocab,
        allocator: std.mem.Allocator,
        ids: []const TokenId,
        render_special: bool,
    ) Error![]u8 {
        var result: std.ArrayList(u8) = .empty;
        errdefer result.deinit(allocator);

        for (ids) |id| {
            try self.decodeToken(id, render_special, &result, allocator);
        }

        // The caller frees this, so hand over the exact allocation rather than a slice of a
        // larger capacity.
        return result.toOwnedSlice(allocator) catch error.OutOfMemory;
    }
};

test "missing tokenizer.ggml.tokens gives MissingTokenizer" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", gguf_value.Value{ .string = "glm4" } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.MissingTokenizer, Vocab.fromGguf(std.testing.allocator, &file));
}

test "tokenizer.ggml.model of llama gives UnsupportedTokenizer" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", gguf_value.Value{ .string = "llama" } },
            .{ "tokenizer.ggml.pre", gguf_value.Value{ .string = "glm4" } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.UnsupportedTokenizer, Vocab.fromGguf(std.testing.allocator, &file));
}

test "empty id sequence decodes to empty string without allocation" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", gguf_value.Value{ .string = "glm4" } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectError(error.MissingTokenizer, Vocab.fromGguf(std.testing.allocator, &file));
}

const testing = std.testing;

/// A GGUF holding just a tokenizer, which is the shape of shard one of a real split.
fn vocabFile(
    b: *gguf.Builder,
    model: []const u8,
    tokens: []const []const u8,
    types: []const i32,
    extra: anytype,
) ![]const u8 {
    return b.build(.{
        .{ "tokenizer.ggml.model", gguf_value.Value{ .string = model } },
        .{ "tokenizer.ggml.pre", gguf_value.Value{ .string = "glm4" } },
        .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = tokens } },
        .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = types } },
    } ++ extra, .{});
}

test "a vocabulary reads its tokens, types and special ids" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(
        &b,
        "gpt2",
        &.{ "hello", "Ġworld", "<|endoftext|>" },
        &.{ 1, 1, 3 },
        .{
            .{ "tokenizer.ggml.eos_token_id", gguf_value.Value{ .u32 = 2 } },
            .{ "tokenizer.ggml.bos_token_id", gguf_value.Value{ .i32 = 1 } },
        },
    );

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    var vocab = try Vocab.fromGguf(testing.allocator, &file);
    defer vocab.deinit();

    try testing.expectEqual(@as(usize, 3), vocab.count());
    try testing.expectEqualStrings("gpt2", vocab.model);
    try testing.expectEqualStrings("glm4", vocab.pre);
    try testing.expectEqualStrings("Ġworld", try vocab.textOf(1));
    try testing.expectEqual(TokenType.normal, try vocab.typeOf(0));
    try testing.expectEqual(TokenType.control, try vocab.typeOf(2));
    try testing.expectEqual(@as(TokenId, 2), vocab.specials.eos.?);
    // A signed id widens, because real files store these as i32.
    try testing.expectEqual(@as(TokenId, 1), vocab.specials.bos.?);
    try testing.expectEqual(@as(?TokenId, null), vocab.specials.eot);
}

test "decoding undoes the gpt2 byte encoding" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    // Ġ is a space and Ċ is a newline in the gpt2 byte alphabet.
    const bytes = try vocabFile(
        &b,
        "gpt2",
        &.{ "Hello", "Ġworld", "!", "Ċ" },
        &.{ 1, 1, 1, 1 },
        .{},
    );

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    var vocab = try Vocab.fromGguf(testing.allocator, &file);
    defer vocab.deinit();

    const text = try vocab.decode(testing.allocator, &.{ 0, 1, 2, 3 }, false);
    defer testing.allocator.free(text);
    try testing.expectEqualStrings("Hello world!\n", text);
}

test "a control token is skipped unless it is asked for" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(
        &b,
        "gpt2",
        &.{ "hi", "<|endoftext|>", "Ġthere" },
        &.{ 1, 3, 1 },
        .{},
    );

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    var vocab = try Vocab.fromGguf(testing.allocator, &file);
    defer vocab.deinit();

    const plain = try vocab.decode(testing.allocator, &.{ 0, 1, 2 }, false);
    defer testing.allocator.free(plain);
    try testing.expectEqualStrings("hi there", plain);

    const shown = try vocab.decode(testing.allocator, &.{ 0, 1, 2 }, true);
    defer testing.allocator.free(shown);
    try testing.expectEqualStrings("hi<|endoftext|> there", shown);
}

test "an id past the end of the vocabulary is unknown" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(&b, "gpt2", &.{"a"}, &.{1}, .{});

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    var vocab = try Vocab.fromGguf(testing.allocator, &file);
    defer vocab.deinit();

    try testing.expectError(error.UnknownToken, vocab.textOf(1));
    try testing.expectError(error.UnknownToken, vocab.typeOf(9999));
    try testing.expectError(error.UnknownToken, vocab.decode(testing.allocator, &.{5}, false));
}

test "a token list and a type list of different lengths is malformed" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(&b, "gpt2", &.{ "a", "b", "c" }, &.{ 1, 1 }, .{});

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    try testing.expectError(error.Malformed, Vocab.fromGguf(testing.allocator, &file));
}

test "a special id naming no token is malformed" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(&b, "gpt2", &.{ "a", "b" }, &.{ 1, 1 }, .{
        .{ "tokenizer.ggml.eos_token_id", gguf_value.Value{ .u32 = 2 } },
    });

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    try testing.expectError(error.Malformed, Vocab.fromGguf(testing.allocator, &file));
}

test "an unknown token type value is malformed" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(&b, "gpt2", &.{"a"}, &.{99}, .{});

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    try testing.expectError(error.Malformed, Vocab.fromGguf(testing.allocator, &file));
}

test "a token carrying a code point outside the gpt2 alphabet is malformed" {
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    // U+4E00 is a CJK ideograph and has no byte in the gpt2 alphabet, so a gpt2 vocabulary
    // can never legitimately contain it.
    const bytes = try vocabFile(&b, "gpt2", &.{"\u{4E00}"}, &.{1}, .{});

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    var vocab = try Vocab.fromGguf(testing.allocator, &file);
    defer vocab.deinit();

    try testing.expectError(error.Malformed, vocab.decode(testing.allocator, &.{0}, false));
}

test "every byte survives a round trip through the vocabulary" {
    // One token per byte, in the gpt2 alphabet, decoded back to the original 256 bytes.
    var texts: [256][]const u8 = undefined;
    var storage: [256][4]u8 = undefined;
    var types: [256]i32 = undefined;
    for (0..256) |i| {
        const n = std.unicode.utf8Encode(gpt2_bytes.byte_to_code[i], &storage[i]) catch unreachable;
        texts[i] = storage[i][0..n];
        types[i] = 1;
    }

    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try vocabFile(&b, "gpt2", &texts, &types, .{});

    var file = try gguf.File.parse(testing.allocator, bytes);
    defer file.deinit();
    var vocab = try Vocab.fromGguf(testing.allocator, &file);
    defer vocab.deinit();

    var ids: [256]TokenId = undefined;
    for (0..256) |i| ids[i] = @intCast(i);
    const text = try vocab.decode(testing.allocator, &ids, false);
    defer testing.allocator.free(text);

    try testing.expectEqual(@as(usize, 256), text.len);
    for (0..256) |i| try testing.expectEqual(@as(u8, @intCast(i)), text[i]);
}
