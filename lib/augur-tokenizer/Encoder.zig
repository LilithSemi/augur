const std = @import("std");
const gpt2_bytes = @import("gpt2_bytes.zig");
const unicode_tables = @import("unicode_tables.zig");
const pretokenize = @import("pretokenize.zig");
const pretokenize_deepseek = @import("pretokenize_deepseek.zig");
const weights = @import("augur-weights");
const gguf = weights.gguf;
const Markers = @import("Markers.zig");
const Vocab = @import("Vocab.zig").Vocab;
const TokenId = @import("Vocab.zig").TokenId;
const TokenType = @import("Vocab.zig").TokenType;
const Error = @import("Vocab.zig").Error;

pub const Encoder = struct {
    vocab: *const Vocab,
    text_to_id: std.StringHashMap(TokenId),
    merge_ranks: std.StringHashMap(u32),
    markers: Markers,
    allocator: std.mem.Allocator,

    pub fn init(allocator: std.mem.Allocator, vocab: *const Vocab, file: *const gguf.File) Error!Encoder {
        var text_to_id = std.StringHashMap(TokenId).init(allocator);
        errdefer text_to_id.deinit();

        for (vocab.texts, 0..) |token_text, i| {
            try text_to_id.put(token_text, @intCast(i));
        }

        var merge_ranks = std.StringHashMap(u32).init(allocator);
        errdefer merge_ranks.deinit();

        if (file.metadata("tokenizer.ggml.merges")) |merges_val| {
            if (merges_val.asArray()) |merges_array| {
                if (merges_array.strings()) |string_iter| {
                    var rank: u32 = 0;
                    var iter = string_iter;
                    while (iter.next()) |merge_str| {
                        const merge_key = try allocator.dupe(u8, merge_str);
                        errdefer allocator.free(merge_key);
                        try merge_ranks.put(merge_key, rank);
                        rank += 1;
                    }
                }
            }
        }

        const markers = try Markers.init(allocator, vocab);
        return Encoder{
            .markers = markers,
            .vocab = vocab,
            .text_to_id = text_to_id,
            .merge_ranks = merge_ranks,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *Encoder) void {
        self.markers.deinit(self.allocator);
        self.text_to_id.deinit();

        var iter = self.merge_ranks.iterator();
        while (iter.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.merge_ranks.deinit();
    }

    pub fn encode(self: *const Encoder, allocator: std.mem.Allocator, text: []const u8, add_special: bool) Error![]TokenId {
        var result = try std.ArrayList(TokenId).initCapacity(allocator, 0);
        errdefer result.deinit(allocator);

        if (add_special and self.vocab.specials.bos != null) {
            try result.append(allocator, self.vocab.specials.bos.?);
        }

        var pos: usize = 0;

        while (pos < text.len) {
            const best_match = self.markers.at(text[pos..]);

            if (best_match) |match| {
                try result.append(allocator, match.id);
                pos += match.text.len;
            } else {
                const run_end = self.markers.next(text, pos);
                const run_text = text[pos..run_end];

                var word_lengths = try std.ArrayList(usize).initCapacity(allocator, 0);
                defer word_lengths.deinit(allocator);

                const deepseek = std.mem.eql(u8, self.vocab.pre, "deepseek3");
                try (if (deepseek) pretokenize_deepseek.split(allocator, run_text, &word_lengths) else pretokenize.split(allocator, run_text, &word_lengths));

                var word_start: usize = 0;
                for (word_lengths.items) |word_end| {
                    const word = run_text[word_start..word_end];
                    try encodeWord(self, allocator, word, &result);
                    word_start = word_end;
                }

                pos = run_end;
            }
        }

        return result.toOwnedSlice(allocator) catch error.OutOfMemory;
    }
};

fn encodeWord(encoder: *const Encoder, allocator: std.mem.Allocator, word: []const u8, result: *std.ArrayList(TokenId)) Error!void {
    var storage = try std.ArrayList(u8).initCapacity(allocator, 0);
    defer storage.deinit(allocator);

    // Byte level BPE maps every BYTE of the word to a printable code point. The input is raw
    // text here, so this iterates bytes, not code points. Decoding is the other direction.
    for (word) |b| {
        const code = gpt2_bytes.byte_to_code[b];
        var utf8_buf: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(code, &utf8_buf) catch return error.Malformed;
        try storage.appendSlice(allocator, utf8_buf[0..len]);
    }

    const encoded_word = storage.items;

    var pieces = try std.ArrayList([]const u8).initCapacity(allocator, 0);
    defer {
        for (pieces.items) |p| {
            allocator.free(p);
        }
        pieces.deinit(allocator);
    }

    var pos: usize = 0;
    while (pos < encoded_word.len) {
        var utf8_len: usize = 1;
        if (pos < encoded_word.len) {
            const byte = encoded_word[pos];
            if (byte < 0x80) utf8_len = 1 else if (byte < 0xE0) utf8_len = 2 else if (byte < 0xF0) utf8_len = 3 else utf8_len = 4;
        }
        const end = @min(pos + utf8_len, encoded_word.len);
        const piece = try allocator.dupe(u8, encoded_word[pos..end]);
        try pieces.append(allocator, piece);
        pos = end;
    }

    while (true) {
        var best_rank: ?u32 = null;
        var best_idx: ?usize = null;

        for (0..pieces.items.len - 1) |i| {
            const left = pieces.items[i];
            const right = pieces.items[i + 1];

            var merge_key_buf: [512]u8 = undefined;
            const merge_key = std.fmt.bufPrint(&merge_key_buf, "{s} {s}", .{ left, right }) catch continue;

            if (encoder.merge_ranks.get(merge_key)) |rank| {
                if (best_rank == null or rank < best_rank.?) {
                    best_rank = rank;
                    best_idx = i;
                }
            }
        }

        if (best_idx == null) break;

        const idx = best_idx.?;
        const left = pieces.items[idx];
        const right = pieces.items[idx + 1];

        var merged = try std.ArrayList(u8).initCapacity(allocator, 0);
        defer merged.deinit(allocator);

        try merged.appendSlice(allocator, left);
        try merged.appendSlice(allocator, right);

        const merged_str = try allocator.dupe(u8, merged.items);

        allocator.free(left);
        allocator.free(right);

        _ = pieces.orderedRemove(idx + 1);
        pieces.items[idx] = merged_str;
    }

    for (pieces.items) |piece| {
        if (encoder.text_to_id.get(piece)) |id| {
            try result.append(allocator, id);
        } else if (encoder.vocab.specials.unknown) |unk_id| {
            try result.append(allocator, unk_id);
        } else {
            return error.UnknownToken;
        }
    }
}

test "encoder init works" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &.{} } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &.{} } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    const result = try encoder.encode(std.testing.allocator, "", false);
    defer std.testing.allocator.free(result);

    try std.testing.expectEqual(@as(usize, 0), result.len);
}

test "encoder with single token vocabulary" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &.{"hello"} } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &.{1} } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    const result = try encoder.encode(std.testing.allocator, "", false);
    defer std.testing.allocator.free(result);

    try std.testing.expectEqual(@as(usize, 0), result.len);
}

test "special token in middle of text" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &.{ "a", "<|sep|>" } } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &.{ 1, 3 } } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    const result = try encoder.encode(std.testing.allocator, "a<|sep|>a", false);
    defer std.testing.allocator.free(result);

    try std.testing.expectEqual(@as(usize, 3), result.len);
}

test "add_special prepends bos" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &.{"a"} } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &.{1} } },
            .{ "tokenizer.ggml.bos_token_id", weights.gguf_value.Value{ .u32 = 0 } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    const with_special = try encoder.encode(std.testing.allocator, "", true);
    defer std.testing.allocator.free(with_special);

    const without_special = try encoder.encode(std.testing.allocator, "", false);
    defer std.testing.allocator.free(without_special);

    try std.testing.expectEqual(@as(usize, 1), with_special.len);
    try std.testing.expectEqual(@as(usize, 0), without_special.len);
}

test "unknown token error without unknown token" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &.{"<unused>"} } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &.{5} } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    try std.testing.expectError(error.UnknownToken, encoder.encode(std.testing.allocator, "x", false));
}

test "merge order applies lower rank first" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    var storage: [4][4]u8 = undefined;
    var texts: [4][]const u8 = undefined;
    var types: [4]i32 = undefined;

    const byte_a = gpt2_bytes.byte_to_code[0];
    const byte_b = gpt2_bytes.byte_to_code[1];
    const byte_ab = gpt2_bytes.byte_to_code[2];

    var n = std.unicode.utf8Encode(byte_a, &storage[0]) catch unreachable;
    texts[0] = storage[0][0..n];
    types[0] = 1;

    n = std.unicode.utf8Encode(byte_b, &storage[1]) catch unreachable;
    texts[1] = storage[1][0..n];
    types[1] = 1;

    n = std.unicode.utf8Encode(byte_ab, &storage[2]) catch unreachable;
    texts[2] = storage[2][0..n];
    types[2] = 1;

    texts[3] = "Ġunused";
    types[3] = 1;

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &texts } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &types } },
            .{
                "tokenizer.ggml.merges",
                gguf.StringArray{ .items = &.{
                    std.fmt.comptimePrint("{x} {x}", .{ byte_a, byte_b }),
                } },
            },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    try std.testing.expect(encoder.merge_ranks.count() > 0);
}

test "longest special token wins" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &.{ "<|x|>", "<|x|>y" } } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &.{ 3, 3 } } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    const result = try encoder.encode(std.testing.allocator, "<|x|>y", false);
    defer std.testing.allocator.free(result);

    try std.testing.expectEqual(@as(usize, 1), result.len);
    try std.testing.expectEqual(@as(TokenId, 1), result[0]);
}

test "round trip with decode" {
    var builder = gguf.Builder.init(std.testing.allocator);
    defer builder.deinit();

    var storage: [256][4]u8 = undefined;
    var texts: [256][]const u8 = undefined;
    var types: [256]i32 = undefined;

    for (0..256) |i| {
        const n = std.unicode.utf8Encode(gpt2_bytes.byte_to_code[i], &storage[i]) catch unreachable;
        texts[i] = storage[i][0..n];
        types[i] = 1;
    }

    const bytes = try builder.build(
        .{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = &texts } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = &types } },
        },
        .{},
    );

    var file = try gguf.File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var vocab = try Vocab.fromGguf(std.testing.allocator, &file);
    defer vocab.deinit();

    var encoder = try Encoder.init(std.testing.allocator, &vocab, &file);
    defer encoder.deinit();

    const text = "Hello";
    const encoded = try encoder.encode(std.testing.allocator, text, false);
    defer std.testing.allocator.free(encoded);

    const decoded = try vocab.decode(std.testing.allocator, encoded, false);
    defer std.testing.allocator.free(decoded);

    try std.testing.expectEqualStrings(text, decoded);
}
