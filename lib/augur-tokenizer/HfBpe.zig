//! A byte level BPE tokenizer read from a Hugging Face `tokenizer.json`. The pre-tokenizer must
//! be the Qwen pattern or the Llama 3 pattern. The text is not normalised, so it must already
//! be in form NFC, as the text of a chat is.

const std = @import("std");
const gpt2_bytes = @import("gpt2_bytes.zig");
const pretokenize_qwen = @import("pretokenize_qwen.zig");
const pretokenize_llama = @import("pretokenize.zig");

pub const Error = error{
    Malformed,
    UnsupportedPattern,
    InvalidUtf8,
    InvalidId,
    UnknownToken,
} || std.mem.Allocator.Error;

const HfBpe = @This();

/// The regular expression that cuts a text into words before the merges run.
pub const Pattern = enum {
    qwen,
    llama3,

    /// The text of the expression in a `tokenizer.json`.
    pub fn source(self: Pattern) []const u8 {
        return switch (self) {
            .qwen => pretokenize_qwen.pattern,
            .llama3 => llama3_pattern,
        };
    }
};

const llama3_pattern =
    \\(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

/// A token that stands for itself in a text. `start` and `len` locate its text in `added_bytes`.
pub const Added = struct {
    id: u32,
    special: bool,
    start: u32,
    len: u32,
};

allocator: std.mem.Allocator,
/// The bytes of every token, in the order of the ids. A hole in the ids has an empty token.
bytes: []u8,
offsets: []u32,
/// The id of the token that holds one byte.
byte_ids: [256]u32,
/// The merges, keyed by the two ids that merge.
merges: std.AutoHashMapUnmanaged(u64, Merge),
/// Tokens that stand for themselves in a text, longest first.
added: []Added,
added_bytes: []u8,
leads: std.StaticBitSet(256),
pattern: Pattern,
/// Set when a word that is a token of the vocabulary becomes that token with no merges.
whole: ?std.StringHashMapUnmanaged(u32),

const Merge = struct { rank: u32, id: u32 };

/// Everything that `init` reads and then drops.
const Raw = struct {
    vocab: std.StringHashMapUnmanaged(u32) = .empty,
    merge_text: std.ArrayList(u8) = .empty,
    merge_ends: std.ArrayList(u32) = .empty,
    added: std.ArrayList(Added) = .empty,
    added_bytes: std.ArrayList(u8) = .empty,
    pattern: ?Pattern = null,
    ignore_merges: bool = false,
};

pub fn init(allocator: std.mem.Allocator, json: []const u8) Error!HfBpe {
    var tmp = std.heap.ArenaAllocator.init(allocator);
    defer tmp.deinit();
    const t = tmp.allocator();

    var raw: Raw = .{};
    var scanner = std.json.Scanner.initCompleteInput(t, json);
    try expect(&scanner, .object_begin);
    while (try nextKey(&scanner, t)) |key| {
        if (std.mem.eql(u8, key.text, "added_tokens")) {
            try readAdded(&scanner, t, &raw);
        } else if (std.mem.eql(u8, key.text, "pre_tokenizer")) {
            raw.pattern = try readPattern(&scanner, t);
        } else if (std.mem.eql(u8, key.text, "model")) {
            try readModel(&scanner, t, &raw);
        } else {
            scanner.skipValue() catch return error.Malformed;
        }
    }
    const pattern = raw.pattern orelse return error.UnsupportedPattern;

    var max_id: u32 = 0;
    var ids = raw.vocab.valueIterator();
    while (ids.next()) |id| max_id = @max(max_id, id.*);
    for (raw.added.items) |item| max_id = @max(max_id, item.id);
    const count = max_id + 1;

    // An ordinary token is stored as the bytes that its characters stand for. An added token
    // is stored as it is written.
    const texts = try t.alloc([]const u8, count);
    @memset(texts, "");
    const is_added = try t.alloc(bool, count);
    @memset(is_added, false);
    var entries = raw.vocab.iterator();
    while (entries.next()) |entry| texts[entry.value_ptr.*] = entry.key_ptr.*;
    for (raw.added.items) |item| {
        texts[item.id] = raw.added_bytes.items[item.start..][0..item.len];
        is_added[item.id] = true;
    }

    var bytes: std.ArrayList(u8) = .empty;
    errdefer bytes.deinit(allocator);
    const offsets = try allocator.alloc(u32, count + 1);
    errdefer allocator.free(offsets);
    for (texts, is_added, 0..) |text, added, id| {
        offsets[id] = std.math.cast(u32, bytes.items.len) orelse return error.Malformed;
        if (added) {
            try bytes.appendSlice(allocator, text);
            continue;
        }
        var view = std.unicode.Utf8View.init(text) catch return error.Malformed;
        var it = view.iterator();
        while (it.nextCodepoint()) |cp| {
            try bytes.append(allocator, gpt2_bytes.codeToByte(cp) orelse return error.Malformed);
        }
    }
    offsets[count] = std.math.cast(u32, bytes.items.len) orelse return error.Malformed;

    var byte_ids: [256]u32 = undefined;
    for (&byte_ids, 0..) |*slot, b| {
        var buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(gpt2_bytes.byte_to_code[b], &buf) catch unreachable;
        slot.* = raw.vocab.get(buf[0..n]) orelse return error.Malformed;
    }

    var merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty;
    errdefer merges.deinit(allocator);
    try merges.ensureTotalCapacity(allocator, @intCast(raw.merge_ends.items.len));
    var from: usize = 0;
    for (raw.merge_ends.items, 0..) |end, rank| {
        const pair = raw.merge_text.items[from..end];
        from = end;
        const space = std.mem.indexOfScalar(u8, pair, ' ') orelse return error.Malformed;
        var whole: [512]u8 = undefined;
        if (pair.len - 1 > whole.len) return error.Malformed;
        @memcpy(whole[0..space], pair[0..space]);
        @memcpy(whole[space .. pair.len - 1], pair[space + 1 ..]);
        const a = raw.vocab.get(pair[0..space]) orelse return error.Malformed;
        const b = raw.vocab.get(pair[space + 1 ..]) orelse return error.Malformed;
        const id = raw.vocab.get(whole[0 .. pair.len - 1]) orelse return error.Malformed;
        const slot = merges.getOrPutAssumeCapacity(pairKey(a, b));
        if (!slot.found_existing) slot.value_ptr.* = .{ .rank = @intCast(rank), .id = id };
    }

    const added = try allocator.dupe(Added, raw.added.items);
    errdefer allocator.free(added);
    const added_bytes = try allocator.dupe(u8, raw.added_bytes.items);
    errdefer allocator.free(added_bytes);
    std.mem.sort(Added, added, {}, longerText);
    var leads: std.StaticBitSet(256) = .empty;
    for (added) |item| if (item.len > 0) leads.set(added_bytes[item.start]);

    const owned = try bytes.toOwnedSlice(allocator);
    errdefer allocator.free(owned);
    var whole: ?std.StringHashMapUnmanaged(u32) = null;
    errdefer if (whole) |*map| map.deinit(allocator);
    if (raw.ignore_merges) {
        var map: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer map.deinit(allocator);
        try map.ensureTotalCapacity(allocator, @intCast(raw.vocab.count()));
        for (texts, is_added, 0..) |_, added_token, id| {
            if (added_token or offsets[id] == offsets[id + 1]) continue;
            map.putAssumeCapacity(owned[offsets[id]..offsets[id + 1]], @intCast(id));
        }
        whole = map;
    }

    return .{
        .allocator = allocator,
        .bytes = owned,
        .offsets = offsets,
        .byte_ids = byte_ids,
        .merges = merges,
        .added = added,
        .added_bytes = added_bytes,
        .leads = leads,
        .pattern = pattern,
        .whole = whole,
    };
}

pub fn deinit(self: *HfBpe) void {
    if (self.whole) |*map| map.deinit(self.allocator);
    self.allocator.free(self.added_bytes);
    self.allocator.free(self.added);
    self.merges.deinit(self.allocator);
    self.allocator.free(self.offsets);
    self.allocator.free(self.bytes);
    self.* = undefined;
}

pub fn vocabSize(self: HfBpe) u32 {
    return @intCast(self.offsets.len - 1);
}

pub fn addedText(self: HfBpe, item: Added) []const u8 {
    return self.added_bytes[item.start..][0..item.len];
}

/// Whether `id` belongs to an added token that is marked special.
pub fn isSpecial(self: HfBpe, id: u32) bool {
    for (self.added) |item| {
        if (item.id == id) return item.special;
    }
    return false;
}

/// The id of the added token whose text is `text`.
pub fn addedId(self: HfBpe, text: []const u8) ?u32 {
    for (self.added) |item| {
        if (std.mem.eql(u8, self.addedText(item), text)) return item.id;
    }
    return null;
}

fn longerText(_: void, a: Added, b: Added) bool {
    return a.len > b.len;
}

fn pairKey(a: u32, b: u32) u64 {
    return (@as(u64, a) << 32) | b;
}

/// Returns the ids of `text`. The caller owns the slice. An added token in the text becomes
/// its id.
pub fn encode(self: HfBpe, allocator: std.mem.Allocator, text: []const u8) Error![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);

    var run_start: usize = 0;
    var i: usize = 0;
    while (i < text.len) {
        const found = self.addedAt(text[i..]) orelse {
            i += 1;
            continue;
        };
        try self.encodeRun(allocator, text[run_start..i], &out, &scratch);
        try out.append(allocator, found.id);
        i += found.len;
        run_start = i;
    }
    try self.encodeRun(allocator, text[run_start..], &out, &scratch);
    return out.toOwnedSlice(allocator);
}

fn addedAt(self: HfBpe, text: []const u8) ?Added {
    if (!self.leads.isSet(text[0])) return null;
    for (self.added) |item| {
        if (std.mem.startsWith(u8, text, self.addedText(item))) return item;
    }
    return null;
}

const Scratch = struct {
    ends: std.ArrayList(usize) = .empty,
    symbols: std.ArrayList(u32) = .empty,

    fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.ends.deinit(allocator);
        self.symbols.deinit(allocator);
    }
};

fn encodeRun(self: HfBpe, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32), scratch: *Scratch) Error!void {
    if (text.len == 0) return;
    scratch.ends.clearRetainingCapacity();
    switch (self.pattern) {
        .qwen => try pretokenize_qwen.split(allocator, text, &scratch.ends),
        .llama3 => pretokenize_llama.split(allocator, text, &scratch.ends) catch |err| return switch (err) {
            error.Malformed => error.InvalidUtf8,
            error.OutOfMemory => error.OutOfMemory,
        },
    }
    var start: usize = 0;
    for (scratch.ends.items) |end| {
        try self.encodePiece(allocator, text[start..end], out, scratch);
        start = end;
    }
}

const no_rank = std.math.maxInt(u32);

fn encodePiece(self: HfBpe, allocator: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32), scratch: *Scratch) Error!void {
    if (self.whole) |map| {
        if (map.get(piece)) |id| return out.append(allocator, id);
    }
    const symbols = &scratch.symbols;
    symbols.clearRetainingCapacity();
    for (piece) |b| try symbols.append(allocator, self.byte_ids[b]);

    // The pair with the lowest rank merges first. The leftmost wins a tie.
    while (symbols.items.len > 1) {
        var best_rank: u32 = no_rank;
        var best: usize = 0;
        for (symbols.items[0 .. symbols.items.len - 1], symbols.items[1..], 0..) |a, b, i| {
            const merge = self.merges.get(pairKey(a, b)) orelse continue;
            if (merge.rank < best_rank) {
                best_rank = merge.rank;
                best = i;
            }
        }
        if (best_rank == no_rank) break;
        const merge = self.merges.get(pairKey(symbols.items[best], symbols.items[best + 1])).?;
        symbols.items[best] = merge.id;
        _ = symbols.orderedRemove(best + 1);
    }
    try out.appendSlice(allocator, symbols.items);
}

/// The bytes of one token. An added token comes out as its text.
pub fn tokenBytes(self: HfBpe, id: u32) Error![]const u8 {
    if (id >= self.vocabSize()) return error.InvalidId;
    return self.bytes[self.offsets[id]..self.offsets[id + 1]];
}

/// Returns the bytes of `ids`. The caller owns the slice.
pub fn decode(self: HfBpe, allocator: std.mem.Allocator, ids: []const u32) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (ids) |id| try out.appendSlice(allocator, try self.tokenBytes(id));
    return out.toOwnedSlice(allocator);
}

// The readers allocate from an arena that `init` drops, so they free nothing.

const Text = struct { text: []const u8 };

fn textOf(token: std.json.Token) ?Text {
    return switch (token) {
        .string, .allocated_string => |s| .{ .text = s },
        else => null,
    };
}

fn nextToken(scanner: *std.json.Scanner, arena: std.mem.Allocator) Error!std.json.Token {
    return scanner.nextAlloc(arena, .alloc_if_needed) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
}

fn nextText(scanner: *std.json.Scanner, arena: std.mem.Allocator) Error!Text {
    return textOf(try nextToken(scanner, arena)) orelse error.Malformed;
}

fn nextKey(scanner: *std.json.Scanner, arena: std.mem.Allocator) Error!?Text {
    const token = try nextToken(scanner, arena);
    if (token == .object_end) return null;
    return textOf(token) orelse error.Malformed;
}

fn nextNumber(scanner: *std.json.Scanner, arena: std.mem.Allocator) Error!u32 {
    const text = switch (try nextToken(scanner, arena)) {
        .number, .allocated_number => |s| s,
        else => return error.Malformed,
    };
    return std.fmt.parseInt(u32, text, 10) catch error.Malformed;
}

fn expect(scanner: *std.json.Scanner, comptime tag: std.meta.Tag(std.json.Token)) Error!void {
    const token = scanner.next() catch return error.Malformed;
    if (token != tag) return error.Malformed;
}

fn readAdded(scanner: *std.json.Scanner, arena: std.mem.Allocator, raw: *Raw) Error!void {
    try expect(scanner, .array_begin);
    while (true) {
        const token = scanner.next() catch return error.Malformed;
        if (token == .array_end) return;
        if (token != .object_begin) return error.Malformed;
        var id: ?u32 = null;
        var special = false;
        var span: ?[2]u32 = null;
        while (try nextKey(scanner, arena)) |key| {
            if (std.mem.eql(u8, key.text, "id")) {
                id = try nextNumber(scanner, arena);
            } else if (std.mem.eql(u8, key.text, "content")) {
                const value = try nextText(scanner, arena);
                const start = std.math.cast(u32, raw.added_bytes.items.len) orelse return error.Malformed;
                try raw.added_bytes.appendSlice(arena, value.text);
                span = .{ start, @intCast(value.text.len) };
            } else if (std.mem.eql(u8, key.text, "special")) {
                special = switch (scanner.next() catch return error.Malformed) {
                    .true => true,
                    .false => false,
                    else => return error.Malformed,
                };
            } else {
                scanner.skipValue() catch return error.Malformed;
            }
        }
        if (id == null or span == null) return error.Malformed;
        try raw.added.append(arena, .{ .id = id.?, .special = special, .start = span.?[0], .len = span.?[1] });
    }
}

/// Reads the pre-tokenizer and says which pattern it holds. A `Regex` of another pattern gives
/// null.
fn readPattern(scanner: *std.json.Scanner, arena: std.mem.Allocator) Error!?Pattern {
    var depth: usize = 0;
    var found: ?Pattern = null;
    var want_value = false;
    while (true) {
        const token = try nextToken(scanner, arena);
        switch (token) {
            .object_begin, .array_begin => depth += 1,
            .object_end, .array_end => depth -= 1,
            else => if (textOf(token)) |item| {
                if (want_value) {
                    found = for (std.enums.values(Pattern)) |candidate| {
                        if (std.mem.eql(u8, item.text, candidate.source())) break candidate;
                    } else return null;
                    want_value = false;
                } else if (std.mem.eql(u8, item.text, "Regex")) {
                    want_value = true;
                }
            },
        }
        if (depth == 0) return found;
    }
}

fn readModel(scanner: *std.json.Scanner, arena: std.mem.Allocator, raw: *Raw) Error!void {
    try expect(scanner, .object_begin);
    while (try nextKey(scanner, arena)) |key| {
        if (std.mem.eql(u8, key.text, "vocab")) {
            try expect(scanner, .object_begin);
            while (try nextKey(scanner, arena)) |entry| {
                try raw.vocab.put(arena, try arena.dupe(u8, entry.text), try nextNumber(scanner, arena));
            }
        } else if (std.mem.eql(u8, key.text, "merges")) {
            try readMerges(scanner, arena, raw);
        } else if (std.mem.eql(u8, key.text, "ignore_merges")) {
            raw.ignore_merges = switch (scanner.next() catch return error.Malformed) {
                .true => true,
                .false => false,
                else => return error.Malformed,
            };
        } else {
            scanner.skipValue() catch return error.Malformed;
        }
    }
}

fn readMerges(scanner: *std.json.Scanner, arena: std.mem.Allocator, raw: *Raw) Error!void {
    try expect(scanner, .array_begin);
    while (true) {
        const token = try nextToken(scanner, arena);
        switch (token) {
            .array_end => return,
            .array_begin => {
                // The newer form is a list of two strings.
                const a = try nextText(scanner, arena);
                const b = try nextText(scanner, arena);
                try raw.merge_text.appendSlice(arena, a.text);
                try raw.merge_text.append(arena, ' ');
                try raw.merge_text.appendSlice(arena, b.text);
                try expect(scanner, .array_end);
            },
            else => try raw.merge_text.appendSlice(arena, (textOf(token) orelse return error.Malformed).text),
        }
        try raw.merge_ends.append(arena, std.math.cast(u32, raw.merge_text.items.len) orelse return error.Malformed);
    }
}
