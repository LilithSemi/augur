//! The tekken tokenizer: byte level BPE where a token's rank is its merge priority, read from
//! `tekken.json`. The first `special_count` ids are control tokens and the id of an ordinary
//! token is that count plus its rank.

const std = @import("std");
const pretokenize = @import("tekken_pretokenize.zig");

/// The only pre-tokenization pattern that `init` accepts.
pub const pattern = pretokenize.pattern;

pub const Error = error{
    Malformed,
    UnsupportedPattern,
    InvalidUtf8,
    InvalidId,
    UnknownToken,
} || std.mem.Allocator.Error;

pub const bos_id: u32 = 1;
pub const eos_id: u32 = 2;

pub const EncodeOptions = struct {
    bos: bool = false,
    /// Turn the text of a control token, such as `[INST]`, into its single id. Off, the text is
    /// spelled out like any other characters.
    parse_specials: bool = false,
};

const Tekken = @This();

allocator: std.mem.Allocator,
bytes: []u8,
offsets: []u32,
ranks: std.StringHashMapUnmanaged(u32),
special_bytes: []u8,
special_offsets: []u32,
/// Control tokens with printable names, longest first.
markers: []u32,

pub fn init(allocator: std.mem.Allocator, json: []const u8) Error!Tekken {
    var scanner = std.json.Scanner.initCompleteInput(allocator, json);
    defer scanner.deinit();

    var bytes: std.ArrayList(u8) = .empty;
    errdefer bytes.deinit(allocator);
    var offsets: std.ArrayList(u32) = .empty;
    errdefer offsets.deinit(allocator);
    var special_bytes: std.ArrayList(u8) = .empty;
    errdefer special_bytes.deinit(allocator);
    var special_offsets: std.ArrayList(u32) = .empty;
    errdefer special_offsets.deinit(allocator);
    var special_count: ?u64 = null;

    try expect(&scanner, .object_begin);
    while (true) {
        const key = try nextKey(&scanner, allocator) orelse break;
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.text, "config")) {
            special_count = try readConfig(&scanner, allocator);
        } else if (std.mem.eql(u8, key.text, "vocab")) {
            try readVocab(&scanner, allocator, &bytes, &offsets);
        } else if (std.mem.eql(u8, key.text, "special_tokens")) {
            try readSpecials(&scanner, allocator, &special_bytes, &special_offsets);
        } else {
            scanner.skipValue() catch return error.Malformed;
        }
    }

    const count = special_count orelse return error.Malformed;
    if (offsets.items.len < 2 or special_offsets.items.len != count + 1) return error.Malformed;

    const bytes_owned = try bytes.toOwnedSlice(allocator);
    errdefer allocator.free(bytes_owned);
    const offsets_owned = try offsets.toOwnedSlice(allocator);
    errdefer allocator.free(offsets_owned);
    const special_bytes_owned = try special_bytes.toOwnedSlice(allocator);
    errdefer allocator.free(special_bytes_owned);
    const special_offsets_owned = try special_offsets.toOwnedSlice(allocator);
    errdefer allocator.free(special_offsets_owned);

    var ranks: std.StringHashMapUnmanaged(u32) = .empty;
    errdefer ranks.deinit(allocator);
    try ranks.ensureTotalCapacity(allocator, @intCast(offsets_owned.len - 1));
    for (0..offsets_owned.len - 1) |rank| {
        const entry = ranks.getOrPutAssumeCapacity(bytes_owned[offsets_owned[rank]..offsets_owned[rank + 1]]);
        if (entry.found_existing) return error.Malformed;
        entry.value_ptr.* = @intCast(rank);
    }

    var self: Tekken = .{
        .allocator = allocator,
        .bytes = bytes_owned,
        .offsets = offsets_owned,
        .ranks = ranks,
        .special_bytes = special_bytes_owned,
        .special_offsets = special_offsets_owned,
        .markers = &.{},
    };
    self.markers = try self.collectMarkers();
    return self;
}

pub fn deinit(self: *Tekken) void {
    self.allocator.free(self.markers);
    self.allocator.free(self.special_offsets);
    self.allocator.free(self.special_bytes);
    self.ranks.deinit(self.allocator);
    self.allocator.free(self.offsets);
    self.allocator.free(self.bytes);
    self.* = undefined;
}

pub fn specialCount(self: Tekken) u32 {
    return @intCast(self.special_offsets.len - 1);
}

pub fn vocabSize(self: Tekken) u32 {
    return self.specialCount() + @as(u32, @intCast(self.offsets.len - 1));
}

pub fn isSpecial(self: Tekken, id: u32) bool {
    return id < self.specialCount();
}

pub fn specialText(self: Tekken, id: u32) []const u8 {
    std.debug.assert(self.isSpecial(id));
    return self.special_bytes[self.special_offsets[id]..self.special_offsets[id + 1]];
}

fn collectMarkers(self: Tekken) Error![]u32 {
    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(self.allocator);
    var id: u32 = 0;
    while (id < self.specialCount()) : (id += 1) {
        const text = self.specialText(id);
        if (text.len == 0 or std.mem.startsWith(u8, text, "<SPECIAL_")) continue;
        try list.append(self.allocator, id);
    }
    std.mem.sortUnstable(u32, list.items, self, longerText);
    return list.toOwnedSlice(self.allocator);
}

fn longerText(self: Tekken, a: u32, b: u32) bool {
    return self.specialText(a).len > self.specialText(b).len;
}

/// Returns the token ids of `text`. The caller owns the slice.
pub fn encode(self: Tekken, allocator: std.mem.Allocator, text: []const u8, options: EncodeOptions) Error![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(allocator);
    if (options.bos) try out.append(allocator, bos_id);

    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);

    var run_start: usize = 0;
    var i: usize = 0;
    while (options.parse_specials and i < text.len) {
        const marker = self.markerAt(text[i..]) orelse {
            i += 1;
            continue;
        };
        try self.encodeRun(allocator, text[run_start..i], &out, &scratch);
        try out.append(allocator, marker);
        i += self.specialText(marker).len;
        run_start = i;
    }
    try self.encodeRun(allocator, text[run_start..], &out, &scratch);
    return out.toOwnedSlice(allocator);
}

fn markerAt(self: Tekken, text: []const u8) ?u32 {
    if (text[0] != '<' and text[0] != '[') return null;
    for (self.markers) |id| {
        if (std.mem.startsWith(u8, text, self.specialText(id))) return id;
    }
    return null;
}

const Scratch = struct {
    ends: std.ArrayList(usize) = .empty,
    starts: std.ArrayList(u32) = .empty,
    pair_ranks: std.ArrayList(u32) = .empty,

    fn deinit(self: *Scratch, allocator: std.mem.Allocator) void {
        self.ends.deinit(allocator);
        self.starts.deinit(allocator);
        self.pair_ranks.deinit(allocator);
    }
};

fn encodeRun(self: Tekken, allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32), scratch: *Scratch) Error!void {
    if (text.len == 0) return;
    scratch.ends.clearRetainingCapacity();
    try pretokenize.split(allocator, text, &scratch.ends);
    var start: usize = 0;
    for (scratch.ends.items) |end| {
        try self.encodePiece(allocator, text[start..end], out, scratch);
        start = end;
    }
}

const no_rank = std.math.maxInt(u32);

fn encodePiece(self: Tekken, allocator: std.mem.Allocator, piece: []const u8, out: *std.ArrayList(u32), scratch: *Scratch) Error!void {
    const base = self.specialCount();
    if (self.ranks.get(piece)) |rank| {
        try out.append(allocator, base + rank);
        return;
    }

    const starts = &scratch.starts;
    const pair_ranks = &scratch.pair_ranks;
    starts.clearRetainingCapacity();
    pair_ranks.clearRetainingCapacity();
    for (0..piece.len + 1) |i| try starts.append(allocator, @intCast(i));
    for (0..piece.len - 1) |i| try pair_ranks.append(allocator, self.pairRank(piece, starts.items, i));

    while (true) {
        var best: usize = 0;
        var best_rank: u32 = no_rank;
        for (pair_ranks.items, 0..) |rank, i| {
            if (rank < best_rank) {
                best_rank = rank;
                best = i;
            }
        }
        if (best_rank == no_rank) break;

        _ = starts.orderedRemove(best + 1);
        if (best + 1 < pair_ranks.items.len) _ = pair_ranks.orderedRemove(best + 1);
        pair_ranks.items.len = starts.items.len - 2;
        if (best < pair_ranks.items.len) pair_ranks.items[best] = self.pairRank(piece, starts.items, best);
        if (best > 0) pair_ranks.items[best - 1] = self.pairRank(piece, starts.items, best - 1);
    }

    for (starts.items[0 .. starts.items.len - 1], starts.items[1..]) |from, to| {
        const rank = self.ranks.get(piece[from..to]) orelse return error.UnknownToken;
        try out.append(allocator, base + rank);
    }
}

// Rank of the token that merging parts `i` and `i + 1` would make, or `no_rank`.
fn pairRank(self: Tekken, piece: []const u8, starts: []const u32, i: usize) u32 {
    if (i + 2 >= starts.len) return no_rank;
    return self.ranks.get(piece[starts[i]..starts[i + 2]]) orelse no_rank;
}

/// Returns the bytes of `ids`. A control token comes out as its name.
pub fn decode(self: Tekken, allocator: std.mem.Allocator, ids: []const u32) Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const base = self.specialCount();
    for (ids) |id| {
        if (id < base) {
            try out.appendSlice(allocator, self.specialText(id));
        } else if (id < self.vocabSize()) {
            const rank = id - base;
            try out.appendSlice(allocator, self.bytes[self.offsets[rank]..self.offsets[rank + 1]]);
        } else {
            return error.InvalidId;
        }
    }
    return out.toOwnedSlice(allocator);
}

const Text = struct {
    text: []const u8,
    owned: ?[]u8 = null,

    fn deinit(self: Text, allocator: std.mem.Allocator) void {
        if (self.owned) |owned| allocator.free(owned);
    }
};

fn textOf(token: std.json.Token) ?Text {
    return switch (token) {
        .string => |s| .{ .text = s },
        .allocated_string => |s| .{ .text = s, .owned = s },
        else => null,
    };
}

fn nextText(scanner: *std.json.Scanner, allocator: std.mem.Allocator) Error!Text {
    const token = scanner.nextAlloc(allocator, .alloc_if_needed) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    return textOf(token) orelse error.Malformed;
}

fn nextKey(scanner: *std.json.Scanner, allocator: std.mem.Allocator) Error!?Text {
    const token = scanner.nextAlloc(allocator, .alloc_if_needed) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    if (token == .object_end) return null;
    return textOf(token) orelse error.Malformed;
}

fn nextNumber(scanner: *std.json.Scanner, allocator: std.mem.Allocator) Error!u64 {
    const token = scanner.nextAlloc(allocator, .alloc_if_needed) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    return switch (token) {
        .number => |s| std.fmt.parseInt(u64, s, 10) catch error.Malformed,
        .allocated_number => |s| {
            defer allocator.free(s);
            return std.fmt.parseInt(u64, s, 10) catch error.Malformed;
        },
        else => error.Malformed,
    };
}

fn expect(scanner: *std.json.Scanner, comptime tag: std.meta.Tag(std.json.Token)) Error!void {
    const token = scanner.next() catch return error.Malformed;
    if (token != tag) return error.Malformed;
}

fn readConfig(scanner: *std.json.Scanner, allocator: std.mem.Allocator) Error!u64 {
    var special_count: ?u64 = null;
    var pattern_ok = false;
    try expect(scanner, .object_begin);
    while (try nextKey(scanner, allocator)) |key| {
        defer key.deinit(allocator);
        if (std.mem.eql(u8, key.text, "pattern")) {
            const value = try nextText(scanner, allocator);
            defer value.deinit(allocator);
            pattern_ok = std.mem.eql(u8, value.text, pretokenize.pattern);
        } else if (std.mem.eql(u8, key.text, "default_num_special_tokens")) {
            special_count = try nextNumber(scanner, allocator);
        } else {
            scanner.skipValue() catch return error.Malformed;
        }
    }
    if (!pattern_ok) return error.UnsupportedPattern;
    return special_count orelse error.Malformed;
}

fn readVocab(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    bytes: *std.ArrayList(u8),
    offsets: *std.ArrayList(u32),
) Error!void {
    try expect(scanner, .array_begin);
    try offsets.append(allocator, 0);
    const decoder = std.base64.standard.Decoder;
    while (true) {
        const token = scanner.next() catch return error.Malformed;
        if (token == .array_end) break;
        if (token != .object_begin) return error.Malformed;

        var rank: ?u64 = null;
        var have_bytes = false;
        while (try nextKey(scanner, allocator)) |key| {
            defer key.deinit(allocator);
            if (std.mem.eql(u8, key.text, "rank")) {
                rank = try nextNumber(scanner, allocator);
            } else if (std.mem.eql(u8, key.text, "token_bytes")) {
                const value = try nextText(scanner, allocator);
                defer value.deinit(allocator);
                const size = decoder.calcSizeForSlice(value.text) catch return error.Malformed;
                const dest = try bytes.addManyAsSlice(allocator, size);
                decoder.decode(dest, value.text) catch return error.Malformed;
                have_bytes = true;
            } else {
                scanner.skipValue() catch return error.Malformed;
            }
        }
        if (!have_bytes or rank != offsets.items.len - 1) return error.Malformed;
        try offsets.append(allocator, std.math.cast(u32, bytes.items.len) orelse return error.Malformed);
    }
}

fn readSpecials(
    scanner: *std.json.Scanner,
    allocator: std.mem.Allocator,
    bytes: *std.ArrayList(u8),
    offsets: *std.ArrayList(u32),
) Error!void {
    try expect(scanner, .array_begin);
    try offsets.append(allocator, 0);
    while (true) {
        const token = scanner.next() catch return error.Malformed;
        if (token == .array_end) break;
        if (token != .object_begin) return error.Malformed;

        var rank: ?u64 = null;
        var have_text = false;
        while (try nextKey(scanner, allocator)) |key| {
            defer key.deinit(allocator);
            if (std.mem.eql(u8, key.text, "rank")) {
                rank = try nextNumber(scanner, allocator);
            } else if (std.mem.eql(u8, key.text, "token_str")) {
                const value = try nextText(scanner, allocator);
                defer value.deinit(allocator);
                try bytes.appendSlice(allocator, value.text);
                have_text = true;
            } else {
                scanner.skipValue() catch return error.Malformed;
            }
        }
        if (!have_text or rank != offsets.items.len - 1) return error.Malformed;
        try offsets.append(allocator, std.math.cast(u32, bytes.items.len) orelse return error.Malformed);
    }
}
