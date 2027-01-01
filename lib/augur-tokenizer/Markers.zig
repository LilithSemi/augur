//! The tokens that stand for themselves in a text, such as `<|user|>`, and their ids.

const std = @import("std");
const Vocab = @import("Vocab.zig").Vocab;
const TokenId = @import("Vocab.zig").TokenId;

const Markers = @This();

/// The longest first, so that a marker is not cut short by one that begins it.
entries: []const Entry,
/// The bytes that a marker can begin with. Most text has few of them.
leads: std.StaticBitSet(256),

pub const Entry = struct {
    text: []const u8,
    id: TokenId,
};

pub fn init(gpa: std.mem.Allocator, vocab: *const Vocab) error{OutOfMemory}!Markers {
    var entries: std.ArrayList(Entry) = .empty;
    errdefer entries.deinit(gpa);
    var leads: std.StaticBitSet(256) = .empty;
    for (vocab.texts, vocab.types, 0..) |text, kind, id| {
        if (kind != .control and kind != .user_defined) continue;
        if (text.len == 0) continue;
        try entries.append(gpa, .{ .text = text, .id = @intCast(id) });
        leads.set(text[0]);
    }
    std.mem.sort(Entry, entries.items, {}, longestFirst);
    return .{ .entries = try entries.toOwnedSlice(gpa), .leads = leads };
}

pub fn deinit(self: *Markers, gpa: std.mem.Allocator) void {
    gpa.free(self.entries);
    self.* = undefined;
}

fn longestFirst(_: void, a: Entry, b: Entry) bool {
    return a.text.len > b.text.len;
}

/// The marker that `text` begins with.
pub fn at(self: *const Markers, text: []const u8) ?Entry {
    if (text.len == 0 or !self.leads.isSet(text[0])) return null;
    for (self.entries) |entry| {
        if (std.mem.startsWith(u8, text, entry.text)) return entry;
    }
    return null;
}

/// Where the next marker begins, or the end of the text.
pub fn next(self: *const Markers, text: []const u8, from: usize) usize {
    for (from..text.len) |i| {
        if (self.at(text[i..]) != null) return i;
    }
    return text.len;
}
