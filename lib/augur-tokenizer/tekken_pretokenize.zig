//! The tekken pre-tokenizer. It matches this pattern, which `Tekken.init` checks against the
//! vocabulary file before it accepts it, and tries the alternatives in order:
//!
//!   1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
//!   2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
//!   3. \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//!   4. \p{N}{1,2}
//!   5.  ?[^\s\p{L}\p{N}]+[\r\n/]*
//!   6. \s*[\r\n]+
//!   7. \s+(?!\S)
//!   8. \s+

const std = @import("std");
const classes = @import("tekken_classes.zig");
const unicode_tables = @import("unicode_tables.zig");

pub const Error = error{InvalidUtf8} || std.mem.Allocator.Error;

pub const pattern =
    \\[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

pub const Class = enum(u3) { other = 0, upper = 1, lower = 2, caseless = 3, number = 4, mark = 5 };

pub fn classOf(cp: u21) Class {
    var lo: usize = 0;
    var hi: usize = classes.ranges.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if ((classes.ranges[mid] >> 3) <= cp) lo = mid else hi = mid;
    }
    return @fromBackingInt(@intCast(@as(u3, @truncate(classes.ranges[lo]))));
}

fn isUpperish(cp: u21) bool {
    return switch (classOf(cp)) {
        .upper, .caseless, .mark => true,
        .lower, .number, .other => false,
    };
}

fn isLowerish(cp: u21) bool {
    return switch (classOf(cp)) {
        .lower, .caseless, .mark => true,
        .upper, .number, .other => false,
    };
}

fn isLetter(cp: u21) bool {
    return switch (classOf(cp)) {
        .upper, .lower, .caseless => true,
        .mark, .number, .other => false,
    };
}

fn isNumber(cp: u21) bool {
    return classOf(cp) == .number;
}

fn isSpace(cp: u21) bool {
    return unicode_tables.isWhitespace(cp);
}

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn isSymbol(cp: u21) bool {
    return !isSpace(cp) and !isLetter(cp) and !isNumber(cp);
}

/// Appends the end byte offset of every piece of `text` to `out`.
pub fn split(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(usize)) Error!void {
    var view = std.unicode.Utf8View.init(text) catch return error.InvalidUtf8;
    var iter = view.iterator();

    var cps: std.ArrayList(u21) = .empty;
    defer cps.deinit(allocator);
    var offsets: std.ArrayList(usize) = .empty;
    defer offsets.deinit(allocator);

    var byte_pos: usize = 0;
    try offsets.append(allocator, 0);
    while (iter.nextCodepointSlice()) |slice| {
        byte_pos += slice.len;
        try offsets.append(allocator, byte_pos);
        try cps.append(allocator, std.unicode.utf8Decode(slice) catch return error.InvalidUtf8);
    }

    var pos: usize = 0;
    while (pos < cps.items.len) {
        const end = matchAt(cps.items, pos);
        std.debug.assert(end > pos);
        try out.append(allocator, offsets.items[end]);
        pos = end;
    }
}

/// Returns the end of the first piece that starts at `pos`. The alternatives cover every code
/// point, so a piece is never empty.
fn matchAt(cps: []const u21, pos: usize) usize {
    if (wordAt(cps, pos)) |end| return end;
    if (isNumber(cps[pos])) return digitsAt(cps, pos);
    if (symbolsAt(cps, pos)) |end| return end;
    return spaceAt(cps, pos);
}

fn wordAt(cps: []const u21, pos: usize) ?usize {
    const c = cps[pos];
    if (!isNewline(c) and !isLetter(c) and !isNumber(c)) {
        if (lowerEnding(cps, pos + 1)) |end| return end;
        if (upperEnding(cps, pos + 1)) |end| return end;
    }
    return lowerEnding(cps, pos) orelse upperEnding(cps, pos);
}

// Upper*, then Lower+. The upper run gives characters back until a lower one follows.
fn lowerEnding(cps: []const u21, start: usize) ?usize {
    var k = start;
    while (k < cps.len and isUpperish(cps[k])) k += 1;
    while (true) {
        if (k < cps.len and isLowerish(cps[k])) {
            while (k < cps.len and isLowerish(cps[k])) k += 1;
            return k;
        }
        if (k == start) return null;
        k -= 1;
    }
}

// Upper+, then Lower*.
fn upperEnding(cps: []const u21, start: usize) ?usize {
    var k = start;
    while (k < cps.len and isUpperish(cps[k])) k += 1;
    if (k == start) return null;
    while (k < cps.len and isLowerish(cps[k])) k += 1;
    return k;
}

// A run of n digits splits from the right into groups of three, so the first group holds the
// remainder.
fn digitsAt(cps: []const u21, pos: usize) usize {
    var n: usize = 0;
    while (pos + n < cps.len and isNumber(cps[pos + n])) n += 1;
    const group = if (n % 3 == 0) 3 else n % 3;
    return pos + group;
}

fn symbolsAt(cps: []const u21, pos: usize) ?usize {
    var k = pos;
    if (cps[k] == ' ') k += 1;
    if (k >= cps.len or !isSymbol(cps[k])) return null;
    while (k < cps.len and isSymbol(cps[k])) k += 1;
    while (k < cps.len and (isNewline(cps[k]) or cps[k] == '/')) k += 1;
    return k;
}

fn spaceAt(cps: []const u21, pos: usize) usize {
    var end = pos;
    var last_newline: ?usize = null;
    while (end < cps.len and isSpace(cps[end])) : (end += 1) {
        if (isNewline(cps[end])) last_newline = end;
    }
    if (last_newline) |k| return k + 1;
    if (end == cps.len or end - pos == 1) return end;
    return end - 1;
}
