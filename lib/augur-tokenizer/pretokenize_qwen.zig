//! The pre-tokenizer of Qwen3.8-Flash-Next. It matches this pattern, which `HfBpe.init`
//! checks against `tokenizer.json`, and tries the alternatives in order:
//!
//!   1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
//!   2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//!   3. \p{N}
//!   4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//!   5. \s*[\r\n]+
//!   6. \s+(?!\S)
//!   7. \s+

const std = @import("std");
const tekken = @import("tekken_pretokenize.zig");
const unicode_tables = @import("unicode_tables.zig");

pub const Error = error{InvalidUtf8} || std.mem.Allocator.Error;

pub const pattern =
    \\(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
;

fn isLetter(cp: u21) bool {
    return switch (tekken.classOf(cp)) {
        .upper, .lower, .caseless => true,
        .mark, .number, .other => false,
    };
}

fn isLetterOrMark(cp: u21) bool {
    return switch (tekken.classOf(cp)) {
        .upper, .lower, .caseless, .mark => true,
        .number, .other => false,
    };
}

fn isNumber(cp: u21) bool {
    return tekken.classOf(cp) == .number;
}

fn isSpace(cp: u21) bool {
    return unicode_tables.isWhitespace(cp);
}

fn isNewline(cp: u21) bool {
    return cp == '\r' or cp == '\n';
}

fn isSymbol(cp: u21) bool {
    return !isSpace(cp) and !isLetterOrMark(cp) and !isNumber(cp);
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

/// The end of the first piece that starts at `pos`. The alternatives cover every code point,
/// so a piece is never empty.
fn matchAt(cps: []const u21, pos: usize) usize {
    if (contractionAt(cps, pos)) |end| return end;
    if (wordAt(cps, pos)) |end| return end;
    if (isNumber(cps[pos])) return pos + 1;
    if (symbolsAt(cps, pos)) |end| return end;
    return spaceAt(cps, pos);
}

fn lower(cp: u21) u21 {
    return if (cp < 128) std.ascii.toLower(@intCast(cp)) else cp;
}

fn contractionAt(cps: []const u21, pos: usize) ?usize {
    if (cps[pos] != '\'' or pos + 1 >= cps.len) return null;
    switch (lower(cps[pos + 1])) {
        's', 't', 'm', 'd' => return pos + 2,
        'r' => if (pos + 2 < cps.len and lower(cps[pos + 2]) == 'e') return pos + 3,
        'v' => if (pos + 2 < cps.len and lower(cps[pos + 2]) == 'e') return pos + 3,
        'l' => if (pos + 2 < cps.len and lower(cps[pos + 2]) == 'l') return pos + 3,
        else => {},
    }
    return null;
}

fn wordAt(cps: []const u21, pos: usize) ?usize {
    const c = cps[pos];
    if (!isNewline(c) and !isLetter(c) and !isNumber(c) and pos + 1 < cps.len and isLetterOrMark(cps[pos + 1])) {
        return runEnd(cps, pos + 1);
    }
    if (isLetterOrMark(c)) return runEnd(cps, pos);
    return null;
}

fn runEnd(cps: []const u21, start: usize) usize {
    var k = start;
    while (k < cps.len and isLetterOrMark(cps[k])) k += 1;
    return k;
}

fn symbolsAt(cps: []const u21, pos: usize) ?usize {
    var k = pos;
    if (cps[k] == ' ') k += 1;
    if (k >= cps.len or !isSymbol(cps[k])) return null;
    while (k < cps.len and isSymbol(cps[k])) k += 1;
    while (k < cps.len and isNewline(cps[k])) k += 1;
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
