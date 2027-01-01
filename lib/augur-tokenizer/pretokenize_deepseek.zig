//! Splits text into words the way the tokenizer of DeepSeek V3 and later does. Numbers of up to
//! three digits come out first, then runs of Chinese characters and kana, and the rules in
//! `length` split the rest.

const std = @import("std");
const tables = @import("unicode_tables.zig");
const Error = @import("pretokenize.zig").Error;

/// Appends the end of each word as a byte offset.
pub fn split(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(usize)) Error!void {
    var view = std.unicode.Utf8View.init(text) catch return error.Malformed;
    var it = view.iterator();
    var points: std.ArrayList(u21) = .empty;
    defer points.deinit(gpa);
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(gpa);
    while (it.nextCodepoint()) |point| {
        try points.append(gpa, point);
        try ends.append(gpa, it.i);
    }

    const all = points.items;
    var pos: usize = 0;
    while (pos < all.len) {
        const start = pos;
        const kind = Kind.of(all[pos]);
        while (pos < all.len and Kind.of(all[pos]) == kind) : (pos += 1) {
            if (kind == .number and pos - start == 3) break;
        }
        if (kind != .other) {
            try out.append(gpa, ends.items[pos - 1]);
            continue;
        }
        var at = start;
        while (at < pos) {
            var end = at + length(all[at..pos]);
            // Characters that no rule takes stay together.
            if (end == at) {
                end += 1;
                while (end < pos and length(all[end..pos]) == 0) end += 1;
            }
            try out.append(gpa, ends.items[end - 1]);
            at = end;
        }
    }
}

const Kind = enum {
    number,
    han,
    other,

    fn of(point: u21) Kind {
        if (tables.isNumber(point)) return .number;
        return switch (point) {
            0x3040...0x30ff, 0x4e00...0x9fa5 => .han,
            else => .other,
        };
    }
};

fn isWord(point: u21) bool {
    return tables.flagsOf(point) & (tables.letter | tables.accent_mark) != 0;
}

fn isMark(point: u21) bool {
    return tables.flagsOf(point) & (tables.punctuation | tables.symbol) != 0;
}

fn isBreak(point: u21) bool {
    return point == '\r' or point == '\n';
}

fn isLatin(point: u21) bool {
    return point < 128 and std.ascii.isAlphabetic(@intCast(point));
}

fn run(text: []const u21, from: usize, comptime test_: fn (u21) bool) usize {
    var at = from;
    while (at < text.len and test_(text[at])) at += 1;
    return at;
}

/// The length of the first word, or zero when no rule matches at the start.
fn length(text: []const u21) usize {
    const first = text[0];
    const second: u21 = if (text.len > 1) text[1] else 0;

    // [!-/:-~][A-Za-z]+
    if (first < 128 and isMark(first) and isLatin(second)) return run(text, 1, isLatin);

    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    const leads = !isBreak(first) and !isMark(first) and tables.flagsOf(first) & tables.letter == 0;
    if (isWord(first) or (leads and text.len > 1 and isWord(second))) return run(text, 1, isWord);

    // ' ?[\p{P}\p{S}]+[\r\n]*'
    const from: usize = @intFromBool(first == ' ');
    const marks = run(text, from, isMark);
    if (marks > from) return run(text, marks, isBreak);

    // \s*[\r\n]+
    const blank = run(text, 0, tables.isWhitespace);
    var last = blank;
    while (last > 0) : (last -= 1) if (isBreak(text[last - 1])) return last;

    // \s+(?!\S)|\s+
    return if (blank > 1 and blank < text.len) blank - 1 else blank;
}

const Case = []const []const u8;

/// The splits of the published `tokenizer.json`.
const reference = [_]Case{
    &.{ "Hello", " world" },
    &.{ "it", "'s", " ", "123", "45", " o", "'clock" },
    &.{ "foo", "_bar", "(x", ")=.", "name", "->", "y" },
    &.{ "a", "\n\n", " ", " b", " \n", " c" },
    &.{ " ", " two", " ", " spaces", "  " },
    &.{ "\u{65e5}\u{672c}\u{8a9e}\u{3068}", "kanji", "\u{6f22}\u{5b57}", "123" },
    &.{ "price", ":", " $", "5", ".", "99", "!\n\n", "next" },
    &.{ "\tif", " (", "x", ")", " {\n", "\t", "\treturn", ";\n", "\t", "}" },
    &.{ "e\u{301}te\u{301}", " na\u{ef}ve" },
    &.{ "\u{200b}zero", "\u{200b}width" },
    &.{ "...", "wait", "--", "what", "?!" },
    &.{ "#include", " <", "stdio", ".h", ">" },
    &.{ "x", "\u{b2}", "+", "\u{bd}" },
    &.{ "\u{c548}\u{b155}\u{d558}\u{c138}\u{c694}", " \u{c138}\u{acc4}" },
    &.{ "\u{1f642}\u{1f642}", " ok" },
    &.{ " ", "\u{a0}nb" },
    &.{ "-", "5", " %", " ", "3" },
    &.{ "a", ".b", ".C", "1", ".d" },
};

test "words split as the published tokenizer splits them" {
    const gpa = std.testing.allocator;
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(gpa);
    for (reference) |words| {
        const text = try std.mem.concat(gpa, u8, words);
        defer gpa.free(text);
        ends.clearRetainingCapacity();
        try split(gpa, text, &ends);
        var end: usize = 0;
        for (words, 0..) |word, i| {
            end += word.len;
            try std.testing.expectEqual(end, ends.items[i]);
        }
        try std.testing.expectEqual(words.len, ends.items.len);
    }
}
