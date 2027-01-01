const std = @import("std");
const unicode_tables = @import("unicode_tables.zig");

pub const Error = error{Malformed} || std.mem.Allocator.Error;

pub fn split(allocator: std.mem.Allocator, text: []const u8, out: *std.ArrayList(usize)) Error!void {
    var view = std.unicode.Utf8View.init(text) catch return error.Malformed;
    var iter = view.iterator();

    var codepoints = try std.ArrayList(u21).initCapacity(allocator, 0);
    defer codepoints.deinit(allocator);

    var byte_offsets = try std.ArrayList(usize).initCapacity(allocator, 0);
    defer byte_offsets.deinit(allocator);

    try byte_offsets.append(allocator, 0);

    var byte_pos: usize = 0;
    while (iter.nextCodepointSlice()) |slice| {
        byte_pos += slice.len;
        try byte_offsets.append(allocator, byte_pos);
        if (slice.len == 1) {
            try codepoints.append(allocator, slice[0]);
        } else {
            const cp = std.unicode.utf8Decode(slice) catch return error.Malformed;
            try codepoints.append(allocator, cp);
        }
    }

    const cps = codepoints.items;
    var pos: usize = 0;

    while (pos < cps.len) {
        const cp = cps[pos];

        if (cp == '\'' and pos + 1 < cps.len) {
            const next_raw = cps[pos + 1];
            const next = if (next_raw < 128) std.ascii.toLower(@as(u8, @intCast(next_raw))) else @as(u21, next_raw);

            if (next == 's' or next == 't' or next == 'm' or next == 'd') {
                try out.append(allocator, byte_offsets.items[pos + 2]);
                pos += 2;
                continue;
            }

            if (pos + 2 < cps.len) {
                const next2_raw = cps[pos + 2];
                const next2 = if (next2_raw < 128) std.ascii.toLower(@as(u8, @intCast(next2_raw))) else @as(u21, next2_raw);
                if ((next == 'r' and next2 == 'e') or
                    (next == 'v' and next2 == 'e') or
                    (next == 'l' and next2 == 'l'))
                {
                    try out.append(allocator, byte_offsets.items[pos + 3]);
                    pos += 3;
                    continue;
                }
            }
        }

        const is_letter = unicode_tables.isLetter(cp);
        const is_number = unicode_tables.isNumber(cp);
        const is_not_cr_lf = cp != '\r' and cp != '\n';

        if (is_not_cr_lf and !is_number) {
            const next_is_letter = (pos + 1 < cps.len) and unicode_tables.isLetter(cps[pos + 1]);
            if (is_letter or next_is_letter) {
                pos += 1;
                while (pos < cps.len and unicode_tables.isLetter(cps[pos])) pos += 1;
                try out.append(allocator, byte_offsets.items[pos]);
                continue;
            }
        }

        if (is_number) {
            // Digits emit in groups of at most three. The trailing group must be emitted
            // unconditionally: guarding it on a short group drops any run whose length is a
            // multiple of three, so "007" would vanish entirely.
            var group_start = pos;
            while (pos < cps.len and unicode_tables.isNumber(cps[pos])) {
                pos += 1;
                if (pos - group_start >= 3) {
                    try out.append(allocator, byte_offsets.items[pos]);
                    group_start = pos;
                }
            }
            if (pos > group_start) try out.append(allocator, byte_offsets.items[pos]);
            continue;
        }

        // regex: <space>?[^\s\p{L}\p{N}]+[\r\n]*
        // The optional leading space BELONGS to this rule, so the decision is made on the
        // character after it, never on the space itself. Excluding whitespace here would
        // split " **" into a space and a run, which is not what the vocabulary expects.
        {
            const probe = if (cp == ' ') pos + 1 else pos;
            const runs = probe < cps.len and
                !unicode_tables.isWhitespace(cps[probe]) and
                !unicode_tables.isLetter(cps[probe]) and
                !unicode_tables.isNumber(cps[probe]);

            if (runs) {
                var end = probe;
                while (end < cps.len and
                    !unicode_tables.isWhitespace(cps[end]) and
                    !unicode_tables.isLetter(cps[end]) and
                    !unicode_tables.isNumber(cps[end])) : (end += 1)
                {}
                while (end < cps.len and (cps[end] == '\r' or cps[end] == '\n')) end += 1;

                try out.append(allocator, byte_offsets.items[end]);
                pos = end;
                continue;
            }
        }

        var num_whitespaces: usize = 0;
        var last_end_r_or_n: usize = 0;

        while (pos + num_whitespaces < cps.len and unicode_tables.isWhitespace(cps[pos + num_whitespaces])) {
            const cpt2 = cps[pos + num_whitespaces];
            if (cpt2 == '\r' or cpt2 == '\n') last_end_r_or_n = pos + num_whitespaces + 1;
            num_whitespaces += 1;
        }

        if (last_end_r_or_n > 0) {
            try out.append(allocator, byte_offsets.items[last_end_r_or_n]);
            pos = last_end_r_or_n;
            continue;
        }

        if (num_whitespaces > 1 and pos + num_whitespaces < cps.len) {
            try out.append(allocator, byte_offsets.items[pos + num_whitespaces - 1]);
            pos += num_whitespaces - 1;
            continue;
        }

        if (num_whitespaces > 0) {
            try out.append(allocator, byte_offsets.items[pos + num_whitespaces]);
            pos += num_whitespaces;
            continue;
        }

        try out.append(allocator, byte_offsets.items[pos + 1]);
        pos += 1;
    }
}

test "empty string produces no words" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);

    try split(std.testing.allocator, "", &out);
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
}

test "Hello world splits as two words" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);

    try split(std.testing.allocator, "Hello world", &out);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
}

test "Hello, world! splits into four parts" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);

    try split(std.testing.allocator, "Hello, world!", &out);
    try std.testing.expectEqual(@as(usize, 4), out.items.len);
}

test "contractions split correctly with case insensitivity" {
    var out1 = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out1.deinit(std.testing.allocator);
    try split(std.testing.allocator, "it's", &out1);
    try std.testing.expectEqual(@as(usize, 2), out1.items.len);

    var out2 = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out2.deinit(std.testing.allocator);
    try split(std.testing.allocator, "IT'S", &out2);
    try std.testing.expectEqual(@as(usize, 2), out2.items.len);
}

test "all contractions split" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);
    try split(std.testing.allocator, "'re 've 'll 'd 'm 't", &out);
    try std.testing.expectEqual(@as(usize, 11), out.items.len);
}

test "numbers split into groups of up to 3" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);
    try split(std.testing.allocator, "1234567", &out);
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
}

test "newlines produce words" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);
    try split(std.testing.allocator, "a\n\nb", &out);
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
}

test "trailing whitespace rule" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);
    try split(std.testing.allocator, "a   b", &out);
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
}

test "non-ASCII letters in one word" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);
    try split(std.testing.allocator, "日本語です", &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
}

test "accented letters are letters" {
    var out = try std.ArrayList(usize).initCapacity(std.testing.allocator, 0);
    defer out.deinit(std.testing.allocator);
    try split(std.testing.allocator, "héllo", &out);
    try std.testing.expectEqual(@as(usize, 1), out.items.len);
}
