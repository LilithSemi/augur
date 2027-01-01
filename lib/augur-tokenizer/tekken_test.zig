const std = @import("std");
const Tekken = @import("Tekken.zig");
const pretokenize = @import("tekken_pretokenize.zig");

const Case = struct { text: []const u8, bos: bool, ids: []const u32 };

// A cut of the real vocabulary. Every token keeps its real rank, so the ids of the first
// two cases are the ones the full vocabulary gives. A rank with no entry below is filled
// with a token no input can produce. The expected ids come from mistral-common 1.13.1
// reading the same vocabulary.
const named_specials = [_]struct { u32, []const u8 }{
    .{ 0, "<unk>" },
    .{ 1, "<s>" },
    .{ 2, "</s>" },
    .{ 3, "[INST]" },
    .{ 4, "[/INST]" },
    .{ 5, "[AVAILABLE_TOOLS]" },
    .{ 6, "[/AVAILABLE_TOOLS]" },
    .{ 7, "[TOOL_RESULTS]" },
    .{ 8, "[/TOOL_RESULTS]" },
    .{ 9, "[TOOL_CALLS]" },
    .{ 10, "[IMG]" },
    .{ 11, "<pad>" },
    .{ 12, "[IMG_BREAK]" },
    .{ 13, "[IMG_END]" },
    .{ 14, "[PREFIX]" },
    .{ 15, "[MIDDLE]" },
    .{ 16, "[SUFFIX]" },
    .{ 17, "[SYSTEM_PROMPT]" },
    .{ 18, "[/SYSTEM_PROMPT]" },
    .{ 19, "[TOOL_CONTENT]" },
    .{ 24, "[AUDIO]" },
    .{ 25, "[BEGIN_AUDIO]" },
    .{ 32, "[ARGS]" },
    .{ 33, "[CALL_ID]" },
    .{ 34, "[THINK]" },
    .{ 35, "[/THINK]" },
    .{ 36, "[MODEL_SETTINGS]" },
    .{ 37, "[/MODEL_SETTINGS]" },
};

const ranks = [_]struct { u32, []const u8 }{
    .{ 256, "  " },
    .{ 257, "    " },
    .{ 258, "er" },
    .{ 259, "en" },
    .{ 260, "in" },
    .{ 261, " d" },
    .{ 262, "on" },
    .{ 263, " a" },
    .{ 265, " t" },
    .{ 266, "\x0a\x0a" },
    .{ 270, "or" },
    .{ 271, "an" },
    .{ 274, " c" },
    .{ 275, "ar" },
    .{ 280, "re" },
    .{ 281, "is" },
    .{ 282, "al" },
    .{ 284, "   " },
    .{ 285, "it" },
    .{ 287, "he" },
    .{ 288, "le" },
    .{ 290, "as" },
    .{ 292, "ic" },
    .{ 294, " e" },
    .{ 302, " f" },
    .{ 303, " o" },
    .{ 313, "\xe2\x80" },
    .{ 314, "el" },
    .{ 319, "ur" },
    .{ 320, " in" },
    .{ 322, "ing" },
    .{ 326, " w" },
    .{ 327, " the" },
    .{ 328, "id" },
    .{ 338, " (" },
    .{ 343, "\xe3\x80" },
    .{ 351, " an" },
    .{ 361, "ra" },
    .{ 362, "\xe3\x80\x82" },
    .{ 370, " re" },
    .{ 372, "00" },
    .{ 375, "em" },
    .{ 380, " $" },
    .{ 389, " -" },
    .{ 398, " of" },
    .{ 408, " I" },
    .{ 413, " and" },
    .{ 424, " en" },
    .{ 446, "ce" },
    .{ 460, " is" },
    .{ 466, " F" },
    .{ 468, "**" },
    .{ 473, "ap" },
    .{ 484, "de" },
    .{ 497, ".." },
    .{ 517, " on" },
    .{ 518, "//" },
    .{ 546, "ver" },
    .{ 566, "our" },
    .{ 586, "ine" },
    .{ 605, "pr" },
    .{ 623, "ord" },
    .{ 632, " do" },
    .{ 640, "ne" },
    .{ 651, "ve" },
    .{ 690, "12" },
    .{ 694, "eg" },
    .{ 706, "\xe3\x81" },
    .{ 708, ":\x0a" },
    .{ 709, "urn" },
    .{ 772, "turn" },
    .{ 793, " we" },
    .{ 828, "ase" },
    .{ 841, "ide" },
    .{ 853, "</" },
    .{ 854, "ice" },
    .{ 875, " x" },
    .{ 919, " return" },
    .{ 923, " //" },
    .{ 954, "ance" },
    .{ 975, "ll" },
    .{ 1083, "'s" },
    .{ 1104, "..." },
    .{ 1142, " **" },
    .{ 1352, "ca" },
    .{ 1354, "sp" },
    .{ 1391, " #" },
    .{ 1471, "AR" },
    .{ 1585, "line" },
    .{ 1599, "The" },
    .{ 1648, " ind" },
    .{ 1733, "\x0a\x0a\x0a" },
    .{ 1783, "itle" },
    .{ 1828, " word" },
    .{ 1884, "def" },
    .{ 1906, " one" },
    .{ 1919, "wo" },
    .{ 2027, " cap" },
    .{ 2078, " don" },
    .{ 2208, " end" },
    .{ 2218, "'t" },
    .{ 2242, "ld" },
    .{ 2293, " --" },
    .{ 2362, "word" },
    .{ 2374, " they" },
    .{ 2522, "ital" },
    .{ 2620, "):\x0a" },
    .{ 2960, "ining" },
    .{ 2978, "(x" },
    .{ 3100, "42" },
    .{ 3195, " two" },
    .{ 3440, "56" },
    .{ 3586, " wor" },
    .{ 3607, "ega" },
    .{ 4178, " Fr" },
    .{ 4326, "007" },
    .{ 4760, "\xe3\x81\xae" },
    .{ 5205, " title" },
    .{ 5466, "'m" },
    .{ 5872, "\xcc\x81" },
    .{ 5932, "Ser" },
    .{ 6451, " world" },
    .{ 6863, ".y" },
    .{ 7600, "Bar" },
    .{ 7815, " four" },
    .{ 8056, " capital" },
    .{ 8177, "case" },
    .{ 8420, "'ll" },
    .{ 8768, "123" },
    .{ 8875, " ok" },
    .{ 8895, "\xf0\x9f" },
    .{ 9188, " France" },
    .{ 9394, " done" },
    .{ 9659, "price" },
    .{ 9785, " IT" },
    .{ 10117, "'ve" },
    .{ 10551, "\xc2\xa0" },
    .{ 10559, "Server" },
    .{ 10723, "Case" },
    .{ 11611, "tra" },
    .{ 11622, "OB" },
};

const cases = [_]Case{
    .{ .text = "The capital of France is", .bos = true, .ids = &.{ 1, 2599, 9056, 1398, 10188, 1460 } },
    .{ .text = "The capital of France is", .bos = false, .ids = &.{ 2599, 9056, 1398, 10188, 1460 } },
    .{ .text = "Hello world", .bos = false, .ids = &.{ 1072, 1314, 1108, 1111, 7451 } },
    .{ .text = "Hello, world!", .bos = false, .ids = &.{ 1072, 1314, 1108, 1111, 1044, 7451, 1033 } },
    .{ .text = "", .bos = false, .ids = &.{} },
    .{ .text = "", .bos = true, .ids = &.{1} },
    .{ .text = "it's IT'S don't we've they'll I'd I'm", .bos = false, .ids = &.{ 1285, 2083, 10785, 1039, 1083, 3078, 3218, 1793, 11117, 3374, 9420, 1408, 1039, 1100, 1408, 6466 } },
    .{ .text = "1234567 42 007", .bos = false, .ids = &.{ 1049, 1050, 1051, 1052, 4440, 1055, 1032, 4100, 1032, 5326 } },
    .{ .text = "1 12 123 1234 12345 123456 1234567", .bos = false, .ids = &.{ 1049, 1032, 1690, 1032, 9768, 1032, 1049, 1050, 1051, 1052, 1032, 1690, 1051, 1052, 1053, 1032, 9768, 1052, 4440, 1032, 1049, 1050, 1051, 1052, 4440, 1055 } },
    .{ .text = "a\n\nb\tc  d", .bos = false, .ids = &.{ 1097, 1266, 1098, 1009, 1099, 1032, 1261 } },
    .{ .text = "   leading and trailing   ", .bos = false, .ids = &.{ 1256, 1032, 1288, 1097, 1100, 1322, 1413, 1265, 1361, 1105, 1108, 1322, 1284 } },
    .{ .text = "line one\r\nline two\r\n\r\nline four\n", .bos = false, .ids = &.{ 2585, 2906, 1013, 1010, 2585, 4195, 1013, 1010, 1013, 1010, 2585, 8815, 1010 } },
    .{ .text = "word   \n   word", .bos = false, .ids = &.{ 3362, 1284, 1010, 1256, 2828 } },
    .{ .text = "trailing newline\n", .bos = false, .ids = &.{ 12611, 1105, 1108, 1322, 1032, 1640, 1119, 2585, 1010 } },
    .{ .text = "\n\n\n", .bos = false, .ids = &.{2733} },
    .{ .text = " ", .bos = false, .ids = &.{1032} },
    .{ .text = "    ", .bos = false, .ids = &.{1257} },
    .{ .text = "def f(x):\n    return x ** 2  # square\n", .bos = false, .ids = &.{ 2884, 1302, 3978, 3620, 1284, 1919, 1875, 2142, 1032, 1050, 1032, 2391, 1032, 1115, 1113, 1117, 1275, 1101, 1010 } },
    .{ .text = "foo_bar fooBar FooBar FOOBar FOOBAR", .bos = false, .ids = &.{ 1102, 1111, 1111, 1095, 1098, 1275, 1302, 1111, 1111, 8600, 1466, 1111, 1111, 8600, 1466, 1079, 1079, 8600, 1466, 1079, 12622, 2471 } },
    .{ .text = "camelCaseWordsHTTPServer", .bos = false, .ids = &.{ 2352, 1109, 1314, 11723, 1087, 1623, 1115, 1072, 1084, 1084, 1080, 11559 } },
    .{ .text = "x.y/z -- end... ok?! //comment", .bos = false, .ids = &.{ 1120, 7863, 1047, 1122, 3293, 3208, 2104, 9875, 1063, 1033, 1923, 1099, 1111, 1109, 1109, 1259, 1116 } },
    .{ .text = "[INST]", .bos = false, .ids = &.{ 1091, 1073, 1078, 1083, 1084, 1093 } },
    .{ .text = "<s>hello</s>", .bos = false, .ids = &.{ 1060, 1115, 1062, 1287, 1975, 1111, 1853, 1115, 1062 } },
    .{ .text = "combining e\u{301} and a\u{308} marks", .bos = false, .ids = &.{ 1099, 1111, 1109, 1098, 3960, 1294, 6872, 1413, 1263, 1204, 1136, 1032, 1109, 1275, 1107, 1115 } },
    .{ .text = " nbsp\u{a0}em\u{2003}space\u{3000}ideographic", .bos = false, .ids = &.{ 1032, 1110, 1098, 2354, 11551, 1375, 1313, 1131, 2354, 1097, 1446, 1343, 1128, 1841, 1111, 1103, 1361, 1112, 1104, 1292 } },
    .{ .text = "price: $1,234.56 (approx. 7%)", .bos = false, .ids = &.{ 10659, 1058, 1380, 1049, 1044, 1050, 1051, 1052, 1046, 4440, 1338, 1473, 1605, 1111, 1120, 1046, 1032, 1055, 1037, 1041 } },
    .{ .text = "\u{3a9}mega \u{1c5} titlecase \u{2b0} modifier", .bos = false, .ids = &.{ 1206, 1169, 1109, 4607, 1032, 1199, 1133, 6205, 9177, 1032, 1202, 1176, 1032, 1109, 1111, 1100, 1105, 1102, 1105, 1258 } },
    .{ .text = "caf\u{e9}\n\n\n  indented", .bos = false, .ids = &.{ 2352, 1102, 1195, 1169, 2733, 1032, 2648, 1259, 1116, 1101, 1100 } },
    .{ .text = "\u{65e5}\u{672c}\u{8a9e}\u{306e}\u{30c6}\u{30ad}\u{30b9}\u{30c8}\u{3067}\u{3059}\u{3002}", .bos = false, .ids = &.{ 1230, 1151, 1165, 1230, 1156, 1172, 1232, 1170, 1158, 5760, 1227, 1131, 1134, 1227, 1130, 1173, 1227, 1130, 1185, 1227, 1131, 1136, 1706, 1167, 1706, 1153, 1362 } },
    .{ .text = "emoji \u{1f600}\u{1f680} and done", .bos = false, .ids = &.{ 1375, 1111, 1106, 1105, 1032, 9895, 1152, 1128, 9895, 1154, 1128, 1413, 10394 } },
};

const special_count = 1000;
const top_rank = ranks[ranks.len - 1][0];

/// Builds the vocabulary file. The token at rank `omit` is replaced by a filler.
fn miniJson(allocator: std.mem.Allocator, omit: ?u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"config\":{\"pattern\":\"");
    for (pretokenize.pattern) |c| {
        if (c == '\\' or c == '"') try out.append(allocator, '\\');
        try out.append(allocator, c);
    }
    try out.print(allocator, "\",\"default_num_special_tokens\":{d}}},\"vocab\":[", .{special_count});

    var next: usize = 0;
    var rank: u32 = 0;
    while (rank <= top_rank) : (rank += 1) {
        var one: [1]u8 = undefined;
        var filler: [4]u8 = .{ 0xff, @intCast(rank >> 16), @intCast((rank >> 8) & 0xff), @intCast(rank & 0xff) };
        var token: []const u8 = &filler;
        if (rank < 256) {
            one[0] = @intCast(rank);
            token = &one;
        } else if (ranks[next][0] == rank) {
            if (omit != rank) token = ranks[next][1];
            next += 1;
        }
        var enc: [128]u8 = undefined;
        const text = std.base64.standard.Encoder.encode(&enc, token);
        if (rank > 0) try out.append(allocator, ',');
        try out.print(allocator, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ rank, text });
    }

    try out.appendSlice(allocator, "],\"special_tokens\":[");
    var id: u32 = 0;
    while (id < special_count) : (id += 1) {
        if (id > 0) try out.append(allocator, ',');
        var name: ?[]const u8 = null;
        for (named_specials) |entry| {
            if (entry[0] == id) name = entry[1];
        }
        if (name) |n| {
            try out.print(allocator, "{{\"rank\":{d},\"token_str\":\"{s}\"}}", .{ id, n });
        } else {
            try out.print(allocator, "{{\"rank\":{d},\"token_str\":\"<SPECIAL_{d}>\"}}", .{ id, id });
        }
    }
    try out.appendSlice(allocator, "]}");
    return out.toOwnedSlice(allocator);
}

fn loadMini(allocator: std.mem.Allocator, omit: ?u32) !Tekken {
    const json = try miniJson(allocator, omit);
    defer allocator.free(json);
    return Tekken.init(allocator, json);
}

test "tekken the encoder agrees with mistral-common on every reference case and decode inverts it" {
    const a = std.testing.allocator;
    var tk = try loadMini(a, null);
    defer tk.deinit();

    for (cases) |case| {
        const got = try tk.encode(a, case.text, .{ .bos = case.bos });
        defer a.free(got);
        std.testing.expectEqualSlices(u32, case.ids, got) catch |err| {
            std.debug.print("case <{s}>\n", .{case.text});
            return err;
        };

        const back = try tk.decode(a, got);
        defer a.free(back);
        const expected_back = if (case.bos) try std.fmt.allocPrint(a, "<s>{s}", .{case.text}) else try a.dupe(u8, case.text);
        defer a.free(expected_back);
        try std.testing.expectEqualStrings(expected_back, back);
    }
}

test "tekken a wrong id list is rejected" {
    const a = std.testing.allocator;
    var tk = try loadMini(a, null);
    defer tk.deinit();

    const got = try tk.encode(a, "The capital of France is", .{ .bos = true });
    defer a.free(got);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2599, 9056, 1398, 10188, 1460 }, got);
    try std.testing.expect(!std.mem.eql(u32, &.{ 1, 2599, 9056, 1398, 10188, 1461 }, got));
    try std.testing.expect(!std.mem.eql(u32, &.{ 2599, 9056, 1398, 10188, 1460 }, got));
}

test "tekken a vocabulary without the France token spells the word in smaller pieces" {
    const a = std.testing.allocator;
    var tk = try loadMini(a, 10188 - special_count);
    defer tk.deinit();

    const got = try tk.encode(a, " France", .{});
    defer a.free(got);
    try std.testing.expect(got.len > 1);
    try std.testing.expect(!std.mem.eql(u32, &.{10188}, got));
    const back = try tk.decode(a, got);
    defer a.free(back);
    try std.testing.expectEqualStrings(" France", back);
}

test "tekken control tokens map to single ids only when asked" {
    const a = std.testing.allocator;
    var tk = try loadMini(a, null);
    defer tk.deinit();

    const names = [_][]const u8{ "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[THINK]", "[/THINK]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]" };
    const want = [_]u32{ 1, 2, 3, 4, 17, 18, 34, 35, 36, 37 };
    for (names, want) |name, id| {
        const got = try tk.encode(a, name, .{ .parse_specials = true });
        defer a.free(got);
        try std.testing.expectEqualSlices(u32, &.{id}, got);
        try std.testing.expect(tk.isSpecial(id));
        try std.testing.expectEqualStrings(name, tk.specialText(id));

        const spelled = try tk.encode(a, name, .{});
        defer a.free(spelled);
        try std.testing.expect(spelled.len > 1);
    }
    try std.testing.expect(!tk.isSpecial(1000));
    try std.testing.expectEqual(@as(u32, special_count + top_rank + 1), tk.vocabSize());

    // A placeholder name is a control token for decode and never a marker for encode.
    const placeholder = try tk.encode(a, "<SPECIAL_500>", .{ .parse_specials = true });
    defer a.free(placeholder);
    try std.testing.expect(placeholder.len > 1);
    try std.testing.expectEqualStrings("<SPECIAL_500>", tk.specialText(500));
}

test "tekken the vocabulary file loads with the ranks it holds" {
    const a = std.testing.allocator;
    var tk = try loadMini(a, null);
    defer tk.deinit();
    try std.testing.expectEqual(@as(u32, 1000), tk.specialCount());
    try std.testing.expectEqual(@as(u32, top_rank + 1), tk.vocabSize() - tk.specialCount());
    const byte0 = try tk.decode(a, &.{1000});
    defer a.free(byte0);
    try std.testing.expectEqualSlices(u8, &.{0}, byte0);
}

fn expectSplit(text: []const u8, want: []const []const u8) !void {
    const a = std.testing.allocator;
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(a);
    try pretokenize.split(a, text, &ends);
    try std.testing.expectEqual(want.len, ends.items.len);
    var start: usize = 0;
    for (want, ends.items) |piece, end| {
        try std.testing.expectEqualStrings(piece, text[start..end]);
        start = end;
    }
    try std.testing.expectEqual(text.len, start);
}

test "tekken digits split from the right into groups of three" {
    try expectSplit("1234567", &.{ "1", "234", "567" });
    try expectSplit("12345", &.{ "12", "345" });
    try expectSplit("123", &.{"123"});
}

test "tekken a space joins the word after it and a newline run keeps its last newline apart" {
    try expectSplit("Hello world", &.{ "Hello", " world" });
    try expectSplit("a\n\nb", &.{ "a", "\n\n", "b" });
    try expectSplit("x  y", &.{ "x", " ", " y" });
    try expectSplit("end.\n\n", &.{ "end", ".\n\n" });
}

test "tekken camel case breaks where the lower case run ends" {
    try expectSplit("fooBar", &.{ "foo", "Bar" });
    try expectSplit("FOOBar", &.{"FOOBar"});
}

/// A vocabulary of the 256 single bytes followed by `merges`, in rank order, under two control
/// tokens. `pattern` is written as the JSON string it is given.
fn tinyJson(allocator: std.mem.Allocator, pattern: []const u8, merges: []const []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"config\":{\"pattern\":\"");
    for (pattern) |c| {
        if (c == '\\' or c == '"') try out.append(allocator, '\\');
        try out.append(allocator, c);
    }
    try out.appendSlice(allocator, "\",\"default_num_special_tokens\":2},\"vocab\":[");
    var rank: usize = 0;
    while (rank < 256 + merges.len) : (rank += 1) {
        const token: []const u8 = if (rank < 256) &[_]u8{@intCast(rank)} else merges[rank - 256];
        var enc: [16]u8 = undefined;
        const text = std.base64.standard.Encoder.encode(&enc, token);
        if (rank > 0) try out.append(allocator, ',');
        const entry = try std.fmt.allocPrint(allocator, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ rank, text });
        defer allocator.free(entry);
        try out.appendSlice(allocator, entry);
    }
    try out.appendSlice(allocator, "],\"special_tokens\":[{\"rank\":0,\"token_str\":\"<a>\"},{\"rank\":1,\"token_str\":\"<b>\"}]}");
    return out.toOwnedSlice(allocator);
}

test "tekken a pattern other than the supported one is refused" {
    const a = std.testing.allocator;
    const json = try tinyJson(a, "[a-z]+", &.{"ab"});
    defer a.free(json);
    try std.testing.expectError(error.UnsupportedPattern, Tekken.init(a, json));
}

test "tekken the pair whose merged token has the lowest rank merges first" {
    const a = std.testing.allocator;
    // Ranks: "bc" is 256 and "ab" is 257, so "abc" splits as a, bc.
    const json = try tinyJson(a, pretokenize.pattern, &.{ "bc", "ab" });
    defer a.free(json);
    var tk = try Tekken.init(a, json);
    defer tk.deinit();
    const ids = try tk.encode(a, "abc", .{});
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 2 + 'a', 2 + 256 }, ids);
}

test "tekken merging continues until no pair is a token and decode returns the bytes" {
    const a = std.testing.allocator;
    const json = try tinyJson(a, pretokenize.pattern, &.{ "ab", "abc", "bc" });
    defer a.free(json);
    var tk = try Tekken.init(a, json);
    defer tk.deinit();
    const ids = try tk.encode(a, "abcab", .{ .bos = false });
    defer a.free(ids);
    // "abcab" is not a token. ab(256) merges first, then abc(257) from ab + c, then ab.
    try std.testing.expectEqualSlices(u32, &.{ 2 + 257, 2 + 256 }, ids);
    const back = try tk.decode(a, ids);
    defer a.free(back);
    try std.testing.expectEqualStrings("abcab", back);
    try std.testing.expectError(error.InvalidId, tk.decode(a, &.{2 + 256 + 3}));
}
