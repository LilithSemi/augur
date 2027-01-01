const std = @import("std");
const stop = @import("stop.zig");

const gpa = std.testing.allocator;

test "no marks hands everything straight through" {
    var s = stop.Stopper.init(gpa, &.{});
    defer s.deinit();
    try std.testing.expectEqualStrings("hello", try s.push("hello"));
    try std.testing.expect(!s.done());
}

test "text with no mark in it is handed on, less the holdback" {
    var s = stop.Stopper.init(gpa, &.{"END"});
    defer s.deinit();
    // Two bytes held, in case "EN" turns out to start the mark.
    try std.testing.expectEqualStrings("hel", try s.push("hello"));
    try std.testing.expectEqualStrings("lo wor", try s.push(" world"));
    try std.testing.expectEqualStrings("ld", s.drain());
}

test "a mark cuts the text and ends the reply" {
    var s = stop.Stopper.init(gpa, &.{"END"});
    defer s.deinit();
    try std.testing.expectEqualStrings("keep this ", try s.push("keep this END and not this"));
    try std.testing.expect(s.done());
    try std.testing.expectEqualStrings("", try s.push("more"));
    try std.testing.expectEqualStrings("", s.drain());
}

test "a mark split across two pieces is still found" {
    var s = stop.Stopper.init(gpa, &.{"STOP"});
    defer s.deinit();
    try std.testing.expectEqualStrings("ab", try s.push("abcST"));
    try std.testing.expect(!s.done());
    try std.testing.expectEqualStrings("c", try s.push("OP rest"));
    try std.testing.expect(s.done());
}

test "a mark one byte at a time is still found" {
    var s = stop.Stopper.init(gpa, &.{"\n\n"});
    defer s.deinit();
    try std.testing.expectEqualStrings("", try s.push("a"));
    try std.testing.expectEqualStrings("a", try s.push("\n"));
    try std.testing.expect(!s.done());
    try std.testing.expectEqualStrings("", try s.push("\n"));
    try std.testing.expect(s.done());
    try std.testing.expectEqualStrings("\n\n", s.hit.?);
}

test "the earliest of several marks wins" {
    var s = stop.Stopper.init(gpa, &.{ "ZZ", "BB" });
    defer s.deinit();
    try std.testing.expectEqualStrings("aa", try s.push("aaBBccZZ"));
    try std.testing.expectEqualStrings("BB", s.hit.?);
}

test "a mark at the very start keeps nothing" {
    var s = stop.Stopper.init(gpa, &.{"X"});
    defer s.deinit();
    try std.testing.expectEqualStrings("", try s.push("Xabc"));
    try std.testing.expect(s.done());
}

test "an empty mark is ignored rather than matching everywhere" {
    var s = stop.Stopper.init(gpa, &.{ "", "END" });
    defer s.deinit();
    try std.testing.expectEqualStrings("ab", try s.push("abcd"));
    try std.testing.expect(!s.done());
    try std.testing.expectEqualStrings("cd", try s.push("END"));
    try std.testing.expect(s.done());
}
