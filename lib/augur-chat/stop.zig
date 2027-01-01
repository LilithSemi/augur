//! Cutting a reply short where the caller asked it to stop.
//!
//! A stop sequence can straddle two tokens, so content cannot be handed on the moment it
//! arrives: one byte less than the longest sequence is held back until the next piece settles
//! whether it was the start of one. The sequence itself and everything after it is dropped,
//! which is what every caller of this means by it.

const std = @import("std");
const stream = @import("stream.zig");

pub const Error = error{OutOfMemory};

pub const Stopper = struct {
    gpa: std.mem.Allocator,
    marks: []const []const u8,
    longest: usize,
    /// Seen but not handed on, because a mark may begin in it.
    held: std.ArrayList(u8),
    /// What the last `push` or `drain` handed on, valid until the next call.
    out: std.ArrayList(u8),
    /// The mark that was found, after which nothing more is handed on.
    hit: ?[]const u8,

    /// `marks` is borrowed and must outlive this. Empty marks are ignored: one would match
    /// everywhere and end every reply at nothing.
    pub fn init(gpa: std.mem.Allocator, marks: []const []const u8) Stopper {
        var longest: usize = 0;
        for (marks) |mark| longest = @max(longest, mark.len);
        return .{
            .gpa = gpa,
            .marks = marks,
            .longest = longest,
            .held = .empty,
            .out = .empty,
            .hit = null,
        };
    }

    pub fn deinit(self: *Stopper) void {
        self.held.deinit(self.gpa);
        self.out.deinit(self.gpa);
        self.* = undefined;
    }

    /// Whether a mark has been found, in which case the reply is over.
    pub fn done(self: *const Stopper) bool {
        return self.hit != null;
    }

    /// Takes the next piece of content and returns what may be handed on now.
    pub fn push(self: *Stopper, text: []const u8) Error![]const u8 {
        self.out.clearRetainingCapacity();
        if (self.longest == 0) return text;
        if (self.hit != null) return self.out.items;

        try self.held.appendSlice(self.gpa, text);

        if (self.find()) |found| {
            try self.out.appendSlice(self.gpa, self.held.items[0..found.at]);
            self.hit = found.mark;
            self.held.clearRetainingCapacity();
            return self.out.items;
        }

        const keep = @min(self.held.items.len, self.longest - 1);
        const give = self.held.items.len - keep;
        try self.out.appendSlice(self.gpa, self.held.items[0..give]);
        std.mem.copyForwards(u8, self.held.items[0..keep], self.held.items[give..]);
        self.held.shrinkRetainingCapacity(keep);
        return self.out.items;
    }

    /// What is still held back, handed on once the reply has ended without a mark.
    pub fn drain(self: *Stopper) []const u8 {
        if (self.hit != null) return "";
        return self.held.items;
    }

    const Found = struct { at: usize, mark: []const u8 };

    /// The earliest mark in what is held. Earliest rather than longest, because the reply
    /// ends at the first one the caller named whichever it is.
    fn find(self: *const Stopper) ?Found {
        var best: ?Found = null;
        for (self.marks) |mark| {
            if (mark.len == 0) continue;
            const at = std.mem.indexOf(u8, self.held.items, mark) orelse continue;
            if (best == null or at < best.?.at) best = .{ .at = at, .mark = mark };
        }
        return best;
    }
};

/// Where a whole reply's visible content should be cut, or null when no mark appears in it.
///
/// Only the text past the end of the thinking is searched. A mark inside the reasoning is not
/// the reply saying it, and a caller asking to stop at a newline would otherwise never get
/// past the first line of thought. The template opens the turn in `<think>`, so text with no
/// `</think>` in it yet is all reasoning and has nothing to cut.
pub fn cut(text: []const u8, marks: []const []const u8) ?usize {
    const end = std.mem.indexOf(u8, text, stream.think_end) orelse return null;
    const body = end + stream.think_end.len;

    var best: ?usize = null;
    for (marks) |mark| {
        if (mark.len == 0) continue;
        const at = std.mem.indexOfPos(u8, text, body, mark) orelse continue;
        if (best == null or at < best.?) best = at;
    }
    return best;
}
