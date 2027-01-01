const std = @import("std");
const sample = @import("sample.zig");
const ids = @import("nemo_ids.zig");
const Thinking = @This();

pub const Marks = struct { start: u32, end: u32 };
pub const Options = struct {
    marks: ?Marks = null,
    limit: ?u32 = null,

    pub fn begin(o: Options, prompt: []const u32, override: ?u32) !Thinking {
        const limit = override orelse o.limit orelse return .{};
        const marks = o.marks orelse return error.MissingThinkingMarks;
        var state = Thinking{ .marks = marks, .limit = limit };
        for (prompt) |id| state.observe(id);
        state.count = 0;
        return state;
    }
};

marks: ?Marks = null,
limit: u32 = 0,
open: bool = false,
count: u32 = 0,
forced_index: ?usize = null,

pub fn observe(s: *Thinking, token: u32) void {
    const marks = s.marks orelse return;
    if (token == marks.end) {
        s.open = false;
    } else if (token == marks.start and !s.open) {
        s.open = true;
        s.count = 0;
    } else if (s.open) s.count +|= 1;
}

pub fn force(s: *Thinking, index: usize) ?u32 {
    if (!s.open or s.count < s.limit) return null;
    if (s.forced_index == null) s.forced_index = index;
    return s.marks.?.end;
}

pub fn room(s: Thinking, wanted: usize) usize {
    if (s.marks == null) return wanted;
    // A draft can itself open a thought.
    return @min(wanted, if (s.open) s.limit -| s.count else @as(usize, s.limit) + 1);
}

pub fn draw(s: *Thinking, index: usize, logits: []const f32, temperature: f32, min_p: f32, random: std.Random) sample.Drawn {
    // A forced mark takes no random draw.
    if (s.force(index)) |id| return .{ .token = id, .logprob = sample.logProb(logits, id, temperature) };
    return sample.drawCut(logits, temperature, min_p, random);
}

test "thinking limit counts only new tokens and keeps the random stream" {
    const o = Options{ .marks = .{ .start = 3, .end = 1 }, .limit = 2 };
    var s = try o.begin(&.{ 3, 4, 4 }, null);
    try std.testing.expectEqual(2, s.room(3));
    s.observe(4);
    try std.testing.expectEqual(1, s.room(3));
    s.observe(4);
    try std.testing.expectEqual(0, s.room(3));
    var a = std.Random.DefaultPrng.init(13);
    var b = a;
    const logits = &[_]f32{ 1, -3, 0, 2, 4 };
    const close = s.draw(2, logits, 0.8, 0, a.random());
    try std.testing.expectEqual(1, close.token);
    try std.testing.expectEqual(sample.logProb(logits, 1, 0.8), close.logprob);
    try std.testing.expectEqual(b.random().int(u64), a.random().int(u64));
    s.observe(close.token);
    try std.testing.expectEqual(null, s.force(3));
    s = try o.begin(&.{3}, 0);
    try std.testing.expectEqual(1, s.force(0).?);
    s = try o.begin(&.{ 3, 1 }, 0);
    try std.testing.expectEqual(null, s.force(0));
    try std.testing.expectEqual(1, s.room(3));
    s = try o.begin(&.{3}, null);
    s.observe(4);
    s.observe(1);
    try std.testing.expectEqual(null, s.force(2));
    try std.testing.expectEqual(null, s.forced_index);
}
