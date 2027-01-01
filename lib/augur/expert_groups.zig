//! The chosen experts of several rows, grouped by expert, so that each expert is read once for all the
//! rows that chose it. Every mixture of experts that runs on cards makes its lists here.
const std = @import("std");
const ops = @import("ops.zig");
const tensix = @import("tensix.zig");

const Member = tensix.Member;
const Group = tensix.Group;

pub const Groups = struct {
    members: []Member,
    groups: []Group,
    /// Where the members of each expert start.
    starts: []u32,

    /// Room for `rows` rows that choose up to `per_row` of `experts` experts each, and for a shared
    /// expert.
    pub fn alloc(gpa: std.mem.Allocator, experts: usize, per_row: usize, rows: usize) error{OutOfMemory}!Groups {
        const members = try gpa.alloc(Member, rows * (per_row + 1));
        errdefer gpa.free(members);
        const groups = try gpa.alloc(Group, experts + 1);
        errdefer gpa.free(groups);
        return .{ .members = members, .groups = groups, .starts = try gpa.alloc(u32, experts + 1) };
    }

    pub fn free(self: Groups, gpa: std.mem.Allocator) void {
        gpa.free(self.starts);
        gpa.free(self.groups);
        gpa.free(self.members);
    }

    /// The experts that at least one row chose, by number, each with its rows in order. With `shared`
    /// one more expert follows, whose number is the count of the experts. All rows take it in the slot
    /// after their choices.
    pub fn build(self: *Groups, choices: []const []const ops.Choice, shared: bool) []const Group {
        const experts = self.groups.len - 1;
        const starts = self.starts;
        @memset(starts, 0);
        for (choices) |list| for (list) |c| {
            starts[c.id + 1] += 1;
        };
        var used: usize = 0;
        for (0..experts) |e| {
            const count = starts[e + 1];
            starts[e + 1] += starts[e];
            if (count == 0) continue;
            self.groups[used] = .{ .expert = e, .members = self.members[starts[e]..][0..count] };
            used += 1;
        }
        const end = starts[experts];
        for (choices, 0..) |list, t| for (list, 0..) |c, k| {
            self.members[starts[c.id]] = .{ .token = @intCast(t), .slot = @intCast(k) };
            starts[c.id] += 1;
        };
        if (!shared) return self.groups[0..used];
        const all = self.members[end..][0..choices.len];
        for (choices, all, 0..) |list, *to, t| to.* = .{ .token = @intCast(t), .slot = @intCast(list.len) };
        self.groups[used] = .{ .expert = experts, .members = all };
        return self.groups[0 .. used + 1];
    }
};

test "each expert has the rows that chose it, in order, and the shared expert has all" {
    const gpa = std.testing.allocator;
    var groups: Groups = try .alloc(gpa, 6, 2, 3);
    defer groups.free(gpa);
    const choices = [_][]const ops.Choice{
        &.{ .{ .id = 5, .weight = 1 }, .{ .id = 0, .weight = 1 } },
        &.{ .{ .id = 3, .weight = 1 }, .{ .id = 5, .weight = 1 } },
        &.{.{ .id = 5, .weight = 1 }},
    };
    // A second build does not see the first one.
    for (0..2) |_| {
        const plain = groups.build(&choices, false);
        try std.testing.expectEqual(3, plain.len);
        for (plain, [_]usize{ 0, 3, 5 }) |g, e| try std.testing.expectEqual(e, g.expert);
        try std.testing.expectEqualSlices(Member, &.{.{ .token = 0, .slot = 1 }}, plain[0].members);
        try std.testing.expectEqualSlices(Member, &.{.{ .token = 1, .slot = 0 }}, plain[1].members);
        try std.testing.expectEqualSlices(Member, &.{ .{ .token = 0, .slot = 0 }, .{ .token = 1, .slot = 1 }, .{ .token = 2, .slot = 0 } }, plain[2].members);
        const with = groups.build(&choices, true);
        try std.testing.expectEqual(4, with.len);
        try std.testing.expectEqual(6, with[3].expert);
        try std.testing.expectEqualSlices(Member, &.{ .{ .token = 0, .slot = 2 }, .{ .token = 1, .slot = 2 }, .{ .token = 2, .slot = 1 } }, with[3].members);
    }
    try std.testing.expectEqual(0, groups.build(&.{}, false).len);
}
