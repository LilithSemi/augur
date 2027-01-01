//! Lists of routed experts, the most used first.
const std = @import("std");

pub const Pick = struct { layer: u8, id: u16 };

pub const Error = error{ BadExpertList, OutOfMemory };

/// Joins lists. The first one has priority, and a repeated expert keeps its first place. Each
/// text is a JSON object whose `experts` holds arrays that start with an expert layer, counted
/// from zero, and an expert. Further values, such as a share of use, are ignored.
pub fn parse(gpa: std.mem.Allocator, texts: []const []const u8, layers: usize, experts: usize) Error![]Pick {
    var picks: std.ArrayList(Pick) = .empty;
    errdefer picks.deinit(gpa);
    const seen = try gpa.alloc(bool, layers * experts);
    defer gpa.free(seen);
    @memset(seen, false);
    for (texts) |text| {
        const File = struct { experts: []const []const f64 };
        const file = std.json.parseFromSlice(File, gpa, text, .{ .ignore_unknown_fields = true }) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.BadExpertList,
        };
        defer file.deinit();
        for (file.value.experts) |entry| {
            if (entry.len < 2) return error.BadExpertList;
            const layer = index(entry[0], layers) orelse return error.BadExpertList;
            const id = index(entry[1], experts) orelse return error.BadExpertList;
            if (seen[layer * experts + id]) continue;
            seen[layer * experts + id] = true;
            try picks.append(gpa, .{ .layer = @intCast(layer), .id = @intCast(id) });
        }
    }
    return picks.toOwnedSlice(gpa);
}

fn index(v: f64, len: usize) ?usize {
    if (!(v >= 0 and v < @as(f64, @floatFromInt(len)) and @trunc(v) == v)) return null;
    return @intFromFloat(v);
}

test "expert lists join in order and drop repeats" {
    const gpa = std.testing.allocator;
    const picks = try parse(gpa, &.{
        \\{"about":"zig","experts":[[3,17,0.8],[0,511,0.5]]}
        ,
        \\{"experts":[[0,511],[27,0,0.1]]}
    }, 28, 512);
    defer gpa.free(picks);
    try std.testing.expectEqualSlices(Pick, &.{ .{ .layer = 3, .id = 17 }, .{ .layer = 0, .id = 511 }, .{ .layer = 27, .id = 0 } }, picks);
}

test "an expert list outside the model or of another form is refused" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{
        \\{"experts":[[28,0]]}
        ,
        \\{"experts":[[0,512]]}
        ,
        \\{"experts":[[0.5,1]]}
        ,
        \\{"experts":[[1]]}
        ,
        \\{"experts":[[-1,1]]}
        ,
        \\[[0,1]]
        ,
        "",
    }) |text| try std.testing.expectError(error.BadExpertList, parse(gpa, &.{text}, 28, 512));
}
