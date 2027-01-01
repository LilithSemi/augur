//! Rows of one length, packed one after the other on cache lines in one piece of memory. Rows on
//! pages of their own share few places of the second cache, and a pass over many of them is slow.
const std = @import("std");

const line = std.atomic.cache_line;

fn strideOf(comptime T: type, len: usize) usize {
    return std.mem.alignForward(usize, len * @sizeOf(T), line) / @sizeOf(T);
}

/// The values are not set. `free` needs the rows with the length and the order that they have here.
pub fn alloc(comptime T: type, gpa: std.mem.Allocator, count: usize, len: usize) error{OutOfMemory}![][]T {
    comptime std.debug.assert(line % @sizeOf(T) == 0);
    std.debug.assert(count != 0 and len != 0);
    const out = try gpa.alloc([]T, count);
    errdefer gpa.free(out);
    const stride = strideOf(T, len);
    const memory = try gpa.alignedAlloc(T, .fromByteUnits(line), count * stride);
    for (out, 0..) |*row, i| row.* = memory[i * stride ..][0..len];
    return out;
}

/// Frees what `alloc` gave. An empty list holds nothing.
pub fn free(comptime T: type, gpa: std.mem.Allocator, rows: []const []T) void {
    if (rows.len == 0) return;
    const first: [*]align(line) T = @alignCast(rows[0].ptr);
    gpa.free(first[0 .. rows.len * strideOf(T, rows[0].len)]);
    gpa.free(rows);
}

test "rows lie one after the other on cache lines and do not overlap" {
    const gpa = std.testing.allocator;
    for ([_][2]usize{ .{ 1, 1 }, .{ 3, 16 }, .{ 5, 17 } }) |size| {
        const rows = try alloc(f32, gpa, size[0], size[1]);
        defer free(f32, gpa, rows);
        for (rows, 0..) |row, i| @memset(row, @floatFromInt(i));
        for (rows, 0..) |row, i| {
            try std.testing.expectEqual(size[1], row.len);
            try std.testing.expectEqual(0, @intFromPtr(row.ptr) % line);
            try std.testing.expect(std.mem.allEqual(f32, row, @floatFromInt(i)));
            if (i != 0) try std.testing.expect(@intFromPtr(row.ptr) - @intFromPtr(rows[i - 1].ptr) < size[1] * 4 + line);
        }
    }
    free(f32, gpa, &.{});
}

test "rows leave nothing behind when the memory ends" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn run(gpa: std.mem.Allocator) !void {
            free(u64, gpa, try alloc(u64, gpa, 4, 9));
        }
    }.run, .{});
}
