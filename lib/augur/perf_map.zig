//! Symbol map for `perf`. Each generated kernel gets one line in
//! `/tmp/perf-<pid>.map`, so `perf report` shows its name instead of an anonymous page.

const std = @import("std");

/// Write one map line: start and size in hex without a prefix, then the name.
pub fn formatLine(buffer: []u8, start: usize, size: usize, name: []const u8) std.fmt.BufPrintError![]u8 {
    return std.fmt.bufPrint(buffer, "{x} {x} {s}\n", .{ start, size, name });
}

/// Append one line per kernel in `kernels`. A kernel is any field that has a
/// `code` buffer with a `memory` slice. The name is `prefix` followed by the field name.
pub fn appendKernels(allocator: std.mem.Allocator, out: *std.ArrayList(u8), comptime prefix: []const u8, kernels: anytype) !void {
    const Kernels = @TypeOf(kernels.*);
    inline for (@typeInfo(Kernels).@"struct".field_names, @typeInfo(Kernels).@"struct".field_types) |name, T| {
        if (comptime @typeInfo(T) == .@"struct" and @hasField(T, "code")) {
            const memory = @field(kernels, name).code.memory;
            var line: [128]u8 = undefined;
            try out.appendSlice(allocator, try formatLine(&line, @intFromPtr(memory.ptr), memory.len, prefix ++ name));
        }
    }
}

/// Write the map for the current process. The file stays after the process exits.
pub fn write(io: std.Io, allocator: std.mem.Allocator, kernels: anytype) !void {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(allocator);
    try appendKernels(allocator, &text, "host.", kernels);
    var path: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&path, "/tmp/perf-{d}.map", .{std.os.linux.getpid()});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = text.items });
}

test "line format is hex start, hex size, name, newline" {
    var buffer: [64]u8 = undefined;
    const line = try formatLine(&buffer, 0xffff9c000000, 0x1a0, "host.q6");
    try std.testing.expectEqualStrings("ffff9c000000 1a0 host.q6\n", line);
}

test "kernels with a code buffer produce one line each" {
    const Fake = struct { code: struct { memory: []u8 } };
    const Set = struct { a: Fake, b: Fake, other: u32 };
    var bytes: [16]u8 = undefined;
    const set: Set = .{ .a = .{ .code = .{ .memory = bytes[0..16] } }, .b = .{ .code = .{ .memory = bytes[0..4] } }, .other = 1 };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(std.testing.allocator);
    try appendKernels(std.testing.allocator, &out, "t.", &set);
    var expected: [128]u8 = undefined;
    const want = try std.fmt.bufPrint(&expected, "{x} 10 t.a\n{x} 4 t.b\n", .{ @intFromPtr(&bytes), @intFromPtr(&bytes) });
    try std.testing.expectEqualStrings(want, out.items);
}
