//! Output and time helpers that the commands share.

const std = @import("std");

const File = std.Io.File;

pub fn say(io: std.Io, bytes: []const u8) !void {
    try File.writeStreamingAll(.stdout(), io, bytes);
}

pub fn sayf(io: std.Io, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
    const text = try gpa.print(fmt, args);
    defer gpa.free(text);
    try say(io, text);
}

pub fn elapsed(from: std.Io.Clock.Timestamp, to: std.Io.Clock.Timestamp) u64 {
    const ns = from.durationTo(to).raw.nanoseconds;
    return if (ns < 0) 0 else @intCast(ns);
}

pub fn seconds(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1.0e9;
}

pub fn gib(bytes: usize) f64 {
    return @as(f64, @floatFromInt(bytes)) / 1073741824.0;
}
