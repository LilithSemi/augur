//! Turns SIGINT and SIGTERM into a stop of the fleet. The first one lets the running replies
//! end within a time, the second one ends them after the pass in flight, and a third one kills
//! the process as if nothing caught it.

const std = @import("std");
const Fleet = @import("augur-fleet").Fleet;

const posix = std.posix;
const linux = std.os.linux;

const caught = [_]posix.SIG{ .INT, .TERM };

/// The handler can only write to a pipe, because it may interrupt a thread that holds a lock.
var wake: posix.fd_t = -1;

fn handle(signal: posix.SIG) callconv(.c) void {
    const byte = [1]u8{@intCast(@backingInt(signal))};
    _ = linux.write(wake, &byte, 1);
}

/// One at a time. Must stay in place between `start` and `end`.
pub const Watcher = struct {
    fleet: *Fleet,
    grace_s: u32,
    pipe: [2]posix.fd_t,
    thread: std.Thread,
    /// The signal that asked to stop at once.
    forced: ?u8 = null,

    pub fn start(self: *Watcher, fleet: *Fleet, grace_s: u32) !void {
        self.* = .{ .fleet = fleet, .grace_s = grace_s, .pipe = undefined, .thread = undefined };
        if (posix.errno(linux.pipe2(&self.pipe, .{ .CLOEXEC = true })) != .SUCCESS) return error.SystemResources;
        errdefer self.closePipe();
        self.thread = try .spawn(.{}, watch, .{self});
        wake = self.pipe[1];
        const action: posix.Sigaction = .{ .handler = .{ .handler = handle }, .mask = posix.sigemptyset(), .flags = posix.SA.RESTART };
        for (caught) |signal| posix.sigaction(signal, &action, null);
    }

    /// Gives the signals their default action back.
    pub fn end(self: *Watcher) void {
        release();
        _ = linux.write(self.pipe[1], &.{0}, 1);
        self.thread.join();
        self.closePipe();
    }

    fn release() void {
        const action: posix.Sigaction = .{ .handler = .{ .handler = posix.SIG.DFL }, .mask = posix.sigemptyset(), .flags = 0 };
        for (caught) |signal| posix.sigaction(signal, &action, null);
    }

    fn closePipe(self: *Watcher) void {
        for (self.pipe) |fd| _ = linux.close(fd);
    }

    fn watch(self: *Watcher) void {
        if (self.next() == null) return;
        std.debug.print("stopping, running replies have {d} s, a second signal stops at once\n", .{self.grace_s});
        self.fleet.stop(@as(u64, self.grace_s) * std.time.ns_per_s);
        self.forced = self.next() orelse return;
        std.debug.print("stopping at once\n", .{});
        release();
        self.fleet.stop(0);
        while (self.next() != null) {}
    }

    /// The next signal, or null once `end` was called.
    fn next(self: *Watcher) ?u8 {
        var byte: [1]u8 = undefined;
        while (true) {
            const got = linux.read(self.pipe[0], &byte, 1);
            switch (posix.errno(got)) {
                .SUCCESS => return if (got == 0 or byte[0] == 0) null else byte[0],
                .INTR => {},
                else => return null,
            }
        }
    }
};
