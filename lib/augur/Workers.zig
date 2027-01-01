//! The worker pool as a caller holds it. Models that take the same `Workers` share its threads.
//!
//! The threads start with the first model, once its files are open, because an idle worker
//! spins. The caller stops them after it has closed every model.
const std = @import("std");
const Store = @import("augur-weights").Store;
const pool_mod = @import("pool.zig");

const Pool = pool_mod.Pool;
const Cluster = pool_mod.Cluster;

pub const Workers = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    /// The thread that dispatches counts as one.
    threads: usize,
    /// Pins the threads to cores and groups them by memory node.
    by_node: bool,
    pool: ?*Pool = null,
    cluster: ?Cluster = null,
    borrowed: bool = false,

    pub const Options = struct {
        /// Null takes `defaultThreads`.
        threads: ?usize = null,
        by_node: bool = false,
    };

    pub fn init(allocator: std.mem.Allocator, io: std.Io, options: Options) error{InvalidThreadCount}!Workers {
        const threads = options.threads orelse defaultThreads();
        if (threads == 0) return error.InvalidThreadCount;
        return .{ .allocator = allocator, .io = io, .threads = threads, .by_node = options.by_node };
    }

    /// Wraps a pool that somebody else owns. `deinit` leaves it running.
    pub fn borrow(allocator: std.mem.Allocator, io: std.Io, pool: *Pool, ways: usize) Workers {
        return .{ .allocator = allocator, .io = io, .threads = ways, .by_node = false, .pool = pool, .borrowed = true };
    }

    /// Starts the threads, unless they run already. With `by_node` the calling thread is pinned
    /// next to the memory node `near`, which is where the device of the model sits.
    pub fn start(self: *Workers, near: ?u32) !void {
        if (self.pool != null) return;
        if (!self.by_node) {
            self.pool = try Pool.init(self.allocator, self.threads - 1);
            return;
        }
        self.cluster = try Cluster.discover(self.allocator, self.io, self.threads, near);
        errdefer {
            self.cluster.?.deinit();
            self.cluster = null;
        }
        self.pool = try Pool.initCluster(self.allocator, &self.cluster.?);
    }

    /// Lets the calling thread run on every core again. Threads inherit the affinity of the one
    /// that starts them, so a thread that starts others calls this first. Any thread may call it.
    pub fn loosen(self: *const Workers) void {
        if (self.cluster) |*c| c.restore() catch {};
    }

    /// Pins the calling thread to the core of the dispatching thread, after `loosen`.
    pub fn fasten(self: *const Workers) void {
        if (self.cluster) |*c| c.workers[0].bind() catch {};
    }

    /// Stops the threads. The error says that the calling thread could not get its old
    /// affinity back. Everything is freed in that case too.
    pub fn deinit(self: *Workers) !void {
        defer self.* = undefined;
        if (self.borrowed) return;
        if (self.pool) |p| p.deinit(self.allocator);
        if (self.cluster) |*c| {
            defer c.deinit();
            try c.restore();
        }
    }

    /// Worker threads to use when the caller does not say.
    ///
    /// Past about half the cores of a machine with several memory nodes the interconnect is
    /// the limit rather than the cores: a single node saturates at roughly eight threads, and
    /// reading the weights from every core is slower than from half of them. Decode went 0.27
    /// seconds per token at 64 threads against 0.34 at 128 on a 128 core four node part. With
    /// one memory node there is no interconnect to saturate, so use everything.
    pub fn defaultThreads() usize {
        const cores = std.Thread.getCpuCount() catch return 1;
        const nodes = Store.numaNodes() orelse 1;
        if (nodes <= 1) return @max(1, cores);
        return @max(1, cores / 2);
    }
};

test "workers start once and a borrowed pool stays with its owner" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectError(error.InvalidThreadCount, Workers.init(gpa, io, .{ .threads = 0 }));

    var own = try Workers.init(gpa, io, .{ .threads = 3 });
    try std.testing.expect(own.pool == null);
    try own.start(null);
    const first = own.pool.?;
    try own.start(null);
    try std.testing.expectEqual(first, own.pool.?);
    try std.testing.expectEqual(@as(usize, 3), first.slots());

    var lent = Workers.borrow(gpa, io, first, 2);
    try lent.start(null);
    try std.testing.expectEqual(first, lent.pool.?);
    try lent.deinit();
    try own.deinit();
}

test "only the dispatching thread stays on one core" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const before = try std.Thread.getCpuCount();
    var workers = try Workers.init(std.testing.allocator, std.testing.io, .{ .threads = 1, .by_node = true });
    try workers.start(null);
    try std.testing.expectEqual(1, try std.Thread.getCpuCount());
    workers.loosen();
    try std.testing.expectEqual(before, try std.Thread.getCpuCount());
    workers.fasten();
    try std.testing.expectEqual(1, try std.Thread.getCpuCount());
    try workers.deinit();
    try std.testing.expectEqual(before, try std.Thread.getCpuCount());
}
