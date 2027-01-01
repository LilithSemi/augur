//! Anvil's native scheduler under the names the kernels use. `Context` says which pool runs.
const std = @import("std");
const scheduler = @import("anvil").native.scheduler;
const Context = @import("Context.zig").Context;
pub const Error = scheduler.Error;
pub const Pool = scheduler.Pool;
pub const Cluster = scheduler.Cluster;
pub const WorkGroup = scheduler.WorkGroup;
pub const CallerTask = scheduler.CallerTask;
pub const Func = scheduler.Func;
pub const RegionTrace = scheduler.RegionTrace;

test "a range started from inside another one runs inline" {
    const allocator = std.testing.allocator;
    const p = try Pool.init(allocator, 3);
    defer p.deinit(allocator);

    const exec: Context = .{ .pool = p, .ways = p.slots() };

    const width = 64;

    const Inner = struct {
        row: []u32,
        fn call(ctx: *anyopaque, start: usize, end: usize, slot: usize) void {
            _ = slot;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (start..end) |i| self.row[i] += 1;
        }
    };
    const Outer = struct {
        exec: *const Context,
        counts: []u32,
        fn call(ctx: *anyopaque, start: usize, end: usize, slot: usize) void {
            _ = slot;
            const self: *@This() = @ptrCast(@alignCast(ctx));
            // Each outer item owns its own row, so a nested range that really runs inline
            // touches only that row and nothing has to be synchronised.
            for (start..end) |h| {
                var inner = Inner{ .row = self.counts[h * width ..][0..width] };
                self.exec.run(width, 8, &inner, Inner.call);
            }
        }
    };

    var counts: [width * 4]u32 = @splat(0);
    var outer = Outer{ .exec = &exec, .counts = &counts };
    exec.run(4, 4, &outer, Outer.call);

    // Every cell seen exactly once: a nested range that re-entered the pool would either
    // deadlock or hand the same span to two workers.
    for (counts) |c| try std.testing.expectEqual(@as(u32, 1), c);
}

test "two pools of different widths run side by side" {
    const allocator = std.testing.allocator;
    const width = 64;
    const rounds = 200;

    // Each range writes its slot into the cells it owns and runs a nested range on the same
    // context, while the other context does the same on its own pool.
    const Side = struct {
        exec: Context,
        slots: [width]std.atomic.Value(u32) = @splat(.init(0)),
        cells: [width]u32 = @splat(0),
        widest: std.atomic.Value(usize) = .init(0),

        fn drive(self: *@This()) void {
            for (0..rounds) |_| self.exec.run(width, width, self, range);
        }

        fn range(ctx: *anyopaque, start: usize, end: usize, slot: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            _ = self.widest.fetchMax(slot, .monotonic);
            for (start..end) |i| {
                var one = One{ .cell = &self.cells[i] };
                self.exec.run(1, 1, &one, One.call);
                _ = self.slots[i].fetchAdd(1, .monotonic);
            }
        }

        const One = struct {
            cell: *u32,
            fn call(ctx: *anyopaque, start: usize, end: usize, _: usize) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                for (start..end) |_| self.cell.* += 1;
            }
        };
    };

    const narrow = try Pool.init(allocator, 1);
    defer narrow.deinit(allocator);
    const wide = try Pool.init(allocator, 5);
    defer wide.deinit(allocator);

    var a = Side{ .exec = .{ .pool = narrow, .ways = narrow.slots() } };
    var b = Side{ .exec = .{ .pool = wide, .ways = wide.slots() } };
    try std.testing.expectEqual(@as(usize, 2), a.exec.workers());
    try std.testing.expectEqual(@as(usize, 6), b.exec.workers());

    const thread = try std.Thread.spawn(.{}, Side.drive, .{&a});
    b.drive();
    thread.join();

    try std.testing.expect(a.widest.load(.monotonic) < a.exec.workers());
    try std.testing.expect(b.widest.load(.monotonic) < b.exec.workers());
    for ([_]*Side{ &a, &b }) |side| {
        for (&side.slots, side.cells) |*seen, cell| {
            try std.testing.expectEqual(@as(u32, rounds), seen.load(.monotonic));
            try std.testing.expectEqual(@as(u32, rounds), cell);
        }
    }
}
