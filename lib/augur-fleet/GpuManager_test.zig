const std = @import("std");
const gm = @import("GpuManager.zig");

const GpuManager = gm.GpuManager;
const Model = gm.Model;
const Gpu = gm.Gpu;
const testing = std.testing;
const s = std.time.ns_per_s;

fn queue(max_wait_s: u64) gm.Policy {
    return .{ .queue = .{ .max_wait_ns = max_wait_s * s } };
}

/// A manager on a clock in seconds, with its answers as text.
const Bench = struct {
    manager: GpuManager,
    text: std.ArrayList(u8) = .empty,

    fn init(gpus: []const Gpu, models: []const Model) !Bench {
        return .{ .manager = try .init(testing.allocator, gpus, models) };
    }

    fn deinit(self: *Bench) void {
        self.manager.deinit();
        self.text.deinit(testing.allocator);
    }

    /// Sends the event and compares every action that comes out of it.
    fn send(self: *Bench, at: u64, event: gm.Event, want: []const u8) !void {
        try self.manager.handle(event, at * s);
        self.text.clearRetainingCapacity();
        while (self.manager.next()) |action| {
            if (self.text.items.len > 0) try self.text.appendSlice(testing.allocator, ", ");
            switch (action) {
                .admit => |it| try self.text.print(testing.allocator, "admit {d}", .{it.request}),
                .wait => |it| try self.text.print(testing.allocator, "wait {d}", .{it.request}),
                .refuse => |it| try self.text.print(testing.allocator, "refuse {d} for {d}", .{ it.request, it.retry_after_ns / s }),
                .remove => |it| try self.text.print(testing.allocator, "remove m{d} from {d}", .{ it.model, it.device }),
                .place => |it| try self.text.print(testing.allocator, "place m{d} on {d} with {d}", .{ it.model, it.device, it.budget }),
                .run_on_cpu => |model| try self.text.print(testing.allocator, "cpu m{d}", .{model}),
            }
        }
        try testing.expectEqualStrings(want, self.text.items);
    }

    fn ask(self: *Bench, at: u64, model: gm.ModelId, request: gm.RequestId, want: []const u8) !void {
        return self.send(at, .{ .arrived = .{ .model = model, .request = request } }, want);
    }

    fn wake(self: *const Bench, at: u64) ?u64 {
        return if (self.manager.wakeAt(at * s)) |ns| ns / s else null;
    }
};

fn expectSizes(gpus: []const Gpu, models: []const Model, want: []const gm.Size) !void {
    var got: [4]gm.Size = undefined;
    gm.sizes(gpus, models, got[0..models.len]);
    try testing.expectEqualDeep(want, got[0..models.len]);
}

test "shares become sizes" {
    const gpu = [_]Gpu{.{ .memory = 110, .reserve = 10 }};
    // A percentage is of the memory after the reserve, and an automatic share gets the rest.
    try expectSizes(&gpu, &.{
        .{ .device = 0, .share = .{ .percent = 25 }, .need = 90 },
        .{ .device = 0, .share = .{ .bytes = 30 }, .need = 20 },
        .{ .device = 0, .need = 200 },
        .{},
    }, &.{ .{ .bytes = 25 }, .{ .bytes = 30 }, .{ .bytes = 45 }, .cpu });
    // What a small model leaves of its equal part goes to the others.
    try expectSizes(&gpu, &.{
        .{ .device = 0, .need = 10 },
        .{ .device = 0, .need = 80 },
        .{ .device = 0, .need = 90 },
    }, &.{ .{ .bytes = 10 }, .{ .bytes = 45 }, .{ .bytes = 45 } });
    // A model that needs all of itself on the device gets it, and the other one what is left.
    try expectSizes(&gpu, &.{
        .{ .device = 0, .need = 63, .least = 63 },
        .{ .device = 0, .need = 97, .least = 10 },
    }, &.{ .{ .bytes = 63 }, .{ .bytes = 37 } });
    // Without room for both, each gets a turn with what it needs.
    try expectSizes(&gpu, &.{
        .{ .device = 0, .need = 63, .least = 63 },
        .{ .device = 0, .need = 97, .least = 50 },
    }, &.{ .{ .bytes = 63 }, .{ .bytes = 97 } });
}

test "a share that is too small runs on the CPU or is refused" {
    const gpu = [_]Gpu{.{ .memory = 100 }};
    const share: gm.Share = .{ .bytes = 40 };
    const models = [_]Model{
        .{ .device = 0, .share = share, .need = 60, .least = 10 },
        .{ .device = 0, .share = share, .need = 60, .least = 60 },
        .{ .device = 0, .share = share, .need = 60, .least = 10, .too_small = .refuse },
    };
    try expectSizes(&gpu, &models, &.{ .{ .bytes = 40 }, .cpu, .refused });
    try testing.expectError(error.ShareTooSmall, Bench.init(&gpu, &models));

    var bench: Bench = try .init(&gpu, models[0..2]);
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 40");
    try bench.ask(0, 1, 1, "admit 1");
}

test "models that fit together are placed at the start and stay" {
    var bench: Bench = try .init(&.{.{ .memory = 100 }}, &.{
        .{ .device = 0, .need = 40 },
        .{ .device = 0, .need = 60 },
        .{},
    });
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 40");
    try bench.ask(1, 1, 1, "wait 1");
    try bench.send(2, .{ .placed = 0 }, "place m1 on 0 with 60");
    try bench.ask(3, 0, 2, "admit 2");
    try bench.send(4, .{ .placed = 1 }, "admit 1");
    try bench.ask(5, 2, 3, "admit 3");
    try bench.send(900, .tick, "");
    try testing.expectEqual(null, bench.wake(900));
    try testing.expectEqual(0, bench.manager.swaps(1));
}

const turns = [_]Model{
    .{ .device = 0, .need = 80, .least = 80, .when_full = queue(20) },
    .{ .device = 0, .need = 70, .least = 70, .when_full = queue(20) },
};

/// `turns` with the first model placed at zero.
fn placedFirst(gpus: []const Gpu, models: []const Model) !Bench {
    var bench: Bench = try .init(gpus, models);
    errdefer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 80");
    try bench.send(0, .{ .placed = 0 }, "");
    return bench;
}

test "a queued model gets the device as soon as the holder is idle" {
    var bench = try placedFirst(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.ask(1, 0, 1, "admit 1");
    try bench.ask(2, 1, 2, "wait 2");
    // The holder keeps taking requests while the other one waits.
    try bench.ask(3, 0, 3, "admit 3");
    try bench.send(4, .{ .ended = 0 }, "");
    try bench.send(5, .{ .ended = 0 }, "remove m0 from 0");
    try bench.ask(6, 0, 4, "wait 4");
    try bench.send(7, .{ .removed = 0 }, "place m1 on 0 with 70");
    try testing.expectEqual(0, bench.manager.budget(0));
    try bench.send(8, .{ .placed = 1 }, "admit 2");
    try testing.expectEqual(1, bench.manager.swaps(1));
    try bench.send(9, .{ .ended = 1 }, "remove m1 from 0");
}

test "a long wait makes the holder drain, and no reply is stopped" {
    var bench = try placedFirst(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.ask(1, 0, 1, "admit 1");
    try bench.ask(2, 1, 2, "wait 2");
    try testing.expectEqual(22, bench.wake(2).?);
    try bench.send(21, .tick, "");
    try bench.ask(21, 0, 3, "admit 3");
    try bench.send(22, .tick, "");
    try testing.expectEqual(.draining, bench.manager.phase(0));
    try testing.expectEqual(null, bench.wake(22));
    try bench.ask(23, 0, 4, "wait 4");
    try bench.send(24, .{ .ended = 0 }, "");
    try bench.send(50, .{ .ended = 0 }, "remove m0 from 0");
    try bench.send(51, .{ .removed = 0 }, "place m1 on 0 with 70");
    try bench.send(52, .{ .placed = 1 }, "admit 2");
    // The request that came at 23 has waited too long by now, and no minimum time protects m1.
    try testing.expectEqual(.draining, bench.manager.phase(1));
    try bench.send(53, .{ .ended = 1 }, "remove m1 from 0");
}

test "a holder goes on when nobody waits any more" {
    var bench = try placedFirst(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.ask(1, 0, 1, "admit 1");
    try bench.ask(2, 1, 2, "wait 2");
    try bench.send(22, .tick, "");
    try bench.ask(23, 0, 3, "wait 3");
    try bench.send(24, .{ .abandoned = 2 }, "admit 3");
    try testing.expectEqual(.on, bench.manager.phase(0));

    // Too late to call back: it is removed, and comes back for its own request.
    try bench.send(25, .{ .ended = 0 }, "");
    try bench.send(25, .{ .ended = 0 }, "");
    try bench.ask(26, 1, 4, "remove m0 from 0, wait 4");
    try bench.send(27, .{ .abandoned = 4 }, "");
    try bench.send(28, .{ .removed = 0 }, "");
    try bench.ask(29, 0, 5, "place m0 on 0 with 80, wait 5");
    try testing.expectEqual(0, bench.manager.swaps(0));
}

test "a rejecting model is refused until the holder is idle" {
    var models = turns;
    models[1].when_full = .reject;
    var bench = try placedFirst(&.{.{ .memory = 100, .min_hold_ns = 60 * s }}, &models);
    defer bench.deinit();
    try bench.ask(1, 0, 1, "admit 1");
    try bench.ask(2, 1, 2, "refuse 2 for 58");
    try bench.ask(55, 1, 3, "refuse 3 for 10");
    try bench.ask(70, 1, 4, "refuse 4 for 10");
    try testing.expectEqual(null, bench.wake(70));
    // Idle alone changes nothing. The next request does.
    try bench.send(71, .{ .ended = 0 }, "");
    try bench.ask(72, 1, 5, "remove m0 from 0, wait 5");
    try bench.ask(73, 1, 6, "wait 6");
    try bench.send(74, .{ .removed = 0 }, "place m1 on 0 with 70");
    try bench.send(75, .{ .placed = 1 }, "admit 5, admit 6");
}

test "a model stays for its minimum time under both policies" {
    var models = turns;
    models[0].when_full = .reject;
    var bench = try placedFirst(&.{.{ .memory = 100, .min_hold_ns = 30 * s }}, &models);
    defer bench.deinit();
    try bench.ask(1, 1, 1, "wait 1");
    try testing.expectEqual(21, bench.wake(1).?);
    try bench.send(21, .tick, "");
    try testing.expectEqual(30, bench.wake(21).?);
    try bench.ask(29, 0, 2, "admit 2");
    try bench.send(29, .{ .ended = 0 }, "");
    try bench.send(30, .tick, "remove m0 from 0");
    try bench.send(31, .{ .removed = 0 }, "place m1 on 0 with 70");
    try bench.send(40, .{ .placed = 1 }, "admit 1");
    try bench.send(41, .{ .ended = 1 }, "");
    // The time counts from the end of the placement.
    try bench.ask(69, 0, 3, "refuse 3 for 10");
    try bench.ask(70, 0, 4, "remove m1 from 0, wait 4");
}

test "a failed placement leaves the model on the CPU" {
    var bench = try placedFirst(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.ask(1, 1, 1, "remove m0 from 0, wait 1");
    try bench.ask(1, 0, 2, "wait 2");
    try bench.send(2, .{ .removed = 0 }, "place m1 on 0 with 70");
    try bench.send(3, .{ .place_failed = 1 }, "cpu m1, admit 1, place m0 on 0 with 80");
    try bench.send(4, .{ .placed = 0 }, "admit 2");
    try bench.ask(5, 1, 3, "admit 3");
}

test "a failed removal costs the memory and nobody waits for it" {
    var bench = try placedFirst(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.ask(1, 1, 1, "remove m0 from 0, wait 1");
    try bench.ask(1, 0, 2, "wait 2");
    try bench.send(2, .{ .remove_failed = 0 }, "cpu m0, admit 2, cpu m1, admit 1");
    try testing.expectEqual(80, bench.manager.budget(0));
}

test "a failed placement that keeps memory costs it" {
    var bench: Bench = try .init(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 80");
    try bench.ask(1, 1, 1, "wait 1");
    try bench.send(2, .{ .remove_failed = 0 }, "cpu m0, cpu m1, admit 1");
    try testing.expectEqual(80, bench.manager.budget(0));
}

test "a model that no longer fits goes to the CPU without a change" {
    var bench: Bench = try .init(&.{.{ .memory = 100, .min_hold_ns = 9 * s }}, &.{
        .{ .device = 0, .share = .{ .bytes = 60 }, .need = 60 },
        .{ .device = 0, .share = .{ .bytes = 45 }, .need = 45 },
        .{ .device = 0, .share = .{ .bytes = 40 }, .need = 40 },
        .{ .device = 0, .share = .{ .bytes = 50 }, .need = 50 },
    });
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 60");
    try bench.send(0, .{ .placed = 0 }, "place m2 on 0 with 40");
    try bench.send(1, .{ .placed = 2 }, "");
    try bench.ask(9, 1, 1, "remove m0 from 0, wait 1");
    try bench.send(10, .{ .remove_failed = 0 }, "cpu m0, cpu m1, admit 1");
    try bench.ask(11, 3, 2, "cpu m3, admit 2");
    try testing.expectEqual(.on, bench.manager.phase(2));
}

test "three models on one device leave in the order of their last use" {
    var bench: Bench = try .init(&.{.{ .memory = 100 }}, &.{
        .{ .device = 0, .share = .{ .bytes = 50 }, .need = 50, .when_full = queue(20) },
        .{ .device = 0, .share = .{ .bytes = 50 }, .need = 50, .when_full = queue(20) },
        .{ .device = 0, .share = .{ .bytes = 50 }, .need = 50, .when_full = queue(20) },
    });
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 50");
    try bench.send(0, .{ .placed = 0 }, "place m1 on 0 with 50");
    try bench.send(0, .{ .placed = 1 }, "");
    try bench.ask(1, 1, 1, "admit 1");
    try bench.send(2, .{ .ended = 1 }, "");
    try bench.ask(3, 0, 2, "admit 2");
    try bench.send(4, .{ .ended = 0 }, "");
    try bench.ask(5, 2, 3, "remove m1 from 0, wait 3");
    // The one that stays goes on answering through the swap.
    try bench.ask(5, 0, 4, "admit 4");
    try bench.send(6, .{ .removed = 1 }, "place m2 on 0 with 50");
    try bench.send(7, .{ .placed = 2 }, "admit 3");
    // Both are busy now, and the first to have waited too long gets the first place.
    try bench.ask(8, 1, 5, "wait 5");
    try bench.send(28, .tick, "");
    try testing.expectEqual(.draining, bench.manager.phase(0));
    try testing.expectEqual(.on, bench.manager.phase(2));
}

test "one large model takes the place of two and spares a third" {
    const share = struct {
        fn of(bytes: u64) Model {
            return .{ .device = 0, .share = .{ .bytes = bytes }, .need = bytes, .when_full = queue(20) };
        }
    }.of;
    var bench: Bench = try .init(&.{.{ .memory = 100 }}, &.{ share(20), share(50), share(30), share(75) });
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 20");
    try bench.send(0, .{ .placed = 0 }, "place m1 on 0 with 50");
    try bench.send(1, .{ .placed = 1 }, "place m2 on 0 with 30");
    try bench.send(2, .{ .placed = 2 }, "");
    // The oldest two are too small together, and the third makes the first one unnecessary.
    try bench.ask(3, 3, 1, "remove m1 from 0, remove m2 from 0, wait 1");
    try bench.send(4, .{ .removed = 2 }, "");
    try bench.send(5, .{ .removed = 1 }, "place m3 on 0 with 75");
    try testing.expectEqual(.on, bench.manager.phase(0));
}

test "nobody who comes later takes the device from under a late model" {
    const share = struct {
        fn of(bytes: u64) Model {
            return .{ .device = 0, .share = .{ .bytes = bytes }, .need = bytes, .when_full = queue(20) };
        }
    }.of;
    var bench: Bench = try .init(&.{.{ .memory = 90, .min_hold_ns = 30 * s }}, &.{ share(30), share(50), share(90), share(40) });
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 30");
    try bench.send(0, .{ .placed = 0 }, "place m1 on 0 with 50");
    try bench.send(20, .{ .placed = 1 }, "");
    try bench.ask(21, 2, 1, "wait 1");
    // m0 could go for m3, but m2 needs the whole device and is late.
    try bench.ask(45, 3, 2, "wait 2");
    try bench.send(50, .tick, "remove m0 from 0, remove m1 from 0");
}

test "devices do not wait for each other" {
    var bench: Bench = try .init(&.{ .{ .memory = 100 }, .{ .memory = 50, .min_hold_ns = 9 * s } }, &.{
        .{ .device = 0, .need = 80, .least = 80 },
        .{ .device = 1, .need = 50, .least = 50 },
        .{ .device = 1, .need = 40, .least = 40 },
    });
    defer bench.deinit();
    try bench.send(0, .start, "place m0 on 0 with 80, place m1 on 1 with 50");
    try bench.send(1, .{ .placed = 1 }, "");
    try bench.ask(2, 2, 1, "wait 1");
    try bench.send(10, .tick, "remove m1 from 1");
    try bench.send(11, .{ .placed = 0 }, "");
    try bench.ask(12, 0, 2, "admit 2");
    try bench.send(13, .{ .removed = 1 }, "place m2 on 1 with 40");
}

test "a stop refuses what waits and lets the replies end" {
    var bench = try placedFirst(&.{.{ .memory = 100 }}, &turns);
    defer bench.deinit();
    try bench.ask(1, 0, 1, "admit 1");
    try bench.ask(2, 1, 2, "wait 2");
    try bench.send(22, .tick, "");
    try bench.send(23, .stop, "refuse 2 for 10");
    try testing.expectEqual(.on, bench.manager.phase(0));
    try bench.ask(24, 0, 3, "refuse 3 for 10");
    try bench.send(25, .{ .ended = 0 }, "");
}

/// Plays the program around a manager with random requests, and keeps its own book of what is
/// where to check every action against.
const World = struct {
    const Due = struct { at: u64, event: gm.Event };
    const Held = struct { where: enum { off, moving, on, leaving, cpu } = .off, budget: u64 = 0, replies: usize = 0, placed_at: u64 = 0 };
    const Wait = struct { model: gm.ModelId, since: u64 };

    const longest_reply = 8 * s;
    const longest_move = 3 * s;

    random: std.Random,
    gpus: []const Gpu,
    models: []const Model,
    manager: GpuManager,
    now: u64 = 0,
    due: std.ArrayList(Due) = .empty,
    held: [8]Held = @splat(.{}),
    waiting: std.AutoArrayHashMapUnmanaged(gm.RequestId, Wait) = .empty,
    /// The longest that a request can wait, from the rules.
    bound: u64,
    answered: usize = 0,
    evictions: usize = 0,
    /// Out of a thousand placements and removals.
    failures: u32,

    fn init(random: std.Random, gpus: []const Gpu, models: []const Model, failures: u32) !World {
        var slowest: u64 = 0;
        for (models) |model| if (model.when_full == .queue) {
            slowest = @max(slowest, model.when_full.queue.max_wait_ns);
        };
        var hold: u64 = 0;
        for (gpus) |gpu| hold = @max(hold, gpu.min_hold_ns);
        // Its own patience, and then one full change for each model that came before.
        const change = hold + longest_reply + 2 * longest_move;
        var world: World = .{
            .random = random,
            .gpus = gpus,
            .models = models,
            .manager = try .init(testing.allocator, gpus, models),
            .bound = slowest + (models.len + 1) * change,
            .failures = failures,
        };
        for (models, 0..) |_, i| {
            if (world.manager.phase(@intCast(i)) == .cpu) world.held[i].where = .cpu;
        }
        return world;
    }

    fn deinit(self: *World) void {
        self.manager.deinit();
        self.due.deinit(testing.allocator);
        self.waiting.deinit(testing.allocator);
    }

    fn after(self: *World, most: u64, event: gm.Event) !void {
        try self.due.append(testing.allocator, .{ .at = self.now + self.random.uintAtMost(u64, most), .event = event });
    }

    fn send(self: *World, event: gm.Event) !void {
        switch (event) {
            .arrived => |it| try self.waiting.put(testing.allocator, it.request, .{ .model = it.model, .since = self.now }),
            .abandoned => |request| _ = self.waiting.swapRemove(request),
            .ended => |model| self.held[model].replies -= 1,
            .placed => |model| {
                self.held[model].where = .on;
                self.held[model].placed_at = self.now;
            },
            // The budget stays on the books.
            .remove_failed => |model| self.held[model].where = .off,
            .place_failed, .removed => |model| {
                self.held[model].where = .off;
                self.held[model].budget = 0;
            },
            .start, .tick, .stop => {},
        }
        try self.manager.handle(event, self.now);
        while (self.manager.next()) |action| try self.obey(action);
        try self.check();
    }

    fn obey(self: *World, action: gm.Action) !void {
        switch (action) {
            .admit => |it| {
                const held = &self.held[it.model];
                try testing.expect(held.where == .on or held.where == .cpu);
                try testing.expect(self.waiting.swapRemove(it.request));
                held.replies += 1;
                self.answered += 1;
                try self.after(longest_reply, .{ .ended = it.model });
            },
            .refuse => |it| {
                try testing.expect(self.waiting.swapRemove(it.request));
                try testing.expect(it.retry_after_ns > 0);
                self.answered += 1;
            },
            .wait => |it| try testing.expect(self.waiting.contains(it.request)),
            .remove => |it| {
                const held = &self.held[it.model];
                try testing.expectEqual(.on, held.where);
                try testing.expectEqual(0, held.replies);
                try testing.expect(self.now >= held.placed_at + self.gpus[it.device].min_hold_ns);
                try testing.expect(self.someoneWaits(it.device));
                held.where = .leaving;
                self.evictions += 1;
                try self.after(longest_move, if (self.fails()) .{ .remove_failed = it.model } else .{ .removed = it.model });
            },
            .place => |it| {
                const held = &self.held[it.model];
                try testing.expectEqual(.off, held.where);
                held.where = .moving;
                held.budget = it.budget;
                try self.after(longest_move, if (self.fails()) .{ .place_failed = it.model } else .{ .placed = it.model });
            },
            .run_on_cpu => |model| {
                try testing.expectEqual(.off, self.held[model].where);
                self.held[model].where = .cpu;
            },
        }
    }

    fn fails(self: *World) bool {
        return self.random.uintLessThan(u32, 1000) < self.failures;
    }

    /// Whether a request waits for a model that is not on this device.
    fn someoneWaits(self: *const World, device: gm.DeviceId) bool {
        for (self.waiting.values()) |wait| {
            if (self.models[wait.model].device == device and self.held[wait.model].where == .off) return true;
        }
        return false;
    }

    fn check(self: *const World) !void {
        for (self.gpus, 0..) |gpu, device| {
            var sum: u64 = 0;
            for (self.models, self.held[0..self.models.len]) |model, held| {
                if (model.device == @as(gm.DeviceId, @intCast(device))) sum += held.budget;
            }
            try testing.expect(sum <= gpu.memory - gpu.reserve);
        }
        for (self.waiting.values()) |wait| try testing.expect(self.now - wait.since <= self.bound);
    }

    fn step(self: *World) !void {
        var first: ?usize = null;
        for (self.due.items, 0..) |due, i| {
            if (first == null or due.at < self.due.items[first.?].at) first = i;
        }
        const wake = self.manager.wakeAt(self.now);
        const at = if (first) |i| self.due.items[i].at else null;
        if (wake) |tick| if (at == null or tick <= at.?) {
            self.now = tick;
            return self.send(.tick);
        };
        const due = self.due.swapRemove(first.?);
        self.now = due.at;
        return self.send(due.event);
    }

    fn run(self: *World, requests: usize) !void {
        try self.send(.start);
        // Bursts, a steady load and pauses, so holders are sometimes idle and sometimes not.
        var at: u64 = 0;
        for (0..requests) |id| {
            at += switch (self.random.uintLessThan(u32, 20)) {
                0 => self.random.uintAtMost(u64, 120 * s),
                1...8 => 0,
                else => self.random.uintAtMost(u64, 4 * s),
            };
            const model = self.random.uintLessThan(gm.ModelId, @intCast(self.models.len));
            try self.due.append(testing.allocator, .{ .at = at, .event = .{ .arrived = .{ .model = model, .request = id } } });
            if (self.random.uintLessThan(u32, 10) == 0) {
                try self.due.append(testing.allocator, .{ .at = at + self.random.uintAtMost(u64, 30 * s), .event = .{ .abandoned = id } });
            }
        }
        while (self.due.items.len > 0 or self.waiting.count() > 0) {
            try testing.expect(self.due.items.len > 0 or self.manager.wakeAt(self.now) != null);
            try self.step();
        }
    }
};

test "random requests never break a rule" {
    const gpus = [_]Gpu{
        .{ .memory = 110, .reserve = 10, .min_hold_ns = 15 * s },
        .{ .memory = 64, .reserve = 0, .min_hold_ns = 0 },
    };
    var evictions: usize = 0;
    for (0..40) |seed| {
        var prng: std.Random.DefaultPrng = .init(seed);
        const random = prng.random();
        var models: [6]Model = undefined;
        for (&models) |*model| {
            const need = random.intRangeAtMost(u64, 10, 100);
            model.* = .{
                .device = switch (random.uintLessThan(u32, 8)) {
                    0 => null,
                    1...3 => 1,
                    else => 0,
                },
                .share = switch (random.uintLessThan(u32, 3)) {
                    0 => .{ .percent = random.float(f32) * 99 + 1 },
                    1 => .{ .bytes = random.intRangeAtMost(u64, 10, 110) },
                    else => .auto,
                },
                .need = need,
                .least = if (random.boolean()) need else need / 4,
                .when_full = if (random.uintLessThan(u32, 3) == 0) .reject else queue(random.uintAtMost(u64, 40)),
            };
        }
        // Most runs have no failures, because each one sends a model to the CPU for good.
        var world: World = try .init(random, &gpus, &models, if (seed % 4 == 0) 100 else 0);
        defer world.deinit();
        errdefer std.debug.print("seed {d}\n", .{seed});
        try world.run(1500);
        evictions += world.evictions;
    }
    // The rules were put to work.
    try testing.expect(evictions > 1000);
}

test "a failed allocation changes nothing" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    var manager: GpuManager = try .init(failing.allocator(), &.{.{ .memory = 100 }}, &turns);
    defer manager.deinit();
    failing.fail_index = failing.alloc_index;
    try testing.expectError(error.OutOfMemory, manager.handle(.{ .arrived = .{ .model = 0, .request = 1 } }, 0));
    try testing.expectEqual(null, manager.next());
    try testing.expectEqual(.off, manager.phase(0));
}
