//! Divides the engine time between models. The model that used the least time, over its weight,
//! has the next pass, so a model with short passes runs several of them for one long pass of
//! another model.
//!
//! It reads no clock. The caller gives the time, in nanoseconds.

const std = @import("std");

const Shares = @This();

/// A reply needs a moment between two passes to pick a token and send it. The model with the
/// least time used gets this long to come back before another one takes the engine.
pub const comeback_ns = 5 * std.time.ns_per_ms;
/// A model that asks for nothing for this long is idle and loses its claim to the time that it
/// did not use.
pub const idle_ns = 100 * std.time.ns_per_ms;

pub const Share = struct {
    weight: f64 = 1,
    /// Time used, over the weight.
    used: f64 = 0,
    /// Whether a pass waits for its turn.
    posted: bool = false,
    /// Replies that run now, which is what makes it worth to wait for the next pass.
    replies: usize = 0,
    /// When the last pass ended.
    last: ?u64 = null,

    fn idle(self: *const Share, now: u64) bool {
        if (self.posted) return false;
        return now -| (self.last orelse return true) > idle_ns;
    }
};

pub const Pick = union(enum) {
    run: *Share,
    /// Nothing to run before this time, unless something is posted.
    wait: u64,
    idle,
};

all: std.ArrayList(*Share) = .empty,
/// The most time that any model used, which is where a model starts when no other one runs.
level: f64 = 0,
running: ?*Share = null,
began: u64 = 0,

/// Puts a pass in line.
pub fn post(self: *Shares, share: *Share, now: u64) void {
    if (share.idle(now)) share.used = @max(share.used, self.current(now));
    share.posted = true;
}

/// The least time used by a model that is not idle.
fn current(self: *const Shares, now: u64) f64 {
    var least: ?f64 = null;
    for (self.all.items) |share| {
        const used = if (share == self.running)
            share.used + @as(f64, @floatFromInt(now -| self.began)) / share.weight
        else if (share.idle(now)) continue else share.used;
        least = @min(least orelse used, used);
    }
    return least orelse self.level;
}

pub fn pick(self: *const Shares, now: u64) Pick {
    var best: ?*Share = null;
    var ready: ?*Share = null;
    for (self.all.items) |share| {
        const near = share.replies > 0 and now -| (share.last orelse 0) < comeback_ns;
        if (!share.posted and !near) continue;
        if (best == null or share.used < best.?.used) best = share;
        if (share.posted and (ready == null or share.used < ready.?.used)) ready = share;
    }
    const next = ready orelse return .idle;
    if (best.?.used < next.used) return .{ .wait = best.?.last.? + comeback_ns };
    return .{ .run = next };
}

pub fn begin(self: *Shares, share: *Share, now: u64) void {
    share.posted = false;
    self.running = share;
    self.began = now;
}

/// Ends the pass that `begin` started.
pub fn end(self: *Shares, now: u64) void {
    const share = self.running.?;
    share.used += @as(f64, @floatFromInt(now -| self.began)) / share.weight;
    share.last = now;
    self.level = @max(self.level, share.used);
    self.running = null;
}

const testing = std.testing;
const ms = std.time.ns_per_ms;

/// Models that always want another pass, on a clock that only moves when one runs.
const Sim = struct {
    shares: Shares = .{},
    models: []Model,
    now: u64 = 1000 * ms,

    const Model = struct {
        share: Share = .{ .replies = 1 },
        pass: u64,
        /// Time between a pass and the next request for one.
        gap: u64 = ms,
        due: ?u64 = 0,
        time: u64 = 0,
        passes: usize = 0,
        waited: u64 = 0,
        worst: u64 = 0,
    };

    fn init(self: *Sim) !void {
        for (self.models) |*model| try self.shares.all.append(testing.allocator, &model.share);
    }

    fn deinit(self: *Sim) void {
        self.shares.all.deinit(testing.allocator);
    }

    fn runUntil(self: *Sim, limit: u64) void {
        while (self.now < limit) {
            self.arrive(self.now);
            switch (self.shares.pick(self.now)) {
                .run => |share| {
                    const model: *Model = @fieldParentPtr("share", share);
                    self.shares.begin(share, self.now);
                    const done = self.now + model.pass;
                    self.arrive(done);
                    self.now = done;
                    self.shares.end(done);
                    model.time += model.pass;
                    model.passes += 1;
                    model.due = done + model.gap;
                    for (self.models) |*other| {
                        if (other == model) continue;
                        other.waited = if (other.share.posted) other.waited + model.pass else 0;
                        other.worst = @max(other.worst, other.waited);
                    }
                    model.waited = 0;
                },
                .wait => |until| self.now = @min(until, self.nextDue()),
                .idle => self.now = @max(self.now + 1, @min(limit, self.nextDue())),
            }
        }
    }

    /// Posts what comes due up to `limit`, in the order of time.
    fn arrive(self: *Sim, limit: u64) void {
        while (true) {
            var first: ?*Model = null;
            for (self.models) |*model| {
                const due = model.due orelse continue;
                if (due <= limit and (first == null or due < first.?.due.?)) first = model;
            }
            const model = first orelse return;
            self.shares.post(&model.share, model.due.?);
            model.due = null;
        }
    }

    fn nextDue(self: *const Sim) u64 {
        var next: u64 = std.math.maxInt(u64);
        for (self.models) |*model| if (model.due) |due| {
            next = @min(next, due);
        };
        return next;
    }
};

test "passes of very different length get equal time" {
    var models = [_]Sim.Model{ .{ .pass = 20 * ms }, .{ .pass = 700 * ms }, .{ .pass = 3 * ms } };
    var sim: Sim = .{ .models = &models };
    try sim.init();
    defer sim.deinit();
    sim.runUntil(200_000 * ms);
    for (models) |model| try testing.expectApproxEqRel(@as(f64, @floatFromInt(models[0].time)), @as(f64, @floatFromInt(model.time)), 0.02);
}

test "a weight of three gives three times the time" {
    var models = [_]Sim.Model{ .{ .pass = 20 * ms }, .{ .pass = 300 * ms } };
    models[0].share.weight = 3;
    var sim: Sim = .{ .models = &models };
    try sim.init();
    defer sim.deinit();
    sim.runUntil(200_000 * ms);
    const ratio = @as(f64, @floatFromInt(models[0].time)) / @as(f64, @floatFromInt(models[1].time));
    try testing.expectApproxEqRel(3, ratio, 0.02);
}

test "no model waits longer than the others need to catch up" {
    var models = [_]Sim.Model{ .{ .pass = 20 * ms }, .{ .pass = 700 * ms }, .{ .pass = 50 * ms }, .{ .pass = 300 * ms } };
    var sim: Sim = .{ .models = &models };
    try sim.init();
    defer sim.deinit();
    sim.runUntil(300_000 * ms);
    for (models) |model| {
        try testing.expect(model.passes > 50);
        // Each other model can use up to the longest pass, and a pass of its own on top.
        try testing.expect(model.worst <= 3 * 2 * 700 * ms);
    }
}

test "an idle model wakes at the level of the others" {
    var models = [_]Sim.Model{ .{ .pass = 20 * ms }, .{ .pass = 100 * ms, .due = null } };
    models[1].share.replies = 0;
    var sim: Sim = .{ .models = &models };
    try sim.init();
    defer sim.deinit();
    sim.runUntil(60_000 * ms);
    const before = models[0].time;

    models[1].share.replies = 1;
    models[1].due = sim.now;
    sim.runUntil(sim.now + 10_000 * ms);
    // The minute it slept through is not owed to it.
    try testing.expectApproxEqRel(@as(f64, @floatFromInt(models[0].time - before)), @as(f64, @floatFromInt(models[1].time)), 0.05);

    // The one that ran alone owes nothing for that either.
    models[1].due = null;
    models[1].share.posted = false;
    models[1].share.replies = 0;
    sim.runUntil(sim.now + 60_000 * ms);
    models[1].share.replies = 1;
    models[1].due = sim.now;
    const start = [_]u64{ models[0].time, models[1].time };
    sim.runUntil(sim.now + 10_000 * ms);
    try testing.expectApproxEqRel(@as(f64, @floatFromInt(models[0].time - start[0])), @as(f64, @floatFromInt(models[1].time - start[1])), 0.05);
}

test "one model never waits, and nothing waits for a model without replies" {
    var one: Share = .{ .replies = 1 };
    var other: Share = .{};
    var shares: Shares = .{};
    defer shares.all.deinit(testing.allocator);
    try shares.all.append(testing.allocator, &one);
    try shares.all.append(testing.allocator, &other);
    var now: u64 = 1000 * ms;
    for (0..5) |_| {
        shares.post(&one, now);
        try testing.expectEqual(&one, shares.pick(now).run);
        shares.begin(&one, now);
        now += 30 * ms;
        shares.end(now);
    }
    try testing.expectEqual(.idle, shares.pick(now));

    // `other` asks while `one` runs, and is still behind after its own short pass.
    other.replies = 1;
    shares.post(&one, now);
    shares.begin(&one, now);
    shares.post(&other, now);
    now += 30 * ms;
    shares.end(now);
    shares.post(&one, now);
    try testing.expectEqual(&other, shares.pick(now).run);
    shares.begin(&other, now);
    now += ms;
    shares.end(now);
    try testing.expectEqual(now + comeback_ns, shares.pick(now).wait);
    other.replies = 0;
    try testing.expectEqual(&one, shares.pick(now).run);
}
