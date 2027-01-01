//! What a model runs on: the generated kernels, the worker pool and the phase timers.
//!
//! The caller owns all three and they must outlive every state that uses them. Models that
//! point at the same pool share its workers.
const std = @import("std");
const jit = @import("jit.zig");
const pool_mod = @import("pool.zig");
const profile_mod = @import("profile.zig");
const Tensix = @import("tensix.zig").Tensix;

const Pool = pool_mod.Pool;

/// Lets several threads share one pool. A pool takes one range at a time and runs a second one
/// inline, so a caller waits here for its turn. A range that starts inside another one goes past.
pub const Gate = struct {
    /// The threads that start ranges.
    callers: [2]std.Thread.Id,
    /// The caller that has the pool, or zero.
    holder: std.atomic.Value(std.Thread.Id) = .init(0),

    fn enter(self: *Gate) bool {
        const me = std.Thread.getCurrentId();
        if (me != self.callers[0] and me != self.callers[1]) return false;
        if (self.holder.load(.monotonic) == me) return false;
        while (self.holder.cmpxchgWeak(0, me, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
        return true;
    }

    fn leave(self: *Gate) void {
        self.holder.store(0, .release);
    }
};

pub const Context = struct {
    /// Null runs the host path without generated kernels.
    compute: ?*jit.Compute = null,
    /// Read instead of `compute` when it is set. It lets the owner of a model move all of its
    /// states to another device between two passes.
    live: ?*const ?*jit.Compute = null,
    /// Null runs every range on the calling thread.
    pool: ?*Pool = null,
    /// The most workers that one range may use. It has no effect without a pool.
    ways: usize = 1,
    /// The Tenstorrent card that holds some of the matrices and experts.
    tensix: ?*Tensix = null,
    /// Which of the two groups of chats this is, for the card.
    lane: u1 = 0,
    gate: ?*Gate = null,
    /// Null leaves the phases untimed.
    profile: ?*profile_mod.Profile = null,

    pub fn device(self: *const Context) ?*jit.Compute {
        return if (self.live) |live| live.* else self.compute;
    }

    /// The width to size per worker scratch with. A state keeps the width it was allocated
    /// for, because a kernel never uses more slots than its scratch can hold.
    pub fn workers(self: *const Context) usize {
        return if (self.pool == null) 1 else @max(1, self.ways);
    }

    /// Splits `[0, total)` over the pool, or runs it inline when there is none.
    ///
    /// A call from inside another range runs inline, because the pool refuses to be entered
    /// twice. A kernel can then be split without a check of everything it calls.
    pub fn run(self: *const Context, total: usize, limit: usize, ctx: *anyopaque, func: pool_mod.Func) void {
        self.runAlongside(total, limit, ctx, func, null);
    }

    pub fn runAlongside(self: *const Context, total: usize, limit: usize, ctx: *anyopaque, func: pool_mod.Func, task: ?pool_mod.CallerTask) void {
        self.runChunked(total, limit, 4, ctx, func, task);
    }

    pub fn runChunked(self: *const Context, total: usize, limit: usize, max_chunks: usize, ctx: *anyopaque, func: pool_mod.Func, task: ?pool_mod.CallerTask) void {
        const p = self.pool orelse {
            if (task) |t| t.run(t.ctx);
            func(ctx, 0, total, 0);
            return;
        };
        const held = if (self.gate) |g| g.enter() else false;
        defer if (held) self.gate.?.leave();
        p.runChunked(total, @min(limit, self.ways), max_chunks, ctx, func, task);
    }

    pub fn traceRegions(self: *const Context, trace: ?*pool_mod.RegionTrace) void {
        if (self.pool) |p| p.trace = trace;
    }

    /// Nanoseconds now, or zero when nothing is timed so the caller pays nothing.
    pub fn mark(self: *const Context) u64 {
        return if (self.profile == null) 0 else profile_mod.now();
    }

    pub fn add(self: *const Context, phase: profile_mod.Phase, from: u64) void {
        if (self.profile) |p| p.add(phase, from);
    }

    /// The time of a phase so far, zero when nothing is timed.
    pub fn spent(self: *const Context, phase: profile_mod.Phase) u64 {
        return if (self.profile) |p| p.total(phase) else 0;
    }
};
