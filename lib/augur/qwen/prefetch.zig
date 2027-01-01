//! Brings pages of the n-gram table into memory before the model reads them.
//!
//! The table is a mapped file with random reads. A page that is not in memory makes the pass wait
//! for the drive. The compute thread gives the pages of a row to a ring and goes on. Helper threads
//! take the pages, start the read with `madvise` and then touch each page, so that the page is
//! mapped when the pass comes to it. A helper sleeps when the ring is empty.

const std = @import("std");
const builtin = @import("builtin");
const loader = @import("loader.zig");
const ngram = @import("ngram.zig");
const Workers = @import("../Workers.zig").Workers;

const Allocator = std.mem.Allocator;
const Atomic = std.atomic.Value;

/// Pages that the ring holds. A request that finds it full is dropped.
const ring_len = 8192;
const mask = ring_len - 1;
/// Pages that the table of recent requests remembers. A longer block of rows asks some pages twice.
const seen_len = 4096;
/// Pages that a helper takes before it starts the reads.
const take = 16;
/// The most helpers.
pub const max_helpers = 8;

const Slot = struct {
    seq: Atomic(u64),
    page: u64,
};

pub const Stats = struct {
    /// Pages put in the ring.
    asked: u64,
    /// Pages left out because a request for them was recent.
    repeated: u64,
    /// Pages left out because the ring was full.
    dropped: u64,
    /// Pages that the helpers have touched.
    touched: u64,
};

pub const Prefetch = struct {
    gpa: Allocator,
    io: std.Io,
    table: *const loader.NgramWeights,
    page_shift: u6,
    ring: []Slot,
    threads: []std.Thread,
    running: usize = 0,
    stop: Atomic(bool) = .init(false),
    /// Next slot to write and next slot to read.
    head: Atomic(u64) align(64) = .init(0),
    tail: Atomic(u64) align(64) = .init(0),
    /// Helpers that sleep or are about to, and the word that they sleep on.
    idle: Atomic(u32) align(64) = .init(0),
    wake: Atomic(u32) = .init(0),
    asked: Atomic(u64) = .init(0),
    repeated: Atomic(u64) = .init(0),
    dropped: Atomic(u64) = .init(0),
    touched: Atomic(u64) = .init(0),
    seen: [seen_len]Atomic(u64) align(64) = @splat(.init(0)),

    /// Starts `helpers` threads for `table`, or returns null when there is nothing to start: no
    /// helper is wanted, the system is not Linux or no thread could start. `table` must outlive
    /// the result. With `workers` the calling thread runs on every core while the helpers start, so that
    /// they do not inherit its pin. The caller pins it again.
    pub fn start(gpa: Allocator, io: std.Io, table: *const loader.NgramWeights, workers: ?*const Workers, helpers: u32) Allocator.Error!?*Prefetch {
        if (builtin.os.tag != .linux or helpers == 0) return null;
        const self = try gpa.create(Prefetch);
        errdefer gpa.destroy(self);
        const ring = try gpa.alloc(Slot, ring_len);
        errdefer gpa.free(ring);
        const threads = try gpa.alloc(std.Thread, @min(helpers, max_helpers));
        errdefer gpa.free(threads);
        for (ring, 0..) |*slot, i| slot.* = .{ .seq = .init(i), .page = 0 };
        self.* = .{
            .gpa = gpa,
            .io = io,
            .table = table,
            .page_shift = @intCast(std.math.log2_int(usize, std.heap.pageSize())),
            .ring = ring,
            .threads = threads,
        };
        if (workers) |w| w.loosen();
        for (threads) |*thread| {
            thread.* = std.Thread.spawn(.{}, helper, .{self}) catch break;
            self.running += 1;
        }
        if (self.running == 0) {
            gpa.free(threads);
            gpa.free(ring);
            gpa.destroy(self);
            return null;
        }
        return self;
    }

    /// Stops the helpers and frees the ring. Requests that wait are dropped.
    pub fn deinit(self: *Prefetch) void {
        self.stop.store(true, .seq_cst);
        _ = self.wake.fetchAdd(1, .seq_cst);
        self.io.futexWake(u32, &self.wake.raw, @intCast(self.running));
        for (self.threads[0..self.running]) |thread| thread.join();
        const gpa = self.gpa;
        gpa.free(self.threads);
        gpa.free(self.ring);
        gpa.destroy(self);
    }

    /// Asks for the pages of the rows of `token` after `history`. It does not wake a helper:
    /// call `kick` after the last ask of a group.
    pub fn ask(self: *Prefetch, history: ngram.History, token: u32) void {
        const spec = &self.table.spec;
        const ids = spec.rows(history, token);
        for (ids[0..spec.n_heads]) |id| {
            const row = self.table.row(id);
            const first = @intFromPtr(row.ptr) >> self.page_shift;
            const last = (@intFromPtr(row.ptr) + row.len - 1) >> self.page_shift;
            self.page(first);
            if (last != first) self.page(last);
        }
    }

    /// `ask` for each of `tokens` in turn, then `kick`. `history` is the one after them when it
    /// returns.
    pub fn request(self: *Prefetch, history: *ngram.History, tokens: []const u32) void {
        for (tokens) |token| {
            self.ask(history.*, token);
            history.push(token);
        }
        self.kick();
    }

    /// Wakes the helpers when they sleep.
    pub fn kick(self: *Prefetch) void {
        if (self.idle.load(.seq_cst) == 0) return;
        _ = self.wake.fetchAdd(1, .seq_cst);
        self.io.futexWake(u32, &self.wake.raw, @intCast(self.running));
    }

    pub fn stats(self: *const Prefetch) Stats {
        return .{
            .asked = self.asked.load(.monotonic),
            .repeated = self.repeated.load(.monotonic),
            .dropped = self.dropped.load(.monotonic),
            .touched = self.touched.load(.monotonic),
        };
    }

    fn page(self: *Prefetch, number: u64) void {
        const mark = &self.seen[number % seen_len];
        if (mark.load(.monotonic) == number +% 1) return bump(&self.repeated);
        mark.store(number +% 1, .monotonic);
        if (self.push(number)) return bump(&self.asked);
        mark.store(0, .monotonic);
        bump(&self.dropped);
    }

    /// A counter that mostly one thread writes. It does not need a locked add.
    fn bump(counter: *Atomic(u64)) void {
        counter.store(counter.load(.monotonic) +% 1, .monotonic);
    }

    fn push(self: *Prefetch, number: u64) bool {
        var pos = self.head.load(.monotonic);
        while (true) {
            const slot = &self.ring[pos & mask];
            const diff: i64 = @bitCast(slot.seq.load(.acquire) -% pos);
            if (diff == 0) {
                pos = self.head.cmpxchgWeak(pos, pos + 1, .seq_cst, .monotonic) orelse {
                    slot.page = number;
                    slot.seq.store(pos + 1, .seq_cst);
                    return true;
                };
            } else if (diff < 0) {
                return false;
            } else {
                pos = self.head.load(.monotonic);
            }
        }
    }

    fn pop(self: *Prefetch) ?u64 {
        var pos = self.tail.load(.monotonic);
        while (true) {
            const slot = &self.ring[pos & mask];
            const diff: i64 = @bitCast(slot.seq.load(.seq_cst) -% (pos + 1));
            if (diff == 0) {
                pos = self.tail.cmpxchgWeak(pos, pos + 1, .seq_cst, .monotonic) orelse {
                    const number = slot.page;
                    slot.seq.store(pos + ring_len, .release);
                    return number;
                };
            } else if (diff < 0) {
                return null;
            } else {
                pos = self.tail.load(.monotonic);
            }
        }
    }

    fn hasWork(self: *Prefetch) bool {
        const pos = self.tail.load(.seq_cst);
        return self.ring[pos & mask].seq.load(.seq_cst) == pos + 1;
    }

    fn sleep(self: *Prefetch) void {
        const before = self.wake.load(.seq_cst);
        _ = self.idle.fetchAdd(1, .seq_cst);
        defer _ = self.idle.fetchSub(1, .seq_cst);
        if (self.stop.load(.seq_cst) or self.hasWork()) return;
        self.io.futexWaitUncancelable(u32, &self.wake.raw, before);
    }

    fn helper(self: *Prefetch) void {
        const size = @as(usize, 1) << self.page_shift;
        var held: [take]u64 = undefined;
        while (!self.stop.load(.acquire)) {
            var n: usize = 0;
            while (n < take) : (n += 1) held[n] = self.pop() orelse break;
            if (n == 0) {
                self.sleep();
                continue;
            }
            for (held[0..n]) |number| advise(number << self.page_shift, size);
            for (held[0..n]) |number| {
                if (self.stop.load(.monotonic)) return;
                _ = @as(*const volatile u8, @ptrFromInt(number << self.page_shift)).*;
            }
            _ = self.touched.fetchAdd(n, .monotonic);
        }
    }

    fn advise(address: usize, len: usize) void {
        if (builtin.os.tag != .linux) return;
        _ = std.os.linux.madvise(@ptrFromInt(address), len, std.os.linux.MADV.WILLNEED);
    }
};
