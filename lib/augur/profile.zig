//! Per phase timing of the forward pass.
//!
//! The timers live in the production path rather than in a copy of it, so what is measured is
//! what runs. They cost one branch when no profile is given.
//!
//! A phase reading much less than its share of the active weights says the time is going
//! somewhere other than the matrices, which is the thing worth knowing before any kernel is
//! rewritten.

const std = @import("std");

pub const Phase = enum {
    embed,
    hc_pre,
    attn_norm,
    kda,
    mla,
    /// The attention of a dense model, with its products nested as `attn_gemv`.
    attention,
    attn_gemv,
    hc_post,
    ffn,
    /// Inside `ffn`, so these do not add to the total: the three matrices of an expert, the
    /// routing, and everything else the mixture does between them.
    ffn_gemv,
    expert_gate_up,
    expert_down,
    /// Nested in whichever routed stage ran alongside the shared expert.
    expert_shared,
    expert_tail,
    ffn_route,
    ffn_mix,
    /// Inside `kda`: its eight projections, the recurrent rule, its output projection.
    kda_gemv,
    kda_rule,
    head,

    pub fn label(self: Phase) []const u8 {
        return switch (self) {
            .embed => "embed",
            .hc_pre => "hc pre",
            .attn_norm => "attn norm",
            .kda => "kda",
            .mla => "mla",
            .attention => "attention",
            .attn_gemv => "  of it, gemv",
            .hc_post => "hc post",
            .ffn => "ffn",
            .ffn_gemv => "  of it, gemv",
            .expert_gate_up => "    gate/up",
            .expert_down => "    down",
            .expert_shared => "    shared",
            .expert_tail => "    tail",
            .ffn_route => "  of it, route",
            .ffn_mix => "  of it, mix",
            .kda_gemv => "  of it, gemv",
            .kda_rule => "  of it, rule",
            .head => "head",
        };
    }
};

const count = @typeInfo(Phase).@"enum".field_names.len;

/// The totals of one stretch of work, taken away so the next is measured on its own.
pub const Span = struct {
    totals: [count]u64,
    calls: [count]u64,

    pub fn total(self: Span, phase: Phase) u64 {
        return self.totals[@backingInt(phase)];
    }

    pub fn calls_of(self: Span, phase: Phase) u64 {
        return self.calls[@backingInt(phase)];
    }

    pub fn sum(self: Span) u64 {
        var out: u64 = 0;
        inline for (.{ Phase.embed, Phase.hc_pre, Phase.attn_norm, Phase.kda, Phase.mla, Phase.attention, Phase.hc_post, Phase.ffn, Phase.head }) |phase| out += self.total(phase);
        return out;
    }
};

/// The phase timers. The caller owns one and points a `Context` at it. Only the thread that
/// submits the work adds to it.
pub const Profile = struct {
    totals: [count]u64 = @splat(0),
    calls: [count]u64 = @splat(0),

    pub fn add(self: *Profile, phase: Phase, from: u64) void {
        const i = @backingInt(phase);
        self.totals[i] += now() - from;
        self.calls[i] += 1;
    }

    pub fn total(self: *const Profile, phase: Phase) u64 {
        return self.totals[@backingInt(phase)];
    }

    /// Everything timed so far, zeroing the counters.
    ///
    /// Prefill and decode have different shapes, so one report covering both hides them both: a
    /// prefill carries many positions per pass over the weights and a decode step carries one.
    pub fn take(self: *Profile) Span {
        const out: Span = .{ .totals = self.totals, .calls = self.calls };
        self.* = .{};
        return out;
    }
};

/// The monotonic clock, read directly. `std.Io` is not reachable from inside the forward
/// pass, which takes no io parameter, and a phase timer has to be cheap enough to leave in.
pub fn now() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

test "a phase is not timed without a profile" {
    const Context = @import("Context.zig").Context;
    const off: Context = .{};
    try std.testing.expectEqual(@as(u64, 0), off.mark());
    off.add(.kda, off.mark());
    try std.testing.expectEqual(@as(u64, 0), off.spent(.kda));

    var mine: Profile = .{};
    var other: Profile = .{};
    const on: Context = .{ .profile = &mine };
    on.add(.kda, on.mark());
    try std.testing.expectEqual(@as(u64, 1), mine.take().calls_of(.kda));
    try std.testing.expectEqual(@as(u64, 0), other.take().calls_of(.kda));
}

test "every phase has a label" {
    inline for (@typeInfo(Phase).@"enum".field_values) |field_value| {
        const phase: Phase = @fromBackingInt(@intCast(field_value));
        try std.testing.expect(phase.label().len > 0);
    }
}

test "the monotonic clock moves forward" {
    const first = now();
    const second = now();
    try std.testing.expect(second >= first);
}

test "taking a span hands over the totals and clears them" {
    var p: Profile = .{};

    p.add(.ffn, now() - 5_000_000);
    p.add(.ffn_gemv, now() - 1000);
    p.add(.expert_shared, now() - 500);
    p.add(.expert_tail, now() - 300);
    const first = p.take();
    try std.testing.expect(first.total(.ffn) >= 5_000_000);
    try std.testing.expectEqual(@as(u64, 1), first.calls_of(.ffn));
    try std.testing.expectEqual(@as(u64, 1), first.calls_of(.expert_shared));
    try std.testing.expectEqual(@as(u64, 1), first.calls_of(.expert_tail));
    try std.testing.expectEqual(first.total(.ffn), first.sum());

    // The next stretch starts from nothing.
    const second = p.take();
    try std.testing.expectEqual(@as(u64, 0), second.sum());
    try std.testing.expectEqual(@as(u64, 0), second.calls_of(.ffn));
}

/// One paired verification layer, accumulated on the submitting thread.
/// GPU timings include submission and completion. Downloads include host staging.
pub const LayerTiming = struct {
    pairs: usize = 0,
    paired_experts: usize = 0,
    project: u64 = 0,
    finish_split: u64 = 0,
    select: u64 = 0,
    post_batch: u64 = 0,
    regions: @import("pool.zig").RegionTrace = .{},
    reuse: RouteReuse = .{},
    pre: u64 = 0,
    ffn: u64 = 0,
    post: u64 = 0,
    attention: u64 = 0,
    recurrent: u64 = 0,
    transition: u64 = 0,
    route: u64 = 0,
    gate: u64 = 0,
    down: u64 = 0,
    shared: u64 = 0,
    gpu: DeviceTime = .{},

    pub const DeviceTime = struct {
        // Keep launch order within each layer. Count the packed matrix
        // once even when a single launch verifies both positions.
        pub const Projection = struct {
            format: enum { q8, q6, nvfp4, mixed } = .mixed,
            rows: usize = 0,
            cols: usize = 0,
            calls: usize = 0,
            bytes: u64 = 0,
            elapsed_ns: u64 = 0,
        };
        projections: [8]Projection = @splat(.{}),
        next: usize = 0,
        launches: usize = 0,
        submit_ns: u64 = 0,
        download_ns: u64 = 0,
        sync_ns: u64 = 0,

        pub fn record(self: *DeviceTime, format: @FieldType(Projection, "format"), rows: usize, cols: usize, bytes: usize, ns: u64) void {
            if (self.next >= self.projections.len) return;
            const p = &self.projections[self.next];
            self.next += 1;
            if (p.calls == 0) {
                p.format = format;
                p.rows = rows;
                p.cols = cols;
            } else if (p.format != format or p.rows != rows or p.cols != cols) {
                p.format = .mixed;
                p.rows = 0;
                p.cols = 0;
            }
            p.calls += 1;
            p.bytes += bytes;
            p.elapsed_ns += ns;
        }
    };
};

test "paired projection timing accumulates each launch slot independently" {
    var gpu: LayerTiming.DeviceTime = .{};
    for (0..3) |_| {
        gpu.next = 0;
        gpu.record(.q8, 128, 32, 4608, 100);
        gpu.record(.q6, 32, 256, 10240, 120);
    }
    try std.testing.expectEqual(3, gpu.projections[0].calls);
    try std.testing.expectEqual(13824, gpu.projections[0].bytes);
    try std.testing.expectEqual(360, gpu.projections[1].elapsed_ns);
    try std.testing.expectEqual(.q6, gpu.projections[1].format);
    gpu.next = 0;
    gpu.record(.nvfp4, 128, 32, 2304, 90);
    try std.testing.expectEqual(.mixed, gpu.projections[0].format);
    try std.testing.expectEqual(0, gpu.projections[0].rows);
    gpu.next = gpu.projections.len;
    gpu.record(.q8, 128, 32, 4608, 100);
    try std.testing.expectEqual(gpu.projections.len, gpu.next);
}

/// Keep only committed adjacent decode positions. A rejected draft must
/// never become the predecessor of the next confirmed token.
pub const RouteReuse = struct {
    previous: [8]u32 = undefined,
    len: usize = 0,
    current: [16]u32 = undefined,
    k: usize = 0,
    hits: u64 = 0,
    selections: u64 = 0,
    transitions: u64 = 0,

    pub fn stage(self: *RouteReuse, choices: []const @import("ops.zig").Choice) void {
        self.k = choices.len / 2;
        for (choices, 0..) |choice, i| self.current[i] = choice.id;
    }

    pub fn commit(self: *RouteReuse, accepted: bool) void {
        const k = self.k;
        if (k == 0) {
            self.len = 0;
            return;
        }
        for (0..if (accepted) @as(usize, 2) else 1) |p| {
            const ids = self.current[p * k ..][0..k];
            if (self.len != 0) {
                self.transitions += 1;
                self.selections += k;
                for (ids) |id| self.hits += @intFromBool(std.mem.indexOfScalar(u32, self.previous[0..self.len], id) != null);
            }
            @memcpy(self.previous[0..k], ids);
            self.len = k;
        }
        self.k = 0;
    }
};

test "route reuse excludes rejected drafts and breaks across skips" {
    var r = RouteReuse{};
    r.current[0..4].* = .{ 1, 2, 3, 4 };
    r.k = 2;
    r.commit(false);
    r.current[0..4].* = .{ 1, 5, 1, 5 };
    r.k = 2;
    r.commit(true);
    try std.testing.expectEqual(3, r.hits);
    try std.testing.expectEqual(4, r.selections);
    r.commit(false);
    r.k = 2;
    r.commit(false);
    try std.testing.expectEqual(2, r.transitions);
}
