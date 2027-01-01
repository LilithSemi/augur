//! Verify a draft and the confirmed token together. Only the target sampler
//! consumes randomness, so rejecting a draft preserves the sampling stream.

const std = @import("std");
const hybrid = @import("hybrid.zig");
const mtp = @import("mtp.zig");
const sample = @import("sample.zig");
const gemv_mod = @import("gemv.zig");
const augur_weights = @import("augur-weights");

const Tensor = augur_weights.Tensor;

pub const Error = hybrid.Error;

/// What a step produced. `tokens` is one or two: the token the stack owed, and the drafted one
/// when the stack agreed with it.
pub const Step = struct {
    tokens: [2]u32,
    count: usize,
    accepted: bool,
};

pub const Speculator = struct {
    gpa: std.mem.Allocator,
    head: mtp.State,
    snapshot: hybrid.Snapshot,
    chunk: hybrid.Chunk,
    logits: []f32,
    verify: []f32,
    head_scratch: []f32,
    min_margin: f32,
    adaptive: bool,
    policy: Policy,
    skipped: usize,
    single_ns: u64,
    offered: usize,
    accepted: usize,
    draft_ns: u64,
    verify_ns: u64,
    head_ns: u64,
    // Subset of head_ns, kept separate for the paired decode breakdown.
    sample_ns: u64,
    single_sample_ns: u64,
    restore_ns: u64,

    pub fn init(
        gpa: std.mem.Allocator,
        state: *const hybrid.State,
        shape: hybrid.Shape,
        weights: hybrid.Weights,
        head_weights: mtp.Weights,
        capacity: u32,
    ) Error!Speculator {
        var self: Speculator = std.mem.zeroInit(Speculator, .{ .gpa = gpa, .snapshot = .{ .allocator = gpa } });
        errdefer self.deinit();

        self.head = try mtp.State.alloc(gpa, &state.exec, head_weights.shape, head_weights, capacity);
        self.head.reset();
        self.head.mlp_scratch.dense.options = state.options;
        self.snapshot = try hybrid.Snapshot.alloc(gpa, state);
        self.chunk = try hybrid.Chunk.alloc(gpa, &state.exec, shape, weights, 2);
        self.chunk.fuse_regions = gemv_mod.deviceProjections(&state.exec);
        self.logits = try gpa.alloc(f32, shape.vocab);
        self.verify = try gpa.alloc(f32, shape.vocab);
        self.head_scratch = try gpa.alloc(f32, gemv_mod.scratchLen(&state.exec, shape.hidden));
        return self;
    }

    pub fn deinit(self: *Speculator) void {
        if (self.head_scratch.len > 0) self.gpa.free(self.head_scratch);
        if (self.verify.len > 0) self.gpa.free(self.verify);
        if (self.logits.len > 0) self.gpa.free(self.logits);
        if (self.chunk.width > 0) self.chunk.free(self.gpa);
        if (self.snapshot.mla_len.len > 0) self.snapshot.free(self.gpa);
        if (self.head.joined.len > 0) self.head.free(self.gpa);
        self.* = undefined;
    }

    /// Seed the cost model with hardware timings only. Confidence and
    /// acceptance statistics start fresh for each real generation.
    pub fn calibrate(self: *Speculator, costs: Calibration) void {
        self.policy.target_ns = .{ @floatFromInt(costs.single_ns), @floatFromInt(costs.pair_ns) };
        self.policy.round_ns = @floatFromInt(costs.single_ns + costs.draft_ns);
        self.policy.yield_per_round = 1;
    }

    /// The share of drafts the stack agreed with.
    pub fn rate(self: *const Speculator) f64 {
        if (self.offered == 0) return 0.0;
        return @as(f64, @floatFromInt(self.accepted)) / @as(f64, @floatFromInt(self.offered));
    }

    /// Takes `owed`, the token the stack has already settled but not yet fed, and returns the
    /// tokens that follow it.
    ///
    /// On entry the state must be positioned just before `owed`, which is where the previous
    /// step left it. On return it is positioned after the last token of the step and
    /// `state.logits` predicts the one after that.
    pub fn step(
        self: *Speculator,
        state: *hybrid.State,
        owed: u32,
        shape: hybrid.Shape,
        weights: hybrid.Weights,
        head_weights: mtp.Weights,
        sampler: *sample.Sampler,
    ) Error!Step {
        // The head reads the residual of the position that settled `owed`, which the stack
        // has just left in place.
        const started = now();
        var at = started;
        try mtp.draft(
            self.logits,
            &self.head,
            state.pre_norm,
            owed,
            head_weights.shape,
            head_weights,
            weights.embed,
            weights.lm_head,
            self.head_scratch,
        );
        const guess = sample.argmax(self.logits);
        const bucket = if (self.adaptive) confidenceBucket(self.logits, guess) else 0;
        const verify = meetsMargin(self.logits, guess, self.min_margin) and
            (!self.adaptive or self.policy.choosePair(bucket));
        self.draft_ns += now() - at;
        if (!verify) {
            // The draft head has advanced once. Advance the target only on the
            // confirmed token, with exactly the same draw as ordinary decode.
            at = now();
            try hybrid.forward(state, owed, shape, weights);
            const pick_start = if (self.chunk.layer_timings != null) now() else 0;
            const next = sampler.pick(state.logits);
            const end = now();
            if (self.chunk.layer_timings != null) self.single_sample_ns += end - pick_start;
            self.single_ns += end - at;
            if (self.adaptive) self.policy.observe(bucket, false, guess == next, end - at, end - started);
            if (self.chunk.layer_timings) |layers| for (layers) |*t| t.reuse.commit(false);
            self.skipped += 1;
            return .{ .tokens = .{ owed, next }, .count = 1, .accepted = false };
        }

        // Verified together, which is where the saving comes from: one pass over the weights
        // serves both positions.
        at = now();
        const pair = [_]u32{ owed, guess };
        const target_start = at;
        try hybrid.verifyPair(state, &self.chunk, pair, shape, weights, &self.snapshot);
        self.verify_ns += now() - at;

        // Both positions in one pass over the language head: they read the same weight, and
        // it is a twentieth of what a token reads.
        at = now();
        try hybrid.chunkLogitsPair(self.verify, state.logits, state, &self.chunk, shape, weights);
        const sample_at = if (self.chunk.layer_timings != null) now() else 0;
        const settled = sampler.pick(self.verify);
        const head_end = now();
        self.head_ns += head_end - at;
        if (self.chunk.layer_timings != null) self.sample_ns += head_end - sample_at;

        if (self.chunk.layer_timings) |layers| for (layers) |*t| t.reuse.commit(settled == guess);
        self.offered += 1;
        if (settled == guess) {
            // The accepted second token was never passed through draft().
            // Its input is the first target residual, kept by chunkLogitsPair.
            at = now();
            try mtp.remember(&self.head, self.chunk.h_ffn[0], guess, head_weights, weights.embed);
            self.draft_ns += now() - at;
            self.accepted += 1;
            if (self.adaptive) {
                const end = now();
                self.policy.observe(bucket, true, true, end - target_start, end - started);
            }
            return .{ .tokens = .{ owed, guess }, .count = 2, .accepted = true };
        }

        // The draft was wrong, so the position it occupied has to be given up.
        at = now();
        self.snapshot.takeConfirmed(state);
        @memcpy(state.pre_norm, self.chunk.h_ffn[0]);
        @memcpy(state.x, self.chunk.attn_h[0]);
        @memcpy(state.logits, self.verify);
        const end = now();
        self.restore_ns += end - at;
        if (self.adaptive) self.policy.observe(bucket, true, false, end - target_start, end - started);
        return .{ .tokens = .{ owed, settled }, .count = 1, .accepted = false };
    }
};

fn now() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

fn meetsMargin(logits: []const f32, guess: u32, margin: f32) bool {
    if (margin == 0) return true;
    const cutoff = logits[guess] - margin;
    for (logits, 0..) |score, i| {
        if (i != guess and score > cutoff) return false;
    }
    return true;
}

test "draft margin handles ties, runner-up on either side and exact cutoff" {
    try std.testing.expect(meetsMargin(&.{ 3, 3 }, 0, 0));
    try std.testing.expect(!meetsMargin(&.{ 3, 3 }, 0, 1));
    try std.testing.expect(!meetsMargin(&.{ 1, 2, -1 }, 1, 2));
    try std.testing.expect(!meetsMargin(&.{ -1, 2, 1 }, 1, 2));
    try std.testing.expect(meetsMargin(&.{ -3, -1, -4 }, 1, 2));
}

// One-draft form of HybridSpec's throughput objective (arXiv:2611.04055,
// eq. 5). The extra token is worth verifying when its expected yield
// exceeds what we could otherwise generate in the incremental target time.
// Calibrate raw logit gaps against the actual sampler, including single steps.
pub const Calibration = struct {
    single_ns: u64,
    pair_ns: u64,
    draft_ns: u64,
};

const Policy = struct {
    trials: [4]u32 = @splat(0),
    matches: [4]u32 = @splat(0),
    target_ns: [2]f64 = @splat(0),
    round_ns: f64 = 0,
    yield_per_round: f64 = 0,

    fn choosePair(self: *const Policy, bucket: usize) bool {
        // Weak priors for cold starts. A single round contributes one observation.
        const prior = [_]f64{ 0.35, 0.50, 0.85, 0.95 };
        const probability = (prior[bucket] * 4 + @as(f64, @floatFromInt(self.matches[bucket]))) /
            (4 + @as(f64, @floatFromInt(self.trials[bucket])));
        if (self.target_ns[0] == 0 or self.target_ns[1] == 0 or self.round_ns == 0) return bucket >= 2;
        const extra = self.target_ns[1] - self.target_ns[0];
        return probability * self.round_ns > extra * self.yield_per_round;
    }

    fn observe(self: *Policy, bucket: usize, paired: bool, matched: bool, target: u64, elapsed: u64) void {
        self.trials[bucket] += 1;
        self.matches[bucket] += @intFromBool(matched);
        const i = @intFromBool(paired);
        self.target_ns[i] = smooth(self.target_ns[i], @floatFromInt(target));
        self.round_ns = smooth(self.round_ns, @floatFromInt(elapsed));
        const emitted: f64 = if (paired and matched) 2 else 1;
        self.yield_per_round = if (self.yield_per_round == 0) emitted else self.yield_per_round + (emitted - self.yield_per_round) / 8;
    }

    fn smooth(old: f64, value: f64) f64 {
        if (old == 0) return value;
        // Bound the impact of page faults and scheduler stalls.
        return old + (std.math.clamp(value, old / 2, old * 2) - old) / 8;
    }
};

fn confidenceBucket(logits: []const f32, guess: u32) usize {
    var runner: f32 = -std.math.inf(f32);
    for (logits, 0..) |score, i| {
        if (i != guess) runner = @max(runner, score);
    }
    const gap = logits[guess] - runner;
    return if (gap < 1) 0 else if (gap < 2) 1 else if (gap < 4) 2 else 3;
}

test "adaptive verification uses incremental cost and learns from single steps" {
    var policy = Policy{};
    try std.testing.expectEqual(@as(usize, 0), confidenceBucket(&.{ 2, 2 }, 0));
    try std.testing.expectEqual(@as(usize, 2), confidenceBucket(&.{ -1, 1, -3 }, 1));
    try std.testing.expect(!policy.choosePair(1));
    try std.testing.expect(policy.choosePair(2));
    policy.observe(0, false, false, 100, 110);
    policy.observe(3, true, true, 180, 190);
    try std.testing.expect(!policy.choosePair(1));
    try std.testing.expect(policy.choosePair(3));
    for (0..16) |_| policy.observe(1, false, true, 100, 110);
    try std.testing.expect(policy.choosePair(1));
    for (0..32) |_| policy.observe(3, true, true, 320, 330);
    try std.testing.expect(!policy.choosePair(3));
}

/// The residual at prompt position i predicts token i+1. Save that
/// shifted history before the target reuses its residual buffers.
pub fn prefill(draft_state: *mtp.State, state: *hybrid.State, tokens: []const u32, shape: hybrid.Shape, weights: hybrid.Weights, head: mtp.Weights, batch: ?*hybrid.Chunk) Error!void {
    if (tokens.len == 0) return error.Malformed;
    draft_state.reset();
    var i: usize = 0;
    while (i + 1 < tokens.len) {
        if (batch) |chunk| {
            if (chunk.width == 0) return error.Malformed;
            const end = @min(i + chunk.width, tokens.len - 1);
            try hybrid.advanceChunk(state, chunk, tokens[i..end], shape, weights);
            for (chunk.residual[0 .. end - i], tokens[i + 1 .. end + 1]) |streams, token| {
                @import("mhc.zig").contract(state.pre_norm, streams, shape.streams);
                try mtp.remember(draft_state, state.pre_norm, token, head, weights.embed);
            }
            i = end;
        } else {
            try hybrid.advance(state, tokens[i], shape, weights);
            try mtp.remember(draft_state, state.pre_norm, tokens[i + 1], head, weights.embed);
            i += 1;
        }
    }
    try hybrid.forward(state, tokens[i], shape, weights);
}
