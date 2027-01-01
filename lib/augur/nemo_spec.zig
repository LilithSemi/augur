//! Greedy decoding with the multi token prediction head. The head drafts tokens after the
//! one that is already settled, one pass of the main model checks all of them, and the state
//! keeps the drafts that agree with the main model. The tokens that come out are the ones that
//! decoding one token at a time gives.

const std = @import("std");
const loader = @import("nemo_loader.zig");
const gemv = @import("gemv.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const nemo_mtp = @import("nemo_mtp.zig");
const sample = @import("sample.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = nemo.Error;

/// Most drafts in one pass.
pub const max_depth = 4;

pub const Stats = struct {
    /// Passes of the main model while decoding.
    passes: usize = 0,
    /// Drafts that went into a pass.
    drafts: usize = 0,
    /// Drafts that the main model agreed with.
    accepted: usize = 0,
    /// Tokens that the passes settled, one per pass and one per accepted draft.
    tokens: usize = 0,
    /// Time spent drafting, verifying with the batched pass, and on the rest of a step.
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    rest_ns: u64 = 0,
    /// Projections of batched passes that a device was installed for but that took another path.
    fallbacks: u64 = 0,
};

fn now() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub const Step = struct {
    /// Drafts that the main model agreed with, `drafts[0..accepted]`.
    accepted: usize,
    drafts: [max_depth]u32,
    /// The token the main model gives after the last accepted one.
    next: u32,
};

pub const Speculator = struct {
    gpa: std.mem.Allocator,
    head: nemo_mtp.Head,
    /// The rows of a run of tokens. They are shared when `init` got some, and then they must
    /// outlive the speculator.
    batch: *nemo_batch.Batch,
    owns_batch: bool,
    depth: usize,
    /// The normed readout of the last position fed to the main state.
    hidden: []f32,
    stats: Stats = .{},

    /// `max_ctx` is the longest context the state holds. The head and the pass need a few
    /// positions more than the tokens that are kept. `shared` is a batch to use, or null for
    /// one of its own. It must hold `depth + 1` tokens.
    pub fn init(
        gpa: std.mem.Allocator,
        state: *const nemo.State,
        weights: *const loader.MtpWeights,
        config: NemoConfig,
        depth: usize,
        shared: ?*nemo_batch.Batch,
    ) Error!Speculator {
        if (depth == 0 or depth > max_depth) return error.Malformed;
        if (shared) |batch| if (batch.width < depth + 1) return error.Malformed;
        const max_ctx = state.sparse[0].kv.max_seq;
        var head = try nemo_mtp.Head.alloc(gpa, &state.exec, weights, config, max_ctx);
        errdefer head.free();
        const batch = shared orelse try gpa.create(nemo_batch.Batch);
        errdefer if (shared == null) gpa.destroy(batch);
        if (shared == null) batch.* = try nemo_batch.Batch.alloc(gpa, state, config, depth + 1);
        errdefer if (shared == null) batch.free();
        const hidden = try gpa.alloc(f32, state.dim);
        return .{ .gpa = gpa, .head = head, .batch = batch, .owns_batch = shared == null, .depth = depth, .hidden = hidden };
    }

    pub fn deinit(self: *Speculator) void {
        self.gpa.free(self.hidden);
        if (self.owns_batch) {
            self.batch.free();
            self.gpa.destroy(self.batch);
        }
        self.head.free();
        self.* = undefined;
    }

    /// Selects the integer expert math for the drafting head and the batched pass.
    pub fn useInteger(self: *Speculator, state: *const nemo.State, kernels: *const @import("mxfp4_int.zig").Kernels) std.mem.Allocator.Error!void {
        try self.head.moe.useInteger(self.gpa, kernels);
        if (self.owns_batch) try self.batch.moe.useInteger(self.gpa, state.moe.shape);
    }

    pub fn reset(self: *Speculator) void {
        self.head.reset();
        self.stats = .{};
    }

    /// Feeds the prompt one token at a time and stores a head entry for every position but
    /// the last. Returns the logits that follow the prompt.
    pub fn prefill(self: *Speculator, state: *nemo.State, model: *const loader.NemoModel, ids: []const u32) Error![]const f32 {
        if (ids.len == 0) return error.Malformed;
        for (ids, 0..) |token, i| {
            _ = try nemo.forward(state, model, token);
            if (i + 1 < ids.len) try self.head.remember(model, ids[i + 1], state.normed);
        }
        @memcpy(self.hidden, state.normed);
        return state.logits;
    }

    /// `prefill` with rows of the batch, which gives the same head cache. It reads a group of
    /// tokens at a time and stores the head entries of the group from the readout rows.
    pub fn prefillRows(self: *Speculator, state: *nemo.State, model: *const loader.NemoModel, ids: []const u32) Error![]const f32 {
        if (ids.len == 0) return error.Malformed;
        const batch = self.batch;
        const most = @min(batch.width, nemo_batch.max_chats);
        const states: [nemo_batch.max_chats]*nemo.State = @splat(state);
        var at: usize = 0;
        while (at < ids.len) {
            const n = @min(most, ids.len - at);
            const last = at + n == ids.len;
            var wanted: [nemo_batch.max_chats]bool = @splat(false);
            wanted[n - 1] = last;
            try nemo_batch.forwardRows(batch, states[0..n], model, ids[at..][0..n], wanted[0..n]);
            // The entry of a position waits for the token that follows it.
            const held = if (last) n - 1 else n;
            try self.head.rememberRows(model, batch, ids[at + 1 ..][0..held], batch.hidden_in[0..held]);
            if (last) @memcpy(self.hidden, batch.hidden[n - 1]);
            at += n;
        }
        return state.logits;
    }

    /// Takes `owed`, the token that the logits of `state` gave, and feeds it with up to
    /// `max_drafts` drafts. On return `state` holds `owed` and the accepted drafts, and its
    /// logits follow the last of them, which is the logits that give `next`.
    pub fn step(self: *Speculator, state: *nemo.State, model: *const loader.NemoModel, owed: u32, max_drafts: usize) Error!Step {
        var out: Step = .{ .accepted = 0, .drafts = undefined, .next = 0 };
        const k = @min(@min(self.depth, max_drafts), max_depth);
        if (k == 0) {
            try self.head.remember(model, owed, self.hidden);
            try nemo_batch.forward(self.batch, state, model, &.{owed});
            nemo_batch.keep(self.batch, state, 1);
            @memcpy(self.hidden, self.batch.hidden[0]);
            out.next = sample.argmaxWide(state.logits);
            self.stats.passes += 1;
            self.stats.tokens += 1;
            return out;
        }

        const base = self.head.len();
        const t0 = now();
        const f0 = gemv.fallbackCount(&state.exec);
        var token = owed;
        var hidden: []const f32 = self.hidden;
        for (out.drafts[0..k]) |*d| {
            d.* = sample.argmaxWide(try self.head.draft(model, token, hidden));
            token = d.*;
            hidden = self.head.post;
        }
        // Only the first entry comes from the true hidden state of the main model.
        self.head.truncate(base + 1);
        const t1 = now();

        var window: [max_depth + 1]u32 = undefined;
        window[0] = owed;
        @memcpy(window[1 .. k + 1], out.drafts[0..k]);
        const batch = self.batch;
        try nemo_batch.forward(batch, state, model, window[0 .. k + 1]);
        const t2 = now();

        var m: usize = 0;
        while (m < k and sample.argmaxWide(batch.logits[m]) == out.drafts[m]) m += 1;
        out.accepted = m;
        out.next = sample.argmaxWide(batch.logits[m]);
        nemo_batch.keep(batch, state, m + 1);
        try self.head.rememberRows(model, batch, out.drafts[0..m], batch.hidden_in[0..m]);
        @memcpy(self.hidden, batch.hidden[m]);
        const t3 = now();
        self.stats.draft_ns += t1 - t0;
        self.stats.verify_ns += t2 - t1;
        self.stats.rest_ns += t3 - t2;
        self.stats.fallbacks += gemv.fallbackCount(&state.exec) - f0;

        self.stats.passes += 1;
        self.stats.drafts += k;
        self.stats.accepted += m;
        self.stats.tokens += 1 + m;
        return out;
    }
};
