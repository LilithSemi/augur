//! Decoding with the multi token prediction head. The head drafts tokens after the one that is
//! already settled, one pass of the main model scores all of them, and the state keeps the drafts
//! that the judge of the answer also chooses. `drafts.zig` says why the answer stays the same.

const std = @import("std");
const loader = @import("nemo_loader.zig");
const gemv = @import("gemv.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const nemo_mtp = @import("nemo_mtp.zig");
const sample = @import("sample.zig");
const drafts = @import("drafts.zig");
const now = @import("profile.zig").now;
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = nemo.Error;

/// Most drafts in one pass.
pub const max_depth = 4;

pub const Stats = struct {
    /// Passes of the main model while decoding.
    passes: usize = 0,
    /// Drafts that went into a pass.
    drafts: usize = 0,
    /// Drafts that the judge agreed with.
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
    /// Lets the times of the passes and the last drafts say how many drafts a pass takes. Otherwise
    /// it takes all that there is room for.
    adaptive: bool = false,
    costs: drafts.Costs = .{},
    trust: drafts.Trust = .{},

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
        self.trust = .{};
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

    /// `prefill` with rows of the batch, which gives the same head cache. It also takes a text that goes
    /// on, and then it first stores the entry of the last position, which waits for the first token. The
    /// batch reads a block of tokens at a time and gives the readout of each to the head.
    pub fn prefillRows(self: *Speculator, state: *nemo.State, model: *const loader.NemoModel, ids: []const u32) Error![]const f32 {
        if (ids.len == 0) return error.Malformed;
        const batch = self.batch;
        var at: usize = 0;
        while (at < ids.len) {
            const before = @intFromBool(state.pos > 0);
            const n = try nemo_batch.readPart(batch, state, model, ids, at);
            var clock = now();
            // An entry waits for the token that follows its position.
            var hiddens: [nemo_batch.max_block + 1][]const f32 = undefined;
            hiddens[0] = self.hidden;
            @memcpy(hiddens[1..][0..n], batch.hidden_in[0..n]);
            try self.head.rememberRows(model, batch, ids[at + 1 - before ..][0 .. n - 1 + before], hiddens[1 - before .. n]);
            @memcpy(self.hidden, batch.hidden[n - 1]);
            batch.lap(.draft, &clock);
            at += n;
        }
        return state.logits;
    }

    /// Feeds `owed`, the token that follows the state, with as many drafts as `ask` has room for. On
    /// return the state holds `owed` and the drafts that the judge accepted, and its logits follow
    /// the last of them.
    pub fn step(self: *Speculator, state: *nemo.State, model: *const loader.NemoModel, owed: u32, ask: *drafts.Ask) Error!void {
        const room = @min(self.depth, ask.room, max_depth);
        const base = self.head.len();
        const t0 = now();
        const f0 = gemv.fallbackCount(&state.exec);
        const prices = if (self.adaptive) self.costs.prices() else null;
        const trust = &self.trust;
        trust.begin(owed);
        var window: [max_depth + 1]u32 = undefined;
        window[0] = owed;
        var hidden: []const f32 = self.hidden;
        while (trust.more(prices, room)) {
            const at = trust.count;
            const logits = try self.head.draft(model, window[at], hidden);
            const token = sample.argmaxWide(logits);
            const certain = if (self.adaptive) drafts.certainty(&state.exec, logits, logits[token]) else 1;
            if (!trust.take(prices, token, certain)) break;
            ask.out[at] = token;
            window[at + 1] = token;
            hidden = self.head.post;
        }
        // Only the first entry comes from the true hidden state of the main model.
        if (trust.made > 0) self.head.truncate(base + 1) else try self.head.remember(model, owed, self.hidden);
        const k = trust.count;
        var clock = t0;
        self.batch.lap(.draft, &clock);
        const t1 = now();

        const batch = self.batch;
        try nemo_batch.forward(batch, state, model, window[0 .. k + 1]);
        const t2 = now();

        ask.settle(k, batch.logits[0..k]);
        const m = ask.accepted;
        nemo_batch.keep(batch, state, m + 1);
        clock = now();
        try self.head.rememberRows(model, batch, ask.out[0..m], batch.hidden_in[0..m]);
        batch.lap(.draft, &clock);
        @memcpy(self.hidden, batch.hidden[m]);
        trust.finish(m);
        const t3 = now();
        self.costs.observe(.{ .rows = k + 1, .drafts = trust.made, .tokens = m + 1, .draft_ns = t1 - t0, .pass_ns = t3 - t1 });
        self.stats.draft_ns += t1 - t0;
        self.stats.verify_ns += t2 - t1;
        self.stats.rest_ns += t3 - t2;
        self.stats.fallbacks += gemv.fallbackCount(&state.exec) - f0;

        self.stats.passes += 1;
        self.stats.drafts += k;
        self.stats.accepted += m;
        self.stats.tokens += 1 + m;
    }
};
