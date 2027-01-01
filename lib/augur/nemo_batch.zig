//! A pass over several tokens in order through all sublayers. Every dense matrix is read once
//! for the whole run. Each token gets the values that `nemo.forward` gives it. `keep` then
//! makes the state the one after any prefix of the run, so a speculative run can be cut short.

const std = @import("std");
const Context = @import("Context.zig").Context;
const gdp = @import("gdp.zig");
const gemv = @import("gemv.zig");
const latent_moe = @import("latent_moe.zig");
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const packed_rows = @import("rows.zig");
const profile = @import("profile.zig");
const sparse_mqa = @import("sparse_mqa.zig");
const tensix = @import("tensix.zig");
const wide_residual = @import("wide_residual.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = nemo.Error;

const streams = wide_residual.stream_count;

/// The parts that `Batch.spent` times. `draft` is the drafting head, or only its cache in a pass
/// that reads.
pub const Part = enum { glue, gdp, sparse, moe, dense, head, draft };

/// What the passes of one kind did so far.
pub const Tally = struct {
    passes: u64 = 0,
    rows: u64 = 0,
    ns: u64 = 0,
    times: Times = .{},

    /// The timers of a batch and of its cards at one moment, or what they gained.
    const Times = struct {
        parts: [@typeInfo(Part).@"enum".field_names.len]u64 = @splat(0),
        stages: [@typeInfo(latent_moe.Stage).@"enum".field_names.len]u64 = @splat(0),
        recurrence: u64 = 0,
        attention: u64 = 0,
        rounds: u64 = 0,
        wait: u64 = 0,
        expert_wait: u64 = 0,

        fn of(batch: *const Batch, exec: *const Context) Times {
            const cards: tensix.Stats = if (exec.tensix) |card| card.engine.stats(.first) else .{};
            return .{
                .parts = batch.spent,
                .stages = batch.moe.spent,
                .recurrence = batch.gdp.mix_ns,
                .attention = batch.sparse.attend_ns,
                .rounds = cards.rounds,
                .wait = cards.wait_ns,
                .expert_wait = cards.expert_wait_ns,
            };
        }

        fn add(self: *Times, now: Times, before: Times) void {
            inline for (.{ "parts", "stages" }) |name| {
                for (&@field(self, name), @field(now, name), @field(before, name)) |*to, a, b| to.* += a - b;
            }
            inline for (.{ "recurrence", "attention", "rounds", "wait", "expert_wait" }) |name| @field(self, name) += @field(now, name) - @field(before, name);
        }
    };

    fn add(self: *Tally, rows: usize, ns: u64, now: Times, before: Times) void {
        self.passes += 1;
        self.rows += rows;
        self.ns += ns;
        self.times.add(now, before);
    }

    /// One line with the time of each part for each pass.
    pub fn print(self: *const Tally, w: *std.Io.Writer, name: []const u8) std.Io.Writer.Error!void {
        if (self.passes == 0) return;
        const t = &self.times;
        const n: f64 = @floatFromInt(self.passes);
        try w.print("{s}: {d} passes with {d:.1} rows, {d:.2} ms each:", .{ name, self.passes, @as(f64, @floatFromInt(self.rows)) / n, self.ms(self.ns) });
        for (std.enums.values(Part), t.parts) |part, ns| if (part != .draft) {
            try w.print(" {t} {d:.2}", .{ part, self.ms(ns) });
            switch (part) {
                .gdp => try w.print(" (recurrence {d:.2})", .{self.ms(t.recurrence)}),
                .sparse => try w.print(" (attention {d:.2})", .{self.ms(t.attention)}),
                .moe => {
                    for (std.enums.values(latent_moe.Stage), t.stages, 0..) |stage, own, i| try w.print("{s}{t} {d:.2}", .{ if (i == 0) " (" else ", ", stage, self.ms(own) });
                    try w.writeAll(")");
                },
                else => {},
            }
        };
        try w.print(", cards {d:.0} rounds, wait {d:.2}, for experts {d:.2}\n", .{ @as(f64, @floatFromInt(t.rounds)) / n, self.ms(t.wait), self.ms(t.expert_wait) });
    }

    fn ms(self: *const Tally, ns: u64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1e6 / @as(f64, @floatFromInt(self.passes));
    }
};

/// Most chats in one `forwardChats`, and most tokens in one `forward`.
pub const max_chats = 32;
/// Most rows in one pass.
pub const max_block = gdp.max_block;

pub const Batch = struct {
    gpa: std.mem.Allocator,
    /// Most tokens in one run.
    width: usize,
    /// Tokens and first position of the last run.
    n: usize = 0,
    start: usize = 0,
    resid: [][]f32,
    normed: [][]f32,
    mixed: [][]f32,
    update: [][]f32,
    /// The normed output of the readout, which is what the output head reads.
    hidden: [][]f32,
    /// The logits that follow each token of the last run of `forward`.
    logits: [][]f32,
    normed_in: [][]const f32,
    hidden_in: [][]const f32,
    scratch: gemv.BatchScratch,
    gdp: gdp.Batch,
    sparse: sparse_mqa.Batch,
    moe: latent_moe.Batch,
    spare: []gdp.Spare,
    /// `keep` exchanges matrices of the spares with those of a state, so they come from the allocator of
    /// the states.
    spare_gpa: std.mem.Allocator,
    spent: [@typeInfo(Part).@"enum".field_names.len]u64 = @splat(0),
    /// The passes that read a text, and those that write.
    reading: Tally = .{},
    writing: Tally = .{},

    /// The states of the passes must come from the allocator of `state`.
    pub fn alloc(gpa: std.mem.Allocator, state: *const nemo.State, config: NemoConfig, width: usize) Error!Batch {
        if (width == 0 or width > max_block) return error.Malformed;
        // Only a run of a few tokens gives scores for each of them and can be cut short.
        const few = @min(width, max_chats);
        const dim = state.dim;
        const shape = latent_moe.Shape.fromConfig(config);
        const dims = sparse_mqa.Dims.fromConfig(config);
        const gdp_shape = try gdp.Shape.fromConfig(config);
        const widest = @max(@max(2 * shape.dim, shape.shared_hidden), @max(shape.dense_hidden, @as(usize, dims.heads) * dims.head_dim));

        var self: Batch = undefined;
        self.gpa = gpa;
        self.width = width;
        self.n = 0;
        self.start = 0;
        self.spent = @splat(0);
        self.reading = .{};
        self.writing = .{};

        self.resid = try packed_rows.alloc(f32, gpa, width, streams * dim);
        errdefer packed_rows.free(f32, gpa, self.resid);
        self.normed = try packed_rows.alloc(f32, gpa, width, dim);
        errdefer packed_rows.free(f32, gpa, self.normed);
        self.mixed = try packed_rows.alloc(f32, gpa, width, dim);
        errdefer packed_rows.free(f32, gpa, self.mixed);
        self.update = try packed_rows.alloc(f32, gpa, width, dim);
        errdefer packed_rows.free(f32, gpa, self.update);
        self.hidden = try packed_rows.alloc(f32, gpa, width, dim);
        errdefer packed_rows.free(f32, gpa, self.hidden);
        self.logits = try packed_rows.alloc(f32, gpa, few, state.vocab);
        errdefer packed_rows.free(f32, gpa, self.logits);
        self.normed_in = try gpa.alloc([]const f32, width);
        errdefer gpa.free(self.normed_in);
        self.hidden_in = try gpa.alloc([]const f32, width);
        errdefer gpa.free(self.hidden_in);
        for (0..width) |t| {
            self.normed_in[t] = self.normed[t];
            self.hidden_in[t] = self.hidden[t];
        }
        self.scratch = try gemv.BatchScratch.alloc(gpa, &state.exec, few, widest);
        errdefer self.scratch.free(gpa);
        self.gdp = try gdp.Batch.alloc(gpa, &state.exec, gdp_shape, width);
        errdefer self.gdp.free(gpa);
        self.sparse = try sparse_mqa.Batch.alloc(gpa, dims, width);
        errdefer self.sparse.free(gpa);
        if (state.sparse.len > 0) try self.sparse.reserve(dims, state.sparse[0].kv.max_seq, state.exec.workers());
        self.moe = try latent_moe.Batch.alloc(gpa, shape, width);
        errdefer self.moe.free(gpa);
        self.spare = try gpa.alloc(gdp.Spare, state.gdp.len);
        errdefer gpa.free(self.spare);
        var spare_done: usize = 0;
        self.spare_gpa = state.allocator;
        errdefer for (self.spare[0..spare_done]) |s| s.free(self.spare_gpa);
        while (spare_done < self.spare.len) : (spare_done += 1) {
            self.spare[spare_done] = try gdp.Spare.alloc(self.spare_gpa, gdp_shape, few);
        }
        return self;
    }

    pub fn free(self: *Batch) void {
        const gpa = self.gpa;
        for (self.spare) |s| s.free(self.spare_gpa);
        gpa.free(self.spare);
        self.moe.free(gpa);
        self.sparse.free(gpa);
        self.gdp.free(gpa);
        self.scratch.free(gpa);
        gpa.free(self.hidden_in);
        gpa.free(self.normed_in);
        inline for (.{ "logits", "hidden", "update", "mixed", "normed", "resid" }) |name| packed_rows.free(f32, gpa, @field(self, name));
        self.* = undefined;
    }

    pub fn lap(self: *Batch, part: Part, at: *u64) void {
        const now = profile.now();
        self.spent[@backingInt(part)] += now - at.*;
        at.* = now;
    }
};

/// The residual streams between two sublayers: the write of the last one and the read of the next.
const Glue = struct {
    batch: *Batch,
    n: usize,
    eps: f32,
    outs: []const []f32,
    last: ?Last = null,
    next: Read = undefined,

    const Read = struct { mix: [streams]f32, norm: []const f32 };
    /// With `shortcut` the mixture that follows gets its input from the streams before the write.
    const Last = struct { connection: loader.Connection, update: []const []f32, shortcut: ?Read };

    fn go(self: *Glue, exec: *const Context) void {
        exec.run(self.n, self.n, self, range);
    }

    fn range(ctx: *anyopaque, first: usize, end: usize, _: usize) void {
        const self: *Glue = @ptrCast(@alignCast(ctx));
        for (first..end) |t| {
            const resid = self.batch.resid[t];
            if (self.last) |l| {
                if (l.shortcut) |s| wide_residual.read(self.batch.moe.shortcut[t], resid, &s.mix, s.norm, self.eps);
                wide_residual.write(resid, l.update[t], &l.connection.write, &l.connection.retention, wide_residual.max_forget);
            }
            wide_residual.read(self.outs[t], resid, &self.next.mix, self.next.norm, self.eps);
        }
    }
};

/// Feeds `tokens` from the position `state.pos` on. The state holds all of them afterwards,
/// and `keep` takes back the ones that are not wanted. `batch.logits[t]` follows token `t` and
/// `batch.hidden[t]` is the readout of the position of token `t`.
pub fn forward(batch: *Batch, state: *nemo.State, model: *const loader.NemoModel, tokens: []const u32) Error!void {
    const n = tokens.len;
    if (n == 0 or n > batch.logits.len) return error.Malformed;
    batch.n = n;
    batch.start = state.pos;
    const states: [max_chats]*nemo.State = @splat(state);
    return timed(batch, &batch.writing, states[0..n], model, tokens, null);
}

/// Feeds one token to each of several chats. Each chat gets the values that `nemo.forward` gives it.
pub fn forwardChats(batch: *Batch, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32) Error!void {
    const wanted: [max_chats]bool = @splat(true);
    if (states.len > max_chats) return error.Malformed;
    return advance(batch, &batch.writing, states, model, tokens, wanted[0..states.len]);
}

/// Feeds a prompt, `batch.width` tokens at a time. `state` holds the scores of its last token.
pub fn prefill(batch: *Batch, state: *nemo.State, model: *const loader.NemoModel, tokens: []const u32) Error!void {
    var at: usize = 0;
    while (at < tokens.len) at += try readPart(batch, state, model, tokens, at);
}

/// Reads the next `batch.width` tokens of a text from token `at` on, and returns how many there were.
pub fn readPart(batch: *Batch, state: *nemo.State, model: *const loader.NemoModel, tokens: []const u32, at: usize) Error!usize {
    const n = @min(batch.width, tokens.len - at);
    const states: [max_block]*nemo.State = @splat(state);
    var wanted: [max_block]bool = @splat(false);
    wanted[n - 1] = at + n == tokens.len;
    try forwardRows(batch, states[0..n], model, tokens[at..][0..n], wanted[0..n]);
    return n;
}

/// Feeds the token of each row to the chat of the row. Rows of one chat are next to each other and
/// in order. Every dense matrix is read once for all rows, and `batch.width` limits them. A chat
/// gets the scores of its last row with `wanted`.
pub fn forwardRows(batch: *Batch, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32, wanted: []const bool) Error!void {
    return advance(batch, &batch.reading, states, model, tokens, wanted);
}

fn advance(batch: *Batch, tally: *Tally, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32, wanted: []const bool) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or tokens.len != n or wanted.len != n) return error.Malformed;
    try timed(batch, tally, states, model, tokens, wanted);
    for (states) |state| state.pos += 1;
}

/// `run` with its time in `tally`.
fn timed(batch: *Batch, tally: *Tally, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32, wanted: ?[]const bool) Error!void {
    const exec = &states[0].exec;
    const before: Tally.Times = .of(batch, exec);
    const from = profile.now();
    try run(batch, states, model, tokens, wanted);
    tally.add(states.len, profile.now() - from, .of(batch, exec), before);
}

/// The pass of `forwardRows`, or without `wanted` the one of `forward`, which needs the same state for
/// all rows.
fn run(batch: *Batch, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32, wanted: ?[]const bool) Error!void {
    const n = states.len;
    const lead = states[0];
    const exec = &lead.exec;
    var clock = profile.now();

    for (tokens, batch.resid[0..n]) |token, resid| try nemo.embedStreams(resid, model, token);

    const normed = batch.normed_in[0..n];
    var glue: Glue = .{ .batch = batch, .n = n, .eps = lead.eps, .outs = batch.normed[0..n] };
    for (lead.kinds, 0..) |kind, p| {
        const slot = model.slot_of[p];
        const connection, const norm = switch (kind) {
            .gdp => .{ model.gdp[slot].connection, model.gdp[slot].attention_norm },
            .sparse_attn => .{ model.sparse[slot].connection, model.sparse[slot].attention_norm },
            .moe => .{ model.moe[slot].connection, model.moe[slot].ffn_norm },
            .dense => .{ model.dense[slot].connection, model.dense[slot].ffn_norm },
        };
        glue.next = .{ .mix = connection.read, .norm = norm };
        glue.go(exec);
        batch.lap(.glue, &clock);
        const out = if (kind == .gdp or kind == .sparse_attn) batch.mixed[0..n] else batch.update[0..n];
        switch (kind) {
            .gdp => if (wanted == null) {
                try gdp.verifyChunk(exec, &lead.gdp[slot], &batch.gdp, &batch.spare[slot], model.gdp[slot], normed, out);
            } else {
                var mixers: [max_block]*gdp.State = undefined;
                for (states, mixers[0..n]) |state, *mixer| mixer.* = &state.gdp[slot];
                try gdp.stepRows(exec, mixers[0..n], &batch.gdp, model.gdp[slot], normed, out);
            },
            .sparse_attn => {
                var caches: [max_block]*sparse_mqa.State = undefined;
                for (states, caches[0..n]) |state, *cache| cache.* = &state.sparse[slot];
                try sparse_mqa.stepRows(exec, caches[0..n], &batch.sparse, batch.scratch, &model.sparse[slot], normed, out);
            },
            .moe => {
                var own: latent_moe.ModelExperts = .{ .model = model, .moe_slot = slot };
                const experts = if (lead.expert_provider) |provider| provider.get(provider.ctx, slot) else own.experts();
                try latent_moe.moeBatch(exec, &lead.moe, &batch.moe, batch.scratch, model.moe[slot], experts, normed, out);
            },
            .dense => try latent_moe.denseBatch(exec, &lead.moe, &batch.moe, batch.scratch, model.dense[slot], normed, out),
        }
        batch.lap(switch (kind) {
            .gdp => .gdp,
            .sparse_attn => .sparse,
            .moe => .moe,
            .dense => .dense,
        }, &clock);
        // The write of this sublayer runs with the read of the next one, row by row.
        glue.last = .{ .connection = connection, .update = out, .shortcut = null };
        if (p + 1 < lead.kinds.len and lead.kinds[p + 1] == .moe) {
            const w = &model.moe[model.slot_of[p + 1]];
            glue.last.?.shortcut = .{ .mix = w.shortcut_reader, .norm = w.shortcut_pre_norm };
        }
    }

    glue.next = .{ .mix = model.readout_logit, .norm = model.norm };
    glue.outs = batch.hidden[0..n];
    glue.go(exec);
    batch.lap(.glue, &clock);
    defer batch.lap(.head, &clock);
    const rows = wanted orelse return gemv.projectBlocks(exec, &.{.{ .outs = batch.logits[0..n], .tensor = model.output, .xs = batch.hidden_in[0..n] }}, batch.scratch);
    var scores: [max_block][]f32 = undefined;
    var inputs: [max_block][]const f32 = undefined;
    var held: usize = 0;
    for (rows, 0..) |want, t| if (want) {
        scores[held] = states[t].logits;
        inputs[held] = batch.hidden_in[t];
        held += 1;
    };
    if (held != 0) try gemv.projectBlocks(exec, &.{.{ .outs = scores[0..held], .tensor = model.output, .xs = inputs[0..held] }}, batch.scratch);
}

/// Makes the state the one after the first `k` tokens of the last run, and gives it the
/// logits that follow the last of them.
pub fn keep(batch: *Batch, state: *nemo.State, k: usize) void {
    std.debug.assert(k >= 1 and k <= batch.n);
    for (state.gdp, batch.spare) |*g, *spare| gdp.keep(g, spare, batch.n, k);
    for (state.sparse) |*s| sparse_mqa.truncate(s, batch.start + k);
    state.pos = batch.start + k;
    @memcpy(state.logits, batch.logits[k - 1]);
}
