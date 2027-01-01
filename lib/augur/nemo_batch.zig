//! A pass over several tokens in order through all sublayers. Every dense matrix is read once
//! for the whole run. Each token gets the values that `nemo.forward` gives it. `keep` then
//! makes the state the one after any prefix of the run, so a speculative run can be cut short.

const std = @import("std");
const gdp = @import("gdp.zig");
const gemv = @import("gemv.zig");
const latent_moe = @import("latent_moe.zig");
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const profile = @import("profile.zig");
const sparse_mqa = @import("sparse_mqa.zig");
const wide_residual = @import("wide_residual.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = nemo.Error;

const streams = wide_residual.stream_count;
/// Most chats in one `forwardChats`.
pub const max_chats = 32;

pub const Batch = struct {
    gpa: std.mem.Allocator,
    /// Most tokens in one run.
    width: usize,
    /// Tokens and first position of the last run.
    n: usize = 0,
    start: usize = 0,
    resid: [][]f32,
    before_write: [][]f32,
    normed: [][]f32,
    mixed: [][]f32,
    update: [][]f32,
    /// The normed output of the readout, which is what the output head reads.
    hidden: [][]f32,
    /// The logits that follow each token of the last run.
    logits: [][]f32,
    normed_in: [][]const f32,
    before_in: [][]const f32,
    hidden_in: [][]const f32,
    scratch: gemv.BatchScratch,
    gdp: gdp.Batch,
    sparse: sparse_mqa.Batch,
    moe: latent_moe.Batch,
    spare: []gdp.Spare,
    /// Time of the parts of `forwardChats`: glue, gdp, sparse, moe, dense, head.
    spent: [6]u64 = @splat(0),

    pub fn alloc(gpa: std.mem.Allocator, state: *const nemo.State, config: NemoConfig, width: usize) Error!Batch {
        if (width == 0) return error.Malformed;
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

        self.resid = try rows(gpa, width, streams * dim);
        errdefer freeRows(gpa, self.resid);
        self.before_write = try rows(gpa, width, streams * dim);
        errdefer freeRows(gpa, self.before_write);
        self.normed = try rows(gpa, width, dim);
        errdefer freeRows(gpa, self.normed);
        self.mixed = try rows(gpa, width, dim);
        errdefer freeRows(gpa, self.mixed);
        self.update = try rows(gpa, width, dim);
        errdefer freeRows(gpa, self.update);
        self.hidden = try rows(gpa, width, dim);
        errdefer freeRows(gpa, self.hidden);
        self.logits = try rows(gpa, width, state.vocab);
        errdefer freeRows(gpa, self.logits);
        self.normed_in = try gpa.alloc([]const f32, width);
        errdefer gpa.free(self.normed_in);
        self.before_in = try gpa.alloc([]const f32, width);
        errdefer gpa.free(self.before_in);
        self.hidden_in = try gpa.alloc([]const f32, width);
        errdefer gpa.free(self.hidden_in);
        for (0..width) |t| {
            self.normed_in[t] = self.normed[t];
            self.before_in[t] = self.before_write[t];
            self.hidden_in[t] = self.hidden[t];
        }
        self.scratch = try gemv.BatchScratch.alloc(gpa, &state.exec, width, widest);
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
        errdefer for (self.spare[0..spare_done]) |s| s.free(gpa);
        while (spare_done < self.spare.len) : (spare_done += 1) {
            self.spare[spare_done] = try gdp.Spare.alloc(gpa, gdp_shape, width);
        }
        return self;
    }

    pub fn free(self: *Batch) void {
        const gpa = self.gpa;
        for (self.spare) |s| s.free(gpa);
        gpa.free(self.spare);
        self.moe.free(gpa);
        self.sparse.free(gpa);
        self.gdp.free(gpa);
        self.scratch.free(gpa);
        gpa.free(self.hidden_in);
        gpa.free(self.before_in);
        gpa.free(self.normed_in);
        inline for (.{ "logits", "hidden", "update", "mixed", "normed", "before_write", "resid" }) |name| freeRows(gpa, @field(self, name));
        self.* = undefined;
    }

    fn lap(self: *Batch, part: usize, at: *u64) void {
        const now = profile.now();
        self.spent[part] += now - at.*;
        at.* = now;
    }

    fn write(self: *Batch, n: usize, save_before: bool, c: loader.Connection, update: []const []f32) void {
        for (0..n) |t| {
            if (save_before) @memcpy(self.before_write[t], self.resid[t]);
            wide_residual.write(self.resid[t], update[t], &c.write, &c.retention, wide_residual.max_forget);
        }
    }

    fn rows(gpa: std.mem.Allocator, count: usize, len: usize) Error![][]f32 {
        const out = try gpa.alloc([]f32, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(f32, len);
            made += 1;
        }
        return out;
    }

    fn freeRows(gpa: std.mem.Allocator, list: [][]f32) void {
        for (list) |row| gpa.free(row);
        gpa.free(list);
    }
};

/// Feeds `tokens` from the position `state.pos` on. The state holds all of them afterwards,
/// and `keep` takes back the ones that are not wanted. `batch.logits[t]` follows token `t` and
/// `batch.hidden[t]` is the readout of the position of token `t`.
pub fn forward(batch: *Batch, state: *nemo.State, model: *const loader.NemoModel, tokens: []const u32) Error!void {
    const n = tokens.len;
    if (n == 0 or n > batch.width) return error.Malformed;
    batch.n = n;
    batch.start = state.pos;
    const dim = state.dim;
    const eps = state.eps;

    for (tokens, batch.resid[0..n]) |token, resid| try nemo.embedStreams(resid, model, token);

    for (state.kinds, 0..) |kind, p| {
        const slot = model.slot_of[p];
        const next_is_moe = p + 1 < state.kinds.len and state.kinds[p + 1] == .moe;
        switch (kind) {
            .gdp => {
                const w = model.gdp[slot];
                for (batch.resid[0..n], batch.normed[0..n]) |resid, normed| {
                    wide_residual.read(normed, resid, &w.connection.read, w.attention_norm, eps);
                }
                try gdp.verifyChunk(&state.exec, &state.gdp[slot], &batch.gdp, &batch.spare[slot], w, batch.normed_in[0..n], batch.mixed[0..n]);
                batch.write(n, next_is_moe, w.connection, batch.mixed);
            },
            .sparse_attn => {
                const w = &model.sparse[slot];
                for (batch.resid[0..n], batch.normed[0..n]) |resid, normed| {
                    wide_residual.read(normed, resid, &w.connection.read, w.attention_norm, eps);
                }
                try sparse_mqa.stepBatch(&state.exec, &state.sparse[slot], &batch.sparse, batch.scratch, w, batch.normed_in[0..n], state.pos, batch.mixed[0..n]);
                batch.write(n, next_is_moe, w.connection, batch.mixed);
            },
            .moe => {
                const w = model.moe[slot];
                for (batch.resid[0..n], batch.normed[0..n]) |resid, normed| {
                    wide_residual.read(normed, resid, &w.connection.read, w.ffn_norm, eps);
                }
                var own: latent_moe.ModelExperts = .{ .model = model, .moe_slot = slot };
                const experts = if (state.expert_provider) |provider|
                    provider.get(provider.ctx, slot)
                else
                    own.experts();
                try latent_moe.moeBatch(&state.exec, &state.moe, &batch.moe, batch.scratch, w, experts, batch.before_in[0..n], batch.normed_in[0..n], batch.update[0..n]);
                batch.write(n, false, w.connection, batch.update);
            },
            .dense => {
                const w = model.dense[slot];
                for (batch.resid[0..n], batch.normed[0..n]) |resid, normed| {
                    wide_residual.read(normed, resid, &w.connection.read, w.ffn_norm, eps);
                }
                try latent_moe.denseBatch(&state.exec, &state.moe, &batch.moe, batch.scratch, w, batch.normed_in[0..n], batch.update[0..n]);
                batch.write(n, false, w.connection, batch.update);
            },
        }
    }

    for (batch.resid[0..n], batch.hidden[0..n]) |resid, hidden| {
        wide_residual.read(hidden, resid, &model.readout_logit, model.norm, eps);
    }
    std.debug.assert(batch.hidden[0].len == dim);
    try gemv.projectBatchMany(&state.exec, &.{.{ .outs = batch.logits[0..n], .tensor = model.output, .xs = batch.hidden_in[0..n] }}, batch.scratch);
}

/// The residual streams between two sublayers: the write of the last one and the read of the next.
const Glue = struct {
    batch: *Batch,
    n: usize,
    eps: f32,
    outs: []const []f32,
    last: ?struct { connection: loader.Connection, update: []const []f32, save: bool } = null,
    next: struct { read: @FieldType(loader.Connection, "read"), norm: []const f32 } = undefined,

    fn go(self: *Glue, exec: *const @import("Context.zig").Context) void {
        exec.run(self.n, self.n, self, range);
    }

    fn range(ctx: *anyopaque, first: usize, end: usize, _: usize) void {
        const self: *Glue = @ptrCast(@alignCast(ctx));
        for (first..end) |t| {
            const resid = self.batch.resid[t];
            if (self.last) |l| {
                if (l.save) @memcpy(self.batch.before_write[t], resid);
                wide_residual.write(resid, l.update[t], &l.connection.write, &l.connection.retention, wide_residual.max_forget);
            }
            wide_residual.read(self.outs[t], resid, &self.next.read, self.next.norm, self.eps);
        }
    }
};

/// Feeds one token to each of several chats. Each chat gets the values that `nemo.forward` gives it.
pub fn forwardChats(batch: *Batch, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32) Error!void {
    const wanted: [max_chats]bool = @splat(true);
    if (states.len > max_chats) return error.Malformed;
    return forwardRows(batch, states, model, tokens, wanted[0..states.len]);
}

/// Feeds a prompt, `batch.width` tokens at a time. `state` holds the scores of its last token.
pub fn prefill(batch: *Batch, state: *nemo.State, model: *const loader.NemoModel, tokens: []const u32) Error!void {
    const most = @min(batch.width, max_chats);
    const states: [max_chats]*nemo.State = @splat(state);
    var at: usize = 0;
    while (at < tokens.len) {
        const n = @min(most, tokens.len - at);
        var wanted: [max_chats]bool = @splat(false);
        wanted[n - 1] = at + n == tokens.len;
        try forwardRows(batch, states[0..n], model, tokens[at..][0..n], wanted[0..n]);
        at += n;
    }
}

/// Feeds the token of each row to the chat of the row. Rows of one chat are next to each other and
/// in order. Every dense matrix is read once for all rows, and `batch.width` limits them. A chat
/// gets the scores of its last row with `wanted`.
pub fn forwardRows(batch: *Batch, states: []const *nemo.State, model: *const loader.NemoModel, tokens: []const u32, wanted: []const bool) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or n > max_chats or tokens.len != n or wanted.len != n) return error.Malformed;
    const lead = states[0];
    const eps = lead.eps;
    var mixers: [max_chats]*gdp.State = undefined;
    var clock = profile.now();

    for (tokens, batch.resid[0..n]) |token, resid| try nemo.embedStreams(resid, model, token);

    var glue: Glue = .{ .batch = batch, .n = n, .eps = eps, .outs = batch.normed[0..n] };
    for (lead.kinds, 0..) |kind, p| {
        const slot = model.slot_of[p];
        const next_is_moe = p + 1 < lead.kinds.len and lead.kinds[p + 1] == .moe;
        const connection, const norm = switch (kind) {
            .gdp => .{ model.gdp[slot].connection, model.gdp[slot].attention_norm },
            .sparse_attn => .{ model.sparse[slot].connection, model.sparse[slot].attention_norm },
            .moe => .{ model.moe[slot].connection, model.moe[slot].ffn_norm },
            .dense => .{ model.dense[slot].connection, model.dense[slot].ffn_norm },
        };
        glue.next = .{ .read = connection.read, .norm = norm };
        glue.go(&lead.exec);
        batch.lap(0, &clock);
        switch (kind) {
            .gdp => {
                for (states, mixers[0..n]) |state, *mixer| mixer.* = &state.gdp[slot];
                try gdp.stepRows(&lead.exec, mixers[0..n], &batch.gdp, model.gdp[slot], batch.normed_in[0..n], batch.mixed[0..n]);
            },
            .sparse_attn => {
                var caches: [max_chats]*sparse_mqa.State = undefined;
                for (states, caches[0..n]) |state, *cache| cache.* = &state.sparse[slot];
                try sparse_mqa.stepRows(&lead.exec, caches[0..n], &batch.sparse, batch.scratch, &model.sparse[slot], batch.normed_in[0..n], batch.mixed[0..n]);
            },
            .moe => {
                var own: latent_moe.ModelExperts = .{ .model = model, .moe_slot = slot };
                const experts = if (lead.expert_provider) |provider| provider.get(provider.ctx, slot) else own.experts();
                try latent_moe.moeBatch(&lead.exec, &lead.moe, &batch.moe, batch.scratch, model.moe[slot], experts, batch.before_in[0..n], batch.normed_in[0..n], batch.update[0..n]);
            },
            .dense => try latent_moe.denseBatch(&lead.exec, &lead.moe, &batch.moe, batch.scratch, model.dense[slot], batch.normed_in[0..n], batch.update[0..n]),
        }
        batch.lap(switch (kind) {
            .gdp => 1,
            .sparse_attn => 2,
            .moe => 3,
            .dense => 4,
        }, &clock);
        const mixing = kind == .gdp or kind == .sparse_attn;
        // The write of this sublayer runs with the read of the next one, chat by chat.
        glue.last = .{ .connection = connection, .update = if (mixing) batch.mixed else batch.update, .save = mixing and next_is_moe };
    }

    glue.next = .{ .read = model.readout_logit, .norm = model.norm };
    glue.outs = batch.hidden[0..n];
    glue.go(&lead.exec);
    batch.lap(0, &clock);
    defer batch.lap(5, &clock);
    var scores: [max_chats][]f32 = undefined;
    var inputs: [max_chats][]const f32 = undefined;
    var held: usize = 0;
    for (wanted, 0..) |want, t| if (want) {
        scores[held] = states[t].logits;
        inputs[held] = batch.hidden_in[t];
        held += 1;
    };
    if (held != 0) try gemv.projectBatchMany(&lead.exec, &.{.{ .outs = scores[0..held], .tensor = model.output, .xs = inputs[0..held] }}, batch.scratch);
    for (states) |state| {
        state.pos += 1;
    }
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
