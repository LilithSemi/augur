//! The drafting layer of Qwen3.8-Flash-Next and the pass that checks its drafts.
//!
//! Row `i` of the layer pairs the residual of main position `i` (the four streams before the last
//! mixer) with the embedding of the token at position `i + 1`, and guesses the token at `i + 2`.
//! The layer has an attention cache of its own, which holds one position for each main position
//! but the last. The residual of the last position waits in `State.root` until its next token is
//! known. A guess after the first one takes the residual of the layer itself as its root.

const std = @import("std");
const gemv = @import("../gemv.zig");
const sample = @import("../sample.zig");
const Context = @import("../Context.zig").Context;
const Config = @import("Config.zig").Config;
const forward = @import("forward.zig");
const loader = @import("loader.zig");
const hyper = @import("hyper.zig");
const attention = @import("attention.zig");
const experts = @import("experts.zig");
const kernel = @import("kernel.zig");
const ngram = @import("ngram.zig");
const vector = @import("../vector.zig");
const profile = @import("../profile.zig");

pub const Error = forward.Error;

pub const max_rows = forward.max_rows;

/// The most drafts that one chat takes in one pass.
pub const max_depth = 8;

/// `Drafter.row_cost` with four cards: a pass with four drafts takes about twice the time of one
/// without.
pub const card_row_cost: f32 = 0.22;

/// The softmax of the best score.
fn certainty(exec: *const Context, scores: []const f32, best: f32) f32 {
    const piece = 16384;
    const Sum = struct {
        scores: []const f32,
        best: f32,
        parts: [64]f32 = @splat(0),

        fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (first..last) |p| {
                const part = self.scores[p * piece .. @min((p + 1) * piece, self.scores.len)];
                const top: kernel.Vec = @splat(self.best);
                var sum: kernel.Vec = @splat(0);
                var i: usize = 0;
                while (i + kernel.lanes <= part.len) : (i += kernel.lanes) sum += vector.exp(@as(kernel.Vec, part[i..][0..kernel.lanes].*) - top);
                var total = @reduce(.Add, sum);
                while (i < part.len) : (i += 1) total += @exp(part[i] - self.best);
                self.parts[p] = total;
            }
        }
    };
    var work: Sum = .{ .scores = scores, .best = best };
    const count = std.math.divCeil(usize, scores.len, piece) catch unreachable;
    std.debug.assert(count <= work.parts.len);
    exec.run(count, count, &work, Sum.range);
    var total: f32 = 0;
    for (work.parts[0..count]) |p| total += p;
    return 1 / total;
}

/// What one chat keeps for the drafting layer.
pub const State = struct {
    gpa: std.mem.Allocator,
    attn: attention.State,
    /// The residual of the last main position, valid when `pending` is set.
    root: []f32,
    pending: bool = false,
    passes: u64 = 0,
    drafts: u64 = 0,
    accepted: u64 = 0,
    /// The mean of the tokens that a pass settled for each unit of its cost, newer passes count more.
    /// A pass without drafts costs one unit.
    rate: f32 = 1,

    pub fn alloc(gpa: std.mem.Allocator, config: Config, max_ctx: usize) Error!State {
        var attn: attention.State = try .alloc(gpa, .fromConfig(config), max_ctx, .f32);
        errdefer attn.free(gpa);
        const root = try gpa.alloc(f32, config.residualWidth());
        return .{ .gpa = gpa, .attn = attn, .root = root };
    }

    pub fn free(self: *State) void {
        self.gpa.free(self.root);
        self.attn.free(self.gpa);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.attn.reset();
        self.rate = 1;
        self.pending = false;
    }

    /// Makes this state equal to `other`, which fits in this one.
    pub fn copyFrom(self: *State, other: *const State) void {
        self.attn.copyFrom(&other.attn);
        @memcpy(self.root, other.root);
        self.pending = other.pending;
        self.rate = other.rate;
    }
};

/// The weights of the drafting layer and room for the rows of one call.
pub const Drafter = struct {
    gpa: std.mem.Allocator,
    weights: *const loader.Draft,
    model: *const loader.Model,
    width: usize,
    hidden: usize,
    streams: usize,
    eps: f32,
    /// When set, calls with few rows read the hyper connections of the layer from it.
    host_hyper: ?*const forward.HostHyper = null,
    /// What a draft and its row add to the cost of a pass without drafts. A chat stops to draft when
    /// the layer is too unsure for that cost. With zero it takes all drafts that it has room for.
    row_cost: f32 = 0,
    /// Nanoseconds of all passes: the drafts, the main pass, the rest, and the time between passes
    /// while a chat runs.
    spent: [4]u64 = @splat(0),
    /// The main passes by part, as `forward.Batch.spent`.
    parts: @FieldType(forward.Batch, "spent") = @splat(0),
    ended: u64 = 0,
    /// The four streams of each row while the layer works on it.
    res: [][]f32,
    hn: [][]f32,
    e_in: [][]f32,
    e_out: [][]f32,
    /// One row for each stream of each row.
    h_out: [][]f32,
    stream_in: [][]const f32,
    stream_out: [][]f32,

    /// `width` is the most rows in one call and must not exceed the width of the batch.
    pub fn alloc(gpa: std.mem.Allocator, weights: *const loader.Draft, model: *const loader.Model, config: Config, width: usize) Error!Drafter {
        if (width == 0 or width > max_rows) return error.Malformed;
        const hidden: usize = config.hidden;
        const streams: usize = config.streams;
        var self: Drafter = .{
            .gpa = gpa,
            .weights = weights,
            .model = model,
            .width = width,
            .hidden = hidden,
            .streams = streams,
            .eps = config.norm_eps,
            .res = &.{},
            .hn = &.{},
            .e_in = &.{},
            .e_out = &.{},
            .h_out = &.{},
            .stream_in = &.{},
            .stream_out = &.{},
        };
        errdefer self.free();
        self.res = try rows(gpa, width, config.residualWidth());
        self.hn = try rows(gpa, width, config.residualWidth());
        self.e_in = try rows(gpa, width, hidden);
        self.e_out = try rows(gpa, width, hidden);
        self.h_out = try rows(gpa, width * streams, hidden);
        self.stream_in = try gpa.alloc([]const f32, width * streams);
        self.stream_out = try gpa.alloc([]f32, width * streams);
        return self;
    }

    pub fn free(self: *Drafter) void {
        const gpa = self.gpa;
        if (self.stream_out.len != 0) gpa.free(self.stream_out);
        if (self.stream_in.len != 0) gpa.free(self.stream_in);
        inline for (.{ "h_out", "e_out", "e_in", "hn", "res" }) |name| freeRows(gpa, @field(self, name));
        self.* = undefined;
    }

    fn rows(gpa: std.mem.Allocator, count: usize, len: usize) error{OutOfMemory}![][]f32 {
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
        if (list.len == 0) return;
        for (list) |row| gpa.free(row);
        gpa.free(list);
    }

    /// One row of the layer: a residual, the token that follows it, and the cache of its chat.
    pub const Row = struct { state: *attention.State, root: []const f32, token: u32 };

    /// Runs the layer on the rows. Rows of one chat follow each other. With `scored` the scores of
    /// each row go to `batch.scores`. The residual of each row stays in `self.res` until the next call.
    pub fn run(self: *Drafter, exec: *const Context, batch: *forward.Batch, list: []const Row, scored: bool) Error!void {
        const n = list.len;
        if (n == 0 or n > self.width or n > batch.block) return error.Malformed;
        if (scored and batch.scores == null) return error.Malformed;
        const w = self.weights;
        const hidden = self.hidden;
        const streams = self.streams;

        for (list, 0..) |row, i| {
            if (row.root.len != hidden * streams) return error.Malformed;
            try forward.embedRow(self.e_in[i], self.model, row.token);
            hyper.normStream(self.e_in[i], self.e_in[i], w.norm_embedding, self.eps);
            hyper.normStream(self.hn[i], row.root, w.norm_hidden, self.eps);
        }

        var e_ins: [max_rows][]const f32 = undefined;
        var e_outs: [max_rows][]f32 = undefined;
        for (0..n) |i| {
            e_ins[i] = self.e_in[i];
            e_outs[i] = self.e_out[i];
        }
        try gemv.projectBatchMany(exec, &.{.{ .outs = e_outs[0..n], .tensor = w.fc_embedding, .xs = e_ins[0..n] }}, batch.scratch);

        const acts = n * streams;
        for (0..n) |i| for (0..streams) |s| {
            self.stream_in[i * streams + s] = self.hn[i][s * hidden ..][0..hidden];
            self.stream_out[i * streams + s] = self.h_out[i * streams + s];
        };
        // A call takes as many activations as the scratch has room for.
        const chunk = @min(batch.scratch.quant.len, max_rows);
        var at: usize = 0;
        while (at < acts) {
            const c = @min(chunk, acts - at);
            try gemv.projectBatchMany(exec, &.{.{ .outs = self.stream_out[at..][0..c], .tensor = w.fc_hidden, .xs = self.stream_in[at..][0..c] }}, batch.scratch);
            at += c;
        }
        for (0..n) |i| for (0..streams) |s| {
            const out = self.res[i][s * hidden ..][0..hidden];
            const h = self.h_out[i * streams + s];
            const e = self.e_out[i];
            var c: usize = 0;
            while (c + kernel.lanes <= hidden) : (c += kernel.lanes) {
                const hv: kernel.Vec = h[c..][0..kernel.lanes].*;
                const ev: kernel.Vec = e[c..][0..kernel.lanes].*;
                out[c..][0..kernel.lanes].* = hv + ev;
            }
            while (c < hidden) : (c += 1) out[c] = h[c] + e[c];
        };

        var res_mut: [max_rows][]f32 = undefined;
        var res_in: [max_rows][]const f32 = undefined;
        var states: [max_rows]*attention.State = undefined;
        for (list, 0..) |row, i| {
            res_mut[i] = self.res[i];
            res_in[i] = self.res[i];
            states[i] = row.state;
        }
        const layer = &w.layer;
        const mixer = switch (layer.token_mixer) {
            .attention => |*a| a,
            .delta_net => return error.Malformed,
        };
        const xs = batch.xs[0..n];
        const xs_in = batch.xs_in[0..n];
        const ys = batch.ys[0..n];
        const host = if (n <= forward.HostHyper.most_rows) self.host_hyper else null;
        try hyper.readWith(exec, batch.scratch, &batch.hyper, layer.attn_hyper, if (host) |h| &h.layers[0][0] else null, res_in[0..n], xs, batch.inject[0..n]);
        try attention.stepRows(exec, batch.scratch, states[0..n], &batch.attention, mixer.*, xs_in, ys);
        try hyper.write(exec, batch.hyper.shape, res_mut[0..n], batch.ys_in[0..n], batch.inject_in[0..n]);
        try hyper.readWith(exec, batch.scratch, &batch.hyper, layer.mlp_hyper, if (host) |h| &h.layers[0][1] else null, res_in[0..n], xs, batch.inject[0..n]);
        try experts.stepRows(exec, batch.scratch, &batch.experts, &layer.experts, xs_in, ys);
        try hyper.write(exec, batch.hyper.shape, res_mut[0..n], batch.ys_in[0..n], batch.inject_in[0..n]);

        if (scored) {
            try hyper.readMixerWith(exec, batch.scratch, &batch.hyper, w.mixer, if (host) |h| &h.mixer else null, res_in[0..n], xs);
            var outs: [max_rows][]f32 = undefined;
            for (0..n) |i| outs[i] = batch.scores.?[i];
            try gemv.projectBatchMany(exec, &.{.{ .outs = outs[0..n], .tensor = self.model.lm_head, .xs = xs_in }}, batch.scratch);
        }
    }

    /// The rows that one chat got in a main pass.
    pub const Absorb = struct {
        draft: *State,
        /// The residuals of the rows, which `forward.Batch.residual` holds after the pass.
        roots: []const []f32,
        /// The tokens of the rows.
        tokens: []const u32,
        /// How many of the rows the chat keeps.
        count: usize,
    };

    /// Puts the positions of main rows into the caches of their chats. A chat that waits for its
    /// next token pairs its last residual with the first token. The residual of the last kept row
    /// waits for the next call.
    pub fn absorb(self: *Drafter, exec: *const Context, batch: *forward.Batch, chats: []const Absorb) Error!void {
        var list: [max_rows]Row = undefined;
        var n: usize = 0;
        for (chats) |c| {
            if (c.count == 0 or c.count > c.roots.len or c.count > c.tokens.len) return error.Malformed;
            if (c.draft.pending) {
                list[n] = .{ .state = &c.draft.attn, .root = c.draft.root, .token = c.tokens[0] };
                n += 1;
            }
            for (0..c.count - 1) |j| {
                list[n] = .{ .state = &c.draft.attn, .root = c.roots[j], .token = c.tokens[j + 1] };
                n += 1;
            }
        }
        if (n != 0) try self.run(exec, batch, list[0..n], false);
        for (chats) |c| {
            @memcpy(c.draft.root, c.roots[c.count - 1]);
            c.draft.pending = true;
        }
    }

    /// A chat in a pass that drafts.
    pub const Chat = struct {
        state: *forward.State,
        spare: *forward.Spare,
        draft: *State,
        /// The token that the chat takes next.
        token: u32,
        /// The most drafts to try. The pass may use fewer.
        room: usize,
        /// Receives the drafts that the model agrees with.
        out: []u32,
    };

    /// Feeds the token of each chat, drafts up to `room` tokens after it and checks them in the
    /// same main pass. `accepted[i]` is how many drafts of chat `i` are in `out` and in its state.
    /// The scores of the state follow the last of them. One pass has at most `max_rows` rows, so
    /// chats get fewer drafts as there are more of them.
    pub fn step(self: *Drafter, exec: *const Context, batch: *forward.Batch, chats: []const Chat, accepted: []usize) Error!void {
        const n = chats.len;
        if (n == 0 or n > batch.block or n > self.width or accepted.len != n) return error.Malformed;
        const cap = @min(batch.block / n - 1, max_depth);
        const began = profile.now();
        // A longer gap is the time between two answers.
        if (self.ended != 0 and began - self.ended < 100 * std.time.ns_per_ms) self.spent[3] += began - self.ended;
        var room: [max_rows]usize = undefined;
        var before: [max_rows]usize = undefined;
        for (chats, 0..) |c, i| {
            room[i] = if (c.draft.pending) @min(@min(c.room, cap), c.out.len) else 0;
            before[i] = c.draft.attn.len;
        }

        var active: [max_rows]usize = undefined;
        var previous: [max_rows]usize = undefined;
        var count: usize = 0;
        for (0..n) |i| if (room[i] > 0) {
            active[count] = i;
            count += 1;
        };
        // The history of each chat after the tokens that are asked for so far.
        var seen: [max_rows]ngram.History = undefined;
        if (batch.prefetch) |p| {
            for (chats, seen[0..n]) |c, *h| {
                h.* = c.state.table.history;
                p.ask(h.*, c.token);
                h.push(c.token);
            }
            p.kick();
        }
        var depth: usize = 0;
        // How sure the layer is that all drafts of a chat so far are right.
        var sure: [max_rows]f32 = @splat(1);
        while (count > 0) : (depth += 1) {
            var list: [max_rows]Row = undefined;
            for (active[0..count], 0..) |i, k| {
                const c = chats[i];
                list[k] = .{
                    .state = &c.draft.attn,
                    .root = if (depth == 0) c.draft.root else self.res[previous[k]],
                    .token = if (depth == 0) c.token else c.out[depth - 1],
                };
            }
            try self.run(exec, batch, list[0..count], true);
            var next: usize = 0;
            for (active[0..count], 0..) |i, k| {
                const scores = batch.scores.?[k];
                chats[i].out[depth] = sample.argmaxWide(scores);
                if (depth == 0) chats[i].draft.pending = false;
                if (self.row_cost > 0) {
                    sure[i] *= certainty(exec, scores, scores[chats[i].out[depth]]);
                    if (sure[i] < self.row_cost * chats[i].draft.rate) {
                        room[i] = depth;
                        continue;
                    }
                }
                if (batch.prefetch) |p| if (room[i] > depth) p.request(&seen[i], chats[i].out[depth..][0..1]);
                if (room[i] > depth + 1) {
                    active[next] = i;
                    previous[next] = k;
                    next += 1;
                }
            }
            count = next;
        }

        const drafted = profile.now();
        self.spent[0] += drafted - began;
        var states: [max_rows]*forward.State = undefined;
        var spares: [max_rows]*forward.Spare = undefined;
        var tokens: [max_rows]u32 = undefined;
        var wanted: [max_rows]bool = undefined;
        var base: [max_rows]usize = undefined;
        var rows_count: usize = 0;
        for (chats, 0..) |c, i| {
            base[i] = rows_count;
            tokens[rows_count] = c.token;
            for (c.out[0..room[i]], tokens[rows_count + 1 ..][0..room[i]]) |draft, *to| to.* = draft;
            for (0..room[i] + 1) |j| {
                states[rows_count + j] = c.state;
                spares[rows_count + j] = c.spare;
            }
            rows_count += room[i] + 1;
        }
        @memset(wanted[0..rows_count], true);
        const parts_before = batch.spent;
        try forward.forwardRowsScored(exec, batch, states[0..rows_count], if (rows_count > n) spares[0..rows_count] else null, self.model, tokens[0..rows_count], wanted[0..rows_count]);

        const passed = profile.now();
        for (&self.parts, batch.spent, parts_before) |*to, now, then| to.* += now - then;
        self.spent[1] += passed - drafted;
        var kept: [max_rows]Absorb = undefined;
        for (chats, 0..) |c, i| {
            const scores = batch.scores.?;
            var a: usize = 0;
            while (a < room[i] and sample.argmaxWide(scores[base[i] + a]) == c.out[a]) a += 1;
            accepted[i] = a;
            @memcpy(c.state.logits, scores[base[i] + a]);
            if (rows_count > n) forward.keep(c.state, c.spare, a + 1);
            c.draft.passes += 1;
            c.draft.drafts += room[i];
            c.draft.accepted += a;
            const gain = @as(f32, @floatFromInt(a + 1)) / (1 + self.row_cost * @as(f32, @floatFromInt(room[i])));
            c.draft.rate += (gain - c.draft.rate) / 8;
            // The guesses went into the cache with roots of the layer. The first one is right.
            if (room[i] > 0) c.draft.attn.truncate(before[i] + 1);
            kept[i] = .{ .draft = c.draft, .roots = batch.residual[base[i]..], .tokens = tokens[base[i]..], .count = a + 1 };
        }
        try self.absorb(exec, batch, kept[0..n]);
        self.ended = profile.now();
        self.spent[2] += self.ended - passed;
    }
};
