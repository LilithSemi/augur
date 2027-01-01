//! The passes of Qwen3.8-Flash-Next over rows of tokens. Each row belongs to the state of a chat,
//! and rows of one chat follow each other. Every matrix is read once for all rows.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv = @import("../gemv.zig");
const Context = @import("../Context.zig").Context;
const Config = @import("Config.zig").Config;
const LayerKind = @import("Config.zig").LayerKind;
const loader = @import("loader.zig");
const ngram = @import("ngram.zig");
const Prefetch = @import("prefetch.zig").Prefetch;
const hyper = @import("hyper.zig");
const card_hyper = @import("card_hyper.zig");
const CardChat = @import("card_chat.zig").CardChat;
const delta_net = @import("delta_net.zig");
const attention = @import("attention.zig");
const experts = @import("experts.zig");
const kernel = @import("kernel.zig");
const profile = @import("../profile.zig");

pub const Error = hyper.Error || delta_net.Error || attention.Error || experts.Error || ngram.Error;

/// The most rows that the parts besides the experts take in one call. A slab goes through them in
/// blocks of this size.
pub const max_rows = hyper.max_rows;

/// The most rows in one pass.
pub const max_slab = experts.max_slab;

/// The most rows in one call of a matrix product.
pub const max_project = kernel.max_project;

/// The fewest rows of a pass that takes its hyper connections to the cards. A slab of `n` rows costs
/// about 16.5 + 0.058 n ms there and 1.2 n ms on the host, so the cards win from 15 rows on. Up to 32
/// rows a pass can be one that writes, and those stay on the host.
pub const card_hyper_rows = max_rows + 1;

/// What one chat keeps between tokens.
pub const State = struct {
    gpa: std.mem.Allocator,
    mixers: []Mixer,
    table: ngram.State,
    eos: u32,
    /// The tokens that the state holds.
    pos: usize = 0,
    /// The delta nets here lack tokens that the rest of the state has. The cards have them while a text
    /// is read, or a pass with the delta nets on the cards failed. Such a state takes no other pass
    /// until `reset` or `copyFrom`.
    behind: bool = false,
    /// Set while the cards have the delta nets of this chat. Those here can be older, see `gather`. The
    /// state must not move in memory then.
    chat: ?*CardChat = null,
    /// The scores that follow the last token with `wanted`.
    logits: []f32,

    pub const Mixer = union(LayerKind) { delta_net: delta_net.State, attention: attention.State };

    /// `max_ctx` is the longest text that the state can hold.
    pub fn alloc(gpa: std.mem.Allocator, model: *const loader.Model, config: Config, max_ctx: usize) Error!State {
        return allocWith(gpa, model, config, max_ctx, .f32);
    }

    /// Like `alloc`, with the format of the keys and values of the attention caches.
    pub fn allocWith(gpa: std.mem.Allocator, model: *const loader.Model, config: Config, max_ctx: usize, format: attention.KvFormat) Error!State {
        const mixers = try gpa.alloc(Mixer, config.n_layers);
        errdefer gpa.free(mixers);
        var made: usize = 0;
        errdefer for (mixers[0..made]) |mixer| freeMixer(gpa, mixer);
        for (mixers, 0..) |*mixer, i| {
            mixer.* = switch (config.kindOf(i)) {
                .delta_net => .{ .delta_net = try .alloc(gpa, .fromConfig(config)) },
                .attention => .{ .attention = try .alloc(gpa, .fromConfig(config), max_ctx, format) },
            };
            made += 1;
        }
        var table: ngram.State = try .init(gpa, &model.ngram);
        errdefer table.deinit(gpa);
        const logits = try gpa.alloc(f32, config.vocab);
        return .{ .gpa = gpa, .mixers = mixers, .table = table, .eos = model.ngram.spec.eos_id, .logits = logits };
    }

    fn freeMixer(gpa: std.mem.Allocator, mixer: Mixer) void {
        switch (mixer) {
            inline else => |s| s.free(gpa),
        }
    }

    pub fn free(self: *State) void {
        if (self.chat) |chat| chat.release();
        const gpa = self.gpa;
        gpa.free(self.logits);
        self.table.deinit(gpa);
        for (self.mixers) |mixer| freeMixer(gpa, mixer);
        gpa.free(self.mixers);
        self.* = undefined;
    }

    /// Brings the delta nets of this chat to the host when the cards have them. Call it before code
    /// that reads them here.
    pub fn gather(self: *const State, exec: *const Context) Error!void {
        if (self.chat) |chat| try chat.bring(exec);
    }

    pub fn reset(self: *State) void {
        if (self.chat) |chat| chat.release();
        for (self.mixers) |*mixer| switch (mixer.*) {
            inline else => |*s| s.reset(),
        };
        self.table.reset(self.eos);
        self.pos = 0;
        self.behind = false;
    }

    /// Makes this state equal to `other`, which comes from the same model and fits in this one. When the
    /// cards have newer delta nets of `other`, this state is behind. `copyWith` and `gather` prevent that.
    pub fn copyFrom(self: *State, other: *const State) void {
        self.copyParts(other, true);
    }

    /// `copyFrom`, and the delta nets that the cards have come straight from there. After an error this
    /// state is behind.
    pub fn copyWith(self: *State, exec: *const Context, other: *const State) Error!void {
        const chat = other.chat orelse return self.copyFrom(other);
        if (chat.on_host) return self.copyFrom(other);
        self.copyParts(other, false);
        try chat.bringTo(exec, self);
        self.behind = other.behind;
    }

    fn copyParts(self: *State, other: *const State, deltas: bool) void {
        if (self.chat) |chat| chat.release();
        for (self.mixers, other.mixers) |*mixer, *from| switch (mixer.*) {
            .delta_net => |*s| if (deltas) s.copyFrom(&from.delta_net),
            .attention => |*s| s.copyFrom(&from.attention),
        };
        self.table.copyFrom(&other.table);
        self.pos = other.pos;
        self.behind = other.behind or if (other.chat) |chat| !chat.on_host else false;
        @memcpy(self.logits, other.logits);
    }
};

/// What a chat needs to take back tokens of its last pass with `keep`.
pub const Spare = struct {
    gpa: std.mem.Allocator,
    /// One for each delta net, in the order of the layers.
    deltas: []delta_net.Spare,
    table: ngram.State,
    /// The first position and the tokens of the last pass.
    start: usize = 0,
    tokens: [max_rows]u32 = undefined,
    count: usize = 0,

    /// `width` is the most tokens of the chat in one pass.
    pub fn alloc(gpa: std.mem.Allocator, model: *const loader.Model, config: Config, width: usize) Error!Spare {
        if (width == 0 or width > max_rows) return error.Malformed;
        const deltas = try gpa.alloc(delta_net.Spare, config.count(.delta_net));
        errdefer gpa.free(deltas);
        var made: usize = 0;
        errdefer for (deltas[0..made]) |s| s.free(gpa);
        for (deltas) |*s| {
            s.* = try .alloc(gpa, .fromConfig(config), width);
            made += 1;
        }
        return .{ .gpa = gpa, .deltas = deltas, .table = try .init(gpa, &model.ngram) };
    }

    pub fn free(self: *Spare) void {
        self.table.deinit(self.gpa);
        for (self.deltas) |s| s.free(self.gpa);
        self.gpa.free(self.deltas);
        self.* = undefined;
    }
};

/// The hyper connections with 8 bit weights in host memory. The host reads them faster than the trips
/// to the cards take.
pub const HostHyper = struct {
    gpa: std.mem.Allocator,
    /// The connection before the token mixer and the one before the experts.
    layers: [][2]hyper.Packed,
    mixer: hyper.Packed,

    /// A pass with more rows uses the matrices of the checkpoint.
    pub const most_rows = max_rows;

    /// The norms of the weights must outlive the result.
    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, config: Config, layers: []const loader.Layer, mixer: loader.MixerWeights) Error!HostHyper {
        const shape: hyper.Shape = .fromConfig(config);
        const list = try gpa.alloc([2]hyper.Packed, layers.len);
        errdefer gpa.free(list);
        var made: usize = 0;
        errdefer for (list[0..made]) |*pair| for (pair) |*p| p.free(gpa);
        for (list, layers) |*pair, *layer| {
            pair[0] = try .alloc(gpa, exec, shape, layer.attn_hyper);
            errdefer pair[0].free(gpa);
            pair[1] = try .alloc(gpa, exec, shape, layer.mlp_hyper);
            made += 1;
        }
        // Two planes for the activations cost twice the time with several rows, and the weights
        // have the larger error.
        for (list) |*pair| for (pair) |*p| {
            p.act_planes = 1;
        };
        return .{ .gpa = gpa, .layers = list, .mixer = try .allocMixer(gpa, exec, shape, mixer) };
    }

    pub fn free(self: *HostHyper) void {
        self.mixer.free(self.gpa);
        for (self.layers) |*pair| for (pair) |*p| p.free(self.gpa);
        self.gpa.free(self.layers);
        self.* = undefined;
    }
};

/// The parts that `Batch.spent` times.
pub const Part = enum { table, hyper, delta_net, attention, experts, head };

/// Room for the rows of one pass.
pub const Batch = struct {
    gpa: std.mem.Allocator,
    /// The most rows in one pass, the slab.
    width: usize,
    /// The rows that one call of the parts besides the experts takes.
    block: usize,
    /// The rows that one call of a matrix product takes in a pass that reads a slab, a multiple of
    /// `block` up to `width`. At `block` the pass takes every block through all steps in turn.
    project: usize,
    /// The most rows that one call of the experts takes. When it is at least the rows of a pass that
    /// has more than `block` rows, the experts of the pass are one call, else one for each block.
    experts_rows: usize,
    /// The four streams of each row, and after a pass the residual before the last mixer.
    residual: [][]f32,
    /// The layer that the n-gram table comes before.
    table_layer: usize,
    xs: [][]f32,
    ys: [][]f32,
    inject: [][]f32,
    residual_in: [][]const f32,
    xs_in: [][]const f32,
    ys_in: [][]const f32,
    inject_in: [][]const f32,
    scratch: gemv.BatchScratch,
    table: ngram.Scratch,
    /// When set, passes ask it for the pages of the table rows before they need them.
    prefetch: ?*Prefetch = null,
    hyper: hyper.Batch,
    /// When set, passes with few rows read the hyper connections from it.
    host_hyper: ?*const HostHyper = null,
    /// When set, passes of `card_hyper_rows` rows and more run the hyper connections of the layers on
    /// it. When it has the delta nets, passes over one text run them there too, and when it has the
    /// experts, those take their inputs from there.
    cards: ?card_hyper.CardHyper = null,
    /// When set, passes of few rows of one chat run their delta nets on `cards` too, and the cards keep
    /// the states of this chat between passes.
    card_chat: ?*CardChat = null,
    delta_net: delta_net.Batch,
    attention: attention.Batch,
    experts: experts.Batch,
    /// For a pass whose experts take their inputs from the cards.
    slab_experts: experts.SlabBatch,
    /// The scores of each row, for `forwardRowsScored`. Null until `allocScores`.
    scores: ?[][]f32 = null,
    spent: [@typeInfo(Part).@"enum".field_names.len]u64 = @splat(0),

    /// `max_ctx` is the longest state that a pass may see. A pass has up to `width` rows, at most
    /// `max_slab`.
    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, model: *const loader.Model, config: Config, width: usize, max_ctx: usize) Error!Batch {
        return allocProject(gpa, exec, model, config, width, max_ctx, @min(width, max_rows));
    }

    /// `alloc` with matrix products of `project` rows. It is a multiple of 32, or the width when that
    /// has fewer rows, and at most `width` and `max_project`.
    pub fn allocProject(gpa: std.mem.Allocator, exec: *const Context, model: *const loader.Model, config: Config, width: usize, max_ctx: usize, project: usize) Error!Batch {
        if (width == 0 or width > max_slab) return error.Malformed;
        const block = @min(width, max_rows);
        if (project < block or project > @min(width, max_project) or project % block != 0) return error.Malformed;
        const hidden: usize = config.hidden;
        const flat = config.residualWidth();
        const hyper_shape: hyper.Shape = .fromConfig(config);
        const delta_shape: delta_net.Shape = .fromConfig(config);
        const attention_shape: attention.Shape = .fromConfig(config);
        const experts_shape: experts.Shape = .fromConfig(config);
        const widest = @max(@max(hyper_shape.scratchCols(), delta_shape.scratchCols()), @max(attention_shape.scratchCols(), experts_shape.scratchCols()));

        var self: Batch = undefined;
        self.gpa = gpa;
        self.width = width;
        self.block = block;
        self.project = project;
        self.experts_rows = block;
        self.spent = @splat(0);
        self.scores = null;
        self.table_layer = config.ngram.layer;
        self.host_hyper = null;
        self.cards = null;
        self.card_chat = null;
        self.prefetch = null;
        self.residual = try rows(gpa, width, flat);
        errdefer freeRows(gpa, self.residual);
        self.xs = try rows(gpa, width, hidden);
        errdefer freeRows(gpa, self.xs);
        self.ys = try rows(gpa, width, hidden);
        errdefer freeRows(gpa, self.ys);
        self.inject = try rows(gpa, width, config.streams);
        errdefer freeRows(gpa, self.inject);
        self.residual_in = try views(gpa, self.residual);
        errdefer gpa.free(self.residual_in);
        self.xs_in = try views(gpa, self.xs);
        errdefer gpa.free(self.xs_in);
        self.ys_in = try views(gpa, self.ys);
        errdefer gpa.free(self.ys_in);
        self.inject_in = try views(gpa, self.inject);
        errdefer gpa.free(self.inject_in);
        self.scratch = try .alloc(gpa, exec, project, widest);
        errdefer self.scratch.free(gpa);
        self.table = try .alloc(gpa, exec, &model.ngram, block);
        errdefer self.table.deinit(gpa);
        self.hyper = try .alloc(gpa, hyper_shape, block);
        errdefer self.hyper.free(gpa);
        self.delta_net = try .allocProject(gpa, delta_shape, block, project);
        errdefer self.delta_net.free(gpa);
        self.attention = try .allocProject(gpa, attention_shape, block, project, max_ctx, exec.workers());
        errdefer self.attention.free(gpa);
        self.experts = try .alloc(gpa, experts_shape, width);
        errdefer self.experts.free(gpa);
        self.slab_experts = try .alloc(gpa, experts_shape, width);
        self.experts.project = project;
        return self;
    }

    /// Makes room for the scores of every row, a vocabulary each.
    pub fn allocScores(self: *Batch, vocab: usize) error{OutOfMemory}!void {
        if (self.scores != null) return;
        self.scores = try rows(self.gpa, self.block, vocab);
    }

    pub fn free(self: *Batch) void {
        const gpa = self.gpa;
        if (self.scores) |list| freeRows(gpa, list);
        self.slab_experts.free(gpa);
        self.experts.free(gpa);
        self.attention.free(gpa);
        self.delta_net.free(gpa);
        self.hyper.free(gpa);
        self.table.deinit(gpa);
        self.scratch.free(gpa);
        inline for (.{ "inject_in", "ys_in", "xs_in", "residual_in" }) |name| gpa.free(@field(self, name));
        inline for (.{ "inject", "ys", "xs", "residual" }) |name| freeRows(gpa, @field(self, name));
        self.* = undefined;
    }

    /// The cards for a pass of `n` rows, or null when it runs on the host.
    fn cardsFor(self: *const Batch, n: usize) ?card_hyper.CardHyper {
        const c = self.cards orelse return null;
        return if (n >= card_hyper_rows and n <= c.most_rows) c else null;
    }

    fn lap(self: *Batch, part: Part, at: *u64) void {
        const now = profile.now();
        self.spent[@backingInt(part)] += now - at.*;
        at.* = now;
    }

    fn views(gpa: std.mem.Allocator, list: [][]f32) error{OutOfMemory}![][]const f32 {
        const out = try gpa.alloc([]const f32, list.len);
        for (out, list) |*view, row| view.* = row;
        return out;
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
        for (list) |row| gpa.free(row);
        gpa.free(list);
    }
};

/// Writes the embedding of `token` to `out`, which holds one stream.
pub fn embedRow(out: []f32, model: *const loader.Model, token: u32) Error!void {
    const t = model.embed;
    if (token >= t.dims[0]) return error.Malformed;
    const hidden: usize = @intCast(t.dims[1]);
    if (out.len != hidden) return error.Malformed;
    const row = t.data[@as(usize, token) * hidden * 2 ..][0 .. hidden * 2];
    augur_weights.quant.dequantize(.bf16, row, out) catch return error.Malformed;
}

/// Writes the embedding of `token` to each stream of `out`.
fn embed(out: []f32, model: *const loader.Model, token: u32) Error!void {
    const hidden: usize = @intCast(model.embed.dims[1]);
    try embedRow(out[0..hidden], model, token);
    var at = hidden;
    while (at < out.len) : (at += hidden) @memcpy(out[at..][0..hidden], out[0..hidden]);
}

/// Feeds the token of each row to the chat of the row. A chat gets the scores of its last row with
/// `wanted`. With `spares`, one for each row, `keep` can take back tokens of the pass.
pub fn forwardRows(
    exec: *const Context,
    batch: *Batch,
    states: []const *State,
    spares: ?[]const *Spare,
    model: *const loader.Model,
    tokens: []const u32,
    wanted: []const bool,
) Error!void {
    return run(exec, batch, states, spares, model, tokens, wanted, false, .{});
}

/// `forwardRows` that gives the scores of every wanted row to `batch.scores` and leaves the scores
/// of the states alone. `allocScores` must have been called.
pub fn forwardRowsScored(
    exec: *const Context,
    batch: *Batch,
    states: []const *State,
    spares: ?[]const *Spare,
    model: *const loader.Model,
    tokens: []const u32,
    wanted: []const bool,
) Error!void {
    if (batch.scores == null) return error.Malformed;
    return run(exec, batch, states, spares, model, tokens, wanted, true, .{});
}

/// What the pass before and the pass after have to do with the text of a pass.
const Stretch = struct {
    /// The pass before took the tokens before these, with nothing between.
    goes_on: bool = false,
    /// The next pass takes the tokens after these on the cards, with nothing between.
    stays: bool = false,
};

/// The slices of one pass that the steps of a block of rows use.
const Pass = struct {
    exec: *const Context,
    batch: *Batch,
    states: []const *State,
    spares: ?[]const *Spare,
    model: *const loader.Model,
    tokens: []const u32,
    host: ?*const HostHyper,
    residual: [][]f32,
    residual_in: [][]const f32,
    xs: [][]f32,
    xs_in: [][]const f32,
    ys: [][]f32,
    clock: u64,
    /// Set when the delta nets of this pass run there.
    chat: ?*CardChat = null,

    fn update(p: *Pass, at: usize, m: usize) hyper.Update {
        return .{ .res = p.residual[at..][0..m], .ys = p.batch.ys_in[at..][0..m], .gain = p.batch.inject_in[at..][0..m] };
    }

    /// Adds the rows of the n-gram table to the residual of the rows `at` to `at + m - 1`.
    fn addTable(p: *Pass, at: usize, m: usize) Error!void {
        var tables: [max_rows]*ngram.State = undefined;
        for (p.states[at..][0..m], tables[0..m]) |state, *table| table.* = &state.table;
        try ngram.stepRows(p.exec, &p.model.ngram, tables[0..m], p.tokens[at..][0..m], p.residual[at..][0..m], &p.batch.table);
    }

    /// The table, and the hyper connection before the token mixer, for the rows `at` to `at + m - 1`.
    /// `owed` is whether the write of the layer before is still to do.
    fn readFirst(p: *Pass, l: usize, at: usize, m: usize, owed: bool) Error!void {
        const batch = p.batch;
        const exec = p.exec;
        const layer = &p.model.layers[l];
        const residual_in = p.residual_in[at..][0..m];
        const xs = p.xs[at..][0..m];
        if (l == batch.table_layer) try p.addTable(at, m);
        batch.lap(.table, &p.clock);
        if (owed) {
            try hyper.writeRead(exec, &batch.hyper, &p.host.?.layers[l][0], p.update(at, m), xs, batch.inject[at..][0..m]);
        } else {
            try hyper.readWith(exec, batch.scratch, &batch.hyper, layer.attn_hyper, if (p.host) |h| &h.layers[l][0] else null, residual_in, xs, batch.inject[at..][0..m]);
        }
        batch.lap(.hyper, &p.clock);
    }

    /// The token mixer of layer `l` for the rows `at` to `at + m - 1`.
    fn mix(p: *Pass, l: usize, at: usize, m: usize, delta_slot: usize) Error!void {
        const batch = p.batch;
        const exec = p.exec;
        const states = p.states[at..][0..m];
        const xs_in = p.xs_in[at..][0..m];
        const ys = p.ys[at..][0..m];
        switch (p.model.layers[l].token_mixer) {
            .delta_net => |w| {
                if (p.chat) |chat| {
                    try chat.step(exec, delta_slot, xs_in, ys);
                    return batch.lap(.delta_net, &p.clock);
                }
                var mixers: [max_rows]*delta_net.State = undefined;
                for (states, mixers[0..m]) |state, *mixer| mixer.* = &state.mixers[l].delta_net;
                if (p.spares) |list| {
                    var held: [max_rows]*delta_net.Spare = undefined;
                    for (list[at..][0..m], held[0..m]) |spare, *to| to.* = &spare.deltas[delta_slot];
                    try delta_net.verifyRows(exec, batch.scratch, mixers[0..m], held[0..m], &batch.delta_net, w, xs_in, ys);
                } else try delta_net.stepRows(exec, batch.scratch, mixers[0..m], &batch.delta_net, w, xs_in, ys);
                batch.lap(.delta_net, &p.clock);
            },
            .attention => |w| {
                var mixers: [max_rows]*attention.State = undefined;
                for (states, mixers[0..m]) |state, *mixer| mixer.* = &state.mixers[l].attention;
                try attention.stepRows(exec, batch.scratch, mixers[0..m], &batch.attention, w, xs_in, ys);
                batch.lap(.attention, &p.clock);
            },
        }
    }

    /// The write of the token mixer, and the hyper connection before the experts, for the rows
    /// `at` to `at + m - 1`.
    fn readSecond(p: *Pass, l: usize, at: usize, m: usize) Error!void {
        const batch = p.batch;
        const exec = p.exec;
        const layer = &p.model.layers[l];
        if (p.host) |h| {
            try hyper.writeRead(exec, &batch.hyper, &h.layers[l][1], p.update(at, m), p.xs[at..][0..m], batch.inject[at..][0..m]);
        } else {
            try hyper.write(exec, batch.hyper.shape, p.residual[at..][0..m], batch.ys_in[at..][0..m], batch.inject_in[at..][0..m]);
            try hyper.read(exec, batch.scratch, &batch.hyper, layer.mlp_hyper, p.residual_in[at..][0..m], p.xs[at..][0..m], batch.inject[at..][0..m]);
        }
        batch.lap(.hyper, &p.clock);
    }

    /// The steps of layer `l` for the rows `at` to `at + m - 1` up to the experts. `owed` is whether
    /// the write of the layer before is still to do.
    fn before(p: *Pass, l: usize, at: usize, m: usize, owed: bool, delta_slot: usize) Error!void {
        try p.readFirst(l, at, m, owed);
        try p.mix(l, at, m, delta_slot);
        try p.readSecond(l, at, m);
    }

    /// `before` for `rows` rows that the projections take in one call, `block` rows at a time for
    /// the rest. Every step of a row reads its own row and the state of its chat only, and the
    /// blocks go through the steps that keep a state in the same order as `before` runs them, so
    /// the result is the one of `before` for each block.
    fn beforeWide(p: *Pass, l: usize, at: usize, rows: usize, owed: bool) Error!void {
        const block = p.batch.block;
        var b: usize = 0;
        while (b < rows) : (b += block) try p.readFirst(l, at + b, @min(block, rows - b), owed);
        try p.mixWide(l, at, rows);
        b = 0;
        while (b < rows) : (b += block) try p.readSecond(l, at + b, @min(block, rows - b));
    }

    /// `mix` for up to `Batch.project` rows, with one call for each projection.
    fn mixWide(p: *Pass, l: usize, at: usize, rows: usize) Error!void {
        const batch = p.batch;
        const block = batch.block;
        var b: usize = 0;
        const states = p.states[at..][0..rows];
        const xs_in = p.xs_in[at..][0..rows];
        const ys = p.ys[at..][0..rows];
        switch (p.model.layers[l].token_mixer) {
            .delta_net => |w| {
                try delta_net.projectIn(p.exec, batch.scratch, &batch.delta_net, w, xs_in);
                while (b < rows) : (b += block) {
                    const m = @min(block, rows - b);
                    var mixers: [max_rows]*delta_net.State = undefined;
                    for (states[b..][0..m], mixers[0..m]) |state, *mixer| mixer.* = &state.mixers[l].delta_net;
                    try delta_net.stepCore(p.exec, mixers[0..m], &batch.delta_net, w, b);
                }
                try delta_net.projectOut(p.exec, batch.scratch, &batch.delta_net, w, ys);
                batch.lap(.delta_net, &p.clock);
            },
            .attention => |w| {
                try attention.projectIn(p.exec, batch.scratch, &batch.attention, w, xs_in);
                while (b < rows) : (b += block) {
                    const m = @min(block, rows - b);
                    var mixers: [max_rows]*attention.State = undefined;
                    for (states[b..][0..m], mixers[0..m]) |state, *mixer| mixer.* = &state.mixers[l].attention;
                    try attention.stepCore(p.exec, mixers[0..m], &batch.attention, w, b);
                }
                try attention.projectOut(p.exec, batch.scratch, &batch.attention, w, ys);
                batch.lap(.attention, &p.clock);
            },
        }
    }

    /// The experts of layer `l` for the rows `at` to `at + m - 1`.
    fn mixExperts(p: *Pass, l: usize, at: usize, m: usize) Error!void {
        try experts.stepRows(p.exec, p.batch.scratch, &p.batch.experts, &p.model.layers[l].experts, p.xs_in[at..][0..m], p.ys[at..][0..m]);
        p.batch.lap(.experts, &p.clock);
    }

    /// The write of the experts of the rows `at` to `at + m - 1` into the residual.
    fn after(p: *Pass, at: usize, m: usize) Error!void {
        const batch = p.batch;
        try hyper.write(p.exec, batch.hyper.shape, p.residual[at..][0..m], batch.ys_in[at..][0..m], batch.inject_in[at..][0..m]);
        batch.lap(.hyper, &p.clock);
    }

    /// All layers with the residual on the cards. The write of a block and the read of the next one
    /// are one step. The n-gram table is on the host, so the residual goes there and back before its
    /// layer. At the end the host has the residual. `text` is the state of all rows when the delta nets
    /// run on the cards too. They then load its states, unless the pass before left them there, and
    /// give them back, unless the next pass goes on. With `Batch.card_chat` they stay there.
    fn runCards(p: *Pass, cards: card_hyper.CardHyper, text: ?*State, stays: bool) Error!void {
        const batch = p.batch;
        const n = p.residual.len;
        const ys = batch.ys_in[0..n];
        // One call takes the experts of the slab, or each call takes a block.
        const together = if (batch.experts_rows >= n) n else batch.block;
        const experts_there = cards.vtable.experts != null and together == n;
        batch.lap(.table, &p.clock);
        try cards.open(n);
        defer cards.close();
        const chat = if (text != null) batch.card_chat else null;
        const copy: u1 = if (chat) |c| c.base else 0;
        const loads = if (text) |state| !state.behind and state.chat == null else false;
        if (text) |state| state.behind = true;
        var delta_slot: usize = 0;
        var on_host = true;
        for (0..p.model.layers.len) |l| {
            if (l == batch.table_layer) {
                if (!on_host) try p.stepCards(cards, .{ .write = ys, .store = p.residual });
                on_host = true;
                var at: usize = 0;
                while (at < n) : (at += batch.block) try p.addTable(at, @min(batch.block, n - at));
                batch.lap(.table, &p.clock);
            }
            const there: ?*delta_net.State = if (text) |state| switch (state.mixers[l]) {
                .delta_net => |*s| s,
                .attention => null,
            } else null;
            const first: card_hyper.Read = .{ .index = card_hyper.indexOf(l, .mixer), .xs = if (there == null) p.xs else &.{} };
            try p.stepCards(cards, if (on_host) .{ .load = p.residual_in, .read = first } else .{ .write = ys, .read = first });
            on_host = false;
            const second: card_hyper.Read = .{ .index = card_hyper.indexOf(l, .experts), .xs = if (experts_there) &.{} else p.xs };
            var at: usize = 0;
            if (there) |s| {
                if (loads) s.settleWith(p.exec);
                try cards.delta(p.exec, .{ .index = delta_slot, .load = if (loads) s else null, .store = if (stays or chat != null) null else s, .copy = copy });
                batch.lap(.delta_net, &p.clock);
                delta_slot += 1;
                try p.stepCards(cards, .{ .write_delta = true, .read = second });
            } else {
                while (at < n) : (at += batch.project) try p.mixWide(l, at, @min(batch.project, n - at));
                try p.stepCards(cards, .{ .write = ys, .read = second });
            }
            if (experts_there) {
                try experts.stepCards(p.exec, &batch.experts, &batch.slab_experts, cards, &p.model.layers[l].experts, p.ys);
                batch.lap(.experts, &p.clock);
                continue;
            }
            at = 0;
            while (at < n) : (at += together) try p.mixExperts(l, at, @min(together, n - at));
        }
        try p.stepCards(cards, .{ .write = ys, .store = p.residual });
        if (text) |state| state.behind = stays and chat == null;
        if (chat) |c| c.adopt(text.?);
    }

    fn stepCards(p: *Pass, cards: card_hyper.CardHyper, todo: card_hyper.Step) Error!void {
        try cards.step(p.exec, todo);
        p.batch.lap(.hyper, &p.clock);
    }

    /// All layers with the residual on the host.
    fn runHost(p: *Pass, wide: bool, whole: bool) Error!void {
        const n = p.residual.len;
        const block = p.batch.block;
        // The write after the experts goes with the next read when nothing comes between them.
        var owed = false;
        var delta_slot: usize = 0;
        for (p.model.layers, 0..) |*layer, l| {
            const next_owed = p.host != null and l + 1 < p.model.layers.len and l + 1 != p.batch.table_layer;
            var at: usize = 0;
            while (at < n) {
                const rows = if (wide) @min(p.batch.project, n - at) else @min(block, n - at);
                if (wide) try p.beforeWide(l, at, rows, owed) else try p.before(l, at, rows, owed, delta_slot);
                if (!whole) {
                    var b: usize = 0;
                    while (b < rows) : (b += block) {
                        const m = @min(block, rows - b);
                        try p.mixExperts(l, at + b, m);
                        if (!next_owed) try p.after(at + b, m);
                    }
                }
                at += rows;
            }
            if (whole) {
                try p.mixExperts(l, 0, n);
                if (!next_owed) {
                    at = 0;
                    while (at < n) : (at += block) try p.after(at, @min(block, n - at));
                }
            }
            owed = next_owed;
            if (layer.token_mixer == .delta_net) delta_slot += 1;
        }
    }
};

fn run(
    exec: *const Context,
    batch: *Batch,
    states: []const *State,
    spares: ?[]const *Spare,
    model: *const loader.Model,
    tokens: []const u32,
    wanted: []const bool,
    per_row: bool,
    stretch: Stretch,
) Error!void {
    const n = states.len;
    if (n == 0 or n > batch.width or tokens.len != n or wanted.len != n) return error.Malformed;
    // Rows of one chat in a pass that drafts and takes tokens back, and the scores of each row, are
    // for a block.
    if ((spares != null or per_row) and n > batch.block) return error.Malformed;
    const cards = batch.cardsFor(n);
    // The cards keep the state of one text.
    const text: ?*State = if (cards) |c| (if (c.hasDeltas() and std.mem.allEqual(*State, states, states[0])) states[0] else null) else null;
    for (states) |state| if (state.behind and !(stretch.goes_on and text != null)) return error.Malformed;
    if (batch.cards == null or batch.card_chat == null) for (states) |state| if (state.chat != null) return error.Malformed;
    if (spares) |list| {
        if (list.len != n) return error.Malformed;
        for (states, list, 0..) |state, spare, t| {
            if (t == 0 or states[t - 1] != state) {
                spare.start = state.pos;
                spare.count = 0;
                spare.table.copyFrom(&state.table);
            }
            spare.tokens[spare.count] = tokens[t];
            spare.count += 1;
        }
    }
    if (batch.prefetch) |p| {
        var ahead: ngram.History = undefined;
        for (states, tokens, 0..) |state, token, t| {
            if (t == 0 or states[t - 1] != state) ahead = state.table.history;
            p.ask(ahead, token);
            ahead.push(token);
        }
        p.kick();
    }
    const clock = profile.now();
    for (tokens, batch.residual[0..n]) |token, residual| try embed(residual, model, token);

    const block = batch.block;
    // With more rows than a block, the experts of all rows can be one call, so each expert is read once.
    const whole = n > block and batch.experts_rows >= n;
    var pass: Pass = .{
        .exec = exec,
        .batch = batch,
        .states = states,
        .spares = spares,
        .model = model,
        .tokens = tokens,
        .host = batch.host_hyper,
        .residual = batch.residual[0..n],
        .residual_in = batch.residual_in[0..n],
        .xs = batch.xs[0..n],
        .xs_in = batch.xs_in[0..n],
        .ys = batch.ys[0..n],
        .clock = clock,
    };
    // Rows that the projections take together. A pass of one block or less, or one that takes back
    // tokens, runs every block through all steps in turn.
    const wide = batch.project > block and n > block and spares == null and !per_row;
    const chat = if (batch.cards != null) batch.card_chat else null;
    if (chat) |c| {
        if (try c.prepare(exec, states, if (text != null) .slab else if (cards == null and n <= block) .few else .host)) pass.chat = c;
        batch.lap(.delta_net, &pass.clock);
    }
    errdefer if (chat) |c| if (c.state == states[0]) c.fail();
    if (cards) |c| try pass.runCards(c, text, stretch.stays) else try pass.runHost(wide, whole);
    if (pass.chat) |c| c.finish(n);
    for (states) |state| state.pos += 1;

    var last: [max_slab][]const f32 = undefined;
    var mixed: [max_slab][]f32 = undefined;
    var mixed_in: [max_slab][]const f32 = undefined;
    var scores: [max_slab][]f32 = undefined;
    var held: usize = 0;
    for (wanted, 0..) |want, t| if (want) {
        last[held] = batch.residual_in[t];
        mixed[held] = batch.xs[t];
        mixed_in[held] = batch.xs_in[t];
        scores[held] = if (per_row) batch.scores.?[t] else states[t].logits;
        held += 1;
    };
    var from: usize = 0;
    while (from < held) : (from += block) {
        const m = @min(block, held - from);
        try hyper.readMixerWith(exec, batch.scratch, &batch.hyper, model.mixer, if (batch.host_hyper) |h| &h.mixer else null, last[from..][0..m], mixed[from..][0..m]);
        try gemv.projectBatchMany(exec, &.{.{ .outs = scores[from..][0..m], .tensor = model.lm_head, .xs = mixed_in[from..][0..m] }}, batch.scratch);
    }
    batch.lap(.head, &pass.clock);
}

/// Feeds a text, `batch.width` tokens at a time. `state` holds the scores of its last token.
pub fn prefill(exec: *const Context, batch: *Batch, state: *State, model: *const loader.Model, tokens: []const u32) Error!void {
    var ahead = state.table.history;
    if (batch.prefetch) |p| p.request(&ahead, tokens[0..@min(batch.width, tokens.len)]);
    var at: usize = 0;
    while (at < tokens.len) {
        const n = @min(batch.width, tokens.len - at);
        if (batch.prefetch) |p| p.request(&ahead, tokens[at + n ..][0..@min(batch.width, tokens.len - at - n)]);
        at += try readPart(exec, batch, state, model, tokens, at);
    }
}

/// Reads the next `batch.width` tokens of a text from token `at` on, and returns how many there were.
/// The calls for a text start at zero and take all of it, and no other pass runs between them. The
/// delta nets can stay on the cards from the first call to the last one, so `state` is complete only
/// after that one.
pub fn readPart(exec: *const Context, batch: *Batch, state: *State, model: *const loader.Model, tokens: []const u32, at: usize) Error!usize {
    const n = @min(batch.width, tokens.len - at);
    const states: [max_slab]*State = @splat(state);
    var wanted: [max_slab]bool = @splat(false);
    wanted[n - 1] = at + n == tokens.len;
    const next = batch.cardsFor(@min(batch.width, tokens.len - at - n));
    const stretch: Stretch = .{ .goes_on = at != 0, .stays = if (next) |c| c.hasDeltas() else false };
    try run(exec, batch, states[0..n], null, model, tokens[at..][0..n], wanted[0..n], false, stretch);
    return n;
}

/// Makes the state the one after the first `k` of the tokens that its last pass with `spare` had.
/// `k` is at least one. The scores in the state do not change.
pub fn keep(state: *State, spare: *Spare, k: usize) void {
    std.debug.assert(k >= 1 and k <= spare.count);
    var slot: usize = 0;
    for (state.mixers) |*mixer| switch (mixer.*) {
        .delta_net => |*s| {
            if (state.chat == null) delta_net.keep(s, &spare.deltas[slot], k);
            slot += 1;
        },
        .attention => |*s| s.truncate(spare.start + k),
    };
    if (state.chat) |chat| chat.keep(k);
    state.table.keep(&spare.table, spare.tokens[0..k], spare.count);
    state.pos = spare.start + k;
}
