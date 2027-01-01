const std = @import("std");
const augur_weights = @import("augur-weights");
const ops = @import("ops.zig");
const block = @import("block.zig");
const kda = @import("kda.zig");
const mla = @import("mla.zig");
const indexer = @import("indexer.zig");
const mhc = @import("mhc.zig");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const profile = @import("profile.zig");
const batch = @import("batch.zig");

const Tensor = augur_weights.Tensor;
const quant = augur_weights.quant;

pub const Error = augur_weights.Error || error{Full};

pub const Shape = struct {
    streams: u32,
    hidden: u32,
    vocab: u32,
    // Used ahead of KDA, MLA and the FFN sublayers, everywhere ops.rmsNorm runs
    // on an ordinary activation.
    norm_eps: f32,
    // Used only inside the hyperconnection combinator and for the model's
    // final norm before the lm head.
    rms_eps: f32,
    hc_eps: f32,
    post_mult: f32,
    sinkhorn_repeat: u32,

    fn mhcShape(self: Shape) mhc.Shape {
        return .{
            .hidden = self.hidden,
            .streams = self.streams,
            .rms_eps = self.rms_eps,
            .hc_eps = self.hc_eps,
            .post_mult = self.post_mult,
            .sinkhorn_repeat = self.sinkhorn_repeat,
        };
    }
};

pub const Attention = union(enum) {
    kda: struct { shape: kda.Shape, weights: kda.Weights },
    mla: struct {
        shape: mla.Shape,
        weights: mla.Weights,
        index_shape: indexer.Shape,
        index_weights: indexer.Weights,
        w_q_a: Tensor,
        ln_q_a: []const f32,
    },
};

pub const Mlp = union(enum) {
    dense: struct { weights: block.DenseFfn, params: block.FfnParams },
    sparse: struct { weights: block.SparseFfn, params: block.MoeParams },
};

pub const Layer = struct {
    attn_norm: []const f32,
    attn: Attention,
    mlp: Mlp,
    hc_attn: mhc.Weights,
    hc_ffn: mhc.Weights,
};

pub const Weights = struct {
    embed: Tensor,
    layers: []const Layer,
    final_norm: []const f32,
    lm_head: Tensor,
};

const AttnState = union(enum) {
    kda: kda.State,
    mla: struct {
        mla: mla.State,
        indexer: indexer.State,
        q_a: []f32,
        scratch: []f32,
        selected: []i32,
    },

    fn free(self: AttnState, allocator: std.mem.Allocator) void {
        switch (self) {
            .kda => |s| s.free(allocator),
            .mla => |s| {
                s.mla.free(allocator);
                s.indexer.free(allocator);
                allocator.free(s.q_a);
                allocator.free(s.scratch);
                allocator.free(s.selected);
            },
        }
    }

    fn reset(self: *AttnState) void {
        switch (self.*) {
            .kda => |*s| s.reset(),
            .mla => |*s| {
                s.mla.reset();
                s.indexer.reset();
            },
        }
    }
};

const MlpState = union(enum) {
    dense: block.Scratch,
    sparse: block.SparseScratch,

    fn free(self: MlpState, allocator: std.mem.Allocator) void {
        switch (self) {
            .dense => |s| s.free(allocator),
            .sparse => |s| s.free(allocator),
        }
    }
};

const LayerState = struct {
    mhc: mhc.State,
    attn: AttnState,
    mlp: MlpState,

    fn free(self: LayerState, allocator: std.mem.Allocator) void {
        self.mhc.free(allocator);
        self.attn.free(allocator);
        self.mlp.free(allocator);
    }

    fn reset(self: *LayerState) void {
        self.attn.reset();
    }
};

pub const State = struct {
    allocator: std.mem.Allocator,
    /// What it points at must outlive the state.
    exec: Context,
    residual_a: []f32,
    residual_b: []f32,
    a_active: bool,
    attn_h: []f32,
    head_scratch: []f32,
    attn_out: []f32,
    mlp_out: []f32,
    x: []f32,
    pre_norm: []f32,
    logits: []f32,
    layers: []LayerState,
    options: gemv_mod.Options = .{},

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, shape: Shape, weights: Weights, max_seq: u32) Error!State {
        if (shape.streams == 0 or shape.hidden == 0 or weights.layers.len == 0) {
            return error.Malformed;
        }

        const hidden = @as(usize, shape.hidden);
        const nh = std.math.mul(usize, @as(usize, shape.streams), hidden) catch return error.Malformed;

        const residual_a = try allocator.alloc(f32, nh);
        errdefer allocator.free(residual_a);
        const residual_b = try allocator.alloc(f32, nh);
        errdefer allocator.free(residual_b);
        const attn_h = try allocator.alloc(f32, hidden);
        errdefer allocator.free(attn_h);
        // The output head is the widest matrix in the model, so it has to hold a scratch
        // row per worker. A buffer only one row wide makes `gemv` drop back to one thread.
        const head_scratch = try allocator.alloc(f32, gemv_mod.scratchLen(exec, hidden));
        errdefer allocator.free(head_scratch);
        const attn_out = try allocator.alloc(f32, hidden);
        errdefer allocator.free(attn_out);
        const mlp_out = try allocator.alloc(f32, hidden);
        errdefer allocator.free(mlp_out);
        const x = try allocator.alloc(f32, hidden);
        errdefer allocator.free(x);
        // The residual as the stack leaves it, before the final norm. The language head wants
        // the normed form and the next token prediction head wants this one.
        const pre_norm = try allocator.alloc(f32, hidden);
        errdefer allocator.free(pre_norm);
        const logits = try allocator.alloc(f32, shape.vocab);
        errdefer allocator.free(logits);

        const layers = try allocator.alloc(LayerState, weights.layers.len);
        errdefer allocator.free(layers);

        var built: usize = 0;
        errdefer for (layers[0..built]) |layer_state| layer_state.free(allocator);

        for (weights.layers, 0..) |layer, i| {
            const mhc_state = try mhc.State.alloc(allocator, exec, shape.mhcShape());
            errdefer mhc_state.free(allocator);

            const attn_state: AttnState = switch (layer.attn) {
                .kda => |k| .{ .kda = try kda.State.alloc(allocator, exec, k.shape) },
                .mla => |m| blk: {
                    var mla_state = try mla.State.alloc(allocator, exec, m.shape, max_seq);
                    errdefer mla_state.free(allocator);
                    var index_state = try indexer.State.alloc(allocator, exec, m.index_shape, max_seq);
                    errdefer index_state.free(allocator);
                    const q_a = try allocator.alloc(f32, m.shape.q_lora_rank);
                    errdefer allocator.free(q_a);
                    const scratch = try allocator.alloc(f32, gemv_mod.scratchLen(exec, hidden));
                    errdefer allocator.free(scratch);
                    const picks = std.math.mul(usize, index_state.select_k, index_state.kpool) catch return error.Malformed;
                    const selected_width = std.math.add(usize, index_state.kpool - 1, picks) catch return error.Malformed;
                    const selected = try allocator.alloc(i32, selected_width);
                    errdefer allocator.free(selected);
                    break :blk .{ .mla = .{
                        .mla = mla_state,
                        .indexer = index_state,
                        .q_a = q_a,
                        .scratch = scratch,
                        .selected = selected,
                    } };
                },
            };
            errdefer attn_state.free(allocator);

            const mlp_state: MlpState = switch (layer.mlp) {
                .dense => |d| .{ .dense = try block.Scratch.alloc(allocator, exec, hidden, @intCast(d.weights.gate.dims[0])) },
                .sparse => |s| .{ .sparse = try block.SparseScratch.alloc(
                    allocator,
                    exec,
                    hidden,
                    @intCast(s.weights.gate_exps.dims[1]),
                    @intCast(s.weights.gate_exps.dims[0]),
                    @as(usize, s.params.router.top_k),
                ) },
            };

            layers[i] = .{ .mhc = mhc_state, .attn = attn_state, .mlp = mlp_state };
            built += 1;
        }

        return .{
            .allocator = allocator,
            .exec = exec.*,
            .residual_a = residual_a,
            .residual_b = residual_b,
            .a_active = true,
            .attn_h = attn_h,
            .head_scratch = head_scratch,
            .attn_out = attn_out,
            .mlp_out = mlp_out,
            .x = x,
            .pre_norm = pre_norm,
            .logits = logits,
            .layers = layers,
        };
    }

    pub fn free(self: State, allocator: std.mem.Allocator) void {
        allocator.free(self.residual_a);
        allocator.free(self.residual_b);
        allocator.free(self.attn_h);
        allocator.free(self.head_scratch);
        allocator.free(self.attn_out);
        allocator.free(self.mlp_out);
        allocator.free(self.x);
        allocator.free(self.pre_norm);
        allocator.free(self.logits);
        for (self.layers) |layer_state| layer_state.free(allocator);
        allocator.free(self.layers);
    }

    /// Set the kernel switches for every layer of this state. A chunk run with this state follows it.
    pub fn setOptions(self: *State, options: gemv_mod.Options) void {
        self.options = options;
        for (self.layers) |*layer| {
            switch (layer.attn) {
                .kda => |*s| s.options = options,
                .mla => {},
            }
            switch (layer.mlp) {
                .dense => |*s| s.options = options,
                .sparse => |*s| s.dense.options = options,
            }
        }
    }

    pub fn usesOptions(self: State, options: gemv_mod.Options) bool {
        if (!std.meta.eql(self.options, options)) return false;
        for (self.layers) |layer| {
            switch (layer.attn) {
                .kda => |s| if (!std.meta.eql(s.options, options)) return false,
                .mla => {},
            }
            const seen = switch (layer.mlp) {
                .dense => |s| s.options,
                .sparse => |s| s.dense.options,
            };
            if (!std.meta.eql(seen, options)) return false;
        }
        return true;
    }

    pub fn reset(self: *State) void {
        self.a_active = true;
        for (self.layers) |*layer_state| layer_state.reset();
    }

    fn current(self: *State) []f32 {
        return if (self.a_active) self.residual_a else self.residual_b;
    }

    fn other(self: *State) []f32 {
        return if (self.a_active) self.residual_b else self.residual_a;
    }

    fn swap(self: *State) void {
        self.a_active = !self.a_active;
    }
};

fn gemv(out: []f32, w: []const f32, rows: usize, cols: usize, x: []const f32) void {
    std.debug.assert(out.len == rows);
    std.debug.assert(w.len == rows * cols);
    std.debug.assert(x.len == cols);

    for (0..rows) |r| {
        var acc: f32 = 0.0;
        for (0..cols) |c| acc += w[r * cols + c] * x[c];
        out[r] = acc;
    }
}

/// One token through the whole stack, ending with the logits that predict the next one.
pub fn forward(state: *State, token: u32, shape: Shape, weights: Weights) Error!void {
    try advance(state, token, shape, weights);
    const at = state.exec.mark();
    try gemv_mod.gemvTensor(&state.exec, state.logits, weights.lm_head, state.x, state.head_scratch);
    state.exec.add(.head, at);
}

/// One token through the stack, stopping before the language head.
///
/// Prefill only needs the logits of the LAST prompt token, and the head is 634 million
/// weights, about a twentieth of what a token reads. Skipping it for the rest of the prompt
/// costs nothing and is the one saving that needs no restructuring.
pub fn advance(state: *State, token: u32, shape: Shape, weights: Weights) Error!void {
    if (token >= shape.vocab) return error.Malformed;

    const hidden = @as(usize, shape.hidden);
    const mhc_shape = shape.mhcShape();

    // The embedding table is a lookup, so only the one row this token needs is unpacked.
    var at = state.exec.mark();
    try embedRow(state.x, weights.embed, token, hidden);
    mhc.expand(state.current(), state.x, shape.streams);
    state.exec.add(.embed, at);

    for (weights.layers, 0..) |layer, i| {
        const layer_state = &state.layers[i];

        at = state.exec.mark();
        try mhc.pre(&state.exec, &layer_state.mhc, state.current(), mhc_shape, layer.hc_attn);
        state.exec.add(.hc_pre, at);

        at = state.exec.mark();
        ops.rmsNorm(state.attn_h, layer_state.mhc.layer_input_debug, layer.attn_norm, shape.norm_eps);
        state.exec.add(.attn_norm, at);

        switch (layer.attn) {
            .kda => |k| {
                at = state.exec.mark();
                try kda.step(&state.exec, state.attn_out, &layer_state.attn.kda, state.attn_h, k.shape, k.weights);
                state.exec.add(.kda, at);
            },
            .mla => |m| {
                at = state.exec.mark();
                const la = &layer_state.attn.mla;
                const idx = &la.indexer;
                if (idx.len >= idx.capacity or la.mla.len >= la.mla.capacity) return error.Malformed;
                const dim: usize = m.index_shape.index_head_dim;
                const start = idx.len * dim;
                const split = try gemv_mod.projectSplit(
                    &state.exec,
                    &.{ la.q_a, la.mla.c_kv_debug, idx.k_history[start..][0..dim], idx.gate_history[start..][0..dim] },
                    &.{ m.w_q_a, m.weights.w_kv_a, m.index_weights.w_k, m.index_weights.w_gate },
                    state.attn_h,
                );
                if (!split) try gemv_mod.gemvTensor(&state.exec, la.q_a, m.w_q_a, state.attn_h, la.scratch);
                ops.rmsNorm(la.q_a, la.q_a, m.ln_q_a, m.shape.eps);

                try (if (split) &indexer.selectProjected else &indexer.selectPositions)(&state.exec, la.selected, idx, state.attn_h, la.q_a, m.index_shape, m.index_weights);
                const same_query = m.w_q_a.data.ptr == m.weights.w_q_a.data.ptr and m.ln_q_a.ptr == m.weights.ln_q_a.ptr and m.w_q_a.quant == m.weights.w_q_a.quant;
                try mla.stepWithProjections(&state.exec, state.attn_out, &la.mla, state.attn_h, m.shape, m.weights, la.selected, if (same_query) la.q_a else null, split);
                state.exec.add(.mla, at);
            },
        }

        at = state.exec.mark();
        mhc.post(state.other(), &layer_state.mhc, state.current(), state.attn_out, mhc_shape);
        state.swap();

        try mhc.pre(&state.exec, &layer_state.mhc, state.current(), mhc_shape, layer.hc_ffn);
        state.exec.add(.hc_post, at);
        const h_ffn = layer_state.mhc.layer_input_debug;

        at = state.exec.mark();
        switch (layer.mlp) {
            .dense => |d| try block.denseFfn(&state.exec, state.mlp_out, h_ffn, d.weights, d.params, layer_state.mlp.dense),
            .sparse => |s| try block.sparseFfn(&state.exec, state.mlp_out, h_ffn, s.weights, s.params, layer_state.mlp.sparse),
        }
        state.exec.add(.ffn, at);

        at = state.exec.mark();
        mhc.post(state.other(), &layer_state.mhc, state.current(), state.mlp_out, mhc_shape);
        state.swap();
        state.exec.add(.hc_post, at);
    }

    mhc.contract(state.pre_norm, state.current(), shape.streams);
    ops.rmsNorm(state.x, state.pre_norm, weights.final_norm, shape.rms_eps);
}

// Echoes the prompt into `out` verbatim, then continues greedily by argmax, one
// forward call per token still needed. The prompt itself still runs through
// forward so the recurrent state and caches reflect it.
pub fn generate(
    out: []u32,
    state: *State,
    prompt: []const u32,
    shape: Shape,
    weights: Weights,
) Error![]u32 {
    if (prompt.len == 0) return error.Malformed;
    if (prompt.len > out.len) return error.Full;

    @memcpy(out[0..prompt.len], prompt);
    for (prompt) |token| try forward(state, token, shape, weights);

    var write_pos = prompt.len;
    while (write_pos < out.len) {
        out[write_pos] = @intCast(ops.argmax(state.logits));
        write_pos += 1;
        if (write_pos < out.len) {
            try forward(state, out[write_pos - 1], shape, weights);
        }
    }

    return out[0..write_pos];
}

// Unpacks one row of a quantized embedding table. The table is `[vocab, hidden]` row
// major, so the row is a contiguous span and nothing else has to be touched.
fn embedRow(out: []f32, table: Tensor, token: u32, hidden: usize) Error!void {
    if (table.rank() != 2) return error.Malformed;
    if (table.dims[1] != hidden) return error.Malformed;
    if (token >= table.dims[0]) return error.Malformed;

    const row_bytes_u64 = try quant.rowBytes(table.quant, hidden);
    const row_bytes = std.math.cast(usize, row_bytes_u64) orelse return error.Malformed;
    const start = std.math.mul(usize, @as(usize, token), row_bytes) catch return error.Malformed;
    const end = std.math.add(usize, start, row_bytes) catch return error.Malformed;
    if (end > table.data.len) return error.Malformed;

    try quant.dequantize(table.quant, table.data[start..end], out[0..hidden]);
}

/// Feeds a whole prompt, taking the language head only on the last token.
///
/// The caller wants the logits that follow the prompt, so every earlier position's logits are
/// computed and thrown away. The prompt must not be empty.
pub fn prefill(state: *State, tokens: []const u32, shape: Shape, weights: Weights) Error!void {
    if (tokens.len == 0) return error.Malformed;
    for (tokens[0 .. tokens.len - 1]) |token| try advance(state, token, shape, weights);
    try forward(state, tokens[tokens.len - 1], shape, weights);
}

/// Room for a batched prefill: one residual stream per token in the chunk, plus what the
/// feed forward needs to run the whole chunk at once.
///
/// The chunk width is the only knob. Batching saturates at about eight, so wider mainly costs
/// memory, and the residual streams are `streams * hidden` floats each.
pub const Chunk = struct {
    fuse_regions: bool = false,
    layer_timings: ?[]profile.LayerTiming = null,
    width: usize,
    hidden: usize,
    streams: usize,

    residual: [][]f32,
    h_ffn: [][]f32,
    mlp_out: [][]f32,
    attn_h: [][]f32,
    attn_out: [][]f32,
    /// Each token's combinator and post mix, one pair per branch, held because every token's
    /// `pre` runs before any of their `post` does.
    comb: [][]f32,
    post_mix: [][]f32,
    attn_comb: [][]f32,
    attn_post_mix: [][]f32,

    ffn_in: [][]const f32,
    ffn_out: [][]f32,
    attn_in: [][]const f32,
    attn_views: [][]f32,
    /// One carried state per token. A prefill points every entry at the same state; several
    /// replies sharing a pass point each at their own.
    owners: []*State,
    logit_views: [][]f32,
    ffn: batch.Scratch,
    kda_batch: kda.Batch,
    mla_batch: mla.Batch,

    pub fn alloc(
        gpa: std.mem.Allocator,
        exec: *const Context,
        shape: Shape,
        weights: Weights,
        width: usize,
    ) Error!Chunk {
        const hidden = @as(usize, shape.hidden);
        const streams = @as(usize, shape.streams);

        var self: Chunk = std.mem.zeroInit(Chunk, .{
            .width = width,
            .hidden = hidden,
            .streams = streams,
        });
        errdefer self.free(gpa);

        self.residual = try rows(gpa, width, streams * hidden);
        self.h_ffn = try rows(gpa, width, hidden);
        self.mlp_out = try rows(gpa, width, hidden);
        self.attn_h = try rows(gpa, width, hidden);
        self.attn_out = try rows(gpa, width, hidden);
        self.comb = try rows(gpa, width, streams * streams);
        self.post_mix = try rows(gpa, width, streams);
        self.attn_comb = try rows(gpa, width, streams * streams);
        self.attn_post_mix = try rows(gpa, width, streams);
        self.ffn_in = try gpa.alloc([]const f32, width);
        self.ffn_out = try gpa.alloc([]f32, width);
        self.attn_in = try gpa.alloc([]const f32, width);
        self.attn_views = try gpa.alloc([]f32, width);
        self.owners = try gpa.alloc(*State, width);
        self.logit_views = try gpa.alloc([]f32, width);
        self.kda_batch = try widestKda(gpa, exec, weights, width);
        self.mla_batch = try widestMla(gpa, exec, weights, width);

        const widest = try widestFfn(weights);
        self.ffn = try batch.Scratch.alloc(
            gpa,
            exec,
            width,
            hidden,
            widest.ffn,
            widest.experts,
            widest.top_k,
        );
        return self;
    }

    /// A chunk takes its kernel switches from the states it carries, so these never differ.
    fn setOptions(self: *Chunk, options: gemv_mod.Options) void {
        self.ffn.gemv.options = options;
        self.kda_batch.gemv.options = options;
        self.mla_batch.gemv.options = options;
    }

    pub fn usesOptions(self: Chunk, options: gemv_mod.Options) bool {
        return std.meta.eql(self.ffn.gemv.options, options) and
            std.meta.eql(self.kda_batch.gemv.options, options) and
            std.meta.eql(self.mla_batch.gemv.options, options);
    }

    pub fn free(self: *Chunk, gpa: std.mem.Allocator) void {
        if (self.mla_batch.width > 0) self.mla_batch.free(gpa);
        if (self.kda_batch.width > 0) self.kda_batch.free(gpa);
        if (self.ffn.width > 0) self.ffn.free(gpa);
        gpa.free(self.logit_views);
        gpa.free(self.owners);
        gpa.free(self.attn_views);
        gpa.free(self.attn_in);
        gpa.free(self.ffn_out);
        gpa.free(self.ffn_in);
        freeRows(gpa, self.attn_post_mix);
        freeRows(gpa, self.attn_comb);
        freeRows(gpa, self.post_mix);
        freeRows(gpa, self.comb);
        freeRows(gpa, self.attn_out);
        freeRows(gpa, self.attn_h);
        freeRows(gpa, self.mlp_out);
        freeRows(gpa, self.h_ffn);
        freeRows(gpa, self.residual);
        self.* = undefined;
    }

    fn rows(gpa: std.mem.Allocator, count: usize, width: usize) Error![][]f32 {
        const out = try gpa.alloc([]f32, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(f32, width);
            made += 1;
        }
        return out;
    }

    fn freeRows(gpa: std.mem.Allocator, out: [][]f32) void {
        for (out) |row| gpa.free(row);
        gpa.free(out);
    }
};

/// One KDA batch is reused by every KDA layer, so it is sized from the widest shape in the
/// stack. A model with no KDA layer gets a width of zero and allocates nothing.
fn widestKda(gpa: std.mem.Allocator, exec: *const Context, weights: Weights, width: usize) Error!kda.Batch {
    var found: ?kda.Shape = null;
    for (weights.layers) |layer| {
        switch (layer.attn) {
            .kda => |k| {
                const current = found orelse {
                    found = k.shape;
                    continue;
                };
                const mine = @as(usize, k.shape.heads) * @as(usize, k.shape.head_dim);
                const theirs = @as(usize, current.heads) * @as(usize, current.head_dim);
                if (mine > theirs) found = k.shape;
            },
            .mla => {},
        }
    }
    const shape = found orelse return std.mem.zeroInit(kda.Batch, .{ .width = 0 });
    return kda.Batch.alloc(gpa, exec, shape, width);
}

/// One latent attention batch serves every MLA layer, sized from the widest in the stack.
fn widestMla(gpa: std.mem.Allocator, exec: *const Context, weights: Weights, width: usize) Error!mla.Batch {
    var found: ?mla.Shape = null;
    for (weights.layers) |layer| {
        switch (layer.attn) {
            .mla => |m| {
                const current = found orelse {
                    found = m.shape;
                    continue;
                };
                const mine = @as(usize, m.shape.heads) * @as(usize, m.shape.qk_head_dim);
                const theirs = @as(usize, current.heads) * @as(usize, current.qk_head_dim);
                if (mine > theirs) found = m.shape;
            },
            .kda => {},
        }
    }
    const shape = found orelse return std.mem.zeroInit(mla.Batch, .{ .width = 0 });
    return mla.Batch.alloc(gpa, exec, shape, width);
}

const Widest = struct { ffn: usize, experts: usize, top_k: usize };

/// The feed forward scratch is shared across the whole stack, so it is sized from the biggest
/// one in it. A dense layer is several times wider than an expert.
fn widestFfn(weights: Weights) Error!Widest {
    var out: Widest = .{ .ffn = 1, .experts = 1, .top_k = 1 };
    for (weights.layers) |layer| {
        switch (layer.mlp) {
            .dense => |d| {
                if (d.weights.gate.dims.len != 2) return error.Malformed;
                out.ffn = @max(out.ffn, std.math.cast(usize, d.weights.gate.dims[0]) orelse
                    return error.Malformed);
            },
            .sparse => |s| {
                if (s.weights.gate_exps.dims.len != 3) return error.Malformed;
                out.ffn = @max(out.ffn, std.math.cast(usize, s.weights.gate_exps.dims[1]) orelse
                    return error.Malformed);
                out.experts = @max(out.experts, std.math.cast(usize, s.weights.gate_exps.dims[0]) orelse
                    return error.Malformed);
                out.top_k = @max(out.top_k, @as(usize, s.params.router.top_k));
                if (s.weights.shared) |shared| {
                    if (shared.gate.dims.len != 2) return error.Malformed;
                    out.ffn = @max(out.ffn, std.math.cast(usize, shared.gate.dims[0]) orelse
                        return error.Malformed);
                }
            },
        }
    }
    return out;
}

/// Feeds a chunk of tokens, batching the feed forward across them.
///
/// Identical in result to calling `advance` on each token in turn. The attention stays one
/// token at a time because its state is recurrent and the tokens have to reach it in order;
/// only the feed forward, which is 57% of the time and reads the same weights for every
/// token, is batched.
pub fn advanceChunk(
    state: *State,
    chunk: *Chunk,
    tokens: []const u32,
    shape: Shape,
    weights: Weights,
) Error!void {
    const width = tokens.len;
    if (width == 0) return;
    if (width > chunk.width) return error.Malformed;

    for (chunk.owners[0..width]) |*owner| owner.* = state;
    try advanceBatch(chunk.owners[0..width], chunk, tokens, shape, weights);

    // The caller wants the logits after the last token of the chunk, so only its residual is
    // carried into the final norm.
    mhc.contract(state.pre_norm, chunk.residual[width - 1], shape.streams);
    ops.rmsNorm(state.x, state.pre_norm, weights.final_norm, shape.rms_eps);
}

/// Carries one token into each of several states in a single pass over the weights.
///
/// Reading the weights is what a token costs, and that cost is paid once here however many
/// states are given. The parts that depend on a carried state stay one at a time, which is
/// the same split a prefill makes: `advanceChunk` is this with every entry pointing at one
/// state. Leaves each residual in the chunk; `batchLogits` turns them into logits.
pub fn advanceBatch(
    states: []const *State,
    chunk: *Chunk,
    tokens: []const u32,
    shape: Shape,
    weights: Weights,
) Error!void {
    return runBatch(states, chunk, tokens, shape, weights, null);
}

/// Capture the state between the two positions while each layer is hot.
/// The first recurrent update writes into the snapshot, the second into
/// the original state. Both buffers stay owned by their original allocator.
pub fn verifyPair(state: *State, chunk: *Chunk, tokens: [2]u32, shape: Shape, weights: Weights, confirmed: *Snapshot) Error!void {
    try runBatch(&.{ state, state }, chunk, &tokens, shape, weights, confirmed);
}

fn runBatch(states: []const *State, chunk: *Chunk, tokens: []const u32, shape: Shape, weights: Weights, confirmed: ?*Snapshot) Error!void {
    const width = tokens.len;
    if (width == 0) return;
    if (width > chunk.width) return error.Malformed;
    if (states.len != width) return error.Malformed;
    const exec = &states[0].exec;
    for (states) |s| if (!std.meta.eql(s.exec, exec.*) or !std.meta.eql(s.options, states[0].options)) return error.Malformed;
    chunk.setOptions(states[0].options);

    const hidden = @as(usize, shape.hidden);
    const mhc_shape = shape.mhcShape();

    for (tokens, 0..) |token, t| {
        if (token >= shape.vocab) return error.Malformed;
        try embedRow(states[t].x, weights.embed, token, hidden);
        mhc.expand(chunk.residual[t], states[t].x, shape.streams);
    }

    var carry_post = false;
    for (weights.layers, 0..) |layer, i| {

        // Every token's branch input first. It depends only on the residual, so computing
        // them all before the attention runs changes nothing.
        const trace = if (confirmed != null and chunk.layer_timings != null and i < chunk.layer_timings.?.len) &chunk.layer_timings.?[i] else null;
        if (trace) |t| {
            t.regions.next = 0;
            exec.traceRegions(&t.regions);
        }
        defer if (trace != null) exec.traceRegions(null);
        const pre_at = exec.mark();
        var pair: mhc.Pair = .{};
        const paired_attn = if (carry_post) try pair.projectAfter(exec, chunk.residual[0..width], mhc_shape, layer.hc_attn, .{ .comb = chunk.comb, .mix = chunk.post_mix, .out = chunk.mlp_out }) else confirmed != null and try pair.project(exec, chunk.residual[0..width], mhc_shape, layer.hc_attn);
        if (trace) |t| t.project += profile.now() - pre_at;
        for (0..width) |t| {
            // Both verification positions share state. Write their live mix
            // vectors into separate chunk rows so postBatch sees both.
            var view = states[t].layers[i].mhc;
            view.comb_debug = chunk.attn_comb[t];
            view.post_mix_debug = chunk.attn_post_mix[t];
            const own = &view;
            try mhc.preProjected(exec, own, chunk.residual[t], mhc_shape, layer.hc_attn, if (paired_attn) &pair else null, t);
            ops.rmsNorm(chunk.attn_h[t], own.layer_input_debug, layer.attn_norm, shape.norm_eps);
        }
        exec.add(.hc_pre, pre_at);

        for (chunk.attn_in[0..width], chunk.attn_h[0..width]) |*dst, src| dst.* = src;
        for (chunk.attn_views[0..width], chunk.attn_out[0..width]) |*dst, src| dst.* = src;

        const before = if (trace != null) profile.now() else 0;
        const rule = if (trace != null) exec.spent(.kda_rule) else 0;
        if (trace) |t| {
            t.pre += before - pre_at;
            t.gpu.next = 0;
            gemv_mod.traceAttention(exec, &t.gpu);
        }
        errdefer if (trace != null) gemv_mod.traceAttention(exec, null);
        switch (layer.attn) {
            .kda => |k| {
                const at = exec.mark();
                // The convolution window and the recurrent state carry, so this part sees
                // the tokens one at a time and in order.
                if (confirmed) |save| {
                    const live = &states[0].layers[i].attn.kda;
                    try kda.verifyPair(exec, live, &chunk.kda_batch, chunk.attn_in[0..width], k.shape, k.weights, save.delta[i], save.conv[i]);
                } else {
                    try kda.projectBatch(exec, &chunk.kda_batch, chunk.attn_in[0..width], k.shape, k.weights);
                    for (0..width) |t| try kda.mixOne(exec, &states[t].layers[i].attn.kda, &chunk.kda_batch, t, k.shape, k.weights);
                }
                try kda.outputBatch(exec, &chunk.kda_batch, chunk.attn_views[0..width], k.weights);
                exec.add(.kda, at);
            },
            .mla => |m| {
                const at = exec.mark();
                // Verification advances one cache twice. Project both raw slots
                // up front, but only commit lengths in token order below.
                const split = if (confirmed != null and width == 2 and gemv_mod.deviceProjections(exec)) blk: {
                    const idx = &states[0].layers[i].attn.mla.indexer;
                    if (idx.len > idx.capacity or idx.capacity - idx.len < 2) return error.Malformed;
                    const dim: usize = m.index_shape.index_head_dim;
                    var views: [2][4][]f32 = undefined;
                    for (&views, 0..) |*row, t| {
                        const start = (idx.len + t) * dim;
                        row.* = .{ chunk.mla_batch.q_a[t], chunk.mla_batch.c_kv[t], idx.k_history[start..][0..dim], idx.gate_history[start..][0..dim] };
                    }
                    break :blk try gemv_mod.projectSplitBatch(exec, 2, .{ &views[0], &views[1] }, &.{ m.weights.w_q_a, m.weights.w_kv_a, m.index_weights.w_k, m.index_weights.w_gate }, chunk.attn_in[0..2].*);
                } else false;
                if (split) {
                    const start = if (trace != null) profile.now() else 0;
                    try mla.finishSplit(exec, &chunk.mla_batch, width, m.shape, m.weights);
                    if (trace) |timing| timing.finish_split += profile.now() - start;
                } else try mla.projectBatch(exec, &chunk.mla_batch, chunk.attn_in[0..width], m.shape, m.weights);

                const current = &states[0].layers[i].attn.mla;
                const joint = chunk.fuse_regions and split and current.mla.len == current.indexer.len and mla.canPair(exec, &chunk.mla_batch, m.shape, current.mla.len) and (current.indexer.len + 2) / current.indexer.kpool <= current.indexer.select_k;
                // The cache grows token by token and each token attends over its own key,
                // so this part sees them one at a time and in order.
                for (0..width) |t| {
                    const la = &states[t].layers[i].attn.mla;
                    @memcpy(la.q_a, chunk.mla_batch.q_a[t]);
                    const select_at = if (trace != null) profile.now() else 0;
                    try (if (split) &indexer.selectProjected else &indexer.selectPositions)(
                        exec,
                        la.selected,
                        &la.indexer,
                        chunk.attn_h[t],
                        la.q_a,
                        m.index_shape,
                        m.index_weights,
                    );
                    if (trace) |timing| timing.select += profile.now() - select_at;
                    if (!joint) try mla.attendOne(exec, &la.mla, &chunk.mla_batch, t, m.shape, m.weights, la.selected);
                    if (confirmed) |save| if (t == 0) save.saveOne(states[t], i, i + 1);
                }
                if (joint) {
                    confirmed.?.mla_len[i] = current.mla.len + 1;
                    try mla.attendDensePair(exec, &current.mla, &chunk.mla_batch, m.shape, m.weights);
                }
                try mla.outputBatch(exec, &chunk.mla_batch, chunk.attn_views[0..width], m.weights);
                exec.add(.mla, at);
            },
        }

        if (trace) |t| {
            gemv_mod.traceAttention(exec, null);
            t.pairs += 1;
            t.attention += profile.now() - before;
            t.recurrent += exec.spent(.kda_rule) - rule;
        }
        const post_attn_at = exec.mark();
        // The fused path consumes the attention output while rebuilding its Q8 input.
        // A declined dispatch leaves both residuals untouched for the fallback.
        const routed = confirmed != null and chunk.fuse_regions and layer.mlp == .sparse and mhc.Pair.supports(exec, width, mhc_shape, layer.hc_ffn) and try fusedRoute(chunk, states[0], i, layer, mhc_shape);
        if (!routed) for (0..width) |t| {
            const residual = chunk.residual[t];
            mhc.postBatch(
                exec,
                residual,
                states[t].other(),
                chunk.attn_comb[t],
                chunk.attn_post_mix[t],
                chunk.attn_out[t],
                mhc_shape,
            );
        };
        const project_at = if (routed) post_attn_at else if (trace != null) profile.now() else 0;
        if (trace) |t| t.post_batch += project_at - post_attn_at;
        const paired_ffn = !routed and confirmed != null and try pair.project(exec, chunk.residual[0..width], mhc_shape, layer.hc_ffn);
        if (trace) |t| t.project += profile.now() - project_at;
        if (!routed) for (0..width) |t| {
            var view = states[t].layers[i].mhc;
            view.layer_input_debug = chunk.h_ffn[t];
            view.comb_debug = chunk.comb[t];
            view.post_mix_debug = chunk.post_mix[t];
            try mhc.preProjected(exec, &view, chunk.residual[t], mhc_shape, layer.hc_ffn, if (paired_ffn) &pair else null, t);
        };
        exec.add(.hc_post, post_attn_at);

        for (chunk.ffn_in[0..width], chunk.h_ffn[0..width]) |*dst, src| dst.* = src;
        for (chunk.ffn_out[0..width], chunk.mlp_out[0..width]) |*dst, src| dst.* = src;

        const ffn_at = exec.mark();
        const phases = [_]profile.Phase{ .ffn_route, .expert_gate_up, .expert_down, .expert_shared };
        var initial: [phases.len]u64 = undefined;
        if (trace) |t| {
            t.transition += ffn_at - post_attn_at;
            for (phases, &initial) |phase, *start| start.* = exec.spent(phase);
        }
        switch (layer.mlp) {
            .dense => |d| try batch.denseFfn(
                exec,
                chunk.ffn_out[0..width],
                chunk.ffn_in[0..width],
                d.weights,
                d.params,
                &chunk.ffn,
            ),
            .sparse => |s| {
                // Packed gate/up rows are tiled across experts by sparseFfn.
                // The generic batch path reads the original GGUF one expert at a time.
                if (confirmed != null and width == 2 and try block.verifySparsePair(exec, chunk.ffn_out[0..2], chunk.ffn_in[0..2], s.weights, s.params, states[0].layers[i].mlp.sparse, chunk.ffn.normed[0..2], chunk.ffn.choices, routed)) {
                    if (trace) |t| {
                        t.paired_experts += 1;
                        t.reuse.stage(chunk.ffn.choices[0 .. 2 * @as(usize, s.params.router.top_k)]);
                    }
                } else if (s.weights.packed_gate_up != null and exec.workers() > 1) {
                    for (states, chunk.ffn_out[0..width], chunk.ffn_in[0..width]) |owner, out, x| {
                        try block.sparseFfn(exec, out, x, s.weights, s.params, owner.layers[i].mlp.sparse);
                    }
                } else {
                    try batch.sparseFfn(exec, chunk.ffn_out[0..width], chunk.ffn_in[0..width], s.weights, s.params, &chunk.ffn);
                }
            },
        }
        exec.add(.ffn, ffn_at);
        if (trace) |t| {
            const fields = [_]*u64{ &t.route, &t.gate, &t.down, &t.shared };
            for (fields, phases, initial) |field, phase, start| field.* += exec.spent(phase) - start;
        }

        const post_at = exec.mark();
        if (trace) |t| t.ffn += post_at - ffn_at;
        carry_post = chunk.fuse_regions and confirmed != null and width == 2 and i + 1 < weights.layers.len and mhc.Pair.supports(exec, width, mhc_shape, weights.layers[i + 1].hc_attn);
        if (!carry_post) for (0..width) |t| {
            const residual = chunk.residual[t];
            mhc.postBatch(
                exec,
                residual,
                states[t].other(),
                chunk.comb[t],
                chunk.post_mix[t],
                chunk.mlp_out[t],
                mhc_shape,
            );
        };
        exec.add(.hc_post, post_at);
        if (trace) |t| {
            const ns = profile.now() - post_at;
            t.post += ns;
            t.post_batch += ns;
        }
    }
}

/// Keep the same team through mHC projection, normalization and routing.
/// Any participant, including the caller, can drain both queues. No worker
/// waits for a specific slot to enter the region.
fn fusedRoute(chunk: *Chunk, state: *State, i: usize, layer: Layer, shape: mhc.Shape) Error!bool {
    const s = layer.mlp.sparse;
    const scratch = state.layers[i].mlp.sparse;
    const rows = scratch.logits.len;
    const n: usize = s.params.router.top_k;
    if (n == 0 or n > 8 or rows < n or scratch.expert_batch.len < rows or chunk.ffn.choices.len < 2 * n) return false;
    const Job = struct {
        projections: [2]gemv_mod.Q8Projection = undefined,
        pair: mhc.Pair = .{},
        router: gemv_mod.RouterRows,
        cursor: std.atomic.Value(usize) align(64) = .init(0),
        done: std.atomic.Value(usize) align(64) = .init(0),
        ready: std.atomic.Value(bool) align(64) = .init(false),
        next: std.atomic.Value(usize) align(64) = .init(0),
        scored: std.atomic.Value(usize) align(64) = .init(0),
        failure: ?Error = null,
        /// Written by the worker that scores last, and read after the join.
        unroutable: bool = false,
        exec: *const Context,
        chunk: *Chunk,
        view: mhc.State,
        layer: *const Layer,
        shape: mhc.Shape,
        fn mix(j: *@This()) void {
            while (true) {
                const r = j.cursor.fetchAdd(1, .monotonic);
                if (r >= 48) return;
                j.projections[r / 24].project(r % 24, r % 24 + 1);
                _ = j.done.fetchAdd(1, .acq_rel);
            }
        }
        fn prepare(j: *@This()) Error!void {
            const c = j.chunk;
            if (!gemv_mod.pairSquares(j.exec, &j.pair.sums, c.residual[0], c.residual[1])) return error.ComputeFailed;
            j.mix();
            while (j.done.load(.acquire) != 48) std.atomic.spinLoopHint();
            const m = j.layer.mlp.sparse;
            for (0..2) |t| {
                j.view.layer_input_debug = c.h_ffn[t];
                j.view.comb_debug = c.comb[t];
                j.view.post_mix_debug = c.post_mix[t];
                try mhc.preProjected(j.exec, &j.view, c.residual[t], j.shape, j.layer.hc_ffn, &j.pair, t);
                ops.rmsNorm(c.ffn.normed[t], c.h_ffn[t], m.weights.norm_weight, m.params.ffn.eps);
            }
        }
        fn caller(ctx: *anyopaque) void {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            j.prepare() catch |err| {
                j.failure = err;
            };
            j.ready.store(true, .release);
        }
        fn work(ctx: *anyopaque, _: usize, _: usize, slot: usize) void {
            const j: *@This() = @ptrCast(@alignCast(ctx));
            j.mix();
            while (!j.ready.load(.acquire)) std.atomic.spinLoopHint();
            if (j.failure != null) return;
            const end = j.router.out[0].len;
            while (true) {
                const r = j.next.fetchAdd(2, .monotonic);
                if (r >= end) return;
                const hi = @min(r + 2, end);
                gemv_mod.RouterRows.run(&j.router, r, hi, slot);
                for (j.router.out) |scores| {
                    for (scores[r..hi]) |*v| v.* = ops.sigmoid(v.*);
                }
                if (j.scored.fetchAdd(hi - r, .acq_rel) + hi - r == end) {
                    const m = j.layer.mlp.sparse;
                    const k: usize = m.params.router.top_k;
                    for (j.router.out, 0..) |scores, t| {
                        _ = ops.routeScores(j.chunk.ffn.choices[t * k ..][0..k], scores, m.weights.router_bias, m.params.router) catch {
                            j.unroutable = true;
                        };
                    }
                }
            }
        }
    };
    const logits = [2][]f32{ scratch.logits, scratch.expert_batch[0..rows] };
    var job = Job{ .router = gemv_mod.RouterRows.init(&state.exec, logits, s.weights.router, .{ chunk.ffn.normed[0], chunk.ffn.normed[1] }) orelse return false, .exec = &state.exec, .chunk = chunk, .view = state.layers[i].mhc, .layer = &layer, .shape = shape };
    try mhc.Pair.rebuild(&state.exec, &job.projections, chunk.residual[0..2], &job.pair.mixes, layer.hc_ffn, .{ .comb = chunk.attn_comb, .mix = chunk.attn_post_mix, .out = chunk.attn_out });
    state.exec.runAlongside(state.exec.workers(), state.exec.workers(), &job, Job.work, .{ .ctx = &job, .run = Job.caller });
    if (job.failure) |err| return err;
    if (job.unroutable) return error.ComputeFailed;
    return true;
}

/// The logits for every state of a batch, in one pass over the head.
pub fn batchLogits(
    states: []const *State,
    chunk: *Chunk,
    shape: Shape,
    weights: Weights,
) Error!void {
    const width = states.len;
    if (width == 0) return;
    if (width > chunk.width) return error.Malformed;

    for (states, 0..) |state, t| {
        mhc.contract(state.pre_norm, chunk.residual[t], shape.streams);
        ops.rmsNorm(state.x, state.pre_norm, weights.final_norm, shape.rms_eps);
        chunk.ffn_in[t] = state.x;
        chunk.logit_views[t] = state.logits;
    }
    try gemv_mod.gemvBatchTensor(
        &states[0].exec,
        chunk.logit_views[0..width],
        weights.lm_head,
        chunk.ffn_in[0..width],
        chunk.ffn.gemv,
    );
}

/// Feeds a whole prompt in chunks, taking the language head once at the end.
pub fn prefillChunked(
    state: *State,
    chunk: *Chunk,
    tokens: []const u32,
    shape: Shape,
    weights: Weights,
) Error!void {
    if (tokens.len == 0) return error.Malformed;

    // Run the last prompt position through the device decode path so that
    // its persistent projections are uploaded before the first sampled token.
    const device = gemv_mod.deviceProjections(&state.exec);
    const batched = tokens.len - @as(usize, @intFromBool(device));
    var at: usize = 0;
    while (at < batched) {
        const end = @min(at + chunk.width, batched);
        try advanceChunk(state, chunk, tokens[at..end], shape, weights);
        at = end;
    }
    if (device) return forward(state, tokens[batched], shape, weights);
    try gemv_mod.gemvTensor(&state.exec, state.logits, weights.lm_head, state.x, state.head_scratch);
}

/// A reusable checkpoint copies the recurrent state. Paired verification
/// instead writes the confirmed state directly into the snapshot and can
/// transfer its buffers to the live model when a draft is rejected.
pub const Snapshot = struct {
    allocator: std.mem.Allocator,
    delta: [][]f32,
    conv: [][]f32,
    mla_len: []usize,
    index_len: []usize,
    index_pools: []usize,

    pub fn alloc(gpa: std.mem.Allocator, state: *const State) Error!Snapshot {
        var self: Snapshot = std.mem.zeroInit(Snapshot, .{ .allocator = gpa });
        errdefer self.free(gpa);

        const count = state.layers.len;
        self.delta = try gpa.alloc([]f32, count);
        @memset(self.delta, &.{});
        self.conv = try gpa.alloc([]f32, count);
        @memset(self.conv, &.{});
        self.mla_len = try gpa.alloc(usize, count);
        self.index_len = try gpa.alloc(usize, count);
        self.index_pools = try gpa.alloc(usize, count);

        for (state.layers, 0..) |layer, i| {
            switch (layer.attn) {
                .kda => |k| {
                    self.delta[i] = try gpa.alloc(f32, k.delta.s.len);
                    self.conv[i] = try gpa.alloc(f32, k.conv.len);
                },
                .mla => {},
            }
        }
        return self;
    }

    pub fn free(self: *Snapshot, gpa: std.mem.Allocator) void {
        for (self.delta) |row| gpa.free(row);
        gpa.free(self.delta);
        for (self.conv) |row| gpa.free(row);
        gpa.free(self.conv);
        gpa.free(self.index_pools);
        gpa.free(self.index_len);
        gpa.free(self.mla_len);
        self.* = undefined;
    }

    /// Copies every layer at once. The recurrent matrices come to about 142 MiB, which one
    /// core moves in twelve milliseconds and the pool moves in one.
    pub fn save(self: *Snapshot, state: *const State) void {
        var work = CopyWork{ .snapshot = self, .state = state, .out = true };
        state.exec.run(state.layers.len, state.exec.workers(), &work, CopyWork.range);
    }

    fn saveOne(self: *Snapshot, state: *const State, first: usize, last: usize) void {
        for (state.layers[first..last], first..) |layer, i| {
            switch (layer.attn) {
                .kda => |k| {
                    @memcpy(self.delta[i], k.delta.s);
                    @memcpy(self.conv[i], k.conv);
                },
                .mla => |m| {
                    self.mla_len[i] = m.mla.len;
                    self.index_len[i] = m.indexer.len;
                    self.index_pools[i] = m.indexer.n_pools;
                },
            }
        }
    }

    /// Puts the stack back where `save` found it. The appended cache rows above the restored
    /// lengths are left alone: the next token overwrites them.
    pub fn restore(self: *const Snapshot, state: *State) void {
        var work = CopyWork{ .snapshot = @constCast(self), .state = state, .out = false };
        state.exec.run(state.layers.len, state.exec.workers(), &work, CopyWork.range);
    }

    /// Consume the confirmed position. Both sets of buffers must be freed
    /// by their original allocator, so fall back to copying across allocators.
    pub fn takeConfirmed(self: *Snapshot, state: *State) void {
        if (self.allocator.ptr != state.allocator.ptr or self.allocator.vtable != state.allocator.vtable)
            return self.restore(state);
        for (state.layers, 0..) |*layer, i| switch (layer.attn) {
            .kda => |*k| {
                std.mem.swap([]f32, &k.delta.s, &self.delta[i]);
                std.mem.swap([]f32, &k.conv, &self.conv[i]);
            },
            .mla => self.restoreOne(state, i, i + 1),
        };
    }

    fn restoreOne(self: *const Snapshot, state: *State, first: usize, last: usize) void {
        for (state.layers[first..last], first..) |*layer, i| {
            switch (layer.attn) {
                .kda => |*k| {
                    @memcpy(k.delta.s, self.delta[i]);
                    @memcpy(k.conv, self.conv[i]);
                },
                .mla => |*m| {
                    m.mla.len = self.mla_len[i];
                    m.indexer.len = self.index_len[i];
                    m.indexer.n_pools = self.index_pools[i];
                },
            }
        }
    }
};

/// The logits position `t` of the last chunk predicts.
///
/// `advanceChunk` only finishes the last position, because that is all a prefill wants.
/// Verifying a draft needs the position before it too, so this completes any one of them.
/// It leaves `state.pre_norm` and `state.x` holding that position's, so the last call decides
/// what the state appears to be positioned at.
pub fn chunkLogits(
    out: []f32,
    state: *State,
    chunk: *const Chunk,
    t: usize,
    shape: Shape,
    weights: Weights,
) Error!void {
    if (t >= chunk.width) return error.Malformed;
    mhc.contract(state.pre_norm, chunk.residual[t], shape.streams);
    ops.rmsNorm(state.x, state.pre_norm, weights.final_norm, shape.rms_eps);
    try gemv_mod.gemvTensor(&state.exec, out, weights.lm_head, state.x, state.head_scratch);
}

/// The logits of two positions of the last chunk, in one pass over the language head.
///
/// The head is 634 million weights, about a twentieth of what a token reads, so taking it
/// twice costs real time. Both positions read the same weight, which is exactly what a
/// batched product is for. Leaves the state holding the SECOND position's hidden.
pub fn chunkLogitsPair(
    first: []f32,
    second: []f32,
    state: *State,
    chunk: *Chunk,
    shape: Shape,
    weights: Weights,
) Error!void {
    if (chunk.width < 2) return error.Malformed;

    mhc.contract(chunk.h_ffn[0], chunk.residual[0], shape.streams);
    ops.rmsNorm(chunk.attn_h[0], chunk.h_ffn[0], weights.final_norm, shape.rms_eps);
    mhc.contract(state.pre_norm, chunk.residual[1], shape.streams);
    ops.rmsNorm(state.x, state.pre_norm, weights.final_norm, shape.rms_eps);

    chunk.ffn_in[0] = chunk.attn_h[0];
    chunk.ffn_in[1] = state.x;
    try gemv_mod.gemvBatchTensor(
        &state.exec,
        &.{ first, second },
        weights.lm_head,
        chunk.ffn_in[0..2],
        chunk.ffn.gemv,
    );
}

/// Splits a snapshot copy across the pool. One core spends twelve milliseconds on the
/// recurrent matrices, which is five percent of a decode step.
const CopyWork = struct {
    snapshot: *Snapshot,
    state: *const State,
    out: bool,

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *CopyWork = @ptrCast(@alignCast(ctx));
        if (self.out) {
            self.snapshot.saveOne(self.state, first, last);
        } else {
            self.snapshot.restoreOne(@constCast(self.state), first, last);
        }
    }
};
