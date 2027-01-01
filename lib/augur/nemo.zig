//! The Mistral 5 Nano decoder. A token goes through the 72 sublayers of the checkpoint pattern
//! over three residual streams, then through the readout and the fp32 output head.

const std = @import("std");
const augur_weights = @import("augur-weights");
const quant = augur_weights.quant;
const gdp = @import("gdp.zig");
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const latent_moe = @import("latent_moe.zig");
const loader = @import("nemo_loader.zig");
const ops = @import("ops.zig");
const profile = @import("profile.zig");
const sparse_mqa = @import("sparse_mqa.zig");
const wide_residual = @import("wide_residual.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Sublayer = @import("NemoConfig.zig").Sublayer;

pub const Error = loader.Error || gdp.Error || sparse_mqa.Error || error{ OutOfMemory, Malformed };

const streams = wide_residual.stream_count;

/// Replaces the expert tensors of a MoE sublayer. `moe_slot` indexes `NemoModel.moe`.
pub const ExpertProvider = struct {
    ctx: *const anyopaque,
    get: *const fn (ctx: *const anyopaque, moe_slot: usize) latent_moe.Experts,
};

pub const State = struct {
    allocator: std.mem.Allocator,
    /// What it points at must outlive the state.
    exec: Context,
    kinds: []Sublayer,
    dim: usize,
    vocab: usize,
    eps: f32,
    /// Tokens fed since the last reset.
    pos: usize,
    streams: []f32,
    before_write: []f32,
    normed: []f32,
    mixed: []f32,
    update: []f32,
    logits: []f32,
    scratch: []f32,
    gdp: []gdp.State,
    sparse: []sparse_mqa.State,
    moe: latent_moe.State,
    /// When set, every sublayer copies the three streams it just wrote here, `[sublayer][3][dim]`.
    snapshot: ?[]f32 = null,
    expert_provider: ?ExpertProvider = null,
    /// When set, `forward` adds the time of each phase to it.
    timing: ?*Timing = null,

    /// The kernel scratch is sized for the workers of `exec`.
    pub fn alloc(
        allocator: std.mem.Allocator,
        exec: *const Context,
        model: *const loader.NemoModel,
        config: NemoConfig,
        max_ctx: usize,
    ) Error!State {
        const dim: usize = config.dim;
        const vocab: usize = config.vocab_size;
        if (model.norm.len != dim or model.output.dims[0] != vocab) return error.Malformed;

        const kinds = try allocator.dupe(Sublayer, config.kinds);
        errdefer allocator.free(kinds);
        const stream_buf = try allocator.alloc(f32, streams * dim);
        errdefer allocator.free(stream_buf);
        const before_write = try allocator.alloc(f32, streams * dim);
        errdefer allocator.free(before_write);
        const normed = try allocator.alloc(f32, dim);
        errdefer allocator.free(normed);
        const mixed = try allocator.alloc(f32, dim);
        errdefer allocator.free(mixed);
        const update = try allocator.alloc(f32, dim);
        errdefer allocator.free(update);
        const logits = try allocator.alloc(f32, vocab);
        errdefer allocator.free(logits);
        const scratch = try allocator.alloc(f32, gemv.scratchLen(exec, dim));
        errdefer allocator.free(scratch);

        const gdp_shape = try gdp.Shape.fromConfig(config);
        const gdp_states = try allocator.alloc(gdp.State, model.gdp.len);
        errdefer allocator.free(gdp_states);
        var gdp_done: usize = 0;
        errdefer for (gdp_states[0..gdp_done]) |s| s.free(allocator);
        while (gdp_done < gdp_states.len) : (gdp_done += 1) {
            gdp_states[gdp_done] = try gdp.State.alloc(allocator, exec, gdp_shape);
        }

        const dims = sparse_mqa.Dims.fromConfig(config);
        const sparse_states = try allocator.alloc(sparse_mqa.State, model.sparse.len);
        errdefer allocator.free(sparse_states);
        var sparse_done: usize = 0;
        errdefer for (sparse_states[0..sparse_done]) |*s| s.free(allocator);
        while (sparse_done < sparse_states.len) : (sparse_done += 1) {
            sparse_states[sparse_done] = try sparse_mqa.State.alloc(allocator, exec, dims, max_ctx);
        }

        const moe_state = try latent_moe.State.alloc(allocator, exec, latent_moe.Shape.fromConfig(config));

        return .{
            .allocator = allocator,
            .exec = exec.*,
            .kinds = kinds,
            .dim = dim,
            .vocab = vocab,
            .eps = config.norm_eps,
            .pos = 0,
            .streams = stream_buf,
            .before_write = before_write,
            .normed = normed,
            .mixed = mixed,
            .update = update,
            .logits = logits,
            .scratch = scratch,
            .gdp = gdp_states,
            .sparse = sparse_states,
            .moe = moe_state,
        };
    }

    /// Selects the integer expert math for the main model. `kernels` must outlive the state.
    pub fn useInteger(self: *State, kernels: *const @import("mxfp4_int.zig").Kernels) std.mem.Allocator.Error!void {
        try self.moe.useInteger(self.allocator, kernels);
    }

    pub fn free(self: *State) void {
        const a = self.allocator;
        self.moe.free(a);
        for (self.sparse) |*s| s.free(a);
        a.free(self.sparse);
        for (self.gdp) |s| s.free(a);
        a.free(self.gdp);
        a.free(self.scratch);
        a.free(self.logits);
        a.free(self.update);
        a.free(self.mixed);
        a.free(self.normed);
        a.free(self.before_write);
        a.free(self.streams);
        a.free(self.kinds);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        for (self.gdp) |*s| s.reset();
        for (self.sparse) |*s| s.reset();
        self.pos = 0;
    }

    /// Makes this state equal to `src`, which must come from the same model and have at least
    /// as much context. Copies the carried state of the mixers, the attention caches and the
    /// last logits. The other buffers hold values of one token only.
    pub fn copyFrom(self: *State, src: *const State) void {
        std.debug.assert(self.gdp.len == src.gdp.len and self.sparse.len == src.sparse.len);
        for (self.gdp, src.gdp) |*d, s| {
            @memcpy(d.s, s.s);
            @memcpy(d.conv, s.conv);
        }
        for (self.sparse, src.sparse) |*d, s| {
            const used = s.kv.len * s.kv.stride();
            @memcpy(d.kv.k[0..used], s.kv.k[0..used]);
            @memcpy(d.kv.v[0..used], s.kv.v[0..used]);
            d.kv.len = s.kv.len;
            const index_used = s.kv.len * s.dims.index_dim;
            @memcpy(d.ik[0..index_used], s.ik[0..index_used]);
            d.picked = s.picked;
        }
        @memcpy(self.logits, src.logits);
        self.pos = src.pos;
    }
};

/// Feeds one token and returns the logits of the next one. The slice stays valid until the next call.
pub fn forward(state: *State, model: *const loader.NemoModel, token: u32) Error![]const f32 {
    const dim = state.dim;
    const eps = state.eps;
    const resid = state.streams;
    var at: u64 = if (state.timing != null) profile.now() else 0;

    try embed(state, model, token);
    lap(state, .embed, &at);

    for (state.kinds, 0..) |kind, p| {
        const slot = model.slot_of[p];
        const next_is_moe = p + 1 < state.kinds.len and state.kinds[p + 1] == .moe;
        switch (kind) {
            .gdp => {
                const w = model.gdp[slot];
                wide_residual.read(state.normed, resid, &w.connection.read, w.attention_norm, eps);
                lap(state, .glue, &at);
                try gdp.step(&state.exec, &state.gdp[slot], w, state.normed, state.mixed);
                lap(state, .gdp, &at);
                if (next_is_moe) @memcpy(state.before_write, resid);
                writeBack(resid, state.mixed, w.connection);
            },
            .sparse_attn => {
                const w = &model.sparse[slot];
                wide_residual.read(state.normed, resid, &w.connection.read, w.attention_norm, eps);
                lap(state, .glue, &at);
                try sparse_mqa.step(&state.exec, &state.sparse[slot], w, state.normed, state.pos, state.mixed);
                lap(state, .sparse, &at);
                if (next_is_moe) @memcpy(state.before_write, resid);
                writeBack(resid, state.mixed, w.connection);
            },
            .moe => {
                const w = model.moe[slot];
                wide_residual.read(state.normed, resid, &w.connection.read, w.ffn_norm, eps);
                lap(state, .glue, &at);
                var own: latent_moe.ModelExperts = .{ .model = model, .moe_slot = slot };
                const experts = if (state.expert_provider) |provider|
                    provider.get(provider.ctx, slot)
                else
                    own.experts();
                try latent_moe.moeStep(&state.exec, &state.moe, w, experts, state.before_write, state.normed, state.update);
                lap(state, .moe, &at);
                if (state.timing) |t| t.record(slot, state.moe.choices);
                writeBack(resid, state.update, w.connection);
            },
            .dense => {
                const w = model.dense[slot];
                wide_residual.read(state.normed, resid, &w.connection.read, w.ffn_norm, eps);
                lap(state, .glue, &at);
                try latent_moe.denseStep(&state.exec, &state.moe, w, state.normed, state.update);
                lap(state, .dense, &at);
                writeBack(resid, state.update, w.connection);
            },
        }
        lap(state, .glue, &at);
        if (state.snapshot) |snap| @memcpy(snap[p * streams * dim ..][0 .. streams * dim], resid);
    }

    wide_residual.read(state.normed, resid, &model.readout_logit, model.norm, eps);
    lap(state, .readout, &at);
    try gemv.gemvTensor(&state.exec, state.logits, model.output, state.normed, state.scratch);
    lap(state, .lm_head, &at);
    state.pos += 1;
    return state.logits;
}

/// Feeds the tokens in order and returns the logits after the last one.
pub fn prefill(state: *State, model: *const loader.NemoModel, tokens: []const u32) Error![]const f32 {
    if (tokens.len == 0) return error.Malformed;
    for (tokens[0 .. tokens.len - 1]) |token| _ = try forward(state, model, token);
    return forward(state, model, tokens[tokens.len - 1]);
}

fn lap(state: *const State, phase: Phase, at: *u64) void {
    const t = state.timing orelse return;
    const now = profile.now();
    t.ns[@backingInt(phase)] += now - at.*;
    at.* = now;
}

fn writeBack(resid: []f32, y: []const f32, c: loader.Connection) void {
    wide_residual.write(resid, y, &c.write, &c.retention, wide_residual.max_forget);
}

fn embed(state: *State, model: *const loader.NemoModel, token: u32) Error!void {
    return embedStreams(state.streams, model, token);
}

/// Writes the embedding of `token` into `out`, which is one stream long.
pub fn embedRow(out: []f32, model: *const loader.NemoModel, token: u32) Error!void {
    const t = model.tok_embeddings;
    if (token >= t.dims[0]) return error.Malformed;
    const row_bytes: usize = @intCast(try quant.rowBytes(t.quant, out.len));
    const row = t.data[@as(usize, token) * row_bytes ..][0..row_bytes];
    try quant.dequantize(t.quant, row, out);
}

/// Writes the embedding of `token` to each of the three streams in `out`.
pub fn embedStreams(out: []f32, model: *const loader.NemoModel, token: u32) Error!void {
    const dim = out.len / streams;
    try embedRow(out[0..dim], model, token);
    for (1..streams) |s| @memcpy(out[s * dim ..][0..dim], out[0..dim]);
}

/// Phases that `forward` times. Each one is a wall clock span, so the sum is the token time.
pub const Phase = enum { embed, glue, gdp, sparse, moe, dense, readout, lm_head };

/// Weight reads that `Timing.replay` times alone.
pub const Part = enum { gdp_gemv, sparse_gemv, moe_router_down, moe_experts, moe_shared, moe_up, dense_gemv };

/// Time per phase, summed over the tokens fed while `State.timing` points here. `replay` runs
/// the matrix reads of one token again, layer by layer, so each read starts with cold weights as
/// it does in `forward`. The rest of a phase is its time minus these parts.
pub const Timing = struct {
    ns: [@typeInfo(Phase).@"enum".field_names.len]u64 = @splat(0),
    part_ns: [@typeInfo(Part).@"enum".field_names.len]u64 = @splat(0),
    part_bytes: [@typeInfo(Part).@"enum".field_names.len]u64 = @splat(0),
    picked: [max_moe][max_top_k]u32 = undefined,

    const max_moe = 64;
    const max_top_k = 16;

    fn record(self: *Timing, slot: usize, choices: []const ops.Choice) void {
        std.debug.assert(slot < max_moe and choices.len <= max_top_k);
        for (choices, 0..) |c, k| self.picked[slot][k] = c.id;
    }

    fn add(self: *Timing, part: Part, ns: u64, bytes: usize) void {
        self.part_ns[@backingInt(part)] += ns;
        self.part_bytes[@backingInt(part)] += bytes;
    }

    fn time(self: *Timing, exec: *const Context, part: Part, t: augur_weights.Tensor, out: []f32, x: []const f32, scratch: []f32) Error!void {
        const rows: usize = @intCast(t.dims[0]);
        const cols: usize = @intCast(t.dims[1]);
        const at = profile.now();
        try gemv.gemvTensor(exec, out[0..rows], t, x[0..cols], scratch);
        self.add(part, profile.now() - at, t.data.len);
    }

    /// Call it after `forward`. It overwrites the logits.
    pub fn replay(self: *Timing, state: *State, model: *const loader.NemoModel) Error!void {
        const half = state.vocab / 2;
        const out = state.logits[0..half];
        const x = state.logits[half..];
        for (state.kinds, 0..) |kind, p| {
            const slot = model.slot_of[p];
            switch (kind) {
                .gdp => {
                    const w = model.gdp[slot];
                    const scratch = state.gdp[slot].scratch;
                    for ([_]augur_weights.Tensor{ w.wq, w.wk, w.wv, w.wo_gate, w.w_decay, w.w_beta, w.wo }) |t| {
                        try self.time(&state.exec, .gdp_gemv, t, out, x, scratch);
                    }
                },
                .sparse_attn => {
                    const w = &model.sparse[slot];
                    const scratch = state.sparse[slot].scratch;
                    const i = w.indexer;
                    for ([_]augur_weights.Tensor{ i.wq_b, i.wk, i.weights_proj, w.wq, w.wk, w.wv, w.wo }) |t| {
                        try self.time(&state.exec, .sparse_gemv, t, out, x, scratch);
                    }
                },
                .moe => try self.replayMoe(state, model, slot, out, x),
                .dense => {
                    const w = model.dense[slot];
                    try self.time(&state.exec, .dense_gemv, w.w1, out, x, state.moe.scratch);
                    try self.time(&state.exec, .dense_gemv, w.w2, out, x, state.moe.scratch);
                },
            }
        }
    }

    fn replayMoe(self: *Timing, state: *State, model: *const loader.NemoModel, slot: usize, out: []f32, x: []const f32) Error!void {
        const w = model.moe[slot];
        const scratch = state.moe.scratch;
        try self.time(&state.exec, .moe_router_down, w.gate, out, x, scratch);
        try self.time(&state.exec, .moe_router_down, w.down_proj, out, x, scratch);
        try self.time(&state.exec, .moe_shared, w.shared_w1, out, x, scratch);
        try self.time(&state.exec, .moe_shared, w.shared_w2, out, x, scratch);
        try self.time(&state.exec, .moe_up, w.up_proj, out, x, scratch);

        const top_k = state.moe.shape.top_k;
        const ids = self.picked[slot][0..top_k];
        for (state.moe.choices, ids) |*c, e| c.id = e;
        var own: latent_moe.ModelExperts = .{ .model = model, .moe_slot = slot };
        const at = profile.now();
        try latent_moe.runExperts(&state.exec, &state.moe, own.experts());
        const ns = profile.now() - at;
        var bytes: usize = 0;
        for (ids) |e| {
            for ([_]augur_weights.Mxfp4.Which{ .w1, .w2 }) |which| {
                const view = try model.expert(slot, e, which);
                bytes += view.w.data.len + view.scale.data.len;
            }
        }
        self.add(.moe_experts, ns, bytes);
    }
};
