//! The Nemo latent mixture of experts sublayer and its dense feed forward sibling. Both return
//! the update that the caller writes back into the residual streams.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Tensor = augur_weights.Tensor;
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const tensix = @import("tensix.zig");
const mxfp4 = @import("mxfp4_gemv.zig");
const ops = @import("ops.zig");
const pool = @import("pool.zig");
const loader = @import("nemo_loader.zig");
const mxfp4_int = @import("mxfp4_int.zig");
const near_experts = @import("near_experts.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

pub const Error = loader.Error;

pub const default_expert_ways = 6;

const streams = loader.streams;

pub const Shape = struct {
    dim: usize,
    experts: usize,
    top_k: usize,
    latent: usize,
    expert_hidden: usize,
    shared_hidden: usize,
    dense_hidden: usize,
    eps: f32,
    routed_scale: f32,

    pub fn fromConfig(c: NemoConfig) Shape {
        return .{
            .dim = c.dim,
            .experts = c.moe.num_experts,
            .top_k = c.moe.num_experts_per_tok,
            .latent = c.moe.expert_latent_dim,
            .expert_hidden = c.moe.expert_hidden_dim,
            .shared_hidden = c.moe.expert_hidden_dim,
            .dense_hidden = c.ffn_hidden_dim,
            .eps = c.norm_eps,
            .routed_scale = c.moe.routed_scale,
        };
    }
};

/// Computes `y = w2 @ act(w1 @ x)` for expert `e`. `hidden` holds the w1 rows. A call may run
/// on any pool worker, so it must not share mutable state with a call for another expert.
pub const Experts = struct {
    ctx: *const anyopaque,
    run: *const fn (ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) Error!void,
    /// Computes `y[first..last]` of one matrix product of expert `e`. When it is set and
    /// `State.expert_ways` is above one, the rows of each product are split over the pool.
    rows: ?RowsFn = null,
    /// The packed matrices of expert `e`, for the integer path.
    view: ?ViewFn = null,
    /// Copies in the memory of each work group, which the integer path reads instead of `view`.
    near: ?*const near_experts.Near = null,
    /// The layer of these experts in `near`.
    layer: usize = 0,
};

pub const ViewFn = *const fn (ctx: *const anyopaque, e: usize, part: Part) Error!mxfp4.ExpertView;

pub const RowsFn = *const fn (ctx: *const anyopaque, e: usize, part: Part, first: usize, last: usize, x: []const f32, y: []f32) Error!void;

/// The two matrices of an expert. `w1` maps the latent input to the hidden, `w2` maps back.
pub const Part = near_experts.Part;

/// Experts read from the MXFP4 tensors of one MoE sublayer.
pub const ModelExperts = struct {
    model: *const loader.NemoModel,
    moe_slot: usize,

    pub fn experts(self: *const ModelExperts) Experts {
        return .{ .ctx = self, .run = run, .rows = rows, .view = expertView, .near = self.model.near, .layer = self.moe_slot };
    }

    fn expertView(ctx: *const anyopaque, e: usize, part: Part) Error!mxfp4.ExpertView {
        const self: *const ModelExperts = @ptrCast(@alignCast(ctx));
        return self.model.expert(self.moe_slot, e, switch (part) {
            .w1 => .w1,
            .w2 => .w2,
        });
    }

    fn rows(ctx: *const anyopaque, e: usize, part: Part, first: usize, last: usize, x: []const f32, y: []f32) Error!void {
        const self: *const ModelExperts = @ptrCast(@alignCast(ctx));
        const view = try self.model.expert(self.moe_slot, e, switch (part) {
            .w1 => .w1,
            .w2 => .w2,
        });
        try mxfp4.gemvRows(y, view, view.cols(), x, first, last);
    }

    fn run(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) Error!void {
        const self: *const ModelExperts = @ptrCast(@alignCast(ctx));
        const w1 = try self.model.expert(self.moe_slot, e, .w1);
        const w2 = try self.model.expert(self.moe_slot, e, .w2);
        // An empty scratch holds the call to one way, so each expert owns one worker.
        try mxfp4.expert(&.{}, y, w1, w2, x, hidden, &.{});
    }
};

pub const State = struct {
    shape: Shape,
    shortcut: []f32,
    logits: []f32,
    choices: []ops.Choice,
    latent_in: []f32,
    expert_out: []f32,
    expert_hidden: []f32,
    latent_sum: []f32,
    latent_normed: []f32,
    routed: []f32,
    hidden: []f32,
    shared: []f32,
    scratch: []f32,
    /// Runs the experts one after another, each over all ways, instead of expert major.
    serial_experts: bool = false,
    /// Row slices per expert matrix when the experts support it. One keeps each expert on one way.
    expert_ways: usize = default_expert_ways,
    /// Kernels of the integer expert math, or null for the exact math.
    integer: ?*const mxfp4_int.Kernels = null,
    integer_scratch: IntegerScratch = .{},

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, shape: Shape) error{OutOfMemory}!State {
        std.debug.assert(shape.top_k <= shape.experts);
        const widest = @max(shape.dim, shape.shared_hidden, shape.dense_hidden);
        const hidden_len = @max(shape.shared_hidden, shape.dense_hidden);

        const shortcut = try gpa.alloc(f32, shape.dim);
        errdefer gpa.free(shortcut);
        const logits = try gpa.alloc(f32, shape.experts);
        errdefer gpa.free(logits);
        const choices = try gpa.alloc(ops.Choice, shape.top_k);
        errdefer gpa.free(choices);
        const latent_in = try gpa.alloc(f32, shape.latent);
        errdefer gpa.free(latent_in);
        const expert_out = try gpa.alloc(f32, shape.top_k * shape.latent);
        errdefer gpa.free(expert_out);
        const expert_hidden = try gpa.alloc(f32, shape.top_k * shape.expert_hidden);
        errdefer gpa.free(expert_hidden);
        const latent_sum = try gpa.alloc(f32, shape.latent);
        errdefer gpa.free(latent_sum);
        const latent_normed = try gpa.alloc(f32, shape.latent);
        errdefer gpa.free(latent_normed);
        const routed = try gpa.alloc(f32, shape.dim);
        errdefer gpa.free(routed);
        const hidden = try gpa.alloc(f32, hidden_len);
        errdefer gpa.free(hidden);
        const shared = try gpa.alloc(f32, shape.dim);
        errdefer gpa.free(shared);
        const scratch = try gpa.alloc(f32, gemv.scratchLen(exec, widest));
        errdefer gpa.free(scratch);

        return .{
            .shape = shape,
            .shortcut = shortcut,
            .logits = logits,
            .choices = choices,
            .latent_in = latent_in,
            .expert_out = expert_out,
            .expert_hidden = expert_hidden,
            .latent_sum = latent_sum,
            .latent_normed = latent_normed,
            .routed = routed,
            .hidden = hidden,
            .shared = shared,
            .scratch = scratch,
        };
    }

    /// Selects the integer expert math. `kernels` must outlive the state.
    pub fn useInteger(self: *State, gpa: std.mem.Allocator, kernels: *const mxfp4_int.Kernels) error{OutOfMemory}!void {
        self.integer_scratch.free(gpa);
        self.integer_scratch = try IntegerScratch.alloc(gpa, self.shape, 1);
        self.integer = kernels;
    }

    pub fn free(self: State, gpa: std.mem.Allocator) void {
        var scratch_copy = self.integer_scratch;
        scratch_copy.free(gpa);
        gpa.free(self.shortcut);
        gpa.free(self.logits);
        gpa.free(self.choices);
        gpa.free(self.latent_in);
        gpa.free(self.expert_out);
        gpa.free(self.expert_hidden);
        gpa.free(self.latent_sum);
        gpa.free(self.latent_normed);
        gpa.free(self.routed);
        gpa.free(self.hidden);
        gpa.free(self.shared);
        gpa.free(self.scratch);
    }
};

const ExpertWork = struct {
    state: *State,
    experts: Experts,
    first_error: std.atomic.Value(u16) = .init(0),

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *ExpertWork = @ptrCast(@alignCast(ctx));
        for (first..last) |k| {
            self.one(k) catch |err| self.first_error.store(@intFromError(err), .release);
        }
    }

    fn one(self: *ExpertWork, k: usize) Error!void {
        const s = self.state;
        const latent = s.shape.latent;
        const hidden = s.shape.expert_hidden;
        try self.experts.run(
            self.experts.ctx,
            s.choices[k].id,
            s.latent_in,
            s.expert_out[k * latent ..][0..latent],
            s.expert_hidden[k * hidden ..][0..hidden],
        );
    }
};

/// One task is a slice of the rows of one matrix of one chosen expert. Tasks write disjoint rows.
const SplitWork = struct {
    state: *State,
    rows: RowsFn,
    ctx: *const anyopaque,
    part: Part,
    ways: usize,
    first_error: std.atomic.Value(u16) = .init(0),

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *SplitWork = @ptrCast(@alignCast(ctx));
        for (first..last) |t| {
            self.task(t) catch |err| self.first_error.store(@intFromError(err), .release);
        }
    }

    fn task(self: *SplitWork, t: usize) Error!void {
        const s = self.state;
        const k = t / self.ways;
        const nth = t % self.ways;
        const hidden = s.expert_hidden[k * s.shape.expert_hidden ..][0..s.shape.expert_hidden];
        const out = s.expert_out[k * s.shape.latent ..][0..s.shape.latent];
        const y = if (self.part == .w1) hidden else out;
        const x = if (self.part == .w1) s.latent_in else hidden;
        const first = y.len * nth / self.ways;
        const last = y.len * (nth + 1) / self.ways;
        try self.rows(self.ctx, s.choices[k].id, self.part, first, last, x, y);
        if (self.part == .w1) ops.reluSquaredClamp(hidden[first..last], hidden[first..last]);
    }
};

fn runSplit(exec: *const Context, s: *State, experts: Experts, rows: RowsFn) Error!void {
    for ([_]Part{ .w1, .w2 }) |part| {
        var work = SplitWork{ .state = s, .rows = rows, .ctx = experts.ctx, .part = part, .ways = s.expert_ways };
        const tasks = s.shape.top_k * s.expert_ways;
        exec.run(tasks, tasks, &work, SplitWork.range);
        const code = work.first_error.load(.acquire);
        if (code != 0) return @errorCast(@errorFromInt(code));
    }
}

pub fn runExperts(exec: *const Context, s: *State, experts: Experts) Error!void {
    if (s.integer != null and experts.view != null) return runIntegerOne(exec, s, experts);
    var work = ExpertWork{ .state = s, .experts = experts };
    if (s.serial_experts) {
        for (0..s.shape.top_k) |k| try work.one(k);
        return;
    }
    if (experts.rows) |rows| {
        if (s.expert_ways > 1) return runSplit(exec, s, experts, rows);
    }
    exec.run(s.shape.top_k, s.shape.top_k, &work, ExpertWork.range);
    const code = work.first_error.load(.acquire);
    if (code != 0) return @errorCast(@errorFromInt(code));
}

/// One token of the MoE sublayer. `streams_before_write` is the three residual streams as they
/// were before the mixer wrote, stream after stream. `normed_after_write` is the feed forward
/// norm of the read of the streams after the mixer write. `out` is the update.
pub fn moeStep(
    exec: *const Context,
    s: *State,
    w: loader.MoeWeights,
    experts: Experts,
    streams_before_write: []const f32,
    normed_after_write: []const f32,
    out: []f32,
) Error!void {
    const shape = s.shape;
    const dim = shape.dim;
    if (streams_before_write.len != streams * dim) return error.Malformed;
    if (normed_after_write.len != dim or out.len != dim) return error.Malformed;

    for (s.routed, 0..) |*mix, d| {
        var sum: f32 = 0;
        for (w.shortcut_reader, 0..) |logit, i| sum += ops.sigmoid(logit) * streams_before_write[i * dim + d];
        mix.* = sum;
    }
    ops.rmsNorm(s.shortcut, s.routed, w.shortcut_pre_norm, shape.eps);
    return moeFromShortcut(exec, s, w, experts, normed_after_write, out);
}

/// The sublayer from the point where `s.shortcut` holds the normed shortcut input. The
/// multi token prediction head enters here, because it has one stream and no mixing.
pub fn moeFromShortcut(
    exec: *const Context,
    s: *State,
    w: loader.MoeWeights,
    experts: Experts,
    normed_after_write: []const f32,
    out: []f32,
) Error!void {
    const shape = s.shape;
    const shared_h = s.hidden[0..shape.shared_hidden];
    try gemv.projectMany(exec, &.{
        .{ .out = s.logits, .tensor = w.gate, .x = s.shortcut },
        .{ .out = s.latent_in, .tensor = w.down_proj, .x = s.shortcut },
        .{ .out = shared_h, .tensor = w.shared_w1, .x = normed_after_write },
    }, s.scratch);
    ops.reluSquaredClamp(shared_h, shared_h);
    _ = try ops.route(s.choices, s.logits, w.router_biases, .{
        .top_k = @intCast(shape.top_k),
        .normalize = true,
        .scale = shape.routed_scale,
    });

    if (exec.tensix) |card| {
        if (card.hasLayer(experts.layer)) {
            try runCardExperts(exec, card, shape, experts.layer, &.{s.latent_in}, &.{s.choices}, &.{s.expert_out});
        } else try runExperts(exec, s, experts);
    } else try runExperts(exec, s, experts);

    @memset(s.latent_sum, 0);
    for (s.choices, 0..) |choice, k| {
        const y = s.expert_out[k * shape.latent ..][0..shape.latent];
        for (s.latent_sum, y) |*sum, v| sum.* += choice.weight * v;
    }
    ops.rmsNorm(s.latent_normed, s.latent_sum, w.routed_norm, shape.eps);
    try gemv.projectMany(exec, &.{
        .{ .out = s.routed, .tensor = w.up_proj, .x = s.latent_normed },
        .{ .out = s.shared, .tensor = w.shared_w2, .x = shared_h },
    }, s.scratch);

    for (out, s.routed, s.shared) |*o, r, sh| o.* = r + sh;
}

/// One token of the dense feed forward. `normed` is the feed forward norm of the stream read.
pub fn denseStep(exec: *const Context, s: *State, w: loader.DenseWeights, normed: []const f32, out: []f32) Error!void {
    const shape = s.shape;
    if (normed.len != shape.dim or out.len != shape.dim) return error.Malformed;

    const h = s.hidden[0..shape.dense_hidden];
    try gemv.gemvTensor(exec, h, w.w1, normed, s.scratch);
    ops.reluSquaredClamp(h, h);
    try gemv.gemvTensor(exec, out, w.w2, h, s.scratch);
}

/// The layer key of the experts of the multi token prediction head on the cards. No sublayer of
/// the model uses it.
pub const head_layer = std.math.maxInt(usize);

/// Experts read from the MXFP4 tensors of the multi token prediction head.
pub const MtpExperts = struct {
    weights: *const loader.MtpWeights,

    pub fn experts(self: *const MtpExperts) Experts {
        return .{ .ctx = self, .run = run, .rows = rows, .view = expertView, .layer = head_layer };
    }

    fn expertView(ctx: *const anyopaque, e: usize, part: Part) Error!mxfp4.ExpertView {
        const self: *const MtpExperts = @ptrCast(@alignCast(ctx));
        return self.weights.expert(e, switch (part) {
            .w1 => .w1,
            .w2 => .w2,
        });
    }

    fn rows(ctx: *const anyopaque, e: usize, part: Part, first: usize, last: usize, x: []const f32, y: []f32) Error!void {
        const self: *const MtpExperts = @ptrCast(@alignCast(ctx));
        const view = try self.weights.expert(e, switch (part) {
            .w1 => .w1,
            .w2 => .w2,
        });
        try mxfp4.gemvRows(y, view, view.cols(), x, first, last);
    }

    fn run(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) Error!void {
        const self: *const MtpExperts = @ptrCast(@alignCast(ctx));
        const w1 = try self.weights.expert(e, .w1);
        const w2 = try self.weights.expert(e, .w2);
        try mxfp4.expert(&.{}, y, w1, w2, x, hidden, &.{});
    }
};

/// Room for the per token values of a run of tokens, so each dense matrix is read once for
/// the run. The experts still run one token after another with the buffers of `State`.
pub const Batch = struct {
    shortcut: [][]f32,
    logits: [][]f32,
    latent_in: [][]f32,
    latent_normed: [][]f32,
    hidden: [][]f32,
    routed: [][]f32,
    shared: [][]f32,
    out_views: [][]f32,
    in_views: [][]const f32,
    hidden_in: [][]const f32,
    choices: [][]ops.Choice,
    expert_out: [][]f32,
    integer: IntegerScratch = .{},

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) error{OutOfMemory}!Batch {
        var self: Batch = std.mem.zeroInit(Batch, .{});
        errdefer self.free(gpa);
        self.shortcut = try rows(gpa, width, shape.dim);
        self.logits = try rows(gpa, width, shape.experts);
        self.latent_in = try rows(gpa, width, shape.latent);
        self.latent_normed = try rows(gpa, width, shape.latent);
        self.hidden = try rows(gpa, width, @max(shape.shared_hidden, shape.dense_hidden));
        self.routed = try rows(gpa, width, shape.dim);
        self.shared = try rows(gpa, width, shape.dim);
        self.out_views = try gpa.alloc([]f32, width);
        self.in_views = try gpa.alloc([]const f32, width);
        self.hidden_in = try gpa.alloc([]const f32, width);
        self.choices = try choiceRows(gpa, width, shape.top_k);
        self.expert_out = try rows(gpa, width, shape.top_k * shape.latent);
        return self;
    }

    /// Selects room for the integer expert math at the width of this batch.
    pub fn useInteger(self: *Batch, gpa: std.mem.Allocator, shape: Shape) error{OutOfMemory}!void {
        self.integer.free(gpa);
        self.integer = try IntegerScratch.alloc(gpa, shape, self.shortcut.len);
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        self.integer.free(gpa);
        if (self.choices.len > 0) {
            for (self.choices) |row| gpa.free(row);
            gpa.free(self.choices);
        }
        if (self.expert_out.len > 0) {
            for (self.expert_out) |row| gpa.free(row);
            gpa.free(self.expert_out);
        }
        if (self.hidden_in.len > 0) gpa.free(self.hidden_in);
        if (self.in_views.len > 0) gpa.free(self.in_views);
        if (self.out_views.len > 0) gpa.free(self.out_views);
        inline for (.{ "shared", "routed", "hidden", "latent_normed", "latent_in", "logits", "shortcut" }) |name| {
            const list = @field(self, name);
            if (list.len > 0) {
                for (list) |row| gpa.free(row);
                gpa.free(list);
            }
        }
        self.* = undefined;
    }

    fn choiceRows(gpa: std.mem.Allocator, count: usize, len: usize) error{OutOfMemory}![][]ops.Choice {
        const out = try gpa.alloc([]ops.Choice, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(ops.Choice, len);
            made += 1;
        }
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
};

/// The parts of `moeBatch` that each token does alone.
const Tokens = struct {
    b: *Batch,
    w: loader.MoeWeights,
    shape: Shape,
    befores: []const []const f32,
    outs: []const []f32,
    failed: std.atomic.Value(bool) = .init(false),

    fn range(comptime one: fn (self: *Tokens, t: usize) void) fn (*anyopaque, usize, usize, usize) void {
        return struct {
            fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
                for (first..last) |t| one(@ptrCast(@alignCast(ctx)), t);
            }
        }.run;
    }

    fn shortcut(self: *Tokens, t: usize) void {
        const dim = self.shape.dim;
        const mix = self.b.routed[t];
        @memset(mix, 0);
        for (self.w.shortcut_reader, 0..) |logit, i| {
            const gate = ops.sigmoid(logit);
            for (mix, self.befores[t][i * dim ..][0..dim]) |*m, v| m.* += gate * v;
        }
        ops.rmsNorm(self.b.shortcut[t], mix, self.w.shortcut_pre_norm, self.shape.eps);
    }

    fn choose(self: *Tokens, t: usize) void {
        const hidden = self.b.hidden[t][0..self.shape.shared_hidden];
        ops.reluSquaredClamp(hidden, hidden);
        _ = ops.route(self.b.choices[t], self.b.logits[t], self.w.router_biases, .{
            .top_k = @intCast(self.shape.top_k),
            .normalize = true,
            .scale = self.shape.routed_scale,
        }) catch self.failed.store(true, .release);
    }

    fn combine(self: *Tokens, t: usize) void {
        const latent = self.shape.latent;
        // The normed row is also the room for the sum.
        const sum = self.b.latent_normed[t];
        @memset(sum, 0);
        for (self.b.choices[t], 0..) |choice, k| {
            for (sum, self.b.expert_out[t][k * latent ..][0..latent]) |*v, y| v.* += choice.weight * y;
        }
        ops.rmsNorm(sum, sum, self.w.routed_norm, self.shape.eps);
    }

    fn finish(self: *Tokens, t: usize) void {
        for (self.outs[t], self.b.routed[t], self.b.shared[t]) |*o, r, s| o.* = r + s;
    }
};

/// `moeStep` for several tokens in order. Every dense matrix is read once for all of them,
/// and each token gets the values that `moeStep` gives it. `befores[t]` and `normeds[t]` are
/// the inputs of token `t`, and `outs[t]` gets its update.
pub fn moeBatch(
    exec: *const Context,
    s: *State,
    b: *Batch,
    scratch: gemv.BatchScratch,
    w: loader.MoeWeights,
    experts: Experts,
    befores: []const []const f32,
    normeds: []const []const f32,
    outs: []const []f32,
) Error!void {
    const shape = s.shape;
    const dim = shape.dim;
    const n = outs.len;
    if (befores.len != n or normeds.len != n or n > b.shortcut.len) return error.Malformed;

    for (0..n) |t| {
        if (befores[t].len != streams * dim or normeds[t].len != dim or outs[t].len != dim) return error.Malformed;
    }
    var tokens: Tokens = .{ .b = b, .w = w, .shape = shape, .befores = befores, .outs = outs };
    exec.run(n, n, &tokens, Tokens.range(Tokens.shortcut));
    for (0..n) |t| b.in_views[t] = b.shortcut[t];
    try products(exec, scratch, n, &.{
        .{ .tensor = w.gate, .rows = b.logits, .len = 0, .xs = b.in_views[0..n] },
        .{ .tensor = w.down_proj, .rows = b.latent_in, .len = 0, .xs = b.in_views[0..n] },
        .{ .tensor = w.shared_w1, .rows = b.hidden, .len = shape.shared_hidden, .xs = normeds },
    });

    exec.run(n, n, &tokens, Tokens.range(Tokens.choose));
    if (tokens.failed.load(.acquire)) return error.ComputeFailed;
    const on_card = exec.tensix != null and exec.tensix.?.hasLayer(experts.layer);
    if (on_card) try runCardExperts(exec, exec.tensix.?, shape, experts.layer, b.latent_in[0..n], b.choices[0..n], b.expert_out[0..n]);
    const integer = !on_card and s.integer != null and experts.view != null;
    if (integer) {
        if (n > max_run) return error.Malformed;
        var latents: [max_run][]const f32 = undefined;
        for (latents[0..n], b.latent_in[0..n]) |*view, row| view.* = row;
        try runIntegerExperts(exec, s, &b.integer, experts, latents[0..n], b.choices[0..n], b.expert_out[0..n], null);
    }
    for (0..n) |t| {
        if (!integer and !on_card) {
            @memcpy(s.latent_in, b.latent_in[t]);
            @memcpy(s.choices, b.choices[t]);
            try runExperts(exec, s, experts);
            @memcpy(b.expert_out[t], s.expert_out);
        }
    }
    exec.run(n, n, &tokens, Tokens.range(Tokens.combine));
    for (0..n) |t| b.in_views[t] = b.latent_normed[t];
    for (0..n) |t| b.hidden_in[t] = b.hidden[t][0..shape.shared_hidden];
    try products(exec, scratch, n, &.{
        .{ .tensor = w.up_proj, .rows = b.routed, .len = 0, .xs = b.in_views[0..n] },
        .{ .tensor = w.shared_w2, .rows = b.shared, .len = 0, .xs = b.hidden_in[0..n] },
    });

    exec.run(n, n, &tokens, Tokens.range(Tokens.finish));
}

fn runCardExperts(exec: *const Context, card: *tensix.Tensix, shape: Shape, layer: usize, latents: []const []const f32, choices: []const []const ops.Choice, outs: []const []f32) Error!void {
    var members: [max_groups]tensix.Member = undefined;
    var groups: [max_groups]tensix.Group = undefined;
    var count: usize = 0;
    var used: usize = 0;
    if (latents.len * shape.top_k > max_groups) return error.Malformed;
    for (choices, 0..) |list, t| for (list) |choice| {
        const known = for (groups[0..count]) |g| {
            if (g.expert == choice.id) break true;
        } else false;
        if (known) continue;
        const first = used;
        for (choices[t..], t..) |other, u| for (other, 0..) |c, slot| if (c.id == choice.id) {
            members[used] = .{ .token = @intCast(u), .slot = @intCast(slot) };
            used += 1;
        };
        groups[count] = .{ .expert = choice.id, .members = members[first..used] };
        count += 1;
    };
    card.experts(exec, layer, latents, groups[0..count], outs) catch |err| {
        std.log.err("Tenstorrent card: {t}", .{err});
        return error.Malformed;
    };
}

const Activate = struct {
    rows: []const []f32,
    len: usize,

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Activate = @ptrCast(@alignCast(ctx));
        for (self.rows[first..last]) |row| ops.reluSquaredClamp(row[0..self.len], row[0..self.len]);
    }
};

/// `denseStep` for several tokens in order.
pub fn denseBatch(
    exec: *const Context,
    s: *State,
    b: *Batch,
    scratch: gemv.BatchScratch,
    w: loader.DenseWeights,
    normeds: []const []const f32,
    outs: []const []f32,
) Error!void {
    const shape = s.shape;
    const n = outs.len;
    if (normeds.len != n or n > b.shortcut.len) return error.Malformed;

    try products(exec, scratch, n, &.{.{ .tensor = w.w1, .rows = b.hidden, .len = shape.dense_hidden, .xs = normeds }});
    var work: Activate = .{ .rows = b.hidden[0..n], .len = shape.dense_hidden };
    exec.run(n, n, &work, Activate.range);
    for (0..n) |t| b.hidden_in[t] = b.hidden[t][0..shape.dense_hidden];
    try gemv.projectBatchMany(exec, &.{.{ .outs = outs, .tensor = w.w2, .xs = b.hidden_in[0..n] }}, scratch);
}

/// One matrix of `products`. The output of token `t` is `rows[t]`, cut to `len` values when `len` is not zero.
const Product = struct { tensor: Tensor, rows: [][]f32, len: usize, xs: []const []const f32 };

const max_run = 32;

/// Multiplies each matrix with its inputs, as one group.
fn products(exec: *const Context, scratch: gemv.BatchScratch, n: usize, items: []const Product) Error!void {
    if (n > max_run or items.len > 3) return error.Malformed;
    var views: [3][max_run][]f32 = undefined;
    var list: [3]gemv.BatchProjection = undefined;
    for (items, views[0..items.len], list[0..items.len]) |item, *column, *entry| {
        const len = if (item.len == 0) @as(usize, @intCast(item.tensor.dims[0])) else item.len;
        for (column[0..n], item.rows[0..n]) |*view, row| view.* = row[0..len];
        entry.* = .{ .outs = column[0..n], .tensor = item.tensor, .xs = item.xs };
    }
    try gemv.projectBatchMany(exec, list[0..items.len], scratch);
}

/// Buffers of the integer expert path for `width` tokens.
pub const IntegerScratch = struct {
    q0: []i8 = &.{},
    d0: []f32 = &.{},
    q1: []i8 = &.{},
    d1: []f32 = &.{},
    hidden: []f32 = &.{},
    width: usize = 0,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) error{OutOfMemory}!IntegerScratch {
        const per_hidden = width * shape.top_k * shape.expert_hidden;
        const q0 = try gpa.alloc(i8, width * shape.latent);
        errdefer gpa.free(q0);
        const d0 = try gpa.alloc(f32, width * shape.latent / mxfp4_int.block);
        errdefer gpa.free(d0);
        const q1 = try gpa.alloc(i8, per_hidden);
        errdefer gpa.free(q1);
        const d1 = try gpa.alloc(f32, per_hidden / mxfp4_int.block);
        errdefer gpa.free(d1);
        const hidden = try gpa.alloc(f32, per_hidden);
        return .{ .q0 = q0, .d0 = d0, .q1 = q1, .d1 = d1, .hidden = hidden, .width = width };
    }

    pub fn free(self: *IntegerScratch, gpa: std.mem.Allocator) void {
        gpa.free(self.hidden);
        gpa.free(self.d1);
        gpa.free(self.q1);
        gpa.free(self.d0);
        gpa.free(self.q0);
        self.* = .{};
    }
};

/// Most tokens in one grouped expert run.
const max_grouped = 48;
const max_groups = 480;

const Member = struct { token: u8, slot: u8 };
const Group = struct { expert: usize, count: usize = 0, members: [max_grouped]Member = undefined };

/// One task is a slice of the rows of one matrix of one distinct expert, for every token that chose it.
const IntegerWork = struct {
    kernels: *const mxfp4_int.Kernels,
    experts: Experts,
    view: ViewFn,
    shape: Shape,
    scratch: *IntegerScratch,
    groups: []const Group,
    outs: []const []f32,
    part: Part,
    ways: usize,
    first_error: std.atomic.Value(u16) = .init(0),

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *IntegerWork = @ptrCast(@alignCast(ctx));
        for (first..last) |t| self.task(t) catch |err| self.first_error.store(@intFromError(err), .release);
    }

    fn task(self: *IntegerWork, index: usize) Error!void {
        const shape = self.shape;
        const w1 = self.part == .w1;
        const near = if (self.experts.near) |n| n.task(index, self.groups.len) else null;
        const group = self.groups[if (near) |at| at.expert else index / self.ways];
        const nth = if (near) |at| at.nth else index % self.ways;
        const rows = if (w1) shape.expert_hidden else shape.latent;
        const lo, const hi = if (near != null) self.experts.near.?.slice(self.part, nth) else [2]usize{
            rows / mxfp4_int.block * nth / self.ways * mxfp4_int.block,
            rows / mxfp4_int.block * (nth + 1) / self.ways * mxfp4_int.block,
        };
        if (lo == hi) return;
        const from: near_experts.Rows = if (near) |at| self.experts.near.?.rows(self.experts.layer, group.expert, self.part, at.bank) else from: {
            const view = try self.view(self.experts.ctx, group.expert, self.part);
            break :from .{ .weights = view.w.data.ptr, .scales = view.scale.data.ptr, .first = 0 };
        };
        const blocks = (if (w1) shape.latent else shape.expert_hidden) / mxfp4_int.block;
        const sc = self.scratch;
        var done: usize = 0;
        while (done < group.count) {
            const take = @min(group.count - done, @as(usize, if (near != null) 4 else 3));
            const members = group.members[done..][0..take];
            var row = lo;
            while (row < hi) : (row += 4) {
                const weights = from.weights + (row - from.first) * blocks * 16;
                const exps = from.scales + (row - from.first) * blocks;
                if (near != null) {
                    inline for (&self.kernels.quad, 1..) |*kernel, acts| if (take == acts) {
                        var a: mxfp4_int.Activations(acts) = undefined;
                        for (members, 0..) |m, v| self.fill(&a, v, m, row);
                        a.blocks = blocks;
                        kernel.call(weights, exps, &a, &mxfp4_int.table, &mxfp4_int.widen);
                    };
                    continue;
                }
                switch (take) {
                    1 => {
                        const m = members[0];
                        self.kernels.dot.call(weights, exps, self.input(sc, m, true).ptr, self.input(sc, m, false).ptr, blocks, &mxfp4_int.table, &mxfp4_int.scales, self.output(m).ptr + row);
                    },
                    2 => {
                        var a: mxfp4_int.Activations(2) = undefined;
                        for (members, 0..) |m, v| self.fill(&a, v, m, row);
                        a.blocks = blocks;
                        self.kernels.two.call(weights, exps, &a, &mxfp4_int.table, &mxfp4_int.scales);
                    },
                    else => {
                        var a: mxfp4_int.Activations(3) = undefined;
                        for (members, 0..) |m, v| self.fill(&a, v, m, row);
                        a.blocks = blocks;
                        self.kernels.three.call(weights, exps, &a, &mxfp4_int.table, &mxfp4_int.scales);
                    },
                }
            }
            done += take;
        }
        if (!w1) return;
        for (group.members[0..group.count]) |m| {
            const y = self.output(m);
            ops.reluSquaredClamp(y[lo..hi], y[lo..hi]);
            const at = (@as(usize, m.token) * shape.top_k + m.slot) * shape.expert_hidden;
            self.kernels.quantize.call(y.ptr + lo, sc.q1[at + lo ..].ptr, sc.d1[(at + lo) / mxfp4_int.block ..].ptr, (hi - lo) / mxfp4_int.block, &mxfp4_int.swap);
        }
    }

    fn fill(self: *IntegerWork, a: anytype, v: usize, m: Member, row: usize) void {
        a.q[v] = self.input(self.scratch, m, true).ptr;
        a.d[v] = self.input(self.scratch, m, false).ptr;
        a.out[v] = self.output(m).ptr + row;
    }

    /// The quantized values when `values` is set, otherwise the scales of the input of a member.
    fn input(self: *IntegerWork, sc: *IntegerScratch, m: Member, comptime values: bool) if (values) []const i8 else []const f32 {
        const shape = self.shape;
        const t: usize = m.token;
        if (self.part == .w1) {
            return if (values) sc.q0[t * shape.latent ..][0..shape.latent] else sc.d0[t * shape.latent / mxfp4_int.block ..][0 .. shape.latent / mxfp4_int.block];
        }
        const at = (t * shape.top_k + m.slot) * shape.expert_hidden;
        return if (values) sc.q1[at..][0..shape.expert_hidden] else sc.d1[at / mxfp4_int.block ..][0 .. shape.expert_hidden / mxfp4_int.block];
    }

    fn output(self: *IntegerWork, m: Member) []f32 {
        const shape = self.shape;
        const t: usize = m.token;
        if (self.part == .w1) {
            const at = (t * shape.top_k + m.slot) * shape.expert_hidden;
            return self.scratch.hidden[at..][0..shape.expert_hidden];
        }
        return self.outs[t][@as(usize, m.slot) * shape.latent ..][0..shape.latent];
    }
};

/// Both matrices of all experts in one range of the pool. A slice of the second matrix waits for
/// the first matrix of its own expert only.
const Joined = struct {
    const max_banks = 16;
    const Cursor = struct { next: std.atomic.Value(usize) align(std.atomic.cache_line) = .init(0) };

    works: [2]*IntegerWork,
    near: *const near_experts.Near,
    count: usize,
    cursors: [max_banks][2]Cursor = @splat(@splat(.{})),
    /// Slices of the first matrix that are not done, for each expert.
    left: [max_groups]std.atomic.Value(u32) = @splat(.init(near_experts.ways)),

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Joined = @ptrCast(@alignCast(ctx));
        for (first..last) |_| self.work(self.near.home(slot));
    }

    fn work(self: *Joined, home: usize) void {
        const banks = self.near.banks.len;
        while (self.claim(home, 0)) |i| self.expand(i);
        for (0..banks) |b| {
            while (self.claim((home + b) % banks, 1)) |i| {
                const left = &self.left[self.near.task(i, self.count).expert];
                // When no slice is left to claim, other workers have all of them in progress.
                while (left.load(.acquire) != 0) {
                    for (0..banks) |o| {
                        self.expand(self.claim((home + o) % banks, 0) orelse continue);
                        break;
                    } else std.atomic.spinLoopHint();
                }
                self.run(1, i);
            }
        }
    }

    fn claim(self: *Joined, bank: usize, part: usize) ?usize {
        const b = &self.near.banks[bank];
        const next = &self.cursors[bank][part].next;
        const total = self.count * (b.end - b.first);
        if (next.load(.monotonic) >= total) return null;
        const at = next.fetchAdd(1, .monotonic);
        return if (at < total) self.count * b.first + at else null;
    }

    fn expand(self: *Joined, index: usize) void {
        self.run(0, index);
        _ = self.left[self.near.task(index, self.count).expert].fetchSub(1, .release);
    }

    fn run(self: *Joined, part: usize, index: usize) void {
        const w = self.works[part];
        w.task(index) catch |err| w.first_error.store(@intFromError(err), .release);
    }
};

/// The routed experts of `n` tokens by integer math. `latents[t]` and `choices[t]` are the input and
/// the routing of token `t`, and `outs[t]` receives the `top_k * latent` expert outputs. A matrix of
/// an expert that several tokens chose is read once for all of them. Each token gets the values
/// that a run of that token alone gives. Copies in `near` use another kernel, which rounds
/// its sums in another order. The caller runs `during` while the pool works.
pub fn runIntegerExperts(
    exec: *const Context,
    s: *State,
    scratch: *IntegerScratch,
    experts: Experts,
    latents: []const []const f32,
    choices: []const []const ops.Choice,
    outs: []const []f32,
    during: ?pool.CallerTask,
) Error!void {
    const kernels = s.integer orelse return error.Malformed;
    const view = experts.view orelse return error.Malformed;
    const shape = s.shape;
    const n = latents.len;
    if (n == 0 or n > max_grouped or n > scratch.width or choices.len != n or outs.len != n) return error.Malformed;
    if (shape.latent % mxfp4_int.block != 0 or shape.expert_hidden % mxfp4_int.block != 0) return error.Malformed;

    var groups: [max_groups]Group = undefined;
    var count: usize = 0;
    for (0..n) |t| {
        for (choices[t], 0..) |choice, k| {
            var g: usize = 0;
            while (g < count and groups[g].expert != choice.id) g += 1;
            if (g == count) {
                if (count == max_groups) return error.Malformed;
                groups[count] = .{ .expert = choice.id };
                count += 1;
            }
            groups[g].members[groups[g].count] = .{ .token = @intCast(t), .slot = @intCast(k) };
            groups[g].count += 1;
        }
        s.integer.?.quantize.call(latents[t].ptr, scratch.q0[t * shape.latent ..].ptr, scratch.d0[t * shape.latent / mxfp4_int.block ..].ptr, shape.latent / mxfp4_int.block, &mxfp4_int.swap);
    }
    const ways = if (experts.near != null) near_experts.ways else @max(s.expert_ways, 1);
    var works: [2]IntegerWork = undefined;
    for (&works, [_]Part{ .w1, .w2 }) |*work, part| work.* = .{
        .kernels = kernels,
        .experts = experts,
        .view = view,
        .shape = shape,
        .scratch = scratch,
        .groups = groups[0..count],
        .outs = outs,
        .part = part,
        .ways = ways,
    };
    if (experts.near) |near| if (count > 0 and near.banks.len <= Joined.max_banks) {
        var joined = Joined{ .works = .{ &works[0], &works[1] }, .near = near, .count = count };
        exec.runChunked(exec.workers(), exec.workers(), 1, &joined, Joined.range, during);
        for (&works) |*work| {
            const code = work.first_error.load(.acquire);
            if (code != 0) return @errorCast(@errorFromInt(code));
        }
        return;
    };
    for (&works, [_]Part{ .w1, .w2 }) |*work, part| {
        const tasks = count * ways;
        exec.runAlongside(tasks, tasks, work, IntegerWork.range, if (part == .w1) during else null);
        const code = work.first_error.load(.acquire);
        if (code != 0) return @errorCast(@errorFromInt(code));
    }
}

fn runIntegerOne(exec: *const Context, s: *State, experts: Experts) Error!void {
    const outs = [_][]f32{s.expert_out};
    const latents = [_][]const f32{s.latent_in};
    const choices = [_][]const ops.Choice{s.choices};
    return runIntegerExperts(exec, s, &s.integer_scratch, experts, &latents, &choices, &outs, null);
}
