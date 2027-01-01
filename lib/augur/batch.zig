//! The feed forward block over several tokens at once.
//!
//! Prefill reads 13.8 GB of weights per token and spends 57% of that in here at about
//! 70 Gmac/s, so it is memory bound rather than arithmetic bound. Serving a whole chunk of
//! tokens from one pass over the weights is what that buys back. `gemv.gemvBatch` is the
//! kernel and `profile` is where the 57% comes from.
//!
//! Every result is identical to the one token path down to the last bit: the same kernel runs
//! over the same values in the same order, and each token's experts are applied in ascending
//! id just as `ops.route` returns them. A test holds the two paths to exact equality, because
//! anything looser lets a second implementation of the decoder drift away from the first.

const std = @import("std");
const ops = @import("ops.zig");
const block = @import("block.zig");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const augur_weights = @import("augur-weights");

const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error;

/// Room for one chunk. Sized from the widest feed forward in the model, because a chunk
/// crosses dense and sparse layers and the dense one is several times wider.
pub const Scratch = struct {
    width: usize,
    hidden: usize,
    ffn: usize,

    normed: [][]f32,
    gate: [][]f32,
    act: [][]f32,
    routed: [][]f32,
    expert_out: [][]f32,
    logits: [][]f32,
    choices: []ops.Choice,
    picks: []Pick,

    /// One view array per purpose. Sharing one would alias, because a call reads its inputs
    /// through a view while writing its own.
    in_views: [][]const f32,
    act_views: [][]const f32,
    gate_views: [][]f32,
    up_views: [][]f32,
    out_views: [][]f32,

    gemv: gemv_mod.BatchScratch,

    /// One token's claim on one expert.
    pub const Pick = struct {
        expert: u32,
        token: u32,
        weight: f32,
    };

    pub fn alloc(
        gpa: std.mem.Allocator,
        exec: *const Context,
        width: usize,
        hidden: usize,
        ffn: usize,
        experts: usize,
        top_k: usize,
    ) Error!Scratch {
        var self: Scratch = std.mem.zeroInit(Scratch, .{
            .width = width,
            .hidden = hidden,
            .ffn = ffn,
        });
        errdefer self.free(gpa);

        self.normed = try rows(gpa, width, hidden);
        self.gate = try rows(gpa, width, 2 * ffn);
        self.act = try rows(gpa, width, ffn);
        self.routed = try rows(gpa, width, hidden);
        self.expert_out = try rows(gpa, width, hidden);
        self.logits = try rows(gpa, width, experts);
        self.choices = try gpa.alloc(ops.Choice, width * top_k);
        self.picks = try gpa.alloc(Pick, width * top_k);
        self.in_views = try gpa.alloc([]const f32, width);
        self.act_views = try gpa.alloc([]const f32, width);
        self.gate_views = try gpa.alloc([]f32, width);
        self.up_views = try gpa.alloc([]f32, width);
        self.out_views = try gpa.alloc([]f32, width);
        self.gemv = try gemv_mod.BatchScratch.alloc(gpa, exec, width, @max(hidden, ffn));
        return self;
    }

    pub fn free(self: *Scratch, gpa: std.mem.Allocator) void {
        if (self.gemv.quant.len > 0) self.gemv.free(gpa);
        gpa.free(self.out_views);
        gpa.free(self.up_views);
        gpa.free(self.gate_views);
        gpa.free(self.act_views);
        gpa.free(self.in_views);
        gpa.free(self.picks);
        gpa.free(self.choices);
        freeRows(gpa, self.logits);
        freeRows(gpa, self.expert_out);
        freeRows(gpa, self.routed);
        freeRows(gpa, self.act);
        freeRows(gpa, self.gate);
        freeRows(gpa, self.normed);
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

/// The dense feed forward over `xs`, writing `outs`.
pub fn denseFfn(
    exec: *const Context,
    outs: []const []f32,
    xs: []const []const f32,
    weights: block.DenseFfn,
    params: block.FfnParams,
    scratch: *Scratch,
) Error!void {
    const width = xs.len;
    std.debug.assert(outs.len == width);
    std.debug.assert(width <= scratch.width);

    for (scratch.normed[0..width], xs) |normed, x| {
        ops.rmsNorm(normed, x, weights.norm_weight, params.eps);
    }
    for (scratch.in_views[0..width], scratch.normed[0..width]) |*dst, src| dst.* = src;

    try onNormed(
        exec,
        outs,
        scratch.in_views[0..width],
        weights.gate,
        weights.up,
        weights.down,
        params,
        scratch,
    );
}

/// The sparse feed forward over `xs`, writing `outs`.
pub fn sparseFfn(
    exec: *const Context,
    outs: []const []f32,
    xs: []const []const f32,
    weights: block.SparseFfn,
    params: block.MoeParams,
    scratch: *Scratch,
) Error!void {
    const width = xs.len;
    std.debug.assert(outs.len == width);
    std.debug.assert(width <= scratch.width);

    const top_k = @as(usize, params.router.top_k);

    for (scratch.normed[0..width], xs) |normed, x| {
        ops.rmsNorm(normed, x, weights.norm_weight, params.ffn.eps);
    }
    const normed = scratch.normed[0..width];
    for (scratch.in_views[0..width], normed) |*dst, src| dst.* = src;

    try gemv_mod.gemvBatchTensor(
        exec,
        scratch.logits[0..width],
        weights.router,
        scratch.in_views[0..width],
        scratch.gemv,
    );

    // The picks are gathered and then sorted by expert, so each expert's weights are read
    // once for every token that chose it rather than once per token.
    var count: usize = 0;
    for (0..width) |t| {
        const slot = scratch.choices[t * top_k ..][0..top_k];
        const chosen = try ops.route(slot, scratch.logits[t], weights.router_bias, params.router);
        for (chosen) |choice| {
            scratch.picks[count] = .{
                .expert = choice.id,
                .token = @intCast(t),
                .weight = choice.weight,
            };
            count += 1;
        }
        @memset(scratch.routed[t], 0.0);
    }

    const picks = scratch.picks[0..count];
    std.mem.sortUnstable(Scratch.Pick, picks, {}, byExpertThenToken);

    var at: usize = 0;
    while (at < picks.len) {
        const expert = picks[at].expert;
        var end = at;
        while (end < picks.len and picks[end].expert == expert) end += 1;
        const taken = end - at;

        for (0..taken) |i| {
            scratch.in_views[i] = normed[picks[at + i].token];
            scratch.out_views[i] = scratch.expert_out[i];
        }

        // The dims have to live here rather than inside the helper: a tensor pointing at a
        // callee's stack frame dies with it, and only ReleaseFast shows that.
        var gate_dims: [2]u64 = undefined;
        var down_dims: [2]u64 = undefined;
        var tensors: [3]Tensor = undefined;
        try block.expertSpans(
            .{
                .gate_exps = weights.gate_exps,
                .up_exps = weights.up_exps,
                .down_exps = weights.down_exps,
            },
            expert,
            &gate_dims,
            &down_dims,
            &tensors,
        );

        try onNormed(
            exec,
            scratch.out_views[0..taken],
            scratch.in_views[0..taken],
            tensors[0],
            tensors[1],
            tensors[2],
            params.ffn,
            scratch,
        );

        for (0..taken) |i| {
            const pick = picks[at + i];
            const from = scratch.expert_out[i];
            const into = scratch.routed[pick.token];
            for (into, from) |*acc, v| acc.* += pick.weight * v;
        }
        at = end;
    }

    if (weights.shared) |shared| {
        const shared_weights: block.DenseFfn = .{
            .norm_weight = weights.norm_weight,
            .gate = shared.gate,
            .up = shared.up,
            .down = shared.down,
        };
        // The one token path norms the ORIGINAL input again for the shared expert, so the
        // normed values from above cannot be reused here.
        for (scratch.out_views[0..width], scratch.expert_out[0..width]) |*dst, src| dst.* = src;
        try denseFfn(exec, scratch.out_views[0..width], xs, shared_weights, params.ffn, scratch);

        for (outs, scratch.routed[0..width], scratch.expert_out[0..width]) |out, routed, sh| {
            for (out, routed, sh) |*dst, a, b| dst.* = a + b;
        }
        return;
    }

    for (outs, scratch.routed[0..width]) |out, routed| @memcpy(out, routed);
}

/// Ascending expert, then ascending token, so each token's experts are summed in the order
/// `ops.route` hands them back and the totals come out bit for bit the same.
fn byExpertThenToken(_: void, a: Scratch.Pick, b: Scratch.Pick) bool {
    if (a.expert != b.expert) return a.expert < b.expert;
    return a.token < b.token;
}

fn onNormed(
    exec: *const Context,
    outs: []const []f32,
    normed: []const []const f32,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    params: block.FfnParams,
    scratch: *Scratch,
) Error!void {
    const width = normed.len;
    if (gate.dims.len != 2) return error.Malformed;
    const ffn = std.math.cast(usize, gate.dims[0]) orelse return error.Malformed;
    if (ffn > scratch.ffn) return error.Malformed;

    // The buffers are sized for the widest feed forward in the model, so a narrower matrix
    // is given a view of the right length rather than the whole row.
    for (scratch.gate_views[0..width], scratch.gate[0..width]) |*dst, row| dst.* = row[0..ffn];
    for (scratch.up_views[0..width], scratch.gate[0..width]) |*dst, row| dst.* = row[ffn .. 2 * ffn];

    if (gemv_mod.onDevice(exec, &.{ gate, up }) and gate.quant == .q8_0 and up.quant == .q8_0) {
        for (scratch.gate_views[0..width], scratch.gate[0..width]) |*view, pair| view.* = pair[0 .. 2 * ffn];
        try gemv_mod.projectBatchTogether(exec, scratch.gate_views[0..width], &.{ gate, up }, normed, scratch.gemv.rows);
        for (scratch.gate_views[0..width]) |*view| view.* = view.*[0..ffn];
    } else {
        try gemv_mod.gemvBatchTensor(exec, scratch.gate_views[0..width], gate, normed, scratch.gemv);
        try gemv_mod.gemvBatchTensor(exec, scratch.up_views[0..width], up, normed, scratch.gemv);
    }

    if (width == 2 and ffn >= 4096 and ffn % 256 == 0 and exec.workers() > 1 and gemv_mod.deviceProjections(exec)) {
        activatePair(exec, scratch, params, ffn);
    } else for (0..width) |i| {
        const act = scratch.act[i][0..ffn];
        const g = scratch.gate_views[i];
        const u = scratch.up_views[i];
        if (params.swiglu_limit) |limit| {
            ops.swigluClamp(act, g, u, params.alpha, limit);
        } else {
            ops.swiglu(act, g, u);
        }
        scratch.act_views[i] = act;
    }

    try gemv_mod.gemvBatchTensor(exec, outs, down, scratch.act_views[0..width], scratch.gemv);
}

/// Gate and up are complete. Split the two independent SwiGLU
/// rows into 256-element ranges before submitting the down projection.
fn activatePair(exec: *const Context, scratch: *Scratch, params: block.FfnParams, ffn: usize) void {
    const Work = struct {
        scratch: *Scratch,
        params: block.FfnParams,
        blocks: usize,

        fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (first..last) |index| {
                const t = index / self.blocks;
                const offset = index % self.blocks * 256;
                const act = self.scratch.act[t][offset..][0..256];
                const g = self.scratch.gate_views[t][offset..][0..256];
                const u = self.scratch.up_views[t][offset..][0..256];
                if (self.params.swiglu_limit) |limit| {
                    ops.swigluClamp(act, g, u, self.params.alpha, limit);
                } else {
                    ops.swiglu(act, g, u);
                }
            }
        }
    };
    var work = Work{ .scratch = scratch, .params = params, .blocks = ffn / 256 };
    exec.run(2 * work.blocks, exec.workers(), &work, Work.run);
    for (0..2) |i| scratch.act_views[i] = scratch.act[i][0..ffn];
}

test "paired dense activation preserves both rows and unused scratch" {
    const a = std.testing.allocator;
    const n = 17 * 256;
    var scratch = try Scratch.alloc(a, &.{}, 2, 128, n + 32, 1, 1);
    defer scratch.free(a);
    var rng = std.Random.DefaultPrng.init(187);
    for (0..2) |i| {
        for (scratch.gate[i]) |*x| x.* = rng.random().float(f32) * 20 - 10;
        scratch.gate_views[i] = scratch.gate[i][0..n];
        scratch.up_views[i] = scratch.gate[i][n..][0..n];
    }
    const pool = try @import("pool.zig").Pool.init(a, 4);
    defer pool.deinit(a);
    const exec: Context = .{ .pool = pool, .ways = pool.slots() };
    for ([_]?f32{ null, 3 }) |limit| {
        for (scratch.act) |row| @memset(row, -123);
        activatePair(&exec, &scratch, .{ .eps = 1e-5, .swiglu_limit = limit, .alpha = 1.7 }, n);
        for (0..2) |i| {
            var expected: [n]f32 = undefined;
            const g = scratch.gate_views[i];
            const u = scratch.up_views[i];
            if (limit) |v| ops.swigluClamp(&expected, g, u, 1.7, v) else ops.swiglu(&expected, g, u);
            try std.testing.expectEqualSlices(f32, &expected, scratch.act_views[i]);
            for (scratch.act[i][n..]) |v| try std.testing.expectEqual(@as(f32, -123), v);
        }
    }
}
