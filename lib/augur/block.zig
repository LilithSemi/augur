const std = @import("std");
const augur_weights = @import("augur-weights");
const ops = @import("ops.zig");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;
const Error = augur_weights.Error;
const quant = augur_weights.quant;

pub const DenseFfn = struct {
    norm_weight: []const f32,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
};

pub const FfnParams = struct {
    eps: f32,
    swiglu_limit: ?f32 = null,
    alpha: f32 = 1.0,
};

pub const Scratch = struct {
    normed: []f32,
    gate_up: []f32,
    gate: []f32,
    up: []f32,
    act: []f32,
    row: []f32,
    options: gemv_mod.Options = .{},

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, hidden: usize, ffn: usize) !Scratch {
        const normed = try allocator.alloc(f32, hidden);
        const gate_up = try allocator.alloc(f32, 2 * ffn);
        const act = try allocator.alloc(f32, ffn);
        // The matrix kernels want one dequant row per worker, so this rides `scratchLen`.
        const row = try allocator.alloc(f32, gemv_mod.scratchLen(exec, @max(hidden, ffn)));

        return Scratch{
            .normed = normed,
            .gate_up = gate_up,
            .gate = gate_up[0..ffn],
            .up = gate_up[ffn..],
            .act = act,
            .row = row,
        };
    }

    pub fn free(self: Scratch, allocator: std.mem.Allocator) void {
        allocator.free(self.normed);
        allocator.free(self.gate_up);
        allocator.free(self.act);
        allocator.free(self.row);
    }
};

pub const SparseFfn = struct {
    norm_weight: []const f32,
    router: Tensor,
    router_bias: ?[]const f32,
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
    shared: ?DenseFfnWeights = null,
    packed_gate_up: ?[]align(std.heap.page_size_min) u8 = null,

    resident_down: ?[]align(std.heap.page_size_min) u8 = null,
    // The ordinary tensor remains a GGUF view when resident rows are grouped.
    down_layout: enum { raw, iq4_four, q6_expanded } = .raw,
    // Only the group count survives packing. No scheduler borrow is needed.
    expert_groups: usize = 1,

    fn groupedDown(self: *const SparseFfn) ?[]const u8 {
        return if (self.down_layout != .raw) self.resident_down else null;
    }

    const Cluster = @import("pool.zig").Cluster;

    // Align the NUMA policy boundary to the closest page. The logical row
    // boundaries stay unchanged so prefill and decode share the same tensors.
    fn placeRows(topology: ?*const Cluster, dst: []align(std.heap.page_size_min) u8, nodes: augur_weights.numa.Nodes, matrices: usize, tiles: usize) ?usize {
        const cluster = topology orelse return null;
        const page = std.heap.pageSize();
        const span = dst.len / matrices;
        const groups = cluster.groups;
        if (groups.len < 2 or tiles % groups.len != 0 or dst.len % matrices != 0) return null;
        for (groups) |group| if (group.count * groups.len != cluster.workers.len) return null;
        if (span % page != 0 or span / page < groups.len) return null;
        for (groups) |group| if (!nodes.contains(group.node)) return null;
        for (0..matrices) |m| {
            var first = m * span;
            for (groups, 1..) |group, i| {
                const end = m * span + ((span / page * i + groups.len / 2) / groups.len) * page;
                if (!nodes.placeRows(@alignCast(dst[first..end]), group.node)) return null;
                first = end;
            }
        }
        return groups.len;
    }

    /// File-backed pages may already be concentrated on one node. Copy the
    /// quantized rows into the bound destination, grouping IQ4 when the host JIT can use it.
    pub fn placeDown(self: *SparseFfn, exec: *const Context, nodes: augur_weights.numa.Nodes) (Error || error{PlacementFailed})!usize {
        return self.placeDownFor(exec, nodes, null);
    }

    pub fn placeDownFor(self: *SparseFfn, exec: *const Context, nodes: augur_weights.numa.Nodes, topology: ?*const Cluster) (Error || error{PlacementFailed})!usize {
        return self.placeDownLayout(exec, nodes, topology, false);
    }

    pub fn placeDownLayout(self: *SparseFfn, exec: *const Context, nodes: augur_weights.numa.Nodes, topology: ?*const Cluster, expand_q6: bool) (Error || error{PlacementFailed})!usize {
        if (self.resident_down != null or self.down_exps.data.len == 0) return 0;
        const src = self.down_exps.data;
        if (self.down_exps.rank() != 3 or self.down_exps.dims[0] == 0) return error.Malformed;
        const dims = self.down_exps.dims;
        const expand = expand_q6 and self.down_exps.quant == .q6_k and gemv_mod.hostAvailable(exec) and
            (self.packed_gate_up != null or (self.gate_exps.quant == .iq4_xs and self.up_exps.quant == .iq4_xs)) and
            dims[1] != 0 and dims[1] % 256 == 0 and dims[1] <= 16384 and dims[2] != 0 and dims[2] <= 16384 and dims[2] % 256 == 0;
        if (expand and (src.len % 210 != 0 or src.len / 210 > std.math.maxInt(usize) / 320)) return error.Malformed;
        const size_bytes = if (expand) src.len / 210 * 320 else src.len;
        const dst = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), size_bytes);
        errdefer std.heap.page_allocator.free(dst);
        if (placeRows(topology, dst, nodes, dims[0], dims[1]) == null and (nodes.bind_rows or !nodes.interleave(dst, false))) return error.PlacementFailed;
        const grouped = self.packed_gate_up != null and gemv_mod.hostAvailable(exec) and self.down_exps.quant == .iq4_xs and dims[1] % 4 == 0 and dims[2] > 0 and dims[2] <= 16384 and dims[2] % 256 == 0;
        const blocks = if (grouped) dims[2] / 256 else 0;
        if (grouped and src.len % (blocks * 544) != 0) return error.Malformed;
        const Copy = struct {
            src: []const u8,
            dst: []u8,
            blocks: usize,
            expand: bool,
            fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
                const work: *@This() = @ptrCast(@alignCast(ctx));
                if (work.expand) return gemv_mod.expandQ6(work.dst[first * 320 .. last * 320], work.src[first * 210 .. last * 210]);
                if (work.blocks == 0) return @memcpy(work.dst[first..last], work.src[first..last]);
                const size = work.blocks * 544;
                gemv_mod.packIQ4Four(work.dst[first * size .. last * size], work.src[first * size .. last * size], work.blocks);
            }
        };
        var work = Copy{ .src = src, .dst = dst, .blocks = blocks, .expand = expand };
        exec.run(if (expand) src.len / 210 else if (grouped) src.len / (blocks * 544) else src.len, exec.workers(), &work, Copy.run);
        self.resident_down = dst;
        self.down_layout = if (expand) .q6_expanded else if (grouped) .iq4_four else .raw;
        if (!grouped and !expand) self.down_exps.data = dst;
        return dst.len;
    }

    /// Owned by the loaded model. Keep GGUF views intact for batched prefill.
    pub fn packExperts(self: *SparseFfn, exec: *const Context) Error!usize {
        return self.packOnNodes(exec, null) catch |err| switch (err) {
            error.PlacementFailed => unreachable,
            else => |e| return e,
        };
    }

    pub fn packOnNodes(self: *SparseFfn, exec: *const Context, placement: ?augur_weights.numa.Nodes) (Error || error{PlacementFailed})!usize {
        return self.packFor(exec, placement, null);
    }

    pub fn packFor(self: *SparseFfn, exec: *const Context, placement: ?augur_weights.numa.Nodes, topology: ?*const Cluster) (Error || error{PlacementFailed})!usize {
        if (self.packed_gate_up != null or self.gate_exps.quant != .iq3_s or self.up_exps.quant != .iq3_s) return 0;
        const gate = self.gate_exps.data;
        const up = self.up_exps.data;
        if (gate.len != up.len or gate.len % 110 != 0 or self.gate_exps.rank() != 3 or !std.mem.eql(u64, self.gate_exps.dims, self.up_exps.dims)) return error.Malformed;
        const dims = self.gate_exps.dims;
        if (dims[2] == 0 or dims[2] > 16384 or dims[1] < 8 or dims[1] % 4 != 0) return 0;
        const rows = std.math.mul(usize, dims[0], dims[1]) catch return error.Malformed;
        const bytes = std.math.mul(usize, rows, try quant.rowBytes(.iq3_s, dims[2])) catch return error.Malformed;
        if (gate.len != bytes) return error.Malformed;
        const blocks = gate.len / 110;
        const dst = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), blocks * 268);
        errdefer std.heap.page_allocator.free(dst);
        if (placement) |nodes| {
            if (dims[0] == 0) return error.Malformed;
            if (placeRows(topology, dst, nodes, dims[0] * 2, dims[1] / 32)) |groups| {
                self.expert_groups = groups;
            } else if (nodes.bind_rows or !nodes.interleave(dst, false)) return error.PlacementFailed;
        } else augur_weights.Store.interleaveWeights(dst);
        const Pack = struct {
            gate: []const u8,
            up: []const u8,
            out: []u8,
            cols: usize,
            fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
                const p: *@This() = @ptrCast(@alignCast(ctx));
                const offset = p.out.len / 2;
                const begin = first * 4 * (p.cols / 256);
                const end = last * 4 * (p.cols / 256);
                gemv_mod.packIQ3(p.out[begin * 134 .. end * 134], p.gate[begin * 110 .. end * 110], p.cols);
                gemv_mod.packIQ3(p.out[offset + begin * 134 .. offset + end * 134], p.up[begin * 110 .. end * 110], p.cols);
            }
        };
        var pack = Pack{ .gate = gate, .up = up, .out = dst, .cols = dims[2] };
        exec.run(rows / 4, exec.workers(), &pack, Pack.run);
        self.packed_gate_up = dst;
        return dst.len;
    }

    pub const DenseFfnWeights = struct {
        gate: Tensor,
        up: Tensor,
        down: Tensor,
    };
};

pub const MoeParams = struct {
    ffn: FfnParams,
    router: ops.RouterOptions,
};

pub const SparseScratch = struct {
    dense: Scratch,
    routed: []f32,
    expert_out: []f32,
    logits: []f32,
    choices: []ops.Choice,
    expert_batch: []f32,

    pub fn alloc(allocator: std.mem.Allocator, exec: *const Context, hidden: usize, ffn: usize, experts: usize, top_k: usize) !SparseScratch {
        const dense = try Scratch.alloc(allocator, exec, hidden, ffn);
        const routed = try allocator.alloc(f32, hidden);
        const expert_out = try allocator.alloc(f32, hidden);
        const logits = try allocator.alloc(f32, experts);
        const choices = try allocator.alloc(ops.Choice, top_k);

        return SparseScratch{
            .dense = dense,
            .routed = routed,
            .expert_out = expert_out,
            .logits = logits,
            .choices = choices,
            .expert_batch = try allocator.alloc(f32, @min(8, top_k) * (3 * ffn + hidden)),
        };
    }

    pub fn free(self: SparseScratch, allocator: std.mem.Allocator) void {
        self.dense.free(allocator);
        allocator.free(self.routed);
        allocator.free(self.expert_out);
        allocator.free(self.logits);
        allocator.free(self.choices);
        allocator.free(self.expert_batch);
    }
};

fn ffnOnNormed(
    exec: *const Context,
    comptime timed: bool,
    out: []f32,
    normed: []const f32,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    params: FfnParams,
    scratch: Scratch,
) Error!void {
    const hidden = normed.len;

    std.debug.assert(out.len == hidden);
    std.debug.assert(scratch.normed.len == hidden);
    std.debug.assert(scratch.gate.len == scratch.act.len and scratch.up.len == scratch.act.len);

    const at = if (timed) exec.mark() else 0;
    try gemv_mod.projectTogether(exec, scratch.gate_up, &.{ gate, up }, normed, scratch.row);
    if (timed) exec.add(.ffn_gemv, at);

    const mix_at = if (timed) exec.mark() else 0;
    if (params.swiglu_limit) |limit| {
        ops.swigluClamp(scratch.act, scratch.gate, scratch.up, params.alpha, limit);
    } else {
        ops.swiglu(scratch.act, scratch.gate, scratch.up);
    }
    if (timed) exec.add(.ffn_mix, mix_at);

    const down_at = if (timed) exec.mark() else 0;
    try gemv_mod.gemvTensor(exec, out, down, scratch.act, scratch.row);
    if (timed) exec.add(.ffn_gemv, down_at);
}

/// Run one dense feed forward block:
///   normed = rmsNorm(x, norm_weight, eps)
///   gate   = W_gate  @ normed
///   up     = W_up    @ normed
///   act    = swigluClamp(gate, up, alpha, limit)   or swiglu when no limit
///   out    = W_down  @ act
///
/// Scratch space is allocated once per model, not once per token, so a caller in a decode
/// loop can reuse it.
pub fn denseFfn(
    exec: *const Context,
    out: []f32,
    x: []const f32,
    weights: DenseFfn,
    params: FfnParams,
    scratch: Scratch,
) Error!void {
    const hidden = weights.norm_weight.len;

    std.debug.assert(out.len == hidden);
    std.debug.assert(x.len == hidden);

    ops.rmsNorm(scratch.normed, x, weights.norm_weight, params.eps);

    try ffnOnNormed(exec, true, out, scratch.normed, weights.gate, weights.up, weights.down, params, scratch);
}

pub const ExpertWeights = struct {
    gate_exps: Tensor,
    up_exps: Tensor,
    down_exps: Tensor,
};

/// One expert out of a stacked tensor, run over an already normalised vector.
///
/// A checkpoint stores every expert of a layer in one tensor. After the parser reverses the
/// GGUF axis order those dims read `[experts, ffn, hidden]` for the gate and up projections
/// and `[experts, hidden, ffn]` for the down projection, so expert `e` is a contiguous run of
/// rows and needs no copying.
/// Slices one expert's three matrices out of the stacked tensors.
///
/// `gate_dims`, `down_dims` and `out` all belong to the CALLER. A tensor whose dims point into
/// this function's own frame is dangling the moment it returns, and only ReleaseFast shows it.
/// `out` comes back as gate, up, down in that order.
pub fn expertSpans(
    weights: ExpertWeights,
    expert_id: u32,
    gate_dims: *[2]u64,
    down_dims: *[2]u64,
    out: *[3]Tensor,
) Error!void {
    if (weights.gate_exps.dims.len != 3) return error.Malformed;
    if (weights.up_exps.dims.len != 3) return error.Malformed;
    if (weights.down_exps.dims.len != 3) return error.Malformed;

    const experts = weights.gate_exps.dims[0];
    const ffn = weights.gate_exps.dims[1];
    const hidden = weights.gate_exps.dims[2];

    // The down projection is the transpose of the other two, so its last two axes swap.
    if (weights.down_exps.dims[0] != experts) return error.Malformed;
    if (weights.down_exps.dims[1] != hidden) return error.Malformed;
    if (weights.down_exps.dims[2] != ffn) return error.Malformed;

    if (expert_id >= experts) return error.Malformed;

    const quant_type = weights.gate_exps.quant;
    const e: u64 = expert_id;

    const gate_row_bytes = try quant.rowBytes(quant_type, hidden);
    const gate_span = std.math.mul(u64, gate_row_bytes, ffn) catch return error.Malformed;
    const gate_offset = std.math.mul(u64, gate_span, e) catch return error.Malformed;
    const gate_end = std.math.add(u64, gate_offset, gate_span) catch return error.Malformed;
    if (gate_end > weights.gate_exps.data.len) return error.Malformed;
    if (gate_end > weights.up_exps.data.len) return error.Malformed;

    const down_row_bytes = try quant.rowBytes(weights.down_exps.quant, ffn);
    const down_span = std.math.mul(u64, down_row_bytes, hidden) catch return error.Malformed;
    const down_offset = std.math.mul(u64, down_span, e) catch return error.Malformed;
    const down_end = std.math.add(u64, down_offset, down_span) catch return error.Malformed;
    if (down_end > weights.down_exps.data.len) return error.Malformed;

    gate_dims.* = .{ ffn, hidden };
    down_dims.* = .{ hidden, ffn };

    out[0] = .{
        .name = weights.gate_exps.name,
        .dims = gate_dims,
        .quant = quant_type,
        .data = weights.gate_exps.data[@intCast(gate_offset)..@intCast(gate_end)],
    };
    out[1] = .{
        .name = weights.up_exps.name,
        .dims = gate_dims,
        .quant = weights.up_exps.quant,
        .data = weights.up_exps.data[@intCast(gate_offset)..@intCast(gate_end)],
    };
    out[2] = .{
        .name = weights.down_exps.name,
        .dims = down_dims,
        .quant = weights.down_exps.quant,
        .data = weights.down_exps.data[@intCast(down_offset)..@intCast(down_end)],
    };
}

pub fn runExpertFfn(
    exec: *const Context,
    out: []f32,
    normed: []const f32,
    expert_id: u32,
    weights: ExpertWeights,
    params: FfnParams,
    scratch: Scratch,
) Error!void {
    std.debug.assert(normed.len == out.len);

    var gate_dims: [2]u64 = undefined;
    var down_dims: [2]u64 = undefined;
    var tensors: [3]Tensor = undefined;
    try expertSpans(weights, expert_id, &gate_dims, &down_dims, &tensors);

    try ffnOnNormed(exec, true, out, normed, tensors[0], tensors[1], tensors[2], params, scratch);
}

/// Run one sparse block:
///   normed = rmsNorm(x, norm_weight, eps)
///   logits = router @ normed
///   ids, weights = route(logits, bias)
///   routed = sum of weight * expert_ffn(id, normed) over the chosen experts
///   out    = routed + shared_ffn(normed)   when a shared expert exists
pub fn sparseFfn(
    exec: *const Context,
    out: []f32,
    x: []const f32,
    weights: SparseFfn,
    params: MoeParams,
    scratch: SparseScratch,
) Error!void {
    const hidden = weights.norm_weight.len;

    std.debug.assert(out.len == hidden);
    std.debug.assert(x.len == hidden);

    ops.rmsNorm(scratch.dense.normed, x, weights.norm_weight, params.ffn.eps);

    const route_at = exec.mark();
    try gemv_mod.gemvTensor(exec, scratch.logits, weights.router, scratch.dense.normed, scratch.dense.row);

    const routed_choices = try ops.route(scratch.choices, scratch.logits, weights.router_bias, params.router);
    exec.add(.ffn_route, route_at);

    @memset(scratch.routed, 0.0);

    var shared_done = false;
    if (routed_choices.len > 1 and routed_choices.len <= 8 and exec.workers() > 1) {
        shared_done = try batchedExperts(exec, weights, params.ffn, scratch, routed_choices);
    } else for (routed_choices) |choice| {
        try runExpertFfn(exec, scratch.expert_out, scratch.dense.normed, choice.id, .{
            .gate_exps = weights.gate_exps,
            .up_exps = weights.up_exps,
            .down_exps = weights.down_exps,
        }, params.ffn, scratch.dense);

        const mix_at = exec.mark();
        for (0..hidden) |i| {
            scratch.routed[i] += choice.weight * scratch.expert_out[i];
        }
        exec.add(.ffn_mix, mix_at);
    }

    if (weights.shared) |shared| {
        const shared_weights = DenseFfn{
            .norm_weight = weights.norm_weight,
            .gate = shared.gate,
            .up = shared.up,
            .down = shared.down,
        };

        if (!shared_done) try denseFfn(exec, scratch.expert_out, x, shared_weights, params.ffn, scratch.dense);

        for (0..hidden) |i| {
            out[i] = scratch.routed[i] + scratch.expert_out[i];
        }
    } else {
        @memcpy(out, scratch.routed);
    }
}

fn batchedExperts(exec: *const Context, weights: SparseFfn, params: FfnParams, scratch: SparseScratch, choices: []const ops.Choice) Error!bool {
    const n = choices.len;
    const hidden = scratch.routed.len;
    const ffn = scratch.dense.act.len;
    const pair = scratch.expert_batch[0 .. 2 * n * ffn];
    const act = scratch.expert_batch[pair.len..][0 .. n * ffn];
    const result = scratch.expert_batch[pair.len + act.len ..][0 .. n * hidden];
    var gate_dims: [2]u64 = undefined;
    var down_dims: [2]u64 = undefined;
    var gate_up: [16]Tensor = undefined;
    var down: [8]Tensor = undefined;
    const at = exec.mark();
    for (choices, 0..) |choice, i| {
        var tensors: [3]Tensor = undefined;
        try expertSpans(.{ .gate_exps = weights.gate_exps, .up_exps = weights.up_exps, .down_exps = weights.down_exps }, choice.id, &gate_dims, &down_dims, &tensors);
        if (weights.packed_gate_up) |data| {
            const span = tensors[0].data.len / 110 * 134;
            const offset = span * choice.id;
            tensors[0].data = data[offset..][0..span];
            tensors[1].data = data[data.len / 2 + offset ..][0..span];
        }
        gate_up[i] = tensors[0];
        gate_up[n + i] = tensors[1];
        down[i] = tensors[2];
    }
    const SharedTask = struct {
        exec: *const Context,
        weights: SparseFfn.DenseFfnWeights,
        params: FfnParams,
        scratch: SparseScratch,
        failure: ?Error = null,
        fn run(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const d = self.scratch.dense;
            ffnOnNormed(self.exec, false, self.scratch.expert_out, d.normed, self.weights.gate, self.weights.up, self.weights.down, self.params, d) catch |err| {
                self.failure = err;
            };
        }
    };
    var shared: SharedTask = undefined;
    const overlap = if (weights.shared) |w| w.gate.quant == .q8_0 and w.up.quant == .q8_0 and w.down.quant == .q8_0 and sharedOnDevice(exec, w) else false;
    if (overlap) shared = .{ .exec = exec, .weights = weights.shared.?, .params = params, .scratch = scratch };
    const task: ?@import("pool.zig").CallerTask = if (overlap) .{ .ctx = &shared, .run = SharedTask.run } else null;
    if (weights.packed_gate_up != null and weights.down_exps.quant == .iq4_xs and ffn <= 16384 and ffn % 256 == 0) {
        try gemv_mod.packedExperts(exec, scratch.routed, gate_up[0 .. 2 * n], down[0..n], weights.groupedDown(), scratch.dense.normed, ffn, choices, params.swiglu_limit, params.alpha, weights.expert_groups, task);
        if (overlap) if (shared.failure) |err| return err;
        exec.add(.ffn_gemv, at);
        return overlap;
    }
    try gemv_mod.expertProjections(exec, scratch.dense.options, pair, gate_up[0 .. 2 * n], scratch.dense.normed, hidden, weights.packed_gate_up != null, task);
    if (overlap) if (shared.failure) |err| return err;
    exec.add(.ffn_gemv, at);
    const mix = exec.mark();
    const Mix = struct {
        params: FfnParams,
        gate: []const f32,
        up: []const f32,
        act: []f32,
        fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const work: *@This() = @ptrCast(@alignCast(ctx));
            const gate = work.gate[first..last];
            const up = work.up[first..last];
            const dst = work.act[first..last];
            if (work.params.swiglu_limit) |limit| ops.swigluClamp(dst, gate, up, work.params.alpha, limit) else ops.swiglu(dst, gate, up);
        }
    };
    var work = Mix{ .params = params, .gate = pair[0 .. n * ffn], .up = pair[n * ffn ..], .act = act };
    exec.run(act.len, exec.workers(), &work, Mix.run);
    exec.add(.ffn_mix, mix);
    const proj = exec.mark();
    if (!try gemv_mod.splitDown(exec, result, weights.down_exps, down[0..n], choices, act, pair)) try gemv_mod.expertProjections(exec, scratch.dense.options, result, down[0..n], act, ffn, false, null);
    exec.add(.ffn_gemv, proj);
    for (choices, 0..) |choice, i| {
        for (scratch.routed, result[i * hidden ..][0..hidden]) |*dest, value| dest.* += choice.weight * value;
    }
    return overlap;
}

test "packed gate and up preserve nonconsecutive expert selections" {
    try checkPackedExperts(&.{}, false);
}

test "fused IQ3 and IQ4 experts match separate projections with clamped gates" {
    const pool = try @import("pool.zig").Pool.init(std.testing.allocator, 3);
    defer pool.deinit(std.testing.allocator);
    const exec: Context = .{ .pool = pool, .ways = pool.slots() };
    try checkPackedExperts(&exec, true);
}

fn checkPackedExperts(exec: *const Context, comptime fused: bool) !void {
    const hidden = 256;
    const ffn = if (fused) 256 else 32;
    const stride = if (fused) 136 else 34;
    const params = FfnParams{ .eps = 1e-6, .swiglu_limit = if (fused) 0.4 else null, .alpha = 1.7 };
    const experts = 3;
    const allocator = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(712);
    var gate: [experts * ffn * 110]u8 = undefined;
    var up: [gate.len]u8 = undefined;
    var down: [experts * hidden * stride]u8 = undefined;
    gemv_mod.sowBlockScales(&gate, 110, rng.random());
    gemv_mod.sowBlockScales(&up, 110, rng.random());
    gemv_mod.sowBlockScales(&down, stride, rng.random());
    var weights = SparseFfn{
        .gate_exps = .{ .data = &gate, .dims = &.{ experts, ffn, hidden }, .quant = .iq3_s, .name = "gate" },
        .up_exps = .{ .data = &up, .dims = &.{ experts, ffn, hidden }, .quant = .iq3_s, .name = "up" },
        .down_exps = .{ .data = &down, .dims = &.{ experts, hidden, ffn }, .quant = if (fused) .iq4_xs else .q8_0, .name = "down" },
        .norm_weight = &.{},
        .router = .{ .name = "router", .dims = &.{}, .quant = .f32, .data = &.{} },
        .router_bias = null,
    };
    var scratch = try SparseScratch.alloc(allocator, exec, hidden, ffn, experts, 2);
    defer scratch.free(allocator);
    const choices = [_]ops.Choice{ .{ .id = 2, .weight = 0.3 }, .{ .id = 0, .weight = 0.7 } };
    for (scratch.dense.normed) |*v| v.* = rng.random().float(f32) * 2 - 1;
    @memset(scratch.routed, 0);
    _ = try batchedExperts(exec, weights, params, scratch, &choices);
    const expected = scratch.routed[0..hidden].*;
    // A strict request without a worker topology must leave the source
    // tensors intact so the caller can retry with ordinary placement.
    const strict = augur_weights.numa.Nodes{ .bind_rows = true };
    try std.testing.expectError(error.PlacementFailed, weights.packOnNodes(exec, strict));
    try std.testing.expectError(error.PlacementFailed, weights.placeDown(exec, strict));
    try std.testing.expect(weights.packed_gate_up == null and weights.resident_down == null);
    try std.testing.expect(weights.down_exps.data.ptr == down[0..].ptr);
    const bytes = try weights.packExperts(exec);
    defer std.heap.page_allocator.free(weights.packed_gate_up.?);
    try std.testing.expectEqual(2 * experts * ffn * 134, bytes);
    try std.testing.expectEqual(0, try weights.packExperts(exec));
    if (augur_weights.numa.Nodes.allowed()) |nodes| {
        const original = weights.down_exps.data;
        const copied = weights.placeDown(exec, nodes) catch |err| switch (err) {
            error.PlacementFailed => 0,
            else => return err,
        };
        if (copied != 0) {
            try std.testing.expectEqual(original.len, copied);
            try std.testing.expectEqualSlices(u8, original, weights.down_exps.data);
            try std.testing.expectEqual(0, try weights.placeDown(exec, nodes));
        }
    }
    defer if (weights.resident_down) |data| std.heap.page_allocator.free(data);
    @memset(scratch.routed, 0);
    _ = try batchedExperts(exec, weights, params, scratch, &choices);
    try std.testing.expectEqualSlices(f32, &expected, scratch.routed);
}

/// The calling thread runs the shared expert beside the workers only when the device does the
/// work, because the workers cannot help it then.
fn sharedOnDevice(exec: *const Context, w: SparseFfn.DenseFfnWeights) bool {
    return gemv_mod.onDevice(exec, &.{ w.gate, w.up }) and gemv_mod.onDevice(exec, &.{w.down});
}

/// Verification uses one model state twice. Keep the two normalized inputs
/// and routes in the chunk while reusing the layer scratch for shared work.
pub fn verifySparsePair(exec: *const Context, outs: []const []f32, xs: []const []const f32, weights: SparseFfn, params: MoeParams, scratch: SparseScratch, normed: []const []f32, choices: []ops.Choice, routed: bool) Error!bool {
    const n: usize = params.router.top_k;
    if (n == 0 or n > 8 or !gemv_mod.pairedExpertsAvailable(exec, weights.down_exps.quant)) return false;
    const gate_up: gemv_mod.ExpertGates = if (weights.packed_gate_up) |packed_rows|
        .{ .iq3 = packed_rows }
    else if (weights.down_exps.quant == .q6_k and weights.gate_exps.quant == .iq4_xs and weights.up_exps.quant == .iq4_xs)
        .{ .iq4 = .{ .gate = weights.gate_exps.data, .up = weights.up_exps.data } }
    else
        return false;
    // Shared GPU work uses the front of the scratch concurrently. Preserve
    // unquantized SwiGLU outputs for both Q6_K routes in the remaining space.
    const shared_len = if (weights.shared != null) 3 * scratch.dense.act.len else 0;
    if (weights.down_exps.quant == .q6_k and scratch.expert_batch.len < shared_len + 2 * n * scratch.dense.act.len) return false;
    const Shared = struct {
        exec: *const Context,
        out: [2][]f32,
        x: [2][]const f32,
        weights: ?SparseFfn.DenseFfnWeights,
        params: FfnParams,
        scratch: Scratch,
        second: []f32,
        failure: ?Error = null,

        fn project(self: *@This(), w: SparseFfn.DenseFfnWeights) Error!void {
            // Both positions use the same shared expert. Its second workspace
            // can reuse the routed expert buffer once route selection finishes.
            const n_ff = self.scratch.act.len;
            const gates = [2][]f32{ self.scratch.gate_up, self.second[0 .. 2 * n_ff] };
            const acts = [2][]f32{ self.scratch.act, self.second[2 * n_ff ..][0..n_ff] };
            try gemv_mod.projectBatchTogether(self.exec, &gates, &.{ w.gate, w.up }, &self.x, self.scratch.row);
            for (gates, acts) |gu, act| {
                if (self.params.swiglu_limit) |limit| {
                    ops.swigluClamp(act, gu[0..n_ff], gu[n_ff..], self.params.alpha, limit);
                } else {
                    ops.swiglu(act, gu[0..n_ff], gu[n_ff..]);
                }
            }
            try gemv_mod.projectBatchTogether(self.exec, &self.out, &.{w.down}, &acts, self.scratch.row);
        }

        fn run(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const w = self.weights orelse return;
            self.project(w) catch |err| {
                self.failure = err;
            };
        }
    };
    var routes: [2][]const ops.Choice = undefined;
    const at = exec.mark();
    if (!routed) for (0..2) |t| ops.rmsNorm(normed[t], xs[t], weights.norm_weight, params.ffn.eps);
    // The packed path keeps routed activations in the kernel's own scratch.
    // Reuse the otherwise idle expert buffer for the second position's logits.
    if (scratch.expert_batch.len < @max(scratch.logits.len, 3 * scratch.dense.act.len)) return false;
    const logits = [2][]f32{ scratch.logits, scratch.expert_batch[0..scratch.logits.len] };
    if (routed) {
        for (0..2) |t| routes[t] = choices[t * n ..][0..n];
    } else {
        try gemv_mod.routerPair(exec, logits, weights.router, .{ normed[0], normed[1] }, scratch.dense.row);
        for (logits, 0..) |scores, t| routes[t] = try ops.route(choices[t * n ..][0..n], scores, weights.router_bias, params.router);
    }
    exec.add(.ffn_route, at);
    var shared = Shared{ .exec = exec, .out = .{ scratch.routed, scratch.expert_out }, .x = .{ normed[0], normed[1] }, .weights = weights.shared, .params = params.ffn, .scratch = scratch.dense, .second = scratch.expert_batch };
    const overlap = if (weights.shared) |w| sharedOnDevice(exec, w) else false;
    const start = exec.mark();
    try gemv_mod.pairedExperts(exec, scratch.dense.options, .{ outs[0], outs[1] }, gate_up, weights.down_exps, weights.groupedDown(), shared.x, routes, params.ffn.swiglu_limit, params.ffn.alpha, weights.expert_groups, if (overlap) .{ .ctx = &shared, .run = Shared.run } else null, scratch.expert_batch[shared_len..]);
    if (weights.shared != null) {
        if (!overlap) Shared.run(&shared);
        if (shared.failure) |err| return err;
        for (outs, shared.out) |out, extra| for (out, extra) |*v, e| {
            v.* += e;
        };
    }
    exec.add(.ffn_gemv, start);
    return true;
}

test "paired verification matches both serial routes for partial, full and zero overlap" {
    const a = std.testing.allocator;
    var engine = try @import("jit.zig").Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const pool = try @import("pool.zig").Pool.init(a, 3);
    defer pool.deinit(a);
    var exec: Context = .{ .compute = &engine, .pool = pool, .ways = 4 };
    const h = 256;
    const experts = 4;
    var rng = std.Random.DefaultPrng.init(1221);
    var gate: [experts * h * 110]u8 = undefined;
    var up: [gate.len]u8 = undefined;
    var down: [experts * h * 136]u8 = undefined;
    gemv_mod.sowBlockScales(&gate, 110, rng.random());
    gemv_mod.sowBlockScales(&up, 110, rng.random());
    gemv_mod.sowBlockScales(&down, 136, rng.random());
    const norm: [h]f32 = @splat(1);
    var router: [experts][h]f32 = @splat(@splat(0));
    for (0..experts) |i| router[i][i] = 1;
    var w = SparseFfn{
        .gate_exps = .{ .data = &gate, .dims = &.{ experts, h, h }, .quant = .iq3_s, .name = "gate" },
        .up_exps = .{ .data = &up, .dims = &.{ experts, h, h }, .quant = .iq3_s, .name = "up" },
        .down_exps = .{ .data = &down, .dims = &.{ experts, h, h }, .quant = .iq4_xs, .name = "down" },
        .norm_weight = &norm,
        .router = .{ .name = "router", .dims = &.{ experts, h }, .quant = .f32, .data = std.mem.asBytes(&router) },
        .router_bias = null,
    };
    _ = try w.packExperts(&exec);
    const packed_rows = w.packed_gate_up.?;
    defer std.heap.page_allocator.free(packed_rows);
    var shared: [h * (h / 32) * 34]u8 = undefined;
    gemv_mod.sowBlockScales(&shared, 34, rng.random());
    const matrix = Tensor{ .name = "shared", .dims = &.{ h, h }, .quant = .q8_0, .data = &shared };
    w.shared = .{ .gate = matrix, .up = matrix, .down = matrix };
    const params = MoeParams{ .ffn = .{ .eps = 1e-6, .swiglu_limit = 0.5, .alpha = 1.7 }, .router = .{ .top_k = 2, .normalize = true, .scale = 1 } };
    var scratch = try SparseScratch.alloc(a, &exec, h, h, experts, 2);
    defer scratch.free(a);
    var x: [2][h]f32 = undefined;
    for (&x) |*row| for (row) |*v| {
        v.* = rng.random().float(f32) - 0.5;
    };
    x[0][0..4].* = .{ 2, 1, 0, 0 };
    var expected: [2][h]f32 = undefined;
    var actual: [2][h]f32 = undefined;
    var normed: [2][h]f32 = undefined;
    var choices: [4]ops.Choice = undefined;
    var q6: [experts * h * 210]u8 = undefined;
    rng.random().bytes(&q6);
    for (0..experts * h) |i| std.mem.writeInt(u16, q6[i * 210 + 208 ..][0..2], @bitCast(@as(f16, 0.001)), .little);
    var iq4_gate: [down.len]u8 = undefined;
    var iq4_up: [down.len]u8 = undefined;
    gemv_mod.sowBlockScales(&iq4_gate, 136, rng.random());
    gemv_mod.sowBlockScales(&iq4_up, 136, rng.random());
    const original = w;
    const grouped = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), down.len);
    defer std.heap.page_allocator.free(grouped);
    gemv_mod.packIQ4Four(grouped, &down, 1);
    const expanded = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), experts * h * 320);
    defer std.heap.page_allocator.free(expanded);
    gemv_mod.expandQ6(expanded, &q6);
    // Exercise both uneven quartets and one contiguous 64-row span per worker.
    for ([_]usize{ 0, 1, 2, 3, 3, 4, 5 }, 0..) |layout, trial| {
        w = original;
        exec.ways = if (trial == 3) 3 else 4;
        if (layout == 3) {
            w.expert_groups = 4;
            w.resident_down = grouped;
            w.down_layout = .iq4_four;
        }
        if (layout >= 4) {
            w.resident_down = expanded;
            w.down_layout = .q6_expanded;
        }
        if (layout == 1 or layout == 2 or layout >= 4) {
            w.down_exps.quant = .q6_k;
            w.down_exps.data = &q6;
        }
        if (layout == 2 or layout == 5) {
            w.packed_gate_up = null;
            w.gate_exps.quant = .iq4_xs;
            w.up_exps.quant = .iq4_xs;
            w.gate_exps.data = &iq4_gate;
            w.up_exps.data = &iq4_up;
        }
        for ([_][4]f32{ .{ 0, 3, 2, 0 }, .{ 1, 2, 0, 0 }, .{ 0, 0, 2, 1 } }) |route| {
            x[1][0..4].* = route;
            for (0..2) |t| try sparseFfn(&exec, &expected[t], &x[t], w, params, scratch);
            try std.testing.expect(try verifySparsePair(&exec, &.{ &actual[0], &actual[1] }, &.{ &x[0], &x[1] }, w, params, scratch, &.{ &normed[0], &normed[1] }, &choices, false));
            for (0..2) |t| try std.testing.expectEqualSlices(f32, &expected[t], &actual[t]);
        }
    }
}
