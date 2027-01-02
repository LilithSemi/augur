const std = @import("std");
const builtin = @import("builtin");
const augur_weights = @import("augur-weights");

const quant = augur_weights.quant;
const Tensor = augur_weights.Tensor;
const Error = augur_weights.Error;
const QuantType = augur_weights.QuantType;
const pool_mod = @import("pool.zig");
const jit = @import("jit.zig");
const Context = @import("Context.zig").Context;
const readVector = @import("vector.zig").read;

fn validGroups(ffn: usize, count: usize) usize {
    return if (count > 1 and (ffn / 32) % count == 0) count else 1;
}

// Schedule the same stripe of every routed expert on each NUMA group.
// Stealing changes the worker but never the tile that a cursor owns.
fn expertTile(index: usize, blocks: usize, experts: usize, groups: usize) struct { expert: usize, block: usize } {
    if (groups == 1) return .{ .expert = index / blocks, .block = index % blocks };
    const stripe = blocks / groups;
    const section = index / stripe;
    return .{ .expert = section % experts, .block = section / experts * stripe + index % stripe };
}

test "expert stripes cover uneven route counts exactly once" {
    for (1..17) |experts| {
        var seen: [16 * 64]bool = @splat(false);
        for (0..experts * 64) |index| {
            const t = expertTile(index, 64, experts, 4);
            try std.testing.expectEqual(index / (16 * experts), t.block / 16);
            try std.testing.expect(t.expert < experts);
            const slot = t.expert * 64 + t.block;
            try std.testing.expect(!seen[slot]);
            seen[slot] = true;
        }
    }
}

pub const Parallel = pool_mod.Shared;

pub fn scratchLen(exec: *const Context, cols: usize) usize {
    return cols * exec.workers();
}

/// Below this much work, in multiply-accumulates, splitting costs more than it saves. A pool
/// range costs a few microseconds and this much work costs more than that to run inline, so
/// the threshold sits where the two meet. It used to be 1 << 20, which left several of KDA's
/// projections and most of the hyper-connection mixing on one core.
const parallel_floor = 1 << 15;
const q8_device_threshold = 6 * 1024 * 1024;

pub fn traceAttention(exec: *const Context, target: ?*@import("profile.zig").LayerTiming.DeviceTime) void {
    if (exec.device()) |engine| {
        if (engine.isNvidia()) engine.attention_time = target;
    }
}

pub fn deviceProjections(exec: *const Context) bool {
    const engine = exec.device() orelse return false;
    return engine.canRun() and engine.isNvidia();
}

/// Whether a matrix is large enough for a launch of its own.
pub fn deviceAlone(kind: QuantType, rows: usize, cols: usize, bytes: usize) bool {
    return switch (kind) {
        .q8_0 => cols <= max_quant_cols and rows >= 8 and bytes >= q8_device_threshold,
        .q6_k => bytes >= 128 * 1024 * 1024,
        else => false,
    };
}

/// Whether one launch can run these matrices, which share their activation.
pub fn deviceGroup(tensors: []const Tensor) bool {
    for (tensors) |t| {
        if (t.quant != .q8_0 or t.rank() != 2 or t.dims[1] != tensors[0].dims[1]) return false;
        if (t.dims[1] > max_quant_cols or t.dims[1] % 32 != 0 or t.dims[0] * (t.dims[1] / 32) % 32 != 0) return false;
    }
    return true;
}

/// Whether the device runs these matrices together. Every device without a limit does.
pub fn onDevice(exec: *const Context, tensors: []const Tensor) bool {
    const engine = exec.device() orelse return false;
    if (!deviceProjections(exec)) return false;
    if (engine.limit == null) return true;
    var matrices: [6][]const u8 = undefined;
    if (tensors.len == 0 or tensors.len > matrices.len or tensors[0].rank() != 2) return false;
    for (tensors, matrices[0..tensors.len]) |t, *matrix| matrix.* = t.data;
    return engine.takes(.{ .matrices = matrices[0..tensors.len], .kind = tensors[0].quant, .cols = @intCast(tensors[0].dims[1]) });
}

pub fn generated(exec: *const Context) bool {
    return exec.device() != null;
}

const HostKernels = @import("host_dot.zig").Kernels;

/// Switches that pick between kernels. The integer Q6_K kernel is off and the host batch is on unless a caller says otherwise.
pub const Options = struct {
    /// Dot Q6_K rows with an int8 activation through the generated kernel. When false the f32 kernels run.
    q6_integer: bool = false,
    /// Off, a batch on the CPU backend runs one activation at a time through `gemv`.
    host_batch: bool = true,
};

test {
    _ = @import("q6_int_test.zig");
}
fn q6Integer(exec: *const Context, options: Options, cols: usize) bool {
    return options.q6_integer and cols % 256 == 0 and hostKernels(exec) != null;
}

fn hostKernels(exec: *const Context) ?*const HostKernels {
    const engine = exec.device() orelse return null;
    return if (engine.host) |*host| host else null;
}

pub fn residualInPlace(exec: *const Context, residual: []f32, comb: []const f32, mix: []const f32, sub: []const f32) bool {
    const host = hostKernels(exec) orelse return false;
    if (residual.len != 4 * 4096 or comb.len != 16 or mix.len != 4 or sub.len != 4096) return false;
    host.residual.call(residual.ptr, comb.ptr, mix.ptr, sub.ptr, 4096);
    return true;
}

/// Weighted sum of the residual streams in stream order. False when no host kernels are installed.
pub fn layerInput(exec: *const Context, out: []f32, residual: []const f32, weights: []const f32) bool {
    const host = hostKernels(exec) orelse return false;
    const streams = weights.len;
    if (streams == 0 or out.len == 0 or residual.len != streams * out.len or residual.len > std.math.maxInt(i32) / 4) return false;
    host.layer_input.call(out.ptr, residual.ptr, weights.ptr, @intCast(out.len), @intCast(streams));
    return true;
}

pub fn hostAvailable(exec: *const Context) bool {
    return hostKernels(exec) != null;
}

/// Sum of squares through the host kernel, null when no host kernels are installed.
pub fn sumSquares(exec: *const Context, x: []const f32) ?f32 {
    const host = hostKernels(exec) orelse return null;
    if (x.len > std.math.maxInt(i32)) return null;
    return host.sum_squares.call(x.ptr, @intCast(x.len));
}

pub fn pairSquares(exec: *const Context, out: *[2]f32, a: []const f32, b: []const f32) bool {
    const host = hostKernels(exec) orelse return false;
    if (a.len != b.len or a.len % 4 != 0 or a.len > std.math.maxInt(i32) / 4) return false;
    host.pair_squares.call(out, a.ptr, b.ptr, @intCast(a.len));
    return true;
}

pub fn sinkhorn4(exec: *const Context, comb: []f32, repeat: u32, eps: f32) bool {
    const host = hostKernels(exec) orelse return false;
    if (comb.len != 16 or repeat == 0 or repeat > std.math.maxInt(i32)) return false;
    host.sinkhorn4.call(comb.ptr, @intCast(repeat), @ptrCast(&eps));
    return true;
}

pub fn conv4(exec: *const Context, history: []f32, width: usize, current: []const f32, taps: []const f32, out: []f32) bool {
    const host = hostKernels(exec) orelse return false;
    const n = out.len;
    if (n == 0 or n % 8 != 0 or n > width or current.len != n or taps.len != n * 4 or history.len < 2 * width + n) return false;
    host.conv4.call(history.ptr, history.ptr + width, history.ptr + 2 * width, current.ptr, taps.ptr, out.ptr, n / 8);
    return true;
}

pub fn deltaHead(exec: *const Context, dst: []f32, src: []const f32, value: []const f32, key: []const f32, query: []const f32, decay: []const f32, out: []f32, beta: f32) bool {
    const host = hostKernels(exec) orelse return false;
    if (value.len != 128) return false;
    std.debug.assert(dst.len == 128 * 128 and src.len == dst.len and key.len == 128 and query.len == 128 and decay.len == 128 and out.len == 128);
    host.delta.call(dst.ptr, src.ptr, value.ptr, key.ptr, query.ptr, decay.ptr, out.ptr, beta);
    return true;
}

const Chunk = struct {
    host: ?*const HostKernels = null,
    out: []f32,
    weight: []const u8,
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x: []const f32,
    qx: ?*const QuantX,
    packed_iq3: bool = false,
    layout: quant.Layout,
    failed: std.atomic.Value(bool),

    fn rowRange(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *Chunk = @ptrCast(@alignCast(ctx));

        if (self.qx) |qx| {
            if (self.packed_iq3) {
                for (first..last) |quartet| {
                    const begin = quartet * 4 * self.row_bytes;
                    if (self.host) |host| {
                        host.iq3.call(self.weight.ptr + begin, &qx.q, &qx.d, &qx.offsets, qx.cols / 256, self.out.ptr + quartet * 4);
                        continue;
                    }
                    self.out[quartet * 4 ..][0..4].* = dotPackedIQ3(self.weight[begin..][0 .. 4 * self.row_bytes], qx);
                }
                return;
            }
            for (first..last) |r| {
                const row = self.weight[r * self.row_bytes ..][0..self.row_bytes];
                self.out[r] = switch (self.quant_type) {
                    .iq3_s => if (self.host) |k| k.raw_iq3.call(row.ptr, &qx.q, &qx.d, @intCast(qx.cols / 256), jit.iq3sSignedGrid()) else dotIQ3_SInt(row, qx),
                    .iq4_xs => if (self.host) |host| host.down(row.ptr, &qx.q, &qx.d, qx.cols / 256) else dotIQ4_XSInt(row, qx),
                    .q6_k => self.host.?.q6_int.call(row.ptr, &qx.q, &qx.d, @intCast(qx.cols / 256)),
                    else => hostQ8(self.host, row, qx),
                };
            }
            return;
        }

        for (first..last) |r| {
            const row = self.weight[r * self.row_bytes ..][0..self.row_bytes];
            if (self.host) |host| {
                if (self.cols % 256 == 0 and (self.quant_type == .q3_k or self.quant_type == .q4_k or self.quant_type == .q6_k)) {
                    const kernel = switch (self.quant_type) {
                        .q3_k => &host.q3,
                        .q4_k => &host.q4,
                        else => &host.q6,
                    };
                    var total: f32 = 0;
                    var offset: usize = 0;
                    while (offset < self.cols) : (offset += tile)
                        total += kernel.call(row.ptr + offset / 256 * self.layout.block_bytes, self.x.ptr + offset, @min(tile, self.cols - offset) / 256);
                    self.out[r] = total;
                    continue;
                }
                if (self.quant_type == .f32 and self.cols % 16 == 0) {
                    var total: f32 = 0;
                    var offset: usize = 0;
                    while (offset < self.cols) : (offset += tile)
                        total += host.router.call(row.ptr + offset * 4, self.x.ptr + offset, @intCast(@as(usize, @min(tile, self.cols - offset)) * 4));
                    self.out[r] = total;
                    continue;
                }
            }
            self.out[r] = rowDot(self.quant_type, row, self.x, self.layout) catch {
                self.failed.store(true, .release);
                return;
            };
        }
    }
};

/// The products of `f32` rows with several inputs, with the bits of `gemv`. Each row goes through
/// the cache once. False when no host kernel takes the matrix.
pub fn floatRows(exec: *const Context, outs: []const []f32, rows: []const u8, cols: usize, xs: []const []const f32) bool {
    const host = hostKernels(exec) orelse return false;
    if (cols == 0 or cols % 16 != 0) return false;
    std.debug.assert(outs.len == xs.len);
    for (outs) |out| @memset(out, 0);
    for (0..rows.len / (4 * cols)) |r| {
        var offset: usize = 0;
        while (offset < cols) : (offset += tile) {
            const width = @min(tile, cols - offset);
            for (outs, xs) |out, x| out[r] += host.router.call(rows.ptr + (r * cols + offset) * 4, x.ptr + offset, @intCast(@as(usize, width) * 4));
        }
    }
    return true;
}

/// out[r] = sum over c of weight[r][c] * x[c].
///
/// The weight is a row major `rows` by `cols` matrix in `quant` format. `scratch` holds one
/// dequantized row and must be at least `cols` long. Nothing else allocates.
pub fn gemv(
    exec: *const Context,
    out: []f32,
    weight: []const u8,
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    x: []const f32,
    scratch: []f32,
) Error!void {
    return gemvWith(exec, .{}, out, weight, quant_type, rows, cols, x, scratch);
}

/// The same as `gemv`, with the kernel switches given by the caller.
pub fn gemvWith(
    exec: *const Context,
    options: Options,
    out: []f32,
    weight: []const u8,
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    x: []const f32,
    scratch: []f32,
) Error!void {
    std.debug.assert(out.len == rows);
    std.debug.assert(x.len == cols);
    std.debug.assert(scratch.len >= cols);

    const layout = quant.layout(quant_type);
    if (layout.block_elems == 0) return error.UnsupportedQuant;

    if (cols % layout.block_elems != 0) {
        return error.Malformed;
    }

    const row_bytes_u64 = try quant.rowBytes(quant_type, cols);
    const row_bytes = std.math.cast(usize, row_bytes_u64) orelse return error.Malformed;
    // A row count from a file can be arbitrary, so the span is checked rather than assumed.
    const total_bytes_needed = std.math.mul(usize, rows, row_bytes) catch return error.Malformed;

    if (weight.len < total_bytes_needed) {
        return error.Malformed;
    }

    // Quantizing the activation costs one pass over `cols`, and every row then reuses it, so
    // for anything but a very short matrix it pays for itself many times over.
    var qx: QuantX = undefined;
    // The i-quant kernels step a whole 256 value block, and every type here shares the
    // activation's block of thirty two.
    const quantizable = switch (quant_type) {
        .q8_0 => true,
        .iq3_s, .iq4_xs => cols % 256 == 0,
        .q6_k => q6Integer(exec, options, cols),
        else => false,
    };
    const use_int = quantizable and cols <= max_quant_cols and rows >= 8;
    if (use_int) qx.fill(exec, x);

    if (quant_type == .q8_0 and use_int) if (exec.device()) |engine| {
        const matrix = weight[0..total_bytes_needed];
        if (engine.canRun() and engine.isNvidia() and engine.q8Resident(matrix)) {
            engine.q8Items(&.{.{ .out = out, .weight = matrix, .xq = qx.q[0..cols], .xd = qx.d[0 .. cols / 32] }}) catch return error.ComputeFailed;
            return;
        }
    };

    // Large, reused projections stay on the device. Routed experts change
    // every token and would exhaust VRAM if cached by address.
    const dense_projection = deviceAlone(quant_type, rows, cols, total_bytes_needed);
    if (exec.device()) |engine| if (quant_type == .bf16 and engine.canRun() and engine.bf16Resident(weight)) {
        engine.bf16Gemv(out, weight, x) catch return error.ComputeFailed;
        return;
    };
    if (exec.device()) |engine| if (quant_type != .bf16 and engine.canRun() and
        (if (engine.isNvidia()) dense_projection else exec.workers() == 1) and
        engine.takes(.{ .matrices = &.{weight[0..total_bytes_needed]}, .kind = quant_type, .cols = cols }))
    {
        switch (quant_type) {
            .f32 => engine.f32Gemv(
                out,
                weight[0..total_bytes_needed],
                x,
                @intCast(cols),
            ) catch return error.ComputeFailed,
            .q8_0 => {
                if (!use_int) return error.UnsupportedQuant;
                engine.q8_0Gemv(
                    out,
                    weight[0..total_bytes_needed],
                    qx.q[0..cols],
                    qx.d[0 .. cols / 32],
                    @intCast(cols / 32),
                ) catch return error.ComputeFailed;
            },
            .iq3_s => {
                if (!use_int) return error.UnsupportedQuant;
                engine.iq3_sGemv(
                    out,
                    weight[0..total_bytes_needed],
                    qx.q[0..cols],
                    qx.d[0 .. cols / 32],
                    @intCast(cols / 256),
                ) catch return error.ComputeFailed;
            },
            .iq4_xs => {
                // Keep the native kernel's grid within the verified range. Large MoE
                // projections are tiled by rows; each tile has the same activation vector.
                var at: usize = 0;
                while (at < rows) {
                    const tile_rows = @min(rows - at, 4096);
                    const offset = at * row_bytes;
                    const bytes = tile_rows * row_bytes;
                    engine.iq4_xsGemv(
                        out[at..][0..tile_rows],
                        weight[offset..][0..bytes],
                        x,
                        @intCast(cols / 256),
                    ) catch return error.ComputeFailed;
                    at += tile_rows;
                }
            },
            .q6_k => {
                engine.q6_kGemv(out, weight[0..total_bytes_needed], rows, cols, x) catch return error.ComputeFailed;
            },
            else => {
                return error.UnsupportedQuant;
            },
        }
        return;
    };

    var chunk = Chunk{
        .host = hostKernels(exec),
        .out = out,
        .weight = weight,
        .quant_type = quant_type,
        .rows = rows,
        .cols = cols,
        .row_bytes = row_bytes,
        .x = x,
        .qx = if (use_int) &qx else null,
        .layout = layout,
        .failed = .init(false),
    };

    // Never use more slots than the scratch can hold, so a pool configured after the state
    // was allocated degrades to fewer ways instead of overrunning the buffer.
    const n = @min(exec.workers(), scratch.len / cols, rows);
    if (n <= 1 or rows * cols < parallel_floor) {
        Chunk.rowRange(&chunk, 0, rows, 0);
        return if (chunk.failed.load(.acquire)) error.Malformed else {};
    }

    exec.run(rows, n, &chunk, Chunk.rowRange);

    return if (chunk.failed.load(.acquire)) error.Malformed else {};
}

pub const Projection = struct { out: []f32, tensor: Tensor, x: []const f32 };

/// Runs one vector for each projection on the cards when they hold all of the matrices.
/// Returns false when it ran nothing.
fn projectCards(exec: *const Context, items: []const Projection) Error!bool {
    const card = exec.tensix orelse return false;
    if (items.len == 0) return false;
    for (items) |item| if (!card.projectable(item.tensor)) return false;
    var outs: [6][1][]f32 = undefined;
    var xs: [6][1][]const f32 = undefined;
    var list: [6]@import("tensix.zig").Projection = undefined;
    for (items, &outs, &xs, list[0..items.len]) |item, *out, *x, *to| {
        out.* = .{item.out};
        x.* = .{item.x};
        to.* = .{ .outs = out, .tensor = item.tensor, .xs = x };
    }
    card.project(exec, list[0..items.len]) catch |err| {
        std.log.err("Tenstorrent card: {t}", .{err});
        return error.Malformed;
    };
    return true;
}

fn sameInput(a: ?[]const f32, b: []const f32) bool {
    const x = a orelse return false;
    return x.ptr == b.ptr and x.len == b.len;
}

/// Independent projections, each with its own output and input. The bf16 and q8_0 matrices
/// that are resident on the device share one launch set and one synchronize when each kind
/// reads at most two different inputs. The rest run one by one.
pub fn projectMany(exec: *const Context, items: []const Projection, scratch: []f32) Error!void {
    if (items.len > 6) return error.Malformed;
    if (try projectCards(exec, items)) return;
    var group: [6]jit.Compute.Bf16Item = undefined;
    var q8_group: [6]jit.Compute.Q8Item = undefined;
    var taken: [6]bool = @splat(false);
    var n: usize = 0;
    var nq: usize = 0;
    if (exec.device()) |engine| if (engine.canRun()) {
        var first: ?[]const f32 = null;
        var second: ?[]const f32 = null;
        var q_inputs: [2]?[]const f32 = .{ null, null };
        var qx: [2]QuantX = undefined;
        for (items, 0..) |item, i| {
            const t = item.tensor;
            if (t.rank() != 2 or t.dims[1] != item.x.len or t.dims[0] != item.out.len) continue;
            if (t.quant == .q8_0) {
                if (item.x.len % 32 != 0 or item.x.len > max_quant_cols or !engine.q8Resident(t.data)) continue;
                const slot: usize = if (sameInput(q_inputs[0], item.x)) 0 else if (sameInput(q_inputs[1], item.x)) 1 else if (q_inputs[0] == null) 0 else if (q_inputs[1] == null) 1 else continue;
                if (q_inputs[slot] == null) {
                    q_inputs[slot] = item.x;
                    qx[slot].fill(exec, item.x);
                }
                q8_group[nq] = .{ .out = item.out, .weight = t.data, .xq = qx[slot].q[0..item.x.len], .xd = qx[slot].d[0 .. item.x.len / 32] };
                taken[i] = true;
                nq += 1;
                continue;
            }
            if (t.quant != .bf16 or !engine.bf16Resident(t.data)) continue;
            const same_first = sameInput(first, item.x);
            const same_second = sameInput(second, item.x);
            if (!same_first and !same_second) {
                if (first == null) first = item.x else if (second == null) second = item.x else continue;
            }
            group[n] = .{ .out = item.out, .weight = t.data, .x = item.x };
            taken[i] = true;
            n += 1;
        }
        if (nq != 0) {
            engine.mixedItems(group[0..n], q8_group[0..nq]) catch return error.ComputeFailed;
        } else if (n != 0) engine.bf16Items(group[0..n]) catch return error.ComputeFailed;
    };
    for (items, taken[0..items.len]) |item, done| {
        if (!done) try gemvTensor(exec, item.out, item.tensor, item.x, scratch);
    }
}

/// Projections that share the input `x`, each into its own output.
pub fn projectGroup(exec: *const Context, outs: []const []f32, tensors: []const Tensor, x: []const f32, scratch: []f32) Error!void {
    if (outs.len != tensors.len or tensors.len > 6) return error.Malformed;
    var items: [6]Projection = undefined;
    for (outs, tensors, 0..) |out, t, i| items[i] = .{ .out = out, .tensor = t, .x = x };
    return projectMany(exec, items[0..outs.len], scratch);
}

/// Concatenate projections which share an input, preserving tensor order.
pub fn projectTogether(exec: *const Context, out: []f32, tensors: []const Tensor, x: []const f32, scratch: []f32) Error!void {
    var matrices: [6][]const u8 = undefined;
    if (tensors.len == 0 or tensors.len > matrices.len or x.len == 0) return error.Malformed;
    var can_group = x.len <= max_quant_cols and x.len % 32 == 0;
    var total: usize = 0;
    for (tensors, 0..) |t, i| {
        if (t.rank() != 2 or t.dims[1] != x.len or t.dims[0] > out.len - total) return error.Malformed;
        total += t.dims[0];
        const size = try quant.rowBytes(t.quant, x.len) * t.dims[0];
        if (t.data.len < size) return error.Malformed;
        matrices[i] = t.data[0..size];
        can_group = can_group and t.quant == .q8_0 and size % (32 * 34) == 0;
    }
    if (total != out.len) return error.Malformed;
    if (exec.device()) |engine| if (can_group and engine.canRun() and engine.isNvidia() and
        engine.takes(.{ .matrices = matrices[0..tensors.len], .kind = .q8_0, .cols = x.len }))
    {
        var qx: QuantX = undefined;
        qx.fill(exec, x);
        engine.q8Group(out, matrices[0..tensors.len], qx.q[0..x.len], qx.d[0 .. x.len / 32]) catch return error.ComputeFailed;
        return;
    };
    var at: usize = 0;
    for (tensors) |t| {
        try gemvTensor(exec, out[at..][0..t.dims[0]], t, x, scratch);
        at += t.dims[0];
    }
}

/// Pair positions on NVIDIA, reusing the same packed matrices as single-token decode.
pub fn projectBatchTogether(exec: *const Context, outs: []const []f32, tensors: []const Tensor, xs: []const []const f32, scratch: []f32) Error!void {
    if (outs.len != xs.len or tensors.len == 0 or tensors.len > 6) return error.Malformed;
    if (xs.len == 0) return;
    const cols = xs[0].len;
    var matrices: [6][]const u8 = undefined;
    var rows: usize = 0;
    var paired = deviceProjections(exec) and cols > 0 and cols % 32 == 0 and cols <= max_quant_cols;
    for (tensors, 0..) |t, i| {
        if (t.rank() != 2 or t.dims[1] != cols or t.dims[0] > outs[0].len - rows) return error.Malformed;
        const size = try quant.rowBytes(t.quant, cols) * t.dims[0];
        if (t.data.len < size) return error.Malformed;
        matrices[i] = t.data[0..size];
        rows += t.dims[0];
        paired = paired and t.quant == .q8_0 and size % (32 * 34) == 0;
    }
    for (outs, xs) |out, x| if (out.len != rows or x.len != cols) return error.Malformed;
    paired = paired and exec.device().?.takes(.{ .matrices = matrices[0..tensors.len], .kind = .q8_0, .cols = cols });
    var i: usize = 0;
    if (paired) {
        while (i + 1 < xs.len) : (i += 2) {
            try projectPair(exec, .{ outs[i], outs[i + 1] }, matrices[0..tensors.len], .{ xs[i], xs[i + 1] });
        }
    }
    for (outs[i..], xs[i..]) |out, x| try projectTogether(exec, out, tensors, x, scratch);
}

fn projectPair(exec: *const Context, outs: [2][]f32, matrices: []const []const u8, xs: [2][]const f32) Error!void {
    var q: [2]QuantX = undefined;
    for (&q, xs) |*a, x| a.fill(exec, x);
    const cols = xs[0].len;
    exec.device().?.q8Pair(outs, matrices, .{ q[0].q[0..cols], q[1].q[0..cols] }, .{ q[0].d[0 .. cols / 32], q[1].d[0 .. cols / 32] }) catch return error.ComputeFailed;
}

/// A worker produces one complete activation block, including both projections,
/// so the down pass can consume it without a separate mixing or quantizing pass.
pub fn packedExperts(
    exec: *const Context,
    out: []f32,
    gate_up: []const Tensor,
    down: []const Tensor,
    grouped_down: ?[]const u8,
    x: []const f32,
    ffn: usize,
    choices: []const @import("ops.zig").Choice,
    limit: ?f32,
    alpha: f32,
    group_count: usize,
    task: ?pool_mod.CallerTask,
) Error!void {
    const n = choices.len;
    if (n == 0 or n > 8 or gate_up.len != 2 * n or down.len != n or
        ffn == 0 or ffn > max_quant_cols or ffn % 256 != 0 or x.len == 0 or x.len > max_quant_cols or x.len % 256 != 0 or out.len != x.len) return error.Malformed;
    const stride = x.len / 256 * 134;
    if (grouped_down) |data| {
        const span = x.len * (ffn / 256) * 136;
        if (x.len % 4 != 0 or data.len % span != 0) return error.Malformed;
        for (choices) |choice| if (choice.id >= data.len / span) return error.Malformed;
    }
    for (gate_up) |m| if (m.quant != .iq3_s or m.data.len != stride * ffn) return error.Malformed;
    for (down) |m| if (m.quant != .iq4_xs or m.data.len != ffn / 256 * 136 * x.len) return error.Malformed;
    const Work = struct {
        host: ?*const HostKernels,
        gate_up: []const Tensor,
        down: []const Tensor,
        grouped_down: ?[]const u8,
        choices: []const @import("ops.zig").Choice,
        out: []f32,
        input: QuantX = .{},
        activations: [8]QuantX = undefined,
        ffn: usize,
        stride: usize,
        limit: ?f32,
        alpha: f32,
        groups: usize,

        fn project(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ops = @import("ops.zig");
            const blocks = self.ffn / 32;
            const groups = self.groups;
            for (first..last) |index| {
                const assigned = expertTile(index, blocks, self.choices.len, groups);
                const expert = assigned.expert;
                const b = assigned.block;
                const gate = self.gate_up[expert].data;
                const up = self.gate_up[self.choices.len + expert].data;
                var g: [32]f32 = undefined;
                var u: [32]f32 = undefined;
                var act: [32]f32 = undefined;
                for (0..8) |k| {
                    const at = (b * 32 + k * 4) * self.stride;
                    if (self.host) |host| {
                        const q = &self.input;
                        host.iq3.call(gate.ptr + at, &q.q, &q.d, &q.offsets, q.cols / 256, g[k * 4 ..].ptr);
                        host.iq3.call(up.ptr + at, &q.q, &q.d, &q.offsets, q.cols / 256, u[k * 4 ..].ptr);
                        continue;
                    }
                    g[k * 4 ..][0..4].* = dotPackedIQ3(gate[at..][0 .. 4 * self.stride], &self.input);
                    u[k * 4 ..][0..4].* = dotPackedIQ3(up[at..][0 .. 4 * self.stride], &self.input);
                }
                if (self.limit) |clamp| ops.swigluClamp(&act, &g, &u, self.alpha, clamp) else ops.swiglu(&act, &g, &u);
                self.activations[expert].fillBlock(b, &act);
            }
        }

        fn reduce(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const row_bytes = self.ffn / 256 * 136;
            @memset(self.out[first..last], 0);
            for (self.choices, 0..) |choice, i| {
                const data = self.down[i].data;
                const q = &self.activations[i];
                if (self.host) |host| {
                    downIQ4Rows(host, data.ptr, if (self.grouped_down) |rows| rows.ptr + choice.id * data.len else null, q.cols / 256, first, last, q, self.out, choice.weight, null);
                } else for (first..last) |r| {
                    self.out[r] += choice.weight * dotIQ4_XSInt(data[r * row_bytes ..][0..row_bytes], q);
                }
            }
        }
    };
    var work = Work{ .host = hostKernels(exec), .gate_up = gate_up, .down = down, .grouped_down = grouped_down, .choices = choices, .out = out, .ffn = ffn, .stride = stride, .limit = limit, .alpha = alpha, .groups = validGroups(ffn, group_count) };
    work.input.fill(exec, x);
    work.input.fillOffsets();
    for (work.activations[0..n]) |*a| a.cols = ffn;
    runExpertStages(exec, &work, n * (ffn / 32), out.len, Work.project, Work.reduce, task, n, null, 4);
}

/// Overlap a single routed GPU batch with the remaining rows on Anvil's pool.
pub fn splitDown(exec: *const Context, out: []f32, weights: Tensor, matrices: []const Tensor, choices: []const @import("ops.zig").Choice, inputs: []const f32, scratch: []f32) Error!bool {
    const engine = exec.device() orelse return false;
    const prefix = engine.expert_rows;
    if (prefix == 0 or !deviceProjections(exec) or weights.quant != .q6_k or weights.rank() != 3 or weights.dims[0] > 288 or
        weights.dims[1] != 4096 or weights.dims[2] != 2048 or prefix > 2048) return false;
    if (engine.limit != null and !engine.expertResident(weights.data)) return false;
    if (choices.len > 8 or matrices.len != choices.len or out.len != choices.len * 4096 or inputs.len != choices.len * 2048 or scratch.len < choices.len * prefix) return error.Malformed;
    const Task = struct {
        engine: *jit.Compute,
        weights: []const u8,
        choices: []const @import("ops.zig").Choice,
        inputs: []const f32,
        result: []f32,
        failed: bool = false,
        fn run(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.engine.expertDown(self.result, self.weights, self.choices, self.inputs) catch {
                self.failed = true;
            };
        }
    };
    var gpu = Task{ .engine = engine, .weights = weights.data, .choices = choices, .inputs = inputs, .result = scratch[0 .. prefix * choices.len] };
    const remaining = 4096 - prefix;
    const dims = [_]u64{ remaining, 2048 };
    var tail: [8]Tensor = undefined;
    for (matrices, 0..) |m, i| {
        if (m.data.len != 4096 * 8 * 210) return error.Malformed;
        tail[i] = m;
        tail[i].dims = &dims;
        tail[i].data = m.data[prefix * 8 * 210 ..];
    }
    try expertProjections(exec, .{}, out[0 .. remaining * choices.len], tail[0..choices.len], inputs, 2048, false, .{ .ctx = &gpu, .run = Task.run });
    if (gpu.failed) return error.ComputeFailed;
    // Expand the compact CPU results backwards to avoid overwriting unread rows.
    var i = choices.len;
    while (i > 0) {
        i -= 1;
        const dst = out[i * 4096 ..][0..4096];
        std.mem.copyBackwards(f32, dst[prefix..], out[i * remaining ..][0..remaining]);
        @memcpy(dst[0..prefix], gpu.result[i * prefix ..][0..prefix]);
    }
    return true;
}

/// Run a set of equal-sized routed expert projections with one pool wakeup.
/// Each input is quantized once. Gate and up share the same input.
pub fn expertProjections(exec: *const Context, options: Options, out: []f32, matrices: []const Tensor, inputs: []const f32, cols: usize, packed_iq3: bool, task: ?pool_mod.CallerTask) Error!void {
    const Work = struct {
        chunks: [16]Chunk = undefined,
        rows: usize,
        fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            var pos = first;
            while (pos < last) {
                const m = pos / w.rows;
                const end = @min(last, (m + 1) * w.rows);
                Chunk.rowRange(&w.chunks[m], pos - m * w.rows, end - m * w.rows, slot);
                pos = end;
            }
        }
    };
    if (matrices.len == 0 or matrices.len > 16 or cols == 0 or out.len % matrices.len != 0) return error.Malformed;
    const rows = out.len / matrices.len;
    const shared = inputs.len == cols;
    if (!shared and inputs.len != cols * matrices.len) return error.Malformed;
    if (packed_iq3 and rows % 4 != 0) return error.Malformed;
    const tile_rows: usize = if (packed_iq3) 4 else 1;
    var work = Work{ .rows = rows / tile_rows };
    var activations: [16]QuantX = undefined;
    for (matrices, 0..) |matrix, i| {
        if (matrix.rank() != 2 or matrix.dims[0] != rows or matrix.dims[1] != cols) return error.Malformed;
        const k = matrix.quant;
        const row_bytes = if (packed_iq3) cols / 256 * 134 else try quant.rowBytes(k, cols);
        if (matrix.data.len < row_bytes * rows) return error.Malformed;
        const index = if (shared) 0 else i;
        const x = inputs[index * cols ..][0..cols];
        const use_int = cols <= max_quant_cols and rows >= 8 and switch (k) {
            .q8_0 => cols % 32 == 0,
            .iq3_s, .iq4_xs => cols % 256 == 0,
            .q6_k => q6Integer(exec, options, cols),
            else => false,
        };
        if (use_int and (!shared or i == 0 or work.chunks[0].qx == null)) activations[index].fill(exec, x);
        if (packed_iq3 and (!use_int or k != .iq3_s)) return error.Malformed;
        if (packed_iq3 and (!shared or i == 0)) activations[index].fillOffsets();
        work.chunks[i] = .{ .host = hostKernels(exec), .packed_iq3 = packed_iq3, .out = out[i * rows ..][0..rows], .weight = matrix.data, .quant_type = k, .rows = rows, .cols = cols, .row_bytes = row_bytes, .x = x, .qx = if (use_int) &activations[index] else null, .layout = quant.layout(k), .failed = .init(false) };
    }
    exec.runAlongside(out.len / tile_rows, exec.workers(), &work, Work.run, task);
    for (work.chunks[0..matrices.len]) |*chunk| if (chunk.failed.load(.acquire)) return error.Malformed;
}

pub const RouterRows = struct {
    pub fn init(exec: *const Context, outs: [2][]f32, tensor: Tensor, xs: [2][]const f32) ?@This() {
        if (tensor.quant != .f32 or tensor.rank() != 2 or tensor.dims[0] != outs[0].len or tensor.dims[1] != xs[0].len or xs[0].len == 0 or xs[0].len % 16 != 0 or xs[1].len != xs[0].len or outs[1].len != outs[0].len or tensor.data.len / 4 / xs[0].len < outs[0].len) return null;
        return .{ .out = outs, .x = xs, .weights = tensor.data, .host = hostKernels(exec) orelse return null };
    }
    out: [2][]f32,
    x: [2][]const f32,
    weights: []const u8,
    host: *const HostKernels,

    pub fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        const width = self.x[0].len;
        for (first..last) |r| {
            var sums: [2]f32 = @splat(0);
            var offset: usize = 0;
            while (offset < width) : (offset += tile) {
                const ptr = self.weights.ptr + (r * width + offset) * 4;
                var pair: [2]f32 = undefined;
                self.host.router_pair.call(ptr, self.x[0].ptr + offset, self.x[1].ptr + offset, @min(tile, width - offset), &pair);
                for (&sums, pair) |*s, v| s.* += v;
            }
            for (self.out, sums) |out, sum| out[r] = sum;
        }
    }
};
/// Keep both verification positions on the same worker while the router tile
/// is hot. Match the single-position JIT reduction order for each logit.
pub fn routerPair(exec: *const Context, outs: [2][]f32, tensor: Tensor, xs: [2][]const f32, scratch: []f32) Error!void {
    const cols = xs[0].len;
    const rows = outs[0].len;
    if (tensor.rank() != 2 or tensor.dims[0] != rows or tensor.dims[1] != cols or
        cols == 0 or xs[1].len != cols or outs[1].len != rows) return error.Malformed;
    if (tensor.quant != .f32 or cols % 16 != 0 or hostKernels(exec) == null or exec.workers() == 1) {
        for (outs, xs) |out, x| try gemvTensor(exec, out, tensor, x, scratch);
        return;
    }
    if (tensor.data.len / 4 / cols < rows) return error.Malformed;
    const Work = RouterRows;
    var work = Work{ .out = outs, .x = xs, .weights = tensor.data, .host = hostKernels(exec).? };
    if (rows * cols < parallel_floor) return Work.run(&work, 0, rows, 0);
    exec.run(rows, @min(exec.workers(), rows), &work, Work.run);
}

pub fn gemvTensor(exec: *const Context, out: []f32, tensor: Tensor, x: []const f32, scratch: []f32) Error!void {
    if (tensor.rank() != 2) return error.Malformed;

    const rows = tensor.dims[0];
    const cols = tensor.dims[1];

    std.debug.assert(out.len == rows);
    std.debug.assert(x.len == cols);
    std.debug.assert(scratch.len >= cols);

    if (try projectCards(exec, &.{.{ .out = out, .tensor = tensor, .x = x }})) return;
    try gemv(exec, out, tensor.data, tensor.quant, rows, cols, x, scratch);
}

/// out[c] = sum over r of weight[r][c] * x[r].
///
/// The transpose side product, for a weight whose ROWS are indexed by the input. Layout and
/// arguments match `gemv`, so `scratch` again holds one dequantized row of `cols` floats.
/// Every row is read once, as in `gemv`, but the accumulator is the whole output vector.
pub fn vecmat(
    out: []f32,
    weight: []const u8,
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    x: []const f32,
    scratch: []f32,
) Error!void {
    std.debug.assert(out.len == cols);
    std.debug.assert(x.len == rows);
    std.debug.assert(scratch.len >= cols);

    const layout = quant.layout(quant_type);
    if (layout.block_elems == 0) return error.UnsupportedQuant;

    if (cols % layout.block_elems != 0) return error.Malformed;

    const row_bytes_u64 = try quant.rowBytes(quant_type, cols);
    const row_bytes = std.math.cast(usize, row_bytes_u64) orelse return error.Malformed;
    const total_bytes_needed = std.math.mul(usize, rows, row_bytes) catch return error.Malformed;

    if (weight.len < total_bytes_needed) return error.Malformed;

    @memset(out, 0.0);

    for (0..rows) |r| {
        const row_offset = r * row_bytes;
        const row_data = weight[row_offset..][0..row_bytes];

        try quant.dequantize(quant_type, row_data, scratch[0..cols]);

        const xr = x[r];
        for (out, scratch[0..cols]) |*acc, w| {
            acc.* += xr * w;
        }
    }
}

/// The same over a `Tensor`. As with `gemvTensor`, `dims[0]` is the row count.
pub fn vecmatTensor(out: []f32, tensor: Tensor, x: []const f32, scratch: []f32) Error!void {
    if (tensor.rank() != 2) return error.Malformed;

    const rows = tensor.dims[0];
    const cols = tensor.dims[1];

    std.debug.assert(out.len == cols);
    std.debug.assert(x.len == rows);
    std.debug.assert(scratch.len >= cols);

    try vecmat(out, tensor.data, tensor.quant, rows, cols, x, scratch);
}

/// Lanes per vector. Four fills one NEON register; four registers in flight give the
/// pipeline enough independent work to hide the multiply-add latency.
const lanes = 4;
const accumulators = 4;
const V = @Vector(lanes, f32);

/// A plain `acc += a[i] * b[i]` loop cannot be vectorized by the compiler, because float
/// addition is not associative and Zig does not assume otherwise. Summing into several
/// independent accumulators states that reassociation is intended, which is what makes this
/// many times faster than the scalar form.
fn dot(a: []align(1) const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);

    const step = lanes * accumulators;
    var acc: [accumulators]V = @splat(@splat(0.0));

    var i: usize = 0;
    while (i + step <= a.len) : (i += step) {
        inline for (&acc, 0..) |*sum, j| {
            const av: V = a[i + j * lanes ..][0..lanes].*;
            const bv: V = b[i + j * lanes ..][0..lanes].*;
            sum.* += av * bv;
        }
    }

    var total: f32 = 0.0;
    inline for (acc) |sum| total += @reduce(.Add, sum);
    while (i < a.len) : (i += 1) total += a[i] * b[i];
    return total;
}

test "the vectorized dot product agrees with the scalar one" {
    const allocator = std.testing.allocator;

    var prng = std.Random.DefaultPrng.init(0xd07);
    const rand = prng.random();

    // Lengths either side of the vector step, so the tail path is covered too.
    for ([_]usize{ 0, 1, 3, 15, 16, 17, 32, 33, 255, 4096 }) |n| {
        const a = try allocator.alloc(f32, n);
        defer allocator.free(a);
        const b = try allocator.alloc(f32, n);
        defer allocator.free(b);
        for (a, b) |*x, *y| {
            x.* = rand.float(f32) * 2.0 - 1.0;
            y.* = rand.float(f32) * 2.0 - 1.0;
        }

        var want: f64 = 0.0;
        for (a, b) |x, y| want += @as(f64, x) * @as(f64, y);

        const got = dot(a, b);
        // Reassociation is deliberate, so this is a closeness check against a wider
        // accumulator rather than an exact one.
        try std.testing.expect(@abs(@as(f64, got) - want) <= 1e-4 * @max(1.0, @abs(want)));
    }
}

/// Elements unpacked at a time. At 1024 floats the tile is 4 KiB, so it stays in L1 and the
/// dot reads it straight back out of cache. It is a multiple of every block width in use.
const tile = 1024;

/// Consume the decoded groups in row order. Keep the same four lane
/// accumulators and tile boundaries as dot so routing stays reproducible.
fn dotQ6(row: []const u8, x: []const f32) f32 {
    var total: f32 = 0;
    var start: usize = 0;
    while (start < x.len) : (start += tile) {
        var acc: [accumulators]V = @splat(@splat(0));
        const end = @min(start + tile, x.len);
        for (start / 256..end / 256) |b| {
            const block = row[b * 210 ..][0..210];
            const d = quant.float.f16ToF32(std.mem.readInt(u16, block[208..210], .little));
            for (0..2) |part| {
                inline for (0..4) |group| {
                    inline for (0..2) |half| {
                        const i = b * 256 + part * 128 + group * 32 + half * 16;
                        const values: [16]f32 = quant.k.q6Values(block, d, part, group, half);
                        inline for (&acc, 0..) |*sum, j| {
                            const w: V = values[j * lanes ..][0..lanes].*;
                            const v: V = x[i + j * lanes ..][0..lanes].*;
                            sum.* += w * v;
                        }
                    }
                }
            }
        }
        var subtotal: f32 = 0;
        inline for (acc) |sum| subtotal += @reduce(.Add, sum);
        total += subtotal;
    }
    return total;
}

const wide = 8;
const W = @Vector(wide, f32);
const bf16_step = wide * accumulators;

comptime {
    std.debug.assert(builtin.target.cpu.arch.endian() == .little);
}

/// Eight bf16 values at any byte offset. A bf16 is the top half of an f32, so a shift widens it.
inline fn loadBF16(bytes: []const u8, at: usize) W {
    const raw = readVector(@Vector(wide, u16), bytes[at..][0 .. wide * 2]);
    const high: @Vector(wide, u32) = raw;
    return @bitCast(high << @as(@Vector(wide, u5), @splat(16)));
}

inline fn scalarBF16(bytes: []const u8, at: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, bytes[at..][0..2], .little)) << 16);
}

/// Dot of a bf16 row, which may start at any byte offset, with `x`.
fn dotBF16(row: []const u8, x: []const f32) f32 {
    var acc: [accumulators]W = @splat(@splat(0));
    var i: usize = 0;
    while (i + bf16_step <= x.len) : (i += bf16_step) {
        inline for (&acc, 0..) |*sum, j| {
            const xv: W = x[i + j * wide ..][0..wide].*;
            sum.* += loadBF16(row, (i + j * wide) * 2) * xv;
        }
    }
    var total: f32 = 0;
    inline for (acc) |sum| total += @reduce(.Add, sum);
    while (i < x.len) : (i += 1) total += scalarBF16(row, i * 2) * x[i];
    return total;
}

/// Widen a bf16 row to f32 once, so a batch can reuse it for every activation.
fn widenBF16(row: []const u8, out: []f32) void {
    var i: usize = 0;
    while (i + wide <= out.len) : (i += wide) out[i..][0..wide].* = loadBF16(row, i * 2);
    while (i < out.len) : (i += 1) out[i] = scalarBF16(row, i * 2);
}

/// The same sums in the same order as `dotBF16`, over a row that is already f32.
fn dotWidened(a: []const f32, x: []const f32) f32 {
    var acc: [accumulators]W = @splat(@splat(0));
    var i: usize = 0;
    while (i + bf16_step <= x.len) : (i += bf16_step) {
        inline for (&acc, 0..) |*sum, j| {
            const av: W = a[i + j * wide ..][0..wide].*;
            const xv: W = x[i + j * wide ..][0..wide].*;
            sum.* += av * xv;
        }
    }
    var total: f32 = 0;
    inline for (acc) |sum| total += @reduce(.Add, sum);
    while (i < x.len) : (i += 1) total += a[i] * x[i];
    return total;
}

/// One row of a quantized matrix dotted with `x`, without ever materializing the row.
///
/// Unpacking a whole row into a caller supplied buffer costs a full write and read of
/// `cols * 4` bytes per row, which for a 4096 wide row is 16 KiB each way and swamps the
/// arithmetic. Unpacking a tile at a time keeps the weights in L1 between the two steps.
/// Blocks are self contained, so a tile can start at any block boundary.
fn rowDot(quant_type: QuantType, row: []const u8, x: []const f32, layout: quant.Layout) Error!f32 {
    var buf: [tile]f32 = undefined;

    const elems = @as(usize, layout.block_elems);
    const bytes = @as(usize, layout.block_bytes);

    if (quant_type == .bf16) return dotBF16(row, x);
    if (quant_type == .q6_k) return dotQ6(row, x);
    if (quant_type == .q8_0) return dotQ8_0(row, x);
    // The iq4_xs kernel steps a whole 256 value block, so a column count that is not a
    // whole number of blocks falls through to the general path below.
    if (quant_type == .iq4_xs and x.len % 256 == 0) return dotIQ4_XS(row, x);
    if (quant_type == .iq3_s and x.len % 256 == 0) return dotIQ3_S(row, x);

    var total: f32 = 0.0;
    var done: usize = 0;
    while (done < x.len) {
        const n: usize = @min(tile, x.len - done);
        const at = (done / elems) * bytes;
        if (quant_type == .f32 and builtin.target.cpu.arch.endian() == .little) {
            // Route directly from the mapped matrix, preserving the tile reduction order.
            total += dot(std.mem.bytesAsSlice(f32, row[at..][0 .. n * 4]), x[done..][0..n]);
        } else {
            try quant.dequantize(quant_type, row[at..], buf[0..n]);
            total += dot(buf[0..n], x[done..][0..n]);
        }
        done += n;
    }
    return total;
}

/// Eight codebook bytes with one sign bit each, kept as integers.
inline fn signedOctetInt(raw: [8]u8, signs: u8) @Vector(8, i8) {
    const bits: @Vector(8, u8) = @splat(signs);
    const masks: @Vector(8, u8) = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
    const negative = (bits & masks) != @as(@Vector(8, u8), @splat(0));
    const values: @Vector(8, i8) = @intCast(@as(@Vector(8, u8), raw));
    return @select(i8, negative, -values, values);
}

/// Sixteen codebook bytes with one sign bit each, kept as integers.
///
/// The four grid entries arrive as a vector of `u32` rather than through a stack array, so the
/// bytes never leave a register: assembling them in memory and reading them back costs a store
/// and a load per sixteen values, which is most of what this kernel does.
inline fn signedQuadInt(entries: @Vector(4, u32), signs: *const [2]u8) @Vector(16, i8) {
    const raw: @Vector(16, u8) = @bitCast(entries);
    const spread: @Vector(16, u8) = .{
        signs[0], signs[0], signs[0], signs[0], signs[0], signs[0], signs[0], signs[0],
        signs[1], signs[1], signs[1], signs[1], signs[1], signs[1], signs[1], signs[1],
    };
    const masks: @Vector(16, u8) = .{
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
    };
    const negative = (spread & masks) != @as(@Vector(16, u8), @splat(0));
    const values: @Vector(16, i8) = @intCast(raw);
    return @select(i8, negative, -values, values);
}

/// Integer dot for `iq3_s`, which is more than half of this checkpoint by weight.
///
/// Turning each weight into an f32 to multiply it is three quarters of the float kernel's
/// running time, more than the codebook lookup and the sign put together. A group of thirty
/// two shares one scale and lines up with an activation block, so the two scales fold and
/// only the group sum crosses into floating point. Grid values reach 15 and activations 127,
/// so thirty two products cannot overflow an i32.
fn dotIQ3_SInt(row: []const u8, qx: *const QuantX) f32 {
    const block_elems = 256;
    const block_bytes = 110;

    var total: f32 = 0.0;
    var at: usize = 0;
    var i: usize = 0;
    while (i < qx.cols) : (i += block_elems) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        const qs = row[at + 2 ..][0..64];
        const qh = row[at + 66 ..][0..8];
        const signs = row[at + 74 ..][0..32];
        const scales = row[at + 106 ..][0..4];

        for (0..8) |group| {
            const nibble = if (group % 2 == 0) scales[group / 2] & 0xf else scales[group / 2] >> 4;
            const db = d * (1.0 + 2.0 * @as(f32, @floatFromInt(nibble)));

            const qh_byte = qh[group];
            const base = i + group * 32;

            // Sixteen values at a time, which is one NEON register of weights against one of
            // activations. Grid values reach 15 and activations 127, so the products stay far
            // inside an i32 and a sixteen lane sum cannot overflow.
            var acc: @Vector(4, i32) = @splat(0);
            inline for (0..2) |half| {
                var entries: @Vector(4, u32) = undefined;
                inline for (0..4) |k| {
                    const j = half * 4 + k;
                    // Grid index j of a group takes its ninth bit from bit j of the qh byte.
                    const index = @as(u16, qs[group * 8 + j]) |
                        (@as(u16, (qh_byte >> @as(u3, @intCast(j))) & 1) << 8);
                    entries[k] = std.mem.nativeToLittle(u32, quant.iq_grid.iq3s_grid[index]);
                }

                const cv = signedQuadInt(entries, signs[group * 4 + half * 2 ..][0..2]);
                const xv: @Vector(16, i8) = qx.q[base + half * 16 ..][0..16].*;
                acc = dotInto(acc, cv, xv);
            }
            total += db * qx.d[base / 32] * @as(f32, @floatFromInt(@reduce(.Add, acc)));
        }
        at += block_bytes;
    }
    return total;
}

// Four adjacent rows occupy one tile. Each 16-byte load supplies four
// successive weights for each of the four SDOT lanes, twice (low/high).
const Tile = @Vector(4, i32);
const Words = @Vector(4, u32);
const Floats = @Vector(4, f32);
const Bytes = @Vector(16, u8);
const tile_bytes = 4 * 134;

pub fn packIQ3(dst: []u8, src: []const u8, cols: usize) void {
    const blocks = cols / 256;
    const row_bytes = blocks * 110;
    std.debug.assert(cols % 256 == 0 and src.len % (4 * row_bytes) == 0 and dst.len == src.len / 110 * 134);
    for (0..src.len / (4 * row_bytes)) |quartet| {
        // Keep the 512-byte SDOT payloads contiguous. Interleaving 24 bytes
        // of metadata would misalign every other block's vector loads.
        const rows = dst[quartet * blocks * tile_bytes ..][0 .. blocks * tile_bytes];
        for (0..blocks) |b| {
            const out = rows[b * 512 ..][0..512];
            const meta = rows[blocks * 512 + b * 24 ..][0..24];
            for (0..4) |lane| {
                const raw = src[(quartet * 4 + lane) * row_bytes + b * 110 ..][0..110];
                @memcpy(meta[lane * 2 ..][0..2], raw[0..2]);
                @memcpy(meta[8 + lane * 4 ..][0..4], raw[106..]);
                for (0..8) |group| {
                    const high = raw[66 + group];
                    var halves: [2]Bytes = undefined;
                    inline for (0..2) |half| {
                        var entries: Words = undefined;
                        inline for (0..4) |k| {
                            const j = half * 4 + k;
                            const index = @as(u16, raw[2 + group * 8 + j]) | (@as(u16, (high >> j) & 1) << 8);
                            entries[k] = std.mem.nativeToLittle(u32, quant.iq_grid.iq3s_grid[index]);
                        }
                        const values = signedQuadInt(entries, raw[74 + group * 4 + half * 2 ..][0..2]);
                        // Signed four-bit n represents the odd weight 2*n + 1.
                        halves[half] = @as(Bytes, @bitCast(values >> @splat(1))) & @as(Bytes, @splat(15));
                    }
                    const words: [4]u32 = @bitCast(halves[0] | (halves[1] << @as(@Vector(16, u3), @splat(4))));
                    inline for (0..4) |k| std.mem.writeInt(u32, out[group * 64 + k * 16 + lane * 4 ..][0..4], words[k], builtin.cpu.arch.endian());
                }
            }
        }
    }
}

inline fn dotLane(acc: Tile, a: Bytes, x: Words, comptime k: usize) Tile {
    if (comptime builtin.target.cpu.arch == .aarch64 and std.Target.aarch64.featureSetHas(builtin.target.cpu.features, .dotprod)) {
        return asm ("sdot %[sum].4s, %[a].16b, %[x].4b[" ++ ([4][]const u8{ "0", "1", "2", "3" })[k] ++ "]"
            : [sum] "=w" (-> Tile),
            : [a] "w" (a),
              [x] "w" (x),
              [in] "0" (acc),
        );
    }
    return dotInto(acc, @bitCast(a), @bitCast(@as(Words, @splat(x[k]))));
}

fn dotPackedIQ3(row: []const u8, qx: *const QuantX) Floats {
    var total: Floats = @splat(0);
    for (0..qx.cols / 256) |b| {
        const quartet = row[b * 512 ..][0..512];
        const meta = row[qx.cols / 256 * 512 + b * 24 ..][0..24];
        const d: Floats = @floatCast(@as(*align(1) const @Vector(4, f16), @ptrCast(&meta[0])).*);
        const scales: Words = @as(*align(1) const Words, @ptrCast(&meta[8])).*;
        inline for (0..8) |group| {
            const idx = b * 8 + group;
            const xlo: Words = @as(*align(1) const Words, @ptrCast(&qx.q[idx * 32])).*;
            const xhi: Words = @as(*align(1) const Words, @ptrCast(&qx.q[idx * 32 + 16])).*;
            var acc: Tile = @splat(qx.offsets[idx]);
            inline for (0..4) |k| {
                const vals: Bytes = quartet[group * 64 + k * 16 ..][0..16].*;
                acc = dotLane(acc, vals << @splat(4), xlo, k);
                acc = dotLane(acc, vals & @as(Bytes, @splat(0xf0)), xhi, k);
            }
            const nibble = (scales >> @splat(group * 4)) & @as(Words, @splat(15));
            const factor: Floats = @floatFromInt(nibble * @as(Words, @splat(2)) + @as(Words, @splat(1)));
            const dots = acc >> @splat(3);
            total += d * factor * @as(Floats, @splat(qx.d[idx])) * @as(Floats, @floatFromInt(dots));
        }
    }
    return total;
}

test "packed IQ3 preserves four rows including signs and group scales" {
    var rng = std.Random.DefaultPrng.init(804);
    var raw: [4 * 16 * 110]u8 = undefined;
    var encoded: [4 * 16 * 134]u8 = undefined;
    var x: [4096]f32 = undefined;
    var q: QuantX = .{};
    for (0..32) |_| {
        sowBlockScales(&raw, 110, rng.random());
        for (&x) |*v| v.* = rng.random().float(f32) * 2 - 1;
        q.fill(&.{}, &x);
        q.fillOffsets();
        packIQ3(&encoded, &raw, x.len);
        const result = dotPackedIQ3(&encoded, &q);
        inline for (0..4) |i| try std.testing.expectEqual(dotIQ3_SInt(raw[i * 16 * 110 ..][0 .. 16 * 110], &q), result[i]);
    }
}

// Reduce four independent SDOT results without moving lanes through scalar
// registers. Two pairwise stages keep each group's signed sum in its own lane.
inline fn pairSum(a: Tile, b: Tile) Tile {
    if (comptime builtin.target.cpu.arch == .aarch64) {
        return asm ("addp %[dst].4s, %[a].4s, %[b].4s"
            : [dst] "=w" (-> Tile),
            : [a] "w" (a),
              [b] "w" (b),
        );
    }
    return .{ a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3] };
}

/// Integer dot for IQ4_XS using the nonlinear codebook.
fn dotIQ4_XSInt(row: []const u8, qx: *const QuantX) f32 {
    const block_elems = 256;
    const block_bytes = 136;

    const nibble: @Vector(16, u8) = @splat(0x0f);
    const shift: @Vector(16, u3) = @splat(4);

    var total: f32 = 0.0;
    var at: usize = 0;
    var i: usize = 0;
    while (i < qx.cols) : (i += block_elems) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        // Each half stores four scales in two low bytes and one high
        // byte. Decode all four lanes together without expanding the row.
        const low = std.mem.readInt(u32, row[at + 4 ..][0..4], .little);
        const high: u32 = std.mem.readInt(u16, row[at + 2 ..][0..2], .little);
        inline for (0..2) |half| {
            const lo_bits = (@as(Words, @splat(low >> (half * 16))) >> @as(@Vector(4, u5), .{ 0, 4, 8, 12 })) & @as(Words, @splat(15));
            const hi_bits = (@as(Words, @splat(high >> (half * 8))) >> @as(@Vector(4, u5), .{ 0, 2, 4, 6 })) & @as(Words, @splat(3));
            const signed = @as(Tile, @bitCast(lo_bits | (hi_bits << @splat(4)))) - @as(Tile, @splat(32));
            var parts: [4]Tile = undefined;
            inline for (0..4) |k| {
                const ib = half * 4 + k;
                const qs: Bytes = row[at + 8 + ib * 16 ..][0..16].*;
                const base = i + ib * 32;
                const acc = dotInto(@splat(0), lookup16(iq4_table, qs & nibble), qx.q[base..][0..16].*);
                parts[k] = dotInto(acc, lookup16(iq4_table, qs >> shift), qx.q[base + 16 ..][0..16].*);
            }
            const dots = pairSum(pairSum(parts[0], parts[1]), pairSum(parts[2], parts[3]));
            const scales_x: Floats = qx.d[i / 32 + half * 4 ..][0..4].*;
            const terms = @as(Floats, @splat(d)) * @as(Floats, @floatFromInt(signed)) * scales_x * @as(Floats, @floatFromInt(dots));
            inline for (0..4) |g| total += terms[g];
        }
        at += block_bytes;
    }
    return total;
}

/// Eight codebook bytes with one sign bit each, as floats. Branching per sign costs more
/// than the arithmetic around it, so the sign is a select.
inline fn signedOctet(raw: [8]u8, signs: u8) @Vector(8, f32) {
    const bits: @Vector(8, u8) = @splat(signs);
    const masks: @Vector(8, u8) = .{ 1, 2, 4, 8, 16, 32, 64, 128 };
    const negative = (bits & masks) != @as(@Vector(8, u8), @splat(0));
    const values: @Vector(8, f32) = @floatFromInt(@as(@Vector(8, u8), raw));
    return @select(f32, negative, -values, values);
}

/// Fused dot for `iq3_s`, which is more than half of this checkpoint by weight.
///
/// One grid entry already carries four values, so unlike iq4_xs the lookup is not the cost
/// here. What is, is writing the row out and reading it back, and applying the group scale
/// to all thirty two values rather than once to their sum. Both go away by folding the dot
/// into the unpack.
fn dotIQ3_S(row: []const u8, x: []const f32) f32 {
    const block_elems = 256;
    const block_bytes = 110;

    var acc: @Vector(8, f32) = @splat(0.0);
    var at: usize = 0;
    var i: usize = 0;
    while (i < x.len) : (i += block_elems) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        const qs = row[at + 2 ..][0..64];
        const qh = row[at + 66 ..][0..8];
        const signs = row[at + 74 ..][0..32];
        const scales = row[at + 106 ..][0..4];

        // Each scale byte carries two groups of thirty two, and each group its own qh byte.
        for (0..8) |group| {
            const nibble = if (group % 2 == 0)
                scales[group / 2] & 0xf
            else
                scales[group / 2] >> 4;
            const db = d * (1.0 + 2.0 * @as(f32, @floatFromInt(nibble)));

            const qh_byte = qh[group];
            var partial: @Vector(8, f32) = @splat(0.0);
            for (0..4) |l| {
                const shift_hi: u5 = @intCast(8 - 2 * l);
                const shift_lo: u5 = @intCast(7 - 2 * l);
                const first = @as(u16, qs[group * 8 + 2 * l]) |
                    @as(u16, @truncate((@as(u32, qh_byte) << shift_hi) & 0x100));
                const second = @as(u16, qs[group * 8 + 2 * l + 1]) |
                    @as(u16, @truncate((@as(u32, qh_byte) << shift_lo) & 0x100));

                const raw = gridOctet(first, second);
                const base = i + group * 32 + l * 8;
                const xv: @Vector(8, f32) = x[base..][0..8].*;
                partial += signedOctet(raw, signs[group * 4 + l]) * xv;
            }
            acc += @as(@Vector(8, f32), @splat(db)) * partial;
        }
        at += block_bytes;
    }
    return @reduce(.Add, acc);
}

/// Two grid entries side by side, lowest byte first whatever the host order is.
inline fn gridOctet(first: u16, second: u16) [8]u8 {
    const lo: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, quant.iq_grid.iq3s_grid[first]));
    const hi: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, quant.iq_grid.iq3s_grid[second]));
    return lo ++ hi;
}

/// Random bytes make a fine codebook payload but a nonsense block scale: a random f16 is
/// sometimes an infinity or a NaN, and every comparison against a NaN is false, so a test
/// can pass or fail on which way round it is written. Every block gets a sane scale here.
pub fn sowBlockScales(row: []u8, block_bytes: usize, rand: std.Random) void {
    rand.bytes(row);
    var at: usize = 0;
    while (at + block_bytes <= row.len) : (at += block_bytes) {
        const scale: f16 = @floatCast(rand.float(f32) * 0.05 + 0.001);
        std.mem.writeInt(u16, row[at..][0..2], @bitCast(scale), .little);
    }
}

test "the fused iq3_s dot matches unpacking the row first" {
    const allocator = std.testing.allocator;

    const cols = 512;
    const row_bytes = @as(usize, @intCast(try quant.rowBytes(.iq3_s, cols)));

    const row = try allocator.alloc(u8, row_bytes);
    defer allocator.free(row);
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    const unpacked = try allocator.alloc(f32, cols);
    defer allocator.free(unpacked);

    var prng = std.Random.DefaultPrng.init(0xc0de);
    const rand = prng.random();

    for (0..8) |trial| {
        sowBlockScales(row, 110, rand);
        for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

        try quant.dequantize(.iq3_s, row, unpacked);
        const want = dot(unpacked, x);
        const got = dotIQ3_S(row, x);

        std.testing.expect(@abs(want - got) <= 1e-4 * @max(1.0, @abs(want))) catch |err| {
            std.debug.print("trial {d}: want {d} got {d}\n", .{ trial, want, got });
            return err;
        };
    }
}

/// Sixteen lookups into a sixteen byte table at once.
///
/// aarch64 has one instruction for this and nothing portable reaches it: `@shuffle` takes a
/// comptime mask, `std.simd` has no runtime form, and a vector cannot be indexed by a
/// runtime value at all. Gathering the iq4_xs codebook one weight at a time costs three
/// times the rest of that kernel put together, which is what the assembly buys.
///
/// Every index here is a nibble. The hardware reads anything above 15 as zero and the
/// fallback wraps instead, so keep callers to four bits rather than relying on either.
/// Adds sixteen i8 products into four i32 lanes, four products to a lane.
///
/// One `sdot` does the lot. LLVM will not form it from a widening multiply and a reduction,
/// and emits `smull`, `smull2`, `saddl` and `saddl2` instead. Integer addition is
/// associative, so grouping the products four at a time rather than sixteen gives the same
/// sum to the bit.
inline fn dotInto(acc: @Vector(4, i32), a: @Vector(16, i8), b: @Vector(16, i8)) @Vector(4, i32) {
    if (comptime builtin.target.cpu.arch == .aarch64 and
        std.Target.aarch64.featureSetHas(builtin.target.cpu.features, .dotprod))
    {
        return asm ("sdot %[sum].4s, %[a].16b, %[b].16b"
            : [sum] "=w" (-> @Vector(4, i32)),
            : [a] "w" (a),
              [b] "w" (b),
              [in] "0" (acc),
        );
    }

    const left: [16]i8 = a;
    const right: [16]i8 = b;
    var out: [4]i32 = acc;
    for (0..4) |lane| {
        for (0..4) |k| {
            out[lane] += @as(i32, left[lane * 4 + k]) * @as(i32, right[lane * 4 + k]);
        }
    }
    return out;
}

inline fn lookup16(table: @Vector(16, i8), index: @Vector(16, u8)) @Vector(16, i8) {
    if (comptime builtin.target.cpu.arch == .aarch64) {
        return asm ("tbl %[out].16b, {%[tab].16b}, %[idx].16b"
            : [out] "=w" (-> @Vector(16, i8)),
            : [tab] "w" (table),
              [idx] "w" (index),
        );
    }

    const codes: [16]i8 = table;
    const raw: [16]u8 = index;
    var out: [16]i8 = undefined;
    for (&out, raw) |*slot, at| slot.* = codes[at & 0xf];
    return out;
}

const iq4_table: @Vector(16, i8) = quant.iq_grid.kvalues_iq4nl;

/// Fused dot for `iq4_xs`, the type the expert weights are in.
///
/// Unpacking a row to a buffer and reading it back costs a store and a load per weight, and
/// applies the sub-block scale to all thirty two values rather than once to their sum. Both
/// go away here. What actually held this kernel back was the codebook lookup: done one
/// weight at a time it cost three quarters of the running time, so it goes through
/// `lookup16` sixteen at a time.
fn dotIQ4_XS(row: []const u8, x: []const f32) f32 {
    const block_elems = 256;
    const block_bytes = 136;

    const nibble: @Vector(16, u8) = @splat(0x0f);
    const shift: @Vector(16, u3) = @splat(4);

    // One accumulator per lane across the whole row, reduced once at the end, so the
    // per sub-block scale is the only thing that has to be applied as it goes.
    var acc: @Vector(16, f32) = @splat(0.0);
    var at: usize = 0;
    var i: usize = 0;
    while (i < x.len) : (i += block_elems) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        const scales_h = std.mem.readInt(u16, row[at + 2 ..][0..2], .little);
        const scales_l = row[at + 4 ..][0..4];
        var qs_at = at + 8;

        for (0..8) |ib| {
            const low = (scales_l[ib / 2] >> @as(u3, @intCast(ib % 2 * 4))) & 0xf;
            const high = (scales_h >> @as(u4, @intCast(ib * 2))) & 3;
            const ls = @as(i32, low) | (@as(i32, high) << 4);
            const dl: @Vector(16, f32) = @splat(d * @as(f32, @floatFromInt(ls - 32)));

            // The low nibbles hold the first sixteen values of the sub-block and the high
            // nibbles the next sixteen.
            const qs: @Vector(16, u8) = row[qs_at..][0..16].*;
            const lo: @Vector(16, f32) = @floatFromInt(lookup16(iq4_table, qs & nibble));
            const hi: @Vector(16, f32) = @floatFromInt(lookup16(iq4_table, qs >> shift));

            const base = i + ib * 32;
            const x_lo: @Vector(16, f32) = x[base..][0..16].*;
            const x_hi: @Vector(16, f32) = x[base + 16 ..][0..16].*;
            acc += dl * (lo * x_lo + hi * x_hi);

            qs_at += 16;
        }
        at += block_bytes;
    }
    return @reduce(.Add, acc);
}

test "the table lookup agrees with indexing the codebook one at a time" {
    const codes: [16]i8 = quant.iq_grid.kvalues_iq4nl;

    var raw: [16]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0xf00d);
    for (&raw) |*slot| slot.* = prng.random().int(u8) & 0xf;

    const got: [16]i8 = lookup16(iq4_table, raw);
    for (got, raw) |value, at| try std.testing.expectEqual(codes[at], value);

    // Reversed order catches a lookup that quietly returns its input.
    for (&raw, 0..) |*slot, j| slot.* = @intCast(15 - j);
    const back: [16]i8 = lookup16(iq4_table, raw);
    for (back, 0..) |value, j| try std.testing.expectEqual(codes[15 - j], value);
}

test "the fused iq4_xs dot matches unpacking the row first" {
    const allocator = std.testing.allocator;

    // Two whole blocks, so the outer loop runs more than once.
    const cols = 512;
    const row_bytes = @as(usize, @intCast(try quant.rowBytes(.iq4_xs, cols)));

    const row = try allocator.alloc(u8, row_bytes);
    defer allocator.free(row);
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    const unpacked = try allocator.alloc(f32, cols);
    defer allocator.free(unpacked);

    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rand = prng.random();

    for (0..8) |trial| {
        sowBlockScales(row, 136, rand);
        for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

        try quant.dequantize(.iq4_xs, row, unpacked);
        const want = dot(unpacked, x);
        const got = dotIQ4_XS(row, x);

        // Only the order of the sum differs, so the gap is rounding and nothing else.
        std.testing.expect(@abs(want - got) <= 1e-5 * @max(1.0, @abs(want))) catch |err| {
            std.debug.print("trial {d}: want {d} got {d}\n", .{ trial, want, got });
            return err;
        };
    }
}

/// Fused dot for `q8_0`, the type most of a token's bytes are in.
///
/// The shared unpacker builds a `@Vector(32, f32)`, which is eight NEON registers wide and
/// leans on the compiler to split both the integer widening and the multiply. Doing the work
/// in register sized pieces and folding the dot in keeps the values in registers, so the row
/// is never written to memory at all.
fn dotQ8_0(row: []const u8, x: []const f32) f32 {
    const block_elems = 32;
    const block_bytes = 34;

    var total: f32 = 0.0;
    var at: usize = 0;
    var i: usize = 0;
    while (i < x.len) : (i += block_elems) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));

        var acc: [accumulators]V = @splat(@splat(0.0));
        inline for (&acc, 0..) |*sum, j| {
            const raw: @Vector(lanes, u8) = row[at + 2 + j * lanes ..][0..lanes].*;
            const qv: @Vector(lanes, i8) = @bitCast(raw);
            const wv: V = @floatFromInt(qv);
            const xv: V = x[i + j * lanes ..][0..lanes].*;
            sum.* += wv * xv;
        }
        // Four accumulators cover sixteen of the thirty two values, so the block needs two
        // passes over the same registers.
        inline for (&acc, 0..) |*sum, j| {
            const off = lanes * accumulators + j * lanes;
            const raw: @Vector(lanes, u8) = row[at + 2 + off ..][0..lanes].*;
            const qv: @Vector(lanes, i8) = @bitCast(raw);
            const wv: V = @floatFromInt(qv);
            const xv: V = x[i + off ..][0..lanes].*;
            sum.* += wv * xv;
        }

        var block: f32 = 0.0;
        inline for (acc) |sum| block += @reduce(.Add, sum);
        total += d * block;
        at += block_bytes;
    }
    return total;
}

test "the fused q8_0 dot agrees with unpacking then dotting" {
    const allocator = std.testing.allocator;

    const cols = 256;
    const blocks = cols / 32;

    const row = try allocator.alloc(u8, blocks * 34);
    defer allocator.free(row);
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    const unpacked = try allocator.alloc(f32, cols);
    defer allocator.free(unpacked);

    var prng = std.Random.DefaultPrng.init(0xbeef);
    const rand = prng.random();
    for (row) |*b| b.* = rand.int(u8);
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
    // A sane scale in every block, since random bytes can decode to inf or nan as an f16.
    for (0..blocks) |b| {
        std.mem.writeInt(u16, row[b * 34 ..][0..2], @bitCast(@as(f16, 0.0123)), .little);
    }

    try quant.dequantize(.q8_0, row, unpacked);
    const want = dot(unpacked, x);
    const got = dotQ8_0(row, x);

    try std.testing.expect(@abs(want - got) <= 1e-4 * @max(1.0, @abs(want)));
}

/// Widest activation the integer path will quantize onto the stack.
const max_quant_cols = 16384;

/// Workers a batched product will split across. The decoded rows are indexed by slot, and a
/// fixed bound keeps them off the heap for the duration of one call.
const max_slots = 256;

/// The activation quantized to int8 in blocks of 32, matching q8_0's own layout.
/// An input vector as eight bit integers with a scale for each 32.
pub const QuantX = struct {
    q: [max_quant_cols]i8 = undefined,
    d: [max_quant_cols / 32]f32 = undefined,
    cols: usize = 0,
    offsets: [max_quant_cols / 32]i32 = undefined,

    pub fn fillOffsets(self: *QuantX) void {
        for (0..self.cols / 32) |i| self.fillOffset(i);
    }

    /// High nibbles contribute 16*n. Seed with 8*sum(q) so the fixed-point dot has three
    /// fractional bits and no row correction.
    pub fn fillOffset(self: *QuantX, i: usize) void {
        self.offsets[i] = eightSums(self.q[i * 32 ..][0..32]);
    }

    /// Done once per matrix, then reused by every row, so its cost is amortized away.
    pub fn fill(self: *QuantX, exec: *const Context, x: []const f32) void {
        self.cols = x.len;
        if (x.len >= 32) {
            if (hostKernels(exec)) |host| return host.quantize.call(x.ptr, &self.q, &self.d, x.len / 32);
        }
        for (0..x.len / 32) |b| self.fillBlock(b, x[b * 32 ..][0..32]);
    }

    pub inline fn fillBlock(self: *QuantX, b: usize, blk: *const [32]f32) void {
        roundBlock(self.q[b * 32 ..][0..32], &self.d[b], blk);
    }
};

inline fn roundBlock(q: *[32]i8, d: *f32, blk: *const [32]f32) void {
    const Vec = @Vector(4, f32);
    var peak: Vec = @splat(0);
    inline for (0..8) |k| peak = @max(peak, @abs(@as(Vec, blk[k * 4 ..][0..4].*)));
    const amax = @reduce(.Max, peak);

    const scale = amax / 127.0;
    d.* = scale;
    const inv: f32 = if (scale > 0.0) 1.0 / scale else 0.0;
    inline for (0..8) |k| {
        const scaled = @as(Vec, blk[k * 4 ..][0..4].*) * @as(Vec, @splat(inv));
        const rounded: @Vector(4, i8) = @intFromFloat(@round(scaled));
        q[k * 4 ..][0..4].* = rounded;
    }
}

/// The same as `QuantX.fill`, into the memory of the caller.
pub fn roundInput(exec: *const Context, x: []const f32, q: []i8, d: []f32) void {
    std.debug.assert(x.len == q.len and x.len == 32 * d.len);
    if (hostKernels(exec)) |host| return host.quantize.call(x.ptr, q.ptr, d.ptr, d.len);
    for (d, 0..) |*scale, b| roundBlock(q[32 * b ..][0..32], scale, x[32 * b ..][0..32]);
}

/// Eight times the sum of a group.
pub fn eightSums(q: *const [32]i8) i32 {
    const eights: @Vector(16, i8) = @splat(8);
    return @reduce(.Add, dotInto(dotInto(@splat(0), eights, q[0..16].*), eights, q[16..32].*));
}

/// Project the first matrix on the device while workers process the rest.
/// All outputs are disjoint and share the same quantized activation.
pub fn projectSplit(exec: *const Context, outs: []const []f32, matrices: []const Tensor, x: []const f32) Error!bool {
    return projectSplitBatch(exec, 1, .{outs}, matrices, .{x});
}

/// Run one device launch and one worker dispatch for both speculative positions.
/// Workers keep the same matrix rows for both inputs to reuse cached weights.
pub fn projectSplitBatch(exec: *const Context, comptime width: usize, outputs: [width][]const []f32, matrices: []const Tensor, xs: [width][]const f32) Error!bool {
    comptime std.debug.assert(width == 1 or width == 2);
    const x = xs[0];
    const outs = outputs[0];
    if (!deviceProjections(exec) or exec.workers() < 2 or x.len == 0 or x.len > max_quant_cols or x.len % 32 != 0) return false;
    if (outs.len != matrices.len or outs.len < 2) return error.Malformed;
    for (outputs, xs) |views, input| {
        if (views.len != outs.len or input.len != x.len) return error.Malformed;
        for (views, outs) |view, out| if (view.len != out.len) return error.Malformed;
    }
    const stride = x.len / 32 * 34;
    var rows: usize = 0;
    for (outs, matrices, 0..) |out, m, i| {
        if (m.quant != .q8_0 or out.len < 8) return false;
        if (m.rank() != 2 or m.dims[0] != out.len or m.dims[1] != x.len or out.len > m.data.len / stride) return error.Malformed;
        if ((out.len * stride >= q8_device_threshold) != (i == 0)) return false;
        if (i != 0) rows += out.len;
    }
    if (!exec.device().?.takes(.{ .matrices = &.{matrices[0].data[0 .. outs[0].len * stride]}, .kind = .q8_0, .cols = x.len })) return false;
    const Work = struct {
        inputs: [width]QuantX = undefined,
        outs: [width][]const []f32,
        matrices: []const Tensor,
        engine: *jit.Compute,
        failed: bool = false,

        fn device(ctx: *anyopaque) void {
            const w: *@This() = @ptrCast(@alignCast(ctx));
            const a = &w.inputs[0];
            const cols = a.cols;
            const blocks = cols / 32;
            const bytes = w.outs[0][0].len * blocks * 34;
            const matrix = w.matrices[0].data[0..bytes];
            if (width == 2) {
                const b = &w.inputs[1];
                w.engine.q8Pair(.{ w.outs[0][0], w.outs[1][0] }, &.{matrix}, .{ a.q[0..cols], b.q[0..cols] }, .{ a.d[0..blocks], b.d[0..blocks] }) catch {
                    w.failed = true;
                };
            } else {
                w.engine.q8_0Gemv(w.outs[0][0], matrix, a.q[0..cols], a.d[0..blocks], @intCast(blocks)) catch {
                    w.failed = true;
                };
            }
        }

        fn cpu(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const w: *const @This() = @ptrCast(@alignCast(ctx));
            for (w.outs, &w.inputs) |views, *input| projectRows(if (w.engine.host) |*host| host else null, views[1..], w.matrices[1..], input, first, last);
        }
    };
    var work = Work{ .outs = outputs, .matrices = matrices, .engine = exec.device().? };
    for (&work.inputs, xs) |*input, src| input.fill(exec, src);
    exec.runAlongside(rows, exec.workers(), &work, Work.cpu, .{ .ctx = &work, .run = Work.device });
    if (work.failed) return error.ComputeFailed;
    return true;
}

fn hostQ8(host: ?*const HostKernels, row: []const u8, input: *const QuantX) f32 {
    if (host) |k| return k.q8.call(row.ptr, &input.q, &input.d, @intCast(input.cols / 32));
    return dotQ8_0Int(row, input);
}

fn projectRows(host: ?*const HostKernels, outs: []const []f32, matrices: []const Tensor, input: *const QuantX, first: usize, last: usize) void {
    const stride = input.cols / 32 * 34;
    var base: usize = 0;
    for (outs, matrices) |out, matrix| {
        if (last <= base) break;
        if (first < base + out.len) {
            for (first -| base..@min(out.len, last - base)) |r|
                out[r] = hostQ8(host, matrix.data[r * stride ..][0..stride], input);
        }
        base += out.len;
    }
}

/// Prepare the activation once, then let each consumer project its own rows.
pub const Q8Projection = struct {
    host: ?*const HostKernels = null,
    input: QuantX = .{},
    weights: []const u8,
    out: []f32,

    pub fn init(self: *@This(), exec: *const Context, out: []f32, matrix: Tensor, x: []const f32) Error!void {
        try self.prepare(exec, out, matrix, x);
        self.input.fill(exec, x);
    }

    pub fn prepare(self: *@This(), exec: *const Context, out: []f32, matrix: Tensor, x: []const f32) Error!void {
        if (matrix.quant != .q8_0 or matrix.rank() != 2 or matrix.dims[0] != out.len or matrix.dims[1] != x.len or
            x.len == 0 or x.len > max_quant_cols or x.len % 32 != 0 or matrix.data.len < out.len * (x.len / 32 * 34)) return error.Malformed;
        self.host = hostKernels(exec);
        self.weights = matrix.data;
        self.out = out;
        self.input.cols = x.len;
    }

    pub fn rebuild(self: *@This(), x: []f32, comb: []const f32, mix: []const f32, sub: []const f32, start: usize, count: usize) void {
        std.debug.assert(x.len == 4 * 4096 and comb.len == 16 and mix.len == 4 and sub.len == 4096);
        std.debug.assert(start % 32 == 0 and count != 0 and count % 32 == 0 and start + count <= 4096);
        const host = self.host.?;
        host.residual.call(x.ptr + start, comb.ptr, mix.ptr, sub.ptr + start, count);
        for (0..4) |stream| {
            const offset = stream * 4096 + start;
            host.quantize.call(x.ptr + offset, self.input.q[offset..].ptr, self.input.d[offset / 32 ..].ptr, count / 32);
        }
    }

    pub fn projectPair(self: *const @This(), other: *const @This(), first: usize, last: usize) void {
        var begin = first;
        if (self.host) |host| {
            const quartets = (last - first) / 4;
            if (quartets != 0 and self.input.cols == 128 and other.input.cols == 128 and
                self.weights.ptr == other.weights.ptr and other.host == host)
            {
                host.gate128_pair.call(self.weights.ptr + first * 136, &self.input.q, &self.input.d, self.out.ptr + first, quartets, &other.input.q, &other.input.d, other.out.ptr + first);
                begin += quartets * 4;
            }
        }
        if (begin < last) {
            self.project(begin, last);
            other.project(begin, last);
        }
    }

    pub fn project(self: *const @This(), first: usize, last: usize) void {
        const stride = self.input.cols / 32 * 34;
        var begin = first;
        if (self.host) |host| {
            const quartets = (last - first) / 4;
            if (self.input.cols == 128 and quartets != 0) {
                host.gate128.call(self.weights.ptr + first * stride, &self.input.q, &self.input.d, self.out.ptr + first, quartets);
                begin += quartets * 4;
            }
        }
        for (begin..last) |r| self.out[r] = hostQ8(self.host, self.weights[r * stride ..][0..stride], &self.input);
    }
};

test "Q8 gate projection preserves block order and partial worker ranges" {
    var kernels = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var rng = std.Random.DefaultPrng.init(8325);
    var weights: [130 * 136]u8 = undefined;
    sowBlockScales(&weights, 34, rng.random());
    var x: [128]f32 = undefined;
    for (&x) |*v| v.* = rng.random().float(f32) * 2 - 1;
    var out: [130]f32 = @splat(-1);
    var gate = Q8Projection{ .host = &kernels, .weights = &weights, .out = &out };
    gate.input.fill(&.{}, &x);
    var out2: [130]f32 = undefined;
    var other = Q8Projection{ .host = &kernels, .weights = &weights, .out = &out2 };
    for (&x) |*v| v.* = rng.random().float(f32) * 6 - 3;
    other.input.fill(&.{}, &x);
    for ([_]usize{ 0, 1, 3, 4, 7, 8, 127, 128 }) |len| {
        @memset(&out, -1);
        gate.project(1, 1 + len);
        for (out, 0..) |actual, i| {
            const expected = if (i >= 1 and i <= len) dotQ8_0Int(weights[i * 136 ..][0..136], &gate.input) else -1;
            try std.testing.expectEqual(expected, actual);
        }
        @memset(&out, -1);
        @memset(&out2, -1);
        gate.projectPair(&other, 1, 1 + len);
        for (out, out2, 0..) |a, b, i| {
            const row = weights[i * 136 ..][0..136];
            try std.testing.expectEqual(if (i >= 1 and i <= len) dotQ8_0Int(row, &gate.input) else -1, a);
            try std.testing.expectEqual(if (i >= 1 and i <= len) dotQ8_0Int(row, &other.input) else -1, b);
        }
    }
}

/// Integer dot for `q8_0`, the type most of a token's bytes are in.
///
/// The f32 path converts every weight from int8 to float before multiplying, which is the
/// single most expensive thing the kernel does. Quantizing the ACTIVATION once per matrix
/// instead lets the whole product run in integers, so the weights are used in the form they
/// are already stored in. This is what llama.cpp's quantized kernels do.
fn dotQ8_0Int(row: []const u8, qx: *const QuantX) f32 {
    const block_bytes = 34;

    var total: f32 = 0.0;
    var at: usize = 0;
    var i: usize = 0;
    var b: usize = 0;
    while (i < qx.cols) : (i += 32) {
        const dw: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));

        var acc: @Vector(4, i32) = @splat(0);
        inline for (0..2) |half| {
            const raw: @Vector(16, u8) = row[at + 2 + half * 16 ..][0..16].*;
            const wv: @Vector(16, i8) = @bitCast(raw);
            const xv: @Vector(16, i8) = qx.q[i + half * 16 ..][0..16].*;
            // i8 times i8 tops out at 16129 and 32 of them cannot overflow i32.
            acc = dotInto(acc, wv, xv);
        }

        total += dw * qx.d[b] * @as(f32, @floatFromInt(@reduce(.Add, acc)));
        at += block_bytes;
        b += 1;
    }
    return total;
}

test "the integer q8_0 dot tracks the float one closely" {
    const allocator = std.testing.allocator;

    const cols = 512;
    const blocks = cols / 32;

    const row = try allocator.alloc(u8, blocks * 34);
    defer allocator.free(row);
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    const unpacked = try allocator.alloc(f32, cols);
    defer allocator.free(unpacked);

    var prng = std.Random.DefaultPrng.init(0x1234);
    const rand = prng.random();
    for (row) |*byte| byte.* = rand.int(u8);
    for (0..blocks) |b| {
        std.mem.writeInt(u16, row[b * 34 ..][0..2], @bitCast(@as(f16, 0.0071)), .little);
    }
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    try quant.dequantize(.q8_0, row, unpacked);
    const want = dot(unpacked, x);

    var qx: QuantX = .{};
    qx.fill(&.{}, x);
    const got = dotQ8_0Int(row, &qx);

    // Quantizing the activation to int8 loses a little, so this is a closeness check. The
    // error is bounded by the block scale, not by the size of the sum.
    const scale = @abs(want) + @as(f32, @floatFromInt(cols)) * 0.01;
    try std.testing.expect(@abs(want - got) <= 0.02 * scale);
}

test "the integer i-quant dots track the float ones closely" {
    const allocator = std.testing.allocator;

    const cols = 512;
    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    const unpacked = try allocator.alloc(f32, cols);
    defer allocator.free(unpacked);

    var prng = std.Random.DefaultPrng.init(0xa11ce);
    const rand = prng.random();

    for ([_]QuantType{ .iq3_s, .iq4_xs }) |kind| {
        const row = try allocator.alloc(u8, @intCast(try quant.rowBytes(kind, cols)));
        defer allocator.free(row);

        const block_bytes: usize = if (kind == .iq3_s) 110 else 136;
        for (0..8) |_| {
            sowBlockScales(row, block_bytes, rand);
            for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

            try quant.dequantize(kind, row, unpacked);
            const want = dot(unpacked, x);

            var qx: QuantX = .{};
            qx.fill(&.{}, x);
            const got = switch (kind) {
                .iq3_s => dotIQ3_SInt(row, &qx),
                else => dotIQ4_XSInt(row, &qx),
            };

            // The activation is rounded to int8, so the gap scales with the size of the
            // terms rather than with the size of their sum, which may cancel to nearly zero.
            var magnitude: f32 = 0.0;
            for (unpacked, x) |w, v| magnitude += @abs(w * v);
            try std.testing.expect(@abs(want - got) <= 0.01 * magnitude);
        }
    }
}

/// Scratch for a batched product. Holds one quantized activation per vector in the batch,
/// which is about 18 KiB each, so it is allocated once and reused rather than put on a stack.
pub const BatchScratch = struct {
    options: Options = .{},
    quant: []QuantX,
    rows: []f32,
    /// One decoded i-quant row per worker, so the unpack is paid once for the whole batch.
    decoded_vals: []i8,
    decoded_scales: []f32,
    cols: usize,

    pub fn alloc(gpa: std.mem.Allocator, exec: *const Context, width: usize, cols: usize) error{OutOfMemory}!BatchScratch {
        const quant_buf = try gpa.alloc(QuantX, width);
        errdefer gpa.free(quant_buf);
        const rows_buf = try gpa.alloc(f32, scratchLen(exec, cols));
        errdefer gpa.free(rows_buf);
        const slots = exec.workers();
        const vals = try gpa.alloc(i8, slots * cols);
        errdefer gpa.free(vals);
        return .{
            .quant = quant_buf,
            .rows = rows_buf,
            .decoded_vals = vals,
            .decoded_scales = try gpa.alloc(f32, slots * (cols / 32 + 1)),
            .cols = cols,
        };
    }

    pub fn free(self: BatchScratch, gpa: std.mem.Allocator) void {
        gpa.free(self.decoded_scales);
        gpa.free(self.decoded_vals);
        gpa.free(self.rows);
        gpa.free(self.quant);
    }

    /// The slot's decoded row, or null when the scratch was sized for a narrower matrix than
    /// this one or for fewer workers than the pool now has.
    fn decoded(self: BatchScratch, slot: usize, cols: usize) ?DecodedRow {
        if (cols > self.cols) return null;
        const per_scale = self.cols / 32 + 1;
        if ((slot + 1) * cols > self.decoded_vals.len) return null;
        if ((slot + 1) * per_scale > self.decoded_scales.len) return null;
        return .{
            .vals = self.decoded_vals[slot * cols ..][0..cols],
            .scales = self.decoded_scales[slot * per_scale ..][0 .. cols / 32],
        };
    }
};

const BatchChunk = struct {
    outs: []const []f32,
    weight: []const u8,
    quant_type: QuantType,
    cols: usize,
    row_bytes: usize,
    xs: []const []const f32,
    qxs: ?[]const QuantX,
    /// One decoded row per worker when the row is worth decoding once, null otherwise.
    decode: ?[]const DecodedRow,
    /// One f32 row of `cols` per worker, so bf16 widens a row once for the whole batch.
    widened: []f32,
    layout: quant.Layout,
    failed: std.atomic.Value(bool),

    fn rowRange(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *BatchChunk = @ptrCast(@alignCast(ctx));

        if (self.qxs) |qxs| {
            // An i-quant row costs more to unpack than to multiply, so when there is more
            // than one activation to serve it is decoded once and dotted many times. q8_0
            // needs none of this: its row is already int8 and a scale.
            if (self.decode) |decoded| {
                for (first..last) |r| {
                    const row = self.weight[r * self.row_bytes ..][0..self.row_bytes];
                    switch (self.quant_type) {
                        .iq3_s => decodeIQ3_S(row, self.cols, decoded[slot]),
                        .iq4_xs => decodeIQ4_XS(row, self.cols, decoded[slot]),
                        else => unreachable,
                    }
                    for (self.outs, qxs) |out, *qx| out[r] = dotDecoded(decoded[slot], qx);
                }
                return;
            }

            // The row is read once and dotted against every activation, which is the whole
            // point: the weights are what the memory system is spending its time on.
            for (first..last) |r| {
                const row = self.weight[r * self.row_bytes ..][0..self.row_bytes];
                for (self.outs, qxs) |out, *qx| {
                    out[r] = switch (self.quant_type) {
                        .iq3_s => dotIQ3_SInt(row, qx),
                        .iq4_xs => dotIQ4_XSInt(row, qx),
                        else => dotQ8_0Int(row, qx),
                    };
                }
            }
            return;
        }

        if (self.quant_type == .bf16) {
            const wide_row = self.widened[slot * self.cols ..][0..self.cols];
            for (first..last) |r| {
                widenBF16(self.weight[r * self.row_bytes ..][0..self.row_bytes], wide_row);
                for (self.outs, self.xs) |out, x| out[r] = dotWidened(wide_row, x);
            }
            return;
        }

        for (first..last) |r| {
            const row = self.weight[r * self.row_bytes ..][0..self.row_bytes];
            for (self.outs, self.xs) |out, x| {
                out[r] = rowDot(self.quant_type, row, x, self.layout) catch {
                    self.failed.store(true, .release);
                    return;
                };
            }
        }
    }
};

/// The same product as `gemv`, for several activations at once.
///
/// `outs[i][r] = sum over c of weight[r][c] * xs[i][c]`. Each result is identical to calling
/// `gemv` once per activation; the gain is that the weight is read once for the whole batch
/// instead of once per vector, and reading the weights is what prefill spends its time on.
pub fn gemvBatch(
    exec: *const Context,
    outs: []const []f32,
    weight: []const u8,
    quant_type: QuantType,
    rows: usize,
    cols: usize,
    xs: []const []const f32,
    scratch: BatchScratch,
) Error!void {
    std.debug.assert(outs.len == xs.len);
    std.debug.assert(outs.len <= scratch.quant.len);
    for (outs, xs) |out, x| {
        std.debug.assert(out.len == rows);
        std.debug.assert(x.len == cols);
    }
    if (outs.len == 0) return;

    const layout = quant.layout(quant_type);
    if (layout.block_elems == 0) return error.UnsupportedQuant;
    if (cols % layout.block_elems != 0) return error.Malformed;

    const row_bytes_u64 = try quant.rowBytes(quant_type, cols);
    const row_bytes = std.math.cast(usize, row_bytes_u64) orelse return error.Malformed;
    const total_bytes_needed = std.math.mul(usize, rows, row_bytes) catch return error.Malformed;
    if (weight.len < total_bytes_needed) return error.Malformed;

    const on_device = deviceProjections(exec) and exec.device().?.takes(.{ .matrices = &.{weight[0..total_bytes_needed]}, .kind = quant_type, .cols = cols });
    const host_batched = scratch.options.host_batch and !on_device and
        (quant_type == .q8_0 or quant_type == .iq3_s or quant_type == .iq4_xs);
    const batch_engine = if (quant_type == .bf16 or host_batched) null else exec.device();
    if (batch_engine) |engine| {
        var i: usize = 0;
        if (on_device and quant_type == .q6_k and total_bytes_needed >= 128 * 1024 * 1024) {
            while (i + 1 < xs.len) : (i += 2) {
                engine.q6Pair(.{ outs[i], outs[i + 1] }, weight[0..total_bytes_needed], .{ xs[i], xs[i + 1] }) catch return error.ComputeFailed;
            }
        }
        if (on_device and quant_type == .q8_0 and cols <= max_quant_cols and rows >= 8 and total_bytes_needed >= q8_device_threshold) {
            while (i + 1 < xs.len) : (i += 2) {
                try projectPair(exec, .{ outs[i], outs[i + 1] }, &.{weight[0..total_bytes_needed]}, .{ xs[i], xs[i + 1] });
            }
        }
        for (outs[i..], xs[i..]) |out, x| {
            try gemvWith(exec, scratch.options, out, weight, quant_type, rows, cols, x, scratch.rows);
        }
        return;
    }

    const quantizable = switch (quant_type) {
        .q8_0 => true,
        .iq3_s, .iq4_xs => cols % 256 == 0,
        else => false,
    };
    const use_int = quantizable and cols <= max_quant_cols and rows >= 8;
    if (use_int) {
        for (scratch.quant[0..xs.len], xs) |*qx, x| qx.fill(exec, x);
    }

    // The decode is only worth its store when more than one activation reads it, and only
    // the i-quants have a decode to speak of.
    const unpacks = quant_type == .iq3_s or quant_type == .iq4_xs;
    var slots: [max_slots]DecodedRow = undefined;
    var decode: ?[]const DecodedRow = null;
    const n = @min(exec.workers(), @min(scratch.rows.len / cols, max_slots));
    if (use_int and unpacks and outs.len > 1) {
        var ready = true;
        for (slots[0..n], 0..) |*row, slot| {
            row.* = scratch.decoded(slot, cols) orelse {
                ready = false;
                break;
            };
        }
        if (ready) decode = slots[0..n];
    }

    var chunk = BatchChunk{
        .outs = outs,
        .weight = weight,
        .quant_type = quant_type,
        .cols = cols,
        .row_bytes = row_bytes,
        .xs = xs,
        .qxs = if (use_int) scratch.quant[0..xs.len] else null,
        .decode = decode,
        .widened = scratch.rows,
        .layout = layout,
        .failed = .init(false),
    };

    // The work is the single vector threshold times the batch width, so a batch crosses it
    // sooner than one vector would.
    if (n <= 1 or rows * cols * outs.len < parallel_floor) {
        BatchChunk.rowRange(&chunk, 0, rows, 0);
        return if (chunk.failed.load(.acquire)) error.Malformed else {};
    }

    exec.run(rows, n, &chunk, BatchChunk.rowRange);
    return if (chunk.failed.load(.acquire)) error.Malformed else {};
}

/// The same over a `Tensor`, taking the shape from its dims.
pub fn gemvBatchTensor(
    exec: *const Context,
    outs: []const []f32,
    tensor: Tensor,
    xs: []const []const f32,
    scratch: BatchScratch,
) Error!void {
    if (tensor.dims.len != 2) return error.Malformed;
    const rows = std.math.cast(usize, tensor.dims[0]) orelse return error.Malformed;
    const cols = std.math.cast(usize, tensor.dims[1]) orelse return error.Malformed;
    return gemvBatch(exec, outs, tensor.data, tensor.quant, rows, cols, xs, scratch);
}

/// One matrix of `projectBatchMany`: `outs[t]` is the product with `xs[t]`.
pub const BatchProjection = struct { outs: []const []f32, tensor: Tensor, xs: []const []const f32 };

fn sameSet(held: []const []const f32, set: []const []const f32) bool {
    for (held, set) |a, b| if (a.ptr != b.ptr or a.len != b.len) return false;
    return true;
}

/// The number of projections that a device was installed for but that ran on another path.
pub fn fallbackCount(exec: *const Context) u64 {
    return if (exec.device()) |engine| engine.fallbacks else 0;
}

/// `gemvBatchTensor` for independent matrices that all take the same number of activations. Two
/// to `max_acts` activations on a device that holds the matrices take one launch set and one
/// synchronize for the whole group, and every weight is read once for all of them. Each kind
/// reads at most two different activation sets. Everything else goes one matrix at a time and is
/// counted by `fallbackCount`.
pub fn projectBatchMany(exec: *const Context, items: []const BatchProjection, scratch: BatchScratch) Error!void {
    if (items.len > 6) return error.Malformed;
    if (exec.tensix) |card| {
        for (items) |item| {
            if (!card.projectable(item.tensor)) break;
        } else if (items.len != 0) {
            var list: [6]@import("tensix.zig").Projection = undefined;
            for (items, list[0..items.len]) |item, *to| to.* = .{ .outs = item.outs, .tensor = item.tensor, .xs = item.xs };
            return card.project(exec, list[0..items.len]) catch |err| {
                std.log.err("Tenstorrent card: {t}", .{err});
                return error.Malformed;
            };
        }
    }
    var taken: [6]bool = @splat(false);
    const acts = if (items.len != 0) items[0].xs.len else 0;
    if (exec.device()) |engine| if (engine.canRun() and engine.isNvidia() and acts >= 2 and acts <= jit.Compute.max_acts) {
        var bf: [6]jit.Compute.Bf16ManyItem = undefined;
        var q8: [6]jit.Compute.Q8ManyItem = undefined;
        var nb: usize = 0;
        var nq: usize = 0;
        var b_sets: [2][jit.Compute.max_acts][]const f32 = undefined;
        var q_sets: [2][jit.Compute.max_acts][]const f32 = undefined;
        var b_held: usize = 0;
        var q_held: usize = 0;
        var qx: [2][jit.Compute.max_acts]QuantX = undefined;
        for (items, 0..) |item, i| {
            const t = item.tensor;
            if (item.xs.len != acts or item.outs.len != acts or t.rank() != 2) continue;
            const cols: usize = @intCast(t.dims[1]);
            const rows: usize = @intCast(t.dims[0]);
            var shaped = true;
            for (0..acts) |v| shaped = shaped and item.xs[v].len == cols and item.outs[v].len == rows;
            if (!shaped) continue;
            if (t.quant == .q8_0) {
                if (cols % 32 != 0 or cols > max_quant_cols or !engine.q8Resident(t.data)) continue;
                var slot: usize = 0;
                while (slot < q_held and !sameSet(q_sets[slot][0..acts], item.xs)) slot += 1;
                if (slot == q_held) {
                    if (q_held == 2) continue;
                    for (0..acts) |v| {
                        q_sets[slot][v] = item.xs[v];
                        qx[slot][v].fill(exec, item.xs[v]);
                    }
                    q_held += 1;
                }
                q8[nq] = .{ .outs = @splat(&.{}), .weight = t.data, .xq = @splat(&.{}), .xd = @splat(&.{}) };
                for (0..acts) |v| {
                    q8[nq].outs[v] = item.outs[v];
                    q8[nq].xq[v] = qx[slot][v].q[0..cols];
                    q8[nq].xd[v] = qx[slot][v].d[0 .. cols / 32];
                }
                nq += 1;
            } else if (t.quant == .bf16) {
                if (cols % 2 != 0 or !engine.bf16Resident(t.data)) continue;
                var slot: usize = 0;
                while (slot < b_held and !sameSet(b_sets[slot][0..acts], item.xs)) slot += 1;
                if (slot == b_held) {
                    if (b_held == 2) continue;
                    for (0..acts) |v| b_sets[slot][v] = item.xs[v];
                    b_held += 1;
                }
                bf[nb] = .{ .outs = @splat(&.{}), .weight = t.data, .xs = @splat(&.{}) };
                for (0..acts) |v| {
                    bf[nb].outs[v] = item.outs[v];
                    bf[nb].xs[v] = item.xs[v];
                }
                nb += 1;
            } else continue;
            taken[i] = true;
        }
        if (nb + nq != 0) engine.mixedManyItems(acts, bf[0..nb], q8[0..nq]) catch return error.ComputeFailed;
    };
    for (items, taken[0..items.len]) |item, done| {
        if (done) continue;
        if (exec.device()) |engine| engine.fallbacks += 1;
        try gemvBatchTensor(exec, item.outs, item.tensor, item.xs, scratch);
    }
}

/// `projectBatchMany` for any number of activations. The cards cut them on their own, and every
/// other path takes as many in one call as `scratch` has room for.
pub fn projectBlocks(exec: *const Context, items: []const BatchProjection, scratch: BatchScratch) Error!void {
    if (items.len == 0 or items.len > 6) return error.Malformed;
    const n = items[0].xs.len;
    const most = scratch.quant.len;
    if (n <= most) return projectBatchMany(exec, items, scratch);
    if (exec.tensix) |card| {
        for (items) |item| {
            if (!card.projectable(item.tensor)) break;
        } else return projectBatchMany(exec, items, scratch);
    }
    var at: usize = 0;
    while (at < n) : (at += most) {
        const m = @min(most, n - at);
        var part: [6]BatchProjection = undefined;
        for (items, part[0..items.len]) |item, *to| {
            if (item.xs.len != n or item.outs.len != n) return error.Malformed;
            to.* = .{ .outs = item.outs[at..][0..m], .tensor = item.tensor, .xs = item.xs[at..][0..m] };
        }
        try projectBatchMany(exec, part[0..items.len], scratch);
    }
}

/// One i-quant row unpacked to int8 values and one scale per block of thirty two, which is
/// exactly what the fused kernels build on their way through a row.
///
/// Unpacking is what an i-quant row costs: the codebook lookups dominate the arithmetic
/// around them. A batched product that called the fused kernel once per activation would
/// repeat that work per token, so the row is decoded once here and then dotted many times.
const DecodedRow = struct {
    vals: []i8,
    scales: []f32,
};

/// The dot of a decoded row against a quantized activation.
///
/// Bit identical to the fused kernels. The integer accumulation is exact, so summing thirty
/// two lanes at once rather than sixteen twice gives the same total, and the float expression
/// keeps the same shape and the same block order as the originals.
fn dotDecoded(decoded: DecodedRow, qx: *const QuantX) f32 {
    var total: f32 = 0.0;
    var block: usize = 0;
    while (block * 32 < qx.cols) : (block += 1) {
        const v: @Vector(32, i8) = decoded.vals[block * 32 ..][0..32].*;
        const x: @Vector(32, i8) = qx.q[block * 32 ..][0..32].*;
        const acc = @reduce(.Add, @as(@Vector(32, i32), v) * @as(@Vector(32, i32), x));
        total += decoded.scales[block] * qx.d[block] * @as(f32, @floatFromInt(acc));
    }
    return total;
}

test "IQ4_XS vector scales match the decoded row for every six-bit scale" {
    const cols = 2048;
    var row: [cols / 256 * 136]u8 = undefined;
    var values: [cols]i8 = undefined;
    var scales: [cols / 32]f32 = undefined;
    const decoded = DecodedRow{ .vals = &values, .scales = &scales };
    var qx: QuantX = .{};
    var x: [cols]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(0x8a4);
    const rand = rng.random();
    for (0..64) |offset| {
        sowBlockScales(&row, 136, rand);
        for (0..cols / 256) |b| {
            const raw = row[b * 136 ..][0..136];
            @memset(raw[2..8], 0);
            for (0..8) |g| {
                const code: u8 = @intCast((offset + 8 * b + g) % 64);
                raw[2 + g / 4] |= (code >> 4) << @intCast(2 * (g % 4));
                raw[4 + g / 2] |= (code & 15) << @intCast(4 * (g % 2));
            }
        }
        for (&x) |*v| v.* = rand.float(f32) * 2 - 1;
        qx.fill(&.{}, &x);
        decodeIQ4_XS(&row, cols, decoded);
        try std.testing.expectEqual(dotDecoded(decoded, &qx), dotIQ4_XSInt(&row, &qx));
    }
}

fn decodeIQ4_XS(row: []const u8, cols: usize, out: DecodedRow) void {
    const block_bytes = 136;
    const nibble: @Vector(16, u8) = @splat(0x0f);
    const shift: @Vector(16, u3) = @splat(4);

    var at: usize = 0;
    var i: usize = 0;
    while (i < cols) : (i += 256) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        const scales_h = std.mem.readInt(u16, row[at + 2 ..][0..2], .little);
        const scales_l = row[at + 4 ..][0..4];
        var qs_at = at + 8;

        for (0..8) |ib| {
            const low = (scales_l[ib / 2] >> @as(u3, @intCast(ib % 2 * 4))) & 0xf;
            const high = (scales_h >> @as(u4, @intCast(ib * 2))) & 3;
            const ls = @as(i32, low) | (@as(i32, high) << 4);

            const qs: @Vector(16, u8) = row[qs_at..][0..16].*;
            const base = i + ib * 32;
            out.vals[base..][0..16].* = lookup16(iq4_table, qs & nibble);
            out.vals[base + 16 ..][0..16].* = lookup16(iq4_table, qs >> shift);
            out.scales[base / 32] = d * @as(f32, @floatFromInt(ls - 32));
            qs_at += 16;
        }
        at += block_bytes;
    }
}

fn decodeIQ3_S(row: []const u8, cols: usize, out: DecodedRow) void {
    const block_bytes = 110;

    var at: usize = 0;
    var i: usize = 0;
    while (i < cols) : (i += 256) {
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        const qs = row[at + 2 ..][0..64];
        const qh = row[at + 66 ..][0..8];
        const signs = row[at + 74 ..][0..32];
        const scales = row[at + 106 ..][0..4];

        for (0..8) |group| {
            const nibble = if (group % 2 == 0) scales[group / 2] & 0xf else scales[group / 2] >> 4;
            const qh_byte = qh[group];
            const base = i + group * 32;

            inline for (0..2) |half| {
                var entries: @Vector(4, u32) = undefined;
                inline for (0..4) |k| {
                    const j = half * 4 + k;
                    const index = @as(u16, qs[group * 8 + j]) |
                        (@as(u16, (qh_byte >> @as(u3, @intCast(j))) & 1) << 8);
                    entries[k] = std.mem.nativeToLittle(u32, quant.iq_grid.iq3s_grid[index]);
                }
                out.vals[base + half * 16 ..][0..16].* =
                    signedQuadInt(entries, signs[group * 4 + half * 2 ..][0..2]);
            }
            out.scales[base / 32] = d * (1.0 + 2.0 * @as(f32, @floatFromInt(nibble)));
        }
        at += block_bytes;
    }
}

test "Q6_K fused dot keeps the original reduction order across partial and full tiles" {
    var prng = std.Random.DefaultPrng.init(606);
    const random = prng.random();
    var data: [9 * 210]u8 = undefined;
    var x: [9 * 256]f32 = undefined;
    var unpacked: [tile]f32 = undefined;
    for (0..8) |_| {
        random.bytes(&data);
        for (0..9) |b| {
            const d: f16 = @floatCast(random.float(f32) - 0.5);
            std.mem.writeInt(u16, data[b * 210 + 208 ..][0..2], @bitCast(d), .little);
        }
        for (&x) |*value| value.* = random.float(f32) - 0.5;
        for (1..10) |blocks| {
            const cols = blocks * 256;
            var expected: f32 = 0;
            var i: usize = 0;
            while (i < cols) : (i += tile) {
                const len = @min(tile, cols - i);
                try quant.dequantize(.q6_k, data[i / 256 * 210 ..][0 .. len / 256 * 210], unpacked[0..len]);
                expected += dot(unpacked[0..len], x[i..][0..len]);
            }
            try std.testing.expectEqual(expected, try rowDot(.q6_k, data[0 .. blocks * 210], x[0..cols], quant.layout(.q6_k)));
        }
    }
}

test "Anvil host JIT matches F32, Q6, Q8, raw and packed IQ3 and IQ4 on consecutive blocks" {
    var kernels = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var rng = std.Random.DefaultPrng.init(65865);
    var raw: [4 * 16 * 110]u8 = undefined;
    var encoded: [4 * 16 * 134]u8 = undefined;
    var iq4: [16 * 136]u8 = undefined;
    var x: [4096]f32 = undefined;
    var q: QuantX = .{};
    for (1..17) |blocks| {
        sowBlockScales(&raw, 110, rng.random());
        sowBlockScales(&iq4, 136, rng.random());
        for (&x) |*v| v.* = rng.random().float(f32) * 2 - 1;
        var q6: [210 * 4]u8 = undefined;
        rng.random().bytes(&q6);
        for (0..4) |i| std.mem.writeInt(u16, q6[i * 210 + 208 ..][0..2], @bitCast(@as(f16, @floatCast(rng.random().float(f32) * 0.01))), .little);
        const count = 1 + blocks % 4;
        try std.testing.expectEqual(dotQ6(&q6, x[0 .. count * 256]), kernels.q6.call(&q6, &x, count));
        const q6_pair = @import("host_dot.zig").q6Pair(&kernels.q6_pair, &q6, &x, count, x[1024..].ptr);
        try std.testing.expectEqual(dotQ6(&q6, x[0 .. count * 256]), q6_pair.a);
        try std.testing.expectEqual(dotQ6(&q6, x[1024..][0 .. count * 256]), q6_pair.b);
        try std.testing.expectEqual(dot(x[0 .. blocks * 64], x[512..][0 .. blocks * 64]), kernels.router.call(@ptrCast(&x), x[512..].ptr, @intCast(blocks * 256)));
        q.fill(&.{}, x[0 .. blocks * 256]);
        try std.testing.expectEqual(dotIQ3_SInt(&raw, &q), kernels.raw_iq3.call(&raw, &q.q, &q.d, @intCast(blocks), jit.iq3sSignedGrid()));
        var q8: [128 * 34]u8 = undefined;
        sowBlockScales(&q8, 34, rng.random());
        try std.testing.expectEqual(dotQ8_0Int(&q8, &q), hostQ8(&kernels, &q8, &q));
        q.fillOffsets();
        packIQ3(encoded[0 .. blocks * 4 * 134], raw[0 .. blocks * 4 * 110], q.cols);
        var result: [4]f32 = undefined;
        kernels.iq3.call(&encoded, &q.q, &q.d, &q.offsets, blocks, &result);
        try std.testing.expectEqual(dotPackedIQ3(&encoded, &q), @as(Floats, result));
        for (result, 0..) |value, lane| {
            try std.testing.expectEqual(dotIQ3_SInt(raw[lane * blocks * 110 ..][0 .. blocks * 110], &q), value);
        }
        var second: QuantX = .{};
        var pair: [2][4]f32 = undefined;
        for (&x) |*v| v.* = rng.random().float(f32) * 2 - 1;
        second.fill(&.{}, x[0 .. blocks * 256]);
        second.fillOffsets();
        kernels.iq3_pair.call(&encoded, &q.q, &q.d, &q.offsets, blocks, &pair[0], &.{ .q = &second.q, .d = &second.d, .offsets = &second.offsets, .out = &pair[1] });
        try std.testing.expectEqualSlices(f32, &result, &pair[0]);
        try std.testing.expectEqual(dotPackedIQ3(&encoded, &second), @as(Floats, pair[1]));
        const down = kernels.downPair(&iq4, &q.q, &q.d, blocks, &second.q, &second.d);
        try std.testing.expectEqual(kernels.down(&iq4, &q.q, &q.d, blocks), down.a);
        try std.testing.expectEqual(kernels.down(&iq4, &second.q, &second.d, blocks), down.b);
        try std.testing.expectEqual(dotIQ4_XSInt(&iq4, &q), kernels.down(&iq4, &q.q, &q.d, blocks));
    }
}

test "Anvil host JIT preserves multi-tile projections with model dimensions" {
    var kernels = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var rng = std.Random.DefaultPrng.init(8059);
    var x: [4096]f32 = undefined;
    var data: [4096]f32 = undefined;
    var result: [1]f32 = undefined;
    for (&x, &data) |*v, *w| {
        v.* = rng.random().float(f32) * 2 - 1;
        w.* = rng.random().float(f32) * 2 - 1;
    }
    for ([_]QuantType{ .f32, .q3_k, .q4_k, .q6_k }) |kind| {
        const cols: usize = if (kind == .f32 or kind == .q3_k) 4096 else 2048;
        const size = try quant.rowBytes(kind, cols);
        const row = std.mem.sliceAsBytes(&data)[0..size];
        if (kind != .f32) rng.random().bytes(row);
        if (kind == .q3_k) {
            for (0..cols / 256) |i| std.mem.writeInt(u16, row[i * 110 + 108 ..][0..2], @bitCast(@as(f16, 0.00031)), .little);
        }
        if (kind == .q4_k) {
            for (0..cols / 256) |i| {
                std.mem.writeInt(u16, row[i * 144 ..][0..2], @bitCast(@as(f16, 0.0013)), .little);
                std.mem.writeInt(u16, row[i * 144 + 2 ..][0..2], @bitCast(@as(f16, 0.0021)), .little);
            }
        }
        if (kind == .q6_k) {
            for (0..cols / 256) |i| std.mem.writeInt(u16, row[i * 210 + 208 ..][0..2], @bitCast(@as(f16, 0.00031)), .little);
        }
        var chunk = Chunk{ .host = &kernels, .out = &result, .weight = row, .quant_type = kind, .rows = 1, .cols = cols, .row_bytes = size, .x = x[0..cols], .qx = null, .layout = quant.layout(kind), .failed = .init(false) };
        Chunk.rowRange(&chunk, 0, 1, 0);
        try std.testing.expectEqual(try rowDot(kind, row, chunk.x, chunk.layout), result[0]);
        if (kind == .q3_k or kind == .q4_k) {
            for (1..5) |blocks| {
                chunk.cols = blocks * 256;
                chunk.x = x[0..chunk.cols];
                Chunk.rowRange(&chunk, 0, 1, 0);
                try std.testing.expectEqual(try rowDot(kind, row, chunk.x, chunk.layout), result[0]);
            }
        }
    }
}

test "NVIDIA: routed Q6_K split preserves expert order, activation planes and CPU tails" {
    try @import("card_test.zig").need();
    const a = std.testing.allocator;
    var engine = try jit.Compute.initNamed(a, "nvidia", 0);
    defer engine.deinit();
    const exec: Context = .{ .compute = &engine };
    engine.expert_rows = 1024;
    const size = 4096 * 8 * 210;
    const bytes = try a.alloc(u8, 3 * size);
    defer a.free(bytes);
    var rng = std.Random.DefaultPrng.init(493);
    rng.random().bytes(bytes);
    for (0..bytes.len / 210) |b| std.mem.writeInt(u16, bytes[b * 210 + 208 ..][0..2], @bitCast(@as(f16, 0.0009765625)), .little);
    const weights = Tensor{ .name = "down", .quant = .q6_k, .dims = &.{ 3, 4096, 2048 }, .data = bytes };
    var inputs: [4096]f32 = undefined;
    for (&inputs, 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 17)) - 8;
    var out: [8192]f32 = undefined;
    var scratch: [2048]f32 = undefined;
    var matrices: [2]Tensor = undefined;
    var choices: [2]@import("ops.zig").Choice = undefined;
    try std.testing.expectError(error.InvalidArgument, engine.expertDown(&scratch, bytes, &choices, &inputs));
    try engine.prepareExpertDown(bytes);
    try engine.prepareExpertDown(bytes);
    try std.testing.expectEqual(1, engine.expert_layers.count());
    // No expert has been selected yet. Overwriting expert one's prefix
    // after staging must not affect its first device projection.
    const original = try a.dupe(u8, bytes[size..][0 .. 1024 * 1680]);
    defer a.free(original);
    @memset(bytes[size..][0..original.len], 0);
    for ([_][2]u32{ .{ 2, 0 }, .{ 0, 2 }, .{ 1, 0 } }) |ids| {
        for (ids, 0..) |id, i| {
            choices[i] = .{ .id = id, .weight = 0.5 };
            matrices[i] = .{ .name = "expert", .quant = .q6_k, .dims = &.{ 4096, 2048 }, .data = bytes[id * size ..][0..size] };
        }
        try std.testing.expect(try splitDown(&exec, &out, weights, &matrices, &choices, &inputs, &scratch));
        for (matrices, 0..) |m, i| for ([_]usize{ 0, 1, 127, 511, 1023, 1024, 2047, 4095 }) |row| {
            const source = if (ids[i] == 1 and row < 1024) original else m.data;
            const raw = source[row * 1680 ..][0..1680];
            var decoded: [2048]f32 = undefined;
            try quant.dequantize(.q6_k, raw, &decoded);
            var expected: f32 = 0;
            for (decoded, inputs[i * 2048 ..][0..2048]) |w, x| expected += w * x;
            try std.testing.expectApproxEqAbs(expected, out[i * 4096 + row], 0.001);
        };
    }
}

pub fn pairedExpertsAvailable(exec: *const Context, kind: QuantType) bool {
    const engine = exec.device() orelse return false;
    if (engine.host == null or exec.workers() <= 1) return false;
    return switch (kind) {
        .iq4_xs => true,
        .q6_k => engine.expert_rows == 0 or !deviceProjections(exec),
        else => false,
    };
}

pub const ExpertGates = union(enum) {
    iq3: []const u8,
    iq4: struct { gate: []const u8, up: []const u8 },
};

/// Interleave four IQ4_XS rows without changing their total byte count.
/// Each 16-byte payload vector holds one word from each of four rows.
pub fn packIQ4Four(dst: []u8, src: []const u8, blocks: usize) void {
    const stride = blocks * 136;
    std.debug.assert(blocks != 0 and dst.len == src.len and src.len % (4 * stride) == 0);
    for (0..src.len / (4 * stride)) |quartet| {
        const start = quartet * 4 * stride;
        for (0..blocks) |b| {
            const group = dst[start + b * 544 ..][0..544];
            inline for (0..4) |lane| {
                const row = src[start + lane * stride + b * 136 ..][0..136];
                @memcpy(group[lane * 2 ..][0..2], row[0..2]);
                @memcpy(group[8 + lane * 2 ..][0..2], row[2..4]);
                @memcpy(group[16 + lane * 4 ..][0..4], row[4..8]);
                inline for (0..32) |k| @memcpy(group[32 + k * 16 + lane * 4 ..][0..4], row[8 + k * 4 ..][0..4]);
            }
        }
    }
}

/// Accumulate one expert into one or both positions. The worker range can
/// start on any row. Only write the lanes owned by this worker.
fn downIQ4Rows(host: *const HostKernels, base: [*]const u8, grouped: ?[*]const u8, blocks: usize, first: usize, last: usize, a: *const QuantX, out: []f32, weight: f32, second: ?struct { q: *const QuantX, out: []f32, weight: f32 }) void {
    const stride = blocks * 136;
    const grid = &@import("host_dot.zig").iq4_grid;
    if (first == last) return;
    var r = first;
    if (grouped) |rows| {
        r -= r % 4;
        while (r < last) : (r += 4) {
            var values: [8]f32 = undefined;
            if (second) |b| {
                host.iq4_four_pair.call(rows + r * stride, &a.q, &a.d, grid, blocks, &values, &b.q.q, &b.q.d);
                for (@max(first, r)..@min(last, r + 4)) |i| b.out[i] += b.weight * values[4 + i - r];
            } else {
                host.iq4_four.call(rows + r * stride, &a.q, &a.d, grid, blocks, &values, &a.q, &a.d);
            }
            for (@max(first, r)..@min(last, r + 4)) |i| out[i] += weight * values[i - r];
        }
        return;
    }
    while (r < last) : (r += 1) {
        const row = base + r * stride;
        if (second) |b| {
            const pair = host.downPair(row, &a.q, &a.d, blocks, &b.q.q, &b.q.d);
            out[r] += weight * pair.a;
            b.out[r] += b.weight * pair.b;
        } else out[r] += weight * host.down(row, &a.q, &a.d, blocks);
    }
}

test "IQ4 four-row JIT preserves single and paired weighted sums and tails" {
    var host = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer host.deinit();
    var rng = std.Random.DefaultPrng.init(451);
    var raw: [12 * 16 * 136]u8 = undefined;
    var grouped: [raw.len]u8 = undefined;
    var x: [4096]f32 = undefined;
    var q: [2]QuantX = .{ .{}, .{} };
    for (1..17) |blocks| {
        sowBlockScales(&raw, 136, rng.random());
        const bytes = 12 * blocks * 136;
        packIQ4Four(grouped[0..bytes], raw[0..bytes], blocks);
        for (&q) |*v| {
            for (&x) |*e| e.* = rng.random().float(f32) * 2 - 1;
            v.fill(&.{}, x[0 .. blocks * 256]);
        }
        for (0..5) |first| {
            for (first..12) |last| {
                var single: [11]f32 = @splat(1.25);
                var pair = [2][11]f32{ single, single };
                var want = pair;
                for (first..last) |r| {
                    const row = raw[r * blocks * 136 ..][0 .. blocks * 136];
                    want[0][r] += 0.375 * dotIQ4_XSInt(row, &q[0]);
                    want[1][r] += 0.625 * dotIQ4_XSInt(row, &q[1]);
                }
                downIQ4Rows(&host, &raw, &grouped, blocks, first, last, &q[0], &single, 0.375, null);
                downIQ4Rows(&host, &raw, &grouped, blocks, first, last, &q[0], &pair[0], 0.375, .{ .q = &q[1], .out = &pair[1], .weight = 0.625 });
                try std.testing.expectEqualSlices(f32, &want[0], &single);
                for (0..2) |t| try std.testing.expectEqualSlices(f32, &want[t], &pair[t]);
            }
        }
    }
}

/// Merge two sorted routes. Each position keeps its own activation,
/// expert probability and accumulation order, even on a shared route.
pub fn pairedExperts(exec: *const Context, options: Options, outputs: [2][]f32, gates: ExpertGates, down: Tensor, grouped_down: ?[]const u8, xs: [2][]const f32, routes: [2][]const @import("ops.zig").Choice, limit: ?f32, alpha: f32, group_count: usize, task: ?pool_mod.CallerTask, scratch: []f32) Error!void {
    const host = hostKernels(exec) orelse return error.ComputeFailed;
    if (down.rank() != 3 or (down.quant != .iq4_xs and down.quant != .q6_k)) return error.Malformed;
    const hidden = down.dims[1];
    const ffn = down.dims[2];
    if (hidden == 0 or hidden > max_quant_cols or hidden % 256 != 0 or ffn == 0 or ffn > max_quant_cols or ffn % 256 != 0) return error.Malformed;
    const stride = hidden / 256 * @as(usize, if (gates == .iq3) 134 else 136);
    const span = stride * ffn;
    switch (gates) {
        .iq3 => |data| if (data.len % (2 * span) != 0 or data.len / (2 * span) != down.dims[0]) return error.Malformed,
        .iq4 => |w| if (w.gate.len != w.up.len or w.gate.len % span != 0 or w.gate.len / span != down.dims[0]) return error.Malformed,
    }
    const down_span = ffn / 256 * @as(usize, if (down.quant == .q6_k) 210 else 136) * hidden;
    if (grouped_down) |data| {
        if (down.quant == .iq4_xs) {
            if (hidden % 4 != 0 or data.len != down.data.len) return error.Malformed;
        } else if (data.len % 320 != 0 or data.len / 320 != down.data.len / 210) return error.Malformed;
    }
    if (down.data.len % down_span != 0 or down.data.len / down_span != down.dims[0]) return error.Malformed;
    const floats = if (down.quant == .q6_k and !options.q6_integer) (routes[0].len + routes[1].len) * ffn else 0;
    if (scratch.len < floats) return error.Malformed;
    for (0..2) |t| if (xs[t].len != hidden or outputs[t].len != hidden or routes[t].len == 0 or routes[t].len > 8) return error.Malformed;
    const Entry = struct {
        id: usize,
        slot: [2]?usize = .{ null, null },
    };
    const Work = struct {
        host: *const HostKernels,
        entries: [16]Entry = undefined,
        n: usize = 0,
        inputs: [2]QuantX = undefined,
        activations: [2][8]QuantX = undefined,
        gates: ExpertGates,
        full: []f32,
        down: []const u8,
        grouped_down: ?[]const u8,
        outputs: [2][]f32,
        routes: [2][]const @import("ops.zig").Choice,
        ffn: usize,
        stride: usize,
        limit: ?f32,
        alpha: f32,
        groups: usize,

        fn project(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ops = @import("ops.zig");
            const blocks = self.ffn / 32;
            const groups = self.groups;
            for (first..last) |index| {
                const assigned = expertTile(index, blocks, self.n, groups);
                const e = self.entries[assigned.expert];
                const b = assigned.block;
                const start = (e.id * self.ffn + b * 32) * self.stride;
                var g: [2][32]f32 = undefined;
                var u: [2][32]f32 = undefined;
                const t: usize = if (e.slot[0] != null) 0 else 1;
                const q = &self.inputs[t];
                const other = &self.inputs[1];
                const both = e.slot[0] != null and e.slot[1] != null;
                switch (self.gates) {
                    .iq4 => |w| {
                        for (0..32) |k| {
                            inline for (.{ &g, &u }, .{ w.gate, w.up }) |dest, matrix| {
                                const row = matrix.ptr + start + k * self.stride;
                                if (both) {
                                    const pair = self.host.downPair(row, &q.q, &q.d, q.cols / 256, &other.q, &other.d);
                                    dest[0][k] = pair.a;
                                    dest[1][k] = pair.b;
                                } else dest[t][k] = self.host.down(row, &q.q, &q.d, q.cols / 256);
                            }
                        }
                    },
                    .iq3 => |gate_up| for (0..8) |k| {
                        const at = start + k * 4 * self.stride;
                        inline for (.{ &g, &u }, 0..) |dest, m| {
                            const w = gate_up.ptr + at + m * (gate_up.len / 2);
                            const out = dest[t][k * 4 ..].ptr;
                            if (both) {
                                self.host.iq3_pair.call(w, &q.q, &q.d, &q.offsets, q.cols / 256, out, &.{ .q = &other.q, .d = &other.d, .offsets = &other.offsets, .out = dest[1][k * 4 ..].ptr });
                            } else self.host.iq3.call(w, &q.q, &q.d, &q.offsets, q.cols / 256, out);
                        }
                    },
                }
                for (e.slot, 0..) |slot, p| {
                    const i = slot orelse continue;
                    var act: [32]f32 = undefined;
                    if (self.limit) |clamp| ops.swigluClamp(&act, &g[p], &u[p], self.alpha, clamp) else ops.swiglu(&act, &g[p], &u[p]);
                    if (self.full.len != 0) {
                        @memcpy(self.activation(p, i)[b * 32 ..][0..32], &act);
                    } else self.activations[p][i].fillBlock(b, &act);
                }
            }
        }

        fn activation(self: *@This(), p: usize, i: usize) []f32 {
            return self.full[(p * self.routes[0].len + i) * self.ffn ..][0..self.ffn];
        }

        fn reduceQ6(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.grouped_down) |data| return self.reduceF32(first, last, data, 320);
            self.reduceF32(first, last, self.down, 210);
        }

        fn reduceF32(self: *@This(), first: usize, last: usize, data: []const u8, comptime block_bytes: usize) void {
            const single = if (block_bytes == 320) &self.host.expanded else &self.host.q6;
            const paired = if (block_bytes == 320) &self.host.expanded_pair else &self.host.q6_pair;
            const row_bytes = self.ffn / 256 * block_bytes;
            for (self.outputs) |out| @memset(out[first..last], 0);
            for (self.entries[0..self.n]) |e| {
                const base = data.ptr + e.id * self.outputs[0].len * row_bytes;
                if (e.slot[0] != null and e.slot[1] != null) {
                    const a = e.slot[0].?;
                    const b = e.slot[1].?;
                    const x = self.activation(0, a);
                    const y = self.activation(1, b);
                    for (first..last) |r| {
                        var sums: [2]f32 = @splat(0);
                        var off: usize = 0;
                        while (off < self.ffn) : (off += tile) {
                            const pair = @import("host_dot.zig").q6Pair(paired, base + r * row_bytes + off / 256 * block_bytes, x.ptr + off, @min(tile, self.ffn - off) / 256, y.ptr + off);
                            sums[0] += pair.a;
                            sums[1] += pair.b;
                        }
                        self.outputs[0][r] += self.routes[0][a].weight * sums[0];
                        self.outputs[1][r] += self.routes[1][b].weight * sums[1];
                    }
                    continue;
                }
                for (e.slot, 0..) |slot, p| {
                    const i = slot orelse continue;
                    const x = self.activation(p, i);
                    const weight = self.routes[p][i].weight;
                    for (first..last) |r| {
                        var sum: f32 = 0;
                        var off: usize = 0;
                        while (off < self.ffn) : (off += tile) {
                            sum += single.call(base + r * row_bytes + off / 256 * block_bytes, x.ptr + off, @min(tile, self.ffn - off) / 256);
                        }
                        self.outputs[p][r] += weight * sum;
                    }
                }
            }
        }

        fn reduceGrouped(comptime rows: usize) pool_mod.Func {
            return struct {
                fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
                    reduce(ctx, first * rows, last * rows, slot);
                }
            }.run;
        }

        fn reduceQ6Int(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const row_bytes = self.ffn / 256 * 210;
            const blocks: i32 = @intCast(self.ffn / 256);
            for (self.outputs) |out| @memset(out[first..last], 0);
            for (self.entries[0..self.n]) |e| {
                const base = self.down.ptr + e.id * self.outputs[0].len * row_bytes;
                if (e.slot[0] != null and e.slot[1] != null) {
                    const a = e.slot[0].?;
                    const b = e.slot[1].?;
                    const qa = &self.activations[0][a];
                    const qb = &self.activations[1][b];
                    for (first..last) |r| {
                        var pair: [2]f32 = undefined;
                        self.host.q6_int_pair.call(base + r * row_bytes, &qa.q, &qa.d, blocks, &qb.q, &qb.d, &pair);
                        self.outputs[0][r] += self.routes[0][a].weight * pair[0];
                        self.outputs[1][r] += self.routes[1][b].weight * pair[1];
                    }
                    continue;
                }
                for (e.slot, 0..) |slot, p| {
                    const i = slot orelse continue;
                    const q = &self.activations[p][i];
                    const weight = self.routes[p][i].weight;
                    for (first..last) |r| {
                        self.outputs[p][r] += weight * self.host.q6_int.call(base + r * row_bytes, &q.q, &q.d, blocks);
                    }
                }
            }
        }

        fn reduce(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const row_bytes = self.ffn / 256 * 136;
            for (self.outputs) |out| @memset(out[first..last], 0);
            for (self.entries[0..self.n]) |e| {
                const base = self.down.ptr + e.id * self.outputs[0].len * row_bytes;
                const grouped = if (self.grouped_down) |data| data.ptr + e.id * self.outputs[0].len * row_bytes else null;
                if (e.slot[0] != null and e.slot[1] != null) {
                    const a = e.slot[0].?;
                    const b = e.slot[1].?;
                    const qa = &self.activations[0][a];
                    const qb = &self.activations[1][b];
                    downIQ4Rows(self.host, base, grouped, self.ffn / 256, first, last, qa, self.outputs[0], self.routes[0][a].weight, .{ .q = qb, .out = self.outputs[1], .weight = self.routes[1][b].weight });
                    continue;
                }
                const t: usize = if (e.slot[0] != null) 0 else 1;
                const i = e.slot[t].?;
                const q = &self.activations[t][i];
                const weight = self.routes[t][i].weight;
                downIQ4Rows(self.host, base, grouped, self.ffn / 256, first, last, q, self.outputs[t], weight, null);
            }
        }
    };
    var work = Work{ .host = host, .gates = gates, .full = scratch[0..floats], .down = down.data, .grouped_down = grouped_down, .outputs = outputs, .routes = routes, .ffn = ffn, .stride = stride, .limit = limit, .alpha = alpha, .groups = validGroups(ffn, group_count) };
    for (xs, 0..) |x, t| {
        work.inputs[t].fill(exec, x);
        if (gates == .iq3) work.inputs[t].fillOffsets();
    }
    var next: [2]usize = @splat(0);
    while (next[0] < routes[0].len or next[1] < routes[1].len) {
        var id: usize = down.dims[0];
        for (routes, next) |route, i| if (i < route.len) {
            id = @min(id, route[i].id);
        };
        if (id >= down.dims[0]) return error.Malformed;
        var e = Entry{ .id = id };
        for (routes, 0..) |route, t| {
            const i = next[t];
            if (i < route.len and route[i].id == id) {
                e.slot[t] = i;
                next[t] += 1;
            }
        }
        work.entries[work.n] = e;
        work.n += 1;
    }
    const k = if (routes[0].len == routes[1].len) routes[0].len else 0;
    if (exec.device()) |engine| {
        if (engine.route_stats) |*stats| stats.record(routes[0].len + routes[1].len, work.n, span * 2, down_span, true);
    }
    // At 64 rows per worker, stream each expert once per worker. Otherwise
    // keep whole quartets available for stealing, including uneven splits.
    const grouped_iq4 = down.quant == .iq4_xs and grouped_down != null;
    const long_span = grouped_iq4 and hidden / 64 == exec.workers();
    const units = if (long_span) hidden / 64 else if (grouped_iq4) hidden / 4 else hidden;
    const reduce: pool_mod.Func = if (long_span)
        Work.reduceGrouped(64)
    else if (grouped_iq4)
        Work.reduceGrouped(4)
    else if (down.quant == .iq4_xs)
        Work.reduce
    else if (options.q6_integer)
        Work.reduceQ6Int
    else
        Work.reduceQ6;
    // An expert selected by both tokens processes two activations. Smaller
    // IQ3 chunks let idle workers help with these more expensive routes.
    runExpertStages(exec, &work, work.n * (ffn / 32), units, Work.project, reduce, task, k, work.n, if (gates == .iq3) 16 else 4);
}

/// Keep both CPU stages in dependency order. Only the independent shared
/// expert moves. Measure the entire concurrent interval, including waits.
fn runExpertStages(exec: *const Context, work: *anyopaque, tiles: usize, rows: usize, project: pool_mod.Func, reduce: pool_mod.Func, task: ?pool_mod.CallerTask, k: usize, distinct: ?usize, gate_chunks: usize) void {
    const profile = @import("profile.zig");
    const cost: ?*jit.MoeSchedule.Cost = blk: {
        if (task == null or k == 0) break :blk null;
        const engine = exec.device() orelse break :blk null;
        const plan = if (engine.moe_schedule) |*p| p else break :blk null;
        if (distinct) |n| break :blk &plan.pairs[k - 1][n - k];
        break :blk &plan.singles[k - 1];
    };
    const down = if (cost) |c| c.choose() else false;
    const started = if (cost != null) profile.now() else 0;
    const at = exec.mark();
    // The caller finishes the shared expert before joining the routed
    // workers. Its remaining work and wait are the exposed tail of this stage.
    const Timed = struct {
        exec: *const Context,
        task: pool_mod.CallerTask,
        finished: u64 = 0,

        fn run(ctx: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const before = self.exec.mark();
            self.task.run(self.task.ctx);
            self.exec.add(.expert_shared, before);
            self.finished = self.exec.mark();
        }
    };
    var timed: Timed = undefined;
    const measure = at != 0 and task != null;
    const caller: ?pool_mod.CallerTask = if (measure) blk: {
        timed = .{ .exec = exec, .task = task.? };
        break :blk .{ .ctx = &timed, .run = Timed.run };
    } else task;
    exec.runChunked(tiles, exec.workers(), gate_chunks, work, project, if (down) null else caller);
    if (measure and !down) exec.add(.expert_tail, timed.finished);
    exec.add(.expert_gate_up, at);
    const start = exec.mark();
    exec.runAlongside(rows, exec.workers(), work, reduce, if (down) caller else null);
    if (measure and down) exec.add(.expert_tail, timed.finished);
    exec.add(.expert_down, start);
    if (cost) |c| c.observe(down, profile.now() - started);
}

test "paired router matches separate JIT dispatches across tiles and uneven worker ranges" {
    const a = std.testing.allocator;
    var engine = try jit.Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const pool = try pool_mod.Pool.init(a, 3);
    defer pool.deinit(a);
    const exec: Context = .{ .compute = &engine, .pool = pool, .ways = pool.slots() };

    const rows = 17;
    const cols = 2 * tile + 16;
    const weights = try a.alloc(f32, rows * cols);
    defer a.free(weights);
    var rng = std.Random.DefaultPrng.init(1192);
    for (weights) |*v| v.* = rng.random().float(f32) - 0.5;
    const router = Tensor{ .name = "router", .dims = &.{ rows, cols }, .quant = .f32, .data = std.mem.sliceAsBytes(weights) };
    var inputs: [2][cols]f32 = undefined;
    var expected: [2][rows]f32 = undefined;
    var actual: [2][rows]f32 = undefined;
    const scratch = try a.alloc(f32, scratchLen(&exec, cols));
    defer a.free(scratch);
    for (&inputs, &expected) |*x, *out| {
        for (x) |*v| v.* = rng.random().float(f32) - 0.5;
        try gemvTensor(&exec, out, router, x, scratch);
    }
    try routerPair(&exec, .{ &actual[0], &actual[1] }, router, .{ &inputs[0], &inputs[1] }, scratch);
    for (expected, actual) |e, v| try std.testing.expectEqualSlices(f32, &e, &v);
}

test "Anvil Q8 activation JIT matches Zig across zero blocks, signed ties and random scales" {
    var kernels = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var x: [max_quant_cols]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(2556);
    for (&x) |*v| v.* = rng.random().float(f32) * 20 - 10;
    @memset(x[0..32], 0);
    x[32..40].* = .{ 127, -127, 0.5, -0.5, 1.5, -1.5, 126.5, -126.5 };
    x[40..44].* = .{ 0x1.fffffep-2, -0x1.fffffep-2, 0x1.000002p-1, -0x1.000002p-1 };
    var expected: QuantX = .{};
    var actual: QuantX = .{};
    for (0..x.len / 32) |i| expected.fillBlock(i, x[i * 32 ..][0..32]);
    for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 127, 128, x.len / 32 }) |blocks| {
        @memset(&actual.q, -128);
        @memset(&actual.d, -1);
        kernels.quantize.call(&x, &actual.q, &actual.d, blocks);
        try std.testing.expectEqualSlices(i8, expected.q[0 .. blocks * 32], actual.q[0 .. blocks * 32]);
        try std.testing.expectEqualSlices(f32, expected.d[0..blocks], actual.d[0..blocks]);
        if (blocks < x.len / 32) {
            try std.testing.expectEqual(-128, actual.q[blocks * 32]);
            try std.testing.expectEqual(-1, actual.d[blocks]);
        }
    }
}

/// Score independent groups of positions across all heads. Each worker
/// transposes its own cache tile once. The original row layout remains
/// available for the value pass, partial tiles and speculative rollback.
pub fn attentionScoreTiles(exec: *const Context, scores: []f32, stride: usize, queries: []const f32, cache: []const f32, attend: []const bool, scale: f32, first: usize, last: usize) void {
    scoreTiles(exec, 1, .{scores}, .{stride}, .{queries}, cache, attend, scale, first, last);
}

pub fn scoreTiles(exec: *const Context, comptime count: usize, outputs: [count][]f32, strides: [count]usize, inputs: [count][]const f32, cache: []const f32, attend: []const bool, scale: f32, first: usize, last: usize) void {
    const host = hostKernels(exec).?;
    const cols = 512;
    var tile_data: [16 * cols]f32 = undefined;
    for (first..last) |block| {
        const t = block * 16;
        const mask = attend[t..][0..@min(16, attend.len - t)];
        const src = cache[t * cols ..];
        const any = std.mem.findScalar(bool, mask, true) != null;
        if (mask.len == 16 and any) {
            for (0..cols) |j| {
                for (0..16) |i| tile_data[j * 16 + i] = src[i * cols + j];
            }
        }
        inline for (outputs, strides, inputs) |scores, stride, queries| {
            for (0..queries.len / cols) |h| {
                const dst = scores[h * stride + t ..][0..mask.len];
                const q = queries[h * cols ..][0..cols];
                if (!any) {
                    @memset(dst, -std.math.inf(f32));
                } else if (mask.len == 16) {
                    host.scores16.call(q, &tile_data, cols, dst.ptr);
                    for (dst, mask) |*v, keep| v.* = if (keep) v.* * scale else -std.math.inf(f32);
                } else attentionScores(exec, dst, q, src, mask, scale);
            }
        }
    }
}

pub fn attentionValueTiles(exec: *const Context, out: []f32, probs: []const f32, stride: usize, cache: []const f32, rows: usize, first: usize, last: usize) void {
    const host = hostKernels(exec).?;
    const groups = out.len / (512 * 4);
    for (first..last) |i| {
        const col = i / groups * 16;
        const head = i % groups * 4;
        host.values4.call(out.ptr + head * 512 + col, cache.ptr + col, probs.ptr + head * stride, rows, stride);
    }
}

pub const max_score_rows = 2048;

pub fn useScoreTiles(exec: *const Context, cols: usize, rows: usize, heads: usize) bool {
    return cols == 512 and rows >= 256 and rows <= max_score_rows and heads % 4 == 0 and exec.workers() > 1 and hostKernels(exec) != null;
}

pub fn attentionScores(exec: *const Context, scores: []f32, query: []const f32, cache: []const f32, attend: []const bool, scale: f32) void {
    const cols = query.len;
    std.debug.assert(attend.len == scores.len and cache.len >= scores.len * cols);
    const kernels = if (cols != 0 and cols % 4 == 0) hostKernels(exec) else null;
    var t: usize = 0;
    while (t < scores.len) {
        if (!attend[t]) {
            scores[t] = -std.math.inf(f32);
            t += 1;
            continue;
        }
        if (kernels) |host| {
            if (scores.len - t >= 4 and attend[t + 1] and attend[t + 2] and attend[t + 3]) {
                host.scores.call(query.ptr, cache.ptr + t * cols, cols, scores.ptr + t);
                for (scores[t..][0..4]) |*v| v.* *= scale;
                t += 4;
                continue;
            }
        }
        var sum: f32 = 0;
        for (query, cache[t * cols ..][0..cols]) |a, b| sum += a * b;
        scores[t] = sum * scale;
        t += 1;
    }
}

/// Sixteen keys side by side, so that one call scores them all. The scores have the bits of
/// `attentionScores`.
pub const KeyTile = struct {
    data: [16 * max_cols]f32 = undefined,
    cols: usize = 0,

    pub const max_cols = 512;

    /// Takes the first `count` rows of `keys`.
    pub fn fill(self: *KeyTile, keys: []const f32, count: usize, cols: usize) void {
        var rows: [16][*]const f32 = undefined;
        for (rows[0..count], 0..) |*row, i| row.* = keys[i * cols ..][0..cols].ptr;
        self.gather(rows[0..count], cols);
    }

    pub fn gather(self: *KeyTile, rows: []const [*]const f32, cols: usize) void {
        std.debug.assert(rows.len <= 16 and cols <= max_cols and cols % 4 == 0);
        self.cols = cols;
        if (rows.len != 16) @memset(self.data[0 .. 16 * cols], 0);
        const Quad = @Vector(4, f32);
        var i: usize = 0;
        while (i + 4 <= rows.len) : (i += 4) {
            var j: usize = 0;
            while (j < cols) : (j += 4) {
                var r: [4]Quad = undefined;
                inline for (&r, 0..) |*v, k| v.* = rows[i + k][j..][0..4].*;
                const low = [2]Quad{ @shuffle(f32, r[0], r[1], [4]i32{ 0, -1, 1, -2 }), @shuffle(f32, r[2], r[3], [4]i32{ 0, -1, 1, -2 }) };
                const high = [2]Quad{ @shuffle(f32, r[0], r[1], [4]i32{ 2, -3, 3, -4 }), @shuffle(f32, r[2], r[3], [4]i32{ 2, -3, 3, -4 }) };
                inline for (.{ low, high }, 0..) |pair, k| {
                    self.data[(j + 2 * k) * 16 + i ..][0..4].* = @shuffle(f32, pair[0], pair[1], [4]i32{ 0, 1, -1, -2 });
                    self.data[(j + 2 * k + 1) * 16 + i ..][0..4].* = @shuffle(f32, pair[0], pair[1], [4]i32{ 2, 3, -3, -4 });
                }
            }
        }
        for (i..rows.len) |k| for (0..cols) |j| {
            self.data[j * 16 + k] = rows[k][j];
        };
    }

    pub fn scores(self: *const KeyTile, exec: *const Context, query: []const f32) @Vector(16, f32) {
        std.debug.assert(query.len == self.cols);
        var out: [16]f32 = undefined;
        if (hostKernels(exec)) |host| {
            host.scores16.call(query.ptr, &self.data, query.len, &out);
            return out;
        }
        var sums: @Vector(16, f32) = @splat(0);
        for (query, 0..) |q, j| sums += @as(@Vector(16, f32), @splat(q)) * @as(@Vector(16, f32), self.data[16 * j ..][0..16].*);
        return sums;
    }
};

/// `attentionScores` of every query for rows that stand anywhere. `out` is `[query][rows]`.
pub fn scoreRows(exec: *const Context, out: []f32, queries: []const f32, rows: []const [*]const f32, cols: usize, scale: f32) void {
    std.debug.assert(out.len == queries.len / cols * rows.len);
    var tile_keys: KeyTile = .{};
    var at: usize = 0;
    while (at < rows.len) : (at += 16) {
        const part = rows[at..@min(rows.len, at + 16)];
        tile_keys.gather(part, cols);
        for (0..queries.len / cols) |h| {
            const got: [16]f32 = tile_keys.scores(exec, queries[h * cols ..][0..cols]);
            for (out[h * rows.len + at ..][0..part.len], got[0..part.len]) |*o, v| o.* = v * scale;
        }
    }
}

/// `attentionValues` of every line of `probs` for rows that stand anywhere. `out` is
/// `[line][cols]`.
pub fn sumRows(exec: *const Context, out: []f32, probs: []const f32, rows: []const [*]const f32, cols: usize) void {
    std.debug.assert(probs.len == out.len / cols * rows.len and cols <= KeyTile.max_cols);
    @memset(out, 0);
    const host = if (cols % 16 == 0) hostKernels(exec) else null;
    var near: [4 * KeyTile.max_cols]f32 = undefined;
    var at: usize = 0;
    while (at < rows.len) : (at += 4) {
        const part = rows[at..@min(rows.len, at + 4)];
        for (part, 0..) |row, i| @memcpy(near[i * cols ..][0..cols], row[0..cols]);
        for (0..out.len / cols) |h| {
            const line = out[h * cols ..][0..cols];
            const weights = probs[h * rows.len + at ..][0..part.len];
            if (part.len == 4) if (host) |k| {
                k.values.call(line.ptr, &near, weights.ptr, cols);
                continue;
            };
            for (weights, 0..) |p, i| {
                for (line, near[i * cols ..][0..cols]) |*acc, v| acc.* += p * v;
            }
        }
    }
}

test "rows that stand anywhere give the scores and the sums of a whole cache" {
    const a = std.testing.allocator;
    var engine = try jit.Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    const heads = 3;
    const most = 37;
    var rng = std.Random.DefaultPrng.init(91);
    var queries: [heads * 512]f32 = undefined;
    var cache: [most * 512]f32 = undefined;
    for (&queries) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&cache) |*v| v.* = rng.random().float(f32) - 0.5;
    const all: [most]bool = @splat(true);
    for ([_]usize{ 32, 128, 512 }) |cols| for ([_]usize{ 1, 15, 16, 18, most }) |count| {
        // The rows stand in reverse order in memory.
        var mirrored: [most * 512]f32 = undefined;
        var rows: [most][*]const f32 = undefined;
        for (rows[0..count], 0..) |*row, i| {
            const to = mirrored[(count - 1 - i) * cols ..][0..cols];
            @memcpy(to, cache[i * cols ..][0..cols]);
            row.* = to.ptr;
        }
        var scores: [heads * most]f32 = undefined;
        scoreRows(&exec, scores[0 .. heads * count], queries[0 .. heads * cols], rows[0..count], cols, 0.3);
        var sums: [heads * 512]f32 = undefined;
        sumRows(&exec, sums[0 .. heads * cols], scores[0 .. heads * count], rows[0..count], cols);
        for (0..heads) |h| {
            var want: [most]f32 = undefined;
            attentionScores(&exec, want[0..count], queries[h * cols ..][0..cols], &cache, all[0..count], 0.3);
            try std.testing.expectEqualSlices(f32, want[0..count], scores[h * count ..][0..count]);
            var line: [512]f32 = undefined;
            attentionValues(&exec, line[0..cols], want[0..count], &cache);
            try std.testing.expectEqualSlices(f32, line[0..cols], sums[h * cols ..][0..cols]);
        }
    };
}

test "interleaved attention scores preserve serial order, masked positions and tails" {
    const a = std.testing.allocator;
    var engine = try jit.Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    var rng = std.Random.DefaultPrng.init(383);
    var query: [512]f32 = undefined;
    var cache: [13 * 512]f32 = undefined;
    for (&query) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&cache) |*v| v.* = rng.random().float(f32) - 0.5;
    var attend: [13]bool = @splat(true);
    attend[1] = false;
    attend[6] = false;
    var scores: [13]f32 = undefined;
    for ([_]usize{ 4, 17, 128, 512 }) |cols| {
        attentionScores(&exec, &scores, query[0..cols], &cache, &attend, 0.31);
        for (scores, attend, 0..) |score, selected, t| {
            var sum: f32 = 0;
            for (query[0..cols], cache[t * cols ..][0..cols]) |x, y| sum += x * y;
            try std.testing.expectEqual(if (selected) sum * 0.31 else -std.math.inf(f32), score);
        }
    }
}

pub fn attentionValues(exec: *const Context, out: []f32, probs: []const f32, cache: []const f32) void {
    const cols = out.len;
    std.debug.assert(cache.len >= probs.len * cols);
    @memset(out, 0);
    const kernels = if (cols != 0 and cols % 16 == 0) hostKernels(exec) else null;
    var t: usize = 0;
    while (t < probs.len) {
        if (probs[t] == 0) {
            t += 1;
            continue;
        }
        if (kernels) |host| {
            if (probs.len - t >= 4 and probs[t + 1] != 0 and probs[t + 2] != 0 and probs[t + 3] != 0) {
                host.values.call(out.ptr, cache.ptr + t * cols, probs.ptr + t, cols);
                t += 4;
                continue;
            }
        }
        for (out, cache[t * cols ..][0..cols]) |*acc, v| acc.* += probs[t] * v;
        t += 1;
    }
}

test "attention values preserve scalar accumulation across sparse and dense groups" {
    var engine = try jit.Compute.initNamed(std.testing.allocator, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    var rng = std.Random.DefaultPrng.init(584);
    var out: [512]f32 = undefined;
    var cache: [13 * 512]f32 = undefined;
    for (&cache) |*v| v.* = rng.random().float(f32) - 0.5;
    var probs: [13]f32 = undefined;
    for (&probs) |*v| v.* = rng.random().float(f32);
    probs[1] = 0;
    probs[6] = 0;
    for ([_]usize{ 16, 17, 128, 512 }) |cols| {
        attentionValues(&exec, out[0..cols], &probs, &cache);
        for (out[0..cols], 0..) |v, i| {
            var sum: f32 = 0;
            for (probs, 0..) |p, t| sum += p * cache[t * cols + i];
            try std.testing.expectEqual(sum, v);
        }
    }
}

test "JIT delta head preserves scalar state and readout with separate and in-place writes" {
    var engine = try jit.Compute.initNamed(std.testing.allocator, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    var rng = std.Random.DefaultPrng.init(937);
    const dim = 128;
    var src: [dim * dim]f32 = undefined;
    var dst: [src.len]f32 = undefined;
    var expected: [src.len]f32 = undefined;
    var xs: [4][dim]f32 = undefined;
    for (&src) |*x| x.* = rng.random().float(f32) - 0.5;
    for (&xs) |*row| for (row) |*x| {
        x.* = rng.random().float(f32) - 0.5;
    };
    var out: [dim]f32 = undefined;
    var read: [dim]f32 = @splat(0);
    const beta: f32 = 0.731;
    for (0..dim) |j| {
        var delta = xs[0][j];
        for (0..dim) |i| {
            const at = i * dim + j;
            expected[at] = src[at] * xs[3][i];
            delta -= expected[at] * xs[1][i];
        }
        delta *= beta;
        for (0..dim) |i| {
            const at = i * dim + j;
            expected[at] += delta * xs[1][i];
            read[j] += expected[at] * xs[2][i];
        }
    }
    for ([_][]f32{ &dst, &src }) |target| {
        try std.testing.expect(deltaHead(&exec, target, &src, &xs[0], &xs[1], &xs[2], &xs[3], &out, beta));
        try std.testing.expectEqualSlices(f32, &expected, target);
        try std.testing.expectEqualSlices(f32, &read, &out);
    }
}

test "JIT score tiles match individual heads through masks, tails and draft replacement" {
    const a = std.testing.allocator;
    var engine = try jit.Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    const cols = 512;
    const count = 51;
    const heads = 3;
    var rng = std.Random.DefaultPrng.init(77);
    var query: [cols * heads]f32 = undefined;
    var cache: [cols * count]f32 = undefined;
    for (&query) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&cache) |*v| v.* = rng.random().float(f32) - 0.5;
    var mask: [count]bool = @splat(true);
    mask[3] = false;
    @memset(mask[16..32], false);
    mask[48] = false;
    var expected: [count]f32 = undefined;
    var actual: [heads * count]f32 = undefined;
    for ([_]usize{ 15, 16, 48, 47, 48, 51 }) |n| {
        for (cache[(n - 1) * cols ..][0..cols]) |*v| v.* = rng.random().float(f32) - 0.5;
        for (0..(n + 15) / 16) |i| attentionScoreTiles(&exec, &actual, count, &query, &cache, mask[0..n], 0.31, i, i + 1);
        for (0..heads) |h| {
            attentionScores(&exec, expected[0..n], query[h * cols ..][0..cols], &cache, mask[0..n], 0.31);
            try std.testing.expectEqualSlices(f32, expected[0..n], actual[h * count ..][0..n]);
        }
    }
}

test "JIT latent readout shares cache rows across heads without reordering sums" {
    const a = std.testing.allocator;
    var engine = try jit.Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    const heads = 8;
    const cols = 512;
    const stride = 67;
    var rng = std.Random.DefaultPrng.init(771);
    var probs: [heads * stride]f32 = undefined;
    var cache: [cols * stride]f32 = undefined;
    var actual: [heads * cols]f32 = undefined;
    var expected: [cols]f32 = undefined;
    for (&probs, 0..) |*v, i| v.* = if (i % 7 == 0) 0 else rng.random().float(f32);
    for (&cache) |*v| v.* = rng.random().float(f32) - 0.5;
    var packed_cache: [cols * stride]f32 = undefined;
    var striped: [heads * cols]f32 = undefined;
    for ([_]usize{ 1, 16, 49, 65 }) |rows| {
        attentionValueTiles(&exec, &actual, &probs, stride, &cache, rows, 0, 19);
        attentionValueTiles(&exec, &actual, &probs, stride, &cache, rows, 19, heads / 4 * 32);
        for (rows..rows + 2) |pitch| {
            for (0..(pitch + 15) / 16) |block| packValueTile(&packed_cache, &cache, pitch, block * 16);
            stripeValues(&exec, &striped, &probs, stride, &packed_cache, pitch, rows, 0, 19);
            stripeValues(&exec, &striped, &probs, stride, &packed_cache, pitch, rows, 19, heads / 4 * 32);
            try std.testing.expectEqualSlices(f32, &actual, &striped);
        }
        for (0..heads) |h| {
            attentionValues(&exec, &expected, probs[h * stride ..][0..rows], &cache);
            try std.testing.expectEqualSlices(f32, &expected, actual[h * cols ..][0..cols]);
        }
    }
}

/// Unpack the signed codes once. Preserve the f32 product of the block
/// and group scales so inference uses the same weights as ordinary Q6_K.
pub fn expandQ6(dst: []u8, src: []const u8) void {
    std.debug.assert(src.len % 210 == 0 and dst.len == src.len / 210 * 320);
    const B = @Vector(16, u8);
    for (0..src.len / 210) |b| {
        const block = src[b * 210 ..][0..210];
        const out = dst[b * 320 ..][0..320];
        const d = quant.float.f16ToF32(std.mem.readInt(u16, block[208..210], .little));
        inline for (0..16) |i| {
            const part = i / 8;
            const group = i / 2 % 4;
            const half = i % 2;
            const high: B = block[128 + part * 32 + half * 16 ..][0..16].*;
            const low: B = block[part * 64 + group % 2 * 32 + half * 16 ..][0..16].*;
            const nibble = if (group < 2) low & @as(B, @splat(15)) else low >> @splat(4);
            const bits = (high >> @splat(group * 2)) & @as(B, @splat(3));
            out[i * 16 ..][0..16].* = (nibble | (bits << @splat(4))) -% @as(B, @splat(32));
            const scale = d * @as(f32, @floatFromInt(@as(i8, @bitCast(block[192 + i]))));
            std.mem.writeInt(u32, out[256 + i * 4 ..][0..4], @bitCast(scale), .little);
        }
    }
}

test "expanded Q6 preserves exact f32 single and paired results" {
    var host = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer host.deinit();
    var rng = std.Random.DefaultPrng.init(455);
    var raw: [4 * 210]u8 = undefined;
    var packed_rows: [4 * 320]u8 = undefined;
    var x: [2048]f32 = undefined;
    for (0..500) |i| {
        rng.random().bytes(&raw);
        for (0..4) |j| std.mem.writeInt(u16, raw[210 * j + 208 ..][0..2], @bitCast(@as(f16, @floatCast(rng.random().float(f32) - 0.5))), .little);
        for (&x) |*e| e.* = rng.random().float(f32) * 2 - 1;
        expandQ6(&packed_rows, &raw);
        const count = i % 4 + 1;
        const a = @import("host_dot.zig").q6Pair(&host.q6_pair, &raw, &x, count, x[1024..].ptr);
        const b = @import("host_dot.zig").q6Pair(&host.expanded_pair, &packed_rows, &x, count, x[1024..].ptr);
        try std.testing.expectEqual(a.a, b.a);
        try std.testing.expectEqual(a.b, b.b);
        try std.testing.expectEqual(a.a, host.expanded.call(&packed_rows, &x, count));
    }
}

test "tiled residual reconstruction and Q8 input match full-width JIT calls" {
    var host = try HostKernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer host.deinit();
    var rng = std.Random.DefaultPrng.init(1842);
    var comb: [16]f32 = undefined;
    var mix: [4]f32 = undefined;
    var sub: [4096]f32 = undefined;
    var actual: [4 * 4096]f32 = undefined;
    inline for (.{ &comb, &mix, &sub, &actual }) |buf| for (buf) |*x| {
        x.* = rng.random().float(f32) * 2 - 1;
    };
    var expected = actual;
    var q: [4 * 4096]i8 = undefined;
    var d: [q.len / 32]f32 = undefined;
    host.residual.call(&expected, &comb, &mix, &sub, 4096);
    host.quantize.call(&expected, &q, &d, d.len);
    var p = Q8Projection{ .host = &host, .weights = &.{}, .out = &.{} };
    for ([_]usize{ 7, 1, 3, 0, 5, 2, 6, 4 }) |part| {
        p.rebuild(&actual, &comb, &mix, &sub, part * 512, 512);
    }
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&expected), std.mem.asBytes(&actual));
    try std.testing.expectEqualSlices(i8, &q, p.input.q[0..q.len]);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&d), std.mem.sliceAsBytes(p.input.d[0..d.len]));
}

/// Both attention positions use the same per-head weights. Quantize only
/// the head's own channels, then stream each Q8 block into both dot products.
pub fn mlaPair(exec: *const Context, comptime cols: usize, matrix: Tensor, xs: [2][]const f32, outs: [2][]f32) Error!void {
    const host = hostKernels(exec) orelse return error.ComputeFailed;
    const rows = outs[0].len;
    if (rows == 0 or rows % 4 != 0 or outs[1].len != rows or xs[0].len != cols or xs[1].len != cols or
        matrix.quant != .q8_0 or matrix.rank() != 2 or matrix.dims[0] != rows or matrix.dims[1] != cols or
        matrix.data.len / (cols / 32 * 34) < rows) return error.Malformed;
    var q: [2][cols]i8 = undefined;
    var d: [2][cols / 32]f32 = undefined;
    for (xs, &q, &d) |x, *values, *scales| host.quantize.call(x.ptr, values, scales, cols / 32);
    const kernel = switch (cols) {
        256 => &host.absorb_pair,
        512 => &host.readout_pair,
        else => @compileError("unsupported MLA projection width"),
    };
    kernel.call(matrix.data.ptr, &q[0], &d[0], outs[0].ptr, rows / 4, &q[1], &d[1], outs[1].ptr);
}

/// Dense verification has two causal prefixes differing by one. Transpose
/// only the visible cache rows, and keep padded lanes private to the worker.
pub fn denseScoreTile(exec: *const Context, outputs: [2][]f32, strides: [2]usize, inputs: [2][]const f32, cache: []const f32, rows: usize, scale: f32, start: usize, first_head: usize, last_head: usize) void {
    const host = hostKernels(exec).?;
    const cols = 512;
    const count = @min(16, rows - start);
    var data: [16 * cols]f32 = undefined;
    if (count != 16) @memset(&data, 0);
    const src = cache[start * cols ..];
    for (0..cols) |j| {
        for (0..count) |i| data[16 * j + i] = src[cols * i + j];
    }
    inline for (outputs, strides, inputs, 0..) |scores, stride, queries, t| {
        const visible = @min(count, rows - start - (1 - t));
        if (visible != 0) for (first_head..last_head) |h| {
            var tmp: [16]f32 = undefined;
            host.scores16.call(queries.ptr + h * cols, &data, cols, &tmp);
            for (scores[h * stride + start ..][0..visible], tmp[0..visible]) |*dst, value| dst.* = value * scale;
        };
    }
}

test "dense score tiles mask the second key for every partial length and uneven head group" {
    var engine = try jit.Compute.initNamed(std.testing.allocator, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const exec: Context = .{ .compute = &engine };
    var rng = std.Random.DefaultPrng.init(7757);
    const heads = 5;
    var queries: [2][heads * 512]f32 = undefined;
    var cache: [32 * 512]f32 = undefined;
    for ([_][]f32{ &queries[0], &queries[1], &cache }) |row| for (row) |*x| {
        x.* = rng.random().float(f32) - 0.5;
    };
    const keep: [32]bool = @splat(true);
    for (17..33) |rows| {
        var a: [heads * 33]f32 = @splat(-42);
        var b: [heads * 34]f32 = @splat(-42);
        for ([_]usize{ 2, 0, 1 }) |group| {
            denseScoreTile(&exec, .{ &a, &b }, .{ 33, 34 }, .{ &queries[0], &queries[1] }, cache[0 .. rows * 512], rows, 0.125, 16, group * heads / 3, (group + 1) * heads / 3);
        }
        for ([_][]const f32{ &a, &b }, [_]usize{ 33, 34 }, 0..) |scores, stride, t| {
            for (0..heads) |h| {
                const end = rows - 1 + t;
                var expected: [34]f32 = @splat(-42);
                attentionScores(&exec, expected[16..end], queries[t][h * 512 ..][0..512], cache[16 * 512 ..], keep[16..end], 0.125);
                try std.testing.expectEqualSlices(f32, expected[0..stride], scores[h * stride ..][0..stride]);
            }
        }
    }
}

pub fn stripeValues(exec: *const Context, out: []f32, probs: []const f32, stride: usize, cache: []const f32, pitch: usize, rows: usize, first: usize, last: usize) void {
    const host = hostKernels(exec).?;
    const groups = out.len / (512 * 4);
    for (first..last) |i| {
        const col = i / groups * 16;
        const head = i % groups * 4;
        host.stripe4.call(out.ptr + head * 512 + col, cache.ptr + col * pitch, probs.ptr + head * stride, rows, stride);
    }
}

/// Store each 16-column stripe in position order for the value kernel.
/// The two prefixes share the pitch of the longer sequence.
pub fn packValueTile(dst: []f32, cache: []const f32, pitch: usize, start: usize) void {
    for (0..32) |stripe| {
        for (start..@min(pitch, start + 16)) |r| {
            @memcpy(dst[(stripe * pitch + r) * 16 ..][0..16], cache[r * 512 + stripe * 16 ..][0..16]);
        }
    }
}
