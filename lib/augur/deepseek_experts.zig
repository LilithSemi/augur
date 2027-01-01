//! Runs the routed experts of a DeepSeek layer on the host, with the kernels in `host_low_bit`.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Context = @import("Context.zig").Context;
const gemv = @import("gemv.zig");
const loader = @import("deepseek_loader.zig");
const low_bit = @import("host_low_bit.zig");
const ops = @import("ops.zig");
const Tensor = augur_weights.Tensor;
const QuantX = gemv.QuantX;

const tile = 32;
const max_used = 8;

/// Whether `run` can take the experts of this layer.
pub fn supports(moe: *const loader.Moe, used: usize) bool {
    const e = moe.experts[0];
    const width = e.gate.dims[0];
    const hidden = e.gate.dims[1];
    if (used > max_used or width % 256 != 0 or hidden % 256 != 0) return false;
    if (@max(width, hidden) > 256 * low_bit.max_blocks) return false;
    for ([_]Tensor{ e.gate, e.up, e.down }) |t| if (t.quant != .iq1_s and t.quant != .iq2_xxs) return false;
    return true;
}

/// Adds the output of the chosen experts for `x` to `out`. `limit` bounds both inputs of the
/// gated unit.
///
/// The first pass makes the inner values of all experts. The second one runs over the rows of
/// `out`, so that a row belongs to one worker.
pub fn run(exec: *const Context, kernels: *const low_bit.Kernels, moe: *const loader.Moe, choices: []const ops.Choice, x: []const f32, limit: f32, out: []f32) void {
    std.debug.assert(choices.len <= max_used);
    const width: usize = @intCast(moe.experts[0].gate.dims[0]);
    var work: Work = .{ .kernels = kernels, .moe = moe, .choices = choices, .limit = limit, .tiles = width / tile, .out = out };
    work.input.fill(exec, x);
    work.input.fillOffsets();
    for (work.inner[0..choices.len]) |*inner| inner.cols = width;
    exec.run(choices.len * work.tiles, exec.workers(), &work, Work.project);
    exec.run(out.len / 4, exec.workers(), &work, Work.collect);
}

fn viewOf(x: *const QuantX) low_bit.Input {
    return .{ .q = &x.q, .d = &x.d, .sums = &x.offsets };
}

const Work = struct {
    kernels: *const low_bit.Kernels,
    moe: *const loader.Moe,
    choices: []const ops.Choice,
    limit: f32,
    tiles: usize,
    out: []f32,
    input: QuantX = .{},
    inner: [max_used]QuantX = undefined,

    fn project(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *Work = @ptrCast(@alignCast(ctx));
        for (first..last) |index| {
            const slot = index / self.tiles;
            const block = index % self.tiles;
            const id = self.choices[slot].id;
            const expert = &self.moe.experts[id];
            const planes = if (self.moe.planes) |p| &p[id] else null;
            var gate: [tile]f32 = undefined;
            var up: [tile]f32 = undefined;
            var act: [tile]f32 = undefined;
            for (0..tile / 4) |k| {
                const row = block * tile + 4 * k;
                self.four(expert.gate, if (planes) |p| p.gate else null, row, &self.input, gate[4 * k ..][0..4]);
                self.four(expert.up, if (planes) |p| p.up else null, row, &self.input, up[4 * k ..][0..4]);
            }
            ops.swigluClamp(&act, &gate, &up, 1, self.limit);
            self.inner[slot].fillBlock(block, &act);
            self.inner[slot].fillOffset(block);
        }
    }

    fn collect(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *Work = @ptrCast(@alignCast(ctx));
        for (self.choices, self.inner[0..self.choices.len]) |choice, *inner| {
            const expert = &self.moe.experts[choice.id];
            const planes = if (self.moe.planes) |p| p[choice.id].down else null;
            for (first..last) |k| {
                var part: [4]f32 = undefined;
                self.four(expert.down, planes, 4 * k, inner, &part);
                for (self.out[4 * k ..][0..4], part) |*o, v| o.* += choice.weight * v;
            }
        }
    }

    /// The products of the four rows from `row` on.
    fn four(self: *const Work, stored: Tensor, planes: ?[]const u8, row: usize, x: *const QuantX, out: *[4]f32) void {
        const blocks = x.cols / 256;
        const input = viewOf(x);
        if (planes) |p| return self.kernels.four(p.ptr + row / 4 * blocks * low_bit.packed_block, input, blocks, out);
        const size = blocks * augur_weights.quant.layout(stored.quant).block_bytes;
        for (out, row..) |*o, r| {
            const data = stored.data[r * size ..][0..size];
            o.* = if (stored.quant == .iq1_s) self.kernels.iq1(data.ptr, input, blocks) else self.kernels.iq2(data.ptr, input, blocks);
        }
    }
};

test "stored and unpacked low bit experts give the output of the decoded weights" {
    const gpa = std.testing.allocator;
    var kernels = try low_bit.Kernels.init(gpa, null) orelse return error.SkipZigTest;
    defer kernels.deinit();
    const width = 256;
    const hidden = 512;
    var prng = std.Random.DefaultPrng.init(12);
    const random = prng.random();
    const down_dims = [_]u64{ hidden, width };
    const up_dims = [_]u64{ width, hidden };
    var experts: [3]loader.Expert = undefined;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    for (&experts, 0..) |*e, i| e.* = .{
        .gate = try randomTensor(a, random, .iq1_s, &up_dims),
        .up = try randomTensor(a, random, .iq1_s, &up_dims),
        .down = try randomTensor(a, random, if (i == 0) .iq2_xxs else .iq1_s, &down_dims),
    };
    var x: [hidden]f32 = undefined;
    for (&x) |*v| v.* = random.floatNorm(f32);
    const choices = [_]ops.Choice{ .{ .id = 0, .weight = 0.7 }, .{ .id = 2, .weight = 0.4 } };
    var want: [hidden]f64 = @splat(1);
    for (choices) |c| try addDecoded(a, &experts[c.id], &x, c.weight, &want);

    var moe: loader.Moe = .{ .router = undefined, .bias = &.{}, .shared = undefined, .experts = &experts };
    try std.testing.expect(supports(&moe, choices.len));
    const exec: Context = .{};
    var peak: f64 = 0;
    for (want) |v| peak = @max(peak, @abs(v));
    for (0..2) |round| {
        if (round == 1) moe.planes = try loader.unpackExperts(a, &exec, &experts);
        var out: [hidden]f32 = @splat(1);
        run(&exec, &kernels, &moe, &choices, &x, 10, &out);
        // The inputs are rounded to eight bits.
        for (want, out) |w, o| try std.testing.expectApproxEqAbs(w, o, 0.01 * peak);
    }
}

fn randomTensor(a: std.mem.Allocator, random: std.Random, kind: augur_weights.quant.QuantType, dims: []const u64) !Tensor {
    const size = augur_weights.quant.layout(kind).block_bytes;
    const data = try a.alloc(u8, dims[0] * dims[1] / 256 * size);
    random.bytes(data);
    for (0..data.len / size) |b| data[b * size ..][0..2].* = @bitCast(@as(f16, @floatCast(0.002 + 0.002 * random.float(f32))));
    return .{ .name = "", .dims = dims, .quant = kind, .data = data };
}

fn addDecoded(a: std.mem.Allocator, e: *const loader.Expert, x: []const f32, weight: f32, out: []f64) !void {
    const gate = try decodedProduct(a, e.gate, x);
    const up = try decodedProduct(a, e.up, x);
    const act = try a.alloc(f32, gate.len);
    ops.swigluClamp(act, gate, up, 1, 10);
    for (out, try decodedProduct(a, e.down, act)) |*o, v| o.* += weight * v;
}

fn decodedProduct(a: std.mem.Allocator, t: Tensor, x: []const f32) ![]f32 {
    const plain = try a.alloc(f32, t.dims[0] * t.dims[1]);
    try augur_weights.quant.dequantize(t.quant, t.data, plain);
    const out = try a.alloc(f32, t.dims[0]);
    for (out, 0..) |*o, r| {
        o.* = 0;
        for (plain[r * x.len ..][0..x.len], x) |w, v| o.* += w * v;
    }
    return out;
}
