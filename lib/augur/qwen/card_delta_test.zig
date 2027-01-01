//! The delta net of the host against the formulas that the card programs are checked with, and against
//! the card programs on Vulcan's model of the tiles.

const std = @import("std");
const anvil = @import("anvil");
const tensix_target = @import("vulcan-target").tensix;
const augur_weights = @import("augur-weights");
const delta_net = @import("delta_net.zig");
const gemv = @import("../gemv.zig");
const kernel = @import("kernel.zig");
const loader = @import("loader.zig");
const model = @import("model.zig");
const tensix = @import("../tensix.zig");
const synthetic = @import("synthetic_test.zig");

const testing = std.testing;
const gpa = testing.allocator;
const cards = anvil.tenstorrent;
const mixer_data = tensix_target.mixer_data;
const head = mixer_data.head;
const heads = 48;
const channels = mixer_data.channels;

fn weightsOf(arena: std.mem.Allocator, layer: *const mixer_data.Layer) !loader.DeltaWeights {
    const conv = try arena.alloc(f32, layer.conv.v.len);
    @memcpy(conv, layer.conv.v);
    return .{
        .in_proj_qkv = try tensor(arena, layer.in_qkv.bytes, channels, layer.width),
        .in_proj_z = try tensor(arena, layer.in_z.bytes, heads * head, layer.width),
        .in_proj_a = try tensor(arena, layer.in_a.bytes, heads, layer.width),
        .in_proj_b = try tensor(arena, layer.in_b.bytes, heads, layer.width),
        .out_proj = try tensor(arena, layer.out.bytes, layer.width, heads * head),
        .conv = conv,
        .a_log = layer.a_log,
        .dt_bias = layer.dt_bias,
        .norm = layer.norm,
    };
}

fn tensor(arena: std.mem.Allocator, bytes: []const u8, outputs: u64, inputs: u64) !augur_weights.Tensor {
    return .{ .name = "made up", .dims = try arena.dupe(u64, &.{ outputs, inputs }), .quant = .bf16, .data = bytes };
}

/// The net of the host for up to 32 rows in a call.
const Host = struct {
    exec: *const @import("../Context.zig").Context,
    batch: delta_net.Batch,
    scratch: gemv.BatchScratch,
    w: loader.DeltaWeights,

    fn init(exec: *const @import("../Context.zig").Context, w: loader.DeltaWeights, width: usize) !Host {
        const shape = shapeOf(width);
        var batch: delta_net.Batch = try .alloc(gpa, shape, 32);
        errdefer batch.free(gpa);
        return .{ .exec = exec, .batch = batch, .scratch = try .alloc(gpa, exec, 32, shape.scratchCols()), .w = w };
    }

    fn deinit(self: *Host) void {
        self.scratch.free(gpa);
        self.batch.free(gpa);
    }

    fn read(self: *Host, state: *delta_net.State, xs: []const []const f32, ys: []const []f32) !void {
        const states: [32]*delta_net.State = @splat(state);
        var at: usize = 0;
        while (at < xs.len) : (at += 32) {
            const m = @min(32, xs.len - at);
            try delta_net.stepRows(self.exec, self.scratch, states[0..m], &self.batch, self.w, xs[at..][0..m], ys[at..][0..m]);
        }
    }
};

fn shapeOf(width: usize) delta_net.Shape {
    return .{ .hidden = @intCast(width), .eps = 1e-6, .delta = .{ .n_qk_heads = 16, .n_v_heads = heads, .k_dim = head, .v_dim = head, .conv_kernel = 4 } };
}

fn rows(arena: std.mem.Allocator, r: ?std.Random, n: usize, len: usize) ![][]f32 {
    const out = try arena.alloc([]f32, n);
    for (out) |*row| {
        row.* = try arena.alloc(f32, len);
        for (row.*) |*v| v.* = if (r) |x| kernel.fromBf16(kernel.toBf16(x.floatNorm(f32))) else std.math.nan(f32);
    }
    return out;
}

fn views(arena: std.mem.Allocator, list: []const []f32) ![][]const f32 {
    const out = try arena.alloc([]const f32, list.len);
    for (out, list) |*to, row| to.* = row;
    return out;
}

/// The root of the squares of the difference against that of `want`.
const Error = struct {
    difference: f64 = 0,
    size: f64 = 0,

    fn add(e: *Error, want: f64, got: f64) void {
        e.difference += (want - got) * (want - got);
        e.size += want * want;
    }

    fn below(e: Error, name: []const u8, limit: f64) !void {
        const relative = @sqrt(e.difference / e.size);
        if (relative < limit) return;
        std.debug.print("{s}: error {e:.2}\n", .{ name, relative });
        return error.TestUnexpectedResult;
    }
};

test "the net of the host has the numbers and the state layout of the formulas of the card programs" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var rng = std.Random.DefaultPrng.init(5);
    const width = 64;
    const layer: mixer_data.Layer = try .init(arena, rng.random(), width / 32);
    const w = try weightsOf(arena, &layer);
    try testing.expectEqualSlices(u8, layer.conv.bytes, (try model.deltaSource(arena, w)).conv);
    var threads: synthetic.Rig = try .init(gpa, 3);
    defer threads.deinit(gpa);
    var host: Host = try .init(&threads.exec, w, width);
    defer host.deinit();
    var state: delta_net.State = try .alloc(gpa, shapeOf(width));
    defer state.free(gpa);

    const xs = try views(arena, try rows(arena, rng.random(), 7, width));
    const ys = try rows(arena, null, xs.len, width);
    try host.read(&state, xs, ys);
    state.settleWith(&threads.exec);
    const want = try arena.alloc([width]f64, xs.len);
    @memset(want, @splat(0));
    var matrices: Error = .{};
    var history: Error = .{};
    // The key heads and the value heads of a card, in the order of the channels.
    for (0..tensix.delta_cards) |c| {
        var exact: mixer_data.Exact = try .init(arena, &layer, c);
        for (xs, want) |x, *y| exact.step(x, y);
        for (exact.s, 12 * c..) |m, h| for (m, 0..) |line, k| for (line, 0..) |v, j| {
            matrices.add(v, state.s[(h * head + j / state.tile() * state.tile()) * head + k * state.tile() + j % state.tile()]);
        };
        for (exact.history, 0..) |line, r| for ([_][2]usize{ .{ 4 * c, 4 }, .{ 16 + 4 * c, 4 }, .{ 32 + 12 * c, 12 } }) |part| {
            for (part[0] * head..(part[0] + part[1]) * head) |channel| history.add(line[channel], state.conv[r * channels + channel]);
        };
    }
    var output: Error = .{};
    for (want, ys) |line, y| for (line, y) |a, b| output.add(a, b);
    try matrices.below("matrices", 1e-5);
    try history.below("history", 1e-5);
    try output.below("output", 1e-5);
}

test "the card programs go on from a state of the host and leave the state and the output of the host" {
    if (@import("builtin").mode == .debug) return error.SkipZigTest;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var rng = std.Random.DefaultPrng.init(6);
    const r = rng.random();
    const width = 2560;
    const layer: mixer_data.Layer = try .init(arena, r, width / 32);
    const w = try weightsOf(arena, &layer);
    var threads: synthetic.Rig = try .init(gpa, 7);
    defer threads.deinit(gpa);
    var host: Host = try .init(&threads.exec, w, width);
    defer host.deinit();
    var want: delta_net.State = try .alloc(gpa, shapeOf(width));
    defer want.free(gpa);
    var got: delta_net.State = try .alloc(gpa, shapeOf(width));
    defer got.free(gpa);

    var script: cards.modeled.Script = .{ .bank_bytes = 0x90_0000 };
    const e = try cards.modeled.Engine.openWith(gpa, testing.io, .{ .cards = &.{ 0, 1, 2, 3 }, .shape = .gated_full, .rows = 256, .hyper = .{}, .delta = true }, &script);
    defer e.close();
    const nets = try e.loadDelta(&.{try model.deltaSource(arena, w)}, .{ .threads = 4 });
    // All gates of the connection are one half and all gains are one.
    const flat = 4 * width;
    const zeros = try arena.alloc(u8, 2 * 320 * flat);
    @memset(zeros, 0);
    const norm = try arena.alloc(f32, flat);
    @memset(norm, 0);
    const set = try e.loadHyper(&.{.{ .norm = norm, .down = zeros, .inject = zeros[0 .. 2 * 4 * flat], .up = zeros }}, .{});

    // Five tokens on the host, which stay pending, then a text of two slabs.
    const start = try views(arena, try rows(arena, r, 5, width));
    const unused = try rows(arena, null, 5, width);
    try host.read(&want, start, unused);
    try host.read(&got, start, unused);
    got.settleWith(&threads.exec);
    for ([_]usize{ 33, 6 }, 0..) |n, turn| {
        const before = try views(arena, try rows(arena, r, n, flat));
        const xs = try rows(arena, null, n, width);
        const residual = try rows(arena, null, n, flat);
        var slab = try e.openSlab(n);
        defer slab.close();
        try slab.step(.{}, tensix.slabStep(set, .{ .load = before, .read = .{ .index = 0, .xs = xs } }));
        try slab.delta(.{}, tensix.deltaStep(nets, .{ .index = 0, .load = if (turn == 0) &got else null, .store = if (turn == 1) &got else null }));
        try slab.step(.{}, tensix.slabStep(set, .{ .write_delta = true, .store = residual }));
        const ys = try rows(arena, null, n, width);
        try host.read(&want, try views(arena, xs), ys);
        var output: Error = .{};
        for (residual, before, ys) |after, x, y| for (after, x, 0..) |a, b, i| output.add(y[i % width], a - b);
        try output.below("output", 0.01);
    }
    // A pass that keeps two of five rows, then one that has them in front of four new ones.
    const passes = try views(arena, try rows(arena, r, 9, width));
    const kept = [_][]const f32{ passes[0], passes[1], passes[5], passes[6], passes[7], passes[8] };
    const last = try rows(arena, null, 4, width);
    try e.deltaRows(.{}, tensix.rowsStep(nets, .{ .index = 0, .from = 0, .to = 1, .xs = passes[0..5], .outs = try rows(arena, null, 5, width) }));
    try e.deltaRows(.{}, tensix.rowsStep(nets, .{ .index = 0, .from = 0, .to = 1, .xs = &kept, .outs = last }));
    try e.deltaRows(.{}, tensix.rowsStep(nets, .{ .index = 0, .from = 1, .to = 0, .store = &got }));
    const ys = try rows(arena, null, kept.len, width);
    try host.read(&want, &kept, ys);
    var written: Error = .{};
    for (ys[2..], last) |a, b| for (a, b) |x, y| written.add(x, y);
    try written.below("rows", 0.01);
    want.settle();
    var matrices: Error = .{};
    for (want.s, got.s) |a, b| matrices.add(a, b);
    try matrices.below("matrices", 0.01);
    var history: Error = .{};
    for (want.conv, got.conv) |a, b| history.add(a, b);
    try history.below("history", 0.01);
    try testing.expectEqual(@as(u64, 5), e.deltaStats().rounds);
}
