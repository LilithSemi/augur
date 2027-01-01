const std = @import("std");
const gemv = @import("../gemv.zig");
const Context = @import("../Context.zig").Context;
const loader = @import("loader.zig");
const delta_net = @import("delta_net.zig");
const syn = @import("synthetic_test.zig");

const State = delta_net.State;

/// A layer with random weights and the inputs of its tokens.
const Case = struct {
    shape: delta_net.Shape,
    w: loader.DeltaWeights,
    xs: [][]f32,

    fn make(arena: std.mem.Allocator, hidden: u32, delta: @import("Config.zig").Delta, seed: u64, x_seed: u64, tokens: usize) !Case {
        const d = delta;
        const v_width: u64 = d.vWidth();
        const channels: u64 = d.convChannels();
        const h: u64 = hidden;
        const kernel: usize = d.conv_kernel;
        const self: Case = .{
            .shape = .{ .hidden = hidden, .delta = d, .eps = 1e-6 },
            .w = .{
                .in_proj_qkv = try syn.matrix(arena, seed, &.{ channels, h }, 0.3),
                .in_proj_z = try syn.matrix(arena, seed + 1, &.{ v_width, h }, 0.3),
                .in_proj_a = try syn.matrix(arena, seed + 2, &.{ d.n_v_heads, h }, 0.4),
                .in_proj_b = try syn.matrix(arena, seed + 3, &.{ d.n_v_heads, h }, 0.4),
                .out_proj = try syn.matrix(arena, seed + 4, &.{ h, v_width }, 0.15),
                .conv = try syn.vec(arena, seed + 5, channels * kernel, 0.7, 0),
                .a_log = try syn.vec(arena, seed + 6, d.n_v_heads, 0.5, 0),
                .dt_bias = try syn.vec(arena, seed + 7, d.n_v_heads, 1.0, 0),
                .norm = try syn.vec(arena, seed + 8, d.v_dim, 0.5, 1.0),
            },
            .xs = try arena.alloc([]f32, tokens),
        };
        for (self.xs, 0..) |*x, t| x.* = try syn.vec(arena, x_seed + t, hidden, 1.0, 0);
        return self;
    }
};

const real_ratio: @import("Config.zig").Delta = .{ .n_qk_heads = 4, .n_v_heads = 12, .k_dim = 16, .v_dim = 16, .conv_kernel = 4 };
const odd: @import("Config.zig").Delta = .{ .n_qk_heads = 2, .n_v_heads = 6, .k_dim = 12, .v_dim = 22, .conv_kernel = 3 };

/// Runs a layer on rows with the states `states[t]` and the tokens `tokens[t]`.
const Runner = struct {
    c: Case,
    exec: *const Context,
    batch: delta_net.Batch,
    scratch: gemv.BatchScratch,

    fn init(gpa: std.mem.Allocator, exec: *const Context, c: Case, width: usize) !Runner {
        var batch = try delta_net.Batch.alloc(gpa, c.shape, width);
        errdefer batch.free(gpa);
        const scratch = try gemv.BatchScratch.alloc(gpa, exec, width, c.shape.scratchCols());
        return .{ .c = c, .exec = exec, .batch = batch, .scratch = scratch };
    }

    fn deinit(self: *Runner, gpa: std.mem.Allocator) void {
        self.scratch.free(gpa);
        self.batch.free(gpa);
    }

    fn step(self: *Runner, states: []const *State, tokens: []const usize, outs: []const []f32) !void {
        var xs: [32][]const f32 = undefined;
        for (tokens, 0..) |t, i| xs[i] = self.c.xs[t];
        try delta_net.stepRows(self.exec, self.scratch, states, &self.batch, self.c.w, xs[0..tokens.len], outs);
    }

    fn verify(self: *Runner, states: []const *State, spares: []const *delta_net.Spare, tokens: []const usize, outs: []const []f32) !void {
        var xs: [32][]const f32 = undefined;
        for (tokens, 0..) |t, i| xs[i] = self.c.xs[t];
        try delta_net.verifyRows(self.exec, self.scratch, states, spares, &self.batch, self.c.w, xs[0..tokens.len], outs);
    }
};

fn outRows(arena: std.mem.Allocator, n: usize, len: usize) ![][]f32 {
    const rows = try arena.alloc([]f32, n);
    for (rows) |*r| r.* = try arena.alloc(f32, len);
    return rows;
}

fn flatten(arena: std.mem.Allocator, rows: []const []const f32) ![]f32 {
    var all: std.ArrayList(f32) = .empty;
    for (rows) |r| try all.appendSlice(arena, r);
    return all.items;
}

test "delta net of two chats in one call matches numpy" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 8);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    var a = try State.alloc(gpa, c.shape);
    defer a.free(gpa);
    var b = try State.alloc(gpa, c.shape);
    defer b.free(gpa);
    const outs = try outRows(arena, 8, 64);
    try runner.step(&.{ &a, &a, &a, &a, &a, &b, &b, &b }, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, outs);
    try syn.expectClose(&want_out, try flatten(arena, outs));
}

test "delta net with head widths off the vector width and a kernel of three matches numpy" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 24, odd, 11, 200, 4);
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 4);
    defer runner.deinit(gpa);

    var a = try State.alloc(gpa, c.shape);
    defer a.free(gpa);
    const outs = try outRows(arena, 4, 24);
    try runner.step(&.{ &a, &a, &a, &a }, &.{ 0, 1, 2, 3 }, outs);
    try syn.expectClose(&want_out_odd, try flatten(arena, outs));
}

fn expectStatesSame(want: *const State, got: *const State) !void {
    try syn.expectSame(want.s, got.s);
    try syn.expectSame(want.conv, got.conv);
    try std.testing.expectEqual(want.pending, got.pending);
}

/// Rows together and rows one at a time sum in another order, so the last bits differ. The
/// difference to the largest value stays under 2e-5.
fn expectNear(want: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(want.len, got.len);
    var peak: f32 = 0;
    var worst: f32 = 0;
    for (want, got) |w, g| {
        peak = @max(peak, @abs(w));
        worst = @max(worst, @abs(w - g));
    }
    if (worst > 2e-5 * peak) {
        std.debug.print("largest difference {e} against the largest value {e}\n", .{ worst, peak });
        return error.TestUnexpectedResult;
    }
}

/// The matrices after all pending updates, the history bit for bit.
fn expectStatesNear(want: *State, got: *State) !void {
    want.settle();
    got.settle();
    try expectNear(want.s, got.s);
    try syn.expectSame(want.conv, got.conv);
}

test "delta net rows together equal rows one at a time, with and without a pool" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 8);
    const tokens = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const chat = [_]usize{ 0, 0, 0, 0, 0, 1, 1, 1 };

    var together_outs: [][]f32 = undefined;
    var together: [2]State = undefined;
    for (0..4) |mode| {
        var rig = try syn.Rig.init(gpa, if (mode % 2 == 0) 0 else 3);
        defer rig.deinit(gpa);
        var runner = try Runner.init(gpa, &rig.exec, c, 8);
        defer runner.deinit(gpa);
        var states = [2]State{ try State.alloc(gpa, c.shape), try State.alloc(gpa, c.shape) };
        defer for (states) |s| s.free(gpa);

        const outs = try outRows(arena, 8, 64);
        if (mode < 2) {
            // Every row in one call, then two calls that cut the chats in the middle.
            var rows: [8]*State = undefined;
            for (&rows, chat) |*r, who| r.* = &states[who];
            if (mode == 0) {
                try runner.step(&rows, &tokens, outs);
            } else {
                try runner.step(rows[0..4], tokens[0..4], outs[0..4]);
                try runner.step(rows[4..], tokens[4..], outs[4..]);
            }
        } else {
            for (tokens, chat, 0..) |t, who, i| try runner.step(&.{&states[who]}, &.{t}, outs[i..][0..1]);
        }
        if (mode == 0) {
            together_outs = outs;
            together = states;
            // The states are freed at the end of the iteration, so keep a copy.
            together[0] = try State.alloc(arena, c.shape);
            together[1] = try State.alloc(arena, c.shape);
            together[0].copyFrom(&states[0]);
            together[1].copyFrom(&states[1]);
        } else {
            for (together_outs, outs) |w, g| try expectNear(w, g);
            try expectStatesNear(&together[0], &states[0]);
            try expectStatesNear(&together[1], &states[1]);
        }
    }
}

test "delta net verify then keep gives the state after the kept tokens" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 12);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    // A kept count from one to the whole run, and a chat that has history before the run.
    for (1..6) |k| {
        var run: State = try State.alloc(gpa, c.shape);
        defer run.free(gpa);
        var base: State = try State.alloc(gpa, c.shape);
        defer base.free(gpa);
        var spare = try delta_net.Spare.alloc(gpa, c.shape, 5);
        defer spare.free(gpa);
        const past = try outRows(arena, 3, 64);
        try runner.step(&.{ &run, &run, &run }, &.{ 0, 1, 2 }, past);
        try runner.step(&.{ &base, &base, &base }, &.{ 0, 1, 2 }, past);

        const outs = try outRows(arena, 5, 64);
        try runner.verify(&.{ &run, &run, &run, &run, &run }, &.{ &spare, &spare, &spare, &spare, &spare }, &.{ 3, 4, 5, 6, 7 }, outs);
        const want = try outRows(arena, 5, 64);
        try runner.step(&.{ &base, &base, &base, &base, &base }, &.{ 3, 4, 5, 6, 7 }, want);
        for (want, outs) |w, g| try expectNear(w, g);

        delta_net.keep(&run, &spare, k);
        var cut: State = try State.alloc(gpa, c.shape);
        defer cut.free(gpa);
        try runner.step(&.{ &cut, &cut, &cut }, &.{ 0, 1, 2 }, past);
        const rest = try outRows(arena, 5, 64);
        const kept = [_]usize{ 3, 4, 5, 6, 7 };
        var cut_rows: [5]*State = @splat(&cut);
        try runner.step(cut_rows[0..k], kept[0..k], rest[0..k]);
        try expectStatesNear(&cut, &run);

        // The next token after the kept ones sees the same history.
        const next_a = try outRows(arena, 1, 64);
        const next_b = try outRows(arena, 1, 64);
        try runner.step(&.{&run}, &.{8}, next_a);
        try runner.step(&.{&cut}, &.{8}, next_b);
        try expectNear(next_a[0], next_b[0]);
    }
}

test "delta net verify of two chats with different kept counts" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 12);
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    var a = try State.alloc(gpa, c.shape);
    defer a.free(gpa);
    var b = try State.alloc(gpa, c.shape);
    defer b.free(gpa);
    var spare_a = try delta_net.Spare.alloc(gpa, c.shape, 4);
    defer spare_a.free(gpa);
    var spare_b = try delta_net.Spare.alloc(gpa, c.shape, 3);
    defer spare_b.free(gpa);
    const outs = try outRows(arena, 7, 64);
    try runner.verify(
        &.{ &a, &a, &a, &a, &b, &b, &b },
        &.{ &spare_a, &spare_a, &spare_a, &spare_a, &spare_b, &spare_b, &spare_b },
        &.{ 0, 1, 2, 3, 4, 5, 6 },
        outs,
    );
    delta_net.keep(&a, &spare_a, 2);
    delta_net.keep(&b, &spare_b, 3);

    var ra = try State.alloc(gpa, c.shape);
    defer ra.free(gpa);
    var rb = try State.alloc(gpa, c.shape);
    defer rb.free(gpa);
    const scratch_out = try outRows(arena, 3, 64);
    try runner.step(&.{ &ra, &ra }, &.{ 0, 1 }, scratch_out[0..2]);
    try runner.step(&.{ &rb, &rb, &rb }, &.{ 4, 5, 6 }, scratch_out);
    try expectStatesNear(&ra, &a);
    try expectStatesNear(&rb, &b);
}

test "delta net copy and reset" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 6);
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 4);
    defer runner.deinit(gpa);

    var a = try State.alloc(gpa, c.shape);
    defer a.free(gpa);
    var b = try State.alloc(gpa, c.shape);
    defer b.free(gpa);
    const outs = try outRows(arena, 3, 64);
    try runner.step(&.{ &a, &a, &a }, &.{ 0, 1, 2 }, outs);
    b.copyFrom(&a);
    const next_a = try outRows(arena, 1, 64);
    const next_b = try outRows(arena, 1, 64);
    try runner.step(&.{&a}, &.{3}, next_a);
    try runner.step(&.{&b}, &.{3}, next_b);
    try syn.expectSame(next_a[0], next_b[0]);

    a.reset();
    var fresh = try State.alloc(gpa, c.shape);
    defer fresh.free(gpa);
    try expectStatesSame(&fresh, &a);
}

test "delta net past the pending limit matches numpy for any call size" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 40);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 32);
    defer runner.deinit(gpa);

    // Sizes that fill the list exactly, pass it in the middle of a call, and cut it twice.
    for ([_]usize{ 1, 5, 7, 32 }) |size| {
        var state = try State.alloc(gpa, c.shape);
        defer state.free(gpa);
        const outs = try outRows(arena, 40, 64);
        var at: usize = 0;
        while (at < 40) {
            const n = @min(size, 40 - at);
            var rows: [32]*State = @splat(&state);
            var tokens: [32]usize = undefined;
            for (tokens[0..n], at..) |*t, i| t.* = i;
            try runner.step(rows[0..n], tokens[0..n], outs[at..][0..n]);
            at += n;
            try std.testing.expect(state.pending >= 1 and state.pending <= delta_net.max_pending);
        }
        try syn.expectClose(&want_out_long, try flatten(arena, outs[35..40]));
    }
}

test "delta net verify then keep after a flush" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, real_ratio, 1, 100, 40);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    // The first 30 tokens leave 30 updates pending, so the run of five writes them first.
    for ([_]usize{ 1, 2, 5 }) |k| {
        var run = try State.alloc(gpa, c.shape);
        defer run.free(gpa);
        var base = try State.alloc(gpa, c.shape);
        defer base.free(gpa);
        var cut = try State.alloc(gpa, c.shape);
        defer cut.free(gpa);
        var spare = try delta_net.Spare.alloc(gpa, c.shape, 5);
        defer spare.free(gpa);
        const past = try outRows(arena, 5, 64);
        for (0..6) |call| {
            const tokens = [5]usize{ call * 5, call * 5 + 1, call * 5 + 2, call * 5 + 3, call * 5 + 4 };
            try runner.step(&@as([5]*State, @splat(&run)), &tokens, past);
            try runner.step(&@as([5]*State, @splat(&base)), &tokens, past);
        }
        try std.testing.expectEqual(@as(usize, 30), run.pending);

        const outs = try outRows(arena, 5, 64);
        const want = try outRows(arena, 5, 64);
        const ahead = [5]usize{ 30, 31, 32, 33, 34 };
        try runner.verify(&@as([5]*State, @splat(&run)), &@as([5]*delta_net.Spare, @splat(&spare)), &ahead, outs);
        try runner.step(&@as([5]*State, @splat(&base)), &ahead, want);
        for (want, outs) |w, g| try expectNear(w, g);

        delta_net.keep(&run, &spare, k);
        try std.testing.expectEqual(k, run.pending);
        for (0..(30 + k)) |t| try runner.step(&.{&cut}, &.{t}, past[0..1]);
        try expectStatesNear(&cut, &run);

        const next_a = try outRows(arena, 1, 64);
        const next_b = try outRows(arena, 1, 64);
        try runner.step(&.{&run}, &.{35}, next_a);
        try runner.step(&.{&cut}, &.{35}, next_b);
        try expectNear(next_a[0], next_b[0]);
    }
}

/// Two calls, six rows and then three, so the second call reads a state with pending updates.
fn expectTwoCalls(delta: @import("Config.zig").Delta, want: []const f32) !void {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 32, delta, 21, 300, 9);
    var rig = try syn.Rig.init(gpa, 2);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);
    var state = try State.alloc(gpa, c.shape);
    defer state.free(gpa);
    const first = try outRows(arena, 6, 32);
    try runner.step(&@as([6]*State, @splat(&state)), &.{ 0, 1, 2, 3, 4, 5 }, first);
    const second = try outRows(arena, 3, 32);
    try runner.step(&@as([3]*State, @splat(&state)), &.{ 6, 7, 8 }, second);
    try syn.expectClose(want, try flatten(arena, second));
}

test "delta net with a value width of two vectors matches numpy" {
    try expectTwoCalls(.{ .n_qk_heads = 2, .n_v_heads = 4, .k_dim = 20, .v_dim = 64, .conv_kernel = 4 }, &want_tiles_two);
}

test "delta net with a value width of one vector matches numpy" {
    try expectTwoCalls(.{ .n_qk_heads = 2, .n_v_heads = 6, .k_dim = 12, .v_dim = 24, .conv_kernel = 3 }, &want_tiles_one);
}

const want_out = [_]f32{
    3.107361495e-01,  2.150575221e-01,  9.750487208e-01,  -4.175978005e-01, 1.726063192e-01,  6.185856462e-02,  2.807188630e-01,  5.191910267e-02,
    -6.467584372e-01, -1.034248173e-01, -1.927386224e-02, -4.606232047e-03, -6.280317903e-02, 2.914817333e-01,  1.159763694e+00,  -3.465192765e-02,
    5.653048754e-01,  -5.994173288e-01, 3.107219338e-01,  1.515697241e-01,  -7.352635264e-02, 1.657786667e-01,  4.240552187e-01,  -3.248768151e-01,
    2.479569316e-01,  -6.712703109e-01, 7.731346488e-01,  -5.720534921e-02, 3.234460950e-01,  -6.016704440e-01, -4.039711952e-01, 9.068053961e-02,
    3.879018724e-01,  -7.971627116e-01, -8.305718303e-01, -1.214508116e-01, 3.658707142e-01,  3.601858914e-01,  -4.743573070e-02, 4.024331570e-01,
    1.065808237e-01,  6.278290749e-01,  -1.891031861e-02, -4.418295324e-01, -8.854840696e-02, -1.892153621e-01, -1.699671447e-01, -2.038156688e-01,
    6.214376688e-01,  1.552012265e-01,  -6.538674831e-01, 2.744705081e-01,  -1.060269117e+00, -3.501554132e-01, 2.180579305e-01,  -2.654587626e-01,
    1.213969439e-01,  8.983355761e-01,  -7.179894447e-01, 5.752921104e-01,  2.973581851e-01,  3.659678102e-01,  -2.100702822e-01, -9.601832628e-01,
    1.176457644e+00,  8.415302634e-01,  1.195251107e+00,  6.005952358e-01,  -5.175452232e-01, -7.467219830e-01, -7.049695849e-01, -5.291996002e-01,
    -1.510089636e-02, 6.443724632e-01,  -6.939656734e-01, -3.380236030e-01, -7.127031088e-01, -4.982188344e-01, -4.200531542e-01, -3.470134139e-01,
    2.308018804e-01,  -2.671368122e-01, 7.755479217e-02,  3.045208752e-01,  -1.185711026e+00, 1.134760499e+00,  -1.340726256e+00, -4.985161424e-01,
    6.319440603e-01,  -6.777281165e-01, 1.839249730e-01,  -1.917809725e+00, -1.940477788e-01, 3.751540780e-01,  1.337601542e-01,  2.699601352e-01,
    -4.549108744e-01, 1.907866955e+00,  -2.091203034e-01, 2.133369297e-01,  -4.592205882e-01, -4.943203628e-01, -5.688453913e-01, 1.398208737e-01,
    -1.185157061e+00, 5.733031631e-01,  3.455803990e-01,  -1.361296058e+00, -7.570132017e-01, -4.678037763e-02, 4.482047558e-01,  5.487074256e-01,
    -6.211656332e-02, 1.062558293e-01,  -9.610417485e-02, -1.359718442e-01, 1.414193630e+00,  -9.442774653e-01, 1.128989831e-01,  -1.255062521e-01,
    -2.140659392e-01, -3.751165271e-01, -1.260757446e-03, 7.249238491e-01,  1.539508343e+00,  -3.204656839e-01, 2.310594916e-01,  -9.941986203e-02,
    -1.688856602e+00, -4.689341486e-01, -2.055635303e-01, 6.150701642e-01,  1.155839443e+00,  5.390900373e-01,  7.154259086e-01,  1.125061989e+00,
    -1.313991547e-01, 2.235814929e-01,  1.144894719e+00,  2.164084911e+00,  -3.013360500e-01, 7.915255427e-02,  8.153240681e-01,  4.717015624e-01,
    1.043299913e+00,  1.094817877e+00,  6.856607199e-01,  1.451355219e+00,  -1.888881207e+00, -2.155897319e-01, 2.858748436e-01,  -7.188345492e-02,
    -4.644362330e-01, 4.396429956e-01,  1.686058044e-01,  4.676264524e-02,  -1.909938455e-02, -5.109318495e-01, 6.332659721e-01,  3.924418092e-01,
    -2.866000235e-01, 6.899347305e-01,  2.503358126e-01,  5.368571877e-01,  -3.179620504e-01, -4.118090868e-01, 1.054708660e-02,  1.030621767e+00,
    -1.753628492e+00, -5.628076196e-01, -1.126850128e+00, -2.534535229e-01, 6.081835628e-01,  -9.056868553e-01, -4.648090899e-02, -1.276044607e+00,
    8.743010759e-01,  -5.209500194e-01, 7.254436612e-02,  -7.542118430e-01, -1.624409676e+00, -1.436329603e+00, 2.944501936e-01,  6.014107466e-01,
    -5.285584927e-01, 1.385563850e+00,  -1.780754089e+00, -6.558204889e-01, -6.847481728e-01, 1.670136303e-01,  -9.622099400e-01, -6.546455622e-01,
    -2.517362833e-01, -5.196553469e-02, -1.215934753e-04, 2.976658642e-01,  -2.707350254e-02, -6.520172358e-01, -6.849049330e-01, -2.490574121e-02,
    -9.893041849e-02, -8.916581869e-01, -1.184870243e+00, -8.260443211e-01, 2.143022418e-02,  2.894756794e-01,  -3.518608809e-01, 1.269208193e-01,
    -3.515406251e-01, 4.886385798e-01,  2.651058435e-01,  8.231326342e-01,  -2.824383676e-01, -8.691596985e-02, -9.136094451e-01, -7.644501328e-01,
    -3.380458355e-01, 4.253481627e-01,  -3.084541857e-01, -1.304567814e+00, 8.543595672e-02,  -3.799506426e-01, -1.382632256e-01, -6.587845087e-01,
    -1.233115554e+00, 7.637747526e-01,  1.454567611e-01,  4.283008575e-01,  6.570890546e-03,  9.363803267e-01,  -6.053957343e-02, 1.289796829e+00,
    -6.549153924e-01, -1.088977814e+00, -1.330371618e+00, 3.344765306e-02,  -3.684302568e-01, 6.004085541e-01,  1.913172007e-02,  -1.994405389e-01,
    -3.494897187e-01, 1.037011862e+00,  -6.679047644e-02, -1.476148665e-01, -5.799122453e-01, -2.080646157e-01, -1.207794189e+00, 1.068181872e+00,
    7.370752096e-02,  -1.319417477e+00, 7.757425308e-03,  -5.768765807e-01, 3.157741576e-02,  4.177017212e-01,  -6.975702047e-01, 5.720126629e-01,
    -3.561268747e-01, -1.507632613e+00, 1.093637109e+00,  -4.191486835e-01, -3.656753898e-01, -5.654550791e-01, 5.678262711e-01,  -1.826582700e-01,
    -7.315731049e-01, 1.031213045e+00,  -1.223564386e+00, -2.143664360e-01, -7.789157033e-01, -5.286580920e-01, 9.224848449e-02,  -3.947960138e-01,
    -2.326022685e-01, -1.464694738e-01, 3.379332125e-01,  7.176654339e-01,  8.590800166e-01,  5.476086140e-01,  3.323722184e-01,  1.279681623e-01,
    -1.415856928e-01, 1.872819662e-01,  5.270135403e-01,  5.258314013e-01,  -3.761264384e-01, -2.890773714e-01, -3.262271285e-01, -2.392566204e-01,
    4.114891887e-01,  -1.733039916e-01, -1.584689498e+00, -5.665843487e-01, 4.046002626e-01,  -5.405898094e-01, 1.222688317e+00,  7.757456303e-01,
    -6.550408602e-01, 5.794455409e-01,  8.535214067e-01,  -5.598300695e-01, -2.001091003e+00, -1.297712922e-01, -1.554245949e+00, 1.102725029e+00,
    -1.229233742e+00, 1.501456261e+00,  -6.133955717e-01, 3.666095734e-01,  7.310475111e-01,  4.555037618e-01,  3.264184594e-01,  -4.140200019e-01,
    -1.806036085e-01, 4.783081412e-01,  -4.511052370e-02, 2.369010448e-01,  1.541454196e-01,  5.211327970e-02,  4.363677204e-01,  -1.075353622e+00,
    6.565580964e-01,  -4.641643763e-01, -6.154924631e-04, -7.156675458e-01, -1.002402782e+00, 7.239264846e-01,  -5.202401876e-01, -6.398636103e-02,
    -3.620858192e-01, -1.293143034e-01, -2.733442783e-01, -5.141315460e-01, -5.362282395e-01, 4.819318056e-01,  8.901021481e-01,  -1.545474768e+00,
    -9.280877709e-01, 1.189291000e+00,  7.797981501e-01,  5.870938301e-03,  -9.892444611e-01, 7.035184503e-01,  -5.234576464e-01, 1.329069614e+00,
    -8.345592022e-01, 1.914148927e-01,  -5.435989499e-01, -5.831320882e-01, 6.977356672e-01,  -1.651529074e-01, -6.325568557e-01, -1.738640964e-01,
    1.183641434e+00,  -5.827575326e-01, -6.795483828e-01, 8.972820044e-01,  9.651005268e-02,  3.647580147e-01,  -1.674045801e+00, 4.937485158e-01,
    -6.597391367e-01, 7.611601353e-01,  6.100832820e-01,  4.395787418e-01,  9.569993615e-02,  -8.018515706e-01, 5.601839423e-01,  -3.452152014e-01,
    -1.295851916e-01, -8.785218000e-01, -5.252165198e-01, -9.810913801e-01, -6.149820685e-01, -5.356345773e-01, -2.318302095e-01, 8.979386091e-01,
    -1.236437559e+00, 3.504164219e-01,  1.241329670e+00,  7.646729946e-01,  -3.606684208e-01, -2.050856113e+00, 1.293835640e+00,  1.499969840e+00,
    7.871899605e-01,  -7.964271903e-01, -8.069053292e-02, -4.949992895e-02, 8.156243563e-01,  2.238459587e-01,  -1.296027422e+00, -3.157284856e-01,
    3.025260568e-01,  2.188553333e+00,  -7.717170715e-01, -4.094874263e-01, -8.538961411e-04, 2.786754444e-02,  1.073283911e+00,  -2.318949103e-01,
    -6.784540415e-01, 8.498513699e-01,  -1.081702709e+00, -1.236517131e-01, -8.333482146e-01, 5.827274323e-01,  -5.111725330e-01, -2.013880610e-01,
    -2.709895074e-01, -8.655449152e-01, -3.834056854e-01, -6.394105554e-01, -6.031535864e-01, 2.418680787e-01,  1.644277096e+00,  -4.108429849e-01,
    -2.247762978e-01, 5.396356583e-01,  4.939897656e-01,  1.381785750e+00,  5.790919065e-03,  1.680913419e-01,  -1.201062441e+00, -5.564823747e-01,
    -1.051122665e+00, -1.444991529e-01, 5.406152606e-01,  2.370933145e-01,  4.084000587e-01,  3.644921184e-01,  -6.690310836e-01, -1.225364447e+00,
    5.374414921e-01,  -5.275026560e-01, 4.612879753e-01,  -5.485026836e-01, -2.685484886e-01, -4.999095798e-01, 2.523078322e-01,  8.760212660e-01,
    6.628274918e-01,  -6.554527581e-02, 1.108236074e+00,  1.924258232e+00,  1.518256217e-01,  -6.851920485e-01, 1.249338508e+00,  7.336365581e-01,
    -2.563273907e-02, -1.182070494e+00, 1.462075949e+00,  -1.304130256e-01, 2.968110144e-01,  -4.946118295e-01, 9.379729033e-01,  -4.442515969e-01,
    -5.525977612e-01, 3.743696213e-01,  9.286136627e-01,  1.135475159e+00,  -6.875987053e-01, 1.804496199e-01,  -3.863010406e-01, -6.155058146e-01,
    -1.991297901e-01, 6.133228540e-01,  4.411615729e-01,  -6.558964252e-01, -1.750694275e+00, -5.094798207e-01, -5.161247849e-01, 2.181774378e-02,
    -4.578092694e-01, -1.898322850e-01, -4.447574615e-01, -2.927139103e-01, -6.274417043e-01, -1.997595429e-01, -2.761937082e-01, -5.200860500e-01,
    -4.544676840e-01, -5.499909520e-01, 1.298654377e-01,  -6.361836195e-01, -5.882118940e-01, 7.397008538e-01,  1.299471855e+00,  6.980473995e-01,
    -8.095049858e-02, -1.117139101e+00, -9.874576330e-02, 7.843184471e-02,  2.635100186e-01,  1.682879627e-01,  4.607033134e-01,  2.836550474e-01,
    1.142621994e+00,  -4.132043421e-01, -3.210984468e-01, 3.131171763e-01,  8.211675286e-01,  -7.591947913e-02, 3.465709984e-01,  7.774072886e-01,
    -8.828695416e-01, -2.026973814e-01, -1.956363916e-01, -9.943124056e-01, -9.467210174e-01, -5.056684017e-01, 2.336742878e-01,  4.407356977e-01,
};
const want_out_odd = [_]f32{
    -7.767574191e-01, -4.994252324e-01, 6.377507448e-01,  -7.942004800e-01, -6.575994492e-01, -7.612983584e-01, -8.417492509e-01, 1.287103146e-01,
    -7.157033086e-01, -6.089319587e-01, -2.959083393e-02, -3.936264813e-01, 1.556269377e-01,  2.631974220e-01,  -2.925804257e-01, 3.601308167e-01,
    -2.813746929e-01, 1.544761360e-01,  5.533195138e-01,  -8.117660880e-01, 2.654376030e-01,  2.326219976e-01,  -1.238564700e-01, -3.448780477e-01,
    -7.039011717e-01, 7.971460223e-01,  6.558416486e-01,  -3.217511177e-01, 3.699893355e-01,  -2.518179417e-01, -5.177636743e-01, -3.212286234e-01,
    -1.092863560e+00, 3.235107660e-01,  -7.688131183e-02, 4.314352572e-01,  9.564358741e-03,  -1.636975408e-01, 3.731956184e-01,  2.836278975e-01,
    -3.595962003e-02, 3.512280583e-01,  -5.806251168e-01, 1.184727475e-01,  1.035291076e+00,  3.210061789e-01,  7.441684008e-01,  1.278982908e-01,
    1.532481164e-01,  -5.431503654e-01, -2.504548132e-01, 5.502084494e-01,  5.525652170e-01,  1.235894561e+00,  -2.679152191e-01, -5.378911495e-01,
    2.834419347e-02,  -9.658704996e-01, -4.498648345e-01, 9.063760936e-02,  2.722970545e-01,  -4.999760687e-01, -7.836849689e-01, 1.163992137e-01,
    3.051346540e-01,  -2.371596694e-01, 5.232381225e-01,  -6.131798029e-01, 7.810665965e-01,  -2.567218617e-02, -1.073309854e-01, 2.210256308e-01,
    -8.836116195e-01, -6.011679769e-01, -2.305561453e-01, -8.720861673e-01, -5.709820390e-01, 4.895851314e-01,  -5.722802281e-01, -1.794607788e-01,
    7.704285905e-03,  -2.145325392e-01, -1.781280339e-01, 5.102919936e-01,  -3.150939941e-01, 1.021922603e-01,  1.405604839e+00,  6.818965077e-02,
    -7.969352603e-01, 1.196381211e+00,  4.338574037e-02,  -6.785493344e-02, 1.410259604e+00,  -2.260290682e-01, -9.722274728e-03, 5.102458596e-01,
};

const want_out_long = [_]f32{
    -4.553943276e-01, -5.633277893e-01, 7.383038998e-01,  -3.207869530e-01, -6.517444849e-01, -6.767218113e-01, -7.967534661e-02, 1.926034689e-01,
    -6.897137165e-01, 8.721946478e-01,  -3.668348789e-01, -9.760499001e-03, -1.662557602e+00, 5.929524899e-01,  8.873295784e-02,  4.616313577e-01,
    -4.713885784e-01, 2.143594474e-01,  -3.906247318e-01, 7.773377299e-01,  1.523525715e-01,  1.174810529e-02,  -7.962784767e-01, 1.134865403e+00,
    7.983331680e-01,  -3.593831658e-01, 9.570293128e-02,  -7.760450244e-01, 2.182673216e-01,  1.237179041e+00,  -2.000944614e-01, 2.054926455e-01,
    -9.553104639e-03, 1.069602221e-01,  -5.373996496e-01, 3.368344605e-01,  -6.587628126e-01, -8.042276502e-01, 1.646008253e+00,  7.972281575e-01,
    -4.204919338e-01, 5.773332119e-01,  -4.352690279e-01, -1.462326199e-02, -3.169829249e-01, 6.961826682e-01,  -1.424552202e-01, -1.622163951e-01,
    9.276525378e-01,  9.340505600e-01,  4.962640405e-01,  -1.094887376e+00, -4.917014837e-01, 5.988986492e-01,  -4.590899348e-01, -3.032214940e-01,
    -8.970112801e-01, -4.932721853e-01, -2.705907226e-01, 7.538340092e-01,  6.628013849e-01,  -5.008122325e-01, -1.110535562e-01, -2.176987082e-01,
    -2.028550059e-01, -4.281667471e-01, 1.387379467e-01,  4.355028272e-01,  6.378124952e-01,  -1.184786081e+00, 1.243286014e+00,  -1.207405210e+00,
    -1.059387922e+00, 3.689886034e-01,  6.077433825e-01,  -6.856281757e-01, -9.768829942e-01, 2.316141129e-01,  1.217131615e+00,  8.620782495e-01,
    4.966557026e-03,  1.496229410e+00,  2.888579071e-01,  -4.242120683e-02, -8.743497133e-01, -2.257175446e-01, 6.195834875e-01,  5.887422562e-01,
    -8.777964115e-01, 2.294998467e-01,  -4.494813681e-01, -6.669226289e-01, 5.563644171e-01,  1.228839159e-01,  -7.097328901e-01, -1.279392362e+00,
    5.646722391e-02,  -7.086578608e-01, 2.132652849e-01,  -7.069985271e-01, 3.649881184e-01,  9.653115273e-01,  1.455256939e+00,  1.071362138e+00,
    -2.226328552e-01, -1.272730529e-02, -3.648445010e-02, 4.056956470e-01,  -6.291621923e-02, 5.354328156e-01,  1.165279150e-01,  4.548475146e-01,
    1.455044746e+00,  1.461509585e+00,  6.610962152e-01,  -1.085497141e+00, 2.085567713e-01,  -6.283161044e-02, 2.250388861e-01,  3.867471218e-01,
    -5.747659206e-01, -3.788256645e-02, 9.156197309e-02,  3.097820282e-02,  2.678251863e-01,  8.524349332e-02,  -4.226265103e-02, 3.796858490e-01,
    -8.377150297e-01, -1.194503665e+00, -5.629731417e-01, 4.433808923e-01,  -1.125240624e-01, -3.460728824e-01, 1.325809479e+00,  -1.730309844e+00,
    -2.754300833e-01, -7.639172673e-01, -7.779644728e-01, -1.531560421e-01, -1.320008039e-01, -3.148783147e-01, 1.193729758e+00,  2.494102716e-01,
    -1.707107127e-01, -4.890345335e-01, 1.705762744e-01,  -3.161894083e-01, 1.302471280e+00,  -2.898959219e-01, -4.338501394e-01, -2.596236467e-01,
    1.222749501e-01,  5.022647977e-01,  -1.275030375e-01, 1.132150531e+00,  -1.550100803e+00, 9.596720934e-01,  -8.153039217e-02, -1.407132626e+00,
    -1.608142257e-01, -2.758052349e-01, 4.591576457e-01,  -1.322829008e+00, 9.347475767e-01,  1.126273990e+00,  5.239560604e-01,  -1.329994053e-01,
    -8.693709373e-01, -3.436547518e-01, 1.926824450e-01,  -1.054041743e+00, 6.755592227e-01,  7.390933633e-01,  3.269597590e-01,  2.970024943e-01,
    -9.961751103e-01, 1.633495092e+00,  -8.908953667e-01, 1.445166945e+00,  -8.771816492e-01, -4.231261015e-01, -4.166363478e-01, -4.128362834e-01,
    1.466247320e+00,  -2.436845303e-01, -5.973679423e-01, 1.226776719e+00,  -1.935320199e-01, 1.010468483e+00,  -1.259600163e+00, 3.714753091e-01,
    -5.318483114e-01, -4.082702994e-01, -3.897504807e-01, 2.596470416e-01,  -3.075002432e-01, 1.514932871e+00,  6.729187965e-01,  -1.507444859e+00,
    -1.187986851e+00, -1.690075517e+00, 9.093106389e-01,  5.148893595e-01,  -3.516594768e-01, -7.649666667e-01, 7.892125845e-02,  5.225613117e-01,
    -3.871719837e-01, 4.805565774e-01,  5.961455107e-01,  7.074998617e-01,  1.478669763e+00,  -7.575180531e-01, 1.411029845e-01,  -2.838768363e-01,
    9.693339467e-02,  5.429585576e-01,  4.709559977e-01,  8.037014008e-01,  -3.628833294e-01, 1.319081545e+00,  -6.453073621e-01, -2.108957767e-01,
    -3.318047523e-01, -8.703184128e-01, -4.113833308e-01, 7.163095474e-01,  5.861622095e-01,  1.567883641e-01,  -5.081336498e-01, -1.036571622e+00,
    -5.633392334e-01, 1.679288745e+00,  5.104050636e-01,  -4.552299380e-01, -3.437927365e-02, 2.269767523e-01,  -7.880145907e-01, -2.717926502e-01,
    -8.471167088e-01, 5.664520264e-01,  -8.927536011e-02, -3.329460919e-01, -3.787191808e-01, -2.566088736e-02, 1.350393146e-01,  8.852335811e-02,
    1.264268398e+00,  8.626153469e-01,  -1.436573267e-02, 2.840161026e-01,  -2.464152575e-01, 1.363503456e+00,  -7.972986698e-01, -1.080605090e-01,
    7.228484154e-01,  1.591152668e+00,  -1.059140444e+00, 1.023211002e+00,  -2.031533718e+00, 4.375070333e-03,  -2.200110435e+00, 6.727516055e-01,
    4.069191515e-01,  2.839182913e-01,  -7.859103680e-01, 4.248538911e-01,  2.652332187e-01,  -1.167731881e+00, 2.255295813e-01,  -2.931940854e-01,
    -1.135545075e-01, -1.149356484e+00, -2.059898973e-01, 7.516725063e-01,  1.003951579e-01,  -4.507809877e-01, -1.100005627e+00, 3.586055636e-01,
    7.386854887e-01,  1.778993011e-02,  5.140221119e-02,  -6.910796762e-01, 6.070299149e-01,  1.004072785e+00,  1.408424079e-01,  1.502297640e+00,
    -1.848848224e+00, 1.430382490e+00,  -4.472832382e-01, -3.904615045e-01, 3.150154054e-01,  -7.111606002e-02, -8.632518053e-01, 9.191374481e-02,
    -2.236028433e+00, 3.897737861e-01,  8.983505964e-01,  -3.451673687e-01, -8.744648695e-01, -2.126858830e-01, 7.130546570e-01,  -5.154845119e-01,
    -1.000537992e+00, 4.973876476e-02,  -1.019004107e+00, 2.756973505e-01,  -5.575109720e-01, -1.205074489e-01, -1.352199674e+00, 2.013390809e-01,
    2.639998198e-01,  -8.488710523e-01, 1.301988363e+00,  1.674894094e-01,  1.067315817e+00,  -7.804498672e-01, 1.115768194e+00,  -5.856633186e-02,
};

const want_tiles_two = [_]f32{
    1.040084720e+00,  2.199232578e-02,  -2.492562234e-01, 1.897367984e-01,  5.873467922e-01,  -7.447183132e-01, -1.816967964e+00, 4.269607365e-01,
    -6.918072701e-01, -8.948466182e-02, -2.329012752e-01, -9.568235278e-01, -9.228581786e-01, 1.150339365e+00,  -2.157785594e-01, -1.678035855e-01,
    -9.560384154e-01, -7.784602046e-02, 2.331161499e-01,  7.858934999e-02,  -7.470141053e-01, 1.255445778e-01,  -3.568668365e-01, 7.921921015e-01,
    -1.483241558e+00, -6.699945331e-01, -1.120430231e-02, -2.174234390e-02, -4.353726506e-01, -1.224655360e-01, -1.858852029e+00, 8.452600241e-02,
    1.212024450e+00,  -7.029119730e-01, 2.323358655e-01,  6.690084338e-01,  -2.416615486e-01, -6.113281250e-01, 5.839708447e-02,  7.475572228e-01,
    -3.929010332e-01, -2.656797469e-01, -2.577656507e-01, -6.783151627e-02, 3.088421226e-01,  1.475384235e-01,  -3.484110832e-01, -4.480594099e-01,
    -1.161501646e+00, -5.846077204e-01, 4.607072473e-01,  8.179671764e-01,  -2.826720178e-01, 1.407119930e-01,  8.118803501e-01,  6.103347540e-01,
    -1.441138506e+00, -4.389122725e-01, 9.089776278e-01,  7.778948545e-02,  6.026238203e-03,  -4.643417895e-03, 9.921172261e-01,  4.184362888e-01,
    7.533207536e-01,  -2.333716452e-01, 4.517943561e-01,  4.071944952e-01,  -4.206666350e-02, -1.239533305e+00, 1.781802177e-01,  3.933913112e-01,
    9.636613727e-02,  -2.640288472e-01, 1.865123510e-01,  1.581658125e-01,  6.950135231e-01,  -1.725700498e-02, 1.979499757e-01,  -4.312521219e-01,
    -8.475145698e-02, 1.699769646e-01,  -7.812610865e-01, 8.177728653e-01,  -7.447066307e-01, -1.997645795e-01, 4.921361506e-01,  4.053477049e-01,
    -1.150452256e+00, 3.759959340e-02,  4.552408755e-01,  8.589935303e-01,  -2.804705501e-02, 5.272133946e-01,  2.348373234e-01,  -3.259518445e-01,
};
const want_tiles_one = [_]f32{
    2.837202549e-01,  -3.156711459e-01, -3.642664552e-01, 1.215585947e+00,  -9.321925044e-02, 7.428779602e-01,  4.633605480e-02,  -4.712018371e-02,
    6.157320738e-01,  5.756049156e-01,  2.688118219e-01,  3.480191529e-01,  6.224555969e-01,  -2.937676609e-01, 1.957916766e-01,  -9.152129292e-01,
    -1.320678890e-01, 1.588716954e-01,  7.971118689e-01,  -5.572721362e-01, -8.840032816e-01, -4.627908766e-01, -8.567172289e-02, -8.670287132e-01,
    6.770194769e-01,  -8.035678267e-01, -6.235697269e-01, -2.321084142e-01, 1.287577450e-01,  -8.072559237e-01, 4.168096483e-01,  4.045944214e-01,
    -4.220137894e-01, -3.542633653e-01, 4.462438822e-01,  -1.383563280e-01, -2.656203210e-01, 4.015132189e-01,  -4.481234848e-01, -4.237660766e-02,
    -4.322265685e-01, -7.518869638e-01, 5.156469345e-01,  -1.451454163e-01, 9.926627576e-02,  2.780128717e-01,  -4.478089213e-01, -4.477420449e-02,
    -6.201750040e-01, 9.043481946e-02,  -8.415650725e-01, 5.383856595e-02,  -5.735111237e-01, 1.314588547e+00,  -7.833071053e-02, -3.757490218e-01,
    -1.454173326e+00, 3.743608296e-01,  6.969896555e-01,  5.386652946e-01,  9.772792459e-02,  9.576213360e-01,  -8.555498123e-01, 3.341627717e-01,
    -3.397399783e-01, -4.672777057e-01, -6.257847548e-01, 1.678473473e+00,  5.867660046e-01,  -2.249973267e-01, 2.758719921e-01,  -2.585707903e-01,
    4.232019186e-03,  -7.133023143e-01, 6.260649115e-02,  4.794812202e-01,  -6.160066128e-01, -9.089425802e-01, 2.210692316e-02,  3.954517841e-02,
    6.505137682e-01,  9.640445709e-01,  3.544350564e-01,  -6.498370171e-01, -2.204619944e-01, -1.151673079e+00, 9.852990508e-01,  -8.746331930e-01,
    7.263162136e-01,  -3.641290367e-01, 2.754353583e-01,  2.169880271e-01,  7.501083016e-01,  -4.590334892e-01, 3.408668041e-01,  -2.395322323e-01,
};
