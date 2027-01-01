const std = @import("std");
const gemv = @import("../gemv.zig");
const Context = @import("../Context.zig").Context;
const config_mod = @import("Config.zig");
const loader = @import("loader.zig");
const attention = @import("attention.zig");
const syn = @import("synthetic_test.zig");

const State = attention.State;

/// A layer with random weights and the inputs of its tokens.
const Case = struct {
    shape: attention.Shape,
    w: loader.AttentionWeights,
    xs: [][]f32,

    fn make(arena: std.mem.Allocator, hidden: u32, a: config_mod.Attention, seed: u64, x_seed: u64, tokens: usize) !Case {
        const h: u64 = hidden;
        const q_width: u64 = a.qWidth();
        const kv_width: u64 = a.kvWidth();
        const head: u64 = a.head_dim;
        const index: u64 = a.index_head_dim;
        const self: Case = .{
            .shape = .{ .hidden = hidden, .attn = a, .eps = 1e-6 },
            .w = .{
                .q_proj = try syn.matrix(arena, seed, &.{ 2 * q_width, h }, 0.3),
                .k_proj = try syn.matrix(arena, seed + 1, &.{ kv_width, h }, 0.3),
                .v_proj = try syn.matrix(arena, seed + 2, &.{ kv_width, h }, 0.3),
                .o_proj = try syn.matrix(arena, seed + 3, &.{ h, q_width }, 0.15),
                .q_norm = try syn.vec(arena, seed + 4, head, 0.3, 0),
                .k_norm = try syn.vec(arena, seed + 5, head, 0.3, 0),
                .index = .{
                    .qk_proj = try syn.matrix(arena, seed + 6, &.{ a.indexRows(), h }, 0.6),
                    .q_norm = try syn.vec(arena, seed + 7, index, 0.3, 0),
                    .k_norm = try syn.vec(arena, seed + 8, index, 0.3, 0),
                },
            },
            .xs = try arena.alloc([]f32, tokens),
        };
        for (self.xs, 0..) |*x, t| x.* = try syn.vec(arena, x_seed + t, hidden, 1.0, 0);
        return self;
    }
};

const main_shape: config_mod.Attention = .{
    .n_heads = 8,
    .n_kv_heads = 2,
    .head_dim = 32,
    .rope_dim = 8,
    .rope_theta = 10000,
    .index_heads = 4,
    .index_head_dim = 16,
    .index_ratio = 4,
    .index_budget = 16,
};
const odd_shape: config_mod.Attention = .{
    .n_heads = 6,
    .n_kv_heads = 2,
    .head_dim = 20,
    .rope_dim = 6,
    .rope_theta = 1000,
    .index_heads = 3,
    .index_head_dim = 10,
    .index_ratio = 3,
    .index_budget = 12,
};

const max_ctx = 64;

const Runner = struct {
    c: Case,
    exec: *const Context,
    batch: attention.Batch,
    scratch: gemv.BatchScratch,

    fn init(gpa: std.mem.Allocator, exec: *const Context, c: Case, width: usize) !Runner {
        return initCtx(gpa, exec, c, width, max_ctx);
    }

    fn initCtx(gpa: std.mem.Allocator, exec: *const Context, c: Case, width: usize, ctx: usize) !Runner {
        var batch = try attention.Batch.alloc(gpa, c.shape, width, ctx, exec.workers());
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
        try attention.stepRows(self.exec, self.scratch, states, &self.batch, self.c.w, xs[0..tokens.len], outs);
    }

    /// The tokens `first` to `last` of one chat, in calls of at most `per_call` rows.
    fn feed(self: *Runner, state: *State, first: usize, last: usize, per_call: usize, outs: []const []f32) !void {
        var at = first;
        while (at < last) {
            const n = @min(per_call, last - at);
            var rows: [32]*State = undefined;
            var tokens: [32]usize = undefined;
            for (0..n) |i| {
                rows[i] = state;
                tokens[i] = at + i;
            }
            try self.step(rows[0..n], tokens[0..n], outs[at - first ..][0..n]);
            at += n;
        }
    }
};

fn outRows(arena: std.mem.Allocator, n: usize, len: usize) ![][]f32 {
    const rows = try arena.alloc([]f32, n);
    for (rows) |*r| r.* = try arena.alloc(f32, len);
    return rows;
}

fn pick(arena: std.mem.Allocator, rows: []const []const f32, which: []const usize) ![]f32 {
    var all: std.ArrayList(f32) = .empty;
    for (which) |i| try all.appendSlice(arena, rows[i]);
    return all.items;
}

test "sparse attention over a small budget matches numpy" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, 28);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 18);
    defer runner.deinit(gpa);

    var state = try State.alloc(gpa, c.shape, max_ctx, .f32);
    defer state.free(gpa);
    const outs = try outRows(arena, 28, 64);
    try runner.feed(&state, 0, 10, 10, outs);
    try runner.feed(&state, 10, 28, 18, outs[10..]);
    try syn.expectClose(&want_out, try pick(arena, outs, &.{ 5, 19, 20, 23, 24, 27 }));
}

test "sparse attention with a ratio of three and widths off the vector width matches numpy" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 40, odd_shape, 31, 330, 17);
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 6);
    defer runner.deinit(gpa);

    var state = try State.alloc(gpa, c.shape, max_ctx, .f32);
    defer state.free(gpa);
    const outs = try outRows(arena, 17, 40);
    try runner.feed(&state, 0, 17, 6, outs);
    try syn.expectClose(&want_out_odd, try pick(arena, outs, &.{ 4, 11, 14, 16 }));
}

fn expectStatesSame(want: *const State, got: *const State) !void {
    try std.testing.expectEqual(want.len, got.len);
    const a = want.shape.attn;
    const hd: usize = a.head_dim;
    for (0..a.n_kv_heads) |g| {
        try syn.expectSame(want.keys[g * max_ctx * hd ..][0 .. want.len * hd], got.keys[g * max_ctx * hd ..][0 .. got.len * hd]);
        try syn.expectSame(want.values[g * max_ctx * hd ..][0 .. want.len * hd], got.values[g * max_ctx * hd ..][0 .. got.len * hd]);
    }
    const id: usize = a.index_head_dim;
    try syn.expectSame(want.raw[0 .. want.len * id], got.raw[0 .. got.len * id]);
    const blocks = want.len / a.index_ratio;
    try syn.expectSame(want.pooled[0 .. blocks * id], got.pooled[0 .. blocks * id]);
}

test "sparse attention rows together equal rows one at a time, with and without a pool" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, 28);

    var want_outs: [][]f32 = undefined;
    var want_states: [2]State = undefined;
    for (0..4) |mode| {
        var rig = try syn.Rig.init(gpa, if (mode % 2 == 0) 0 else 3);
        defer rig.deinit(gpa);
        var runner = try Runner.init(gpa, &rig.exec, c, 32);
        defer runner.deinit(gpa);
        var a = try State.alloc(gpa, c.shape, max_ctx, .f32);
        defer a.free(gpa);
        var b = try State.alloc(gpa, c.shape, max_ctx, .f32);
        defer b.free(gpa);

        // The chat `a` reads tokens 0 to 21 and the chat `b` reads tokens 6 to 20.
        const outs = try outRows(arena, 22 + 15, 64);
        if (mode < 2) {
            var rows: [32]*State = undefined;
            var tokens: [32]usize = undefined;
            // First call: 17 tokens of `a` and the first 15 of `b`.
            for (0..17) |i| {
                rows[i] = &a;
                tokens[i] = i;
            }
            for (0..15) |i| {
                rows[17 + i] = &b;
                tokens[17 + i] = 6 + i;
            }
            if (mode == 0) {
                try runner.step(rows[0..32], tokens[0..32], outs[0..32]);
            } else {
                try runner.step(rows[0..10], tokens[0..10], outs[0..10]);
                try runner.step(rows[10..32], tokens[10..32], outs[10..32]);
            }
            for (17..22) |i| {
                rows[i - 17] = &a;
                tokens[i - 17] = i;
            }
            try runner.step(rows[0..5], tokens[0..5], outs[32..37]);
        } else {
            for (0..17) |i| try runner.step(&.{&a}, &.{i}, outs[i..][0..1]);
            for (0..15) |i| try runner.step(&.{&b}, &.{6 + i}, outs[17 + i ..][0..1]);
            for (17..22) |i| try runner.step(&.{&a}, &.{i}, outs[32 + i - 17 ..][0..1]);
        }
        if (mode == 0) {
            want_outs = outs;
            want_states[0] = try State.alloc(arena, c.shape, max_ctx, .f32);
            want_states[1] = try State.alloc(arena, c.shape, max_ctx, .f32);
            want_states[0].copyFrom(&a);
            want_states[1].copyFrom(&b);
        } else {
            for (want_outs, outs) |w, g| try syn.expectSame(w, g);
            try expectStatesSame(&want_states[0], &a);
            try expectStatesSame(&want_states[1], &b);
        }
    }
}

test "sparse attention after truncate gives the outputs of the first run" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, 28);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    var state = try State.alloc(gpa, c.shape, max_ctx, .f32);
    defer state.free(gpa);
    const first = try outRows(arena, 28, 64);
    try runner.feed(&state, 0, 28, 8, first);

    // A cut inside a block, on a block edge, over the budget and under it.
    for ([_]usize{ 25, 24, 21, 19, 17, 6 }) |cut| {
        state.truncate(cut);
        const again = try outRows(arena, 28 - cut, 64);
        try runner.feed(&state, cut, 28, 5, again);
        for (first[cut..], again) |w, g| try syn.expectSame(w, g);
    }
}

test "sparse attention copy gives a chat that goes on the same way" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, 28);
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    var a = try State.alloc(gpa, c.shape, max_ctx, .f32);
    defer a.free(gpa);
    var b = try State.alloc(gpa, c.shape, max_ctx, .f32);
    defer b.free(gpa);
    const head = try outRows(arena, 14, 64);
    try runner.feed(&a, 0, 14, 7, head);
    b.copyFrom(&a);
    const rest_a = try outRows(arena, 14, 64);
    const rest_b = try outRows(arena, 14, 64);
    try runner.feed(&a, 14, 28, 7, rest_a);
    try runner.feed(&b, 14, 28, 7, rest_b);
    for (rest_a, rest_b) |w, g| try syn.expectSame(w, g);
    try expectStatesSame(&a, &b);
}

test "sparse attention refuses a call that does not fit and leaves the cache as it was" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, 8);
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);
    var runner = try Runner.init(gpa, &rig.exec, c, 8);
    defer runner.deinit(gpa);

    var state = try State.alloc(gpa, c.shape, 6, .f32);
    defer state.free(gpa);
    const outs = try outRows(arena, 8, 64);
    try std.testing.expectError(error.Full, runner.feed(&state, 0, 8, 8, outs));
    try std.testing.expectEqual(@as(usize, 0), state.len);
}

/// Largest difference relative to the largest value of `want`.
fn maxRelative(want: []const []f32, got: []const []f32) f32 {
    var peak: f32 = 0;
    var worst: f32 = 0;
    for (want, got) |w, g| for (w, g) |a, b| {
        peak = @max(peak, @abs(a));
        worst = @max(worst, @abs(a - b));
    };
    return worst / peak;
}

const long_ctx = 512;
const long_tokens = 300;

test "a long chat in pieces gives the same rows together or one at a time" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, long_tokens);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.initCtx(gpa, &rig.exec, c, 32, long_ctx);
    defer runner.deinit(gpa);

    var one = try State.alloc(gpa, c.shape, long_ctx, .f32);
    defer one.free(gpa);
    var many = try State.alloc(gpa, c.shape, long_ctx, .f32);
    defer many.free(gpa);
    const want = try outRows(arena, long_tokens, 64);
    const got = try outRows(arena, long_tokens, 64);
    try runner.feed(&one, 0, long_tokens, 1, want);
    try runner.feed(&many, 0, 120, 32, got);
    try runner.feed(&many, 120, long_tokens, 5, got[120..]);
    try std.testing.expect(maxRelative(want, got) < 2e-5);
}

test "keys and values in bf16 stay near the f32 result" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const c = try Case.make(arena, 64, main_shape, 1, 300, long_tokens);
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var runner = try Runner.initCtx(gpa, &rig.exec, c, 32, long_ctx);
    defer runner.deinit(gpa);

    var wide = try State.alloc(gpa, c.shape, long_ctx, .f32);
    defer wide.free(gpa);
    var narrow = try State.alloc(gpa, c.shape, long_ctx, .bf16);
    defer narrow.free(gpa);
    const want = try outRows(arena, long_tokens, 64);
    const got = try outRows(arena, long_tokens, 64);
    try runner.feed(&wide, 0, long_tokens, 32, want);
    try runner.feed(&narrow, 0, long_tokens, 32, got);
    const worst = maxRelative(want, got);
    std.debug.print("bf16 worst relative difference {e}\n", .{worst});
    try std.testing.expect(worst < 4e-3);
    try std.testing.expect(worst > 0);
}

const want_out = [_]f32{
    9.115798771e-02,  -4.165332019e-02, 6.957447529e-02,  -6.623051167e-01, 6.681568027e-01,  -1.318964362e-01, 2.550433576e-01,  1.060481742e-01,
    1.843974590e-01,  -2.735421956e-01, 9.710760117e-01,  2.536703348e-01,  -4.774789810e-01, -4.908841848e-01, 2.824959457e-01,  1.181392819e-01,
    -5.365223885e-01, -3.767633438e-01, 3.724308312e-01,  -1.355534643e-01, -8.627331257e-01, 5.653927326e-01,  2.142914981e-01,  -3.781241179e-01,
    -3.196071386e-01, -4.036669135e-01, 5.022376776e-02,  -7.183139920e-01, -4.640031457e-01, 4.487261176e-03,  2.118894458e-01,  3.971989751e-01,
    9.708509594e-02,  1.689444184e-01,  -1.338276565e-01, -1.566298306e-01, 4.463459253e-01,  1.685873568e-01,  4.992921054e-01,  1.917750239e-01,
    4.113994241e-01,  -4.218007922e-01, 4.921340346e-01,  3.093284965e-01,  1.585082412e-01,  1.453248262e-01,  -1.257006824e-01, 2.725077271e-01,
    -7.065863609e-01, 5.061139166e-02,  2.199160010e-01,  5.477507114e-01,  2.449876666e-01,  6.035115123e-01,  2.359473407e-01,  -9.396536946e-01,
    -5.385787487e-01, -6.731107831e-02, 1.338943839e-03,  1.838252991e-01,  -1.159285605e-01, -2.876883447e-01, -8.105316162e-01, 9.250729084e-01,
    -1.017548889e-01, 2.264810354e-02,  6.039449573e-02,  -4.863630235e-02, -2.975857072e-02, -2.162337154e-01, -5.148315430e-02, -7.607711852e-02,
    -3.742556646e-02, 3.358477950e-01,  4.485731721e-01,  1.868301332e-01,  -8.736574650e-02, -2.240131199e-01, 1.811590046e-02,  2.668935359e-01,
    -3.518040478e-02, -1.827387512e-01, 8.139532804e-02,  1.071138829e-01,  -1.428927779e-01, -2.024287283e-01, -1.540680230e-01, -2.645010054e-01,
    2.902574837e-01,  3.812304735e-01,  -4.402874410e-02, 5.550140142e-02,  -1.445043087e-01, -2.440612018e-02, 1.473960280e-01,  1.430512667e-01,
    -1.239804327e-01, -7.775709033e-02, -6.953497231e-02, -1.344670653e-01, 1.096178591e-02,  3.113707304e-01,  -1.382775307e-01, -3.722734749e-02,
    4.363849461e-01,  -3.706167638e-02, 5.623300001e-02,  -2.141560614e-01, 1.306006461e-01,  4.109166563e-02,  -2.835644186e-01, 3.023416996e-01,
    -1.522753090e-01, -3.957255185e-02, 3.409081697e-02,  -2.342197150e-01, 2.677746415e-01,  2.241299003e-01,  6.117615849e-02,  -4.021439552e-01,
    -3.419736773e-02, 1.605014503e-01,  -3.574138880e-01, -1.428784728e-01, 9.628687799e-02,  2.452647388e-01,  -2.148226351e-01, 2.211923897e-01,
    3.683020771e-01,  2.543436885e-01,  5.629004911e-03,  1.121999323e-01,  -2.830548584e-02, -5.575104952e-01, -1.668662876e-01, 9.751074016e-02,
    -1.396608055e-01, 3.661051393e-01,  -3.352118656e-02, 2.325506508e-01,  1.011966988e-01,  2.979649603e-02,  8.662115037e-02,  3.537597656e-01,
    1.842308491e-01,  5.466488004e-02,  1.398292780e-01,  7.113754749e-03,  -1.801857054e-01, 3.761513531e-02,  -1.750090271e-01, 7.369853556e-02,
    5.657893419e-02,  9.003487229e-02,  -9.625457972e-02, 1.737391949e-01,  -2.611336485e-02, -2.226116657e-01, 1.365274489e-01,  -2.732932568e-02,
    2.773929387e-02,  -1.060121506e-02, -2.676027417e-01, 2.734499872e-01,  -9.848436713e-02, 3.050937317e-02,  -1.421560347e-02, 6.498340517e-02,
    4.607266784e-01,  -1.358955204e-01, -1.055082232e-01, 1.812657267e-01,  1.813928187e-01,  8.321866393e-02,  -1.121250540e-01, 2.547244132e-01,
    1.713754535e-01,  -2.705961764e-01, 8.391936868e-02,  1.764882803e-01,  -2.151837200e-02, 1.390810162e-01,  6.941075623e-02,  -3.349120617e-01,
    -1.087197438e-01, 1.470684558e-01,  2.106775716e-02,  -9.856216609e-02, -1.235052198e-01, 2.219499201e-01,  2.229024470e-02,  2.715153620e-02,
    -1.215801910e-01, 1.432938576e-01,  -1.194548309e-01, -1.042676717e-02, -1.414428651e-01, -2.010505497e-01, 1.885547191e-01,  3.774013817e-01,
    -2.751123309e-01, 4.512754083e-02,  -2.028431445e-01, -2.775002122e-01, -5.742467195e-02, 1.039442569e-01,  4.425425828e-02,  3.122840226e-01,
    6.292116642e-02,  1.279143840e-01,  -1.068024710e-01, -1.438941061e-01, -2.051523477e-01, 1.490387321e-01,  -3.457852080e-02, 1.044511795e-03,
    4.167032838e-01,  2.007556409e-01,  1.158886924e-01,  -1.263609231e-01, 1.396875679e-01,  4.224875271e-01,  1.499193460e-01,  1.984364390e-01,
    -6.495585293e-02, -5.820690095e-02, 3.385220468e-01,  2.147325426e-01,  -1.104115248e-01, 1.508975029e-01,  -2.879489958e-01, 2.583273649e-01,
    1.415433586e-01,  -2.801332176e-01, -1.538532674e-01, -3.759820014e-02, 9.247125685e-02,  -5.687607080e-02, -1.136716381e-01, -1.972602457e-01,
    -1.786401421e-01, 2.632475793e-01,  -5.295073986e-02, 1.161682755e-01,  -1.255248785e-01, 4.439182878e-01,  2.808853984e-01,  -1.708922386e-01,
    -1.649453789e-01, -8.939111233e-02, 6.459698081e-03,  -4.089202285e-01, 2.646053135e-01,  8.071497828e-02,  3.663845658e-01,  4.009500146e-02,
    1.393886209e-01,  2.707359493e-01,  -9.921386838e-02, -7.629166543e-02, 3.991519809e-01,  -3.367608190e-01, -6.296895146e-01, -3.981894255e-02,
    -2.376593202e-01, 7.234994322e-02,  -4.252672195e-02, 2.706640661e-01,  -3.247144818e-01, -7.758265734e-02, 1.842740625e-01,  1.770326942e-01,
    5.738960207e-02,  2.993236482e-01,  2.586736679e-01,  2.611752152e-01,  -2.246661782e-01, 4.596769214e-01,  -2.088990808e-02, 3.510418236e-01,
    -4.786858708e-02, -1.561867297e-01, 1.553125232e-01,  9.545850754e-02,  9.064955264e-02,  -8.237802982e-02, 2.283464521e-01,  -3.509347141e-01,
    -1.127940118e-01, 3.479982018e-01,  3.071562946e-02,  9.664729238e-03,  -8.566112071e-02, 5.464585871e-02,  -5.599821731e-02, 1.491654366e-01,
    1.084098816e-01,  -1.862483174e-01, 2.837902308e-01,  2.773546576e-01,  -9.541817755e-02, -6.004486233e-02, -2.843923569e-01, -1.408226788e-01,
    -1.654645801e-01, -1.304745972e-01, -1.402779222e-01, -1.843064725e-01, -5.433745310e-02, -1.203079373e-01, 2.002468407e-01,  -2.851118147e-01,
    -3.851515353e-01, 2.010383457e-01,  -1.229060516e-01, 8.237294108e-02,  -1.747693419e-01, 1.873803735e-01,  -2.923359871e-01, -8.359286934e-02,
    -3.081419468e-01, -1.118223742e-01, 4.556783289e-02,  1.944840252e-01,  7.691087574e-02,  -4.006659985e-01, -1.279289722e-01, 1.068504900e-01,
    1.424976587e-01,  -7.762826234e-02, -2.626664042e-01, 1.651830226e-01,  -2.386576831e-01, -3.081512451e-01, -2.142945975e-01, 2.804532647e-01,
    1.156022549e-01,  -8.632749319e-02, 2.359210849e-01,  -1.119714677e-01, -1.683716774e-01, 1.500816047e-01,  3.979354799e-01,  -6.250912696e-02,
    2.605755031e-01,  -3.035038114e-01, 2.383122742e-01,  -1.025850475e-01, 1.866915822e-01,  3.738911152e-01,  1.318672299e-01,  1.791305691e-01,
    -1.218235567e-01, -1.192135736e-01, 1.832802594e-01,  6.353971362e-02,  1.853307188e-01,  1.960223615e-01,  7.180988789e-02,  -3.825843334e-03,
    -1.364200115e-01, -1.883580089e-01, 2.870931625e-01,  6.336520612e-02,  -2.201473415e-01, 1.853041351e-01,  5.726570264e-02,  -5.752599239e-01,
    -1.544349939e-01, 1.146267354e-01,  -1.189973503e-01, -1.864803135e-01, -2.525586784e-01, -2.790907621e-01, 2.929685116e-01,  -5.645885319e-02,
    -1.159807965e-01, 2.937971950e-01,  5.468675494e-02,  -8.365745842e-02, 2.244240493e-01,  3.260778487e-01,  6.453679502e-02,  1.175141335e-02,
};
const want_out_odd = [_]f32{
    3.423877358e-01, 1.888849214e-02,  -1.515404284e-01, 2.118025571e-01,  -1.466783136e-01, -1.042994335e-01, -1.692220867e-01, 5.569836497e-02,
    5.103407800e-02, 2.086118460e-01,  -1.687851250e-01, -7.077176869e-02, 2.287062258e-01,  2.453969121e-01,  2.759506553e-02,  3.940373659e-02,
    1.786751747e-01, 1.676574945e-01,  -1.117528602e-02, 7.587166131e-02,  -7.319977880e-02, -3.187356293e-01, -8.361323923e-02, 2.215138227e-01,
    2.870556414e-01, 7.386630774e-02,  2.127989084e-01,  -1.023742408e-01, -7.842292637e-02, -6.411173940e-02, 1.761718541e-01,  -1.286314055e-02,
    1.652357727e-02, -1.319825277e-02, 1.951090097e-01,  -1.447827369e-01, 9.989663959e-03,  2.355034649e-01,  -2.317124419e-02, 2.627655119e-02,
    1.517175585e-01, 1.410023421e-01,  8.758614957e-02,  6.052334607e-02,  9.857010096e-02,  3.178399205e-01,  -1.476690024e-01, 8.326683193e-02,
    1.073855907e-02, 2.629480362e-01,  5.707041919e-02,  1.585889310e-01,  -4.713978618e-02, 2.248905897e-01,  -1.482958943e-01, -1.227265000e-01,
    1.927782297e-01, 1.413468644e-02,  -1.021196246e-01, -2.086425722e-01, -1.202858537e-01, -1.333634257e-01, 1.406778693e-01,  -2.500672638e-01,
    1.291500330e-01, -2.480335906e-02, -1.907212883e-01, 1.270229369e-02,  -6.637521088e-02, 3.162119538e-02,  1.324345767e-01,  -6.387283653e-02,
    1.369734704e-01, 1.169463992e-01,  2.981919795e-02,  2.885220014e-02,  -6.835944206e-02, -1.765802503e-03, -1.326627582e-01, 1.485522240e-01,
    2.918654680e-01, 1.094979718e-01,  6.590478867e-02,  2.451180369e-01,  3.802098706e-02,  1.201514155e-02,  9.141987562e-02,  2.602395415e-01,
    8.301988989e-02, 1.302573681e-01,  -2.182076573e-01, -5.905976146e-02, 7.752485573e-02,  1.689554900e-01,  -1.189451888e-01, 5.201202631e-02,
    1.385099441e-01, -6.563590467e-02, -4.315722734e-03, -1.959070563e-01, 1.365005076e-01,  -1.140881628e-01, 8.584689349e-02,  -1.421573851e-02,
    1.437390223e-02, -7.847549021e-02, -7.796893269e-02, 1.798225343e-01,  1.515882462e-01,  1.677526981e-01,  1.388487667e-01,  5.450528860e-02,
    3.968336433e-02, 5.321346968e-02,  2.649598718e-01,  -3.998653963e-02, 1.240889728e-02,  -7.855112851e-02, -1.058952659e-01, 4.130262136e-02,
    3.323839977e-03, 8.598499000e-02,  3.495734930e-02,  -4.404552653e-02, 1.908098608e-01,  6.814675033e-02,  -1.416407079e-01, 1.423197836e-01,
    1.995277032e-02, 2.227014750e-01,  4.460184276e-02,  7.553856075e-02,  5.376444012e-02,  8.535981178e-02,  -1.160648838e-01, -7.119773328e-02,
    3.072214127e-02, 4.684444144e-02,  7.698886096e-02,  -2.382548153e-01, -1.618918329e-01, 1.954876631e-02,  -9.918059409e-02, -1.146222502e-01,
    6.759284437e-02, 1.699067652e-04,  -6.721912324e-02, 1.120756939e-02,  -6.777592748e-02, -2.222230136e-01, 6.883218884e-02,  -4.514567554e-03,
    2.130631506e-01, 6.477875262e-02,  1.160463914e-01,  -1.389157176e-01, -1.162699908e-01, 8.981613070e-02,  -5.879390612e-02, 2.336915582e-01,
};
