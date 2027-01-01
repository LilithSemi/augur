const std = @import("std");
const gemv = @import("../gemv.zig");
const Context = @import("../Context.zig").Context;
const config_mod = @import("Config.zig");
const loader = @import("loader.zig");
const experts = @import("experts.zig");
const syn = @import("synthetic_test.zig");
const card_hyper = @import("card_hyper.zig");
const kernel = @import("kernel.zig");
const Tensor = @import("augur-weights").Tensor;

const shape: experts.Shape = .{
    .hidden = 64,
    .experts = .{ .count = 16, .per_token = 3, .hidden = 24, .shared_hidden = 24 },
};
const rows = 6;

const Case = struct {
    w: loader.ExpertsWeights,
    xs: [rows][]f32,

    fn make(arena: std.mem.Allocator) !Case {
        var self: Case = .{
            .w = .{
                .router = try syn.matrix(arena, 1, &.{ 16, 64 }, 0.8),
                .gate_up = try syn.matrix(arena, 2, &.{ 16, 48, 64 }, 0.2),
                .down = try syn.matrix(arena, 3, &.{ 16, 64, 24 }, 0.3),
                .shared_gate = try syn.matrix(arena, 4, &.{ 24, 64 }, 0.25),
                .shared_up = try syn.matrix(arena, 5, &.{ 24, 64 }, 0.25),
                .shared_down = try syn.matrix(arena, 6, &.{ 64, 24 }, 0.3),
                .shared_scale = try syn.vec(arena, 7, 64, 0.5, 0),
                .expert_hidden = 24,
                .half_dims = .{ 24, 64 },
            },
            .xs = undefined,
        };
        for (&self.xs, 0..) |*x, t| x.* = try syn.vec(arena, 400 + t, 64, 1.0, 0);
        return self;
    }
};

/// Runs rows `first` to `first + count` in one call and copies the outputs to `out`.
fn compute(gpa: std.mem.Allocator, exec: *const Context, c: *const Case, first: usize, count: usize, out: *[rows][64]f32) !void {
    var batch = try experts.Batch.alloc(gpa, shape, rows);
    defer batch.free(gpa);
    const scratch = try gemv.BatchScratch.alloc(gpa, exec, rows, shape.scratchCols());
    defer scratch.free(gpa);
    var xs: [rows][]const f32 = undefined;
    var outs: [rows][]f32 = undefined;
    for (0..count) |i| {
        xs[i] = c.xs[first + i];
        outs[i] = &out[first + i];
    }
    try experts.stepRows(exec, scratch, &batch, &c.w, xs[0..count], outs[0..count]);
}

fn flat(out: *const [rows][64]f32) [rows * 64]f32 {
    var all: [rows * 64]f32 = undefined;
    for (out, 0..) |row, t| @memcpy(all[t * 64 ..][0..64], &row);
    return all;
}

test "experts match numpy for rows that share experts" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const c = try Case.make(arena_state.allocator());
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var out: [rows][64]f32 = undefined;
    try compute(gpa, &rig.exec, &c, 0, rows, &out);
    try syn.expectClose(&want_out, &flat(&out));
}

test "experts rows together equal rows one at a time, with and without a pool" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const c = try Case.make(arena_state.allocator());
    var plain = try syn.Rig.init(gpa, 0);
    defer plain.deinit(gpa);
    var pooled = try syn.Rig.init(gpa, 3);
    defer pooled.deinit(gpa);

    var together: [rows][64]f32 = undefined;
    try compute(gpa, &plain.exec, &c, 0, rows, &together);
    var parallel: [rows][64]f32 = undefined;
    try compute(gpa, &pooled.exec, &c, 0, rows, &parallel);
    var single: [rows][64]f32 = undefined;
    var single_pooled: [rows][64]f32 = undefined;
    for (0..rows) |t| {
        try compute(gpa, &plain.exec, &c, t, 1, &single);
        try compute(gpa, &pooled.exec, &c, t, 1, &single_pooled);
    }
    for (0..rows) |t| {
        try syn.expectSame(&together[t], &parallel[t]);
        try syn.expectSame(&together[t], &single[t]);
        try syn.expectSame(&together[t], &single_pooled[t]);
    }
}

fn product(m: Tensor, x: []const f32, out: []f32) void {
    for (out, 0..) |*o, i| o.* = kernel.dotBf16(m.data[i * x.len * 2 ..][0 .. x.len * 2], x);
}

/// The router scores of rows, for a test that stands in for the cards.
pub fn routeOnHost(w: *const loader.ExpertsWeights, xs: []const []const f32, scores: []const []f32) !void {
    if (scores.len != xs.len) return error.Malformed;
    for (scores, xs) |s, x| product(w.router, x, s);
}

/// The sums of the experts as the cards give them. It refuses a row that has a slot twice, and counts
/// that each row has all its slots.
pub fn sumOnHost(w: *const loader.ExpertsWeights, xs: []const []const f32, todo: card_hyper.Sums) !void {
    if (todo.outs.len != xs.len or todo.weights.len != xs.len) return error.Malformed;
    const inner: usize = @intCast(@max(w.expert_hidden, w.shared_gate.dims[0]));
    var buffer: [2][64]f32 = undefined;
    var result: [64]f32 = undefined;
    var seen: [256]u32 = @splat(0);
    for (todo.outs) |out| @memset(out, 0);
    for (todo.groups) |g| for (g.members) |m| {
        const bit = @as(u32, 1) << @intCast(m.slot);
        if (seen[m.token] & bit != 0) return error.Malformed;
        seen[m.token] |= bit;
        const shared = g.expert == w.gate_up.dims[0];
        const view = if (shared) null else w.expert(g.expert);
        const gate = if (view) |v| v.gate else w.shared_gate;
        const up = if (view) |v| v.up else w.shared_up;
        const down = if (view) |v| v.down else w.shared_down;
        const rows_of: usize = @intCast(gate.dims[0]);
        if (rows_of > inner) return error.Malformed;
        const x = xs[m.token];
        product(gate, x, buffer[0][0..rows_of]);
        product(up, x, buffer[1][0..rows_of]);
        for (buffer[0][0..rows_of], buffer[1][0..rows_of]) |*a, b| a.* = kernel.silu(a.*) * b;
        product(down, buffer[0][0..rows_of], result[0..x.len]);
        for (todo.outs[m.token], result[0..x.len]) |*o, y| o.* += todo.weights[m.token][m.slot] * y;
    };
    for (seen[0..xs.len], todo.weights) |bits, list| if (bits != (@as(u32, 1) << @intCast(list.len)) - 1) return error.Malformed;
}

/// Stands in for the cards with the block inputs of a slab.
const Inputs = struct {
    xs: []const []const f32,
    sums: usize = 0,

    const functions: card_hyper.Experts = .{ .route = route, .dot = dot, .sum = sum };
    const table: card_hyper.CardHyper.VTable = .{ .open = undefined, .step = undefined, .close = undefined, .experts = &functions };

    fn handle(self: *Inputs) card_hyper.CardHyper {
        return .{ .ctx = self, .vtable = &table, .most_rows = 256 };
    }

    fn route(ctx: *anyopaque, _: *const Context, w: *const loader.ExpertsWeights, scores: []const []f32) card_hyper.Error!void {
        const self: *Inputs = @ptrCast(@alignCast(ctx));
        return routeOnHost(w, self.xs, scores);
    }

    fn dot(ctx: *anyopaque, row: usize, with: []const f32) f32 {
        const self: *Inputs = @ptrCast(@alignCast(ctx));
        return kernel.dot(with, self.xs[row]);
    }

    fn sum(ctx: *anyopaque, _: *const Context, todo: card_hyper.Sums) card_hyper.Error!void {
        const self: *Inputs = @ptrCast(@alignCast(ctx));
        self.sums += 1;
        return sumOnHost(todo.w, self.xs, todo);
    }
};

test "a slab with its inputs on the cards has the choices and the sums of the host" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const wide: experts.Shape = .{ .hidden = 64, .experts = .{ .count = 40, .per_token = 10, .hidden = 24, .shared_hidden = 24 } };
    var w: loader.ExpertsWeights = .{
        .router = try syn.matrix(arena, 11, &.{ 40, 64 }, 0.8),
        .gate_up = try syn.matrix(arena, 12, &.{ 40, 48, 64 }, 0.2),
        .down = try syn.matrix(arena, 13, &.{ 40, 64, 24 }, 0.3),
        .shared_gate = try syn.matrix(arena, 14, &.{ 24, 64 }, 0.25),
        .shared_up = try syn.matrix(arena, 15, &.{ 24, 64 }, 0.25),
        .shared_down = try syn.matrix(arena, 16, &.{ 64, 24 }, 0.3),
        .shared_scale = try syn.vec(arena, 17, 64, 0.5, 0),
        .expert_hidden = 24,
        .half_dims = .{ 24, 64 },
    };
    const level = try syn.matrix(arena, 11, &.{ 40, 64 }, 0);
    const scores = w.router;
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    const scratch = try gemv.BatchScratch.alloc(gpa, &rig.exec, 32, wide.scratchCols());
    defer scratch.free(gpa);
    var host = try experts.Batch.alloc(gpa, wide, 256);
    defer host.free(gpa);
    var cards = try experts.Batch.alloc(gpa, wide, 256);
    defer cards.free(gpa);
    var slab = try experts.SlabBatch.alloc(gpa, wide, 256);
    defer slab.free(gpa);
    var detailed = [_]experts.Counts{.{ .call = 1 }};
    slab.counts = &detailed;
    var census: experts.Census = .{};
    var plain: experts.Census = .{};
    cards.census = &census;
    host.census = &plain;
    const xs = try arena.alloc([]const f32, 256);
    const want = try arena.alloc([]f32, 256);
    const got = try arena.alloc([]f32, 256);
    for (xs, want, got, 0..) |*x, *a, *b, t| {
        x.* = try syn.vec(arena, 900 + t, 64, 1.0, 0);
        a.* = try arena.alloc(f32, 64);
        b.* = try arena.alloc(f32, 64);
    }
    // With a router of zeros all experts have one score, and the first ones win.
    for ([_]usize{ 256, 100, 33, 40 }, [_]Tensor{ scores, scores, scores, level }, 0..) |n, router, call| {
        w.router = router;
        var inputs: Inputs = .{ .xs = xs[0..n] };
        try experts.stepRows(&rig.exec, scratch, &host, &w, xs[0..n], want[0..n]);
        for (got[0..n]) |row| @memset(row, std.math.nan(f32));
        try experts.stepCards(&rig.exec, &cards, &slab, inputs.handle(), &w, got[0..n]);
        try std.testing.expectEqual(@as(usize, 1), inputs.sums);
        for (host.choices[0..n], cards.choices[0..n], want[0..n], got[0..n]) |a, b, y, z| {
            for (a, b, 0..) |c, d, k| {
                try std.testing.expectEqual(c.id, d.id);
                try std.testing.expectApproxEqRel(c.weight, d.weight, 3e-6);
                if (call == 3) try std.testing.expectEqual(k, d.id);
            }
            try syn.expectClose(y, z);
        }
    }
    try std.testing.expectEqualSlices(experts.Census.Entry, plain.entries[0..4], census.entries[0..4]);
    try std.testing.expectEqual(@as(u32, 40), detailed[0].experts);
    var counted: [40]u16 = @splat(0);
    w.router = scores;
    try experts.stepRows(&rig.exec, scratch, &host, &w, xs[0..100], want[0..100]);
    for (host.choices[0..100]) |list| for (list) |c| {
        counted[c.id] += 1;
    };
    try std.testing.expectEqualSlices(u16, &counted, detailed[0].rows[0..40]);
    for (slab.spent) |ns| try std.testing.expect(ns != 0);
    // Without the functions of the cards the call is refused.
    const without: card_hyper.CardHyper.VTable = .{ .open = undefined, .step = undefined, .close = undefined };
    var inputs: Inputs = .{ .xs = xs };
    try std.testing.expectError(error.Malformed, experts.stepCards(&rig.exec, &cards, &slab, .{ .ctx = &inputs, .vtable = &without, .most_rows = 256 }, &w, got));
}

const want_out = [_]f32{
    8.831833303e-02,  2.769468725e-02,  -4.194614291e-02, -5.768742040e-02, -1.474537551e-01, -4.256020486e-02, -5.602077022e-02, -6.386282295e-02,
    1.666880585e-02,  6.135451421e-02,  -1.402665973e-01, 2.560016513e-01,  2.248199098e-02,  -1.379211247e-02, 7.992918789e-02,  9.455846250e-02,
    -1.856549829e-02, -3.150461242e-02, 9.229443967e-02,  3.244552761e-02,  -1.109780744e-01, -1.279793084e-01, -2.030971646e-02, 1.429019570e-01,
    -7.120816410e-02, -1.793481037e-02, -1.407820731e-01, -2.211247385e-02, -5.218628049e-02, -5.352813751e-02, 3.308937550e-01,  3.559832275e-02,
    -1.406583488e-01, -1.385164857e-01, -1.017210633e-02, 7.700757682e-02,  8.457842469e-02,  -5.200996250e-02, -5.956711248e-02, 1.343920380e-01,
    1.385016739e-02,  1.862389222e-02,  -3.028080799e-02, -1.530276239e-02, 6.164233387e-02,  4.788846523e-02,  -7.725529373e-02, -8.309857547e-02,
    1.713229157e-02,  -1.389707774e-01, 1.113280952e-01,  -4.953337088e-02, 2.030256689e-01,  -4.619707912e-02, -8.477706462e-02, -1.061150134e-01,
    -2.304519117e-01, -5.145020783e-03, 6.009265780e-02,  1.782532781e-01,  -7.501868904e-02, 5.208250508e-02,  -6.039440632e-02, 1.330463141e-01,
    1.384779662e-01,  3.019335121e-02,  1.932106614e-01,  3.399085701e-01,  1.429048181e-01,  -8.903568238e-02, 1.435477138e-01,  2.733209729e-02,
    1.017127112e-01,  -1.777825877e-02, -5.267693400e-01, 3.318575621e-01,  1.278678775e-01,  -1.089620739e-01, -2.892041802e-01, -2.487575859e-01,
    1.674000025e-01,  -3.630149662e-01, 1.740686446e-01,  -1.126845032e-01, 2.293827683e-01,  -1.306804419e-01, 1.509940177e-01,  7.447072864e-02,
    1.823494285e-01,  4.392104149e-01,  2.948951423e-01,  3.830695152e-01,  4.206331074e-01,  2.931274772e-01,  -2.165455371e-01, -2.179318517e-01,
    4.168846011e-01,  1.038896888e-01,  -2.725819349e-01, 4.263718128e-01,  -3.789200634e-02, -9.399278462e-02, -3.694561422e-01, 3.002792299e-01,
    3.930145204e-01,  3.506681323e-01,  4.820888117e-02,  3.836668730e-01,  6.089853868e-02,  2.381177843e-01,  8.485139161e-02,  -4.831839725e-02,
    2.620595992e-01,  -2.402701080e-01, -2.544744611e-01, -9.904639423e-02, 2.112542093e-01,  2.975416183e-01,  5.164015293e-02,  3.958538771e-01,
    -1.828937829e-01, -3.078613877e-01, 3.025476336e-01,  -4.370977581e-01, 4.930336773e-01,  -1.489392221e-01, -1.741389334e-01, -2.353452444e-01,
    -3.140767664e-02, -2.540308610e-02, -8.219106495e-02, 5.819388479e-02,  -3.495123610e-02, -7.129421830e-02, 2.113819867e-02,  -1.101744026e-01,
    1.101831533e-02,  -8.095251024e-02, 1.033217162e-01,  6.526194513e-02,  8.296713978e-02,  -1.209789217e-01, -7.798461616e-02, -5.177430809e-02,
    -3.937786445e-02, 5.066950619e-02,  -2.804120257e-02, -3.518901765e-02, 1.962362826e-01,  3.864088282e-02,  -8.841380477e-02, 9.232095629e-02,
    -1.400470436e-01, -9.967844933e-03, 1.207564175e-01,  -8.627873659e-02, 4.298766702e-02,  7.469198853e-02,  -1.574528217e-02, 8.024935424e-02,
    -6.618266553e-02, -2.455467358e-02, 1.258898675e-01,  -4.377146810e-02, 1.881075054e-01,  4.792382568e-02,  -3.690682724e-02, -1.485958137e-02,
    -1.421876103e-01, -1.941899303e-03, -3.836477548e-02, -1.032360643e-02, -1.211797372e-01, 8.762467653e-03,  3.033988178e-03,  -1.390832961e-01,
    -4.585689865e-03, -7.439569384e-02, 1.226754263e-01,  1.201584190e-01,  4.275955260e-03,  -1.739359275e-02, 1.849448681e-02,  8.709607273e-02,
    1.275672913e-01,  5.254775286e-03,  -7.194820046e-02, 1.446719617e-01,  -3.244479746e-02, -1.067623049e-01, 2.049161196e-01,  -2.092409693e-02,
    -4.718681425e-02, -5.171060562e-03, 1.914098263e-01,  3.962972015e-02,  -1.786581427e-02, 1.154091209e-01,  6.390195340e-02,  -2.717027068e-02,
    -6.070383266e-02, 1.027225330e-01,  9.459260106e-02,  8.334218711e-02,  -1.888514496e-02, 3.273830414e-01,  -4.800696671e-02, 1.797178388e-02,
    -7.459383458e-02, -1.402765512e-02, -7.847026736e-02, -4.638941959e-02, -4.207916558e-03, -1.453099251e-01, 9.706445038e-02,  9.466418624e-02,
    1.141296402e-01,  1.804243773e-02,  -8.630260825e-03, -1.712821424e-03, -4.238101095e-02, 2.525564134e-01,  2.531852387e-02,  -9.843728691e-02,
    -1.208063215e-01, 2.907259762e-02,  -1.779703796e-01, 9.887273610e-02,  -7.088804245e-02, -9.653426707e-02, -1.855721325e-01, 1.356660426e-01,
    5.993044376e-02,  -1.144910604e-01, 1.480628550e-01,  -1.457983553e-01, 4.006473720e-02,  1.198903769e-01,  5.109388754e-02,  -5.334626138e-02,
    -4.215744883e-02, 5.109485611e-02,  -2.473137155e-02, -1.286084056e-01, 7.383033633e-02,  -6.800450385e-02, -1.497972608e-01, 9.576309472e-02,
    -1.773888320e-01, -3.655599430e-02, -9.482064843e-02, -2.833979204e-02, -2.415472269e-02, -5.196009949e-02, -1.203366965e-01, 9.616596997e-02,
    -6.181517616e-02, -2.991615236e-02, 3.862325102e-03,  1.719080657e-02,  -8.132875711e-02, -5.166627467e-02, 9.627448022e-02,  -1.976418123e-02,
    -8.065545931e-03, 4.668096546e-03,  1.333445311e-03,  4.609386995e-02,  -4.275110364e-02, -4.351064190e-02, -3.841209691e-03, -6.506119668e-02,
    2.212192118e-02,  4.023469985e-02,  2.890057117e-02,  7.484539412e-03,  3.095710184e-03,  -2.444719337e-02, -3.558517620e-02, 2.686018497e-02,
    2.763700671e-03,  -8.917875588e-03, 8.867032826e-03,  -6.190169975e-02, 7.734268159e-02,  3.194656223e-02,  -7.249551266e-02, -9.351437539e-02,
    5.204040557e-02,  3.382879496e-02,  7.268049568e-02,  6.466387957e-02,  -1.670828089e-02, 3.041300550e-02,  2.828228474e-02,  -5.549383536e-02,
    4.180510715e-02,  -5.967111792e-03, 6.050400063e-02,  -1.439863350e-02, -5.332116783e-02, -4.126160592e-02, 9.833889455e-02,  -1.003572121e-01,
    9.533030912e-03,  -2.052422985e-02, 1.058599539e-02,  -2.591426857e-02, 2.285088040e-02,  1.401827037e-01,  -7.026772201e-02, -2.064549550e-02,
    -3.168612719e-02, -4.457370937e-02, -8.461328596e-02, -7.139254361e-02, 9.920085967e-02,  -4.636510089e-02, 3.628724441e-02,  -2.766279876e-02,
    -4.278610945e-01, -5.023140460e-02, 1.157349069e-02,  -8.605016023e-02, 4.358254746e-02,  1.767190993e-01,  -2.067457512e-02, -1.458934247e-01,
    7.262066007e-03,  1.771585494e-01,  -2.690375745e-01, -8.773258328e-02, 1.546154916e-02,  -5.097706616e-02, -9.004473686e-04, 1.817962080e-01,
    -1.379679739e-01, -2.636249661e-01, 1.303290278e-01,  2.253165245e-01,  -9.860345721e-02, 1.509017497e-02,  1.841461658e-02,  5.818860978e-02,
    8.524766564e-02,  -2.224788368e-01, 3.091825843e-01,  2.239343971e-01,  2.803072035e-01,  -1.716509461e-02, 1.744288951e-03,  -2.252832055e-01,
    1.213009283e-01,  -1.621745229e-01, 4.842935503e-02,  -2.418416180e-02, 1.023106426e-01,  3.299756050e-01,  1.507209390e-01,  6.266197562e-02,
    -1.251088530e-01, 1.431243122e-02,  4.620891809e-02,  -2.597613335e-01, -3.163278699e-01, -1.354221702e-01, 3.273031861e-02,  3.352285922e-01,
    -2.180889696e-01, 1.755967438e-01,  -8.988279104e-02, 4.533454776e-02,  1.291059256e-01,  1.048705727e-01,  8.253197372e-02,  3.399096131e-01,
    1.398340464e-01,  8.558407426e-02,  -1.251761019e-01, 8.521461487e-02,  -2.928067446e-01, -6.589611620e-02, 2.639385462e-01,  8.582320064e-03,
};
