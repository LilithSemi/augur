const std = @import("std");
const gemv = @import("../gemv.zig");
const loader = @import("loader.zig");
const hyper = @import("hyper.zig");
const syn = @import("synthetic_test.zig");

const shape: hyper.Shape = .{ .streams = 4, .width = 32, .rank = 8, .eps = 1e-6 };
const rows = 3;

const Data = struct {
    w: loader.HyperWeights,
    res: [rows][]f32,
    ys: [rows][]f32,

    fn make(arena: std.mem.Allocator) !Data {
        var d: Data = undefined;
        d.w = .{
            .norm = try syn.vec(arena, 1, 128, 0.3, 0),
            .down = try syn.matrix(arena, 2, &.{ 8, 128 }, 0.2),
            .up = try syn.matrix(arena, 3, &.{ 128, 8 }, 1.0),
            .inject = try syn.matrix(arena, 4, &.{ 4, 128 }, 1.0),
        };
        for (0..rows) |t| {
            d.res[t] = try syn.vec(arena, 10 + t, 128, 1.5, 0);
            d.ys[t] = try syn.vec(arena, 20 + t, 32, 1.0, 0);
        }
        return d;
    }
};

/// Reads rows `first` to `first + count`, and writes `ys` into copies of their residuals.
const Result = struct {
    x: [rows][32]f32 = undefined,
    inject: [rows][4]f32 = undefined,
    written: [rows][128]f32 = undefined,
    mixer: [rows][32]f32 = undefined,
};

fn compute(gpa: std.mem.Allocator, exec: *const @import("../Context.zig").Context, d: Data, first: usize, count: usize, out: *Result) !void {
    var batch = try hyper.Batch.alloc(gpa, shape, rows);
    defer batch.free(gpa);
    const scratch = try gemv.BatchScratch.alloc(gpa, exec, rows, shape.scratchCols());
    defer scratch.free(gpa);

    var res: [rows][]const f32 = undefined;
    var xs: [rows][]f32 = undefined;
    var inject: [rows][]f32 = undefined;
    var copies: [rows][]f32 = undefined;
    var ys: [rows][]const f32 = undefined;
    var gains: [rows][]const f32 = undefined;
    var mixers: [rows][]f32 = undefined;
    for (0..count) |i| {
        const t = first + i;
        res[i] = d.res[t];
        xs[i] = &out.x[t];
        inject[i] = &out.inject[t];
        @memcpy(&out.written[t], d.res[t]);
        copies[i] = &out.written[t];
        ys[i] = d.ys[t];
        gains[i] = &out.inject[t];
        mixers[i] = &out.mixer[t];
    }
    try hyper.read(exec, scratch, &batch, d.w, res[0..count], xs[0..count], inject[0..count]);
    try hyper.write(exec, shape, copies[0..count], ys[0..count], gains[0..count]);
    const mixer: loader.MixerWeights = .{ .norm = d.w.norm, .down = d.w.down, .up = d.w.up };
    try hyper.readMixer(exec, scratch, &batch, mixer, res[0..count], mixers[0..count]);
}

fn flat(comptime n: usize, items: anytype) [rows * n]f32 {
    var out: [rows * n]f32 = undefined;
    for (items, 0..) |row, t| @memcpy(out[t * n ..][0..n], &row);
    return out;
}

test "hyper connection read, inject, write and mixer match numpy" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const d = try Data.make(arena_state.allocator());
    var rig = try syn.Rig.init(gpa, 0);
    defer rig.deinit(gpa);

    var got: Result = .{};
    try compute(gpa, &rig.exec, d, 0, rows, &got);
    try syn.expectClose(&want_x, &flat(32, got.x));
    try syn.expectClose(&want_inject, &flat(4, got.inject));
    try syn.expectClose(&want_write, &flat(128, got.written));
    try syn.expectClose(&want_x, &flat(32, got.mixer));
}

test "hyper connection rows together equal rows one at a time, with and without a pool" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const d = try Data.make(arena_state.allocator());
    var plain = try syn.Rig.init(gpa, 0);
    defer plain.deinit(gpa);
    var pooled = try syn.Rig.init(gpa, 3);
    defer pooled.deinit(gpa);

    var together: Result = .{};
    try compute(gpa, &plain.exec, d, 0, rows, &together);
    var parallel: Result = .{};
    try compute(gpa, &pooled.exec, d, 0, rows, &parallel);
    var single: Result = .{};
    var single_pooled: Result = .{};
    for (0..rows) |t| {
        try compute(gpa, &plain.exec, d, t, 1, &single);
        try compute(gpa, &pooled.exec, d, t, 1, &single_pooled);
    }
    inline for (.{ "x", "inject", "written", "mixer" }) |name| {
        const a = @field(together, name);
        for (0..rows) |t| {
            try syn.expectSame(&a[t], &@field(single, name)[t]);
            try syn.expectSame(&a[t], &@field(parallel, name)[t]);
            try syn.expectSame(&a[t], &@field(single_pooled, name)[t]);
        }
    }
}

const want_x = [_]f32{
    -5.901371837e-01, -4.597618282e-01, 5.522514880e-02,  4.232246056e-02,  5.819599628e-01,  -1.133222133e-01, -2.917122841e-01, 2.397951484e-01,
    3.482252657e-01,  -1.658725441e-01, -5.085946918e-01, -9.884016216e-02, 2.173971236e-01,  3.673067689e-02,  2.498339117e-02,  -3.144315779e-01,
    4.929040372e-02,  2.050196081e-01,  -3.181400895e-01, 3.232952356e-01,  -6.427136660e-01, 1.344835013e-01,  -1.958182454e-01, 1.177725047e-01,
    4.462280869e-02,  1.417686343e-01,  1.177056730e-01,  5.761614442e-01,  7.521707565e-02,  1.323676407e-01,  -2.921249866e-01, 1.564799845e-01,
    -4.623717815e-02, -9.922312200e-02, -5.735670328e-01, 5.819438696e-01,  1.969443560e-01,  -8.384229243e-02, 2.277301550e-01,  4.142296314e-02,
    2.567033768e-01,  -2.146628648e-01, -1.439934969e-02, -2.540828288e-01, 2.849209011e-01,  -4.141267538e-01, 1.631665528e-01,  5.196648836e-01,
    5.284813046e-02,  -4.441798627e-01, 4.396569729e-01,  1.350737214e-01,  5.589585379e-02,  6.431759149e-02,  5.325514674e-01,  1.205732524e-01,
    -9.000033140e-02, -3.637363017e-02, 2.765230536e-01,  9.632974863e-02,  -1.191307530e-01, 1.926810443e-01,  3.372282386e-01,  -2.346222997e-01,
    7.185544074e-02,  4.444415867e-02,  4.690818489e-02,  1.839484721e-01,  2.011925280e-01,  2.086441517e-01,  1.110968664e-01,  4.801869392e-03,
    -2.601608634e-01, 1.802738011e-01,  -4.309480190e-01, 2.850330174e-01,  6.253074855e-02,  1.363043189e-01,  -2.261950672e-01, -2.110151052e-01,
    -7.001670599e-01, 1.195539087e-01,  3.584206104e-03,  6.443561912e-01,  -2.894866765e-01, -2.446749806e-02, -2.846682668e-01, 2.286845744e-01,
    -2.956410348e-01, -3.073001504e-01, 3.167691231e-01,  1.674638391e-01,  -1.663040519e-01, 1.594710499e-01,  1.305969954e-01,  -1.328404248e-02,
};
const want_inject = [_]f32{
    1.352521420e+00, 3.556179106e-01, 7.583943009e-01, 9.379277229e-01,
    1.019497156e+00, 1.946652412e+00, 2.303669304e-01, 1.622527003e+00,
    5.954200625e-01, 6.240506172e-01, 9.276869297e-01, 9.729730487e-01,
};
const want_write = [_]f32{
    6.510187387e-01,  -1.461669922e+00, -1.703694940e+00, 1.459367037e+00,  5.197818875e-01,  -1.190382957e+00, 2.151222229e-01,  -7.171099186e-01,
    1.312432051e+00,  9.904108047e-01,  -5.674481392e-03, -1.881001949e+00, 1.636988044e+00,  -5.207655430e-01, -3.244435191e-01, -1.187885761e+00,
    -6.100019217e-01, -1.649486423e-01, -2.455884218e-02, 1.399444461e+00,  -2.353266239e+00, 2.220286727e-01,  7.011534572e-01,  1.366243362e+00,
    2.584512711e+00,  -3.448284864e-01, -5.210178494e-01, 1.763294101e+00,  -1.460327625e+00, 2.161011934e+00,  -1.188807964e+00, -1.654165983e-02,
    -9.772206545e-01, -1.504656315e+00, 9.137930870e-01,  -9.061406553e-02, 6.665996313e-01,  -4.458801746e-01, 1.108457744e-01,  1.090316415e+00,
    6.514958143e-01,  -6.191628575e-01, -6.825333834e-01, 5.088973045e-01,  -8.952122182e-02, -6.064851284e-01, 1.269091725e+00,  6.972764432e-02,
    -8.400659561e-01, 6.975260973e-01,  -8.261504769e-02, 3.313142359e-01,  -1.279994011e+00, -1.474367976e-01, -4.880058765e-01, 1.585523129e+00,
    -5.212434530e-01, 8.461195827e-01,  7.119364738e-01,  7.953534722e-01,  -1.262949944e+00, 7.724512815e-01,  -1.171400785e+00, -9.669816494e-01,
    -6.961132884e-01, -1.433872461e+00, -3.026480079e-01, 4.083336592e-01,  9.261234999e-01,  -3.195022941e-01, -5.600756407e-01, 8.716686368e-01,
    1.105498552e+00,  -3.889843524e-01, -7.184061408e-01, -5.390994549e-01, 6.335794926e-02,  -5.906524658e-01, -6.189309359e-01, -1.412325144e+00,
    -8.880417347e-01, 1.752291083e+00,  -6.896723509e-01, 2.999350727e-01,  -2.159888744e+00, -9.960188270e-01, -3.687673807e-02, 1.251549482e+00,
    -2.006648779e-01, 1.057973146e+00,  -9.904041886e-01, 1.836511135e+00,  -2.345895171e-01, -5.322857499e-01, -1.659764767e+00, -6.786149740e-01,
    -4.538413286e-01, -1.554065108e+00, -2.143818617e+00, 7.067990899e-01,  1.085836291e+00,  -1.638239861e+00, 1.139216423e+00,  1.150002718e+00,
    1.822878242e+00,  9.197825789e-01,  -3.751966953e-01, -9.396011233e-01, 1.232975125e-01,  3.667390049e-01,  1.603752851e+00,  2.096254826e-01,
    -9.967982769e-03, 6.065738201e-01,  -8.096286058e-01, 9.301820397e-01,  -1.607730627e+00, 2.981780767e-01,  1.576601505e+00,  -6.661503911e-01,
    2.205861568e+00,  -1.302285194e+00, -8.127908111e-01, 1.312628269e+00,  6.732374430e-02,  1.508883476e+00,  7.113636732e-01,  9.218090773e-02,
    1.109770894e+00,  -5.372321010e-01, -1.306286156e-01, 1.524049044e+00,  -4.068340659e-01, -9.595471621e-02, 3.302321732e-01,  5.776739717e-01,
    -2.835792303e-02, -1.710202098e+00, -4.675163925e-01, -9.741830826e-02, 1.534002066e+00,  5.774825811e-01,  7.111980915e-01,  5.762928724e-01,
    7.028287649e-01,  -2.034518242e+00, 1.523679376e+00,  9.705921412e-01,  2.336133122e-01,  -5.052442849e-02, 1.544744253e+00,  9.010909200e-01,
    -1.447810411e+00, 3.694860041e-01,  -3.699970841e-01, -4.407539666e-01, -5.056547523e-01, -1.306928992e-01, -2.164592147e-01, 1.253178716e-01,
    9.629441500e-01,  -1.444244862e+00, -1.272057652e+00, 2.883733749e+00,  -2.955434322e+00, 2.721408606e+00,  1.907869220e+00,  -2.888926506e+00,
    -1.807437301e+00, -9.111894965e-01, 2.970868647e-01,  8.216667175e-02,  1.680801034e+00,  -6.061453223e-01, 2.365557700e-01,  1.451499701e+00,
    3.938862681e-01,  -2.467395782e+00, 2.312044144e+00,  -3.017693758e-02, -7.774384022e-01, -3.620755374e-01, 2.613215208e+00,  7.929318547e-01,
    4.579719901e-01,  -7.227602601e-01, 1.181683302e+00,  9.124345779e-01,  -1.891490102e+00, -2.140974283e+00, 2.567850113e+00,  9.398989677e-01,
    -1.017895341e+00, -5.778047442e-01, -1.256517053e+00, 1.500361800e+00,  9.130983949e-01,  -3.216078579e-01, 9.681859612e-02,  8.802145123e-01,
    7.848078609e-01,  -1.388737679e+00, -3.461292088e-01, -5.351960659e-02, 1.993278116e-01,  -2.529644668e-01, -5.667088032e-01, 6.488652229e-01,
    -1.073686361e+00, 1.323935986e+00,  -1.581828296e-01, 5.209890008e-02,  -7.335566878e-01, 9.675623775e-01,  1.405248165e+00,  1.023713708e+00,
    -6.915029883e-01, -9.360115528e-01, 6.269125938e-01,  -1.214882493e+00, -1.476280689e+00, 1.666624099e-01,  1.391844153e+00,  5.836246610e-01,
    -4.015957713e-01, -2.427978992e+00, -1.308509231e+00, 2.157007217e+00,  -8.853956461e-01, 2.714113712e+00,  1.329820871e+00,  -9.568030238e-01,
    -9.160026908e-01, -1.667314649e+00, 1.226241589e+00,  1.642045975e+00,  2.802698135e+00,  -7.210101485e-01, 1.044775605e+00,  1.802968383e+00,
    1.962362528e+00,  -2.450818062e+00, 9.397659898e-01,  -1.344086647e+00, -7.882005572e-01, -1.100165725e+00, 2.752066135e+00,  -8.070702553e-01,
    -1.945392370e+00, 9.050196409e-01,  1.292786121e+00,  1.077494740e+00,  -6.847352386e-01, -1.364839911e+00, 2.122333050e+00,  2.294123173e-02,
    5.833580494e-01,  -1.400927007e-01, 2.567237616e-02,  1.425130665e-01,  2.650764585e-01,  7.417788506e-01,  -6.997981071e-01, 1.068814874e+00,
    -3.549082279e-01, 1.420000076e+00,  -9.430812001e-01, 1.543788314e+00,  1.486526877e-01,  -4.751841128e-01, -1.003892422e+00, -1.388797045e+00,
    -9.333947897e-01, -4.585857391e-01, 9.445914626e-01,  9.876291156e-01,  -3.493484557e-01, 1.061608195e-01,  5.826112628e-01,  6.845742464e-01,
    -1.025203705e+00, -1.250389814e-01, 3.385208845e-01,  5.405743718e-01,  1.269257069e+00,  5.167909861e-01,  2.576912940e-02,  3.027972579e-02,
    1.617158055e-01,  5.707448721e-01,  -2.865663171e-02, 1.193586111e+00,  4.396231771e-01,  -1.262452364e+00, 4.583480954e-01,  -1.630744100e+00,
    -1.632599235e+00, -9.895864129e-01, 6.190416813e-01,  1.513926864e+00,  -2.246689796e-01, -2.793453336e-01, 4.593468904e-01,  3.987841904e-01,
    -2.323955894e-01, -7.773810029e-01, -1.045538113e-01, 1.141965628e+00,  -2.650241256e-01, -2.169187069e-01, 5.026999712e-01,  4.577093720e-01,
    -9.668951035e-01, 1.931303740e-01,  -8.650586009e-01, -3.776800036e-01, -2.551755011e-01, -4.729957283e-01, -5.615345240e-01, -1.450525522e+00,
    -9.038400650e-02, -9.088276625e-01, -8.291254640e-01, 7.964645028e-01,  1.331160665e-01,  2.123407125e-01,  7.709913254e-01,  2.592696548e-01,
    -3.772902191e-01, 1.397333622e+00,  1.341224909e+00,  1.036178231e+00,  -5.580398440e-01, 4.919874370e-01,  -3.296491504e-01, -1.995082378e+00,
    -6.063588262e-01, 2.744260430e-01,  -4.752936065e-01, 1.340356469e+00,  -4.445982873e-01, -1.631180167e+00, -4.930912256e-01, -1.951625347e+00,
    -1.776592493e+00, 6.255528331e-01,  5.216478705e-01,  9.635819197e-01,  -1.613173783e-01, -2.548558414e-01, -4.852943420e-01, -1.399394512e+00,
    2.317950487e+00,  8.080037236e-01,  3.985049725e-01,  -4.053303897e-01, 1.517700434e+00,  5.870540738e-01,  1.577660799e+00,  3.886861801e-01,
    4.848159552e-01,  -9.802457690e-01, -4.168038964e-01, -9.538344145e-01, -2.512279153e-01, -3.562810421e-01, -9.500138760e-01, -1.246257424e-01,
    -1.554373503e-01, 9.205625057e-01,  -5.539136529e-01, 1.391748905e+00,  -6.489826441e-01, -2.494608164e-01, -3.630692363e-01, 3.723621368e-03,
    -1.543421149e-01, 3.311324120e-02,  -1.377468586e+00, -1.116800070e+00, -3.950690627e-01, -1.167157888e-01, 8.090745211e-01,  4.634405375e-01,
};

test {
    _ = @import("int8_test.zig");
}

// The packed path. The numbers differ from the f32 path by the 8 bit codes of the weights.

const Context = @import("../Context.zig").Context;
const Tensor = @import("augur-weights").Tensor;

const Case = struct {
    shape: hyper.Shape,
    w: loader.HyperWeights,
    res: [][]f32,
    ys: [][]f32,
    gain: [][]f32,

    fn make(arena: std.mem.Allocator, s: hyper.Shape, count: usize, seed: u64) !Case {
        const cols: u64 = s.flat();
        var c: Case = undefined;
        c.shape = s;
        c.w = .{
            .norm = try syn.vec(arena, seed, cols, 0.3, 0),
            .down = try syn.matrix(arena, seed + 1, &.{ s.rank, cols }, 0.2),
            .up = try syn.matrix(arena, seed + 2, &.{ cols, s.rank }, 1.0),
            .inject = try syn.matrix(arena, seed + 3, &.{ s.streams, cols }, 1.0),
        };
        c.res = try arena.alloc([]f32, count);
        c.ys = try arena.alloc([]f32, count);
        c.gain = try arena.alloc([]f32, count);
        for (0..count) |t| {
            c.res[t] = try syn.vec(arena, seed + 10 + t, cols, 1.5, 0);
            c.ys[t] = try syn.vec(arena, seed + 40 + t, s.width, 1.0, 0);
            c.gain[t] = try syn.vec(arena, seed + 70 + t, s.streams, 0.5, 1.0);
        }
        return c;
    }
};

/// What a read of rows `first` to `first + count` gives.
const Outputs = struct {
    x: [][]f32,
    inject: [][]f32,
    mixer: [][]f32,
    written: [][]f32,

    fn make(arena: std.mem.Allocator, s: hyper.Shape, count: usize) !Outputs {
        var o: Outputs = undefined;
        inline for (.{ .{ "x", s.width }, .{ "inject", s.streams }, .{ "mixer", s.width }, .{ "written", s.flat() } }) |f| {
            @field(o, f[0]) = try arena.alloc([]f32, count);
            for (@field(o, f[0])) |*row| row.* = try arena.alloc(f32, f[1]);
        }
        return o;
    }
};

fn slices(arena: std.mem.Allocator, comptime T: type, items: []const []f32, first: usize, count: usize) ![]const []T {
    const out = try arena.alloc([]T, count);
    for (out, items[first..][0..count]) |*o, item| o.* = item;
    return out;
}

/// Reads with `pk` (or the f32 path when null), writes `ys` into copies of the residuals, and
/// reads the mixer.
fn run(arena: std.mem.Allocator, exec: *const Context, c: Case, pk: ?*const hyper.Packed, pkm: ?*const hyper.Packed, first: usize, count: usize, out: *Outputs) !void {
    const gpa = std.testing.allocator;
    var batch = try hyper.Batch.alloc(gpa, c.shape, c.res.len);
    defer batch.free(gpa);
    const scratch = try gemv.BatchScratch.alloc(gpa, exec, c.res.len, c.shape.scratchCols());
    defer scratch.free(gpa);
    const res = try slices(arena, f32, c.res, first, count);
    const xs = try slices(arena, f32, out.x, first, count);
    const inject = try slices(arena, f32, out.inject, first, count);
    const mixers = try slices(arena, f32, out.mixer, first, count);
    const written = try slices(arena, f32, out.written, first, count);
    const ys = try slices(arena, f32, c.ys, first, count);
    const gain = try slices(arena, f32, c.gain, first, count);
    for (written, res) |w, r| @memcpy(w, r);
    var const_res = try arena.alloc([]const f32, count);
    for (res, 0..) |r, i| const_res[i] = r;
    try hyper.readWith(exec, scratch, &batch, c.w, pk, const_res, xs, inject);
    const mixer: loader.MixerWeights = .{ .norm = c.w.norm, .down = c.w.down, .up = c.w.up };
    try hyper.readMixerWith(exec, scratch, &batch, mixer, pkm, const_res, mixers);
    const const_ys = try arena.alloc([]const f32, count);
    for (ys, const_ys) |y, *v| v.* = y;
    const const_gain = try arena.alloc([]const f32, count);
    for (gain, const_gain) |y, *v| v.* = y;
    try hyper.write(exec, c.shape, written, const_ys, const_gain);
}

fn worst(want: []const []f32, got: []const []f32) f64 {
    var diff: f64 = 0;
    var peak: f64 = 0;
    for (want, got) |a, b| for (a, b) |x, y| {
        diff = @max(diff, @abs(@as(f64, x) - y));
        peak = @max(peak, @abs(x));
    };
    return diff / peak;
}

const odd: hyper.Shape = .{ .streams = 4, .width = 40, .rank = 10, .eps = 1e-6 };
const mid: hyper.Shape = .{ .streams = 4, .width = 256, .rank = 64, .eps = 1e-6 };

test "packed hyper connection matches numpy within 8 bit error" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const d = try Data.make(arena);
    var rig = try syn.Rig.init(gpa, 2);
    defer rig.deinit(gpa);
    var pk = try hyper.Packed.alloc(gpa, &rig.exec, shape, d.w);
    defer pk.free(gpa);
    var pkm = try hyper.Packed.allocMixer(gpa, &rig.exec, shape, .{ .norm = d.w.norm, .down = d.w.down, .up = d.w.up });
    defer pkm.free(gpa);

    var batch = try hyper.Batch.alloc(gpa, shape, rows);
    defer batch.free(gpa);
    const scratch = try gemv.BatchScratch.alloc(gpa, &rig.exec, rows, shape.scratchCols());
    defer scratch.free(gpa);
    var res: [rows][]const f32 = undefined;
    var xs: [rows][]f32 = undefined;
    var inject: [rows][]f32 = undefined;
    var mixers: [rows][]f32 = undefined;
    var got: Result = .{};
    for (0..rows) |t| {
        res[t] = d.res[t];
        xs[t] = &got.x[t];
        inject[t] = &got.inject[t];
        mixers[t] = &got.mixer[t];
    }
    try hyper.readWith(&rig.exec, scratch, &batch, d.w, &pk, &res, &xs, &inject);
    try hyper.readMixerWith(&rig.exec, scratch, &batch, .{ .norm = d.w.norm, .down = d.w.down, .up = d.w.up }, &pkm, &res, &mixers);
    var written: [rows][]f32 = undefined;
    var ys: [rows][]const f32 = undefined;
    var gains: [rows][]const f32 = undefined;
    for (0..rows) |t| {
        written[t] = &got.written[t];
        @memcpy(written[t], d.res[t]);
        ys[t] = d.ys[t];
        gains[t] = &got.inject[t];
    }
    try hyper.write(&rig.exec, shape, &written, &ys, &gains);

    const flat_x = flat(32, got.x);
    const flat_mixer = flat(32, got.mixer);
    const flat_inject = flat(4, got.inject);
    const flat_written = flat(128, got.written);
    const tolerance = 0.006;
    for ([_]struct { []const f32, []const f32 }{
        .{ &want_x, &flat_x },
        .{ &want_x, &flat_mixer },
        .{ &want_inject, &flat_inject },
        .{ &want_write, &flat_written },
    }) |pair| {
        var diff: f32 = 0;
        var peak: f32 = 0;
        for (pair[0], pair[1]) |a, b| {
            diff = @max(diff, @abs(a - b));
            peak = @max(peak, @abs(a));
        }
        try std.testing.expect(diff <= tolerance * peak);
    }
    // The tolerance can fail: a scale that is wrong in the first tile of the wide products.
    for (0..pk.blocks_a) |b| for (0..8) |r| {
        pk.mem[b * int8.record + int8.block * int8.tile_rows + r * 2 + 1] +%= 4;
    };
    try hyper.readWith(&rig.exec, scratch, &batch, d.w, &pk, &res, &xs, &inject);
    var bad: f32 = 0;
    for (want_x, flat(32, got.x)) |a, b| bad = @max(bad, @abs(a - b));
    try std.testing.expect(bad > 0.02);
}

const int8 = @import("int8.zig");

test "packed rows together equal rows one at a time, with and without a pool" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var made = try syn.Rig.init(gpa, 3);
    defer made.deinit(gpa);
    var plain = try syn.Rig.init(gpa, 0);
    defer plain.deinit(gpa);
    var two = try syn.Rig.init(gpa, 1);
    defer two.deinit(gpa);
    var five = try syn.Rig.init(gpa, 4);
    defer five.deinit(gpa);

    for ([_]hyper.Shape{ shape, odd }) |s| {
        const count = 7;
        const c = try Case.make(arena, s, count, 5);
        var pk = try hyper.Packed.alloc(gpa, &made.exec, s, c.w);
        defer pk.free(gpa);
        var pkm = try hyper.Packed.allocMixer(gpa, &made.exec, s, .{ .norm = c.w.norm, .down = c.w.down, .up = c.w.up });
        defer pkm.free(gpa);
        try std.testing.expectEqual(@as(usize, 4), pk.parts);

        var together = try Outputs.make(arena, s, count);
        try run(arena, &plain.exec, c, &pk, &pkm, 0, count, &together);
        for ([_]*syn.Rig{ &two, &made, &five }) |rig| {
            var other = try Outputs.make(arena, s, count);
            try run(arena, &rig.exec, c, &pk, &pkm, 0, count, &other);
            inline for (.{ "x", "inject", "mixer", "written" }) |name| {
                for (@field(together, name), @field(other, name)) |a, b| try syn.expectSame(a, b);
            }
        }
        for (0..count) |t| {
            var single = try Outputs.make(arena, s, count);
            try run(arena, &five.exec, c, &pk, &pkm, t, 1, &single);
            inline for (.{ "x", "inject", "mixer", "written" }) |name| {
                try syn.expectSame(@field(together, name)[t], @field(single, name)[t]);
            }
        }
        // Against the f32 path.
        var exact = try Outputs.make(arena, s, count);
        try run(arena, &plain.exec, c, null, null, 0, count, &exact);
        try std.testing.expect(worst(exact.x, together.x) < 0.02);
        try std.testing.expect(worst(exact.mixer, together.mixer) < 0.02);
        try std.testing.expect(worst(exact.inject, together.inject) < 0.02);
        for (exact.written, together.written) |a, b| try syn.expectSame(a, b);
    }
}

test "packed read of a middle size differs from the f32 path by less than one percent" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    const count = 5;
    const c = try Case.make(arena, mid, count, 9);
    var pk = try hyper.Packed.alloc(gpa, &rig.exec, mid, c.w);
    defer pk.free(gpa);
    var pkm = try hyper.Packed.allocMixer(gpa, &rig.exec, mid, .{ .norm = c.w.norm, .down = c.w.down, .up = c.w.up });
    defer pkm.free(gpa);
    var got = try Outputs.make(arena, mid, count);
    try run(arena, &rig.exec, c, &pk, &pkm, 0, count, &got);
    var exact = try Outputs.make(arena, mid, count);
    try run(arena, &rig.exec, c, null, null, 0, count, &exact);
    const e = .{ worst(exact.x, got.x), worst(exact.inject, got.inject), worst(exact.mixer, got.mixer) };
    std.debug.print("packed hyper read, middle size, error against the peak: x {d:.4} %, inject {d:.4} %, mixer {d:.4} %\n", .{ e[0] * 100, e[1] * 100, e[2] * 100 });
    inline for (e) |v| try std.testing.expect(v < 0.01);
    try std.testing.expect(pk.bytes() * 10 < (mid.flat() * (mid.rank * 2 + mid.streams) * 2) * 6);
}

test "write and read in one range equal the two calls" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    var plain = try syn.Rig.init(gpa, 0);
    defer plain.deinit(gpa);
    for ([_]hyper.Shape{ shape, odd }) |s| {
        const count = 3;
        const c = try Case.make(arena, s, count, 21);
        var pk = try hyper.Packed.alloc(gpa, &rig.exec, s, c.w);
        defer pk.free(gpa);
        var batch = try hyper.Batch.alloc(gpa, s, count);
        defer batch.free(gpa);
        const scratch = try gemv.BatchScratch.alloc(gpa, &rig.exec, count, s.scratchCols());
        defer scratch.free(gpa);

        const separate = try Outputs.make(arena, s, count);
        const fused = try Outputs.make(arena, s, count);
        const const_ys = try arena.alloc([]const f32, count);
        const const_gain = try arena.alloc([]const f32, count);
        const const_res = try arena.alloc([]const f32, count);
        for (0..count) |t| {
            const_ys[t] = c.ys[t];
            const_gain[t] = c.gain[t];
            @memcpy(separate.written[t], c.res[t]);
            @memcpy(fused.written[t], c.res[t]);
            const_res[t] = separate.written[t];
        }
        try hyper.write(&plain.exec, s, separate.written, const_ys, const_gain);
        try hyper.readWith(&plain.exec, scratch, &batch, c.w, &pk, const_res, separate.x, separate.inject);
        try hyper.writeRead(&rig.exec, &batch, &pk, .{ .res = fused.written, .ys = const_ys, .gain = const_gain }, fused.x, fused.inject);
        for (0..count) |t| {
            try syn.expectSame(separate.written[t], fused.written[t]);
            try syn.expectSame(separate.x[t], fused.x[t]);
            try syn.expectSame(separate.inject[t], fused.inject[t]);
        }
    }
}

test "a packed read inside another range runs on the calling thread" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var rig = try syn.Rig.init(gpa, 3);
    defer rig.deinit(gpa);
    const count = 2;
    const c = try Case.make(arena, odd, count, 31);
    var pk = try hyper.Packed.alloc(gpa, &rig.exec, odd, c.w);
    defer pk.free(gpa);
    var direct = try Outputs.make(arena, odd, count);
    var nested = try Outputs.make(arena, odd, count);
    try run(arena, &rig.exec, c, &pk, null, 0, count, &direct);

    const Inside = struct {
        arena: std.mem.Allocator,
        exec: *const Context,
        c: Case,
        pk: *const hyper.Packed,
        out: *Outputs,
        failed: bool = false,
        fn call(ctx: *anyopaque, _: usize, _: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            run(self.arena, self.exec, self.c, self.pk, null, 0, count, self.out) catch {
                self.failed = true;
            };
        }
    };
    var inside: Inside = .{ .arena = arena, .exec = &rig.exec, .c = c, .pk = &pk, .out = &nested };
    rig.exec.run(2, 2, &inside, Inside.call);
    try std.testing.expect(!inside.failed);
    for (0..count) |t| try syn.expectSame(direct.x[t], nested.x[t]);
}

test "packing refuses tensors it cannot read" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var c = try Case.make(arena, odd, 1, 41);
    var plain = try syn.Rig.init(gpa, 0);
    defer plain.deinit(gpa);
    const good = c.w.down;
    c.w.down.quant = .f32;
    try std.testing.expectError(error.UnsupportedQuant, hyper.Packed.alloc(gpa, &plain.exec, odd, c.w));
    c.w.down = good;
    c.w.up.dims = &.{ 10, 160 };
    try std.testing.expectError(error.Malformed, hyper.Packed.alloc(gpa, &plain.exec, odd, c.w));
}

test "packed read with more threads than streams equals the one thread result" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var plain = try syn.Rig.init(gpa, 0);
    defer plain.deinit(gpa);
    var wide = try syn.Rig.init(gpa, 11);
    defer wide.deinit(gpa);
    for ([_]hyper.Shape{ mid, odd }) |s| {
        const c = try Case.make(arena, s, 3, 51);
        var pk = try hyper.Packed.alloc(gpa, &wide.exec, s, c.w);
        defer pk.free(gpa);
        var pkm = try hyper.Packed.allocMixer(gpa, &wide.exec, s, .{ .norm = c.w.norm, .down = c.w.down, .up = c.w.up });
        defer pkm.free(gpa);
        try std.testing.expectEqual(@as(usize, 12), pk.parts);
        for ([_]usize{ 1, 2, 3 }) |count| {
            var one = try Outputs.make(arena, s, 3);
            var many = try Outputs.make(arena, s, 3);
            try run(arena, &plain.exec, c, &pk, &pkm, 0, count, &one);
            try run(arena, &wide.exec, c, &pk, &pkm, 0, count, &many);
            inline for (.{ "x", "inject", "mixer", "written" }) |name| {
                for (@field(one, name)[0..count], @field(many, name)[0..count]) |a, b| try syn.expectSame(a, b);
            }
        }
    }
}
