const std = @import("std");
const augur_weights = @import("augur-weights");
const gdp = @import("gdp.zig");
const Context = @import("Context.zig").Context;
const nemo_loader = @import("nemo_loader.zig");
const pool_mod = @import("pool.zig");

const Tensor = augur_weights.Tensor;

const fixture_text = @embedFile("testdata/nemo_gdp_ref.json");

/// Relative tolerance against the largest magnitude of the expected array.
const tolerance = 1e-5;

fn isClose(want: []const f32, got: []const f32, rel: f32) bool {
    if (want.len != got.len) return false;
    var magnitude: f32 = 0.0;
    for (want) |v| magnitude = @max(magnitude, @abs(v));
    for (want, got) |w, g| {
        if (!(@abs(w - g) <= rel * magnitude)) return false;
    }
    return true;
}

fn expectClose(name: []const u8, want: []const f32, got: []const f32) !void {
    if (isClose(want, got, tolerance)) return;
    std.debug.print("{s} differs from the reference\n", .{name});
    return error.TestExpectedApproxEqual;
}

const Fixture = struct {
    arena: std.heap.ArenaAllocator,
    root: std.json.ObjectMap,
    shape: gdp.Shape,
    wq_dims: [2]u64,
    wk_dims: [2]u64,
    wv_dims: [2]u64,
    wo_gate_dims: [2]u64,
    wo_dims: [2]u64,
    w_beta_dims: [2]u64,
    w_decay_dims: [2]u64,

    fn load(gpa: std.mem.Allocator) !*Fixture {
        const arena_ptr = try gpa.create(Fixture);
        errdefer gpa.destroy(arena_ptr);
        arena_ptr.arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena_ptr.arena.deinit();
        const a = arena_ptr.arena.allocator();
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, fixture_text, .{});
        const root = parsed.object;
        const heads: u32 = @intCast(root.get("heads").?.integer);
        const kd: u32 = @intCast(root.get("kd").?.integer);
        const vd: u32 = @intCast(root.get("vd").?.integer);
        const steps: u32 = @intCast(root.get("steps").?.integer);
        const dim: u32 = @intCast(root.get("dim").?.integer);
        arena_ptr.root = root;
        arena_ptr.shape = .{
            .dim = dim,
            .heads = heads,
            .qk_dim = kd,
            .v_dim = vd,
            .householder = steps,
            .conv_kernel = @intCast(root.get("conv").?.integer),
            .norm_eps = 1e-5,
        };
        const sh = arena_ptr.shape;
        arena_ptr.wq_dims = .{ heads * kd, dim };
        arena_ptr.wk_dims = .{ heads * steps * kd, dim };
        arena_ptr.wv_dims = .{ heads * steps * vd, dim };
        arena_ptr.wo_gate_dims = .{ heads * vd, dim };
        arena_ptr.wo_dims = .{ dim, heads * vd };
        arena_ptr.w_beta_dims = .{ heads * steps, dim };
        arena_ptr.w_decay_dims = .{ heads, dim };
        std.debug.assert(sh.channels() == root.get("channels").?.integer);
        return arena_ptr;
    }

    fn deinit(self: *Fixture, gpa: std.mem.Allocator) void {
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn array(self: *Fixture, key: []const u8) ![]f32 {
        const items = self.root.get(key).?.array.items;
        const out = try self.arena.allocator().alloc(f32, items.len);
        for (items, out) |item, *o| {
            o.* = @floatCast(try std.fmt.parseFloat(f64, item.string));
        }
        return out;
    }

    fn tensor(self: *Fixture, key: []const u8, dims: *const [2]u64) !Tensor {
        const values = try self.array(key);
        return .{ .name = key, .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(values) };
    }

    fn weights(self: *Fixture) !gdp.Weights {
        return .{
            .attention_norm = &.{},
            .wq = try self.tensor("wq", &self.wq_dims),
            .wk = try self.tensor("wk", &self.wk_dims),
            .wv = try self.tensor("wv", &self.wv_dims),
            .wo = try self.tensor("wo", &self.wo_dims),
            .wo_gate = try self.tensor("wo_gate", &self.wo_gate_dims),
            .w_beta = try self.tensor("w_beta", &self.w_beta_dims),
            .w_decay = try self.tensor("w_decay", &self.w_decay_dims),
            .a_log = try self.array("decay_A_log"),
            .dt_bias = try self.array("decay_dt_bias"),
            .q_conv = try self.array("q_conv1d"),
            .k_conv = try self.array("k_conv1d"),
            .v_conv = try self.array("v_conv1d"),
            .o_norm = try self.array("o_norm"),
            .connection = std.mem.zeroes(nemo_loader.Connection),
        };
    }

    fn token(self: *Fixture, key: []const u8, t: usize, width: usize) ![]f32 {
        return (try self.array(key))[t * width ..][0..width];
    }
};

test "gdp: streaming steps match every named intermediate of the reference" {
    const gpa = std.testing.allocator;
    var f = try Fixture.load(gpa);
    defer f.deinit(gpa);
    const sh = f.shape;
    const w = try f.weights();

    var state = try gdp.State.alloc(gpa, &.{}, sh);
    defer state.free(gpa);
    const out = try gpa.alloc(f32, sh.dim);
    defer gpa.free(out);

    const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(sh.qk_dim)));
    const x_all = try f.array("x");
    const q_all = try f.array("q");
    const q_scaled = try gpa.alloc(f32, q_all.len);
    defer gpa.free(q_scaled);
    for (q_scaled, q_all) |*o, v| o.* = v * q_scale;

    const tokens: usize = @intCast(f.root.get("tokens").?.integer);
    const c = sh.channels();
    const gate_len = sh.out_len();
    const q_len = @as(usize, sh.heads) * sh.qk_dim;
    const k_len = q_len * sh.householder;
    const beta_len = @as(usize, sh.heads) * sh.householder;
    var state_key_buf: [16]u8 = undefined;
    for (0..tokens) |t| {
        try gdp.step(&.{}, &state, w, x_all[t * sh.dim ..][0..sh.dim], out);

        const proj = state.proj;
        try expectClose("q_proj", (try f.array("q_proj"))[t * q_len ..][0..q_len], proj[0..q_len]);
        try expectClose("k_proj", (try f.array("k_proj"))[t * k_len ..][0..k_len], proj[q_len..][0..k_len]);
        try expectClose("v_proj", (try f.array("v_proj"))[t * (c - q_len - k_len) ..][0 .. c - q_len - k_len], proj[q_len + k_len .. c]);
        try expectClose("gate", (try f.array("gate"))[t * gate_len ..][0..gate_len], proj[c..][0..gate_len]);
        try expectClose("decay_proj", (try f.array("decay_proj"))[t * sh.heads ..][0..sh.heads], proj[c + gate_len ..][0..sh.heads]);
        try expectClose("beta_proj", (try f.array("beta_proj"))[t * beta_len ..][0..beta_len], proj[c + gate_len + sh.heads ..][0..beta_len]);
        try expectClose("conv_out", (try f.array("conv_out"))[t * c ..][0..c], state.conv_out);
        try expectClose("q", q_scaled[t * q_len ..][0..q_len], state.q_n);
        try expectClose("k", (try f.array("k"))[t * k_len ..][0..k_len], state.k_n);
        try expectClose("beta", (try f.array("beta"))[t * beta_len ..][0..beta_len], state.beta);
        try expectClose("g", (try f.array("g"))[t * sh.heads ..][0..sh.heads], state.log_decay);
        try expectClose("o", (try f.array("o"))[t * gate_len ..][0..gate_len], state.core);
        try expectClose("o_gated", (try f.array("o_gated"))[t * gate_len ..][0..gate_len], state.gated);
        try expectClose("o_normed", (try f.array("o_normed"))[t * gate_len ..][0..gate_len], state.normed);
        try expectClose("mixer_out", (try f.array("mixer_out"))[t * sh.dim ..][0..sh.dim], out);

        const key = try std.fmt.bufPrint(&state_key_buf, "state_t{d}", .{t});
        try expectClose(key, try f.array(key), state.s);
    }
    try expectClose("conv_state", try f.array("conv_state"), state.conv);
}

test "gdp: the tolerance rejects a wrong answer and keeps a right one" {
    const want = [_]f32{ 1.0, -2.0, 0.5 };
    var got = want;
    got[1] += 2e-6;
    try std.testing.expect(isClose(&want, &got, tolerance));
    got[1] += 2e-4;
    try std.testing.expect(!isClose(&want, &got, tolerance));
    try std.testing.expect(!isClose(&want, got[0..2], tolerance));
}

test "gdp: the state of one token differs from the state of the next" {
    const gpa = std.testing.allocator;
    var f = try Fixture.load(gpa);
    defer f.deinit(gpa);
    try std.testing.expect(!isClose(try f.array("state_t2"), try f.array("state_t3"), tolerance));
}

fn runAll(gpa: std.mem.Allocator, exec: *const Context, f: *Fixture, outs: []f32, final_state: []f32) !void {
    const sh = f.shape;
    const w = try f.weights();
    var state = try gdp.State.alloc(gpa, exec, sh);
    defer state.free(gpa);
    const xs = try f.array("x");
    for (0..4) |t| try gdp.step(exec, &state, w, xs[t * sh.dim ..][0..sh.dim], outs[t * sh.dim ..][0..sh.dim]);
    @memcpy(final_state, state.s);
}

test "gdp: a pooled run is bit identical to a serial run" {
    const gpa = std.testing.allocator;
    var f = try Fixture.load(gpa);
    defer f.deinit(gpa);
    const sh = f.shape;

    const serial_out = try gpa.alloc(f32, 4 * sh.dim);
    defer gpa.free(serial_out);
    const serial_state = try gpa.alloc(f32, sh.heads * sh.v_dim * sh.qk_dim);
    defer gpa.free(serial_state);
    try runAll(gpa, &.{}, f, serial_out, serial_state);

    const pool = try pool_mod.Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    const exec: Context = .{ .pool = pool, .ways = pool.slots() };

    const pooled_out = try gpa.alloc(f32, 4 * sh.dim);
    defer gpa.free(pooled_out);
    const pooled_state = try gpa.alloc(f32, serial_state.len);
    defer gpa.free(pooled_state);
    try runAll(gpa, &exec, f, pooled_out, pooled_state);

    try std.testing.expectEqualSlices(f32, serial_out, pooled_out);
    try std.testing.expectEqualSlices(f32, serial_state, pooled_state);
    try expectClose("mixer_out", try f.array("mixer_out"), pooled_out);
}

test "gdp: a chunk of tokens equals the same tokens streamed" {
    const gpa = std.testing.allocator;
    var f = try Fixture.load(gpa);
    defer f.deinit(gpa);
    const sh = f.shape;
    const w = try f.weights();

    const streamed = try gpa.alloc(f32, 4 * sh.dim);
    defer gpa.free(streamed);
    const streamed_state = try gpa.alloc(f32, sh.heads * sh.v_dim * sh.qk_dim);
    defer gpa.free(streamed_state);
    try runAll(gpa, &.{}, f, streamed, streamed_state);

    // A width of three splits four tokens into a run of three and a run of one.
    var state = try gdp.State.alloc(gpa, &.{}, sh);
    defer state.free(gpa);
    var batch = try gdp.Batch.alloc(gpa, &.{}, sh, 3);
    defer batch.free(gpa);

    const x_all = try f.array("x");
    var xs: [4][]const f32 = undefined;
    var outs: [4][]f32 = undefined;
    const chunked = try gpa.alloc(f32, 4 * sh.dim);
    defer gpa.free(chunked);
    for (0..4) |t| {
        xs[t] = x_all[t * sh.dim ..][0..sh.dim];
        outs[t] = chunked[t * sh.dim ..][0..sh.dim];
    }
    try gdp.chunk(&.{}, &state, &batch, w, &xs, &outs);

    try std.testing.expect(isClose(streamed, chunked, 1e-6));
    try std.testing.expect(isClose(streamed_state, state.s, 1e-6));
}

test "gdp: reset returns the mixer to its first token result" {
    const gpa = std.testing.allocator;
    var f = try Fixture.load(gpa);
    defer f.deinit(gpa);
    const sh = f.shape;
    const w = try f.weights();
    var state = try gdp.State.alloc(gpa, &.{}, sh);
    defer state.free(gpa);
    const xs = try f.array("x");
    const first = try gpa.alloc(f32, sh.dim);
    defer gpa.free(first);
    const again = try gpa.alloc(f32, sh.dim);
    defer gpa.free(again);

    try gdp.step(&.{}, &state, w, xs[0..sh.dim], first);
    try gdp.step(&.{}, &state, w, xs[sh.dim..][0..sh.dim], again);
    state.reset();
    try gdp.step(&.{}, &state, w, xs[0..sh.dim], again);
    try std.testing.expectEqualSlices(f32, first, again);
}

test "gdp: allocation rejects shapes with a zero dimension or a conv kernel of one" {
    var shape = gdp.Shape{ .dim = 32, .heads = 3, .qk_dim = 8, .v_dim = 4, .householder = 3, .conv_kernel = 4, .norm_eps = 1e-5 };
    shape.heads = 0;
    try std.testing.expectError(error.Malformed, gdp.State.alloc(std.testing.allocator, &.{}, shape));
    shape.heads = 3;
    shape.conv_kernel = 1;
    try std.testing.expectError(error.Malformed, gdp.State.alloc(std.testing.allocator, &.{}, shape));
}

fn bf16ToF32(comptime n: usize, bits: [n]u16) [n]f32 {
    var out: [n]f32 = undefined;
    for (&out, bits) |*o, b| o.* = @bitCast(@as(u32, b) << 16);
    return out;
}

const conv_taps_bf16 = [32]u16{
    0xbbca, 0xbbf5, 0x3bd0, 0x3bd5, 0xbbf0, 0xba3b, 0x3cbe, 0xbbc1,
    0x3ba7, 0xbbdc, 0x3d94, 0xbd4e, 0xbb89, 0xbcc9, 0xbc12, 0x3d38,
    0xbc46, 0xbab1, 0xbb57, 0xba97, 0x3c60, 0x3cc6, 0xbd1e, 0xbaeb,
    0x3b59, 0x3c09, 0x3c89, 0xbce2, 0x392e, 0xbbba, 0x3bae, 0xbc9e,
};
const conv_inputs = [6 * 8]f32{
    -1.20289719,  -1.98653853,  -0.372542441,  0.630667865,  1.70406985,    0.164559603,
    -0.828970969, -1.17717052,  1.12311864,    2.45217466,   0.409153163,   -1.84999299,
    -1.43739784,  2.40002871,   0.304323673,   -2.59820223,  -0.125544295,  -1.74483895,
    -0.943932116, -0.732008755, -1.06997001,   0.830067694,  -0.0946289599, -0.884146869,
    0.614456713,  1.24478292,   -2.464535,     -0.385095179, -1.47112107,   -0.259732842,
    -1.93412817,  0.0310355909, -0.0568286106, -0.45650664,  -1.57188976,   -0.594285488,
    -1.63699341,  -2.03281307,  0.337178588,   -1.66402495,  1.75544417,    1.07488143,
    -2.99672508,  0.40819329,   -1.6525749,    0.0495858304, 0.0654479861,  -2.9826448,
};
const conv_want = [3 * 8]f64{
    0.0011088200339803872,  -0.017193649390230395,  0.026197036605435566,   0.016245007654663191,
    -0.0066785799625838308, 0.014558381786981647,   0.026452779855852482,   0.0046510828705322044,
    -0.0012254402622047433, 0.007477027830841876,   -0.043260000166504872,  0.0012167422600263035,
    0.012926851842549388,   0.034376058880346269,   -0.020286574041501148,  0.018762650553407857,
    0.0036279862476611114,  -0.0025073019532998279, 0.025024858448124618,   0.0183974077632734,
    0.011218792827196436,   0.043435787982399755,   -0.0062864151973752169, 0.02476856594274042,
};
const a_log_bf16 = [24]u16{
    0x4017, 0x403e, 0x40b0, 0xc001, 0xc027, 0x40fb, 0xc00e, 0xc08f,
    0x4084, 0x3fbe, 0xbf82, 0xbe20, 0xbf9d, 0xbfd3, 0x3f0d, 0xbff8,
    0xbecc, 0xbf85, 0xbf58, 0x4023, 0x402a, 0x3f9f, 0xbf33, 0xc05d,
};
const dt_bias_bf16 = [24]u16{
    0xc087, 0xc025, 0xbfb2, 0xc083, 0xc0e9, 0x4061, 0xc0ad, 0xc11c,
    0xbecf, 0xc024, 0xc089, 0xc0cd, 0xc0e2, 0xc0ac, 0xc0c5, 0xc0b8,
    0xc123, 0xc0f9, 0x4057, 0xc08b, 0xbfa6, 0xc0a7, 0x4072, 0xc11b,
};
const decay_inputs = [24]f32{
    0,           3.1333077,    3.89539051,  1.70951951,  -1.77008176, -3.91012049,
    -3.09105802, 0.0672556013, 3.17467141,  3.87955928,  1.64847398,  -1.83014357,
    -3.92374492, -3.04793429,  0.134492189, 3.21513772,  3.86263108,  1.58696234,
    -1.8896879,  -3.93625998,  -3.00394893, 0.201690748, 3.25469494,  33.8446121,
};
const decay_want = [24]f64{
    -0.15463484410136585,    -19.638536599801878,     -632.1113318301293,      -0.011745819037649171,
    -8.6256919425783635e-06, -1313.7016149605358,     -2.2183539333559008e-05, -7.1461237581888816e-07,
    -175.1557823655113,      -6.8585049311141226,     -0.025139670124686687,   -0.00022649765300273151,
    -4.9663972338686171e-06, -4.2267940456249769e-05, -0.0042020278920648531,  -0.010990231760349634,
    -0.001201479757907453,   -0.0007213617453798593,  -0.72113933628143612,    -0.0032365033694052854,
    -0.19179759890921691,    -0.022864389200043942,   -3.4971145559846488,     -0.76449012894959778,
};

fn convOutputs(taps: []const f32, out: *[3 * 8]f32, history_after: *[3 * 8]f32) void {
    var history: [3 * 8]f32 = conv_inputs[0 .. 3 * 8].*;
    for (0..3) |t| {
        gdp.convolve(&history, 8, 4, conv_inputs[(3 + t) * 8 ..][0..8], out[t * 8 ..][0..8], 0, taps);
    }
    history_after.* = history;
}

test "gdp: causal conv and silu on real layer 0 q taps matches numpy over 3 tokens" {
    const taps = bf16ToF32(32, conv_taps_bf16);
    var out: [3 * 8]f32 = undefined;
    var history: [3 * 8]f32 = undefined;
    convOutputs(&taps, &out, &history);
    var want: [3 * 8]f32 = undefined;
    for (&want, conv_want) |*w, v| w.* = @floatCast(v);
    try expectClose("conv output", &want, &out);
    // The history now holds the three newest raw inputs, oldest first.
    try std.testing.expectEqualSlices(f32, conv_inputs[3 * 8 ..][0 .. 3 * 8], &history);
}

test "gdp: conv check rejects reversed taps and a shifted tap" {
    const taps = bf16ToF32(32, conv_taps_bf16);
    var want: [3 * 8]f32 = undefined;
    for (&want, conv_want) |*w, v| w.* = @floatCast(v);
    var out: [3 * 8]f32 = undefined;
    var history: [3 * 8]f32 = undefined;

    var reversed = taps;
    for (0..8) |c| std.mem.reverse(f32, reversed[c * 4 ..][0..4]);
    convOutputs(&reversed, &out, &history);
    try std.testing.expect(!isClose(&want, &out, tolerance));

    var rotated = taps;
    for (0..8) |c| std.mem.rotate(f32, rotated[c * 4 ..][0..4], 1);
    convOutputs(&rotated, &out, &history);
    try std.testing.expect(!isClose(&want, &out, tolerance));
}

fn decayOutputs(a_log: *const [24]f32, dt_bias: *const [24]f32) [24]f32 {
    var out: [24]f32 = undefined;
    for (&out, a_log, dt_bias, decay_inputs) |*o, a, b, d| o.* = gdp.logDecay(a, d, b);
    return out;
}

fn expectDecay(got: *const [24]f32) !void {
    for (decay_want, got, 0..) |w, g, h| {
        if (!(@abs(@as(f64, g) - w) <= 1e-5 * @abs(w))) {
            std.debug.print("head {d}: expected {d} got {d}\n", .{ h, w, g });
            return error.TestExpectedApproxEqual;
        }
    }
}

test "gdp: decay gate of real layer 0 matches numpy for 24 heads" {
    const a_log = bf16ToF32(24, a_log_bf16);
    const dt_bias = bf16ToF32(24, dt_bias_bf16);
    try expectDecay(&decayOutputs(&a_log, &dt_bias));
}

test "gdp: decay gate check rejects a missing bias and a missing exp" {
    const a_log = bf16ToF32(24, a_log_bf16);
    const dt_bias = bf16ToF32(24, dt_bias_bf16);
    const zero_bias: [24]f32 = @splat(0);
    try std.testing.expectError(error.TestExpectedApproxEqual, expectDecay(&decayOutputs(&a_log, &zero_bias)));

    var logs = a_log;
    for (&logs) |*v| v.* = @exp(v.*);
    try std.testing.expectError(error.TestExpectedApproxEqual, expectDecay(&decayOutputs(&logs, &dt_bias)));
}

/// Random weights of a small mixer. The rows of its matrices are whole vectors, and the value heads have
/// more rows than the block form takes together.
const Made = struct {
    arena: std.heap.ArenaAllocator,
    w: gdp.Weights,

    const shape: gdp.Shape = .{ .dim = 24, .heads = 3, .qk_dim = 32, .v_dim = 21, .householder = 3, .conv_kernel = 4, .norm_eps = 1e-5 };

    fn init(gpa: std.mem.Allocator, r: std.Random) !Made {
        var self: Made = .{ .arena = .init(gpa), .w = undefined };
        errdefer self.arena.deinit();
        const a = self.arena.allocator();
        const s = shape;
        const k = s.heads * s.qk_dim;
        const v = s.heads * s.v_dim;
        self.w = .{
            .attention_norm = &.{},
            .wq = try matrix(a, r, k, s.dim),
            .wk = try matrix(a, r, k * s.householder, s.dim),
            .wv = try matrix(a, r, v * s.householder, s.dim),
            .wo = try matrix(a, r, s.dim, v),
            .wo_gate = try matrix(a, r, v, s.dim),
            .w_beta = try matrix(a, r, s.heads * s.householder, s.dim),
            .w_decay = try matrix(a, r, s.heads, s.dim),
            .a_log = try values(a, r, s.heads),
            .dt_bias = try values(a, r, s.heads),
            .q_conv = try values(a, r, k * s.conv_kernel),
            .k_conv = try values(a, r, k * s.householder * s.conv_kernel),
            .v_conv = try values(a, r, v * s.householder * s.conv_kernel),
            .o_norm = try values(a, r, v),
            .connection = std.mem.zeroes(nemo_loader.Connection),
        };
        return self;
    }

    fn values(a: std.mem.Allocator, r: std.Random, n: usize) ![]f32 {
        const out = try a.alloc(f32, n);
        for (out) |*v| v.* = r.floatNorm(f32) * 0.3;
        return out;
    }

    fn matrix(a: std.mem.Allocator, r: std.Random, rows: u64, cols: u64) !Tensor {
        return .{ .name = "made up", .dims = try a.dupe(u64, &.{ rows, cols }), .quant = .f32, .data = std.mem.sliceAsBytes(try values(a, r, rows * cols)) };
    }
};

test "gdp: long runs of rows leave the bits that single tokens leave" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(17);
    var made: Made = try .init(gpa, prng.random());
    defer made.arena.deinit();
    const a = made.arena.allocator();
    const sh = Made.shape;
    const pool = try pool_mod.Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    const pooled: Context = .{ .pool = pool, .ways = pool.slots() };

    // Each pass has runs of these lengths for the chats in turn, and the states go on from pass to pass.
    const passes = [_][]const usize{ &.{8}, &.{ 9, 1, 30 }, &.{ 2, 33 }, &.{256}, &.{ 100, 64, 92 }, &.{ 1, 1, 1 }, &.{17} };
    for ([_]*const Context{ &.{}, &pooled }) |exec| {
        var batch = try gdp.Batch.alloc(gpa, exec, sh, gdp.max_block);
        defer batch.free(gpa);
        var want: [3]gdp.State = undefined;
        var got: [3]gdp.State = undefined;
        for (&want, &got) |*x, *y| {
            x.* = try gdp.State.alloc(a, exec, sh);
            y.* = try gdp.State.alloc(a, exec, sh);
        }
        const single = try a.alloc(f32, sh.dim);
        for (passes) |lengths| {
            var states: [gdp.max_block]*gdp.State = undefined;
            var xs: [gdp.max_block][]const f32 = undefined;
            var outs: [gdp.max_block][]f32 = undefined;
            var n: usize = 0;
            for (lengths, 0..) |length, c| for (0..length) |_| {
                states[n] = &got[c];
                xs[n] = try Made.values(a, prng.random(), sh.dim);
                outs[n] = try a.alloc(f32, sh.dim);
                n += 1;
            };
            try gdp.stepRows(exec, states[0..n], &batch, made.w, xs[0..n], outs[0..n]);
            n = 0;
            for (lengths, 0..) |length, c| for (0..length) |_| {
                try gdp.step(exec, &want[c], made.w, xs[n], single);
                try std.testing.expectEqualSlices(f32, single, outs[n]);
                n += 1;
            };
            for (want, got) |x, y| {
                try std.testing.expectEqualSlices(f32, x.s, y.s);
                try std.testing.expectEqualSlices(f32, x.conv, y.conv);
            }
        }
    }
}
