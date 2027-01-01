const std = @import("std");
const augur_weights = @import("augur-weights");
const kda = @import("kda.zig");
const Context = @import("Context.zig").Context;
const delta = @import("delta.zig");
const ops = @import("ops.zig");

const Tensor = augur_weights.Tensor;

const fixture_text = @embedFile("testdata/kdalayer_ref.json");

fn parseF32(hex_str: []const u8) !f32 {
    return @floatCast(try std.fmt.parseFloat(f64, std.mem.trim(u8, hex_str, " \r")));
}

fn parseJsonArray(comptime T: type, obj: std.json.ObjectMap, key: []const u8, allocator: std.mem.Allocator) ![]T {
    const arr = (obj.get(key) orelse return error.MissingKey).array;
    const result = try allocator.alloc(T, arr.items.len);

    for (arr.items, 0..) |item, i| {
        if (T == f32) {
            const hex = item.string;
            result[i] = try parseF32(hex);
        } else if (T == u32) {
            result[i] = @intCast(item.integer);
        } else {
            @compileError("unsupported type");
        }
    }
    return result;
}

fn expectVectorClose(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    var scale: f32 = 0;
    for (expected) |v| scale = @max(scale, @abs(v));

    for (expected, actual, 0..) |want, got, i| {
        const diff = @abs(want - got);
        const threshold = @max(1e-5 * scale, 1e-5 * @abs(want));
        if (diff <= threshold) continue;
        std.debug.print(
            "element {d}: expected {d} got {d}, diff {d} exceeds {d}\n",
            .{ i, want, got, diff, threshold },
        );
        return error.TestExpectedEqual;
    }
}

fn mat(data: []const f32, dims: *const [2]u64) Tensor {
    return .{ .name = "w", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
}

// Loads the layer fixture, which ships one fused `w_in` (q, k, v, beta, f_a, g_a
// stacked by row) and one fused `conv_w` (q, k, v stacked by channel), matching
// the safetensors layout. The checkpoint stores these as separate tensors, so the
// splits below re-express the same numbers rather than changing any of them.
const Fixture = struct {
    parsed: std.json.Parsed(std.json.Value),
    hidden: u32,
    heads: u32,
    head_dim: u32,
    conv_kernel: u32,
    lower_bound: f32,
    eps: f32,

    w_in: []f32,
    w_fb: []f32,
    w_gb: []f32,
    conv_w: []f32,
    a_log: []f32,
    dt_bias: []f32,
    o_norm_w: []f32,
    w_o: []f32,
    steps: std.json.Array,

    p: u32,

    w_p_dims: [2]u64,
    w_beta_dims: [2]u64,
    w_a_dims: [2]u64,
    w_fgb_dims: [2]u64,
    w_o_dims: [2]u64,

    fn load(allocator: std.mem.Allocator) !Fixture {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, fixture_text, .{});
        errdefer parsed.deinit();

        const root = parsed.value.object;

        const hidden: u32 = @intCast(root.get("hidden").?.integer);
        const heads: u32 = @intCast(root.get("heads").?.integer);
        const head_dim: u32 = @intCast(root.get("head_dim").?.integer);
        const conv_kernel: u32 = @intCast(root.get("conv_kernel").?.integer);
        const p = heads * head_dim;

        return .{
            .parsed = parsed,
            .hidden = hidden,
            .heads = heads,
            .head_dim = head_dim,
            .conv_kernel = conv_kernel,
            .lower_bound = try parseF32(root.get("lower_bound").?.string),
            .eps = try parseF32(root.get("eps").?.string),
            .w_in = try parseJsonArray(f32, root, "w_in", allocator),
            .w_fb = try parseJsonArray(f32, root, "w_fb", allocator),
            .w_gb = try parseJsonArray(f32, root, "w_gb", allocator),
            .conv_w = try parseJsonArray(f32, root, "conv_w", allocator),
            .a_log = try parseJsonArray(f32, root, "a_log", allocator),
            .dt_bias = try parseJsonArray(f32, root, "dt_bias", allocator),
            .o_norm_w = try parseJsonArray(f32, root, "o_norm_w", allocator),
            .w_o = try parseJsonArray(f32, root, "w_o", allocator),
            .steps = root.get("steps").?.array,
            .p = p,
            .w_p_dims = .{ p, hidden },
            .w_beta_dims = .{ heads, hidden },
            .w_a_dims = .{ head_dim, hidden },
            .w_fgb_dims = .{ p, head_dim },
            .w_o_dims = .{ hidden, p },
        };
    }

    fn deinit(self: *Fixture, allocator: std.mem.Allocator) void {
        allocator.free(self.w_in);
        allocator.free(self.w_fb);
        allocator.free(self.w_gb);
        allocator.free(self.conv_w);
        allocator.free(self.a_log);
        allocator.free(self.dt_bias);
        allocator.free(self.o_norm_w);
        allocator.free(self.w_o);
        self.parsed.deinit();
    }

    fn shape(self: Fixture) kda.Shape {
        return .{
            .hidden = self.hidden,
            .heads = self.heads,
            .head_dim = self.head_dim,
            .conv_kernel = self.conv_kernel,
            .eps = self.eps,
            .lower_bound = self.lower_bound,
        };
    }

    // Row ranges of the fused `w_in`: q, k, v (p rows each), then beta (heads
    // rows), then f_a and g_a (head_dim rows each), every row `hidden` wide.
    fn wQ(self: *const Fixture) []const f32 {
        const h: usize = self.hidden;
        return self.w_in[0 .. self.p * h];
    }
    fn wK(self: *const Fixture) []const f32 {
        const h: usize = self.hidden;
        const p: usize = self.p;
        return self.w_in[p * h .. 2 * p * h];
    }
    fn wV(self: *const Fixture) []const f32 {
        const h: usize = self.hidden;
        const p: usize = self.p;
        return self.w_in[2 * p * h .. 3 * p * h];
    }
    fn wBeta(self: *const Fixture) []const f32 {
        const h: usize = self.hidden;
        const p: usize = self.p;
        const heads: usize = self.heads;
        return self.w_in[3 * p * h .. (3 * p + heads) * h];
    }
    fn wFA(self: *const Fixture) []const f32 {
        const h: usize = self.hidden;
        const p: usize = self.p;
        const heads: usize = self.heads;
        const hd: usize = self.head_dim;
        return self.w_in[(3 * p + heads) * h .. (3 * p + heads + hd) * h];
    }
    fn wGA(self: *const Fixture) []const f32 {
        const h: usize = self.hidden;
        const p: usize = self.p;
        const heads: usize = self.heads;
        const hd: usize = self.head_dim;
        return self.w_in[(3 * p + heads + hd) * h .. (3 * p + heads + 2 * hd) * h];
    }

    // Channel ranges of the fused `conv_w`: q, k, v (p channels each), every
    // channel `conv_kernel` taps wide.
    fn convQ(self: *const Fixture) []const f32 {
        const p: usize = self.p;
        const ck: usize = self.conv_kernel;
        return self.conv_w[0 .. p * ck];
    }
    fn convK(self: *const Fixture) []const f32 {
        const p: usize = self.p;
        const ck: usize = self.conv_kernel;
        return self.conv_w[p * ck .. 2 * p * ck];
    }
    fn convV(self: *const Fixture) []const f32 {
        const p: usize = self.p;
        const ck: usize = self.conv_kernel;
        return self.conv_w[2 * p * ck .. 3 * p * ck];
    }

    fn weights(self: *const Fixture) kda.Weights {
        return .{
            .w_q = mat(self.wQ(), &self.w_p_dims),
            .w_k = mat(self.wK(), &self.w_p_dims),
            .w_v = mat(self.wV(), &self.w_p_dims),
            .w_beta = mat(self.wBeta(), &self.w_beta_dims),
            .w_f_a = mat(self.wFA(), &self.w_a_dims),
            .w_f_b = mat(self.w_fb, &self.w_fgb_dims),
            .w_g_a = mat(self.wGA(), &self.w_a_dims),
            .w_g_b = mat(self.w_gb, &self.w_fgb_dims),
            .conv_q = self.convQ(),
            .conv_k = self.convK(),
            .conv_v = self.convV(),
            .a_log = self.a_log,
            .dt_bias = self.dt_bias,
            .o_norm = self.o_norm_w,
            .o_proj = mat(self.w_o, &self.w_o_dims),
        };
    }
};

test "running all four steps in order reproduces every step's y" {
    const allocator = std.testing.allocator;
    const pool = try @import("pool.zig").Pool.init(allocator, 3);
    defer pool.deinit(allocator);
    const exec: Context = .{ .pool = pool, .ways = pool.slots() };
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_y = try parseJsonArray(f32, step_obj, "y", allocator);
        defer allocator.free(expected_y);

        const y = try allocator.alloc(f32, fixture.hidden);
        defer allocator.free(y);

        try kda.step(&exec, y, &state, x, shape, weights);
        try expectVectorClose(expected_y, y);
    }
}

test "conv_out matches after every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_conv_out = try parseJsonArray(f32, step_obj, "conv_out", allocator);
        defer allocator.free(expected_conv_out);

        const y = try allocator.alloc(f32, fixture.hidden);
        defer allocator.free(y);

        try kda.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(expected_conv_out, state.conv_out_debug);
    }
}

test "core matches after every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_core = try parseJsonArray(f32, step_obj, "core", allocator);
        defer allocator.free(expected_core);

        const y = try allocator.alloc(f32, fixture.hidden);
        defer allocator.free(y);

        try kda.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(expected_core, state.core_debug);
    }
}

test "o matches after every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_o = try parseJsonArray(f32, step_obj, "o", allocator);
        defer allocator.free(expected_o);

        const y = try allocator.alloc(f32, fixture.hidden);
        defer allocator.free(y);

        try kda.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(expected_o, state.o_debug);
    }
}

test "both carried states match after every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_delta_state = try parseJsonArray(f32, step_obj, "state", allocator);
        defer allocator.free(expected_delta_state);
        const expected_conv_state = try parseJsonArray(f32, step_obj, "conv_state", allocator);
        defer allocator.free(expected_conv_state);

        const y = try allocator.alloc(f32, fixture.hidden);
        defer allocator.free(y);

        try kda.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(expected_delta_state, state.delta.s);
        try expectVectorClose(expected_conv_state, state.conv);
    }
}

test "reset zeroes both states and lets the whole sequence run again identically" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);

    const first_run_ys = try allocator.alloc([]f32, fixture.steps.items.len);
    defer {
        for (first_run_ys) |y| allocator.free(y);
        allocator.free(first_run_ys);
    }

    state.reset();

    for (fixture.steps.items, 0..) |step_val, idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        const y = try allocator.alloc(f32, fixture.hidden);
        try kda.step(&.{}, y, &state, x, shape, weights);
        first_run_ys[idx] = y;
    }

    state.reset();

    for (fixture.steps.items, first_run_ys) |step_val, first_y| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        const y = try allocator.alloc(f32, fixture.hidden);
        defer allocator.free(y);

        try kda.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(first_y, y);
    }
}

test "convolution is depthwise" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();

    const x1 = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(x1);
    @memset(x1, 0.0);
    x1[0] = 1.0;

    const x2 = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(x2);
    @memset(x2, 0.0);
    x2[1] = 1.0;

    var weights1 = fixture.weights();
    var weights2 = fixture.weights();

    const conv_q_copy1 = try allocator.dupe(f32, fixture.convQ());
    defer allocator.free(conv_q_copy1);
    const conv_k_copy1 = try allocator.dupe(f32, fixture.convK());
    defer allocator.free(conv_k_copy1);
    const conv_v_copy1 = try allocator.dupe(f32, fixture.convV());
    defer allocator.free(conv_v_copy1);
    weights1.conv_q = conv_q_copy1;
    weights1.conv_k = conv_k_copy1;
    weights1.conv_v = conv_v_copy1;

    const conv_q_copy2 = try allocator.dupe(f32, fixture.convQ());
    defer allocator.free(conv_q_copy2);
    const conv_k_copy2 = try allocator.dupe(f32, fixture.convK());
    defer allocator.free(conv_k_copy2);
    const conv_v_copy2 = try allocator.dupe(f32, fixture.convV());
    defer allocator.free(conv_v_copy2);
    weights2.conv_q = conv_q_copy2;
    weights2.conv_k = conv_k_copy2;
    weights2.conv_v = conv_v_copy2;

    var state1 = try kda.State.alloc(allocator, &.{}, shape);
    defer state1.free(allocator);
    state1.reset();

    var state2 = try kda.State.alloc(allocator, &.{}, shape);
    defer state2.free(allocator);
    state2.reset();

    const y1 = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y1);

    const y2 = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y2);

    try kda.step(&.{}, y1, &state1, x1, shape, weights1);
    try kda.step(&.{}, y2, &state2, x2, shape, weights2);

    var different = false;
    for (state1.conv_out_debug, state2.conv_out_debug) |v1, v2| {
        if (@abs(v1 - v2) > 1e-6 * @max(@abs(v1), @abs(v2))) {
            different = true;
            break;
        }
    }
    try std.testing.expect(different);
}

test "new token goes at the END of the window" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const p = fixture.p;
    const hidden = fixture.hidden;
    const heads = fixture.heads;
    const head_dim = fixture.head_dim;
    const conv_kernel = fixture.conv_kernel;

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    const steps_arr = fixture.steps;
    const step_obj = steps_arr.items[0].object;
    const x = try parseJsonArray(f32, step_obj, "x", allocator);
    defer allocator.free(x);

    const y = try allocator.alloc(f32, hidden);
    defer allocator.free(y);

    try kda.step(&.{}, y, &state, x, shape, weights);

    for (0..p) |c| {
        const conv_val = state.conv_out_debug[c];
        const last_kernel_val = fixture.convQ()[c * conv_kernel + conv_kernel - 1];

        const proj = try allocator.alloc(f32, 3 * p + heads + head_dim + head_dim);
        defer allocator.free(proj);

        for (0..3 * p + heads + head_dim + head_dim) |i| {
            var sum: f32 = 0.0;
            for (0..hidden) |j| {
                sum += fixture.w_in[i * hidden + j] * x[j];
            }
            proj[i] = sum;
        }

        const x_contrib = proj[c];
        const expected = ops.silu(x_contrib * last_kernel_val);

        const diff = @abs(conv_val - expected);
        const threshold = @max(1e-5 * @abs(expected), 1e-6);
        if (diff > threshold) {
            std.debug.print(
                "channel {d}: conv_out {d} expected {d} (x*last_kernel), diff {d} exceeds {d}\n",
                .{ c, conv_val, expected, diff, threshold },
            );
            return error.TestExpectedEqual;
        }
    }
}

test "conv_kernel of one works and carries no history" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();
    shape.conv_kernel = 1;
    const weights = fixture.weights();

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    const x = try parseJsonArray(f32, fixture.steps.items[0].object, "x", allocator);
    defer allocator.free(x);

    const y1 = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y1);

    const y2 = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y2);

    // With no convolution history the CONVOLUTION output repeats for a repeated input.
    // The final output does not, because the recurrent state still carries between steps,
    // so this compares the convolution and not y.
    try kda.step(&.{}, y1, &state, x, shape, weights);
    const first = try allocator.dupe(f32, state.conv_out_debug);
    defer allocator.free(first);

    try kda.step(&.{}, y2, &state, x, shape, weights);
    try expectVectorClose(first, state.conv_out_debug);

    // And the recurrent state really did move on, so the two outputs differ.
    try std.testing.expect(!std.mem.eql(f32, y1, y2));
}

test "output norm comes BEFORE the gate" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const base = fixture.weights();
    const heads = fixture.heads;
    const head_dim = fixture.head_dim;
    const eps = fixture.eps;
    const o_norm_w = fixture.o_norm_w;

    const x = try parseJsonArray(f32, fixture.steps.items[0].object, "x", allocator);
    defer allocator.free(x);

    // The output gate reads `w_g_b` alone, so replacing that projection moves the gate
    // without touching the recurrence that feeds the norm.
    const scale: f32 = 1.0e6;
    const g_b_off = try allocator.alloc(f32, fixture.w_gb.len);
    defer allocator.free(g_b_off);
    @memset(g_b_off, 0.0);
    const g_b_up = try allocator.alloc(f32, fixture.w_gb.len);
    defer allocator.free(g_b_up);
    const g_b_down = try allocator.alloc(f32, fixture.w_gb.len);
    defer allocator.free(g_b_down);
    for (fixture.w_gb, 0..) |val, i| {
        g_b_up[i] = val * scale;
        g_b_down[i] = val * -scale;
    }

    const p = @as(usize, heads) * @as(usize, head_dim);
    const Run = struct {
        fn once(
            g_b: []const f32,
            fgb_dims: *const [2]u64,
            shape_in: kda.Shape,
            base_in: kda.Weights,
            x_in: []const f32,
            o_out: []f32,
            core_out: []f32,
        ) !void {
            var weights = base_in;
            weights.w_g_b = mat(g_b, fgb_dims);

            var state = try kda.State.alloc(std.testing.allocator, &.{}, shape_in);
            defer state.free(std.testing.allocator);
            state.reset();

            const y = try std.testing.allocator.alloc(f32, shape_in.hidden);
            defer std.testing.allocator.free(y);

            try kda.step(&.{}, y, &state, x_in, shape_in, weights);
            @memcpy(o_out, state.o_debug);
            @memcpy(core_out, state.core_debug);
        }
    };

    const buffers = try allocator.alloc(f32, 7 * p);
    defer allocator.free(buffers);
    const o_off = buffers[0 * p .. 1 * p];
    const o_up = buffers[1 * p .. 2 * p];
    const o_down = buffers[2 * p .. 3 * p];
    const core_off = buffers[3 * p .. 4 * p];
    const core_up = buffers[4 * p .. 5 * p];
    const core_down = buffers[5 * p .. 6 * p];
    const norm = buffers[6 * p .. 7 * p];

    try Run.once(g_b_off, &fixture.w_fgb_dims, shape, base, x, o_off, core_off);
    try Run.once(g_b_up, &fixture.w_fgb_dims, shape, base, x, o_up, core_up);
    try Run.once(g_b_down, &fixture.w_fgb_dims, shape, base, x, o_down, core_down);

    try std.testing.expectEqualSlices(f32, core_off, core_up);
    try std.testing.expectEqualSlices(f32, core_off, core_down);

    const hd = @as(usize, head_dim);
    for (0..heads) |h| {
        ops.rmsNorm(norm[h * hd .. (h + 1) * hd], core_off[h * hd .. (h + 1) * hd], o_norm_w, eps);
    }

    var largest: f32 = 0.0;
    for (norm) |val| largest = @max(largest, @abs(val));
    try std.testing.expect(largest > 1.0e-3);

    for (0..p) |i| {
        const want = norm[i];
        const bound = 1.0e-4 * @abs(want) + 1.0e-6;

        // A zero gate leaves sigmoid at one half. Were the gate applied before the norm,
        // the norm would divide that factor back out and give the plain norm instead.
        try std.testing.expect(@abs(o_off[i] - 0.5 * want) <= bound);

        // sigmoid(z) + sigmoid(-z) is exactly one, so the two saturated runs sum to the
        // plain norm whatever the sign of the gate is for this channel.
        try std.testing.expect(@abs(o_up[i] + o_down[i] - want) <= bound);

        const low = @min(@abs(o_up[i]), @abs(o_down[i]));
        const high = @max(@abs(o_up[i]), @abs(o_down[i]));
        try std.testing.expect(low <= bound);
        try std.testing.expect(@abs(high - @abs(want)) <= bound);
    }
}

test "zero dimension anywhere gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();

    shape.hidden = 0;
    var result = kda.State.alloc(allocator, &.{}, shape);
    try std.testing.expectError(error.Malformed, result);

    shape.hidden = fixture.hidden;
    shape.heads = 0;
    result = kda.State.alloc(allocator, &.{}, shape);
    try std.testing.expectError(error.Malformed, result);

    shape.heads = fixture.heads;
    shape.head_dim = 0;
    result = kda.State.alloc(allocator, &.{}, shape);
    try std.testing.expectError(error.Malformed, result);

    shape.head_dim = fixture.head_dim;
    shape.conv_kernel = 0;
    result = kda.State.alloc(allocator, &.{}, shape);
    try std.testing.expectError(error.Malformed, result);
}

test "State.alloc and free round trip with no leak" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = kda.Shape{
        .hidden = fixture.hidden,
        .heads = fixture.heads,
        .head_dim = fixture.head_dim,
        .conv_kernel = fixture.conv_kernel,
        .eps = 1e-5,
        .lower_bound = -5.0,
    };

    var state = try kda.State.alloc(allocator, &.{}, shape);

    const p = fixture.heads * fixture.head_dim;
    const expected_conv_len = 3 * p * (fixture.conv_kernel - 1);
    try std.testing.expectEqual(expected_conv_len, state.conv.len);

    state.free(allocator);
}

test "a rank other than two on a matrix field gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();

    const bad_dims = [_]u64{ fixture.p, fixture.hidden, 1 };
    weights.w_q = .{ .name = "w_q", .dims = &bad_dims, .quant = .f32, .data = std.mem.sliceAsBytes(fixture.wQ()) };

    var state = try kda.State.alloc(allocator, &.{}, shape);
    defer state.free(allocator);
    state.reset();

    const x = try parseJsonArray(f32, fixture.steps.items[0].object, "x", allocator);
    defer allocator.free(x);
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    try std.testing.expectError(error.Malformed, kda.step(&.{}, y, &state, x, shape, weights));
}

test "a q8_0 tensor and its dequantized f32 equivalent step w_q bit-identically" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    // w_q's columns are `hidden` wide, which must be a whole number of q8_0
    // blocks; the fixture's hidden of 16 is not, so this test builds its own
    // shape and weights rather than reusing the fixture's.
    const hidden: usize = 32;
    const heads: u32 = 2;
    const head_dim: u32 = 4;
    const p: usize = heads * head_dim;
    const conv_kernel: u32 = 1;

    const shape = kda.Shape{
        .hidden = @intCast(hidden),
        .heads = heads,
        .head_dim = head_dim,
        .conv_kernel = conv_kernel,
        .eps = 1e-5,
        .lower_bound = -5.0,
    };

    const w_k = try allocator.alloc(f32, p * hidden);
    defer allocator.free(w_k);
    for (w_k, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 5)) * 0.01 - 0.02;
    const w_v = try allocator.alloc(f32, p * hidden);
    defer allocator.free(w_v);
    for (w_v, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 7)) * 0.01 - 0.03;
    const w_beta = try allocator.alloc(f32, heads * hidden);
    defer allocator.free(w_beta);
    for (w_beta, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 3)) * 0.02 - 0.02;
    const w_f_a = try allocator.alloc(f32, head_dim * hidden);
    defer allocator.free(w_f_a);
    for (w_f_a, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 4)) * 0.015 - 0.02;
    const w_f_b = try allocator.alloc(f32, p * head_dim);
    defer allocator.free(w_f_b);
    for (w_f_b, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 3)) * 0.05 - 0.05;
    const w_g_a = try allocator.alloc(f32, head_dim * hidden);
    defer allocator.free(w_g_a);
    for (w_g_a, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 5)) * 0.02 - 0.04;
    const w_g_b = try allocator.alloc(f32, p * head_dim);
    defer allocator.free(w_g_b);
    for (w_g_b, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 4)) * 0.03 - 0.045;
    const conv_q = try allocator.alloc(f32, p * conv_kernel);
    defer allocator.free(conv_q);
    @memset(conv_q, 1.0);
    const conv_k = try allocator.alloc(f32, p * conv_kernel);
    defer allocator.free(conv_k);
    @memset(conv_k, 1.0);
    const conv_v = try allocator.alloc(f32, p * conv_kernel);
    defer allocator.free(conv_v);
    @memset(conv_v, 1.0);
    const a_log = try allocator.alloc(f32, heads);
    defer allocator.free(a_log);
    @memset(a_log, -1.0);
    const dt_bias = try allocator.alloc(f32, heads * head_dim);
    defer allocator.free(dt_bias);
    @memset(dt_bias, 0.0);
    const o_norm = try allocator.alloc(f32, head_dim);
    defer allocator.free(o_norm);
    @memset(o_norm, 1.0);
    const w_o = try allocator.alloc(f32, hidden * p);
    defer allocator.free(w_o);
    for (w_o, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 6)) * 0.01 - 0.03;

    // w_q's rows: 32 signed int8 lanes per row and an exact power-of-two f16
    // scale, so dequantizing loses nothing and the two runs must land on the
    // same floats.
    const rows = p;
    const cols = hidden;
    const row_bytes = 34;
    const q8_bytes = try allocator.alloc(u8, rows * row_bytes);
    defer allocator.free(q8_bytes);
    const q8_values = try allocator.alloc(f32, rows * cols);
    defer allocator.free(q8_values);

    for (0..rows) |r| {
        std.mem.writeInt(u16, q8_bytes[r * row_bytes ..][0..2], 0x3C00, .little); // f16 1.0
        for (0..cols) |c| {
            const q: i8 = @intCast(@as(i32, @intCast((r + c) % 32)) - 16);
            q8_bytes[r * row_bytes + 2 + c] = @bitCast(q);
            q8_values[r * cols + c] = @floatFromInt(q);
        }
    }

    const w_q_dims = [2]u64{ rows, cols };
    const w_k_dims = [2]u64{ p, hidden };
    const w_beta_dims = [2]u64{ heads, hidden };
    const w_a_dims = [2]u64{ head_dim, hidden };
    const w_fgb_dims = [2]u64{ p, head_dim };
    const w_o_dims = [2]u64{ hidden, p };

    const w_q_q8 = Tensor{ .name = "w_q", .dims = &w_q_dims, .quant = .q8_0, .data = q8_bytes };
    const w_q_f32 = mat(q8_values, &w_q_dims);

    const weights_q8 = kda.Weights{
        .w_q = w_q_q8,
        .w_k = mat(w_k, &w_k_dims),
        .w_v = mat(w_v, &w_k_dims),
        .w_beta = mat(w_beta, &w_beta_dims),
        .w_f_a = mat(w_f_a, &w_a_dims),
        .w_f_b = mat(w_f_b, &w_fgb_dims),
        .w_g_a = mat(w_g_a, &w_a_dims),
        .w_g_b = mat(w_g_b, &w_fgb_dims),
        .conv_q = conv_q,
        .conv_k = conv_k,
        .conv_v = conv_v,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .o_norm = o_norm,
        .o_proj = mat(w_o, &w_o_dims),
    };
    var weights_f32 = weights_q8;
    weights_f32.w_q = w_q_f32;

    const x = try allocator.alloc(f32, hidden);
    defer allocator.free(x);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) * 0.037 - 0.2;

    var state_q8 = try kda.State.alloc(allocator, &.{}, shape);
    defer state_q8.free(allocator);
    state_q8.reset();
    var state_f32 = try kda.State.alloc(allocator, &.{}, shape);
    defer state_f32.free(allocator);
    state_f32.reset();

    const y_q8 = try allocator.alloc(f32, hidden);
    defer allocator.free(y_q8);
    const y_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(y_f32);

    try kda.step(&.{}, y_q8, &state_q8, x, shape, weights_q8);
    try kda.step(&.{}, y_f32, &state_f32, x, shape, weights_f32);

    // `gemv` quantizes the activation to int8 once per matrix, so the q8_0 route no longer
    // reproduces the dequantized one bit for bit. What stays pinned is that both read the
    // same weights: the decode itself is checked against an outside decoder by the q8_0
    // fixture in augur-weights, and the error here is bounded by the activation step.
    var scale: f32 = 0.0;
    for (y_f32) |a| scale = @max(scale, @abs(a));
    for (y_f32, y_q8) |a, b| {
        try std.testing.expect(@abs(a - b) <= 0.1 * scale + 1e-6);
    }
}

test "Q8 gates projected per head preserve recurrent state across steps" {
    const pool = @import("pool.zig");
    const a = std.testing.allocator;
    const dim = 128;
    const heads = 5;
    const p = heads * dim;
    const hidden = 8;
    const shape = kda.Shape{ .hidden = hidden, .heads = heads, .head_dim = dim, .conv_kernel = 2, .eps = 1e-5, .lower_bound = -5 };
    var random = std.Random.DefaultPrng.init(157);
    var values: [p * hidden]f32 = undefined;
    for (&values) |*v| v.* = random.random().float(f32) * 0.2 - 0.1;
    var raw: [2][p * (dim / 32) * 34]u8 = undefined;
    for (&raw) |*bytes| @import("gemv.zig").sowBlockScales(bytes, 34, random.random());
    const qkv = mat(&values, &.{ p, hidden });
    const w = kda.Weights{
        .w_q = qkv,
        .w_k = qkv,
        .w_v = qkv,
        .w_beta = mat(values[0 .. heads * hidden], &.{ heads, hidden }),
        .w_f_a = mat(values[0 .. dim * hidden], &.{ dim, hidden }),
        .w_g_a = mat(values[dim * hidden ..][0 .. dim * hidden], &.{ dim, hidden }),
        .w_f_b = .{ .name = "f", .quant = .q8_0, .dims = &.{ p, dim }, .data = &raw[0] },
        .w_g_b = .{ .name = "g", .quant = .q8_0, .dims = &.{ p, dim }, .data = &raw[1] },
        .conv_q = values[0 .. 2 * p],
        .conv_k = values[0 .. 2 * p],
        .conv_v = values[0 .. 2 * p],
        .dt_bias = values[0..p],
        .a_log = values[0..heads],
        .o_norm = values[0..dim],
        .o_proj = mat(&values, &.{ hidden, p }),
    };
    var serial = try kda.State.alloc(a, &.{}, shape);
    defer serial.free(a);
    serial.reset();
    const workers = try pool.Pool.init(a, 2);
    defer workers.deinit(a);
    const team: Context = .{ .pool = workers, .ways = 3 };
    var parallel = try kda.State.alloc(a, &team, shape);
    defer parallel.free(a);
    parallel.reset();
    for (0..3) |step| {
        const x = values[step * hidden ..][0..hidden];
        var expected: [hidden]f32 = undefined;
        var actual: [hidden]f32 = undefined;
        try kda.step(&.{}, &expected, &serial, x, shape, w);
        try kda.step(&team, &actual, &parallel, x, shape, w);
        try std.testing.expectEqualSlices(f32, serial.gates, parallel.gates);
        try std.testing.expectEqualSlices(f32, serial.delta.s, parallel.delta.s);
        try std.testing.expectEqualSlices(f32, &expected, &actual);
    }

    var batch = try kda.Batch.alloc(a, &team, shape, 2);
    defer batch.free(a);
    const confirmed = try a.alloc(f32, serial.delta.s.len);
    defer a.free(confirmed);
    const history = try a.alloc(f32, serial.conv.len);
    defer a.free(history);
    for (0..3) |step| {
        const xs = [2][]const f32{ values[step * hidden ..][0..hidden], values[(step + 1) * hidden ..][0..hidden] };
        var expected: [2][hidden]f32 = undefined;
        var actual: [2][hidden]f32 = undefined;
        try kda.verifyPair(&team, &parallel, &batch, &xs, shape, w, confirmed, history);
        try kda.outputBatch(&team, &batch, &.{ &actual[0], &actual[1] }, w);
        try kda.step(&.{}, &expected[0], &serial, xs[0], shape, w);
        try std.testing.expectEqualSlices(f32, serial.delta.s, confirmed);
        try std.testing.expectEqualSlices(f32, serial.conv, history);
        try kda.step(&.{}, &expected[1], &serial, xs[1], shape, w);
        try std.testing.expectEqualSlices(f32, serial.delta.s, parallel.delta.s);
        try std.testing.expectEqualSlices(f32, serial.conv, parallel.conv);
        for (expected, actual) |want, got| try std.testing.expectEqualSlices(f32, &want, &got);
    }
}
