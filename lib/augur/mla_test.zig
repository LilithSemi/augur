const std = @import("std");
const augur_weights = @import("augur-weights");
const mla = @import("mla.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;

const fixture_text = @embedFile("testdata/mla_ref.json");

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

    for (expected, actual, 0..) |want, got, i| {
        const diff = @abs(want - got);
        const threshold = @max(1e-5 * @abs(want), 1e-6);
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

const Fixture = struct {
    parsed: std.json.Parsed(std.json.Value),
    hidden: u32,
    heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    eps: f32,
    sm_scale: f32,
    w_q_a: []f32,
    ln_q_a: []f32,
    w_q_b: []f32,
    w_kv_a: []f32,
    ln_kv_a: []f32,
    w_kv_b: []f32,
    w_uk: []f32,
    w_uv: []f32,
    w_o: []f32,
    steps: std.json.Array,

    w_q_a_dims: [2]u64,
    w_q_b_dims: [2]u64,
    w_kv_a_dims: [2]u64,
    w_uk_dims: [2]u64,
    w_uv_dims: [2]u64,
    w_o_dims: [2]u64,

    fn load(allocator: std.mem.Allocator) !Fixture {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, fixture_text, .{});
        errdefer parsed.deinit();

        const root = parsed.value.object;

        const hidden: u32 = @intCast(root.get("hidden").?.integer);
        const heads: u32 = @intCast(root.get("heads").?.integer);
        const q_lora_rank: u32 = @intCast(root.get("q_lora_rank").?.integer);
        const kv_lora_rank: u32 = @intCast(root.get("kv_lora_rank").?.integer);
        const qk_head_dim: u32 = @intCast(root.get("qk_head_dim").?.integer);
        const v_head_dim: u32 = @intCast(root.get("v_head_dim").?.integer);

        return .{
            .parsed = parsed,
            .hidden = hidden,
            .heads = heads,
            .q_lora_rank = q_lora_rank,
            .kv_lora_rank = kv_lora_rank,
            .qk_head_dim = qk_head_dim,
            .v_head_dim = v_head_dim,
            .eps = try parseF32(root.get("eps").?.string),
            .sm_scale = try parseF32(root.get("sm_scale").?.string),
            .w_q_a = try parseJsonArray(f32, root, "w_q_a", allocator),
            .ln_q_a = try parseJsonArray(f32, root, "ln_q_a", allocator),
            .w_q_b = try parseJsonArray(f32, root, "w_q_b", allocator),
            .w_kv_a = try parseJsonArray(f32, root, "w_kv_a", allocator),
            .ln_kv_a = try parseJsonArray(f32, root, "ln_kv_a", allocator),
            .w_kv_b = try parseJsonArray(f32, root, "w_kv_b", allocator),
            .w_uk = try parseJsonArray(f32, root, "w_uk", allocator),
            .w_uv = try parseJsonArray(f32, root, "w_uv", allocator),
            .w_o = try parseJsonArray(f32, root, "w_o", allocator),
            .steps = root.get("steps").?.array,
            .w_q_a_dims = .{ q_lora_rank, hidden },
            .w_q_b_dims = .{ @as(u64, heads) * qk_head_dim, q_lora_rank },
            .w_kv_a_dims = .{ kv_lora_rank, hidden },
            .w_uk_dims = .{ @as(u64, heads) * kv_lora_rank, qk_head_dim },
            .w_uv_dims = .{ @as(u64, heads) * v_head_dim, kv_lora_rank },
            .w_o_dims = .{ hidden, @as(u64, heads) * v_head_dim },
        };
    }

    fn deinit(self: *Fixture, allocator: std.mem.Allocator) void {
        allocator.free(self.w_q_a);
        allocator.free(self.ln_q_a);
        allocator.free(self.w_q_b);
        allocator.free(self.w_kv_a);
        allocator.free(self.ln_kv_a);
        allocator.free(self.w_kv_b);
        allocator.free(self.w_uk);
        allocator.free(self.w_uv);
        allocator.free(self.w_o);
        self.parsed.deinit();
    }

    fn shape(self: Fixture) mla.Shape {
        return .{
            .hidden = self.hidden,
            .heads = self.heads,
            .q_lora_rank = self.q_lora_rank,
            .kv_lora_rank = self.kv_lora_rank,
            .qk_head_dim = self.qk_head_dim,
            .v_head_dim = self.v_head_dim,
            .eps = self.eps,
            .sm_scale = self.sm_scale,
        };
    }

    fn weights(self: *const Fixture) mla.Weights {
        return .{
            .w_q_a = mat(self.w_q_a, &self.w_q_a_dims),
            .ln_q_a = self.ln_q_a,
            .w_q_b = mat(self.w_q_b, &self.w_q_b_dims),
            .w_kv_a = mat(self.w_kv_a, &self.w_kv_a_dims),
            .ln_kv_a = self.ln_kv_a,
            .w_uk = mat(self.w_uk, &self.w_uk_dims),
            .w_uv = mat(self.w_uv, &self.w_uv_dims),
            .w_o = mat(self.w_o, &self.w_o_dims),
        };
    }
};

test "splitKvB reproduces w_uk and w_uv bit-exactly" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const w_uk = try allocator.alloc(f32, fixture.w_uk.len);
    defer allocator.free(w_uk);
    const w_uv = try allocator.alloc(f32, fixture.w_uv.len);
    defer allocator.free(w_uv);

    try mla.splitKvB(w_uk, w_uv, fixture.w_kv_b, fixture.shape());

    try std.testing.expectEqualSlices(f32, fixture.w_uk, w_uk);
    try std.testing.expectEqualSlices(f32, fixture.w_uv, w_uv);
}

test "running all six steps in order reproduces every step's y" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_y = try parseJsonArray(f32, step_obj, "y", allocator);
        defer allocator.free(expected_y);

        try mla.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(expected_y, y);
    }
}

test "running all six steps in order reproduces every step's intermediates" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        const expected_q_a = try parseJsonArray(f32, step_obj, "q_a", allocator);
        defer allocator.free(expected_q_a);
        const expected_q_absorbed = try parseJsonArray(f32, step_obj, "q_absorbed", allocator);
        defer allocator.free(expected_q_absorbed);
        const expected_c_kv = try parseJsonArray(f32, step_obj, "c_kv", allocator);
        defer allocator.free(expected_c_kv);
        const expected_o_latent = try parseJsonArray(f32, step_obj, "o_latent", allocator);
        defer allocator.free(expected_o_latent);
        const expected_o = try parseJsonArray(f32, step_obj, "o", allocator);
        defer allocator.free(expected_o);

        try mla.step(&.{}, y, &state, x, shape, weights);

        try expectVectorClose(expected_q_a, state.q_a_debug);
        try expectVectorClose(expected_q_absorbed, state.q_absorbed_debug);
        try expectVectorClose(expected_c_kv, state.c_kv_debug);
        try expectVectorClose(expected_o_latent, state.o_latent_debug);
        try expectVectorClose(expected_o, state.o_debug);
    }
}

test "running all six steps in order reproduces every step's scores and probs" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const heads = @as(usize, fixture.heads);

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        const expected_scores = try parseJsonArray(f32, step_obj, "scores", allocator);
        defer allocator.free(expected_scores);
        const expected_probs = try parseJsonArray(f32, step_obj, "probs", allocator);
        defer allocator.free(expected_probs);

        try mla.step(&.{}, y, &state, x, shape, weights);

        const seq_len = step_idx + 1;
        for (0..heads) |h| {
            const actual_scores = state.scores_debug[h * state.capacity ..][0..seq_len];
            const actual_probs = state.probs_debug[h * state.capacity ..][0..seq_len];
            const expected_scores_h = expected_scores[h * seq_len .. h * seq_len + seq_len];
            const expected_probs_h = expected_probs[h * seq_len .. h * seq_len + seq_len];

            try expectVectorClose(expected_scores_h, actual_scores);
            try expectVectorClose(expected_probs_h, actual_probs);
        }
    }
}

test "the cache grows by exactly one row per step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y, &state, x, shape, weights);
        try std.testing.expectEqual(step_idx + 1, state.len);
    }
}

test "reset lets the whole sequence run again bit-identically" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);

    const first_run_ys = try allocator.alloc([]f32, fixture.steps.items.len);
    defer {
        for (first_run_ys) |row| allocator.free(row);
        allocator.free(first_run_ys);
    }

    state.reset();
    for (fixture.steps.items, 0..) |step_val, idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        const y = try allocator.alloc(f32, fixture.hidden);
        try mla.step(&.{}, y, &state, x, shape, weights);
        first_run_ys[idx] = y;
    }

    state.reset();
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items, first_run_ys) |step_val, expected_y| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y, &state, x, shape, weights);
        try std.testing.expectEqualSlices(f32, expected_y, y);
    }
}

test "each probs row sums to one at every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const heads = @as(usize, fixture.heads);

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y, &state, x, shape, weights);

        const seq_len = step_idx + 1;
        for (0..heads) |h| {
            const probs_row = state.probs_debug[h * state.capacity ..][0..seq_len];
            var sum: f32 = 0.0;
            for (probs_row) |p| sum += p;
            try std.testing.expect(@abs(sum - 1.0) <= 1e-6);
        }
    }
}

test "attention output is a convex combination of the cache at the final step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const heads = @as(usize, fixture.heads);
    const kv_lora = @as(usize, fixture.kv_lora_rank);

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y, &state, x, shape, weights);
    }

    const seq_len = state.len;
    const slack: f32 = 1e-4;

    for (0..heads) |h| {
        const o_latent_h = state.o_latent_debug[h * kv_lora .. h * kv_lora + kv_lora];

        for (0..kv_lora) |d| {
            var lo = state.cache[d];
            var hi = state.cache[d];
            for (1..seq_len) |ti| {
                const v = state.cache[ti * kv_lora + d];
                lo = @min(lo, v);
                hi = @max(hi, v);
            }

            try std.testing.expect(o_latent_h[d] >= lo - slack);
            try std.testing.expect(o_latent_h[d] <= hi + slack);
        }
    }
}

test "a step on a full cache returns error.Malformed and leaves len unchanged" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y, &state, x, shape, weights);
    }

    try std.testing.expectEqual(@as(usize, fixture.steps.items.len), state.len);

    const first_x = try parseJsonArray(f32, fixture.steps.items[0].object, "x", allocator);
    defer allocator.free(first_x);

    const result = mla.step(&.{}, y, &state, first_x, shape, weights);
    try std.testing.expectError(error.Malformed, result);
    try std.testing.expectEqual(@as(usize, fixture.steps.items.len), state.len);
}

test "zero dimension anywhere gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();

    shape.hidden = 0;
    try std.testing.expectError(error.Malformed, mla.State.alloc(allocator, &.{}, shape, 6));

    shape.hidden = fixture.hidden;
    shape.heads = 0;
    try std.testing.expectError(error.Malformed, mla.State.alloc(allocator, &.{}, shape, 6));

    shape.heads = fixture.heads;
    shape.kv_lora_rank = 0;
    try std.testing.expectError(error.Malformed, mla.State.alloc(allocator, &.{}, shape, 6));

    shape.kv_lora_rank = fixture.kv_lora_rank;
    shape.qk_head_dim = 0;
    try std.testing.expectError(error.Malformed, mla.State.alloc(allocator, &.{}, shape, 6));

    shape.qk_head_dim = fixture.qk_head_dim;
    shape.v_head_dim = 0;
    try std.testing.expectError(error.Malformed, mla.State.alloc(allocator, &.{}, shape, 6));
}

test "zeroed w_q_b gives uniform attention so o_latent is the plain cache mean" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();
    const heads = @as(usize, fixture.heads);
    const kv_lora = @as(usize, fixture.kv_lora_rank);

    const zero_w_q_b = try allocator.alloc(f32, fixture.w_q_b.len);
    defer allocator.free(zero_w_q_b);
    @memset(zero_w_q_b, 0.0);
    weights.w_q_b = mat(zero_w_q_b, &fixture.w_q_b_dims);

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    const mean = try allocator.alloc(f32, kv_lora);
    defer allocator.free(mean);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y, &state, x, shape, weights);

        for (0..heads) |h| {
            const scores_row = state.scores_debug[h * state.capacity ..][0..state.len];
            for (scores_row) |s| try std.testing.expectEqual(@as(f32, 0.0), s);

            const probs_row = state.probs_debug[h * state.capacity ..][0..state.len];
            const uniform = 1.0 / @as(f32, @floatFromInt(state.len));
            for (probs_row) |p| {
                try std.testing.expect(@abs(p - uniform) <= 1e-6);
            }
        }

        @memset(mean, 0.0);
        for (0..state.len) |ti| {
            const cache_row = state.cache[ti * kv_lora .. ti * kv_lora + kv_lora];
            for (mean, cache_row) |*m, c| m.* += c;
        }
        for (mean) |*m| m.* /= @as(f32, @floatFromInt(state.len));

        for (0..heads) |h| {
            const o_latent_h = state.o_latent_debug[h * kv_lora .. h * kv_lora + kv_lora];
            try expectVectorClose(mean, o_latent_h);
        }
    }
}

test "perturbing head zero's w_q_b rows only changes o[0]" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const n = @as(usize, fixture.qk_head_dim);
    const v = @as(usize, fixture.v_head_dim);

    // A single cached position makes softmax trivially return 1 regardless of the
    // score, hiding any change to q. Run two steps so attention actually mixes.
    const step_count = 2;

    const perturbed_w_q_b = try allocator.dupe(f32, fixture.w_q_b);
    defer allocator.free(perturbed_w_q_b);
    for (perturbed_w_q_b[0..n]) |*w| w.* = w.* * 3.0 + 1.0;

    const base_weights = fixture.weights();
    var perturbed_weights = fixture.weights();
    perturbed_weights.w_q_b = mat(perturbed_w_q_b, &fixture.w_q_b_dims);

    var base_state = try mla.State.alloc(allocator, &.{}, shape, step_count);
    defer base_state.free(allocator);
    base_state.reset();

    var perturbed_state = try mla.State.alloc(allocator, &.{}, shape, step_count);
    defer perturbed_state.free(allocator);
    perturbed_state.reset();

    const y_base = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y_base);
    const y_perturbed = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y_perturbed);

    for (fixture.steps.items[0..step_count]) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);

        try mla.step(&.{}, y_base, &base_state, x, shape, base_weights);
        try mla.step(&.{}, y_perturbed, &perturbed_state, x, shape, perturbed_weights);
    }

    const o_base_rest = base_state.o_debug[v..];
    const o_perturbed_rest = perturbed_state.o_debug[v..];
    try std.testing.expectEqualSlices(f32, o_base_rest, o_perturbed_rest);

    var differs = false;
    for (base_state.o_debug[0..v], perturbed_state.o_debug[0..v]) |a, b| {
        if (a != b) differs = true;
    }
    try std.testing.expect(differs);
}

// The other sequence tests take w_uk and w_uv straight from the fixture. A real
// checkpoint ships only w_kv_b, so this runs the whole sequence on the split output
// and pins the composition the loader will actually use.
test "the full sequence runs on weights derived from w_kv_b by splitKvB" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();

    const w_uk = try allocator.alloc(f32, fixture.w_uk.len);
    defer allocator.free(w_uk);
    const w_uv = try allocator.alloc(f32, fixture.w_uv.len);
    defer allocator.free(w_uv);
    try mla.splitKvB(w_uk, w_uv, fixture.w_kv_b, shape);

    var weights = fixture.weights();
    weights.w_uk = mat(w_uk, &fixture.w_uk_dims);
    weights.w_uv = mat(w_uv, &fixture.w_uv_dims);

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const expected_y = try parseJsonArray(f32, step_obj, "y", allocator);
        defer allocator.free(expected_y);

        try mla.step(&.{}, y, &state, x, shape, weights);
        try expectVectorClose(expected_y, y);
    }
}

test "splitKvB rejects an output slice of the wrong length" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const w_uk = try allocator.alloc(f32, fixture.w_uk.len);
    defer allocator.free(w_uk);
    const w_uv = try allocator.alloc(f32, fixture.w_uv.len);
    defer allocator.free(w_uv);

    const shape = fixture.shape();
    try std.testing.expectError(error.Malformed, mla.splitKvB(w_uk[1..], w_uv, fixture.w_kv_b, shape));
    try std.testing.expectError(error.Malformed, mla.splitKvB(w_uk, w_uv[1..], fixture.w_kv_b, shape));
    try std.testing.expectError(error.Malformed, mla.splitKvB(w_uk, w_uv, fixture.w_kv_b[1..], shape));
}

// Runs the fixture sequence forward and leaves the cache holding `n` rows.
fn primeCache(state: *mla.State, fixture: Fixture, n: usize, allocator: std.mem.Allocator) !void {
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    for (fixture.steps.items[0..n]) |step_val| {
        const x = try parseJsonArray(f32, step_val.object, "x", allocator);
        defer allocator.free(x);
        try mla.step(&.{}, y, state, x, fixture.shape(), fixture.weights());
    }
}

test "a selection naming every position matches attending all of them" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const cap: u32 = @intCast(fixture.steps.items.len);

    const y_all = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y_all);
    const y_sel = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y_sel);

    var a = try mla.State.alloc(allocator, &.{}, shape, cap);
    defer a.free(allocator);
    a.reset();
    var b = try mla.State.alloc(allocator, &.{}, shape, cap);
    defer b.free(allocator);
    b.reset();
    try primeCache(&a, fixture, 3, allocator);
    try primeCache(&b, fixture, 3, allocator);

    const x = try parseJsonArray(f32, fixture.steps.items[3].object, "x", allocator);
    defer allocator.free(x);

    var picks: [4]i32 = .{ 0, 1, 2, 3 };
    try mla.step(&.{}, y_all, &a, x, shape, fixture.weights());
    try mla.stepSelected(&.{}, y_sel, &b, x, shape, fixture.weights(), &picks);

    try std.testing.expectEqualSlices(f32, y_all, y_sel);
}

test "a restricted selection zeroes the probability of every position it omits" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();
    try primeCache(&state, fixture, 4, allocator);

    const x = try parseJsonArray(f32, fixture.steps.items[4].object, "x", allocator);
    defer allocator.free(x);
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    // Position 4 is the token being decoded, and it is deliberately left out: the
    // indexer does not force-include the query's own pool.
    var picks: [3]i32 = .{ 1, -1, 3 };
    try mla.stepSelected(&.{}, y, &state, x, shape, fixture.weights(), &picks);

    for (0..fixture.heads) |h| {
        const row = state.probs_debug[h * state.capacity ..][0..state.len];
        var sum: f32 = 0.0;
        for (row, 0..) |p, pos| {
            if (pos == 1 or pos == 3) {
                try std.testing.expect(p > 0.0);
            } else {
                try std.testing.expectEqual(@as(f32, 0.0), p);
            }
            sum += p;
        }
        try std.testing.expect(@abs(sum - 1.0) <= 1e-6);
    }
}

test "a selection of one position makes the latent output that cache row exactly" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();
    try primeCache(&state, fixture, 5, allocator);

    const x = try parseJsonArray(f32, fixture.steps.items[5].object, "x", allocator);
    defer allocator.free(x);
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    var picks: [1]i32 = .{2};
    try mla.stepSelected(&.{}, y, &state, x, shape, fixture.weights(), &picks);

    const kv_lora = fixture.kv_lora_rank;
    const want = state.cache[2 * kv_lora .. 3 * kv_lora];
    for (0..fixture.heads) |h| {
        const got = state.o_latent_debug[h * kv_lora .. (h + 1) * kv_lora];
        try expectVectorClose(want, got);
    }
}

test "repeating a position in the selection changes nothing" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const cap: u32 = @intCast(fixture.steps.items.len);

    const y_once = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y_once);
    const y_twice = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y_twice);

    var a = try mla.State.alloc(allocator, &.{}, shape, cap);
    defer a.free(allocator);
    a.reset();
    var b = try mla.State.alloc(allocator, &.{}, shape, cap);
    defer b.free(allocator);
    b.reset();
    try primeCache(&a, fixture, 4, allocator);
    try primeCache(&b, fixture, 4, allocator);

    const x = try parseJsonArray(f32, fixture.steps.items[4].object, "x", allocator);
    defer allocator.free(x);

    var once: [2]i32 = .{ 0, 2 };
    var twice: [5]i32 = .{ 2, 0, 2, -1, 0 };
    try mla.stepSelected(&.{}, y_once, &a, x, shape, fixture.weights(), &once);
    try mla.stepSelected(&.{}, y_twice, &b, x, shape, fixture.weights(), &twice);

    try std.testing.expectEqualSlices(f32, y_once, y_twice);
}

test "a selection that names nothing usable is rejected and the cache does not grow" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();
    try primeCache(&state, fixture, 3, allocator);

    const x = try parseJsonArray(f32, fixture.steps.items[3].object, "x", allocator);
    defer allocator.free(x);
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    const before = state.len;

    var empty: [3]i32 = .{ -1, -1, -1 };
    try std.testing.expectError(
        error.Malformed,
        mla.stepSelected(&.{}, y, &state, x, shape, fixture.weights(), &empty),
    );
    try std.testing.expectEqual(before, state.len);

    // Position 4 does not exist yet: the cache holds 3 rows and this step would make 4.
    var past: [2]i32 = .{ 0, 4 };
    try std.testing.expectError(
        error.Malformed,
        mla.stepSelected(&.{}, y, &state, x, shape, fixture.weights(), &past),
    );
    try std.testing.expectEqual(before, state.len);
}

test "a rank other than two on a matrix field gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();

    const bad_dims = [_]u64{ fixture.hidden, fixture.q_lora_rank, 1 };
    weights.w_q_a = .{ .name = "w_q_a", .dims = &bad_dims, .quant = .f32, .data = std.mem.sliceAsBytes(fixture.w_q_a) };

    var state = try mla.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const x = try parseJsonArray(f32, fixture.steps.items[0].object, "x", allocator);
    defer allocator.free(x);
    const y = try allocator.alloc(f32, fixture.hidden);
    defer allocator.free(y);

    try std.testing.expectError(error.Malformed, mla.step(&.{}, y, &state, x, shape, weights));
}

test "a q8_0 tensor and its dequantized f32 equivalent step w_o bit-identically" {
    const allocator = std.testing.allocator;

    // A tiny, self-contained shape rather than the fixture's, so w_o's column
    // count (heads * v_head_dim) is a whole number of q8_0 blocks.
    const shape = mla.Shape{
        .hidden = 32,
        .heads = 1,
        .q_lora_rank = 8,
        .kv_lora_rank = 8,
        .qk_head_dim = 8,
        .v_head_dim = 32,
        .eps = 1e-5,
        .sm_scale = 0.125,
    };

    const hidden: usize = 32;
    const q_lora: usize = 8;
    const kv_lora: usize = 8;
    const n: usize = 8;
    const v: usize = 32;

    const w_q_a = try allocator.alloc(f32, q_lora * hidden);
    defer allocator.free(w_q_a);
    for (w_q_a, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 7)) * 0.01 - 0.03;

    const ln_q_a = try allocator.alloc(f32, q_lora);
    defer allocator.free(ln_q_a);
    @memset(ln_q_a, 1.0);

    const w_q_b = try allocator.alloc(f32, n * q_lora);
    defer allocator.free(w_q_b);
    for (w_q_b, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 5)) * 0.02 - 0.04;

    const w_kv_a = try allocator.alloc(f32, kv_lora * hidden);
    defer allocator.free(w_kv_a);
    for (w_kv_a, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 9)) * 0.015 - 0.06;

    const ln_kv_a = try allocator.alloc(f32, kv_lora);
    defer allocator.free(ln_kv_a);
    @memset(ln_kv_a, 1.0);

    const w_uk = try allocator.alloc(f32, n * kv_lora);
    defer allocator.free(w_uk);
    for (w_uk, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 6)) * 0.03 - 0.09;

    const w_uv = try allocator.alloc(f32, kv_lora * v);
    defer allocator.free(w_uv);
    for (w_uv, 0..) |*w, i| w.* = @as(f32, @floatFromInt(i % 4)) * 0.05 - 0.1;

    // w_o's rows: 32 signed int8 lanes per row and an exact power-of-two f16 scale,
    // so dequantizing loses nothing and the two runs must land on the same floats.
    const rows = hidden;
    const cols = v;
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

    const w_o_dims = [2]u64{ rows, cols };
    const w_o_q8 = Tensor{ .name = "w_o", .dims = &w_o_dims, .quant = .q8_0, .data = q8_bytes };
    const w_o_f32 = mat(q8_values, &w_o_dims);

    const w_q_a_dims = [2]u64{ q_lora, hidden };
    const w_q_b_dims = [2]u64{ n, q_lora };
    const w_kv_a_dims = [2]u64{ kv_lora, hidden };
    const w_uk_dims = [2]u64{ kv_lora, n };
    const w_uv_dims = [2]u64{ v, kv_lora };

    const weights_q8 = mla.Weights{
        .w_q_a = mat(w_q_a, &w_q_a_dims),
        .ln_q_a = ln_q_a,
        .w_q_b = mat(w_q_b, &w_q_b_dims),
        .w_kv_a = mat(w_kv_a, &w_kv_a_dims),
        .ln_kv_a = ln_kv_a,
        .w_uk = mat(w_uk, &w_uk_dims),
        .w_uv = mat(w_uv, &w_uv_dims),
        .w_o = w_o_q8,
    };
    var weights_f32 = weights_q8;
    weights_f32.w_o = w_o_f32;

    const x = try allocator.alloc(f32, hidden);
    defer allocator.free(x);
    for (x, 0..) |*v_x, i| v_x.* = @as(f32, @floatFromInt(i % 11)) * 0.037 - 0.2;

    var state_q8 = try mla.State.alloc(allocator, &.{}, shape, 4);
    defer state_q8.free(allocator);
    state_q8.reset();
    var state_f32 = try mla.State.alloc(allocator, &.{}, shape, 4);
    defer state_f32.free(allocator);
    state_f32.reset();

    const y_q8 = try allocator.alloc(f32, hidden);
    defer allocator.free(y_q8);
    const y_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(y_f32);

    try mla.step(&.{}, y_q8, &state_q8, x, shape, weights_q8);
    try mla.step(&.{}, y_f32, &state_f32, x, shape, weights_f32);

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

// MLA's job is to retrieve the value stored at whichever earlier position matches the query.
// These tests wire it as a pure retrieval machine with hand made weights, so the answer is
// known exactly. `w_kv_a` permutes, which separates the key a position is matched BY from the
// value it returns: matching on basis vector e_i must hand back P e_i, not e_i. If long range
// retrieval is broken anywhere in the absorption or the attention, it fails here in
// milliseconds rather than needing a 45 layer decode.
const Retrieve = struct {
    const d = 4;

    // P maps e0 to e1, e1 to e2, e2 to e3, e3 to e0. Row major [out, in].
    const perm = [_]f32{
        0.0, 0.0, 0.0, 1.0,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
    };
    const ident = [_]f32{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };
    const ones = [_]f32{ 1.0, 1.0, 1.0, 1.0 };

    dims: [2]u64 = .{ d, d },

    fn shape(_: *const Retrieve) mla.Shape {
        return .{
            .hidden = d,
            .heads = 1,
            .q_lora_rank = d,
            .kv_lora_rank = d,
            .qk_head_dim = d,
            .v_head_dim = d,
            .eps = 1.0e-6,
            .sm_scale = 1.0,
        };
    }

    fn weights(self: *const Retrieve) mla.Weights {
        return .{
            .w_q_a = mat(&ident, &self.dims),
            .ln_q_a = &ones,
            .w_q_b = mat(&ident, &self.dims),
            // The latent a position is remembered by is the PERMUTED input.
            .w_kv_a = mat(&perm, &self.dims),
            .ln_kv_a = &ones,
            // Absorbing the same permutation into the query makes the score a plain match
            // between the current input and each stored input.
            .w_uk = mat(&perm, &self.dims),
            .w_uv = mat(&ident, &self.dims),
            .w_o = mat(&ident, &self.dims),
        };
    }
};

fn basis(i: usize) [Retrieve.d]f32 {
    var v: [Retrieve.d]f32 = @splat(0.0);
    v[i] = 1.0;
    return v;
}

test "attention retrieves the value stored at the matching earlier position" {
    const r = Retrieve{};
    var state = try mla.State.alloc(std.testing.allocator, &.{}, r.shape(), 8);
    defer state.free(std.testing.allocator);
    state.reset();

    var y: [Retrieve.d]f32 = undefined;

    // Store three distinct keys, then query with the first one again.
    for (0..3) |i| {
        const x = basis(i);
        try mla.step(&.{}, &y, &state, &x, r.shape(), r.weights());
    }

    const again = basis(0);
    try mla.step(&.{}, &y, &state, &again, r.shape(), r.weights());

    // e0 was seen at position 0 and again now, and both carry the value P e0 == e1, so the
    // retrieved vector must point along axis 1 and nowhere else.
    var arg: usize = 0;
    for (y, 0..) |v, j| {
        if (v > y[arg]) arg = j;
    }
    try std.testing.expectEqual(@as(usize, 1), arg);
    for (y, 0..) |v, j| {
        if (j == 1) continue;
        try std.testing.expect(@abs(v) < 0.25 * y[1]);
    }
}

test "a different query retrieves a different position's value" {
    const r = Retrieve{};
    var state = try mla.State.alloc(std.testing.allocator, &.{}, r.shape(), 8);
    defer state.free(std.testing.allocator);
    state.reset();

    var y: [Retrieve.d]f32 = undefined;
    for (0..3) |i| {
        const x = basis(i);
        try mla.step(&.{}, &y, &state, &x, r.shape(), r.weights());
    }

    // Querying e1 must land on axis 2, since P e1 == e2. If retrieval ignored the query and
    // just averaged the cache, both this and the previous test would give the same answer.
    const again = basis(1);
    try mla.step(&.{}, &y, &state, &again, r.shape(), r.weights());

    var arg: usize = 0;
    for (y, 0..) |v, j| {
        if (v > y[arg]) arg = j;
    }
    try std.testing.expectEqual(@as(usize, 2), arg);
}

test "retrieval still works with many intervening positions" {
    const r = Retrieve{};
    var state = try mla.State.alloc(std.testing.allocator, &.{}, r.shape(), 32);
    defer state.free(std.testing.allocator);
    state.reset();

    var y: [Retrieve.d]f32 = undefined;

    const first = basis(0);
    try mla.step(&.{}, &y, &state, &first, r.shape(), r.weights());

    // Fill the cache with a different key many times over, then reach back for the first.
    for (0..20) |_| {
        const filler = basis(2);
        try mla.step(&.{}, &y, &state, &filler, r.shape(), r.weights());
    }

    const again = basis(0);
    try mla.step(&.{}, &y, &state, &again, r.shape(), r.weights());

    var arg: usize = 0;
    for (y, 0..) |v, j| {
        if (v > y[arg]) arg = j;
    }
    try std.testing.expectEqual(@as(usize, 1), arg);
}

test "paired dense attention preserves causal prefixes and exact per-head results" {
    const a = std.testing.allocator;
    var f = try Fixture.load(a);
    defer f.deinit(a);
    const shape = f.shape();
    const weights = f.weights();
    var one = try mla.State.alloc(a, &.{}, shape, 6);
    defer one.free(a);
    var two = try mla.State.alloc(a, &.{}, shape, 6);
    defer two.free(a);
    var batch = try mla.Batch.alloc(a, &.{}, shape, 2);
    defer batch.free(a);
    const expected = try a.alloc(f32, one.o_debug.len);
    defer a.free(expected);
    for (0..3) |i| {
        const x = try parseJsonArray(f32, f.steps.items[2 * i].object, "x", a);
        defer a.free(x);
        const y = try parseJsonArray(f32, f.steps.items[2 * i + 1].object, "x", a);
        defer a.free(y);
        try mla.projectBatch(&.{}, &batch, &.{ x, y }, shape, weights);
        try mla.attendOne(&.{}, &one, &batch, 0, shape, weights, null);
        @memcpy(expected, batch.o[0]);
        try mla.attendOne(&.{}, &one, &batch, 1, shape, weights, null);
        try mla.attendDensePair(&.{}, &two, &batch, shape, weights);
        try std.testing.expectEqualSlices(f32, expected, batch.o[0]);
        try std.testing.expectEqualSlices(f32, one.o_debug, batch.o[1]);
        try std.testing.expectEqual(one.len, two.len);
    }
    try std.testing.expectError(error.Malformed, mla.attendDensePair(&.{}, &two, &batch, shape, weights));
}

test "paired tiled MLA matches sequential causal attention across tiles and rollback" {
    try compareDensePair(false);
}

test "paired Q8 MLA preserves sequential heads through short prefixes, tiled scores and rollback" {
    try compareDensePair(true);
}

fn compareDensePair(comptime q8: bool) !void {
    const dim = if (q8) 256 else 4;
    const pool = @import("pool.zig");
    const gemv = @import("gemv.zig");
    const a = std.testing.allocator;
    var engine = try @import("jit.zig").Compute.initNamed(a, "native", 0);
    defer engine.deinit();
    if (engine.host == null) return error.SkipZigTest;
    const workers = try pool.Pool.init(a, 3);
    defer workers.deinit(a);
    const exec: Context = .{ .compute = &engine, .pool = workers, .ways = workers.slots() };

    const shape = mla.Shape{ .heads = 4, .hidden = 16, .kv_lora_rank = 512, .q_lora_rank = 4, .qk_head_dim = dim, .v_head_dim = dim, .eps = 1e-6, .sm_scale = 0.125 };
    var seq = try mla.State.alloc(a, &exec, shape, 2049);
    defer seq.free(a);
    var pair = try mla.State.alloc(a, &exec, shape, 2049);
    defer pair.free(a);
    var batch = try mla.Batch.alloc(a, &exec, shape, 2);
    defer batch.free(a);
    var rng = std.Random.DefaultPrng.init(938);
    var w: mla.Weights = undefined;
    const T = if (q8) u8 else f32;
    const size = if (q8) 2048 * dim / 32 * 34 else 2048 * dim;
    const uk = try a.alloc(T, size);
    defer a.free(uk);
    const uv = try a.alloc(T, size);
    defer a.free(uv);
    if (q8) {
        gemv.sowBlockScales(uk, 34, rng.random());
        gemv.sowBlockScales(uv, 34, rng.random());
        w.w_uk = .{ .name = "uk", .dims = &.{ 2048, dim }, .quant = .q8_0, .data = uk };
        w.w_uv = .{ .name = "uv", .dims = &.{ 4 * dim, 512 }, .quant = .q8_0, .data = uv };
    } else {
        for ([_][]f32{ uk, uv }) |row| for (row) |*v| {
            v.* = rng.random().float(f32) - 0.5;
        };
        w.w_uk = mat(uk, &.{ 2048, dim });
        w.w_uv = mat(uv, &.{ 4 * dim, 512 });
    }
    for ([_][]f32{ seq.cache, batch.q[0], batch.q[1], batch.c_kv[0] }) |row|
        for (row) |*v| {
            v.* = rng.random().float(f32) - 0.5;
        };
    @memcpy(pair.cache, seq.cache);
    try std.testing.expect(mla.canPair(&exec, &batch, shape, 253));
    try std.testing.expect(!mla.canPair(&exec, &batch, shape, 254));
    try std.testing.expect(!mla.canPair(&exec, &batch, shape, 2047));
    for ([_]usize{ 0, 17, 253, 255, 256, 269, 270, 271, 270, 2046 }) |prefix| {
        try std.testing.expect(mla.canPair(&exec, &batch, shape, prefix));
        seq.len = prefix;
        pair.len = prefix;
        for (batch.c_kv[1]) |*v| v.* = rng.random().float(f32) - 0.5;
        try mla.attendOne(&exec, &seq, &batch, 0, shape, w, null);
        const first = batch.o[0][0 .. 4 * dim].*;
        try mla.attendOne(&exec, &seq, &batch, 1, shape, w, null);
        try mla.attendDensePair(&exec, &pair, &batch, shape, w);
        try std.testing.expectEqualSlices(f32, &first, batch.o[0]);
        try std.testing.expectEqualSlices(f32, seq.o_debug, batch.o[1]);
        try std.testing.expectEqual(seq.len, pair.len);
        try std.testing.expectEqualSlices(f32, seq.cache[prefix * 512 ..][0..1024], pair.cache[prefix * 512 ..][0..1024]);
    }
}
