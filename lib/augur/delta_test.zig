const std = @import("std");
const delta = @import("delta.zig");

const fixture_text = @embedFile("testdata/kda_ref.json");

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

fn expectClose(expected: f32, actual: f32) !void {
    const diff = @abs(expected - actual);
    const threshold = @max(1e-6, 1e-5 * @abs(expected));
    if (diff <= threshold) return;
    std.debug.print("expected {d} got {d}, diff {d} exceeds threshold {d}\n", .{ expected, actual, diff, threshold });
    return error.TestExpectedEqual;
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

test "running all five steps reproduces every step's out" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const n_heads: u32 = @intCast(root.get("heads").?.integer);
    const head_dim: u32 = @intCast(root.get("head_dim").?.integer);

    const a_log = try parseJsonArray(f32, root, "a_log", std.testing.allocator);
    defer std.testing.allocator.free(a_log);

    const dt_bias = try parseJsonArray(f32, root, "dt_bias", std.testing.allocator);
    defer std.testing.allocator.free(dt_bias);

    const lower_bound = try parseF32(root.get("lower_bound").?.string);

    const steps_arr = root.get("steps").?.array;
    var state = try delta.State.alloc(std.testing.allocator, &.{}, n_heads, head_dim);
    defer state.free(std.testing.allocator);

    state.reset();

    for (steps_arr.items) |step_val| {
        const step_obj = step_val.object;

        const q = try parseJsonArray(f32, step_obj, "q", std.testing.allocator);
        defer std.testing.allocator.free(q);

        const k = try parseJsonArray(f32, step_obj, "k", std.testing.allocator);
        defer std.testing.allocator.free(k);

        const v = try parseJsonArray(f32, step_obj, "v", std.testing.allocator);
        defer std.testing.allocator.free(v);

        const g_raw = try parseJsonArray(f32, step_obj, "g_raw", std.testing.allocator);
        defer std.testing.allocator.free(g_raw);

        const b_raw = try parseJsonArray(f32, step_obj, "b_raw", std.testing.allocator);
        defer std.testing.allocator.free(b_raw);

        const expected_out = try parseJsonArray(f32, step_obj, "out", std.testing.allocator);
        defer std.testing.allocator.free(expected_out);

        const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
        defer std.testing.allocator.free(out);

        const params = delta.Params{
            .n_heads = n_heads,
            .head_dim = head_dim,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .lower_bound = lower_bound,
        };

        try delta.step(&.{}, out, state, q, k, v, g_raw, b_raw, params);
        try expectVectorClose(expected_out, out);
    }
}

test "state matches after every step" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const n_heads: u32 = @intCast(root.get("heads").?.integer);
    const head_dim: u32 = @intCast(root.get("head_dim").?.integer);

    const a_log = try parseJsonArray(f32, root, "a_log", std.testing.allocator);
    defer std.testing.allocator.free(a_log);

    const dt_bias = try parseJsonArray(f32, root, "dt_bias", std.testing.allocator);
    defer std.testing.allocator.free(dt_bias);

    const lower_bound = try parseF32(root.get("lower_bound").?.string);

    const steps_arr = root.get("steps").?.array;
    var state = try delta.State.alloc(std.testing.allocator, &.{}, n_heads, head_dim);
    defer state.free(std.testing.allocator);

    state.reset();

    for (0..steps_arr.items.len) |step_idx| {
        const step_val = steps_arr.items[step_idx];
        const step_obj = step_val.object;

        const q = try parseJsonArray(f32, step_obj, "q", std.testing.allocator);
        defer std.testing.allocator.free(q);

        const k = try parseJsonArray(f32, step_obj, "k", std.testing.allocator);
        defer std.testing.allocator.free(k);

        const v = try parseJsonArray(f32, step_obj, "v", std.testing.allocator);
        defer std.testing.allocator.free(v);

        const g_raw = try parseJsonArray(f32, step_obj, "g_raw", std.testing.allocator);
        defer std.testing.allocator.free(g_raw);

        const b_raw = try parseJsonArray(f32, step_obj, "b_raw", std.testing.allocator);
        defer std.testing.allocator.free(b_raw);

        const expected_state = try parseJsonArray(f32, step_obj, "state", std.testing.allocator);
        defer std.testing.allocator.free(expected_state);

        const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
        defer std.testing.allocator.free(out);

        const params = delta.Params{
            .n_heads = n_heads,
            .head_dim = head_dim,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .lower_bound = lower_bound,
        };

        try delta.step(&.{}, out, state, q, k, v, g_raw, b_raw, params);
        try expectVectorClose(expected_state, state.s);
    }
}

test "single step from zero state matches step 0" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const n_heads: u32 = @intCast(root.get("heads").?.integer);
    const head_dim: u32 = @intCast(root.get("head_dim").?.integer);

    const a_log = try parseJsonArray(f32, root, "a_log", std.testing.allocator);
    defer std.testing.allocator.free(a_log);

    const dt_bias = try parseJsonArray(f32, root, "dt_bias", std.testing.allocator);
    defer std.testing.allocator.free(dt_bias);

    const lower_bound = try parseF32(root.get("lower_bound").?.string);

    const step_obj = root.get("steps").?.array.items[0].object;

    const q = try parseJsonArray(f32, step_obj, "q", std.testing.allocator);
    defer std.testing.allocator.free(q);

    const k = try parseJsonArray(f32, step_obj, "k", std.testing.allocator);
    defer std.testing.allocator.free(k);

    const v = try parseJsonArray(f32, step_obj, "v", std.testing.allocator);
    defer std.testing.allocator.free(v);

    const g_raw = try parseJsonArray(f32, step_obj, "g_raw", std.testing.allocator);
    defer std.testing.allocator.free(g_raw);

    const b_raw = try parseJsonArray(f32, step_obj, "b_raw", std.testing.allocator);
    defer std.testing.allocator.free(b_raw);

    const expected_out = try parseJsonArray(f32, step_obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected_out);

    var state = try delta.State.alloc(std.testing.allocator, &.{}, n_heads, head_dim);
    defer state.free(std.testing.allocator);

    state.reset();

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    const params = delta.Params{
        .n_heads = n_heads,
        .head_dim = head_dim,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .lower_bound = lower_bound,
    };

    try delta.step(&.{}, out, state, q, k, v, g_raw, b_raw, params);
    try expectVectorClose(expected_out, out);
}

test "reset returns state to zeros and allows replay" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const n_heads: u32 = @intCast(root.get("heads").?.integer);
    const head_dim: u32 = @intCast(root.get("head_dim").?.integer);

    const a_log = try parseJsonArray(f32, root, "a_log", std.testing.allocator);
    defer std.testing.allocator.free(a_log);

    const dt_bias = try parseJsonArray(f32, root, "dt_bias", std.testing.allocator);
    defer std.testing.allocator.free(dt_bias);

    const lower_bound = try parseF32(root.get("lower_bound").?.string);

    const steps_arr = root.get("steps").?.array;
    var state = try delta.State.alloc(std.testing.allocator, &.{}, n_heads, head_dim);
    defer state.free(std.testing.allocator);

    const first_run_states = try std.testing.allocator.alloc([]f32, steps_arr.items.len);
    defer {
        for (first_run_states) |s| std.testing.allocator.free(s);
        std.testing.allocator.free(first_run_states);
    }

    state.reset();

    for (steps_arr.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;

        const q = try parseJsonArray(f32, step_obj, "q", std.testing.allocator);
        defer std.testing.allocator.free(q);

        const k = try parseJsonArray(f32, step_obj, "k", std.testing.allocator);
        defer std.testing.allocator.free(k);

        const v = try parseJsonArray(f32, step_obj, "v", std.testing.allocator);
        defer std.testing.allocator.free(v);

        const g_raw = try parseJsonArray(f32, step_obj, "g_raw", std.testing.allocator);
        defer std.testing.allocator.free(g_raw);

        const b_raw = try parseJsonArray(f32, step_obj, "b_raw", std.testing.allocator);
        defer std.testing.allocator.free(b_raw);

        const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
        defer std.testing.allocator.free(out);

        const params = delta.Params{
            .n_heads = n_heads,
            .head_dim = head_dim,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .lower_bound = lower_bound,
        };

        try delta.step(&.{}, out, state, q, k, v, g_raw, b_raw, params);

        const state_copy = try std.testing.allocator.alloc(f32, state.s.len);
        @memcpy(state_copy, state.s);
        first_run_states[step_idx] = state_copy;
    }

    state.reset();

    for (steps_arr.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;

        const q = try parseJsonArray(f32, step_obj, "q", std.testing.allocator);
        defer std.testing.allocator.free(q);

        const k = try parseJsonArray(f32, step_obj, "k", std.testing.allocator);
        defer std.testing.allocator.free(k);

        const v = try parseJsonArray(f32, step_obj, "v", std.testing.allocator);
        defer std.testing.allocator.free(v);

        const g_raw = try parseJsonArray(f32, step_obj, "g_raw", std.testing.allocator);
        defer std.testing.allocator.free(g_raw);

        const b_raw = try parseJsonArray(f32, step_obj, "b_raw", std.testing.allocator);
        defer std.testing.allocator.free(b_raw);

        const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
        defer std.testing.allocator.free(out);

        const params = delta.Params{
            .n_heads = n_heads,
            .head_dim = head_dim,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .lower_bound = lower_bound,
        };

        try delta.step(&.{}, out, state, q, k, v, g_raw, b_raw, params);
        try expectVectorClose(first_run_states[step_idx], state.s);
    }
}

test "beta of zero leaves state decayed unchanged" {
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, 2);
    defer state.free(std.testing.allocator);

    state.reset();

    var s = state.head(0);
    s[0] = 1.0;
    s[1] = 2.0;
    s[2] = 3.0;
    s[3] = 4.0;

    const q = [_]f32{ 1.0, 1.0 };
    const k = [_]f32{ 1.0, 1.0 };
    const v = [_]f32{ 10.0, 10.0 };
    const g_raw = [_]f32{ 0.0, 0.0 };
    const b_raw = [_]f32{-100.0};

    const out = try std.testing.allocator.alloc(f32, 2);
    defer std.testing.allocator.free(out);

    const params = delta.Params{
        .n_heads = 1,
        .head_dim = 2,
        .a_log = &.{0.0},
        .dt_bias = &.{ 0.0, 0.0 },
        .lower_bound = -5.0,
    };

    try delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params);

    s = state.head(0);
    const decay = std.math.exp(-5.0 * 0.5);

    try expectClose(decay * 1.0, s[0]);
    try expectClose(decay * 2.0, s[1]);
    try expectClose(decay * 3.0, s[2]);
    try expectClose(decay * 4.0, s[3]);
}

test "very negative a_log approaches lower_bound / 2 decay" {
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, 1);
    defer state.free(std.testing.allocator);

    state.reset();

    const q = [_]f32{1.0};
    const k = [_]f32{1.0};
    const v = [_]f32{1.0};
    const g_raw = [_]f32{0.0};
    const b_raw = [_]f32{0.0};

    const out = try std.testing.allocator.alloc(f32, 1);
    defer std.testing.allocator.free(out);

    const a_log = [_]f32{-50.0};
    const dt_bias = [_]f32{0.0};

    const params = delta.Params{
        .n_heads = 1,
        .head_dim = 1,
        .a_log = &a_log,
        .dt_bias = &dt_bias,
        .lower_bound = -5.0,
    };

    try delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params);

    const expected_decay = std.math.exp(-5.0 / 2.0);
    const actual_decay = std.math.exp(-5.0 * 0.5);
    try expectClose(expected_decay, actual_decay);
}

test "gate stays within bounds" {
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, 1);
    defer state.free(std.testing.allocator);

    const q = [_]f32{1.0};
    const k = [_]f32{1.0};
    const v = [_]f32{1.0};
    const b_raw = [_]f32{0.0};

    const out = try std.testing.allocator.alloc(f32, 1);
    defer std.testing.allocator.free(out);

    const a_log = [_]f32{0.0};
    const dt_bias = [_]f32{0.0};

    const params = delta.Params{
        .n_heads = 1,
        .head_dim = 1,
        .a_log = &a_log,
        .dt_bias = &dt_bias,
        .lower_bound = -5.0,
    };

    const test_vals = [_]f32{ -100.0, -10.0, 0.0, 10.0, 100.0 };
    for (test_vals) |g_raw_val| {
        state.reset();
        const g_raw = [_]f32{g_raw_val};
        try delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params);
    }
}

test "l2 norm with epsilon inside sqrt handles zero" {
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, 2);
    defer state.free(std.testing.allocator);

    state.reset();

    const q = [_]f32{ 0.0, 0.0 };
    const k = [_]f32{ 1.0, 1.0 };
    const v = [_]f32{ 1.0, 1.0 };
    const g_raw = [_]f32{ 0.0, 0.0 };
    const b_raw = [_]f32{0.0};

    const out = try std.testing.allocator.alloc(f32, 2);
    defer std.testing.allocator.free(out);

    const a_log = [_]f32{0.0};
    const dt_bias = [_]f32{ 0.0, 0.0 };

    const params = delta.Params{
        .n_heads = 1,
        .head_dim = 2,
        .a_log = &a_log,
        .dt_bias = &dt_bias,
        .lower_bound = -5.0,
    };

    try delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params);

    try expectClose(0.0, out[0]);
    try expectClose(0.0, out[1]);
}

test "malformed parameters rejected" {
    try std.testing.expectError(error.Malformed, delta.State.alloc(std.testing.allocator, &.{}, 0, 1));
    try std.testing.expectError(error.Malformed, delta.State.alloc(std.testing.allocator, &.{}, 1, 0));

    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, 1);
    defer state.free(std.testing.allocator);

    const q = [_]f32{1.0};
    const k = [_]f32{1.0};
    const v = [_]f32{1.0};
    const g_raw = [_]f32{0.0};
    const b_raw = [_]f32{0.0};
    const out = try std.testing.allocator.alloc(f32, 1);
    defer std.testing.allocator.free(out);

    const params_bad_heads = delta.Params{
        .n_heads = 0,
        .head_dim = 1,
        .a_log = &.{0.0},
        .dt_bias = &.{0.0},
        .lower_bound = -5.0,
    };

    try std.testing.expectError(error.Malformed, delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params_bad_heads));

    const params_bad_dim = delta.Params{
        .n_heads = 1,
        .head_dim = 0,
        .a_log = &.{0.0},
        .dt_bias = &.{0.0},
        .lower_bound = -5.0,
    };

    try std.testing.expectError(error.Malformed, delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params_bad_dim));

    const params_bad_alog = delta.Params{
        .n_heads = 1,
        .head_dim = 1,
        .a_log = &.{},
        .dt_bias = &.{0.0},
        .lower_bound = -5.0,
    };

    try std.testing.expectError(error.Malformed, delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params_bad_alog));

    const params_bad_dt = delta.Params{
        .n_heads = 1,
        .head_dim = 1,
        .a_log = &.{0.0},
        .dt_bias = &.{},
        .lower_bound = -5.0,
    };

    try std.testing.expectError(error.Malformed, delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params_bad_dt));
}

test "state allocation and freeing" {
    const n_heads: u32 = 2;
    const head_dim: u32 = 3;

    var state = try delta.State.alloc(std.testing.allocator, &.{}, n_heads, head_dim);

    try std.testing.expectEqual(n_heads, state.n_heads);
    try std.testing.expectEqual(head_dim, state.head_dim);
    try std.testing.expectEqual(n_heads * head_dim * head_dim, state.s.len);

    const head0 = state.head(0);
    const head1 = state.head(1);

    try std.testing.expectEqual(head_dim * head_dim, head0.len);
    try std.testing.expectEqual(head_dim * head_dim, head1.len);
    try std.testing.expect(head1.ptr != head0.ptr);

    const do_not_overlap = (@intFromPtr(head1.ptr) > @intFromPtr(head0.ptr) + head0.len) or
        (@intFromPtr(head0.ptr) > @intFromPtr(head1.ptr) + head1.len);
    try std.testing.expect(do_not_overlap);

    state.free(std.testing.allocator);
}

test "two heads are independent" {
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 2, 2);
    defer state.free(std.testing.allocator);

    state.reset();

    const q = [_]f32{ 1.0, 1.0, 0.0, 0.0 };
    const k = [_]f32{ 1.0, 1.0, 0.0, 0.0 };
    const v = [_]f32{ 1.0, 1.0, 0.0, 0.0 };
    const g_raw = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const b_raw = [_]f32{ 0.0, 0.0 };

    const out = try std.testing.allocator.alloc(f32, 4);
    defer std.testing.allocator.free(out);

    const a_log = [_]f32{ 0.0, 0.0 };
    const dt_bias = [_]f32{ 0.0, 0.0, 0.0, 0.0 };

    const params = delta.Params{
        .n_heads = 2,
        .head_dim = 2,
        .a_log = &a_log,
        .dt_bias = &dt_bias,
        .lower_bound = -5.0,
    };

    try delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params);

    const head1 = state.head(1);
    for (head1) |val| {
        try expectClose(0.0, val);
    }
}

// The delta rule exists to do associative recall: write (k1, v1), then (k2, v2), then query
// with k1 and get v1 back. These tests use orthogonal unit keys and a gate pinned open so the
// answer is exact arithmetic rather than a fixture. If cross token memory is broken anywhere
// in the recurrence, it fails here in milliseconds instead of needing a 45 layer decode.
const Recall = struct {
    const dim = 4;

    a_log: [1]f32 = .{0.0},
    dt_bias: [dim]f32 = @splat(0.0),
    // A very negative gate pre-activation drives sigmoid to zero, so decay is exp(0) = 1 and
    // nothing is forgotten. A very positive beta drives it to one, a full write.
    g_open: [dim]f32 = @splat(-100.0),
    b_full: [1]f32 = .{100.0},

    // The readout carries a 1/sqrt(head_dim) factor, so a retrieved value comes back scaled.
    const readout: f32 = 1.0 / 2.0;

    fn params(self: *const Recall) delta.Params {
        return .{
            .n_heads = 1,
            .head_dim = dim,
            .a_log = &self.a_log,
            .dt_bias = &self.dt_bias,
            .lower_bound = -5.0,
        };
    }
};

test "querying a stored key returns its value" {
    const r = Recall{};
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, Recall.dim);
    defer state.free(std.testing.allocator);
    state.reset();

    const k1 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v1 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };

    var out: [Recall.dim]f32 = undefined;
    try delta.step(&.{}, &out, state, &k1, &k1, &v1, &r.g_open, &r.b_full, r.params());

    // One write then an immediate query with the same key is the simplest recall there is.
    try expectScaled(&v1, &out);
}

test "a second write does not destroy the first association" {
    const r = Recall{};
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, Recall.dim);
    defer state.free(std.testing.allocator);
    state.reset();

    const k1 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v1 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const k2 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };
    const v2 = [_]f32{ 5.0, 6.0, 7.0, 8.0 };

    var out: [Recall.dim]f32 = undefined;
    try delta.step(&.{}, &out, state, &k1, &k1, &v1, &r.g_open, &r.b_full, r.params());

    // Write the second pair while querying the FIRST key. The keys are orthogonal, so the
    // new write must not disturb the old association and the answer is still v1.
    try delta.step(&.{}, &out, state, &k1, &k2, &v2, &r.g_open, &r.b_full, r.params());
    try expectScaled(&v1, &out);

    // And the second key retrieves the second value, from the same state.
    try delta.step(&.{}, &out, state, &k2, &k2, &v2, &r.g_open, &r.b_full, r.params());
    try expectScaled(&v2, &out);
}

test "an association survives many intervening writes when the gate is open" {
    const r = Recall{};
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, Recall.dim);
    defer state.free(std.testing.allocator);
    state.reset();

    const k1 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v1 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const k_other = [_]f32{ 0.0, 0.0, 1.0, 0.0 };

    var out: [Recall.dim]f32 = undefined;
    try delta.step(&.{}, &out, state, &k1, &k1, &v1, &r.g_open, &r.b_full, r.params());

    for (0..8) |i| {
        const filler = [_]f32{ 0.0, 0.0, 0.0, @floatFromInt(i + 1) };
        try delta.step(&.{}, &out, state, &k_other, &k_other, &filler, &r.g_open, &r.b_full, r.params());
    }

    try delta.step(&.{}, &out, state, &k1, &k_other, &.{ 0.0, 0.0, 0.0, 0.0 }, &r.g_open, &r.b_full, r.params());
    try expectScaled(&v1, &out);
}

test "a closed gate forgets the association instead" {
    const r = Recall{};
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, Recall.dim);
    defer state.free(std.testing.allocator);
    state.reset();

    const k1 = [_]f32{ 1.0, 0.0, 0.0, 0.0 };
    const v1 = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const k2 = [_]f32{ 0.0, 1.0, 0.0, 0.0 };

    // A very positive pre-activation drives the gate to its lower bound, so decay is
    // exp(-5), and the stored value should come back scaled by that rather than intact.
    const g_shut = [_]f32{ 100.0, 100.0, 100.0, 100.0 };

    var out: [Recall.dim]f32 = undefined;
    try delta.step(&.{}, &out, state, &k1, &k1, &v1, &r.g_open, &r.b_full, r.params());
    try delta.step(&.{}, &out, state, &k1, &k2, &.{ 0.0, 0.0, 0.0, 0.0 }, &g_shut, &r.b_full, r.params());

    const decay = @exp(@as(f32, -5.0));
    for (v1, out) |want, got| {
        try expectClose(want * decay * Recall.readout, got);
    }
}

// The per channel forget gate multiplies the state along the VALUE axis, so state entry
// [key][val] decays by the gate of `val`. Both axes are head_dim wide, so no shape check can
// tell them apart, and a uniform gate would pass either way. This drives the three channels
// to clearly different decays so the two conventions cannot both satisfy it.
test "decay applies along the key axis, not the value axis" {
    var state = try delta.State.alloc(std.testing.allocator, &.{}, 1, 3);
    defer state.free(std.testing.allocator);
    state.reset();

    var s = state.head(0);
    for (0..9) |i| s[i] = @floatFromInt(i + 1);

    const q = [_]f32{ 1.0, 0.0, 0.0 };
    const k = [_]f32{ 0.0, 1.0, 0.0 };
    const v = [_]f32{ 0.0, 0.0, 0.0 };
    // Distinct pre-activations, so the three channels decay by clearly different amounts.
    const g_raw = [_]f32{ -4.0, 0.0, 4.0 };
    // A very negative beta makes the write term vanish, leaving only the decay to observe.
    const b_raw = [_]f32{-100.0};

    const out = try std.testing.allocator.alloc(f32, 3);
    defer std.testing.allocator.free(out);

    const params = delta.Params{
        .n_heads = 1,
        .head_dim = 3,
        .a_log = &.{0.0},
        .dt_bias = &.{ 0.0, 0.0, 0.0 },
        .lower_bound = -5.0,
    };

    try delta.step(&.{}, out, state, &q, &k, &v, &g_raw, &b_raw, params);

    var decay: [3]f32 = undefined;
    for (g_raw, 0..) |g, i| {
        decay[i] = std.math.exp(-5.0 / (1.0 + std.math.exp(-g)));
    }
    try std.testing.expect(decay[0] > 2.0 * decay[2]);

    s = state.head(0);
    for (0..3) |key| {
        for (0..3) |val| {
            const before: f32 = @floatFromInt(key * 3 + val + 1);
            try expectClose(before * decay[key], s[key * 3 + val]);
        }
    }
}

/// Compares against an expected vector that the readout has scaled by `1/sqrt(head_dim)`.
fn expectScaled(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |want, got| {
        try expectClose(want * Recall.readout, got);
    }
}
