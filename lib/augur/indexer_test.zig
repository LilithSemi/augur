const std = @import("std");
const augur_weights = @import("augur-weights");
const indexer = @import("indexer.zig");

const Tensor = augur_weights.Tensor;

const fixture_text = @embedFile("testdata/indexer_ref.json");

fn mat(data: []const f32, dims: *const [2]u64) Tensor {
    return .{ .name = "w", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
}

fn parseF32(hex_str: []const u8) !f32 {
    return @floatCast(try std.fmt.parseFloat(f64, std.mem.trim(u8, hex_str, " \r")));
}

fn parseJsonArray(comptime T: type, obj: std.json.ObjectMap, key: []const u8, allocator: std.mem.Allocator) ![]T {
    const arr = (obj.get(key) orelse return error.MissingKey).array;
    const result = try allocator.alloc(T, arr.items.len);

    for (arr.items, 0..) |item, i| {
        if (T == f32) {
            result[i] = try parseF32(item.string);
        } else if (T == u32) {
            result[i] = @intCast(item.integer);
        } else if (T == i32) {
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

const Fixture = struct {
    parsed: std.json.Parsed(std.json.Value),
    hidden: u32,
    q_lora_rank: u32,
    index_n_heads: u32,
    index_head_dim: u32,
    index_kpool: u32,
    index_topk: u32,
    select_k: u32,
    eps: f32,
    w_scale: f32,
    w_q_b_idx: []f32,
    w_k: []f32,
    k_norm_w: []f32,
    k_norm_b: []f32,
    w_weights: []f32,
    w_gate: []f32,
    ape: []f32,
    steps: std.json.Array,

    w_q_b_idx_dims: [2]u64,
    w_k_dims: [2]u64,
    w_gate_dims: [2]u64,

    fn load(allocator: std.mem.Allocator) !Fixture {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, fixture_text, .{});
        errdefer parsed.deinit();

        const root = parsed.value.object;

        const hidden: u32 = @intCast(root.get("hidden").?.integer);
        const q_lora_rank: u32 = @intCast(root.get("q_lora_rank").?.integer);
        const index_n_heads: u32 = @intCast(root.get("index_n_heads").?.integer);
        const index_head_dim: u32 = @intCast(root.get("index_head_dim").?.integer);

        return .{
            .parsed = parsed,
            .hidden = hidden,
            .q_lora_rank = q_lora_rank,
            .index_n_heads = index_n_heads,
            .index_head_dim = index_head_dim,
            .index_kpool = @intCast(root.get("index_kpool").?.integer),
            .index_topk = @intCast(root.get("index_topk").?.integer),
            .select_k = @intCast(root.get("select_k").?.integer),
            .eps = try parseF32(root.get("eps").?.string),
            .w_scale = try parseF32(root.get("w_scale").?.string),
            .w_q_b_idx = try parseJsonArray(f32, root, "w_q_b_idx", allocator),
            .w_k = try parseJsonArray(f32, root, "w_k", allocator),
            .k_norm_w = try parseJsonArray(f32, root, "k_norm_w", allocator),
            .k_norm_b = try parseJsonArray(f32, root, "k_norm_b", allocator),
            .w_weights = try parseJsonArray(f32, root, "w_weights", allocator),
            .w_gate = try parseJsonArray(f32, root, "w_gate", allocator),
            .ape = try parseJsonArray(f32, root, "ape", allocator),
            .steps = root.get("steps").?.array,
            .w_q_b_idx_dims = .{ @as(u64, index_n_heads) * index_head_dim, q_lora_rank },
            .w_k_dims = .{ index_head_dim, hidden },
            .w_gate_dims = .{ index_head_dim, hidden },
        };
    }

    fn deinit(self: *Fixture, allocator: std.mem.Allocator) void {
        allocator.free(self.w_q_b_idx);
        allocator.free(self.w_k);
        allocator.free(self.k_norm_w);
        allocator.free(self.k_norm_b);
        allocator.free(self.w_weights);
        allocator.free(self.w_gate);
        allocator.free(self.ape);
        self.parsed.deinit();
    }

    fn shape(self: Fixture) indexer.Shape {
        return .{
            .hidden = self.hidden,
            .q_lora_rank = self.q_lora_rank,
            .index_n_heads = self.index_n_heads,
            .index_head_dim = self.index_head_dim,
            .index_kpool = self.index_kpool,
            .index_topk = self.index_topk,
            .eps = self.eps,
            .w_scale = self.w_scale,
        };
    }

    fn weights(self: *const Fixture) indexer.Weights {
        return .{
            .w_q_b_idx = mat(self.w_q_b_idx, &self.w_q_b_idx_dims),
            .w_k = mat(self.w_k, &self.w_k_dims),
            .k_norm_w = self.k_norm_w,
            .k_norm_b = self.k_norm_b,
            .w_weights = self.w_weights,
            .w_gate = mat(self.w_gate, &self.w_gate_dims),
            .ape = self.ape,
        };
    }

    fn selectedWidth(self: Fixture) usize {
        return (@as(usize, self.index_kpool) - 1) + @as(usize, self.select_k) * @as(usize, self.index_kpool);
    }
};

test "running all 14 steps in order reproduces every step's q_idx, k, w and gate" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const di = @as(usize, fixture.index_head_dim);

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        const expected_q_idx = try parseJsonArray(f32, step_obj, "q_idx", allocator);
        defer allocator.free(expected_q_idx);
        const expected_k = try parseJsonArray(f32, step_obj, "k", allocator);
        defer allocator.free(expected_k);
        const expected_w = try parseJsonArray(f32, step_obj, "w", allocator);
        defer allocator.free(expected_w);
        const expected_gate = try parseJsonArray(f32, step_obj, "gate", allocator);
        defer allocator.free(expected_gate);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        try expectVectorClose(expected_q_idx, state.q_idx_debug);
        try expectVectorClose(expected_k, state.k_history[step_idx * di .. step_idx * di + di]);
        try expectVectorClose(expected_w, state.w_debug);
        try expectVectorClose(expected_gate, state.gate_history[step_idx * di .. step_idx * di + di]);
    }
}

test "running all 14 steps in order reproduces every step's pooled for all n_pools closed pools" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const di = @as(usize, fixture.index_head_dim);

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        const expected_pooled = try parseJsonArray(f32, step_obj, "pooled", allocator);
        defer allocator.free(expected_pooled);
        const n_pools: usize = @intCast(step_obj.get("n_pools").?.integer);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        try std.testing.expectEqual(n_pools, state.n_pools);
        try expectVectorClose(expected_pooled, state.pooled_debug[0 .. n_pools * di]);
    }
}

test "running all 14 steps in order reproduces every step's logits" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        const expected_logits = try parseJsonArray(f32, step_obj, "logits", allocator);
        defer allocator.free(expected_logits);
        const n_pools: usize = @intCast(step_obj.get("n_pools").?.integer);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        try expectVectorClose(expected_logits, state.logits_debug[0..n_pools]);
    }
}

test "running all 14 steps in order reproduces every step's chosen exactly" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        const expected_chosen = try parseJsonArray(u32, step_obj, "chosen", allocator);
        defer allocator.free(expected_chosen);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        try std.testing.expectEqualSlices(u32, expected_chosen, state.chosen_debug[0..state.chosen_len]);
    }
}

test "running all 14 steps in order reproduces every step's selected array exactly" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    var projected = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer projected.free(allocator);
    projected.reset();
    const di: usize = shape.index_head_dim;
    const gemv = @import("gemv.zig");
    var history = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer history.free(allocator);
    history.reset();

    for (fixture.steps.items, 0..) |step_val, t| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        const expected_selected = try parseJsonArray(i32, step_obj, "selected", allocator);
        defer allocator.free(expected_selected);

        try indexer.selectPositions(&.{}, selected, &state, x, q_resid, shape, weights);

        try std.testing.expectEqualSlices(i32, expected_selected, selected);

        // Skip selection on alternate positions. A following query must
        // still see identical normalized keys, gates and completed pools.
        if (t % 2 == 0) {
            try indexer.appendHistory(&.{}, &history, x, shape, weights, false);
        } else {
            try indexer.selectPositions(&.{}, selected, &history, x, q_resid, shape, weights);
            try std.testing.expectEqualSlices(i32, expected_selected, selected);
        }
        try std.testing.expectEqual(state.len, history.len);
        try std.testing.expectEqual(state.n_pools, history.n_pools);
        const end = state.len * di;
        const pooled = state.n_pools * di;
        try std.testing.expectEqualSlices(f32, state.k_history[0..end], history.k_history[0..end]);
        try std.testing.expectEqualSlices(f32, state.gate_history[0..end], history.gate_history[0..end]);
        try std.testing.expectEqualSlices(f32, state.pooled_debug[0..pooled], history.pooled_debug[0..pooled]);

        const start = projected.len * di;
        try gemv.gemvTensor(&.{}, projected.k_history[start..][0..di], weights.w_k, x, projected.scratch);
        try gemv.gemvTensor(&.{}, projected.gate_history[start..][0..di], weights.w_gate, x, projected.scratch);
        try indexer.selectProjected(&.{}, selected, &projected, x, q_resid, shape, weights);
        try std.testing.expectEqualSlices(i32, expected_selected, selected);
        try std.testing.expectEqualSlices(f32, state.k_history[start..][0..di], projected.k_history[start..][0..di]);
        try std.testing.expectEqualSlices(f32, state.gate_history[start..][0..di], projected.gate_history[start..][0..di]);
    }
}

test "n_pools matches T divided by kpool at every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const kpool = @as(usize, fixture.index_kpool);

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        const t = step_idx + 1;
        try std.testing.expectEqual(t / kpool, state.n_pools);
    }
}

test "pool weights are a partition of unity at every step and every closed pool" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const di = @as(usize, fixture.index_head_dim);
    const kpool = @as(usize, fixture.index_kpool);

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        for (0..state.n_pools) |p| {
            for (0..di) |d| {
                var sum: f32 = 0.0;
                for (0..kpool) |j| {
                    sum += state.pool_weights_debug[(p * kpool + j) * di + d];
                }
                try std.testing.expect(@abs(sum - 1.0) <= 1e-6);
            }
        }
    }
}

test "pooling is a convex combination of the keys that feed it at the last step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const di = @as(usize, fixture.index_head_dim);
    const kpool = @as(usize, fixture.index_kpool);

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);
    }

    const slack: f32 = 1e-4;
    for (0..state.n_pools) |p| {
        for (0..di) |d| {
            var lo = state.k_history[(p * kpool) * di + d];
            var hi = lo;
            for (1..kpool) |j| {
                const v = state.k_history[(p * kpool + j) * di + d];
                lo = @min(lo, v);
                hi = @max(hi, v);
            }

            const pooled_v = state.pooled_debug[p * di + d];
            try std.testing.expect(pooled_v >= lo - slack);
            try std.testing.expect(pooled_v <= hi + slack);
        }
    }
}

test "step 3 has one closed pool and no tail, step 13 has three closed pools and a tail of two" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const kpool = @as(usize, fixture.index_kpool);

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        if (step_idx == 3) {
            try std.testing.expectEqual(@as(usize, 1), state.n_pools);
            try std.testing.expectEqual(@as(usize, 0), state.len - state.n_pools * kpool);
        }
        if (step_idx == 13) {
            try std.testing.expectEqual(@as(usize, 3), state.n_pools);
            try std.testing.expectEqual(@as(usize, 2), state.len - state.n_pools * kpool);
        }
    }
}

test "every non-negative entry of selected is a valid position at every step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        const t: i32 = @intCast(step_idx + 1);
        for (selected) |pos| {
            if (pos < 0) continue;
            try std.testing.expect(pos < t);
        }
    }
}

test "no position appears twice in selected at any step" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        for (selected, 0..) |a, i| {
            if (a < 0) continue;
            for (selected[i + 1 ..]) |b| {
                if (b < 0) continue;
                try std.testing.expect(a != b);
            }
        }
    }
}

test "reset lets a second full run reproduce step 0 bit-identically" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);
    const first_run_step0 = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(first_run_step0);

    const step0_obj = fixture.steps.items[0].object;
    const x0 = try parseJsonArray(f32, step0_obj, "x", allocator);
    defer allocator.free(x0);
    const q_resid0 = try parseJsonArray(f32, step0_obj, "q_resid", allocator);
    defer allocator.free(q_resid0);

    state.reset();
    for (fixture.steps.items, 0..) |step_val, step_idx| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);
        if (step_idx == 0) @memcpy(first_run_step0, selected);
    }

    state.reset();
    try indexer.step(&.{}, selected, &state, x0, q_resid0, shape, weights);

    try std.testing.expectEqualSlices(i32, first_run_step0, selected);
}

test "zero dimension anywhere gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();

    shape.hidden = 0;
    try std.testing.expectError(error.Malformed, indexer.State.alloc(allocator, &.{}, shape, 14));

    shape.hidden = fixture.hidden;
    shape.index_n_heads = 0;
    try std.testing.expectError(error.Malformed, indexer.State.alloc(allocator, &.{}, shape, 14));

    shape.index_n_heads = fixture.index_n_heads;
    shape.index_head_dim = 0;
    try std.testing.expectError(error.Malformed, indexer.State.alloc(allocator, &.{}, shape, 14));

    shape.index_head_dim = fixture.index_head_dim;
    shape.index_kpool = 0;
    try std.testing.expectError(error.Malformed, indexer.State.alloc(allocator, &.{}, shape, 14));

    shape.index_kpool = fixture.index_kpool;
    shape.index_topk = 0;
    try std.testing.expectError(error.Malformed, indexer.State.alloc(allocator, &.{}, shape, 14));
}

test "index_topk not divisible by index_kpool gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();
    shape.index_topk = shape.index_kpool * 3 + 1;

    try std.testing.expectError(error.Malformed, indexer.State.alloc(allocator, &.{}, shape, 14));
}

test "a step past capacity returns error.Malformed and leaves the token count unchanged" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);
    }

    try std.testing.expectEqual(@as(usize, fixture.steps.items.len), state.len);

    const step0_obj = fixture.steps.items[0].object;
    const x0 = try parseJsonArray(f32, step0_obj, "x", allocator);
    defer allocator.free(x0);
    const q_resid0 = try parseJsonArray(f32, step0_obj, "q_resid", allocator);
    defer allocator.free(q_resid0);

    const result = indexer.step(&.{}, selected, &state, x0, q_resid0, shape, weights);
    try std.testing.expectError(error.Malformed, result);
    try std.testing.expectEqual(@as(usize, fixture.steps.items.len), state.len);
}

test "zeroing w_weights makes every logit 0 so ties pick the lowest-numbered pools" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();
    const select_k = @as(usize, fixture.select_k);

    const zero_w_weights = try allocator.alloc(f32, fixture.w_weights.len);
    defer allocator.free(zero_w_weights);
    @memset(zero_w_weights, 0.0);
    weights.w_weights = zero_w_weights;

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    for (fixture.steps.items) |step_val| {
        const step_obj = step_val.object;
        const x = try parseJsonArray(f32, step_obj, "x", allocator);
        defer allocator.free(x);
        const q_resid = try parseJsonArray(f32, step_obj, "q_resid", allocator);
        defer allocator.free(q_resid);

        try indexer.step(&.{}, selected, &state, x, q_resid, shape, weights);

        for (state.logits_debug[0..state.n_pools]) |l| {
            try std.testing.expectEqual(@as(f32, 0.0), l);
        }
    }

    const count = @min(select_k, state.n_pools);
    try std.testing.expectEqual(count, state.chosen_len);
    for (state.chosen_debug[0..count], 0..) |pool, i| {
        try std.testing.expectEqual(@as(u32, @intCast(i)), pool);
    }
}

test "a rank other than two on a matrix field gives error.Malformed" {
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();

    const bad_dims = [_]u64{ fixture.index_head_dim, fixture.hidden, 1 };
    weights.w_k = .{ .name = "w_k", .dims = &bad_dims, .quant = .f32, .data = std.mem.sliceAsBytes(fixture.w_k) };

    var state = try indexer.State.alloc(allocator, &.{}, shape, @intCast(fixture.steps.items.len));
    defer state.free(allocator);
    state.reset();

    const selected = try allocator.alloc(i32, fixture.selectedWidth());
    defer allocator.free(selected);

    const step0_obj = fixture.steps.items[0].object;
    const x0 = try parseJsonArray(f32, step0_obj, "x", allocator);
    defer allocator.free(x0);
    const q_resid0 = try parseJsonArray(f32, step0_obj, "q_resid", allocator);
    defer allocator.free(q_resid0);

    const result = indexer.step(&.{}, selected, &state, x0, q_resid0, shape, weights);
    try std.testing.expectError(error.Malformed, result);
}
