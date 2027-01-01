const std = @import("std");
const math = std.math;
const vector = @import("vector.zig");

pub fn sigmoid(v: f32) f32 {
    return 1.0 / (1.0 + math.exp(-v));
}

pub fn silu(v: f32) f32 {
    return v * sigmoid(v);
}

/// Scale of the tanh clamp inside the squared ReLU of the Nemo expert and dense blocks.
pub const squared_relu_clamp_scale: f32 = 16.0;

pub fn reluSquaredClamp(out: []f32, in: []const f32) void {
    std.debug.assert(out.len == in.len);

    const lanes = vector.lanes;
    var i: usize = 0;
    while (i + lanes <= in.len) : (i += lanes) out[i..][0..lanes].* = squaredClamp(in[i..][0..lanes].*);
    while (i < in.len) : (i += 1) out[i] = squaredClamp(@splat(in[i]))[0];
}

fn squaredClamp(a: vector.Vec) vector.Vec {
    const Vec = vector.Vec;
    const scale: Vec = @splat(squared_relu_clamp_scale);
    const clamped = @max(scale * vector.tanh(a * @as(Vec, @splat(1 / squared_relu_clamp_scale))), @as(Vec, @splat(0)));
    return clamped * clamped;
}

pub fn rmsNorm(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    std.debug.assert(out.len == x.len);
    std.debug.assert(x.len == w.len);

    var sum_sq: f32 = 0.0;
    for (x) |val| {
        sum_sq += val * val;
    }

    const mean_sq = sum_sq / @as(f32, @floatFromInt(x.len));
    const norm = 1.0 / math.sqrt(mean_sq + eps);

    for (0..x.len) |i| {
        out[i] = x[i] * norm * w[i];
    }
}

pub fn layerNorm(out: []f32, x: []const f32, w: []const f32, b: []const f32, eps: f32) void {
    std.debug.assert(out.len == x.len);
    std.debug.assert(x.len == w.len);
    std.debug.assert(x.len == b.len);

    var sum: f32 = 0.0;
    for (x) |val| sum += val;
    const mean = sum / @as(f32, @floatFromInt(x.len));

    var sum_sq_dev: f32 = 0.0;
    for (x) |val| {
        const dev = val - mean;
        sum_sq_dev += dev * dev;
    }
    const variance = sum_sq_dev / @as(f32, @floatFromInt(x.len));
    const inv_std = 1.0 / math.sqrt(variance + eps);

    for (0..x.len) |i| {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

pub fn swigluClamp(out: []f32, gate: []const f32, up: []const f32, alpha: f32, limit: f32) void {
    std.debug.assert(out.len == gate.len);
    std.debug.assert(gate.len == up.len);

    for (0..gate.len) |i| {
        const g = @min(gate[i], limit);
        const u = std.math.clamp(up[i], -limit, limit);
        const sig = sigmoid(alpha * g);
        out[i] = (g * sig) * u;
    }
}

pub fn swiglu(out: []f32, gate: []const f32, up: []const f32) void {
    std.debug.assert(out.len == gate.len);
    std.debug.assert(gate.len == up.len);

    for (0..gate.len) |i| {
        out[i] = silu(gate[i]) * up[i];
    }
}

pub fn softmax(values: []f32) void {
    if (values.len == 0) return;

    var max_val = values[0];
    for (values[1..]) |v| {
        if (v > max_val) max_val = v;
    }

    var sum_exp: f32 = 0.0;
    for (values) |*v| {
        v.* = math.exp(v.* - max_val);
        sum_exp += v.*;
    }

    for (values) |*v| {
        v.* /= sum_exp;
    }
}

pub fn argmax(values: []const f32) usize {
    var max_idx: usize = 0;
    var max_val = values[0];
    for (1..values.len) |i| {
        if (values[i] > max_val) {
            max_val = values[i];
            max_idx = i;
        }
    }
    return max_idx;
}

pub const RouterOptions = struct {
    top_k: u32,
    normalize: bool,
    scale: f32,
};

pub const Choice = struct {
    id: u32,
    weight: f32,
};

/// Picks the `top_k` experts with the highest scores, in id order. Fails when fewer experts than
/// that have a score that compares, as when the logits are not numbers, because the free places
/// would all name expert zero.
pub fn route(
    out: []Choice,
    logits: []const f32,
    bias: ?[]const f32,
    options: RouterOptions,
) error{ComputeFailed}![]Choice {
    return selectRoutes(out, logits, bias, options, false);
}

/// The fused router has already evaluated each sigmoid on its row worker.
pub fn routeScores(out: []Choice, scores: []const f32, bias: ?[]const f32, options: RouterOptions) error{ComputeFailed}![]Choice {
    return selectRoutes(out, scores, bias, options, true);
}

fn selectRoutes(out: []Choice, logits: []const f32, bias: ?[]const f32, options: RouterOptions, comptime scored: bool) error{ComputeFailed}![]Choice {
    std.debug.assert(options.top_k <= @as(u32, @intCast(logits.len)));
    std.debug.assert(out.len >= options.top_k);

    for (0..options.top_k) |i| {
        out[i].id = 0;
        out[i].weight = -math.inf(f32);
    }

    for (0..logits.len) |i| {
        const score = if (scored) logits[i] else sigmoid(logits[i]);
        const choice_val = score + (if (bias) |b| b[i] else 0.0);

        var insert_pos: usize = options.top_k;
        for (0..options.top_k) |j| {
            if (choice_val > out[j].weight or
                (choice_val == out[j].weight and @as(u32, @intCast(i)) < out[j].id))
            {
                insert_pos = j;
                break;
            }
        }

        if (insert_pos < options.top_k) {
            var j: usize = @as(usize, options.top_k) - 1;
            while (j > insert_pos) : (j -= 1) {
                out[j] = out[j - 1];
            }
            out[insert_pos] = .{ .id = @intCast(i), .weight = choice_val };
        }
    }

    const result = out[0..options.top_k];
    if (result.len != 0 and result[result.len - 1].weight == -math.inf(f32)) return error.ComputeFailed;

    for (result) |*choice| {
        choice.weight = if (scored) logits[choice.id] else sigmoid(logits[choice.id]);
    }

    std.mem.sort(Choice, result, {}, struct {
        fn compare(_: void, a: Choice, b: Choice) bool {
            return a.id < b.id;
        }
    }.compare);

    if (options.normalize) {
        var sum: f32 = 0.0;
        for (result) |choice| {
            sum += choice.weight;
        }
        sum += 1e-20;

        for (result) |*choice| {
            choice.weight = choice.weight / sum * options.scale;
        }
    } else {
        for (result) |*choice| {
            choice.weight = choice.weight * options.scale;
        }
    }

    return result;
}

test "scores that are not numbers never name an expert twice" {
    const nan = std.math.nan(f32);
    const options: RouterOptions = .{ .top_k = 2, .normalize = true, .scale = 1 };
    var out: [2]Choice = undefined;
    try std.testing.expectError(error.ComputeFailed, route(&out, &.{ nan, nan, nan, nan }, null, options));
    try std.testing.expectError(error.ComputeFailed, route(&out, &.{ nan, 1, nan, nan }, null, options));
    try std.testing.expectError(error.ComputeFailed, routeScores(&out, &.{ nan, nan, 0.5, nan }, null, options));

    const got = try route(&out, &.{ nan, 1, nan, 2 }, null, options);
    try std.testing.expectEqual(1, got[0].id);
    try std.testing.expectEqual(3, got[1].id);
}

test "worker router scores preserve bias, ties and normalization" {
    const logits = [_]f32{ -4, 1, 1, 1, 5, -1, 0, 0 };
    const bias = [_]f32{ 1, 0, 0, 0, -2, 0, 0, 0 };
    var scores: [logits.len]f32 = undefined;
    for (&scores, logits) |*s, x| s.* = sigmoid(x);
    for ([_]?[]const f32{ null, &bias }) |b| {
        for ([_]bool{ false, true }) |normalize| {
            const opts = RouterOptions{ .top_k = 3, .normalize = normalize, .scale = 1.625 };
            var expected: [3]Choice = undefined;
            var actual: [3]Choice = undefined;
            _ = try route(&expected, &logits, b, opts);
            _ = try routeScores(&actual, &scores, b, opts);
            try std.testing.expectEqualDeep(expected, actual);
        }
    }
}
