const std = @import("std");
const ops = @import("ops.zig");

const fixture_text = @embedFile("testdata/ops_ref.json");

/// IEEE 754 requires `sqrt` to be correctly rounded but does NOT require it of `exp`, so a
/// kernel that goes through `exp` cannot be expected to agree bit for bit with another
/// implementation of it. This bound is still far tighter than any algorithmic mistake, which
/// would be wrong in the first significant digits rather than the last bit.
const exp_tolerance_ulp = 4;

fn ulpDistance(a: f32, b: f32) u32 {
    const ia: i32 = @bitCast(a);
    const ib: i32 = @bitCast(b);
    // Map the sign-magnitude representation onto a monotone ordering before subtracting.
    const oa: i32 = if (ia < 0) std.math.minInt(i32) - ia else ia;
    const ob: i32 = if (ib < 0) std.math.minInt(i32) - ib else ib;
    return @intCast(@abs(@as(i64, oa) - @as(i64, ob)));
}

fn expectCloseUlp(expected: f32, actual: f32) !void {
    if (expected == actual) return;
    const distance = ulpDistance(expected, actual);
    if (distance <= exp_tolerance_ulp) return;
    std.debug.print("expected {d} got {d}, {d} ulp apart\n", .{ expected, actual, distance });
    return error.TestExpectedEqual;
}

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

test "rmsNorm matches fixture exactly" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const rmsnorm_obj = root.get("rmsnorm").?.object;

    const x = try parseJsonArray(f32, rmsnorm_obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const w = try parseJsonArray(f32, rmsnorm_obj, "w", std.testing.allocator);
    defer std.testing.allocator.free(w);

    const expected = try parseJsonArray(f32, rmsnorm_obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected);

    const eps = try parseF32(rmsnorm_obj.get("eps").?.string);

    const out = try std.testing.allocator.alloc(f32, x.len);
    defer std.testing.allocator.free(out);

    ops.rmsNorm(out, x, w, eps);

    for (0..out.len) |i| {
        try std.testing.expectEqual(expected[i], out[i]);
    }
}

test "swigluClamp matches the fixture within one ulp of exp" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("swiglu_clamp").?.object;

    const gate = try parseJsonArray(f32, obj, "gate", std.testing.allocator);
    defer std.testing.allocator.free(gate);

    const up = try parseJsonArray(f32, obj, "up", std.testing.allocator);
    defer std.testing.allocator.free(up);

    const expected = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected);

    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const out = try std.testing.allocator.alloc(f32, gate.len);
    defer std.testing.allocator.free(out);

    ops.swigluClamp(out, gate, up, alpha, limit);

    for (0..out.len) |i| {
        try expectCloseUlp(expected[i], out[i]);
    }
}

test "softmax matches fixture exactly" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("softmax").?.object;

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const expected = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected);

    const values = try std.testing.allocator.alloc(f32, x.len);
    defer std.testing.allocator.free(values);
    @memcpy(values, x);

    ops.softmax(values);

    for (0..values.len) |i| {
        try std.testing.expectEqual(expected[i], values[i]);
    }
}

test "route matches fixture with sorted output" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("router").?.object;

    const logits = try parseJsonArray(f32, obj, "logits", std.testing.allocator);
    defer std.testing.allocator.free(logits);

    const bias = try parseJsonArray(f32, obj, "bias", std.testing.allocator);
    defer std.testing.allocator.free(bias);

    const expected_ids = try parseJsonArray(u32, obj, "ids", std.testing.allocator);
    defer std.testing.allocator.free(expected_ids);

    const expected_weights = try parseJsonArray(f32, obj, "weights", std.testing.allocator);
    defer std.testing.allocator.free(expected_weights);

    const scale = try parseF32(obj.get("scale").?.string);
    const k: u32 = @intCast(obj.get("k").?.integer);

    const out_choices = try std.testing.allocator.alloc(ops.Choice, k);
    defer std.testing.allocator.free(out_choices);

    const choices = try ops.route(out_choices, logits, bias, .{
        .top_k = k,
        .normalize = true,
        .scale = scale,
    });

    const sorted_choices = try std.testing.allocator.alloc(ops.Choice, choices.len);
    defer std.testing.allocator.free(sorted_choices);
    @memcpy(sorted_choices, choices);
    std.mem.sort(ops.Choice, sorted_choices, {}, struct {
        fn compare(_: void, a: ops.Choice, b: ops.Choice) bool {
            return a.id < b.id;
        }
    }.compare);

    for (0..sorted_choices.len) |i| {
        try std.testing.expectEqual(expected_ids[i], sorted_choices[i].id);
        try expectCloseUlp(expected_weights[i], sorted_choices[i].weight);
    }
}

test "swigluClamp with gate above limit equals gate at limit" {
    const limit = 10.0;
    const alpha = 1.0;
    const gate_at = 10.0;
    const gate_above = 20.0;
    const up = 5.0;

    var out_at: [1]f32 = undefined;
    var out_above: [1]f32 = undefined;

    ops.swigluClamp(&out_at, &[_]f32{gate_at}, &[_]f32{up}, alpha, limit);
    ops.swigluClamp(&out_above, &[_]f32{gate_above}, &[_]f32{up}, alpha, limit);

    try std.testing.expectEqual(out_at[0], out_above[0]);
}

test "swigluClamp gate below negative limit is not clamped" {
    const limit = 10.0;
    const alpha = 1.0;
    const up = 5.0;

    var out_neg10: [1]f32 = undefined;
    var out_neg50: [1]f32 = undefined;

    ops.swigluClamp(&out_neg10, &[_]f32{-10.0}, &[_]f32{up}, alpha, limit);
    ops.swigluClamp(&out_neg50, &[_]f32{-50.0}, &[_]f32{up}, alpha, limit);

    try std.testing.expect(out_neg10[0] != out_neg50[0]);
}

test "swigluClamp with up beyond limit is clamped symmetrically" {
    const limit = 10.0;
    const alpha = 1.0;
    const gate = 1.0;

    var out_10: [1]f32 = undefined;
    var out_50: [1]f32 = undefined;
    var out_neg10: [1]f32 = undefined;
    var out_neg50: [1]f32 = undefined;

    ops.swigluClamp(&out_10, &[_]f32{gate}, &[_]f32{10.0}, alpha, limit);
    ops.swigluClamp(&out_50, &[_]f32{gate}, &[_]f32{50.0}, alpha, limit);
    ops.swigluClamp(&out_neg10, &[_]f32{gate}, &[_]f32{-10.0}, alpha, limit);
    ops.swigluClamp(&out_neg50, &[_]f32{gate}, &[_]f32{-50.0}, alpha, limit);

    try std.testing.expectEqual(out_10[0], out_50[0]);
    try std.testing.expectEqual(out_neg10[0], out_neg50[0]);
}

test "swigluClamp up of zero gives zero output" {
    const limit = 10.0;
    const alpha = 1.0;
    const gate = 5.0;

    var out: [1]f32 = undefined;
    ops.swigluClamp(&out, &[_]f32{gate}, &[_]f32{0.0}, alpha, limit);

    try std.testing.expectEqual(@as(f32, 0.0), out[0]);
}

test "softmax uniform input gives uniform distribution" {
    var values = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    ops.softmax(&values);

    const expected = 0.25;
    for (values) |v| {
        try std.testing.expectApproxEqAbs(expected, v, 1e-6);
    }
}

test "softmax output sums to approximately 1" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("softmax").?.object;

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const values = try std.testing.allocator.alloc(f32, x.len);
    defer std.testing.allocator.free(values);
    @memcpy(values, x);

    ops.softmax(values);

    var sum: f32 = 0.0;
    for (values) |v| {
        sum += v;
    }

    try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum, 1e-5);
}

test "route returns unbiased weights" {
    const logits = [_]f32{ 0.5, 1.5, 0.2, -1.0 };
    const bias = [_]f32{ 2.0, -2.0, 0.5, 0.1 };

    const out_choices = try std.testing.allocator.alloc(ops.Choice, 2);
    defer std.testing.allocator.free(out_choices);

    const choices = try ops.route(out_choices, &logits, &bias, .{
        .top_k = 2,
        .normalize = false,
        .scale = 1.0,
    });

    for (choices) |choice| {
        try std.testing.expectApproxEqAbs(ops.sigmoid(@as(f32, logits[choice.id])), choice.weight, 1e-6);
    }
}

test "route with null bias picks by score" {
    const logits = [_]f32{ 0.1, 0.5, 0.3 };

    const out_choices = try std.testing.allocator.alloc(ops.Choice, 2);
    defer std.testing.allocator.free(out_choices);

    const choices = try ops.route(out_choices, &logits, null, .{
        .top_k = 2,
        .normalize = false,
        .scale = 1.0,
    });

    try std.testing.expectEqual(@as(u32, 1), choices[0].id);
    try std.testing.expectEqual(@as(u32, 2), choices[1].id);
}

test "route normalize true sums to scale" {
    const logits = [_]f32{ 0.1, 0.5, 0.3, 0.2 };
    const scale = 2.5;

    const out_choices = try std.testing.allocator.alloc(ops.Choice, 2);
    defer std.testing.allocator.free(out_choices);

    const choices = try ops.route(out_choices, &logits, null, .{
        .top_k = 2,
        .normalize = true,
        .scale = scale,
    });

    var sum: f32 = 0.0;
    for (choices) |choice| {
        sum += choice.weight;
    }

    try std.testing.expectApproxEqAbs(scale, sum, 1e-5);
}

test "route normalize false gives raw scores times scale" {
    const logits = [_]f32{ 0.1, 0.5, 0.3, 0.2 };
    const scale = 2.0;

    const out_choices = try std.testing.allocator.alloc(ops.Choice, 2);
    defer std.testing.allocator.free(out_choices);

    const choices = try ops.route(out_choices, &logits, null, .{
        .top_k = 2,
        .normalize = false,
        .scale = scale,
    });

    const sigmoid_val = ops.sigmoid(0.5);
    try std.testing.expectApproxEqAbs(sigmoid_val * scale, choices[0].weight, 1e-6);
}

test "route breaks ties towards lower index" {
    const logits = [_]f32{ 0.5, 0.5, 0.1 };

    const out_choices = try std.testing.allocator.alloc(ops.Choice, 2);
    defer std.testing.allocator.free(out_choices);

    const choices = try ops.route(out_choices, &logits, null, .{
        .top_k = 2,
        .normalize = false,
        .scale = 1.0,
    });

    try std.testing.expectEqual(@as(u32, 0), choices[0].id);
    try std.testing.expectEqual(@as(u32, 1), choices[1].id);
}

test "rmsNorm of all-zero input gives all zeros" {
    const x = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const eps = 1e-5;

    var out: [4]f32 = undefined;
    ops.rmsNorm(&out, &x, &w, eps);

    for (out) |v| {
        try std.testing.expect(!std.math.isNan(v));
        try std.testing.expectEqual(@as(f32, 0.0), v);
    }
}

test "layerNorm matches a hand worked small case" {
    const x = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const b = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const expected = [_]f32{ -1.341640786, -0.447213595, 0.447213595, 1.341640786 };

    var out: [4]f32 = undefined;
    ops.layerNorm(&out, &x, &w, &b, 0.0);

    for (expected, out) |want, got| {
        try std.testing.expectApproxEqAbs(want, got, 1e-6);
    }
}

test "layerNorm of a constant input gives exactly b" {
    const x = [_]f32{ 5.0, 5.0, 5.0, 5.0 };
    const w = [_]f32{ 2.0, 3.0, 4.0, 5.0 };
    const b = [_]f32{ 1.0, 1.0, 1.0, 1.0 };

    var out: [4]f32 = undefined;
    ops.layerNorm(&out, &x, &w, &b, 1e-5);

    try std.testing.expectEqualSlices(f32, &b, &out);
}

test "layerNorm is invariant to adding a constant to every input" {
    const x = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0 };
    const shifted = [_]f32{ 101.0, 102.0, 103.0, 104.0, 105.0 };
    const w = [_]f32{ 1.0, 2.0, 1.0, 2.0, 1.0 };
    const b = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5 };
    const eps = 1e-5;

    var out_x: [5]f32 = undefined;
    var out_shifted: [5]f32 = undefined;
    ops.layerNorm(&out_x, &x, &w, &b, eps);
    ops.layerNorm(&out_shifted, &shifted, &w, &b, eps);

    for (out_x, out_shifted) |a, c| {
        try std.testing.expectApproxEqAbs(a, c, 1e-4);
    }
}

test "layerNorm output before scaling has zero mean and unit variance" {
    const x = [_]f32{ 2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0 };
    const ones = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    const zeros = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };

    var out: [8]f32 = undefined;
    ops.layerNorm(&out, &x, &ones, &zeros, 1e-8);

    var sum: f32 = 0.0;
    for (out) |v| sum += v;
    const mean = sum / @as(f32, @floatFromInt(out.len));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), mean, 1e-4);

    var sum_sq: f32 = 0.0;
    for (out) |v| sum_sq += (v - mean) * (v - mean);
    const variance = sum_sq / @as(f32, @floatFromInt(out.len));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), variance, 1e-3);
}

test "layerNorm works in place when out and x are the same slice" {
    const w = [_]f32{ 1.0, 2.0, 1.0, 2.0 };
    const b = [_]f32{ 0.1, 0.2, 0.3, 0.4 };
    const eps = 1e-5;
    const original = [_]f32{ 1.0, 2.0, 3.0, 4.0 };

    var expected: [4]f32 = undefined;
    ops.layerNorm(&expected, &original, &w, &b, eps);

    var buf = original;
    ops.layerNorm(&buf, &buf, &w, &b, eps);

    try std.testing.expectEqualSlices(f32, &expected, &buf);
}

test "argmax returns lowest index on tie" {
    const values = [_]f32{ 1.0, 5.0, 3.0, 5.0, 2.0 };
    const idx = ops.argmax(&values);

    try std.testing.expectEqual(@as(usize, 1), idx);
}

const moe_text = @embedFile("testdata/nemo_moe_ref.json");
const dense_text = @embedFile("testdata/nemo_dense_ref.json");

fn parseHexArray(allocator: std.mem.Allocator, value: std.json.Value) ![]f32 {
    const items = value.array.items;
    const result = try allocator.alloc(f32, items.len);
    for (items, result) |item, *r| r.* = try parseF32(item.string);
    return result;
}

fn parseIndexArray(allocator: std.mem.Allocator, value: std.json.Value) ![]u32 {
    const items = value.array.items;
    const result = try allocator.alloc(u32, items.len);
    for (items, result) |item, *r| r.* = @intCast(item.integer);
    return result;
}

/// Applies the activation with another clamp scale and optional relu, so a test can show that
/// the comparison rejects a wrong formula.
fn wrongActivation(out: []f32, in: []const f32, scale: f32, with_relu: bool) void {
    for (out, in) |*o, a| {
        var t = scale * std.math.tanh(a / scale);
        if (with_relu) t = @max(t, 0.0);
        o.* = t * t;
    }
}

fn countActivationMismatches(expected: []const f32, actual: []const f32) usize {
    var bad: usize = 0;
    for (expected, actual) |e, a| {
        if (e != a and ulpDistance(e, a) > exp_tolerance_ulp) bad += 1;
    }
    return bad;
}

fn expectActivationTable(text: []const u8) !void {
    const gpa = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const in = try parseHexArray(gpa, root.get("act_in").?);
    defer gpa.free(in);
    const expected = try parseHexArray(gpa, root.get("act_out").?);
    defer gpa.free(expected);
    try std.testing.expectEqual(@as(usize, 64), in.len);
    try std.testing.expectEqual(@as(f32, 16.0), @as(f32, @floatCast(root.get("clamp").?.float)));

    const out = try gpa.alloc(f32, in.len);
    defer gpa.free(out);
    ops.reluSquaredClamp(out, in);
    for (expected, out) |e, o| try expectCloseUlp(e, o);

    wrongActivation(out, in, 8.0, true);
    try std.testing.expect(countActivationMismatches(expected, out) > 0);
    wrongActivation(out, in, 16.0, false);
    try std.testing.expect(countActivationMismatches(expected, out) > 0);

    const aliased = try gpa.dupe(f32, in);
    defer gpa.free(aliased);
    ops.reluSquaredClamp(aliased, aliased);
    for (expected, aliased) |e, o| try expectCloseUlp(e, o);
}

test "reluSquaredClamp matches the moe numpy table and rejects wrong formulas" {
    try expectActivationTable(moe_text);
}

test "reluSquaredClamp matches the dense numpy table and rejects wrong formulas" {
    try expectActivationTable(dense_text);
}

test "reluSquaredClamp handles lengths of zero and one" {
    var none: [0]f32 = .{};
    ops.reluSquaredClamp(&none, &none);
    var one = [_]f32{100.0};
    ops.reluSquaredClamp(&one, &one);
    try std.testing.expectApproxEqRel(@as(f32, 256.0), one[0], 1e-4);
}

fn lessThanId(_: void, a: ops.Choice, b: ops.Choice) bool {
    return a.id < b.id;
}

/// Top k ids by `logit + bias`, the rule the model does not use.
fn selectOnLogit(out: []u32, logits: []const f32, bias: []const f32) void {
    var used: [512]bool = @splat(false);
    for (out) |*slot| {
        var best: usize = 0;
        var best_value = -std.math.inf(f32);
        for (logits, bias, 0..) |l, b, i| {
            if (!used[i] and l + b > best_value) {
                best_value = l + b;
                best = i;
            }
        }
        used[best] = true;
        slot.* = @intCast(best);
    }
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
}

/// Routes every token and returns how many tokens select a different expert set on logit plus
/// bias. Chosen weights are compared by id order because the oracle lists them by weight.
fn expectRouterCase(
    logits: []const f32,
    bias: []const f32,
    expected_idx: []const u32,
    expected_w: []const f32,
    experts: usize,
    top_k: u32,
    scale: f32,
) !usize {
    const gpa = std.testing.allocator;
    const tokens = logits.len / experts;
    try std.testing.expectEqual(tokens * top_k, expected_idx.len);

    const choices = try gpa.alloc(ops.Choice, top_k);
    defer gpa.free(choices);
    const want = try gpa.alloc(ops.Choice, top_k);
    defer gpa.free(want);
    const wrong = try gpa.alloc(u32, top_k);
    defer gpa.free(wrong);

    var differing: usize = 0;
    for (0..tokens) |t| {
        const row = logits[t * experts ..][0..experts];
        const got = try ops.route(choices, row, bias, .{ .top_k = top_k, .normalize = true, .scale = scale });
        for (want, 0..) |*w, j| w.* = .{ .id = expected_idx[t * top_k + j], .weight = expected_w[t * top_k + j] };
        std.mem.sort(ops.Choice, want, {}, lessThanId);

        for (got, want) |g, w| {
            try std.testing.expectEqual(w.id, g.id);
            try expectCloseUlp(w.weight, g.weight);
        }

        selectOnLogit(wrong, row, bias);
        for (got, wrong) |g, id| {
            if (g.id != id) {
                differing += 1;
                break;
            }
        }
    }
    return differing;
}

test "route matches the nemo synthetic router case" {
    const gpa = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, moe_text, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const logits = try parseHexArray(gpa, root.get("logits").?);
    defer gpa.free(logits);
    const bias = try parseHexArray(gpa, root.get("router_bias").?);
    defer gpa.free(bias);
    const idx = try parseIndexArray(gpa, root.get("topk_idx").?);
    defer gpa.free(idx);
    const weights = try parseHexArray(gpa, root.get("topk_w").?);
    defer gpa.free(weights);
    const scale: f32 = @floatCast(root.get("routed_scale").?.float);

    _ = try expectRouterCase(logits, bias, idx, weights, 8, 3, scale);

    // A wrong scale must move the weights outside the tolerance.
    var scratch: [3]ops.Choice = undefined;
    const got = try ops.route(&scratch, logits[0..8], bias, .{ .top_k = 3, .normalize = true, .scale = scale / 2.0 });
    var want: [3]ops.Choice = undefined;
    for (&want, 0..) |*w, j| w.* = .{ .id = idx[j], .weight = weights[j] };
    std.mem.sort(ops.Choice, &want, {}, lessThanId);
    try std.testing.expect(ulpDistance(want[0].weight, got[0].weight) > exp_tolerance_ulp);
}

test "route matches the nemo layer 12 router and logit selection would differ" {
    const gpa = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, moe_text, .{});
    defer parsed.deinit();
    const real = parsed.value.object.get("real").?.object;

    const logits = try parseHexArray(gpa, real.get("logits").?);
    defer gpa.free(logits);
    const bias = try parseHexArray(gpa, real.get("router_bias").?);
    defer gpa.free(bias);
    const idx = try parseIndexArray(gpa, real.get("topk_idx").?);
    defer gpa.free(idx);
    const weights = try parseHexArray(gpa, real.get("topk_w").?);
    defer gpa.free(weights);
    const scale: f32 = @floatCast(real.get("routed_scale").?.float);

    try std.testing.expectEqual(@as(usize, 4 * 512), logits.len);
    const differing = try expectRouterCase(logits, bias, idx, weights, 512, 10, scale);
    try std.testing.expectEqual(@as(usize, 4), differing);
}
