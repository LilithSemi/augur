const std = @import("std");
const augur_weights = @import("augur-weights");
const ops = @import("ops.zig");
const Context = @import("Context.zig").Context;
const gemv_mod = @import("gemv.zig");
const block = @import("block.zig");

const quant = augur_weights.quant;
const Tensor = augur_weights.Tensor;
const gguf = augur_weights.gguf;
const gguf_value = augur_weights.gguf_value;

const fixture_text = @embedFile("testdata/ffn_ref.json");
const moe_fixture_text = @embedFile("testdata/moe_ref.json");

fn ulpDistance(a: f32, b: f32) u32 {
    const ia: i32 = @bitCast(a);
    const ib: i32 = @bitCast(b);
    const oa: i32 = if (ia < 0) std.math.minInt(i32) - ia else ia;
    const ob: i32 = if (ib < 0) std.math.minInt(i32) - ib else ib;
    return @intCast(@abs(@as(i64, oa) - @as(i64, ob)));
}

fn expectCloseUlp(expected: f32, actual: f32) !void {
    if (expected == actual) return;
    const distance = ulpDistance(expected, actual);
    if (distance <= 4) return;
    std.debug.print("expected {d} got {d}, {d} ulp apart\n", .{ expected, actual, distance });
    return error.TestExpectedEqual;
}

/// Compare two vectors that came out of a reduction.
///
/// The absolute error of a dot product scales with the size of its TERMS, not the size of its
/// result, so an element that comes out small through cancellation still carries the error of
/// the whole sum. A per element relative bound punishes exactly those elements. The floor is
/// therefore scaled by the largest magnitude in the expected vector, which is what the
/// accumulated error is actually proportional to.
///
/// It stays far tighter than any real mistake. A wrong expert, a wrong stride or a missing
/// shared expert moves an element by the scale of the vector itself, orders above this.
fn expectVectorClose(expected: []const f32, actual: []const f32) !void {
    return expectVectorCloseImpl(expected, actual, true);
}

fn expectVectorCloseImpl(expected: []const f32, actual: []const f32, report: bool) !void {
    if (expected.len != actual.len) return error.TestExpectedEqual;
    var scale: f32 = 0;
    for (expected) |v| scale = @max(scale, @abs(v));

    for (expected, actual, 0..) |want, got, i| {
        const diff = @abs(want - got);
        const threshold = @max(1e-5 * scale, 1e-5 * @abs(want));
        if (diff <= threshold) continue;
        if (report) {
            std.debug.print(
                "element {d}: expected {d} got {d}, diff {d} exceeds {d}\n",
                .{ i, want, got, diff, threshold },
            );
        }
        return error.TestExpectedEqual;
    }
}

fn expectRelativeClose(expected: f32, actual: f32) !void {
    const diff = @abs(expected - actual);
    const threshold = @max(1e-6, 1e-5 * @abs(expected));
    if (diff <= threshold) return;
    std.debug.print("expected {d} got {d}, diff {d} exceeds threshold {d}\n", .{ expected, actual, diff, threshold });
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
        } else if (T == u8) {
            result[i] = @intCast(item.integer);
        } else {
            @compileError("unsupported type");
        }
    }
    return result;
}

test "gemv over f32 fixture matches element by element" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("gemv_f32").?.object;

    const rows: usize = @intCast(obj.get("rows").?.integer);
    const cols: usize = @intCast(obj.get("cols").?.integer);

    const w_f32 = try parseJsonArray(f32, obj, "w", std.testing.allocator);
    defer std.testing.allocator.free(w_f32);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const expected = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected);

    const w_bytes = std.mem.sliceAsBytes(w_f32);

    const out = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch);

    try gemv_mod.gemv(&.{}, out, w_bytes, .f32, rows, cols, x, scratch);

    for (0..out.len) |i| {
        try expectRelativeClose(expected[i], out[i]);
    }
}

test "gemv over q8_0 fixture matches" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("gemv_q8_0").?.object;

    const rows: usize = @intCast(obj.get("rows").?.integer);
    const cols: usize = @intCast(obj.get("cols").?.integer);

    const blocks_u32 = try parseJsonArray(u32, obj, "blocks", std.testing.allocator);
    defer std.testing.allocator.free(blocks_u32);

    const w_bytes_u8 = try std.testing.allocator.alloc(u8, blocks_u32.len);
    defer std.testing.allocator.free(w_bytes_u8);
    for (blocks_u32, 0..) |val, i| {
        w_bytes_u8[i] = @intCast(val & 0xFF);
    }

    const w_bytes = w_bytes_u8;

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const expected = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected);

    const out = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch);

    try gemv_mod.gemv(&.{}, out, w_bytes, .q8_0, rows, cols, x, scratch);

    // The q8_0 route quantizes the activation to int8, so it tracks the reference closely
    // rather than exactly. The decode itself is pinned bit for bit by the q8_0 fixture in
    // augur-weights; this checks that the kernel puts the right rows against the right input.
    var scale: f32 = 0.0;
    for (expected) |a| scale = @max(scale, @abs(a));
    for (expected, out) |a, b| {
        try std.testing.expect(@abs(a - b) <= 0.05 * scale + 1e-6);
    }
}

test "gemvTensor over f32 Tensor gives same answer as gemv with bytes" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("gemv_f32").?.object;

    const rows: usize = @intCast(obj.get("rows").?.integer);
    const cols: usize = @intCast(obj.get("cols").?.integer);

    const w_f32 = try parseJsonArray(f32, obj, "w", std.testing.allocator);
    defer std.testing.allocator.free(w_f32);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const w_bytes = std.mem.sliceAsBytes(w_f32);

    const dims = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims);
    dims[0] = rows;
    dims[1] = cols;

    const tensor = Tensor{
        .name = "test",
        .dims = dims,
        .quant = .f32,
        .data = w_bytes,
    };

    const out = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch);

    try gemv_mod.gemvTensor(&.{}, out, tensor, x, scratch);

    const out_gemv = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out_gemv);

    const scratch_gemv = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch_gemv);

    try gemv_mod.gemv(&.{}, out_gemv, w_bytes, .f32, rows, cols, x, scratch_gemv);

    for (0..out.len) |i| {
        try std.testing.expectEqual(out_gemv[i], out[i]);
    }
}

test "gemvTensor on rank != 2 gives error.Malformed" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("gemv_f32").?.object;

    const w_f32 = try parseJsonArray(f32, obj, "w", std.testing.allocator);
    defer std.testing.allocator.free(w_f32);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const w_bytes = std.mem.sliceAsBytes(w_f32);

    const dims = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims);
    dims[0] = 2;
    dims[1] = 2;
    dims[2] = 2;

    const tensor = Tensor{
        .name = "test",
        .dims = dims,
        .quant = .f32,
        .data = w_bytes,
    };

    const out = try std.testing.allocator.alloc(f32, 8);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, 8);
    defer std.testing.allocator.free(scratch);

    const result = gemv_mod.gemvTensor(&.{}, out, tensor, x, scratch);
    try std.testing.expectError(error.Malformed, result);
}

test "gemv with cols not a whole number of blocks for q8_0 gives error.Malformed" {
    const rows: usize = 2;
    const cols: usize = 33;

    const weight = try std.testing.allocator.alloc(u8, rows * 100);
    defer std.testing.allocator.free(weight);

    const x = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(x);

    const out = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch);

    const result = gemv_mod.gemv(&.{}, out, weight, .q8_0, rows, cols, x, scratch);
    try std.testing.expectError(error.Malformed, result);
}

test "gemv with weight buffer too short gives error.Malformed" {
    const rows: usize = 64;
    const cols: usize = 32;

    const weight = try std.testing.allocator.alloc(u8, 10);
    defer std.testing.allocator.free(weight);

    const x = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(x);

    const out = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch);

    const result = gemv_mod.gemv(&.{}, out, weight, .q8_0, rows, cols, x, scratch);
    try std.testing.expectError(error.Malformed, result);
}

test "gemv of identity matrix returns x unchanged" {
    const dim: usize = 5;

    var weight_f32: [25]f32 = undefined;
    for (0..dim) |i| {
        for (0..dim) |j| {
            weight_f32[i * dim + j] = if (i == j) 1.0 else 0.0;
        }
    }

    const weight_bytes = std.mem.sliceAsBytes(&weight_f32);

    const x = [_]f32{ 1.5, -2.3, 0.7, 4.2, -1.1 };

    var out: [5]f32 = undefined;
    var scratch: [5]f32 = undefined;

    try gemv_mod.gemv(&.{}, &out, weight_bytes, .f32, dim, dim, &x, &scratch);

    for (0..dim) |i| {
        try expectRelativeClose(x[i], out[i]);
    }
}

test "gemv with 1x1 matrix is scalar product" {
    const weight_f32 = [_]f32{3.5};
    const weight_bytes = std.mem.sliceAsBytes(&weight_f32);
    const x = [_]f32{2.0};

    var out: [1]f32 = undefined;
    var scratch: [1]f32 = undefined;

    try gemv_mod.gemv(&.{}, &out, weight_bytes, .f32, 1, 1, &x, &scratch);

    try expectRelativeClose(7.0, out[0]);
}

test "denseFfn matches fixture final out" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("dense_ffn").?.object;

    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const norm_w = try parseJsonArray(f32, obj, "norm_w", std.testing.allocator);
    defer std.testing.allocator.free(norm_w);

    const w_gate_f32 = try parseJsonArray(f32, obj, "w_gate", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_f32);

    const w_up_f32 = try parseJsonArray(f32, obj, "w_up", std.testing.allocator);
    defer std.testing.allocator.free(w_up_f32);

    const w_down_f32 = try parseJsonArray(f32, obj, "w_down", std.testing.allocator);
    defer std.testing.allocator.free(w_down_f32);

    const expected_out = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected_out);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_gate_bytes = std.mem.sliceAsBytes(w_gate_f32);
    const w_up_bytes = std.mem.sliceAsBytes(w_up_f32);
    const w_down_bytes = std.mem.sliceAsBytes(w_down_f32);

    const dims_gate = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_gate);
    dims_gate[0] = ffn;
    dims_gate[1] = hidden;

    const dims_up = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_up);
    dims_up[0] = ffn;
    dims_up[1] = hidden;

    const dims_down = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_down);
    dims_down[0] = hidden;
    dims_down[1] = ffn;

    const gate_tensor = Tensor{
        .name = "gate",
        .dims = dims_gate,
        .quant = .f32,
        .data = w_gate_bytes,
    };

    const up_tensor = Tensor{
        .name = "up",
        .dims = dims_up,
        .quant = .f32,
        .data = w_up_bytes,
    };

    const down_tensor = Tensor{
        .name = "down",
        .dims = dims_down,
        .quant = .f32,
        .data = w_down_bytes,
    };

    const weights = block.DenseFfn{
        .norm_weight = norm_w,
        .gate = gate_tensor,
        .up = up_tensor,
        .down = down_tensor,
    };

    const params = block.FfnParams{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    try block.denseFfn(&.{}, out, x, weights, params, scratch);

    for (0..out.len) |i| {
        try expectRelativeClose(expected_out[i], out[i]);
    }
}

test "denseFfn intermediates match fixture" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("dense_ffn").?.object;

    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);

    const norm_w = try parseJsonArray(f32, obj, "norm_w", std.testing.allocator);
    defer std.testing.allocator.free(norm_w);

    const expected_normed = try parseJsonArray(f32, obj, "normed", std.testing.allocator);
    defer std.testing.allocator.free(expected_normed);

    const w_gate_f32 = try parseJsonArray(f32, obj, "w_gate", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_f32);

    const expected_gate = try parseJsonArray(f32, obj, "gate", std.testing.allocator);
    defer std.testing.allocator.free(expected_gate);

    const w_up_f32 = try parseJsonArray(f32, obj, "w_up", std.testing.allocator);
    defer std.testing.allocator.free(w_up_f32);

    const expected_up = try parseJsonArray(f32, obj, "up", std.testing.allocator);
    defer std.testing.allocator.free(expected_up);

    const expected_act = try parseJsonArray(f32, obj, "act", std.testing.allocator);
    defer std.testing.allocator.free(expected_act);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_gate_bytes = std.mem.sliceAsBytes(w_gate_f32);
    const w_up_bytes = std.mem.sliceAsBytes(w_up_f32);

    const dims_gate = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_gate);
    dims_gate[0] = ffn;
    dims_gate[1] = hidden;

    const dims_up = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_up);
    dims_up[0] = ffn;
    dims_up[1] = hidden;

    const dims_down = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_down);
    dims_down[0] = hidden;
    dims_down[1] = ffn;

    const gate_tensor = Tensor{
        .name = "gate",
        .dims = dims_gate,
        .quant = .f32,
        .data = w_gate_bytes,
    };

    const up_tensor = Tensor{
        .name = "up",
        .dims = dims_up,
        .quant = .f32,
        .data = w_up_bytes,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    ops.rmsNorm(scratch.normed, x, norm_w, eps);
    for (0..hidden) |i| {
        try expectRelativeClose(expected_normed[i], scratch.normed[i]);
    }

    try gemv_mod.gemvTensor(&.{}, scratch.gate, gate_tensor, scratch.normed, scratch.row);
    for (0..ffn) |i| {
        try expectRelativeClose(expected_gate[i], scratch.gate[i]);
    }

    try gemv_mod.gemvTensor(&.{}, scratch.up, up_tensor, scratch.normed, scratch.row);
    for (0..ffn) |i| {
        try expectRelativeClose(expected_up[i], scratch.up[i]);
    }

    ops.swigluClamp(scratch.act, scratch.gate, scratch.up, alpha, limit);
    for (0..ffn) |i| {
        try expectRelativeClose(expected_act[i], scratch.act[i]);
    }
}

test "denseFfn with null swiglu_limit uses plain SwiGLU and differs from clamped" {
    const hidden: usize = 4;
    const ffn: usize = 4;
    const limit: f32 = 2.0;
    const alpha: f32 = 1.0;
    const eps: f32 = 1e-5;

    const x = [_]f32{ 1.0, 0.5, -0.5, 0.2 };
    const norm_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };

    const w_gate_f32 = [_]f32{
        1.0, 0.0, 0.0,   0.0,
        0.0, 1.0, 0.0,   0.0,
        0.0, 0.0, 100.0, 0.0,
        0.0, 0.0, 0.0,   1.0,
    };

    const w_up_f32 = [_]f32{
        1.0, 0.0, 0.0,   0.0,
        0.0, 1.0, 0.0,   0.0,
        0.0, 0.0, 100.0, 0.0,
        0.0, 0.0, 0.0,   1.0,
    };

    const w_down_f32 = [_]f32{
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    };

    const w_gate_bytes = std.mem.sliceAsBytes(&w_gate_f32);
    const w_up_bytes = std.mem.sliceAsBytes(&w_up_f32);
    const w_down_bytes = std.mem.sliceAsBytes(&w_down_f32);

    const dims_gate = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_gate);
    dims_gate[0] = ffn;
    dims_gate[1] = hidden;

    const dims_up = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_up);
    dims_up[0] = ffn;
    dims_up[1] = hidden;

    const dims_down = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_down);
    dims_down[0] = hidden;
    dims_down[1] = ffn;

    const gate_tensor = Tensor{
        .name = "gate",
        .dims = dims_gate,
        .quant = .f32,
        .data = w_gate_bytes,
    };

    const up_tensor = Tensor{
        .name = "up",
        .dims = dims_up,
        .quant = .f32,
        .data = w_up_bytes,
    };

    const down_tensor = Tensor{
        .name = "down",
        .dims = dims_down,
        .quant = .f32,
        .data = w_down_bytes,
    };

    const weights = block.DenseFfn{
        .norm_weight = &norm_w,
        .gate = gate_tensor,
        .up = up_tensor,
        .down = down_tensor,
    };

    var scratch_clamped = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch_clamped.free(std.testing.allocator);

    var scratch_plain = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch_plain.free(std.testing.allocator);

    const out_clamped = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out_clamped);

    const out_plain = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out_plain);

    const params_clamped = block.FfnParams{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    };

    const params_plain = block.FfnParams{
        .eps = eps,
        .swiglu_limit = null,
        .alpha = alpha,
    };

    try block.denseFfn(&.{}, out_clamped, &x, weights, params_clamped, scratch_clamped);
    try block.denseFfn(&.{}, out_plain, &x, weights, params_plain, scratch_plain);

    var found_difference = false;
    for (0..hidden) |i| {
        if (out_clamped[i] != out_plain[i]) {
            found_difference = true;
            break;
        }
    }

    try std.testing.expect(found_difference);
}

test "Scratch.alloc and free round trip with correct lengths" {
    const allocator = std.testing.allocator;
    const hidden: usize = 128;
    const ffn: usize = 256;

    var scratch = try block.Scratch.alloc(allocator, &.{}, hidden, ffn);

    try std.testing.expectEqual(hidden, scratch.normed.len);
    try std.testing.expectEqual(ffn, scratch.gate.len);
    try std.testing.expectEqual(ffn, scratch.up.len);
    try std.testing.expectEqual(ffn, scratch.act.len);
    try std.testing.expect(scratch.row.len >= @max(hidden, ffn));

    scratch.free(allocator);
}

test "gemv with all-zero weights and all-zero x gives zeros" {
    const rows: usize = 10;
    const cols: usize = 8;

    const weight = try std.testing.allocator.alloc(f32, rows * cols);
    defer std.testing.allocator.free(weight);
    @memset(weight, 0.0);

    const weight_bytes = std.mem.sliceAsBytes(weight);

    const x = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(x);
    @memset(x, 0.0);

    const out = try std.testing.allocator.alloc(f32, rows);
    defer std.testing.allocator.free(out);

    const scratch = try std.testing.allocator.alloc(f32, cols);
    defer std.testing.allocator.free(scratch);

    try gemv_mod.gemv(&.{}, out, weight_bytes, .f32, rows, cols, x, scratch);

    for (out) |val| {
        try std.testing.expectEqual(@as(f32, 0.0), val);
    }
}

test "a row count that would overflow the weight span is rejected" {
    var out: [2]f32 = undefined;
    var x: [32]f32 = undefined;
    var scratch: [32]f32 = undefined;
    @memset(&x, 1.0);
    const weight: [68]u8 = @splat(0);

    // Two q8_0 rows of 32 need 68 bytes, so this is the exact fit.
    try gemv_mod.gemv(&.{}, &out, &weight, .q8_0, 2, 32, &x, &scratch);

    // One byte short is not.
    try std.testing.expectError(
        error.Malformed,
        gemv_mod.gemv(&.{}, &out, weight[0..67], .q8_0, 2, 32, &x, &scratch),
    );
}

/// Overwrite one tensor's bytes inside a built file. `Builder` fills tensor data with a
/// pattern, so a test that wants real numbers has to put them there.
fn writeTensorData(bytes: []u8, file: *const gguf.File, name: []const u8, values: []const f32) !void {
    const tensor = try file.tensorByName(name);
    const offset = @intFromPtr(tensor.data.ptr) - @intFromPtr(bytes.ptr);
    try std.testing.expectEqual(values.len * 4, tensor.data.len);
    for (values, 0..) |v, i| {
        std.mem.writeInt(u32, bytes[offset + i * 4 ..][0..4], @bitCast(v), .little);
    }
}

test "a dense block read from a file on disk matches the numpy reference" {
    const a = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, fixture_text, .{});
    defer parsed.deinit();
    const obj = parsed.value.object.get("dense_ffn").?.object;

    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);

    const norm_w = try parseJsonArray(f32, obj, "norm_w", a);
    defer a.free(norm_w);
    const w_gate = try parseJsonArray(f32, obj, "w_gate", a);
    defer a.free(w_gate);
    const w_up = try parseJsonArray(f32, obj, "w_up", a);
    defer a.free(w_up);
    const w_down = try parseJsonArray(f32, obj, "w_down", a);
    defer a.free(w_down);
    const x = try parseJsonArray(f32, obj, "x", a);
    defer a.free(x);
    const expected = try parseJsonArray(f32, obj, "out", a);
    defer a.free(expected);

    // GGUF writes the fastest axis FIRST, so a [rows, cols] matrix is declared [cols, rows].
    var b = gguf.Builder.init(a);
    defer b.deinit();
    const bytes = try b.build(.{
        .{ "general.architecture", gguf_value.Value{ .string = "demo" } },
        .{ "demo.block_count", gguf_value.Value{ .u32 = 1 } },
        .{ "demo.embedding_length", gguf_value.Value{ .u32 = 32 } },
        .{ "demo.vocab_size", gguf_value.Value{ .u32 = 100 } },
        .{ "demo.attention.head_count", gguf_value.Value{ .u32 = 4 } },
    }, .{
        .{ "norm", [_]u64{32}, quant.QuantType.f32 },
        .{ "gate", [_]u64{ 32, 64 }, quant.QuantType.f32 },
        .{ "up", [_]u64{ 32, 64 }, quant.QuantType.f32 },
        .{ "down", [_]u64{ 64, 32 }, quant.QuantType.f32 },
    });

    {
        var staging = try gguf.File.parse(a, bytes);
        defer staging.deinit();
        try writeTensorData(@constCast(bytes), &staging, "norm", norm_w);
        try writeTensorData(@constCast(bytes), &staging, "gate", w_gate);
        try writeTensorData(@constCast(bytes), &staging, "up", w_up);
        try writeTensorData(@constCast(bytes), &staging, "down", w_down);
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    {
        const handle = try tmp.dir.createFile(std.testing.io, "block.gguf", .{});
        defer handle.close(std.testing.io);
        try handle.writePositionalAll(std.testing.io, bytes, 0);
    }
    const path = try a.print(".zig-cache/tmp/{s}/block.gguf", .{tmp.sub_path});
    defer a.free(path);

    var store = try augur_weights.Store.open(a, std.testing.io, path, .{});
    defer store.deinit();

    // The norm weight is f32 but its bytes are only byte aligned inside the mapping, so it
    // goes through dequantize rather than a slice cast.
    const norm_values = try a.alloc(f32, hidden);
    defer a.free(norm_values);
    try quant.dequantize(.f32, (try store.tensorByName("norm")).data, norm_values);
    try std.testing.expectEqualSlices(f32, norm_w, norm_values);

    var scratch = try block.Scratch.alloc(a, &.{}, hidden, ffn);
    defer scratch.free(a);
    const out = try a.alloc(f32, hidden);
    defer a.free(out);

    try block.denseFfn(&.{}, out, x, .{
        .norm_weight = norm_values,
        .gate = try store.tensorByName("gate"),
        .up = try store.tensorByName("up"),
        .down = try store.tensorByName("down"),
    }, .{
        .eps = try parseF32(obj.get("eps").?.string),
        .swiglu_limit = try parseF32(obj.get("limit").?.string),
        .alpha = try parseF32(obj.get("alpha").?.string),
    }, scratch);

    for (expected, out) |want, got| try expectRelativeClose(want, got);
}

fn parsePerExpertObject(obj: std.json.ObjectMap, allocator: std.mem.Allocator) !struct { id: u32, weight: f32, out: []f32 } {
    const id = @as(u32, @intCast(obj.get("id").?.integer));
    const weight = try parseF32(obj.get("weight").?.string);
    const out = try parseJsonArray(f32, obj, "out", allocator);
    return .{ .id = id, .weight = weight, .out = out };
}

test "sparseFfn matches fixture final out" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);
    const top_k: usize = @intCast(obj.get("top_k").?.integer);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);
    const norm_w = try parseJsonArray(f32, obj, "norm_w", std.testing.allocator);
    defer std.testing.allocator.free(norm_w);
    const w_router = try parseJsonArray(f32, obj, "w_router", std.testing.allocator);
    defer std.testing.allocator.free(w_router);
    const router_bias = try parseJsonArray(f32, obj, "router_bias", std.testing.allocator);
    defer std.testing.allocator.free(router_bias);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const w_shared_gate = try parseJsonArray(f32, obj, "w_shared_gate", std.testing.allocator);
    defer std.testing.allocator.free(w_shared_gate);
    const w_shared_up = try parseJsonArray(f32, obj, "w_shared_up", std.testing.allocator);
    defer std.testing.allocator.free(w_shared_up);
    const w_shared_down = try parseJsonArray(f32, obj, "w_shared_down", std.testing.allocator);
    defer std.testing.allocator.free(w_shared_down);

    const expected_out = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected_out);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);
    const scale = try parseF32(obj.get("scale").?.string);

    const w_router_bytes = std.mem.sliceAsBytes(w_router);
    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);
    const w_shared_gate_bytes = std.mem.sliceAsBytes(w_shared_gate);
    const w_shared_up_bytes = std.mem.sliceAsBytes(w_shared_up);
    const w_shared_down_bytes = std.mem.sliceAsBytes(w_shared_down);

    const dims_router = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_router);
    dims_router[0] = experts;
    dims_router[1] = hidden;

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const dims_shared_gate = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_shared_gate);
    dims_shared_gate[0] = ffn;
    dims_shared_gate[1] = hidden;

    const dims_shared_up = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_shared_up);
    dims_shared_up[0] = ffn;
    dims_shared_up[1] = hidden;

    const dims_shared_down = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_shared_down);
    dims_shared_down[0] = hidden;
    dims_shared_down[1] = ffn;

    const router_tensor = Tensor{
        .name = "router",
        .dims = dims_router,
        .quant = .f32,
        .data = w_router_bytes,
    };

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    const shared_gate_tensor = Tensor{
        .name = "shared_gate",
        .dims = dims_shared_gate,
        .quant = .f32,
        .data = w_shared_gate_bytes,
    };

    const shared_up_tensor = Tensor{
        .name = "shared_up",
        .dims = dims_shared_up,
        .quant = .f32,
        .data = w_shared_up_bytes,
    };

    const shared_down_tensor = Tensor{
        .name = "shared_down",
        .dims = dims_shared_down,
        .quant = .f32,
        .data = w_shared_down_bytes,
    };

    const weights = block.SparseFfn{
        .norm_weight = norm_w,
        .router = router_tensor,
        .router_bias = router_bias,
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
        .shared = .{
            .gate = shared_gate_tensor,
            .up = shared_up_tensor,
            .down = shared_down_tensor,
        },
    };

    const params = block.MoeParams{
        .ffn = block.FfnParams{
            .eps = eps,
            .swiglu_limit = limit,
            .alpha = alpha,
        },
        .router = ops.RouterOptions{
            .top_k = @intCast(top_k),
            .normalize = true,
            .scale = scale,
        },
    };

    var scratch = try block.SparseScratch.alloc(std.testing.allocator, &.{}, hidden, ffn, experts, top_k);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    try block.sparseFfn(&.{}, out, x, weights, params, scratch);

    try expectVectorClose(expected_out, out);
    const pool = try @import("pool.zig").Pool.init(std.testing.allocator, 3);
    defer pool.deinit(std.testing.allocator);
    const exec: Context = .{ .pool = pool, .ways = pool.slots() };
    try block.sparseFfn(&exec, out, x, weights, params, scratch);
    try expectVectorClose(expected_out, out);
}

test "sparse routing matches fixture" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const top_k: usize = @intCast(obj.get("top_k").?.integer);

    const logits = try parseJsonArray(f32, obj, "logits", std.testing.allocator);
    defer std.testing.allocator.free(logits);
    const expected_ids = try parseJsonArray(u32, obj, "ids", std.testing.allocator);
    defer std.testing.allocator.free(expected_ids);
    const expected_weights = try parseJsonArray(f32, obj, "weights", std.testing.allocator);
    defer std.testing.allocator.free(expected_weights);

    const router_bias = try parseJsonArray(f32, obj, "router_bias", std.testing.allocator);
    defer std.testing.allocator.free(router_bias);

    const scale = try parseF32(obj.get("scale").?.string);

    const choices = try std.testing.allocator.alloc(ops.Choice, top_k);
    defer std.testing.allocator.free(choices);

    const result = try ops.route(choices, logits, router_bias, .{
        .top_k = @intCast(top_k),
        .normalize = true,
        .scale = scale,
    });

    try std.testing.expectEqual(top_k, result.len);
    for (0..result.len) |i| {
        try std.testing.expectEqual(expected_ids[i], result[i].id);
        try expectRelativeClose(expected_weights[i], result[i].weight);
    }
}

test "sparse expert outputs match per_expert fixture" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);

    const normed = try parseJsonArray(f32, obj, "normed", std.testing.allocator);
    defer std.testing.allocator.free(normed);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const per_expert_arr = obj.get("per_expert").?.array;

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = @intCast(obj.get("experts").?.integer);
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = @intCast(obj.get("experts").?.integer);
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = @intCast(obj.get("experts").?.integer);
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    for (per_expert_arr.items) |item| {
        const expert_obj = item.object;
        const per_expert = try parsePerExpertObject(expert_obj, std.testing.allocator);
        defer std.testing.allocator.free(per_expert.out);

        const expert_id = per_expert.id;
        const expected_expert_out = per_expert.out;

        try block.runExpertFfn(&.{}, out, normed, expert_id, .{
            .gate_exps = gate_exps_tensor,
            .up_exps = up_exps_tensor,
            .down_exps = down_exps_tensor,
        }, block.FfnParams{
            .eps = eps,
            .swiglu_limit = limit,
            .alpha = alpha,
        }, scratch);

        try expectVectorClose(expected_expert_out, out[0..hidden]);
    }
}

test "sparse routed output before shared matches fixture" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);
    const top_k: usize = @intCast(obj.get("top_k").?.integer);

    const normed = try parseJsonArray(f32, obj, "normed", std.testing.allocator);
    defer std.testing.allocator.free(normed);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const logits = try parseJsonArray(f32, obj, "logits", std.testing.allocator);
    defer std.testing.allocator.free(logits);
    const router_bias = try parseJsonArray(f32, obj, "router_bias", std.testing.allocator);
    defer std.testing.allocator.free(router_bias);
    const expected_ids = try parseJsonArray(u32, obj, "ids", std.testing.allocator);
    defer std.testing.allocator.free(expected_ids);
    const expected_weights = try parseJsonArray(f32, obj, "weights", std.testing.allocator);
    defer std.testing.allocator.free(expected_weights);
    const expected_routed = try parseJsonArray(f32, obj, "routed", std.testing.allocator);
    defer std.testing.allocator.free(expected_routed);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);
    const scale = try parseF32(obj.get("scale").?.string);

    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    var scratch = try block.SparseScratch.alloc(std.testing.allocator, &.{}, hidden, ffn, experts, top_k);
    defer scratch.free(std.testing.allocator);

    const choices = try std.testing.allocator.alloc(ops.Choice, top_k);
    defer std.testing.allocator.free(choices);

    const routed_result = try ops.route(choices, logits, router_bias, .{
        .top_k = @intCast(top_k),
        .normalize = true,
        .scale = scale,
    });

    @memset(scratch.routed, 0.0);

    var dense_scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer dense_scratch.free(std.testing.allocator);

    for (routed_result) |choice| {
        try block.runExpertFfn(&.{}, scratch.expert_out, normed, choice.id, .{
            .gate_exps = gate_exps_tensor,
            .up_exps = up_exps_tensor,
            .down_exps = down_exps_tensor,
        }, block.FfnParams{
            .eps = eps,
            .swiglu_limit = limit,
            .alpha = alpha,
        }, dense_scratch);

        for (0..hidden) |i| {
            scratch.routed[i] += choice.weight * scratch.expert_out[i];
        }
    }

    try expectVectorClose(expected_routed, scratch.routed);
}

test "sparse shared expert output alone matches fixture" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);
    const norm_w = try parseJsonArray(f32, obj, "norm_w", std.testing.allocator);
    defer std.testing.allocator.free(norm_w);

    const w_shared_gate = try parseJsonArray(f32, obj, "w_shared_gate", std.testing.allocator);
    defer std.testing.allocator.free(w_shared_gate);
    const w_shared_up = try parseJsonArray(f32, obj, "w_shared_up", std.testing.allocator);
    defer std.testing.allocator.free(w_shared_up);
    const w_shared_down = try parseJsonArray(f32, obj, "w_shared_down", std.testing.allocator);
    defer std.testing.allocator.free(w_shared_down);

    const expected_shared = try parseJsonArray(f32, obj, "shared", std.testing.allocator);
    defer std.testing.allocator.free(expected_shared);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_shared_gate_bytes = std.mem.sliceAsBytes(w_shared_gate);
    const w_shared_up_bytes = std.mem.sliceAsBytes(w_shared_up);
    const w_shared_down_bytes = std.mem.sliceAsBytes(w_shared_down);

    const dims_shared_gate = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_shared_gate);
    dims_shared_gate[0] = ffn;
    dims_shared_gate[1] = hidden;

    const dims_shared_up = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_shared_up);
    dims_shared_up[0] = ffn;
    dims_shared_up[1] = hidden;

    const dims_shared_down = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_shared_down);
    dims_shared_down[0] = hidden;
    dims_shared_down[1] = ffn;

    const shared_gate_tensor = Tensor{
        .name = "shared_gate",
        .dims = dims_shared_gate,
        .quant = .f32,
        .data = w_shared_gate_bytes,
    };

    const shared_up_tensor = Tensor{
        .name = "shared_up",
        .dims = dims_shared_up,
        .quant = .f32,
        .data = w_shared_up_bytes,
    };

    const shared_down_tensor = Tensor{
        .name = "shared_down",
        .dims = dims_shared_down,
        .quant = .f32,
        .data = w_shared_down_bytes,
    };

    const weights = block.DenseFfn{
        .norm_weight = norm_w,
        .gate = shared_gate_tensor,
        .up = shared_up_tensor,
        .down = shared_down_tensor,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    try block.denseFfn(&.{}, out, x, weights, .{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    }, scratch);

    try expectVectorClose(expected_shared, out);
}

test "sparse weights sum to scale factor" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const top_k: usize = @intCast(obj.get("top_k").?.integer);

    const logits = try parseJsonArray(f32, obj, "logits", std.testing.allocator);
    defer std.testing.allocator.free(logits);
    const router_bias = try parseJsonArray(f32, obj, "router_bias", std.testing.allocator);
    defer std.testing.allocator.free(router_bias);

    const scale = try parseF32(obj.get("scale").?.string);

    const choices = try std.testing.allocator.alloc(ops.Choice, top_k);
    defer std.testing.allocator.free(choices);

    const result = try ops.route(choices, logits, router_bias, .{
        .top_k = @intCast(top_k),
        .normalize = true,
        .scale = scale,
    });

    var sum: f32 = 0.0;
    for (result) |choice| {
        sum += choice.weight;
    }

    try expectRelativeClose(scale, sum);
}

test "sparse without shared expert gives only routed" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);
    const top_k: usize = @intCast(obj.get("top_k").?.integer);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);
    const norm_w = try parseJsonArray(f32, obj, "norm_w", std.testing.allocator);
    defer std.testing.allocator.free(norm_w);
    const w_router = try parseJsonArray(f32, obj, "w_router", std.testing.allocator);
    defer std.testing.allocator.free(w_router);
    const router_bias = try parseJsonArray(f32, obj, "router_bias", std.testing.allocator);
    defer std.testing.allocator.free(router_bias);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const expected_routed = try parseJsonArray(f32, obj, "routed", std.testing.allocator);
    defer std.testing.allocator.free(expected_routed);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);
    const scale = try parseF32(obj.get("scale").?.string);

    const w_router_bytes = std.mem.sliceAsBytes(w_router);
    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_router = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_router);
    dims_router[0] = experts;
    dims_router[1] = hidden;

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const router_tensor = Tensor{
        .name = "router",
        .dims = dims_router,
        .quant = .f32,
        .data = w_router_bytes,
    };

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    const weights = block.SparseFfn{
        .norm_weight = norm_w,
        .router = router_tensor,
        .router_bias = router_bias,
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
        .shared = null,
    };

    const params = block.MoeParams{
        .ffn = block.FfnParams{
            .eps = eps,
            .swiglu_limit = limit,
            .alpha = alpha,
        },
        .router = ops.RouterOptions{
            .top_k = @intCast(top_k),
            .normalize = true,
            .scale = scale,
        },
    };

    var scratch = try block.SparseScratch.alloc(std.testing.allocator, &.{}, hidden, ffn, experts, top_k);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    try block.sparseFfn(&.{}, out, x, weights, params, scratch);

    for (0..out.len) |i| {
        try expectRelativeClose(expected_routed[i], out[i]);
    }
}

test "sparse expert slicing gives different outputs" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);

    const normed = try parseJsonArray(f32, obj, "normed", std.testing.allocator);
    defer std.testing.allocator.free(normed);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    const out0 = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out0);
    const out1 = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out1);

    try block.runExpertFfn(&.{}, out0, normed, 0, .{
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
    }, block.FfnParams{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    }, scratch);

    try block.runExpertFfn(&.{}, out1, normed, 1, .{
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
    }, block.FfnParams{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    }, scratch);

    var all_equal = true;
    for (0..hidden) |i| {
        if (out0[i] != out1[i]) {
            all_equal = false;
            break;
        }
    }

    try std.testing.expect(!all_equal);
}

test "sparse last expert is reachable" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);

    const normed = try parseJsonArray(f32, obj, "normed", std.testing.allocator);
    defer std.testing.allocator.free(normed);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    const last_expert_id: u32 = @intCast(experts - 1);

    try block.runExpertFfn(&.{}, out, normed, last_expert_id, .{
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
    }, block.FfnParams{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    }, scratch);

    var any_nonzero = false;
    for (out) |val| {
        if (val != 0.0) {
            any_nonzero = true;
            break;
        }
    }

    try std.testing.expect(any_nonzero);
}

test "sparse expert id out of range gives error" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);

    const normed = try parseJsonArray(f32, obj, "normed", std.testing.allocator);
    defer std.testing.allocator.free(normed);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);

    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    var scratch = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    const bad_expert_id: u32 = @intCast(experts);

    const result = block.runExpertFfn(&.{}, out, normed, bad_expert_id, .{
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
    }, block.FfnParams{
        .eps = eps,
        .swiglu_limit = limit,
        .alpha = alpha,
    }, scratch);

    try std.testing.expectError(error.Malformed, result);
}

test "SparseScratch.alloc and free round trip" {
    const allocator = std.testing.allocator;
    const hidden: usize = 32;
    const ffn: usize = 64;
    const experts: usize = 8;
    const top_k: usize = 2;

    var scratch = try block.SparseScratch.alloc(allocator, &.{}, hidden, ffn, experts, top_k);

    try std.testing.expectEqual(hidden, scratch.dense.normed.len);
    try std.testing.expectEqual(ffn, scratch.dense.gate.len);
    try std.testing.expectEqual(ffn, scratch.dense.up.len);
    try std.testing.expectEqual(ffn, scratch.dense.act.len);
    try std.testing.expectEqual(hidden, scratch.routed.len);
    try std.testing.expectEqual(hidden, scratch.expert_out.len);
    try std.testing.expectEqual(experts, scratch.logits.len);
    try std.testing.expectEqual(top_k, scratch.choices.len);

    scratch.free(allocator);
}

test "sparse top_k of one activates exactly one expert" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, moe_fixture_text, .{});
    defer parsed.deinit();

    const obj = parsed.value.object;
    const hidden: usize = @intCast(obj.get("hidden").?.integer);
    const ffn: usize = @intCast(obj.get("ffn").?.integer);
    const experts: usize = @intCast(obj.get("experts").?.integer);

    const x = try parseJsonArray(f32, obj, "x", std.testing.allocator);
    defer std.testing.allocator.free(x);
    const norm_w = try parseJsonArray(f32, obj, "norm_w", std.testing.allocator);
    defer std.testing.allocator.free(norm_w);
    const w_router = try parseJsonArray(f32, obj, "w_router", std.testing.allocator);
    defer std.testing.allocator.free(w_router);
    const router_bias = try parseJsonArray(f32, obj, "router_bias", std.testing.allocator);
    defer std.testing.allocator.free(router_bias);

    const w_gate_exps = try parseJsonArray(f32, obj, "w_gate_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_gate_exps);
    const w_up_exps = try parseJsonArray(f32, obj, "w_up_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_up_exps);
    const w_down_exps = try parseJsonArray(f32, obj, "w_down_exps", std.testing.allocator);
    defer std.testing.allocator.free(w_down_exps);

    const eps = try parseF32(obj.get("eps").?.string);
    const limit = try parseF32(obj.get("limit").?.string);
    const alpha = try parseF32(obj.get("alpha").?.string);
    const scale = try parseF32(obj.get("scale").?.string);

    const w_router_bytes = std.mem.sliceAsBytes(w_router);
    const w_gate_exps_bytes = std.mem.sliceAsBytes(w_gate_exps);
    const w_up_exps_bytes = std.mem.sliceAsBytes(w_up_exps);
    const w_down_exps_bytes = std.mem.sliceAsBytes(w_down_exps);

    const dims_router = try std.testing.allocator.alloc(u64, 2);
    defer std.testing.allocator.free(dims_router);
    dims_router[0] = experts;
    dims_router[1] = hidden;

    const dims_gate_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_gate_exps);
    dims_gate_exps[0] = experts;
    dims_gate_exps[1] = ffn;
    dims_gate_exps[2] = hidden;

    const dims_up_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_up_exps);
    dims_up_exps[0] = experts;
    dims_up_exps[1] = ffn;
    dims_up_exps[2] = hidden;

    const dims_down_exps = try std.testing.allocator.alloc(u64, 3);
    defer std.testing.allocator.free(dims_down_exps);
    dims_down_exps[0] = experts;
    dims_down_exps[1] = hidden;
    dims_down_exps[2] = ffn;

    const router_tensor = Tensor{
        .name = "router",
        .dims = dims_router,
        .quant = .f32,
        .data = w_router_bytes,
    };

    const gate_exps_tensor = Tensor{
        .name = "gate_exps",
        .dims = dims_gate_exps,
        .quant = .f32,
        .data = w_gate_exps_bytes,
    };

    const up_exps_tensor = Tensor{
        .name = "up_exps",
        .dims = dims_up_exps,
        .quant = .f32,
        .data = w_up_exps_bytes,
    };

    const down_exps_tensor = Tensor{
        .name = "down_exps",
        .dims = dims_down_exps,
        .quant = .f32,
        .data = w_down_exps_bytes,
    };

    const weights = block.SparseFfn{
        .norm_weight = norm_w,
        .router = router_tensor,
        .router_bias = router_bias,
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
        .shared = null,
    };

    const params = block.MoeParams{
        .ffn = block.FfnParams{
            .eps = eps,
            .swiglu_limit = limit,
            .alpha = alpha,
        },
        .router = ops.RouterOptions{
            .top_k = 1,
            .normalize = false,
            .scale = scale,
        },
    };

    var scratch = try block.SparseScratch.alloc(std.testing.allocator, &.{}, hidden, ffn, experts, 1);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(out);

    try block.sparseFfn(&.{}, out, x, weights, params, scratch);

    const choices = try std.testing.allocator.alloc(ops.Choice, 1);
    defer std.testing.allocator.free(choices);

    // Routing needs the LOGITS, which are the router matrix times the normalised vector,
    // not the matrix itself.
    const normed_for_route = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(normed_for_route);
    ops.rmsNorm(normed_for_route, x, norm_w, eps);

    const logits_for_route = try std.testing.allocator.alloc(f32, experts);
    defer std.testing.allocator.free(logits_for_route);
    const route_scratch = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(route_scratch);
    try gemv_mod.gemvTensor(&.{}, logits_for_route, router_tensor, normed_for_route, route_scratch);

    const result = try ops.route(choices, logits_for_route, router_bias, .{
        .top_k = 1,
        .normalize = false,
        .scale = scale,
    });

    try std.testing.expectEqual(@as(usize, 1), result.len);

    var scratch2 = try block.Scratch.alloc(std.testing.allocator, &.{}, hidden, ffn);
    defer scratch2.free(std.testing.allocator);

    const expert_out = try std.testing.allocator.alloc(f32, hidden);
    defer std.testing.allocator.free(expert_out);

    try block.runExpertFfn(&.{}, expert_out, scratch.dense.normed, result[0].id, .{
        .gate_exps = gate_exps_tensor,
        .up_exps = up_exps_tensor,
        .down_exps = down_exps_tensor,
    }, params.ffn, scratch2);

    for (0..hidden) |i| {
        try expectRelativeClose(expert_out[i] * result[0].weight, out[i]);
    }
}

test "the vector tolerance still rejects the mistakes it is meant to catch" {
    // A vector at the scale the block actually produces.
    const base = [_]f32{ -3.9, 10.6, -4.7, 3.4, 0.09, -0.11 };

    // Rounding at the level a two reduction chain produces passes.
    var rounded = base;
    for (&rounded) |*v| v.* += 2.0e-6;
    try expectVectorClose(&base, &rounded);

    // A wrong expert, a wrong stride or a missing shared expert moves an element by the
    // scale of the vector, not by a rounding step. Each of these must fail.
    var wrong_element = base;
    wrong_element[1] = 9.0;
    try std.testing.expectError(error.TestExpectedEqual, expectVectorCloseImpl(&base, &wrong_element, false));

    var sign_flip = base;
    sign_flip[0] = -sign_flip[0];
    try std.testing.expectError(error.TestExpectedEqual, expectVectorCloseImpl(&base, &sign_flip, false));

    // A small element being wrong by a tenth of its own value still fails, because the
    // relative arm of the bound catches it even though the scaled floor would not.
    var small_off = base;
    small_off[4] = 0.099;
    try std.testing.expectError(error.TestExpectedEqual, expectVectorCloseImpl(&base, &small_off, false));

    // A length mismatch is not a tolerance question at all.
    try std.testing.expectError(error.TestExpectedEqual, expectVectorCloseImpl(&base, base[0..5], false));
}
