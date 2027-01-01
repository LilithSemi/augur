const std = @import("std");
const attention = @import("attention.zig");
const ops = @import("ops.zig");

const fixture_text = @embedFile("testdata/attn_ref.json");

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

fn expectRelativeClose(expected: f32, actual: f32) !void {
    const diff = @abs(expected - actual);
    const threshold = @max(1e-6, 1e-5 * @abs(expected));
    if (diff <= threshold) return;
    std.debug.print("expected {d} got {d}, diff {d} exceeds threshold {d}\n", .{ expected, actual, diff, threshold });
    return error.TestExpectedEqual;
}

test "decode on mha case matches out" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("mha").?.object;

    const n_heads: u32 = @intCast(obj.get("n_heads").?.integer);
    const n_kv_heads: u32 = @intCast(obj.get("n_kv_heads").?.integer);
    const head_dim: u32 = @intCast(obj.get("head_dim").?.integer);
    const seq_len: usize = @intCast(obj.get("seq").?.integer);

    const q = try parseJsonArray(f32, obj, "q", std.testing.allocator);
    defer std.testing.allocator.free(q);

    const k = try parseJsonArray(f32, obj, "k", std.testing.allocator);
    defer std.testing.allocator.free(k);

    const v = try parseJsonArray(f32, obj, "v", std.testing.allocator);
    defer std.testing.allocator.free(v);

    const expected_out = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected_out);

    const scale_f32 = try parseF32(obj.get("scale").?.string);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = scale_f32,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    try attention.decode(out, q, k, v, seq_len, params, scratch);

    try expectVectorClose(expected_out, out);
}

test "decode on gqa case matches out" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("gqa").?.object;

    const n_heads: u32 = @intCast(obj.get("n_heads").?.integer);
    const n_kv_heads: u32 = @intCast(obj.get("n_kv_heads").?.integer);
    const head_dim: u32 = @intCast(obj.get("head_dim").?.integer);
    const seq_len: usize = @intCast(obj.get("seq").?.integer);

    const q = try parseJsonArray(f32, obj, "q", std.testing.allocator);
    defer std.testing.allocator.free(q);

    const k = try parseJsonArray(f32, obj, "k", std.testing.allocator);
    defer std.testing.allocator.free(k);

    const v = try parseJsonArray(f32, obj, "v", std.testing.allocator);
    defer std.testing.allocator.free(v);

    const expected_out = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected_out);

    const scale_f32 = try parseF32(obj.get("scale").?.string);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = scale_f32,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    try attention.decode(out, q, k, v, seq_len, params, scratch);

    try expectVectorClose(expected_out, out);
}

test "decode on seq1 case matches out" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("seq1").?.object;

    const n_heads: u32 = @intCast(obj.get("n_heads").?.integer);
    const n_kv_heads: u32 = @intCast(obj.get("n_kv_heads").?.integer);
    const head_dim: u32 = @intCast(obj.get("head_dim").?.integer);
    const seq_len: usize = @intCast(obj.get("seq").?.integer);

    const q = try parseJsonArray(f32, obj, "q", std.testing.allocator);
    defer std.testing.allocator.free(q);

    const k = try parseJsonArray(f32, obj, "k", std.testing.allocator);
    defer std.testing.allocator.free(k);

    const v = try parseJsonArray(f32, obj, "v", std.testing.allocator);
    defer std.testing.allocator.free(v);

    const expected_out = try parseJsonArray(f32, obj, "out", std.testing.allocator);
    defer std.testing.allocator.free(expected_out);

    const scale_f32 = try parseF32(obj.get("scale").?.string);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = scale_f32,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    try attention.decode(out, q, k, v, seq_len, params, scratch);

    try expectVectorClose(expected_out, out);
}

test "attention weights match probs for mha case" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("mha").?.object;

    const n_heads: u32 = @intCast(obj.get("n_heads").?.integer);
    const n_kv_heads: u32 = @intCast(obj.get("n_kv_heads").?.integer);
    const head_dim: u32 = @intCast(obj.get("head_dim").?.integer);
    const seq_len: usize = @intCast(obj.get("seq").?.integer);

    const q = try parseJsonArray(f32, obj, "q", std.testing.allocator);
    defer std.testing.allocator.free(q);

    const k = try parseJsonArray(f32, obj, "k", std.testing.allocator);
    defer std.testing.allocator.free(k);

    const v = try parseJsonArray(f32, obj, "v", std.testing.allocator);
    defer std.testing.allocator.free(v);

    const expected_probs = try parseJsonArray(f32, obj, "probs", std.testing.allocator);
    defer std.testing.allocator.free(expected_probs);

    const scale_f32 = try parseF32(obj.get("scale").?.string);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = scale_f32,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    const all_probs = try std.testing.allocator.alloc(f32, n_heads * seq_len);
    defer std.testing.allocator.free(all_probs);

    try attention.decodeWithScores(out, all_probs, q, k, v, seq_len, params, scratch);

    for (0..n_heads * seq_len) |i| {
        try expectRelativeClose(expected_probs[i], all_probs[i]);
    }
}

test "with one cached position weights are exactly 1.0 and output equals v" {
    const head_dim: u32 = 8;
    const n_heads: u32 = 4;
    const n_kv_heads: u32 = 4;
    const seq_len: usize = 1;

    var q_arr: [n_heads * head_dim]f32 = undefined;
    for (0..q_arr.len) |i| {
        q_arr[i] = @floatFromInt(i % 3);
    }

    var k_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..k_arr.len) |i| {
        k_arr[i] = @floatFromInt((i * 7) % 5);
    }

    var v_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..v_arr.len) |i| {
        v_arr[i] = @floatFromInt((i * 11) % 7);
    }

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    const all_scores = try std.testing.allocator.alloc(f32, n_heads * seq_len);
    defer std.testing.allocator.free(all_scores);

    try attention.decodeWithScores(out, all_scores, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);

    for (0..n_heads) |h| {
        try expectRelativeClose(1.0, all_scores[h * seq_len + 0]);
    }

    try expectVectorClose(&v_arr, out);
}

test "grouping maps query heads to kv heads correctly" {
    const head_dim: u32 = 4;
    const n_heads: u32 = 4;
    const n_kv_heads: u32 = 2;
    const seq_len: usize = 1;

    var q_arr: [n_heads * head_dim]f32 = undefined;
    for (0..q_arr.len) |i| {
        q_arr[i] = 1.0;
    }

    var k_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    @memset(&k_arr, 1.0);

    var v_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..seq_len * n_kv_heads * head_dim) |i| {
        const kv_head = (i / head_dim) % n_kv_heads;
        if (kv_head == 0) {
            v_arr[i] = 10.0;
        } else {
            v_arr[i] = 20.0;
        }
    }

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    try attention.decode(out, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);

    for (0..2) |h| {
        for (0..head_dim) |d| {
            const val = out[h * head_dim + d];
            try expectRelativeClose(10.0, val);
        }
    }

    for (2..4) |h| {
        for (0..head_dim) |d| {
            const val = out[h * head_dim + d];
            try expectRelativeClose(20.0, val);
        }
    }
}

test "n_heads not multiple of n_kv_heads gives error.Malformed" {
    const head_dim: u32 = 4;
    const n_heads: u32 = 5;
    const n_kv_heads: u32 = 2;
    const seq_len: usize = 2;

    var q_arr: [20]f32 = undefined;
    var k_arr: [16]f32 = undefined;
    var v_arr: [16]f32 = undefined;

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, 20);
    defer std.testing.allocator.free(out);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    const result = attention.decode(out, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);
    try std.testing.expectError(error.Malformed, result);
}

test "zero n_heads or n_kv_heads gives error.Malformed" {
    const head_dim: u32 = 4;
    const seq_len: usize = 2;

    var q_arr: [20]f32 = undefined;
    var k_arr: [16]f32 = undefined;
    var v_arr: [16]f32 = undefined;

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, 20);
    defer std.testing.allocator.free(out);

    var params = attention.Params{
        .n_heads = 0,
        .n_kv_heads = 2,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    var result = attention.decode(out, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);
    try std.testing.expectError(error.Malformed, result);

    params = attention.Params{
        .n_heads = 4,
        .n_kv_heads = 0,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    result = attention.decode(out, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);
    try std.testing.expectError(error.Malformed, result);
}

test "seq_len larger than scratch gives error.Malformed" {
    const head_dim: u32 = 4;
    const n_heads: u32 = 4;
    const n_kv_heads: u32 = 2;
    const seq_len: usize = 10;
    const scratch_seq: usize = 5;

    var q_arr: [16]f32 = undefined;
    var k_arr: [80]f32 = undefined;
    var v_arr: [80]f32 = undefined;

    var scratch = try attention.Scratch.alloc(std.testing.allocator, scratch_seq);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, 16);
    defer std.testing.allocator.free(out);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    const result = attention.decode(out, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);
    try std.testing.expectError(error.Malformed, result);
}

test "attention weights sum to one for every head on mha case" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    const obj = root.get("mha").?.object;

    const n_heads: u32 = @intCast(obj.get("n_heads").?.integer);
    const n_kv_heads: u32 = @intCast(obj.get("n_kv_heads").?.integer);
    const head_dim: u32 = @intCast(obj.get("head_dim").?.integer);
    const seq_len: usize = @intCast(obj.get("seq").?.integer);

    const q = try parseJsonArray(f32, obj, "q", std.testing.allocator);
    defer std.testing.allocator.free(q);

    const k = try parseJsonArray(f32, obj, "k", std.testing.allocator);
    defer std.testing.allocator.free(k);

    const v = try parseJsonArray(f32, obj, "v", std.testing.allocator);
    defer std.testing.allocator.free(v);

    const scale_f32 = try parseF32(obj.get("scale").?.string);

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = scale_f32,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    const all_scores = try std.testing.allocator.alloc(f32, n_heads * seq_len);
    defer std.testing.allocator.free(all_scores);

    try attention.decodeWithScores(out, all_scores, q, k, v, seq_len, params, scratch);

    for (0..n_heads) |h| {
        var sum: f32 = 0.0;
        for (0..seq_len) |s| {
            sum += all_scores[h * seq_len + s];
        }
        try expectRelativeClose(1.0, sum);
    }
}

test "all identical keys give uniform weights" {
    const head_dim: u32 = 4;
    const n_heads: u32 = 2;
    const n_kv_heads: u32 = 2;
    const seq_len: usize = 4;

    var q_arr: [8]f32 = undefined;
    for (0..q_arr.len) |i| {
        q_arr[i] = 1.0;
    }

    var k_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..k_arr.len) |i| {
        k_arr[i] = 1.0;
    }

    var v_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..v_arr.len) |i| {
        v_arr[i] = @floatFromInt(i);
    }

    const params = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 1.0,
    };

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out);

    const all_scores = try std.testing.allocator.alloc(f32, n_heads * seq_len);
    defer std.testing.allocator.free(all_scores);

    try attention.decodeWithScores(out, all_scores, &q_arr, &k_arr, &v_arr, seq_len, params, scratch);

    const expected_weight = 1.0 / @as(f32, @floatFromInt(seq_len));
    for (0..n_heads) |h| {
        for (0..seq_len) |s| {
            try expectRelativeClose(expected_weight, all_scores[h * seq_len + s]);
        }
    }
}

test "scaling affects attention weights" {
    const head_dim: u32 = 4;
    const n_heads: u32 = 2;
    const n_kv_heads: u32 = 2;
    const seq_len: usize = 3;

    var q_arr: [8]f32 = undefined;
    for (0..q_arr.len) |i| {
        q_arr[i] = 1.0;
    }

    var k_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..seq_len) |s| {
        k_arr[s * head_dim + 0] = @floatFromInt(s);
        k_arr[s * head_dim + 1] = 1.0;
        k_arr[s * head_dim + 2] = 0.0;
        k_arr[s * head_dim + 3] = 0.0;
        k_arr[(seq_len + s) * head_dim + 0] = @floatFromInt(s);
        k_arr[(seq_len + s) * head_dim + 1] = 1.0;
        k_arr[(seq_len + s) * head_dim + 2] = 0.0;
        k_arr[(seq_len + s) * head_dim + 3] = 0.0;
    }

    var v_arr: [seq_len * n_kv_heads * head_dim]f32 = undefined;
    for (0..v_arr.len) |i| {
        v_arr[i] = 1.0;
    }

    var scratch = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch.free(std.testing.allocator);

    const out_zero = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out_zero);

    const params_zero = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 0.0,
    };

    try attention.decode(out_zero, &q_arr, &k_arr, &v_arr, seq_len, params_zero, scratch);

    var scratch2 = try attention.Scratch.alloc(std.testing.allocator, seq_len);
    defer scratch2.free(std.testing.allocator);

    const out_nonzero = try std.testing.allocator.alloc(f32, n_heads * head_dim);
    defer std.testing.allocator.free(out_nonzero);

    const params_nonzero = attention.Params{
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .scale = 2.0,
    };

    try attention.decode(out_nonzero, &q_arr, &k_arr, &v_arr, seq_len, params_nonzero, scratch2);

    var found_difference = false;
    for (0..n_heads * head_dim) |i| {
        if (out_zero[i] != out_nonzero[i]) {
            found_difference = true;
            break;
        }
    }
    try std.testing.expect(found_difference);
}

test "Scratch.alloc and free round trip with correct length" {
    const allocator = std.testing.allocator;
    const max_seq: usize = 256;

    var scratch = try attention.Scratch.alloc(allocator, max_seq);

    try std.testing.expectEqual(max_seq, scratch.scores.len);

    scratch.free(allocator);
}

test "a head dimension beyond any fixed buffer still works" {
    // DeepSeek-V4 declares a head_dim of 512, so an accumulator sized to a fixed 256 would
    // write past its end. The output buffer is the accumulator, so there is no such limit.
    const a = std.testing.allocator;
    const nh = 2;
    const hd = 512;
    const seq = 3;

    const q = try a.alloc(f32, nh * hd);
    defer a.free(q);
    const k = try a.alloc(f32, seq * nh * hd);
    defer a.free(k);
    const v = try a.alloc(f32, seq * nh * hd);
    defer a.free(v);
    const out = try a.alloc(f32, nh * hd);
    defer a.free(out);

    @memset(q, 0);
    @memset(k, 0);
    // Only the first cached position carries a value, and with equal keys the weights are
    // uniform, so each output element is the mean over the sequence.
    for (v, 0..) |*slot, i| slot.* = if (i < nh * hd) 3.0 else 0.0;

    var scratch = try attention.Scratch.alloc(a, seq);
    defer scratch.free(a);

    try attention.decode(out, q, k, v, seq, .{
        .n_heads = nh,
        .n_kv_heads = nh,
        .head_dim = hd,
        .scale = 1.0,
    }, scratch);

    // Head 0 reads v position 0 of kv head 0, which is the 3.0 run.
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[hd - 1], 1e-6);
    for (out) |value| try std.testing.expect(std.math.isFinite(value));
}
