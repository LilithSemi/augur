const std = @import("std");
const Model = @import("Model.zig");
const ops = @import("ops.zig");
const attention = @import("attention.zig");

const fixture_text = @embedFile("testdata/model_ref.json");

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

test "generate reproduces the reference token sequence" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    const prompt = try parseJsonArray(u32, root, "prompt", std.testing.allocator);
    defer std.testing.allocator.free(prompt);

    const expected_generated = try parseJsonArray(u32, root, "generated", std.testing.allocator);
    defer std.testing.allocator.free(expected_generated);

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    const output = try std.testing.allocator.alloc(u32, expected_generated.len);
    defer std.testing.allocator.free(output);

    const generated = try Model.generate(output, &state, prompt, shape, weights);

    try std.testing.expectEqualSlices(u32, expected_generated, generated);
}

test "logits match at each step" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    const prompt = try parseJsonArray(u32, root, "prompt", std.testing.allocator);
    defer std.testing.allocator.free(prompt);

    const steps_arr = root.get("steps").?.array;

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    for (prompt, 0..) |token, i| {
        try Model.forward(&state, token, shape, weights);

        const step_obj = steps_arr.items[i].object;
        const expected_logits = try parseJsonArray(f32, step_obj, "logits", std.testing.allocator);
        defer std.testing.allocator.free(expected_logits);

        try expectVectorClose(expected_logits, state.logits);
    }

    for (steps_arr.items[prompt.len..]) |step_val| {
        const step_obj = step_val.object;
        const expected_logits = try parseJsonArray(f32, step_obj, "logits", std.testing.allocator);
        defer std.testing.allocator.free(expected_logits);

        // The token this step feeds is the previous step's greedy choice, so it has to be
        // taken BEFORE the forward that overwrites the logits, and the comparison has to come
        // after. Comparing first would check the previous step's output against this step's
        // expectation and be wrong by exactly one step.
        const argmax_idx = ops.argmax(state.logits);
        try std.testing.expectEqual(
            @as(i64, step_obj.get("fed").?.integer),
            @as(i64, @intCast(argmax_idx)),
        );

        try Model.forward(&state, @intCast(argmax_idx), shape, weights);
        try expectVectorClose(expected_logits, state.logits);
    }
}

test "first step logits match with one token" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    try Model.forward(&state, 3, shape, weights);

    const steps_arr = root.get("steps").?.array;
    const step_obj = steps_arr.items[0].object;
    const expected_logits = try parseJsonArray(f32, step_obj, "logits", std.testing.allocator);
    defer std.testing.allocator.free(expected_logits);

    try expectVectorClose(expected_logits, state.logits);
}

test "cache grows one position per step on every layer" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    const prompt = try parseJsonArray(u32, root, "prompt", std.testing.allocator);
    defer std.testing.allocator.free(prompt);

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    for (prompt, 0..) |token, i| {
        try Model.forward(&state, token, shape, weights);

        for (state.caches) |cache| {
            try std.testing.expectEqual(i + 1, cache.len);
        }
    }
}

test "reset clears state and allows re-running the trace" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    const prompt = try parseJsonArray(u32, root, "prompt", std.testing.allocator);
    defer std.testing.allocator.free(prompt);

    const expected_generated = try parseJsonArray(u32, root, "generated", std.testing.allocator);
    defer std.testing.allocator.free(expected_generated);

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    const output1 = try std.testing.allocator.alloc(u32, expected_generated.len);
    defer std.testing.allocator.free(output1);
    const output2 = try std.testing.allocator.alloc(u32, expected_generated.len);
    defer std.testing.allocator.free(output2);

    const gen1 = try Model.generate(output1, &state, prompt, shape, weights);

    state.reset();

    const gen2 = try Model.generate(output2, &state, prompt, shape, weights);

    try std.testing.expectEqualSlices(u32, gen1, gen2);
}

test "token at or above vocab gives error.Malformed" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    try std.testing.expectError(Model.Error.Malformed, Model.forward(&state, shape.vocab, shape, weights));
    try std.testing.expectError(Model.Error.Malformed, Model.forward(&state, shape.vocab + 1, shape, weights));
}

test "generate returns error.Full when output longer than cache allows" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    const prompt = try parseJsonArray(u32, root, "prompt", std.testing.allocator);
    defer std.testing.allocator.free(prompt);

    var state = try Model.State.alloc(std.testing.allocator, shape, 5);
    defer state.free(std.testing.allocator);

    const output = try std.testing.allocator.alloc(u32, 10);
    defer std.testing.allocator.free(output);

    try std.testing.expectError(Model.Error.Full, Model.generate(output, &state, prompt, shape, weights));
}

test "residual is added not assigned" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        const wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator);
        const wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator);
        const wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator);
        const wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator);
        const gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator);
        const up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator);
        const down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator);

        @memset(wo, 0.0);
        @memset(down, 0.0);

        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = wq,
            .wk = wk,
            .wv = wv,
            .wo = wo,
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = gate,
            .up = up,
            .down = down,
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    try Model.forward(&state, 3, shape, weights);

    const expected_logits = try std.testing.allocator.alloc(f32, shape.vocab);
    defer std.testing.allocator.free(expected_logits);

    @memcpy(expected_logits, state.logits);

    state.reset();

    try Model.forward(&state, 3, shape, weights);

    try expectVectorClose(expected_logits, state.logits);
}

test "State.alloc and free round trip with correct buffer sizes" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    var state = try Model.State.alloc(std.testing.allocator, shape, 128);

    try std.testing.expectEqual(shape.hidden, state.x.len);
    try std.testing.expectEqual(shape.hidden, state.normed.len);
    try std.testing.expectEqual(shape.n_heads * shape.head_dim, state.q.len);
    try std.testing.expectEqual(shape.n_heads * shape.head_dim, state.attn_out.len);
    try std.testing.expectEqual(shape.hidden, state.proj.len);
    try std.testing.expectEqual(shape.ffn, state.gate.len);
    try std.testing.expectEqual(shape.ffn, state.up.len);
    try std.testing.expectEqual(shape.ffn, state.act.len);
    try std.testing.expectEqual(shape.vocab, state.logits.len);
    try std.testing.expectEqual(shape.layers, state.caches.len);

    for (state.caches) |cache| {
        try std.testing.expectEqual(128, cache.max_seq);
        try std.testing.expectEqual(shape.n_kv_heads, cache.n_kv_heads);
        try std.testing.expectEqual(shape.head_dim, cache.head_dim);
    }

    state.free(std.testing.allocator);
}

test "generate with empty prompt still produces output" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    const output = try std.testing.allocator.alloc(u32, 3);
    defer std.testing.allocator.free(output);

    const generated = try Model.generate(output, &state, &.{}, shape, weights);

    try std.testing.expectEqual(3, generated.len);
}

test "grouped attention uses correct cache stride (n_kv_heads not n_heads)" {
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, fixture_text, .{});
    defer parsed.deinit();

    const root = parsed.value.object;

    const shape = Model.Shape{
        .vocab = @intCast(root.get("vocab").?.integer),
        .hidden = @intCast(root.get("hidden").?.integer),
        .ffn = @intCast(root.get("ffn").?.integer),
        .layers = @intCast(root.get("layers").?.integer),
        .n_heads = @intCast(root.get("n_heads").?.integer),
        .n_kv_heads = @intCast(root.get("n_kv_heads").?.integer),
        .head_dim = @intCast(root.get("head_dim").?.integer),
        .eps = try parseF32(root.get("eps").?.string),
        .scale = try parseF32(root.get("scale").?.string),
    };

    const embed = try parseJsonArray(f32, root, "embed", std.testing.allocator);
    defer std.testing.allocator.free(embed);
    const final_norm = try parseJsonArray(f32, root, "final_norm", std.testing.allocator);
    defer std.testing.allocator.free(final_norm);
    const lm_head = try parseJsonArray(f32, root, "lm_head", std.testing.allocator);
    defer std.testing.allocator.free(lm_head);

    const layer_weights_arr = root.get("layer_weights").?.array;
    const layers = try std.testing.allocator.alloc(Model.Layer, layer_weights_arr.items.len);
    defer std.testing.allocator.free(layers);

    for (layer_weights_arr.items, 0..) |layer_val, li| {
        const layer_obj = layer_val.object;
        layers[li] = .{
            .attn_norm = try parseJsonArray(f32, layer_obj, "attn_norm", std.testing.allocator),
            .wq = try parseJsonArray(f32, layer_obj, "wq", std.testing.allocator),
            .wk = try parseJsonArray(f32, layer_obj, "wk", std.testing.allocator),
            .wv = try parseJsonArray(f32, layer_obj, "wv", std.testing.allocator),
            .wo = try parseJsonArray(f32, layer_obj, "wo", std.testing.allocator),
            .ffn_norm = try parseJsonArray(f32, layer_obj, "ffn_norm", std.testing.allocator),
            .gate = try parseJsonArray(f32, layer_obj, "gate", std.testing.allocator),
            .up = try parseJsonArray(f32, layer_obj, "up", std.testing.allocator),
            .down = try parseJsonArray(f32, layer_obj, "down", std.testing.allocator),
        };
    }
    defer {
        for (layers) |layer| {
            std.testing.allocator.free(layer.attn_norm);
            std.testing.allocator.free(layer.wq);
            std.testing.allocator.free(layer.wk);
            std.testing.allocator.free(layer.wv);
            std.testing.allocator.free(layer.wo);
            std.testing.allocator.free(layer.ffn_norm);
            std.testing.allocator.free(layer.gate);
            std.testing.allocator.free(layer.up);
            std.testing.allocator.free(layer.down);
        }
    }

    const weights = Model.Weights{
        .embed = embed,
        .layers = layers,
        .final_norm = final_norm,
        .lm_head = lm_head,
    };

    var state = try Model.State.alloc(std.testing.allocator, shape, 256);
    defer state.free(std.testing.allocator);

    try Model.forward(&state, 3, shape, weights);

    const expected_stride = shape.n_kv_heads * shape.head_dim;
    for (state.caches) |cache| {
        try std.testing.expectEqual(expected_stride, cache.stride());
    }
}
