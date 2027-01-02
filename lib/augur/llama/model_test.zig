const std = @import("std");
const Context = @import("../Context.zig").Context;
const Workers = @import("../Workers.zig").Workers;
const gguf_files = @import("../loader_test.zig");
const files = @import("../qwen/loader_test.zig");
const qwen_tokenizer = @import("../qwen/engine_test.zig");
const Config = @import("Config.zig").Config;
const engine_mod = @import("engine.zig");
const forward_test = @import("forward_test.zig");
const model = @import("model.zig");

const testing = std.testing;
const gpa = testing.allocator;
const Tiny = forward_test.Tiny;

const lama_json =
    \\{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":96,"max_position_embeddings":64,
    \\"num_attention_heads":4,"num_key_value_heads":2,"head_dim":40,"num_hidden_layers":2,"rms_norm_eps":1e-05,
    \\"vocab_size":53,"rope_theta":1000.0,"rope_scaling":{"rope_type":"llama3","factor":8.0,"low_freq_factor":1.0,
    \\"high_freq_factor":4.0,"original_max_position_embeddings":256},"tie_word_embeddings":false,"eos_token_id":258}
;

const qwen_json =
    \\{"architectures":["Qwen3ForCausalLM"],"hidden_size":48,"intermediate_size":80,"max_position_embeddings":64,
    \\"num_attention_heads":6,"num_key_value_heads":2,"head_dim":6,"num_hidden_layers":3,"rms_norm_eps":1e-06,
    \\"vocab_size":41,"rope_theta":10000.0,"tie_word_embeddings":true,"attention_bias":false,"eos_token_id":258}
;

fn qwenConfig() Config {
    var c = forward_test.qwen;
    c.qkv_bias = false;
    return c;
}

fn dims(a: std.mem.Allocator, list: []const u64) ![]u64 {
    return a.dupe(u64, list);
}

fn addMatrix(a: std.mem.Allocator, list: *std.ArrayList(files.Entry), comptime fmt: []const u8, args: anytype, rows: u64, cols: u64, bytes: []const u8) !void {
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, fmt, args), .dims = try dims(a, &.{ rows, cols }), .dtype = "F32", .bytes = bytes });
}

fn addVector(a: std.mem.Allocator, list: *std.ArrayList(files.Entry), comptime fmt: []const u8, args: anytype, values: []const f32) !void {
    try list.append(a, .{ .name = try std.fmt.allocPrint(a, fmt, args), .dims = try dims(a, &.{values.len}), .dtype = "F32", .bytes = std.mem.sliceAsBytes(values) });
}

/// Writes the weights of `tiny` with the names of Hugging Face and the files that `Model.open` needs.
fn writeDirectory(tmp: *const testing.TmpDir, a: std.mem.Allocator, tiny: *const Tiny, config_json: []const u8, without: ?[]const u8) !void {
    const c = tiny.config;
    const w = &tiny.weights;
    var list: std.ArrayList(files.Entry) = .empty;
    try addMatrix(a, &list, "model.embed_tokens.weight", .{}, c.vocab, c.hidden, w.embed.data);
    try addVector(a, &list, "model.norm.weight", .{}, w.output_norm);
    if (!c.tied) try addMatrix(a, &list, "lm_head.weight", .{}, c.vocab, c.hidden, w.head.data);
    const q = c.qWidth();
    const kv = c.kvWidth();
    for (w.layers, 0..) |l, i| {
        try addVector(a, &list, "model.layers.{d}.input_layernorm.weight", .{i}, l.attn_norm);
        try addVector(a, &list, "model.layers.{d}.post_attention_layernorm.weight", .{i}, l.ffn_norm);
        try addMatrix(a, &list, "model.layers.{d}.self_attn.q_proj.weight", .{i}, q, c.hidden, l.wq.data);
        try addMatrix(a, &list, "model.layers.{d}.self_attn.k_proj.weight", .{i}, kv, c.hidden, l.wk.data);
        try addMatrix(a, &list, "model.layers.{d}.self_attn.v_proj.weight", .{i}, kv, c.hidden, l.wv.data);
        try addMatrix(a, &list, "model.layers.{d}.self_attn.o_proj.weight", .{i}, c.hidden, q, l.wo.data);
        try addMatrix(a, &list, "model.layers.{d}.mlp.gate_proj.weight", .{i}, c.ffn, c.hidden, l.gate.data);
        try addMatrix(a, &list, "model.layers.{d}.mlp.up_proj.weight", .{i}, c.ffn, c.hidden, l.up.data);
        try addMatrix(a, &list, "model.layers.{d}.mlp.down_proj.weight", .{i}, c.hidden, c.ffn, l.down.data);
        if (l.q_norm) |v| try addVector(a, &list, "model.layers.{d}.self_attn.q_norm.weight", .{i}, v);
        if (l.k_norm) |v| try addVector(a, &list, "model.layers.{d}.self_attn.k_norm.weight", .{i}, v);
    }
    var kept: std.ArrayList(files.Entry) = .empty;
    for (list.items) |entry| {
        if (without) |name| if (std.mem.eql(u8, entry.name, name)) continue;
        try kept.append(a, entry);
    }
    try files.writeFile(tmp, kept.items);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "config.json", .data = config_json });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "tokenizer.json", .data = try qwen_tokenizer.tinyTokenizer(a) });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"metadata\":{},\"weight_map\":{\"a\":\"tiny.safetensors\"}}" });
}

/// llama.cpp stores the rows of a head with the pairs of rope next to each other.
fn permuted(a: std.mem.Allocator, rows: []const f32, heads: usize, head_dim: usize, cols: usize) ![]f32 {
    const out = try a.alloc(f32, rows.len);
    const half = head_dim / 2;
    for (0..heads) |h| for (0..half) |i| for (0..2) |j| {
        const from = (h * head_dim + j * half + i) * cols;
        const to = (h * head_dim + i * 2 + j) * cols;
        @memcpy(out[to..][0..cols], rows[from..][0..cols]);
    };
    return out;
}

const GgufOptions = struct {
    arch: []const u8,
    permute: bool,
    factors: ?[]const f32 = null,
    /// A tensor to leave out.
    without: ?[]const u8 = null,
};

fn writeGguf(tmp: *const testing.TmpDir, a: std.mem.Allocator, tiny: *const Tiny, options: GgufOptions) ![]u8 {
    const c = tiny.config;
    const w = &tiny.weights;
    var f = gguf_files.Writer{ .allocator = gpa, .skip = options.without };
    defer f.deinit();
    const arch = options.arch;
    var buffer: [96]u8 = undefined;
    try f.metaStr("general.architecture", arch);
    inline for (.{
        .{ "block_count", 0 },
        .{ "embedding_length", 1 },
        .{ "feed_forward_length", 2 },
        .{ "attention.head_count", 3 },
        .{ "attention.head_count_kv", 4 },
        .{ "attention.key_length", 5 },
        .{ "context_length", 6 },
    }) |item| {
        const value: u32 = switch (item[1]) {
            0 => c.layers,
            1 => c.hidden,
            2 => c.ffn,
            3 => c.heads,
            4 => c.kv_heads,
            5 => c.head_dim,
            else => c.context,
        };
        try f.metaU32(try std.fmt.bufPrint(&buffer, "{s}.{s}", .{ arch, item[0] }), value);
    }
    try f.metaF32(try std.fmt.bufPrint(&buffer, "{s}.attention.layer_norm_rms_epsilon", .{arch}), c.norm_eps);
    try f.metaF32(try std.fmt.bufPrint(&buffer, "{s}.rope.freq_base", .{arch}), c.rope.theta);
    var names: std.ArrayList([]const u8) = .empty;
    for (0..c.vocab) |i| try names.append(a, try std.fmt.allocPrint(a, "t{d}", .{i}));
    try f.metaStrArray("tokenizer.ggml.tokens", names.items);
    try f.metaU32("tokenizer.ggml.eos_token_id", 5);

    const hidden: u64 = c.hidden;
    try f.floats("token_embd.weight", &.{ hidden, c.vocab }, forward_test.floats(w.embed));
    try f.floats("output_norm.weight", &.{hidden}, w.output_norm);
    if (!c.tied) try f.floats("output.weight", &.{ hidden, c.vocab }, forward_test.floats(w.head));
    if (options.factors) |v| try f.floats("rope_freqs.weight", &.{v.len}, v);
    const q: u64 = c.qWidth();
    const kv: u64 = c.kvWidth();
    for (w.layers, 0..) |l, i| {
        const wq = if (options.permute) try permuted(a, forward_test.floats(l.wq), c.heads, c.head_dim, c.hidden) else forward_test.floats(l.wq);
        const wk = if (options.permute) try permuted(a, forward_test.floats(l.wk), c.kv_heads, c.head_dim, c.hidden) else forward_test.floats(l.wk);
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_norm.weight", .{i}), &.{hidden}, l.attn_norm);
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.ffn_norm.weight", .{i}), &.{hidden}, l.ffn_norm);
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_q.weight", .{i}), &.{ hidden, q }, wq);
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_k.weight", .{i}), &.{ hidden, kv }, wk);
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_v.weight", .{i}), &.{ hidden, kv }, forward_test.floats(l.wv));
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_output.weight", .{i}), &.{ q, hidden }, forward_test.floats(l.wo));
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.ffn_gate.weight", .{i}), &.{ hidden, c.ffn }, forward_test.floats(l.gate));
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.ffn_up.weight", .{i}), &.{ hidden, c.ffn }, forward_test.floats(l.up));
        try f.floats(try std.fmt.allocPrint(a, "blk.{d}.ffn_down.weight", .{i}), &.{ c.ffn, hidden }, forward_test.floats(l.down));
        if (l.bq) |v| try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_q.bias", .{i}), &.{q}, v);
        if (l.bk) |v| try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_k.bias", .{i}), &.{kv}, v);
        if (l.bv) |v| try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_v.bias", .{i}), &.{kv}, v);
        if (l.q_norm) |v| try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_q_norm.weight", .{i}), &.{c.head_dim}, v);
        if (l.k_norm) |v| try f.floats(try std.fmt.allocPrint(a, "blk.{d}.attn_k_norm.weight", .{i}), &.{c.head_dim}, v);
    }
    const bytes = try f.finish();
    defer gpa.free(bytes);
    try gguf_files.writeShard(tmp, "tiny.gguf", bytes);
    return gguf_files.tmpPath(tmp, "tiny.gguf");
}

fn expectSameScores(tiny: *const Tiny, opened: *model.Model) !void {
    const exec: Context = .{};
    var direct: engine_mod.Engine = .{ .exec = &exec, .config = &tiny.config, .weights = &tiny.weights, .format = .f32, .rows = 4 };
    const d = direct.interface();
    const e = opened.engine();
    const s1 = try d.create(gpa, 16);
    defer d.destroy(gpa, s1);
    const s2 = try e.create(gpa, 16);
    defer e.destroy(gpa, s2);
    try d.prefill(s1, forward_test.sequence[0..8]);
    try e.prefill(s2, forward_test.sequence[0..8]);
    try testing.expectEqual(d.logits(s1).len, e.logits(s2).len);
    for (d.logits(s1), e.logits(s2)) |want, got| try testing.expect(@abs(want - got) <= 1e-5 * @max(1.0, @abs(want)));
    try e.step(s2, 9);
    try d.step(s1, 9);
    for (d.logits(s1), e.logits(s2)) |want, got| try testing.expect(@abs(want - got) <= 1e-5 * @max(1.0, @abs(want)));
}

fn openWith(tmp: *const testing.TmpDir, workers: *Workers, path: []const u8, report: *model.Report) !*model.Model {
    _ = tmp;
    return model.Model.open(gpa, testing.io, path, workers, .{ .tokenizer = false, .rows = 4 }, report);
}

test "a safetensors directory of Llama names gives the scores of its weights" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const cases = [_]struct { config: Config, json: []const u8 }{
        .{ .config = forward_test.lama, .json = lama_json },
        .{ .config = qwenConfig(), .json = qwen_json },
    };
    for (cases) |case| {
        const tiny = try Tiny.init(gpa, case.config, 21);
        defer tiny.deinit(gpa);
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try writeDirectory(&tmp, a, tiny, case.json, null);
        const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        try testing.expect(model.matches(gpa, testing.io, path));

        var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
        defer workers.deinit() catch {};
        var report: model.Report = .{};
        const opened = try model.Model.open(gpa, testing.io, path, &workers, .{ .rows = 4 }, &report);
        defer opened.close();
        try testing.expectEqual(case.config.tied, opened.config.tied);
        try testing.expectEqual(case.config.qk_norm, opened.config.qk_norm);
        try testing.expectEqual(case.config.head_dim, opened.config.head_dim);
        try expectSameScores(tiny, opened);
        // The stop id of the config reaches the text.
        const text = opened.text().?;
        try testing.expect(text.isStop(258));
        try testing.expect(!text.isStop(257));
    }
}

test "a tensor that is missing is named" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const tiny = try Tiny.init(gpa, forward_test.lama, 21);
    defer tiny.deinit(gpa);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeDirectory(&tmp, a, tiny, lama_json, "lm_head.weight");
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    try testing.expectError(error.MissingTensor, openWith(&tmp, &workers, path, &report));
    try testing.expectEqualStrings("lm_head.weight", report.fault.field());
}

test "a GGUF file with the rows that llama.cpp permutes gives the scores of its weights" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var config = forward_test.lama;
    config.rope.scaling = .none;
    config.rope.pairing = .interleaved;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // The tiny weights are in the order of Hugging Face, so the scores come from a model with the
    // half pairing, and the file holds the permuted rows.
    var half = config;
    half.rope.pairing = .half;
    const reference = try Tiny.init(gpa, half, 33);
    defer reference.deinit(gpa);
    const path = try writeGguf(&tmp, a, reference, .{ .arch = "llama", .permute = true });
    defer gpa.free(path);
    try testing.expect(model.matches(gpa, testing.io, path));

    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try openWith(&tmp, &workers, path, &report);
    defer opened.close();
    try testing.expectEqual(@import("Config.zig").Pairing.interleaved, opened.config.rope.pairing);
    try expectSameScores(reference, opened);
}

test "a GGUF file of the qwen3 layout with tied embeddings, biases and norms" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const tiny = try Tiny.init(gpa, forward_test.qwen, 44);
    defer tiny.deinit(gpa);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeGguf(&tmp, a, tiny, .{ .arch = "qwen3", .permute = false });
    defer gpa.free(path);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try openWith(&tmp, &workers, path, &report);
    defer opened.close();
    try testing.expect(opened.config.tied and opened.config.qk_norm and opened.config.qkv_bias);
    try testing.expectEqual(@import("Config.zig").Pairing.half, opened.config.rope.pairing);
    try expectSameScores(tiny, opened);
    try testing.expectEqualSlices(u32, &.{5}, opened.config.stopIds());
}

test "the divisors of a GGUF file give the scores of the same divisors in memory" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    var config = forward_test.lama;
    config.rope.scaling = .factors;
    config.rope.pairing = .half;
    const tiny = try Tiny.init(gpa, config, 55);
    defer tiny.deinit(gpa);
    const factors = try a.alloc(f32, config.head_dim / 2);
    for (factors, 0..) |*v, i| v.* = 1.0 + 0.5 * @as(f32, @floatFromInt(i));
    tiny.weights.rope_factors = factors;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // This file is not permuted, and the pairing of the reference is the half one, so the
    // model is the qwen3 layout with divisors.
    const path = try writeGguf(&tmp, a, tiny, .{ .arch = "qwen3", .permute = false, .factors = factors });
    defer gpa.free(path);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch {};
    var report: model.Report = .{};
    const opened = try openWith(&tmp, &workers, path, &report);
    defer opened.close();
    try testing.expect(opened.config.rope.scaling == .factors);
    try expectSameScores(tiny, opened);
}

test "a GGUF file of an unknown layout is refused" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const tiny = try Tiny.init(gpa, forward_test.qwen, 44);
    defer tiny.deinit(gpa);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try writeGguf(&tmp, a, tiny, .{ .arch = "gemma2", .permute = false });
    defer gpa.free(path);
    try testing.expect(!model.matches(gpa, testing.io, path));
}
