//! The tensors of a model, found by name in a `Store`. Matrices stay in the mapped file. The
//! norms, the biases and the rope divisors are small, and they are copied to f32 once.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Config = @import("Config.zig").Config;
const Diagnostic = @import("Config.zig").Diagnostic;

const Store = augur_weights.Store;
const Tensor = augur_weights.Tensor;
const quant = augur_weights.quant;

pub const Error = augur_weights.Error || error{ MissingTensor, WrongShape, OutOfMemory };

pub const Layer = struct {
    attn_norm: []const f32,
    ffn_norm: []const f32,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    bq: ?[]const f32,
    bk: ?[]const f32,
    bv: ?[]const f32,
    bo: ?[]const f32,
    q_norm: ?[]const f32,
    k_norm: ?[]const f32,
};

pub const Weights = struct {
    arena: std.heap.ArenaAllocator,
    embed: Tensor,
    output_norm: []const f32,
    /// The matrix of the head. With tied embeddings this is `embed`.
    head: Tensor,
    layers: []Layer,
    /// One divisor for each rotated pair, when the file carries them.
    rope_factors: ?[]const f32,

    pub fn deinit(self: *Weights) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// `fault` names the tensor behind `MissingTensor` and `WrongShape`.
    pub fn load(gpa: std.mem.Allocator, store: *const Store, config: *const Config, fault: *Diagnostic) Error!Weights {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const a = arena.allocator();
        var reader: Reader = .{ .store = store, .config = config, .fault = fault, .arena = a };

        const hidden: u64 = config.hidden;
        const names = Names.of(config.source);
        const embed = try reader.matrix(names.embed, config.vocab, hidden);
        const output_norm = try reader.vector(names.output_norm, hidden);
        const head = if (config.tied) embed else try reader.matrix(names.head, config.vocab, hidden);

        const layers = try a.alloc(Layer, config.layers);
        for (layers, 0..) |*layer, i| {
            var buffer: [96]u8 = undefined;
            const q: u64 = config.qWidth();
            const kv: u64 = config.kvWidth();
            layer.* = .{
                .attn_norm = try reader.vector(names.layer(&buffer, i, names.attn_norm), hidden),
                .ffn_norm = try reader.vector(names.layer(&buffer, i, names.ffn_norm), hidden),
                .wq = try reader.matrix(names.layer(&buffer, i, names.wq), q, hidden),
                .wk = try reader.matrix(names.layer(&buffer, i, names.wk), kv, hidden),
                .wv = try reader.matrix(names.layer(&buffer, i, names.wv), kv, hidden),
                .wo = try reader.matrix(names.layer(&buffer, i, names.wo), hidden, q),
                .gate = try reader.matrix(names.layer(&buffer, i, names.gate), config.ffn, hidden),
                .up = try reader.matrix(names.layer(&buffer, i, names.up), config.ffn, hidden),
                .down = try reader.matrix(names.layer(&buffer, i, names.down), hidden, config.ffn),
                .bq = if (config.qkv_bias) try reader.vector(names.layer(&buffer, i, names.bq), q) else null,
                .bk = if (config.qkv_bias) try reader.vector(names.layer(&buffer, i, names.bk), kv) else null,
                .bv = if (config.qkv_bias) try reader.vector(names.layer(&buffer, i, names.bv), kv) else null,
                .bo = if (config.o_bias) try reader.vector(names.layer(&buffer, i, names.bo), hidden) else null,
                .q_norm = if (config.qk_norm) try reader.vector(names.layer(&buffer, i, names.q_norm), config.head_dim) else null,
                .k_norm = if (config.qk_norm) try reader.vector(names.layer(&buffer, i, names.k_norm), config.head_dim) else null,
            };
        }

        const factors: ?[]const f32 = if (config.rope.scaling == .factors) try reader.vector("rope_freqs.weight", config.head_dim / 2) else null;
        return .{
            .arena = arena,
            .embed = embed,
            .output_norm = output_norm,
            .head = head,
            .layers = layers,
            .rope_factors = factors,
        };
    }

    /// Writes row `token` of the embedding matrix as f32.
    pub fn embedRow(self: *const Weights, token: u32, out: []f32) Error!void {
        const cols = self.embed.dims[1];
        const row_bytes: usize = @intCast(try quant.rowBytes(self.embed.quant, cols));
        if (out.len != cols or token >= self.embed.dims[0]) return error.Malformed;
        try quant.dequantize(self.embed.quant, self.embed.data[@as(usize, token) * row_bytes ..][0..row_bytes], out);
    }
};

/// The tensor names of one kind of file. A name with `{d}` takes the layer number.
const Names = struct {
    embed: []const u8,
    output_norm: []const u8,
    head: []const u8,
    attn_norm: []const u8,
    ffn_norm: []const u8,
    wq: []const u8,
    wk: []const u8,
    wv: []const u8,
    wo: []const u8,
    gate: []const u8,
    up: []const u8,
    down: []const u8,
    bq: []const u8,
    bk: []const u8,
    bv: []const u8,
    bo: []const u8,
    q_norm: []const u8,
    k_norm: []const u8,
    prefix: []const u8,

    const hugging_face: Names = .{
        .embed = "model.embed_tokens.weight",
        .output_norm = "model.norm.weight",
        .head = "lm_head.weight",
        .prefix = "model.layers.",
        .attn_norm = "input_layernorm.weight",
        .ffn_norm = "post_attention_layernorm.weight",
        .wq = "self_attn.q_proj.weight",
        .wk = "self_attn.k_proj.weight",
        .wv = "self_attn.v_proj.weight",
        .wo = "self_attn.o_proj.weight",
        .gate = "mlp.gate_proj.weight",
        .up = "mlp.up_proj.weight",
        .down = "mlp.down_proj.weight",
        .bq = "self_attn.q_proj.bias",
        .bk = "self_attn.k_proj.bias",
        .bv = "self_attn.v_proj.bias",
        .bo = "self_attn.o_proj.bias",
        .q_norm = "self_attn.q_norm.weight",
        .k_norm = "self_attn.k_norm.weight",
    };

    const llama_cpp: Names = .{
        .embed = "token_embd.weight",
        .output_norm = "output_norm.weight",
        .head = "output.weight",
        .prefix = "blk.",
        .attn_norm = "attn_norm.weight",
        .ffn_norm = "ffn_norm.weight",
        .wq = "attn_q.weight",
        .wk = "attn_k.weight",
        .wv = "attn_v.weight",
        .wo = "attn_output.weight",
        .gate = "ffn_gate.weight",
        .up = "ffn_up.weight",
        .down = "ffn_down.weight",
        .bq = "attn_q.bias",
        .bk = "attn_k.bias",
        .bv = "attn_v.bias",
        .bo = "attn_output.bias",
        .q_norm = "attn_q_norm.weight",
        .k_norm = "attn_k_norm.weight",
    };

    fn of(source: @import("Config.zig").Source) Names {
        return switch (source) {
            .hugging_face => hugging_face,
            .gguf => llama_cpp,
        };
    }

    fn layer(self: Names, buffer: []u8, index: usize, tail: []const u8) []const u8 {
        return std.fmt.bufPrint(buffer, "{s}{d}.{s}", .{ self.prefix, index, tail }) catch unreachable;
    }
};

const Reader = struct {
    store: *const Store,
    config: *const Config,
    fault: *Diagnostic,
    arena: std.mem.Allocator,

    fn find(self: Reader, name: []const u8) Error!Tensor {
        return self.store.tensorByName(name) catch |err| {
            self.fault.len = @min(name.len, self.fault.buffer.len);
            @memcpy(self.fault.buffer[0..self.fault.len], name[0..self.fault.len]);
            return if (err == error.TensorNotFound) error.MissingTensor else err;
        };
    }

    fn wrong(self: Reader, name: []const u8) Error {
        self.fault.len = @min(name.len, self.fault.buffer.len);
        @memcpy(self.fault.buffer[0..self.fault.len], name[0..self.fault.len]);
        return error.WrongShape;
    }

    /// A matrix of `rows` by `cols`, whose rows a kernel can read.
    fn matrix(self: Reader, name: []const u8, rows: u64, cols: u64) Error!Tensor {
        const t = try self.find(name);
        if (t.dims.len != 2 or t.dims[0] != rows or t.dims[1] != cols) return self.wrong(name);
        const layout = quant.layout(t.quant);
        if (layout.block_elems == 0 or cols % layout.block_elems != 0) return self.wrong(name);
        const need = (try quant.rowBytes(t.quant, cols)) * rows;
        if (t.data.len < need) return self.wrong(name);
        return t;
    }

    /// A vector of `len` values, copied to f32.
    fn vector(self: Reader, name: []const u8, len: u64) Error![]const f32 {
        const t = try self.find(name);
        if (t.dims.len != 1 or t.dims[0] != len) return self.wrong(name);
        const out = try self.arena.alloc(f32, @intCast(len));
        quant.dequantize(t.quant, t.data, out) catch return self.wrong(name);
        return out;
    }
};
