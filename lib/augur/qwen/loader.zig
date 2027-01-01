//! Binds the tensors of a Qwen3.8-Flash-Next checkpoint to weight structs. Large matrices stay
//! borrowed from the `Store` mapping. Small vectors are copied to `f32` because the data offsets
//! of a safetensors file are not aligned. The vision tensors are not read.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Store = augur_weights.Store;
const Tensor = augur_weights.Tensor;
const quant = augur_weights.quant;
const Config = @import("Config.zig").Config;
const LayerKind = @import("Config.zig").LayerKind;
const ngram = @import("ngram.zig");

pub const Error = augur_weights.Error || error{ MissingTensor, WrongShape };

/// Names the tensor that made a load fail.
pub const Failed = struct {
    buf: [192]u8 = undefined,
    len: usize = 0,

    pub fn name(self: *const Failed) []const u8 {
        return self.buf[0..self.len];
    }

    fn set(self: *Failed, tensor_name: []const u8) void {
        self.len = @min(tensor_name.len, self.buf.len);
        @memcpy(self.buf[0..self.len], tensor_name[0..self.len]);
    }
};

/// One hyper connection: a norm over all streams, a low rank mix and a per stream write gain.
pub const HyperWeights = struct {
    /// `[streams * hidden]`.
    norm: []const f32,
    /// `[rank, streams * hidden]`.
    down: Tensor,
    /// `[streams * hidden, rank]`.
    up: Tensor,
    /// `[streams, streams * hidden]`.
    inject: Tensor,
};

/// The read only connection after the last layer. It has no write gain.
pub const MixerWeights = struct {
    norm: []const f32,
    down: Tensor,
    up: Tensor,
};

pub const DeltaWeights = struct {
    /// `[conv_channels, hidden]`, rows q, k, v.
    in_proj_qkv: Tensor,
    /// `[v_width, hidden]`.
    in_proj_z: Tensor,
    /// `[n_v_heads, hidden]`.
    in_proj_a: Tensor,
    in_proj_b: Tensor,
    /// `[hidden, v_width]`.
    out_proj: Tensor,
    /// `[conv_channels * kernel]`, the taps of channel c at `c * kernel`, oldest first.
    conv: []const f32,
    /// Raw parameter. The decay is `-exp(a_log)` times a softplus.
    a_log: []const f32,
    dt_bias: []const f32,
    /// `[v_dim]`, one weight for every head, applied as it is.
    norm: []const f32,
};

pub const IndexWeights = struct {
    /// `[(index_heads + 1) * index_head_dim, hidden]`.
    qk_proj: Tensor,
    q_norm: []const f32,
    k_norm: []const f32,
};

pub const AttentionWeights = struct {
    /// `[n_heads * 2 * head_dim, hidden]`, each head holds its query and then its gate.
    q_proj: Tensor,
    k_proj: Tensor,
    v_proj: Tensor,
    /// `[hidden, n_heads * head_dim]`.
    o_proj: Tensor,
    q_norm: []const f32,
    k_norm: []const f32,
    index: IndexWeights,
};

/// The tensors of one expert. They borrow the stacked tensors of `ExpertsWeights`.
pub const ExpertView = struct {
    /// `[2 * hidden, model_dim]`.
    gate_up: Tensor,
    /// The first `hidden` rows of `gate_up`.
    gate: Tensor,
    /// The last `hidden` rows of `gate_up`.
    up: Tensor,
    /// `[model_dim, hidden]`.
    down: Tensor,
};

pub const ExpertsWeights = struct {
    /// `[count, hidden]`.
    router: Tensor,
    /// `[count, 2 * expert_hidden, hidden]`, one tensor for all experts of the layer.
    gate_up: Tensor,
    /// `[count, hidden, expert_hidden]`.
    down: Tensor,
    shared_gate: Tensor,
    shared_up: Tensor,
    shared_down: Tensor,
    /// `[hidden]`, the weights of a scalar gate on the shared expert.
    shared_scale: []const f32,
    expert_hidden: u64,
    /// Dimensions that the views of `gate` and `up` point at.
    half_dims: [2]u64,

    /// The number of these experts on the cards. No other layer has it.
    pub fn cardKey(self: *const ExpertsWeights) usize {
        return @intFromPtr(self.gate_up.data.ptr);
    }

    /// The views point into `self`, so `self` must stay where it is.
    pub fn expert(self: *const ExpertsWeights, e: usize) ExpertView {
        const count: usize = @intCast(self.gate_up.dims[0]);
        std.debug.assert(e < count);
        const up_all = self.gate_up.data.len / count;
        const down_all = self.down.data.len / count;
        const half = up_all / 2;
        const gate_up_bytes = self.gate_up.data[e * up_all ..][0..up_all];
        return .{
            .gate_up = .{ .name = self.gate_up.name, .dims = self.gate_up.dims[1..], .quant = self.gate_up.quant, .data = gate_up_bytes },
            .gate = .{ .name = self.gate_up.name, .dims = &self.half_dims, .quant = self.gate_up.quant, .data = gate_up_bytes[0..half] },
            .up = .{ .name = self.gate_up.name, .dims = &self.half_dims, .quant = self.gate_up.quant, .data = gate_up_bytes[half..] },
            .down = .{ .name = self.down.name, .dims = self.down.dims[1..], .quant = self.down.quant, .data = self.down.data[e * down_all ..][0..down_all] },
        };
    }
};

pub const TokenMixer = union(LayerKind) {
    delta_net: DeltaWeights,
    attention: AttentionWeights,
};

/// A decoder layer: two hyper connections, a token mixer and the experts.
pub const Layer = struct {
    attn_hyper: HyperWeights,
    mlp_hyper: HyperWeights,
    token_mixer: TokenMixer,
    experts: ExpertsWeights,
};

pub const NgramWeights = struct {
    spec: ngram.Spec,
    eps: f32,
    /// `[stream * hidden, embed_dim]`.
    key_proj: Tensor,
    /// `[hidden, embed_dim]`.
    value_proj: Tensor,
    norm_key: []const f32,
    norm_query: []const f32,
    norm_conv: []const f32,
    /// `[stream * hidden * kernel]`, the taps of channel c at `c * kernel`, oldest first.
    conv: []const f32,
    /// The table, cut into equal shards.
    shards: []Tensor,
    rows_per_shard: u64,
    /// Elements in one row of the table.
    row_width: u64,

    /// The bytes of one table row, bf16.
    pub fn row(self: *const NgramWeights, id: u64) []const u8 {
        const bytes: usize = @intCast(self.row_width * 2);
        const shard = self.shards[@intCast(id / self.rows_per_shard)];
        const local: usize = @intCast(id % self.rows_per_shard);
        return shard.data[local * bytes ..][0..bytes];
    }

    /// One table row as `f32`. `out.len` must be `row_width`.
    pub fn readRow(self: *const NgramWeights, id: u64, out: []f32) void {
        std.debug.assert(out.len == self.row_width);
        quant.dequantize(.bf16, self.row(id), out) catch unreachable;
    }
};

/// All tensors of the main model.
pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    store: *const Store,
    /// `[vocab, hidden]`.
    embed: Tensor,
    lm_head: Tensor,
    mixer: MixerWeights,
    layers: []Layer,
    ngram: NgramWeights,
    /// Names of the tensors bound by `load`.
    claimed: []const []const u8,

    /// `store` must outlive the model. A failure is logged with the name of the tensor.
    pub fn load(gpa: std.mem.Allocator, store: *const Store, config: Config) Error!Model {
        var failed: Failed = .{};
        return loadNamed(gpa, store, config, &failed) catch |err| {
            if (failed.len != 0) std.log.err("qwen checkpoint: {t} at {s}", .{ err, failed.name() });
            return err;
        };
    }

    /// `load` that sets `failed` and logs nothing.
    pub fn loadNamed(gpa: std.mem.Allocator, store: *const Store, config: Config, failed: *Failed) Error!Model {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        var b: Builder = .{ .arena = arena.allocator(), .store = store, .failed = failed };
        const c = config;
        const hidden: u64 = c.hidden;
        const root = "model.language_model.";

        const embed = try b.matrix(root ++ "embed_tokens.weight", &.{ c.vocab, hidden });
        const lm_head = try b.matrix("lm_head.weight", &.{ c.vocab, hidden });
        const mixer = try b.mixer(root ++ "hyper_connection_mixer", c);

        const layers = try b.arena.alloc(Layer, c.n_layers);
        for (layers, c.kinds, 0..) |*layer, kind, i| {
            const prefix = try std.fmt.allocPrint(b.arena, root ++ "layers.{d}.", .{i});
            layer.* = try b.layer(prefix, kind, c);
        }

        const prefix = try std.fmt.allocPrint(b.arena, root ++ "layers.{d}.ple.", .{c.ngram.layer});
        const table = try b.ngramWeights(prefix, c);
        // The arena is copied last, after every allocation from it.
        return .{
            .store = store,
            .embed = embed,
            .lm_head = lm_head,
            .mixer = mixer,
            .layers = layers,
            .ngram = table,
            .claimed = b.claimed.items,
            .arena = arena,
        };
    }

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// The drafting layer. It shares the embedding and the output head with the main model.
pub const Draft = struct {
    arena: std.heap.ArenaAllocator,
    store: *const Store,
    /// `[hidden, hidden]`, applied to the normed embedding.
    fc_embedding: Tensor,
    /// `[hidden, hidden]`, applied to each stream of the normed residual.
    fc_hidden: Tensor,
    /// `[hidden]`.
    norm_embedding: []const f32,
    /// `[streams * hidden]`.
    norm_hidden: []const f32,
    mixer: MixerWeights,
    /// An attention layer.
    layer: Layer,
    claimed: []const []const u8,

    pub fn load(gpa: std.mem.Allocator, store: *const Store, config: Config) Error!Draft {
        var failed: Failed = .{};
        return loadNamed(gpa, store, config, &failed) catch |err| {
            if (failed.len != 0) std.log.err("qwen checkpoint: {t} at {s}", .{ err, failed.name() });
            return err;
        };
    }

    pub fn loadNamed(gpa: std.mem.Allocator, store: *const Store, config: Config, failed: *Failed) Error!Draft {
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        var b: Builder = .{ .arena = arena.allocator(), .store = store, .failed = failed };
        const c = config;
        const hidden: u64 = c.hidden;
        const width: u64 = c.residualWidth();
        const fc_embedding = try b.matrix("mtp.fc_embedding.weight", &.{ hidden, hidden });
        const fc_hidden = try b.matrix("mtp.fc_hidden.weight", &.{ hidden, hidden });
        const norm_embedding = try b.vec("mtp.pre_fc_norm_embedding.weight", &.{hidden});
        const norm_hidden = try b.vec("mtp.pre_fc_norm_hidden.weight", &.{width});
        const mixer = try b.mixer("mtp.hyper_connection_mixer", c);
        const layer = try b.layer("mtp.layers.0.", .attention, c);
        // The arena is copied last, after every allocation from it.
        return .{
            .store = store,
            .fc_embedding = fc_embedding,
            .fc_hidden = fc_hidden,
            .norm_embedding = norm_embedding,
            .norm_hidden = norm_hidden,
            .mixer = mixer,
            .layer = layer,
            .claimed = b.claimed.items,
            .arena = arena,
        };
    }

    pub fn deinit(self: *Draft) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

const Builder = struct {
    arena: std.mem.Allocator,
    store: *const Store,
    failed: *Failed,
    claimed: std.ArrayList([]const u8) = .empty,

    fn tensor(self: *Builder, name: []const u8) Error!Tensor {
        const t = self.store.tensorByName(name) catch |err| switch (err) {
            error.TensorNotFound => {
                self.failed.set(name);
                return error.MissingTensor;
            },
            else => |other| return other,
        };
        try self.claimed.append(self.arena, t.name);
        return t;
    }

    fn shaped(self: *Builder, name: []const u8, want: []const u64, kind: quant.QuantType) Error!Tensor {
        const t = try self.tensor(name);
        if (t.quant != kind or !std.mem.eql(u64, t.dims, want)) {
            self.failed.set(name);
            return error.WrongShape;
        }
        const expected = std.math.mul(u64, try t.elementCount(), quant.layout(kind).block_bytes) catch return error.WrongShape;
        if (t.data.len != expected) {
            self.failed.set(name);
            return error.WrongShape;
        }
        return t;
    }

    fn matrix(self: *Builder, name: []const u8, want: []const u64) Error!Tensor {
        return self.shaped(name, want, .bf16);
    }

    /// A bf16 tensor of any rank, copied to `f32`.
    fn vec(self: *Builder, name: []const u8, want: []const u64) Error![]const f32 {
        const t = try self.shaped(name, want, .bf16);
        const len: usize = @intCast(try t.elementCount());
        const out = try self.arena.alloc(f32, len);
        try quant.dequantize(.bf16, t.data, out);
        return out;
    }

    fn ints(self: *Builder, name: []const u8, out: []u64) Error!void {
        const t = try self.shaped(name, &.{out.len}, .i64);
        for (out, 0..) |*v, i| {
            const n = std.mem.readInt(i64, t.data[i * 8 ..][0..8], .little);
            v.* = std.math.cast(u64, n) orelse {
                self.failed.set(name);
                return error.WrongShape;
            };
        }
    }

    fn named(self: *Builder, prefix: []const u8, suffix: []const u8) Error![]u8 {
        return std.fmt.allocPrint(self.arena, "{s}{s}", .{ prefix, suffix });
    }

    fn mat(self: *Builder, prefix: []const u8, suffix: []const u8, rows: u64, cols: u64) Error!Tensor {
        return self.matrix(try self.named(prefix, suffix), &.{ rows, cols });
    }

    fn vector(self: *Builder, prefix: []const u8, suffix: []const u8, len: u64) Error![]const f32 {
        return self.vec(try self.named(prefix, suffix), &.{len});
    }

    fn mixer(self: *Builder, prefix: []const u8, c: Config) Error!MixerWeights {
        const width: u64 = c.residualWidth();
        const dot = try std.fmt.allocPrint(self.arena, "{s}.", .{prefix});
        return .{
            .norm = try self.vector(dot, "hc_norm.weight", width),
            .down = try self.mat(dot, "input_mix_weight_down.weight", c.hyper_rank, width),
            .up = try self.mat(dot, "input_mix_weight_up.weight", width, c.hyper_rank),
        };
    }

    fn hyper(self: *Builder, prefix: []const u8, c: Config) Error!HyperWeights {
        const mix = try self.mixer(prefix, c);
        const dot = try std.fmt.allocPrint(self.arena, "{s}.", .{prefix});
        return .{
            .norm = mix.norm,
            .down = mix.down,
            .up = mix.up,
            .inject = try self.mat(dot, "block_inject_weight.weight", c.streams, c.residualWidth()),
        };
    }

    /// `prefix` ends with a dot.
    fn layer(self: *Builder, prefix: []const u8, kind: LayerKind, c: Config) Error!Layer {
        const attn_hyper = try self.hyper(try self.named(prefix, "attn_hyper_connection"), c);
        const mlp_hyper = try self.hyper(try self.named(prefix, "mlp_hyper_connection"), c);
        const mixer_weights: TokenMixer = switch (kind) {
            .delta_net => .{ .delta_net = try self.delta(try self.named(prefix, "linear_attn."), c) },
            .attention => .{ .attention = try self.attention(try self.named(prefix, "self_attn."), c) },
        };
        return .{
            .attn_hyper = attn_hyper,
            .mlp_hyper = mlp_hyper,
            .token_mixer = mixer_weights,
            .experts = try self.experts(try self.named(prefix, "mlp."), c),
        };
    }

    fn delta(self: *Builder, p: []const u8, c: Config) Error!DeltaWeights {
        const d = c.delta;
        const hidden: u64 = c.hidden;
        const v_width: u64 = d.vWidth();
        const channels: u64 = d.convChannels();
        const heads: u64 = d.n_v_heads;
        return .{
            .in_proj_qkv = try self.mat(p, "in_proj_qkv.weight", channels, hidden),
            .in_proj_z = try self.mat(p, "in_proj_z.weight", v_width, hidden),
            .in_proj_a = try self.mat(p, "in_proj_a.weight", heads, hidden),
            .in_proj_b = try self.mat(p, "in_proj_b.weight", heads, hidden),
            .out_proj = try self.mat(p, "out_proj.weight", hidden, v_width),
            .conv = try self.vec(try self.named(p, "conv1d.weight"), &.{ channels, 1, d.conv_kernel }),
            .a_log = try self.vector(p, "A_log", heads),
            .dt_bias = try self.vector(p, "dt_bias", heads),
            .norm = try self.vector(p, "norm.weight", d.v_dim),
        };
    }

    fn attention(self: *Builder, p: []const u8, c: Config) Error!AttentionWeights {
        const a = c.attention;
        const hidden: u64 = c.hidden;
        const head: u64 = a.head_dim;
        const index = try self.named(p, "indexer.");
        return .{
            .q_proj = try self.mat(p, "q_proj.weight", 2 * a.qWidth(), hidden),
            .k_proj = try self.mat(p, "k_proj.weight", a.kvWidth(), hidden),
            .v_proj = try self.mat(p, "v_proj.weight", a.kvWidth(), hidden),
            .o_proj = try self.mat(p, "o_proj.weight", hidden, a.qWidth()),
            .q_norm = try self.vector(p, "q_norm.weight", head),
            .k_norm = try self.vector(p, "k_norm.weight", head),
            .index = .{
                .qk_proj = try self.mat(index, "index_qk_proj.weight", a.indexRows(), hidden),
                .q_norm = try self.vector(index, "q_layernorm.weight", a.index_head_dim),
                .k_norm = try self.vector(index, "k_layernorm.weight", a.index_head_dim),
            },
        };
    }

    fn experts(self: *Builder, p: []const u8, c: Config) Error!ExpertsWeights {
        const e = c.experts;
        const hidden: u64 = c.hidden;
        const inner: u64 = e.hidden;
        const shared: u64 = e.shared_hidden;
        const shared_dot = try self.named(p, "shared_expert.");
        const experts_dot = try self.named(p, "experts.");
        return .{
            .router = try self.mat(p, "gate.weight", e.count, hidden),
            .gate_up = try self.matrix(try self.named(experts_dot, "gate_up_proj"), &.{ e.count, 2 * inner, hidden }),
            .down = try self.matrix(try self.named(experts_dot, "down_proj"), &.{ e.count, hidden, inner }),
            .shared_gate = try self.mat(shared_dot, "gate_proj.weight", shared, hidden),
            .shared_up = try self.mat(shared_dot, "up_proj.weight", shared, hidden),
            .shared_down = try self.mat(shared_dot, "down_proj.weight", hidden, shared),
            .shared_scale = try self.vec(try self.named(p, "shared_expert_gate.weight"), &.{ 1, hidden }),
            .expert_hidden = inner,
            .half_dims = .{ inner, hidden },
        };
    }

    /// `prefix` ends with a dot.
    fn ngramWeights(self: *Builder, prefix: []const u8, c: Config) Error!NgramWeights {
        const g = c.ngram;
        const width: u64 = c.residualWidth();
        const hidden: u64 = c.hidden;
        const embed: u64 = g.embed_dim;
        const spec = ngram.Spec.init(c);
        const table = try self.named(prefix, "ple_embedding.");

        // The checkpoint stores the numbers that `Spec.init` calculates. A difference means a
        // wrong formula or another checkpoint, and every row would be wrong without an error.
        const heads = g.heads();
        var stored: [ngram.max_heads]u64 = undefined;
        var mults: [ngram.max_order]u64 = undefined;
        try self.ints(try self.named(table, "layer_multipliers"), mults[0..g.order]);
        if (!std.mem.eql(u64, mults[0..g.order], spec.multipliers[0..g.order])) {
            self.failed.set(try self.named(table, "layer_multipliers"));
            return error.WrongShape;
        }
        const lists = [_]struct { []const u8, *const [ngram.max_heads]u64 }{
            .{ "ngram_heads_vocab_sizes", &spec.sizes },
            .{ "ngram_heads_offsets", &spec.offsets },
        };
        for (lists) |list| {
            const name = try self.named(table, list[0]);
            try self.ints(name, stored[0..heads]);
            if (!std.mem.eql(u64, stored[0..heads], list[1][0..heads])) {
                self.failed.set(name);
                return error.WrongShape;
            }
        }

        const row_width = embed / heads;
        const rows_per_shard = spec.padded_rows / g.parts;
        if (rows_per_shard * g.parts != spec.padded_rows) return error.WrongShape;
        const shards = try self.arena.alloc(Tensor, g.parts);
        for (shards, 0..) |*shard, i| {
            const name = try std.fmt.allocPrint(self.arena, "{s}ngram_embedding.shard_{d}.weight", .{ table, i });
            shard.* = try self.matrix(name, &.{ rows_per_shard, row_width });
        }

        return .{
            .spec = spec,
            .eps = c.norm_eps,
            .key_proj = try self.mat(prefix, "key_proj.weight", width, embed),
            .value_proj = try self.mat(prefix, "value_proj.weight", hidden, embed),
            .norm_key = try self.vector(prefix, "norm_key.weight", width),
            .norm_query = try self.vector(prefix, "norm_query.weight", width),
            .norm_conv = try self.vector(prefix, "norm_conv.weight", width),
            .conv = try self.vec(try self.named(prefix, "conv1d.weight"), &.{ width, 1, g.conv_kernel }),
            .shards = shards,
            .rows_per_shard = rows_per_shard,
            .row_width = row_width,
        };
    }
};
