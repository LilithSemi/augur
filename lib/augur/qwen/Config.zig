//! Sizes of a Qwen3.8-Flash-Next checkpoint, read from its `config.json`. Every field that the
//! layers need is here, so no layer reads a constant of the real model.

const std = @import("std");

pub const Error = error{
    OutOfMemory,
    /// The text is not JSON, or a field has the wrong type or a value that does not fit.
    Malformed,
    MissingField,
    /// `layer_types` has a name that is not `linear_attention` or `full_attention`.
    UnknownLayerType,
    /// `layer_types` has another length than `num_hidden_layers`.
    LayerTypesLength,
    /// The layer kinds do not repeat with `full_attention_interval`.
    LayerPattern,
    /// A head count does not divide by the count that it must share with.
    HeadRatio,
    /// A size is zero, odd where it must be even, or larger than the code supports.
    BadSize,
    /// `ple_layer_ids` does not name one layer of the model.
    PleLayer,
    /// The checkpoint asks for a feature that this port does not have.
    Unsupported,
};

pub const LayerKind = enum { delta_net, attention };

/// Gated delta net layers.
pub const Delta = struct {
    n_qk_heads: u32,
    n_v_heads: u32,
    k_dim: u32,
    v_dim: u32,
    conv_kernel: u32,

    pub fn qWidth(self: Delta) usize {
        return @as(usize, self.n_qk_heads) * self.k_dim;
    }
    pub fn vWidth(self: Delta) usize {
        return @as(usize, self.n_v_heads) * self.v_dim;
    }
    /// Channels of the convolution: q, k and v together.
    pub fn convChannels(self: Delta) usize {
        return 2 * self.qWidth() + self.vWidth();
    }
};

/// Sparse attention layers and their indexer.
pub const Attention = struct {
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    /// Leading dimensions of a head that rope turns.
    rope_dim: u32,
    rope_theta: f32,
    index_heads: u32,
    index_head_dim: u32,
    index_ratio: u32,
    index_budget: u32,

    pub fn qWidth(self: Attention) usize {
        return @as(usize, self.n_heads) * self.head_dim;
    }
    pub fn kvWidth(self: Attention) usize {
        return @as(usize, self.n_kv_heads) * self.head_dim;
    }
    /// Rows of the indexer projection: all query heads, then one key.
    pub fn indexRows(self: Attention) usize {
        return @as(usize, self.index_heads + 1) * self.index_head_dim;
    }
};

pub const Experts = struct {
    count: u32,
    per_token: u32,
    hidden: u32,
    shared_hidden: u32,
};

/// The n-gram embedding added to the residual before one layer.
pub const Ngram = struct {
    /// Checkpoint layer that holds the tensors and receives the sum.
    layer: u32,
    /// Index of the table, which seeds the hash and the primes.
    table_index: u32,
    order: u32,
    heads_per_order: u32,
    vocab_base: u32,
    divisible_by: u32,
    parts: u32,
    conv_kernel: u32,
    embed_dim: u32,

    /// Rows read for one token.
    pub fn heads(self: Ngram) usize {
        return @as(usize, self.order - 1) * self.heads_per_order;
    }
    /// Distance between two taps of the convolution.
    pub fn dilation(self: Ngram) usize {
        return self.order;
    }
    /// Rows of the convolution state.
    pub fn stateRows(self: Ngram) usize {
        return (self.conv_kernel - 1) * self.dilation();
    }
};

/// Largest hash order and head count that `ngram.zig` has room for.
pub const max_order = 3;
pub const max_heads = 16;

pub const Config = struct {
    allocator: std.mem.Allocator,
    n_layers: u32,
    hidden: u32,
    vocab: u32,
    norm_eps: f32,
    /// Residual streams.
    streams: u32,
    hyper_rank: u32,
    delta: Delta,
    attention: Attention,
    experts: Experts,
    ngram: Ngram,
    /// Layers of the drafting head.
    draft_layers: u32,
    /// Ends a segment of text. Also the filler of the n-gram history.
    eos_id: u32,
    kinds: []LayerKind,

    pub fn fromJson(gpa: std.mem.Allocator, json: []const u8) Error!Config {
        var parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.Malformed,
        };
        defer parsed.deinit();

        const root = try asObject(parsed.value);
        const t = try section(root, "text_config");

        const n_layers = try uintField(t, "num_hidden_layers");
        const types = try arrayField(t, "layer_types");
        if (types.len != n_layers) return error.LayerTypesLength;
        const interval = try uintField(t, "full_attention_interval");
        if (interval == 0) return error.BadSize;

        const kinds = try gpa.alloc(LayerKind, n_layers);
        errdefer gpa.free(kinds);
        for (types, kinds, 0..) |item, *kind, i| {
            const name = switch (item) {
                .string => |s| s,
                else => return error.Malformed,
            };
            kind.* = if (std.mem.eql(u8, name, "linear_attention"))
                .delta_net
            else if (std.mem.eql(u8, name, "full_attention"))
                .attention
            else
                return error.UnknownLayerType;
            const want: LayerKind = if ((i + 1) % interval == 0) .attention else .delta_net;
            if (kind.* != want) return error.LayerPattern;
        }

        const rope = try section(t, "rope_parameters");
        const head_dim = try uintField(t, "head_dim");
        const rope_factor = try floatField(rope, "partial_rotary_factor");
        const rope_dim_f = rope_factor * @as(f32, @floatFromInt(head_dim));
        const rope_dim: u32 = @intFromFloat(rope_dim_f);
        if (@as(f32, @floatFromInt(rope_dim)) != rope_dim_f) return error.BadSize;

        const ple_ids = try arrayField(t, "ple_layer_ids");
        if (ple_ids.len != 1) return error.PleLayer;
        const ple_id: u32 = switch (ple_ids[0]) {
            .integer => |v| std.math.cast(u32, v) orelse return error.Malformed,
            else => return error.Malformed,
        };
        // The ids count from one, the tensors from zero.
        if (ple_id == 0 or ple_id > n_layers) return error.PleLayer;

        const mtp = try section(t, "mtp");
        const mtp_types = try arrayField(mtp, "layer_types");
        for (mtp_types) |item| {
            const name = switch (item) {
                .string => |s| s,
                else => return error.Malformed,
            };
            if (!std.mem.eql(u8, name, "full_attention")) return error.Unsupported;
        }

        const c: Config = .{
            .allocator = gpa,
            .n_layers = n_layers,
            .hidden = try uintField(t, "hidden_size"),
            .vocab = try uintField(t, "vocab_size"),
            .norm_eps = try floatField(t, "rms_norm_eps"),
            .streams = try uintField(t, "hc_count"),
            .hyper_rank = try uintField(t, "hc_lowrank"),
            .delta = .{
                .n_qk_heads = try uintField(t, "linear_num_key_heads"),
                .n_v_heads = try uintField(t, "linear_num_value_heads"),
                .k_dim = try uintField(t, "linear_key_head_dim"),
                .v_dim = try uintField(t, "linear_value_head_dim"),
                .conv_kernel = try uintField(t, "linear_conv_kernel_dim"),
            },
            .attention = .{
                .n_heads = try uintField(t, "num_attention_heads"),
                .n_kv_heads = try uintField(t, "num_key_value_heads"),
                .head_dim = head_dim,
                .rope_dim = rope_dim,
                .rope_theta = try floatField(rope, "rope_theta"),
                .index_heads = try uintField(t, "indexer_n_heads"),
                .index_head_dim = try uintField(t, "indexer_head_dim"),
                .index_ratio = try uintField(t, "indexer_compress_ratio"),
                .index_budget = try uintField(t, "indexer_budget"),
            },
            .experts = .{
                .count = try uintField(t, "num_experts"),
                .per_token = try uintField(t, "num_experts_per_tok"),
                .hidden = try uintField(t, "moe_intermediate_size"),
                .shared_hidden = try uintField(t, "shared_expert_intermediate_size"),
            },
            .ngram = .{
                .layer = ple_id - 1,
                .table_index = 0,
                .order = try uintField(t, "ngram_size"),
                .heads_per_order = try uintField(t, "heads_per_ngram"),
                .vocab_base = try uintField(t, "ngram_vocab_size_base"),
                .divisible_by = try uintField(t, "make_ngram_vocab_size_divisible_by"),
                .parts = try uintField(t, "split_ngram_parts"),
                .conv_kernel = try uintField(t, "ple_conv_kernel_size"),
                .embed_dim = try uintField(t, "ple_embed_dim"),
            },
            .draft_layers = try uintField(t, "mtp_num_hidden_layers"),
            .eos_id = try uintField(t, "eos_token_id"),
            .kinds = kinds,
        };
        try c.check();
        return c;
    }

    pub fn deinit(self: *Config) void {
        self.allocator.free(self.kinds);
        self.* = undefined;
    }

    pub fn kindOf(self: Config, layer: usize) LayerKind {
        return self.kinds[layer];
    }

    /// Width of the residual: every stream side by side.
    pub fn residualWidth(self: Config) usize {
        return @as(usize, self.streams) * self.hidden;
    }

    pub fn count(self: Config, kind: LayerKind) usize {
        var n: usize = 0;
        for (self.kinds) |k| n += @intFromBool(k == kind);
        return n;
    }

    fn check(self: Config) Error!void {
        const d = self.delta;
        const a = self.attention;
        const e = self.experts;
        const g = self.ngram;
        const sizes = [_]u32{
            self.n_layers,    self.hidden,     self.vocab,        self.streams,      self.hyper_rank,
            d.n_qk_heads,     d.n_v_heads,     d.k_dim,           d.v_dim,           d.conv_kernel,
            a.n_heads,        a.n_kv_heads,    a.head_dim,        a.rope_dim,        a.index_heads,
            a.index_head_dim, a.index_ratio,   a.index_budget,    e.count,           e.per_token,
            e.hidden,         e.shared_hidden, g.heads_per_order, g.vocab_base,      g.divisible_by,
            g.parts,          g.conv_kernel,   g.embed_dim,       self.draft_layers,
        };
        for (sizes) |s| if (s == 0) return error.BadSize;
        if (g.order < 2 or g.order > max_order) return error.BadSize;
        if (g.heads() > max_heads) return error.BadSize;
        if (g.layer >= self.n_layers) return error.PleLayer;
        if (d.n_v_heads % d.n_qk_heads != 0) return error.HeadRatio;
        if (a.n_heads % a.n_kv_heads != 0) return error.HeadRatio;
        if (a.rope_dim % 2 != 0 or a.rope_dim > a.head_dim) return error.BadSize;
        // Indexer queries and keys are roped over the same count of dimensions.
        if (a.rope_dim > a.index_head_dim) return error.BadSize;
        if (e.per_token > e.count) return error.BadSize;
        if (g.embed_dim % g.heads() != 0) return error.BadSize;
        if (d.conv_kernel < 2 or g.conv_kernel < 2) return error.BadSize;
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0) return error.BadSize;
        if (self.draft_layers != 1) return error.Unsupported;
    }
};

fn field(obj: std.json.ObjectMap, name: []const u8) Error!std.json.Value {
    return obj.get(name) orelse error.MissingField;
}

fn asObject(value: std.json.Value) Error!std.json.ObjectMap {
    return switch (value) {
        .object => |o| o,
        else => error.Malformed,
    };
}

fn section(obj: std.json.ObjectMap, name: []const u8) Error!std.json.ObjectMap {
    return asObject(try field(obj, name));
}

fn arrayField(obj: std.json.ObjectMap, name: []const u8) Error![]const std.json.Value {
    return switch (try field(obj, name)) {
        .array => |a| a.items,
        else => error.Malformed,
    };
}

fn uintField(obj: std.json.ObjectMap, name: []const u8) Error!u32 {
    return switch (try field(obj, name)) {
        .integer => |v| std.math.cast(u32, v) orelse error.Malformed,
        else => error.Malformed,
    };
}

fn floatField(obj: std.json.ObjectMap, name: []const u8) Error!f32 {
    return switch (try field(obj, name)) {
        .float => |v| @floatCast(v),
        .integer => |v| @floatFromInt(v),
        else => error.Malformed,
    };
}
