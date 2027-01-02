//! The settings of a DeepSeek V4.1 Flash checkpoint, read from its GGUF metadata.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Store = augur_weights.Store;
const Value = augur_weights.gguf_value.Value;

pub const Error = error{ MissingKey, Malformed, UnsupportedArchitecture, OutOfMemory };

pub const architecture = "deepseek41";
/// Residual streams, fixed by the checkpoint.
pub const streams = 4;

const max_layers = 128;
/// Hash columns of a two, three and four token window.
const window_kinds = 3;

pub const DeepseekConfig = struct {
    /// The widest key that the kernels take.
    pub const max_head_dim = 512;
    /// The most groups of heads, which one call multiplies.
    pub const max_groups = @import("many_gemv.zig").max_products;

    arena: std.heap.ArenaAllocator,
    layers: u32,
    context: u64,
    hidden: u32,
    vocab: u32,
    norm_eps: f32,

    heads: u32,
    head_dim: u32,
    q_rank: u32,
    o_rank: u32,
    o_groups: u32,
    window: u32,

    /// Tokens per compressed entry for each layer. Zero means that the layer has only the window.
    ratios: []const u32,
    /// Layers that write the compressed entries. The layers after one read them.
    kv_sources: []const u32,
    /// Layers that pick the entries to read. The layers after one use its picks.
    index_sources: []const u32,
    index_heads: u32,
    index_dim: u32,
    index_top: u32,
    /// Later layers pick only inside the blocks that this layer chooses.
    candidate_source: u32,
    candidate_blocks: u32,
    candidate_width: u32,

    rope: Rope,
    moe: Moe,
    hyper: Hyper,
    engram: Engram,

    pub const Rope = struct {
        dim: u32,
        window_base: f32,
        compressed_base: f32,
        factor: f32,
        original_context: u32,
        beta_fast: f32,
        beta_slow: f32,
    };

    pub const Moe = struct {
        experts: u32,
        used: u32,
        width: u32,
        scale: f32,
        /// Bound of the two inputs of the gated unit.
        limit: f32,
    };

    pub const Hyper = struct { eps: f32, repeat: u32 };

    /// Tables of word sequences that two layers add to the stream.
    pub const Engram = struct {
        layers: []const u32,
        heads: u32,
        dim: u32,
        pad: u32,
        /// Tokens that differ only in case or accents share an id.
        token_map: []const u32,
        /// `[layer][4]`
        multipliers: []const u64,
        /// `[layer][window kind][head]`, as are the offsets.
        primes: []const u64,
        offsets: []const u64,

        pub const reach = window_kinds + 1;

        pub fn columns(self: Engram) usize {
            return window_kinds * @as(usize, self.heads);
        }
    };

    pub fn matches(store: *const Store) bool {
        const value = store.metadata("general.architecture") orelse return false;
        return std.mem.eql(u8, value.asString() orelse return false, architecture);
    }

    pub fn fromStore(gpa: std.mem.Allocator, store: *const Store) Error!DeepseekConfig {
        if (!matches(store)) return error.UnsupportedArchitecture;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const keys: Keys = .{ .store = store, .arena = arena.allocator() };

        const layers = try keys.int("block_count");
        if (layers == 0 or layers > max_layers) return error.Malformed;
        const clamps = try keys.array("swiglu_clamp_exp");
        const limit = clamps.elem(f64, 0) orelse return error.Malformed;
        for (0..clamps.count) |i| if (clamps.elem(f64, i) != limit) return error.Malformed;
        if (try keys.int("hyper_connection.count") != streams) return error.Malformed;
        if (try keys.int("engram.max_ngram_size") != Engram.reach) return error.Malformed;

        const vocab_value = store.metadata("tokenizer.ggml.tokens") orelse return error.MissingKey;
        const vocab = vocab_value.asArray() orelse return error.Malformed;

        const ratios = try keys.ints(u32, "attention.compress_ratios");
        if (ratios.len < layers) return error.Malformed;

        const config: DeepseekConfig = .{
            .layers = layers,
            .context = try keys.int("context_length"),
            .hidden = try keys.int("embedding_length"),
            .vocab = std.math.cast(u32, vocab.count) orelse return error.Malformed,
            .norm_eps = try keys.float("attention.layer_norm_rms_epsilon"),
            .heads = try keys.int("attention.head_count"),
            .head_dim = try keys.int("attention.key_length"),
            .q_rank = try keys.int("attention.q_lora_rank"),
            .o_rank = try keys.int("attention.output_lora_rank"),
            .o_groups = try keys.int("attention.output_group_count"),
            .window = try keys.int("attention.sliding_window"),
            .ratios = ratios[0..layers],
            .kv_sources = try keys.ints(u32, "attention.kv_source_layers"),
            .index_sources = try keys.ints(u32, "attention.indexer.source_layers"),
            .index_heads = try keys.int("attention.indexer.head_count"),
            .index_dim = try keys.int("attention.indexer.key_length"),
            .index_top = try keys.int("attention.indexer.top_k"),
            .candidate_source = try keys.int("attention.indexer.candidate_source_layer"),
            .candidate_blocks = try keys.int("attention.indexer.candidate_top_k_blocks"),
            .candidate_width = try keys.int("attention.indexer.candidate_block_size"),
            .rope = .{
                .dim = try keys.int("rope.dimension_count"),
                .window_base = try keys.float("rope.freq_base"),
                .compressed_base = try keys.float("attention.compress_rope_freq_base"),
                .factor = try keys.float("rope.scaling.factor"),
                .original_context = try keys.int("rope.scaling.original_context_length"),
                .beta_fast = try keys.float("rope.scaling.yarn_beta_fast"),
                .beta_slow = try keys.float("rope.scaling.yarn_beta_slow"),
            },
            .moe = .{
                .experts = try keys.int("expert_count"),
                .used = try keys.int("expert_used_count"),
                .width = try keys.int("expert_feed_forward_length"),
                .scale = try keys.float("expert_weights_scale"),
                .limit = @floatCast(limit),
            },
            .hyper = .{
                .eps = try keys.float("hyper_connection.epsilon"),
                .repeat = try keys.int("hyper_connection.sinkhorn_iterations"),
            },
            .engram = .{
                .layers = try keys.ints(u32, "engram.layers"),
                .heads = try keys.int("engram.head_count"),
                .dim = try keys.int("engram.head_dim"),
                .pad = try keys.int("engram.pad_token_id"),
                .token_map = try keys.ints(u32, "engram.token_map"),
                .multipliers = try keys.ints(u64, "engram.multipliers"),
                .primes = try keys.ints(u64, "engram.primes"),
                .offsets = try keys.ints(u64, "engram.offsets"),
            },
            .arena = arena,
        };
        try config.check();
        return config;
    }

    pub fn deinit(self: *DeepseekConfig) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn writesEntries(self: *const DeepseekConfig, layer: usize) bool {
        return std.mem.indexOfScalar(u32, self.kv_sources, @intCast(layer)) != null;
    }

    pub fn picks(self: *const DeepseekConfig, layer: usize) bool {
        return std.mem.indexOfScalar(u32, self.index_sources, @intCast(layer)) != null;
    }

    fn check(self: *const DeepseekConfig) error{Malformed}!void {
        inline for (.{ "hidden", "vocab", "heads", "head_dim", "q_rank", "o_rank", "o_groups", "window", "index_heads", "index_dim", "index_top", "candidate_blocks", "candidate_width" }) |name| {
            if (@field(self, name) == 0) return error.Malformed;
        }
        if (self.hidden % 4 != 0) return error.Malformed;
        if (self.head_dim % 32 != 0 or self.index_dim % 32 != 0) return error.Malformed;
        if (@max(self.head_dim, self.index_dim) > max_head_dim) return error.Malformed;
        if (self.heads % self.o_groups != 0 or self.o_groups > max_groups) return error.Malformed;
        const rope = self.rope;
        if (rope.dim == 0 or rope.dim % 2 != 0 or rope.dim > self.head_dim or rope.dim > self.index_dim) return error.Malformed;
        const moe = self.moe;
        if (moe.used == 0 or moe.used > moe.experts or moe.width == 0) return error.Malformed;
        if (self.hyper.repeat == 0) return error.Malformed;

        // A reader needs a writer and a picker before it, at its own ratio.
        var ratio: ?u32 = null;
        var picked = false;
        for (self.ratios, 0..) |r, i| {
            if (self.writesEntries(i)) {
                if (r == 0) return error.Malformed;
                ratio = r;
                picked = false;
            }
            if (self.picks(i)) picked = true;
            if (r != 0 and (ratio != r or !picked)) return error.Malformed;
        }

        const e = self.engram;
        const cells = e.layers.len * e.columns();
        if (e.token_map.len != self.vocab or e.pad >= self.vocab or e.dim == 0) return error.Malformed;
        if (e.multipliers.len != e.layers.len * Engram.reach) return error.Malformed;
        if (e.primes.len != cells or e.offsets.len != cells) return error.Malformed;
        for (e.primes) |p| if (p == 0) return error.Malformed;
    }
};

const Keys = struct {
    store: *const Store,
    arena: std.mem.Allocator,

    fn value(self: Keys, comptime name: []const u8) Error!Value {
        return self.store.metadata(architecture ++ "." ++ name) orelse error.MissingKey;
    }

    fn int(self: Keys, comptime name: []const u8) Error!u32 {
        const v = (try self.value(name)).asU64() orelse return error.Malformed;
        return std.math.cast(u32, v) orelse error.Malformed;
    }

    fn float(self: Keys, comptime name: []const u8) Error!f32 {
        const v = (try self.value(name)).asF64() orelse return error.Malformed;
        return @floatCast(v);
    }

    fn array(self: Keys, comptime name: []const u8) Error!augur_weights.gguf_value.Array {
        const v = (try self.value(name)).asArray() orelse return error.Malformed;
        return if (v.count == 0) error.Malformed else v;
    }

    fn ints(self: Keys, comptime T: type, comptime name: []const u8) Error![]const T {
        const from = try self.array(name);
        const out = try self.arena.alloc(T, from.count);
        for (out, 0..) |*o, i| {
            const v = from.elem(u64, i) orelse return error.Malformed;
            o.* = std.math.cast(T, v) orelse return error.Malformed;
        }
        return out;
    }
};
