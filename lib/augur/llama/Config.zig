//! The shape of a dense decoder model with grouped attention, read from `config.json` of a
//! Hugging Face checkpoint or from the metadata of a GGUF file. Every size that the layers need
//! is here, so no layer knows the name of a model.
//!
//! A field that changes the math and that this code does not build gives an error. A field that
//! this code does not know gives an error as well, because it could change the math.

const std = @import("std");
const augur_weights = @import("augur-weights");

const Store = augur_weights.Store;

pub const Error = error{
    OutOfMemory,
    /// The text is not JSON, or a field has the wrong type or a value that does not fit.
    Malformed,
    MissingField,
    /// The architecture is not one that this code builds.
    UnsupportedArchitecture,
    /// The field names a feature that this code does not build. `Diagnostic.field` says which.
    UnsupportedField,
    /// The field is not one that this code knows. It could change the math.
    UnknownField,
};

/// Names the field behind an error.
pub const Diagnostic = struct {
    buffer: [96]u8 = undefined,
    len: usize = 0,

    pub fn field(self: *const Diagnostic) []const u8 {
        return self.buffer[0..self.len];
    }

    fn set(self: *Diagnostic, name: []const u8) void {
        self.len = @min(name.len, self.buffer.len);
        @memcpy(self.buffer[0..self.len], name[0..self.len]);
    }
};

/// Which rows of a head rope pairs. `half` pairs row `i` with row `i + head_dim / 2`, as the
/// Hugging Face checkpoints store them. `interleaved` pairs row `2i` with row `2i + 1`, as
/// llama.cpp stores the query and key rows of a Llama model after it permutes them.
pub const Pairing = enum { half, interleaved };

pub const Llama3 = struct {
    factor: f32,
    low_freq_factor: f32,
    high_freq_factor: f32,
    original_context: u32,
};

pub const Scaling = union(enum) {
    none,
    llama3: Llama3,
    /// The file holds one divisor for each rotated pair, in the tensor `rope_freqs.weight`.
    factors,
};

pub const Rope = struct {
    theta: f32,
    scaling: Scaling = .none,
    pairing: Pairing = .half,
};

/// Where the weights come from. It decides the tensor names and the rope pairing.
pub const Source = enum { hugging_face, gguf };

pub const max_stops = 8;

pub const Config = struct {
    layers: u32,
    hidden: u32,
    ffn: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    vocab: u32,
    norm_eps: f32,
    rope: Rope,
    /// The head matrix is the embedding matrix.
    tied: bool,
    /// The projections of the query, the key and the value have a bias.
    qkv_bias: bool,
    /// The output projection of the attention has a bias.
    o_bias: bool,
    /// The query and the key of each head go through a norm before rope.
    qk_norm: bool,
    source: Source,
    context: u32,
    bos: ?u32,
    stops: [max_stops]u32 = undefined,
    stop_count: u32 = 0,
    /// Values that the maker recommends, or null.
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?u32 = null,

    pub fn qWidth(self: Config) usize {
        return @as(usize, self.heads) * self.head_dim;
    }

    pub fn kvWidth(self: Config) usize {
        return @as(usize, self.kv_heads) * self.head_dim;
    }

    /// Query heads that share one key head.
    pub fn group(self: Config) u32 {
        return self.heads / self.kv_heads;
    }

    pub fn stopIds(self: *const Config) []const u32 {
        return self.stops[0..self.stop_count];
    }

    fn addStop(self: *Config, id: u32) void {
        for (self.stopIds()) |known| if (known == id) return;
        if (self.stop_count == max_stops) return;
        self.stops[self.stop_count] = id;
        self.stop_count += 1;
    }

    /// Checks the sizes against each other and against the limits of the kernels.
    fn check(self: Config) Error!void {
        const nonzero = self.layers != 0 and self.hidden != 0 and self.ffn != 0 and self.heads != 0 and
            self.kv_heads != 0 and self.head_dim != 0 and self.vocab != 0 and self.context != 0;
        if (!nonzero) return error.Malformed;
        if (self.heads % self.kv_heads != 0) return error.Malformed;
        if (self.head_dim % 2 != 0 or self.head_dim > max_head_dim) return error.Malformed;
        if (!std.math.isFinite(self.norm_eps) or self.norm_eps <= 0) return error.Malformed;
        if (!std.math.isFinite(self.rope.theta) or self.rope.theta <= 0) return error.Malformed;
        if (self.group() > max_group) return error.Malformed;
    }
};

/// Largest head width and group of query heads that the attention has room for on its stack.
pub const max_head_dim = 256;
pub const max_group = 16;

/// What the structure of an architecture fixes. The rest comes from the fields of the config.
const Family = struct {
    architecture: []const u8,
    qk_norm: bool,
};

const families = [_]Family{
    .{ .architecture = "LlamaForCausalLM", .qk_norm = false },
    .{ .architecture = "MistralForCausalLM", .qk_norm = false },
    .{ .architecture = "Qwen3ForCausalLM", .qk_norm = true },
};

/// Keys that a checkpoint carries and that do not change the forward pass.
const ignored = [_][]const u8{
    "_name_or_path",        "architectures",        "attention_dropout",       "bos_token_id",         "eos_token_id",
    "pad_token_id",         "initializer_range",    "model_type",              "pretraining_tp",       "torch_dtype",
    "dtype",                "transformers_version", "unsloth_fixed",           "use_cache",            "output_attentions",
    "output_hidden_states", "return_dict",          "use_return_dict",         "_attn_implementation", "_commit_hash",
    "max_window_layers",    "tokenizer_class",      "auto_map",                "is_llama_config",      "resid_pdrop",
    "embd_pdrop",           "attn_pdrop",           "rope_interleaved",        "head_dim",             "hidden_act",
    "hidden_size",          "intermediate_size",    "max_position_embeddings", "num_attention_heads",  "num_hidden_layers",
    "num_key_value_heads",  "rms_norm_eps",         "rope_scaling",            "rope_theta",           "rope_parameters",
    "tie_word_embeddings",  "vocab_size",           "attention_bias",          "mlp_bias",             "sliding_window",
    "use_sliding_window",   "layer_types",          "partial_rotary_factor",   "quantization_config",
};

/// Whether `json` is the config of an architecture that this code builds.
pub fn isFamily(gpa: std.mem.Allocator, json: []const u8) bool {
    var parsed = std.json.parseFromSlice(Value, gpa, json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const list = parsed.value.object.get("architectures") orelse return false;
    if (list != .array or list.array.items.len != 1 or list.array.items[0] != .string) return false;
    for (families) |f| if (std.mem.eql(u8, f.architecture, list.array.items[0].string)) return true;
    return false;
}

fn isKnown(key: []const u8) bool {
    for (ignored) |name| if (std.mem.eql(u8, name, key)) return true;
    return false;
}

const Object = std.json.ObjectMap;
const Value = std.json.Value;

fn intOf(value: Value) Error!u32 {
    return switch (value) {
        .integer => |n| std.math.cast(u32, n) orelse error.Malformed,
        else => error.Malformed,
    };
}

fn floatOf(value: Value) Error!f32 {
    return switch (value) {
        .integer => |n| @floatFromInt(n),
        .float => |x| @floatCast(x),
        .number_string => |text| std.fmt.parseFloat(f32, text) catch error.Malformed,
        else => error.Malformed,
    };
}

fn needInt(object: Object, key: []const u8) Error!u32 {
    return intOf(object.get(key) orelse return error.MissingField);
}

fn optInt(object: Object, key: []const u8) Error!?u32 {
    const value = object.get(key) orelse return null;
    if (value == .null) return null;
    return try intOf(value);
}

fn optBool(object: Object, key: []const u8, default: bool) Error!bool {
    const value = object.get(key) orelse return default;
    return switch (value) {
        .bool => |b| b,
        .null => default,
        else => error.Malformed,
    };
}

fn idsOf(config: *Config, value: Value) Error!void {
    switch (value) {
        .null => {},
        .integer => config.addStop(try intOf(value)),
        .array => |list| for (list.items) |item| config.addStop(try intOf(item)),
        else => return error.Malformed,
    }
}

fn refuse(diag: *Diagnostic, name: []const u8, err: Error) Error {
    diag.set(name);
    return err;
}

/// The settings of the rope from `rope_scaling` or from `rope_parameters`.
fn ropeOf(object: Object, diag: *Diagnostic) Error!Rope {
    var theta: f32 = 10000.0;
    if (object.get("rope_theta")) |value| theta = try floatOf(value);
    var scaling: Scaling = .none;
    const holder = object.get("rope_parameters") orelse object.get("rope_scaling") orelse return .{ .theta = theta };
    if (holder == .null) return .{ .theta = theta };
    if (holder != .object) return error.Malformed;
    const fields = holder.object;
    if (fields.get("rope_theta")) |value| theta = try floatOf(value);
    const kind_value = fields.get("rope_type") orelse fields.get("type") orelse return .{ .theta = theta };
    if (kind_value != .string) return error.Malformed;
    const kind = kind_value.string;
    if (std.mem.eql(u8, kind, "default")) {
        scaling = .none;
    } else if (std.mem.eql(u8, kind, "llama3")) {
        const get = struct {
            fn float(o: Object, key: []const u8) Error!f32 {
                return floatOf(o.get(key) orelse return error.MissingField);
            }
        };
        const llama3: Llama3 = .{
            .factor = try get.float(fields, "factor"),
            .low_freq_factor = try get.float(fields, "low_freq_factor"),
            .high_freq_factor = try get.float(fields, "high_freq_factor"),
            .original_context = try needInt(fields, "original_max_position_embeddings"),
        };
        if (llama3.factor <= 0 or llama3.high_freq_factor <= llama3.low_freq_factor or llama3.low_freq_factor <= 0 or llama3.original_context == 0)
            return refuse(diag, "rope_scaling", error.Malformed);
        scaling = .{ .llama3 = llama3 };
    } else {
        return refuse(diag, "rope_scaling.rope_type", error.UnsupportedField);
    }
    var keys = fields.iterator();
    while (keys.next()) |entry| {
        const name = entry.key_ptr.*;
        const allowed = [_][]const u8{ "rope_type", "type", "rope_theta", "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings" };
        for (allowed) |a| {
            if (std.mem.eql(u8, a, name)) break;
        } else return refuse(diag, name, error.UnknownField);
    }
    return .{ .theta = theta, .scaling = scaling };
}

/// Reads `config.json`. `generation` is the text of `generation_config.json` when the checkpoint
/// has one: its stop ids and sampling values win over those of the config.
pub fn fromJson(gpa: std.mem.Allocator, json: []const u8, generation: ?[]const u8, diag: *Diagnostic) Error!Config {
    var parsed = std.json.parseFromSlice(Value, gpa, json, .{}) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.Malformed,
    };
    defer parsed.deinit();
    if (parsed.value != .object) return error.Malformed;
    const object = parsed.value.object;

    const architectures = object.get("architectures") orelse return error.MissingField;
    if (architectures != .array or architectures.array.items.len != 1 or architectures.array.items[0] != .string) return error.Malformed;
    const architecture = architectures.array.items[0].string;
    const family = for (families) |f| {
        if (std.mem.eql(u8, f.architecture, architecture)) break f;
    } else return refuse(diag, architecture, error.UnsupportedArchitecture);

    var keys = object.iterator();
    while (keys.next()) |entry| {
        if (!isKnown(entry.key_ptr.*)) return refuse(diag, entry.key_ptr.*, error.UnknownField);
    }
    if (object.get("quantization_config")) |value| if (value != .null) return refuse(diag, "quantization_config", error.UnsupportedField);
    if (object.get("hidden_act")) |value| {
        if (value != .string or !std.mem.eql(u8, value.string, "silu")) return refuse(diag, "hidden_act", error.UnsupportedField);
    }
    if (try optBool(object, "mlp_bias", false)) return refuse(diag, "mlp_bias", error.UnsupportedField);
    if (object.get("partial_rotary_factor")) |value| {
        if (try floatOf(value) != 1.0) return refuse(diag, "partial_rotary_factor", error.UnsupportedField);
    }
    if (try optBool(object, "rope_interleaved", false)) return refuse(diag, "rope_interleaved", error.UnsupportedField);

    const context = try needInt(object, "max_position_embeddings");
    // A window that is shorter than the context changes which keys a query reads.
    const sliding_on = try optBool(object, "use_sliding_window", true);
    if (sliding_on) if (try optInt(object, "sliding_window")) |window| {
        if (window < context) return refuse(diag, "sliding_window", error.UnsupportedField);
    };
    if (object.get("layer_types")) |value| {
        if (value != .array) return error.Malformed;
        for (value.array.items) |item| {
            if (item != .string or !std.mem.eql(u8, item.string, "full_attention")) return refuse(diag, "layer_types", error.UnsupportedField);
        }
    }

    const heads = try needInt(object, "num_attention_heads");
    const hidden = try needInt(object, "hidden_size");
    if (heads == 0) return error.Malformed;
    const head_dim = (try optInt(object, "head_dim")) orelse blk: {
        if (hidden % heads != 0) return error.Malformed;
        break :blk hidden / heads;
    };
    const attention_bias = try optBool(object, "attention_bias", false);

    var config: Config = .{
        .layers = try needInt(object, "num_hidden_layers"),
        .hidden = hidden,
        .ffn = try needInt(object, "intermediate_size"),
        .heads = heads,
        .kv_heads = (try optInt(object, "num_key_value_heads")) orelse heads,
        .head_dim = head_dim,
        .vocab = try needInt(object, "vocab_size"),
        .norm_eps = if (object.get("rms_norm_eps")) |value| try floatOf(value) else return error.MissingField,
        .rope = try ropeOf(object, diag),
        .tied = try optBool(object, "tie_word_embeddings", false),
        .qkv_bias = attention_bias,
        .o_bias = attention_bias,
        .qk_norm = family.qk_norm,
        .source = .hugging_face,
        .context = context,
        .bos = try optInt(object, "bos_token_id"),
    };
    if (object.get("eos_token_id")) |value| try idsOf(&config, value);

    if (generation) |text| {
        var gen = std.json.parseFromSlice(Value, gpa, text, .{}) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => error.Malformed,
        };
        defer gen.deinit();
        if (gen.value != .object) return error.Malformed;
        if (gen.value.object.get("eos_token_id")) |value| {
            config.stop_count = 0;
            try idsOf(&config, value);
            if (object.get("eos_token_id")) |own| try idsOf(&config, own);
        }
        if (try optBool(gen.value.object, "do_sample", false)) {
            if (gen.value.object.get("temperature")) |value| config.temperature = try floatOf(value);
            if (gen.value.object.get("top_p")) |value| config.top_p = try floatOf(value);
            if (try optInt(gen.value.object, "top_k")) |k| config.top_k = k;
        }
    }
    try config.check();
    return config;
}

/// The tensor names and the metadata keys of llama.cpp. `arch` is `general.architecture`.
fn metaKey(buffer: []u8, arch: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buffer, "{s}.{s}", .{ arch, suffix }) catch unreachable;
}

fn metaInt(store: *const Store, arch: []const u8, suffix: []const u8) Error!u32 {
    var buffer: [96]u8 = undefined;
    const value = store.metadata(metaKey(&buffer, arch, suffix)) orelse return error.MissingField;
    return std.math.cast(u32, value.asU64() orelse return error.Malformed) orelse error.Malformed;
}

fn metaOptInt(store: *const Store, arch: []const u8, suffix: []const u8) Error!?u32 {
    var buffer: [96]u8 = undefined;
    const value = store.metadata(metaKey(&buffer, arch, suffix)) orelse return null;
    return std.math.cast(u32, value.asU64() orelse return error.Malformed) orelse error.Malformed;
}

fn metaFloat(store: *const Store, arch: []const u8, suffix: []const u8) Error!?f32 {
    var buffer: [96]u8 = undefined;
    const value = store.metadata(metaKey(&buffer, arch, suffix)) orelse return null;
    return @floatCast(value.asF64() orelse return error.Malformed);
}

/// Whether a file holds a model that `fromStore` reads.
pub fn matches(store: *const Store) bool {
    const arch = (store.metadata("general.architecture") orelse return false).asString() orelse return false;
    return archKnown(arch);
}

fn archKnown(arch: []const u8) bool {
    return std.mem.eql(u8, arch, "llama") or std.mem.eql(u8, arch, "qwen3");
}

/// Reads the metadata of a GGUF file. A GGUF file of a Llama model holds query and key rows that
/// llama.cpp permuted, and the pairing follows from that.
pub fn fromStore(store: *const Store, diag: *Diagnostic) Error!Config {
    const arch = (store.metadata("general.architecture") orelse return error.MissingField).asString() orelse return error.Malformed;
    if (!archKnown(arch)) return refuse(diag, arch, error.UnsupportedArchitecture);
    const is_llama = std.mem.eql(u8, arch, "llama");

    const heads = try metaInt(store, arch, "attention.head_count");
    const hidden = try metaInt(store, arch, "embedding_length");
    if (heads == 0) return error.Malformed;
    const head_dim = (try metaOptInt(store, arch, "attention.key_length")) orelse blk: {
        if (hidden % heads != 0) return error.Malformed;
        break :blk hidden / heads;
    };
    if (try metaOptInt(store, arch, "rope.dimension_count")) |dim| {
        if (dim != head_dim) return refuse(diag, "rope.dimension_count", error.UnsupportedField);
    }
    var buffer: [96]u8 = undefined;
    if (store.metadata(metaKey(&buffer, arch, "attention.sliding_window"))) |value| {
        const window = value.asU64() orelse return error.Malformed;
        const context = try metaInt(store, arch, "context_length");
        if (window != 0 and window < context) return refuse(diag, "attention.sliding_window", error.UnsupportedField);
    }
    if (store.metadata(metaKey(&buffer, arch, "rope.scaling.type"))) |value| {
        const kind = value.asString() orelse return error.Malformed;
        if (!std.mem.eql(u8, kind, "none")) return refuse(diag, "rope.scaling.type", error.UnsupportedField);
    }
    for ([_][]const u8{ "attention.logit_softcapping", "final_logit_softcapping", "expert_count", "attention.scale", "logit_scale", "residual_scale", "embedding_scale" }) |name| {
        if (store.metadata(metaKey(&buffer, arch, name))) |_| return refuse(diag, name, error.UnsupportedField);
    }

    const tokens = store.metadata("tokenizer.ggml.tokens") orelse return error.MissingField;
    const vocab = std.math.cast(u32, (tokens.asArray() orelse return error.Malformed).count) orelse return error.Malformed;

    var config: Config = .{
        .layers = try metaInt(store, arch, "block_count"),
        .hidden = hidden,
        .ffn = try metaInt(store, arch, "feed_forward_length"),
        .heads = heads,
        .kv_heads = (try metaOptInt(store, arch, "attention.head_count_kv")) orelse heads,
        .head_dim = head_dim,
        .vocab = vocab,
        .norm_eps = (try metaFloat(store, arch, "attention.layer_norm_rms_epsilon")) orelse return error.MissingField,
        .rope = .{
            .theta = (try metaFloat(store, arch, "rope.freq_base")) orelse 10000.0,
            .scaling = if (store.tensorByName("rope_freqs.weight")) |_| .factors else |_| .none,
            .pairing = if (is_llama) .interleaved else .half,
        },
        .tied = if (store.tensorByName("output.weight")) |_| false else |_| true,
        .qkv_bias = if (store.tensorByName("blk.0.attn_q.bias")) |_| true else |_| false,
        .o_bias = if (store.tensorByName("blk.0.attn_output.bias")) |_| true else |_| false,
        .qk_norm = if (store.tensorByName("blk.0.attn_q_norm.weight")) |_| true else |_| false,
        .source = .gguf,
        .context = try metaInt(store, arch, "context_length"),
        .bos = if (store.metadata("tokenizer.ggml.bos_token_id")) |value| std.math.cast(u32, value.asU64() orelse return error.Malformed) else null,
    };
    for ([_][]const u8{ "tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id" }) |name| {
        if (store.metadata(name)) |value| {
            config.addStop(std.math.cast(u32, value.asU64() orelse return error.Malformed) orelse return error.Malformed);
        }
    }
    try config.check();
    return config;
}

test "a Llama 3.1 config gives its sizes, its rope and its stop ids" {
    const json =
        \\{"architectures":["LlamaForCausalLM"],"attention_bias":false,"bos_token_id":128000,"eos_token_id":128009,
        \\"head_dim":128,"hidden_act":"silu","hidden_size":4096,"intermediate_size":14336,"max_position_embeddings":131072,
        \\"mlp_bias":false,"model_type":"llama","num_attention_heads":32,"num_hidden_layers":32,"num_key_value_heads":8,
        \\"pretraining_tp":1,"rms_norm_eps":1e-05,"rope_scaling":{"factor":8.0,"high_freq_factor":4.0,"low_freq_factor":1.0,
        \\"original_max_position_embeddings":8192,"rope_type":"llama3"},"rope_theta":500000.0,"tie_word_embeddings":false,
        \\"torch_dtype":"bfloat16","use_cache":true,"vocab_size":128256}
    ;
    const generation =
        \\{"bos_token_id":128000,"do_sample":true,"eos_token_id":[128001,128008,128009],"temperature":0.6,"top_p":0.9}
    ;
    var diag: Diagnostic = .{};
    const c = try fromJson(std.testing.allocator, json, generation, &diag);
    try std.testing.expectEqual(@as(u32, 32), c.layers);
    try std.testing.expectEqual(@as(u32, 8), c.kv_heads);
    try std.testing.expectEqual(@as(u32, 4), c.group());
    try std.testing.expectEqual(@as(usize, 1024), c.kvWidth());
    try std.testing.expectEqual(@as(f32, 500000.0), c.rope.theta);
    try std.testing.expectEqual(@as(f32, 8.0), c.rope.scaling.llama3.factor);
    try std.testing.expectEqual(@as(u32, 8192), c.rope.scaling.llama3.original_context);
    try std.testing.expectEqualSlices(u32, &.{ 128001, 128008, 128009 }, c.stopIds());
    try std.testing.expectEqual(@as(?f32, 0.6), c.temperature);
    try std.testing.expect(!c.tied and !c.qk_norm and !c.qkv_bias);
}

test "a field that changes the math is refused and named" {
    const base =
        \\{"architectures":["@ARCH@"],"hidden_size":64,"intermediate_size":128,"max_position_embeddings":2048,
        \\"num_attention_heads":4,"num_hidden_layers":2,"rms_norm_eps":1e-5,"vocab_size":100@EXTRA@}
    ;
    const cases = [_]struct { arch: []const u8, extra: []const u8, err: Error, field: []const u8 }{
        .{ .arch = "LlamaForCausalLM", .extra = ",\"sliding_window\":512", .err = error.UnsupportedField, .field = "sliding_window" },
        .{ .arch = "MistralForCausalLM", .extra = ",\"sliding_window\":512", .err = error.UnsupportedField, .field = "sliding_window" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"hidden_act\":\"gelu\"", .err = error.UnsupportedField, .field = "hidden_act" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"rope_scaling\":{\"type\":\"yarn\",\"factor\":4.0}", .err = error.UnsupportedField, .field = "rope_scaling.rope_type" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"mlp_bias\":true", .err = error.UnsupportedField, .field = "mlp_bias" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"attn_logit_softcapping\":50.0", .err = error.UnknownField, .field = "attn_logit_softcapping" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"num_local_experts\":8", .err = error.UnknownField, .field = "num_local_experts" },
        .{ .arch = "GemmaForCausalLM", .extra = "", .err = error.UnsupportedArchitecture, .field = "GemmaForCausalLM" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"partial_rotary_factor\":0.5", .err = error.UnsupportedField, .field = "partial_rotary_factor" },
        .{ .arch = "LlamaForCausalLM", .extra = ",\"layer_types\":[\"full_attention\",\"sliding_attention\"]", .err = error.UnsupportedField, .field = "layer_types" },
    };
    for (cases) |case| {
        const with_arch = try std.mem.replaceOwned(u8, std.testing.allocator, base, "@ARCH@", case.arch);
        defer std.testing.allocator.free(with_arch);
        const text = try std.mem.replaceOwned(u8, std.testing.allocator, with_arch, "@EXTRA@", case.extra);
        defer std.testing.allocator.free(text);
        var diag: Diagnostic = .{};
        try std.testing.expectError(case.err, fromJson(std.testing.allocator, text, null, &diag));
        try std.testing.expectEqualStrings(case.field, diag.field());
    }
}

test "a sliding window as long as the context does nothing" {
    const json =
        \\{"architectures":["Qwen3ForCausalLM"],"hidden_size":64,"intermediate_size":128,"max_position_embeddings":2048,
        \\"num_attention_heads":4,"num_hidden_layers":2,"rms_norm_eps":1e-5,"vocab_size":100,"head_dim":32,
        \\"sliding_window":4096,"use_sliding_window":false,"tie_word_embeddings":true,"eos_token_id":[5,6]}
    ;
    var diag: Diagnostic = .{};
    const c = try fromJson(std.testing.allocator, json, null, &diag);
    try std.testing.expect(c.qk_norm and c.tied);
    try std.testing.expectEqual(@as(u32, 32), c.head_dim);
    try std.testing.expectEqual(@as(usize, 128), c.qWidth());
    try std.testing.expectEqual(@as(u32, 4), c.kv_heads);
    try std.testing.expectEqualSlices(u32, &.{ 5, 6 }, c.stopIds());
}

test "sizes that do not fit are malformed" {
    const json =
        \\{"architectures":["LlamaForCausalLM"],"hidden_size":64,"intermediate_size":128,"max_position_embeddings":2048,
        \\"num_attention_heads":4,"num_key_value_heads":3,"num_hidden_layers":2,"rms_norm_eps":1e-5,"vocab_size":100}
    ;
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.Malformed, fromJson(std.testing.allocator, json, null, &diag));
}
