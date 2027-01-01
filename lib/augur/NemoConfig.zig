const std = @import("std");

pub const Error = error{ MissingField, Malformed, UnknownSublayer, PatternLength, OutOfMemory };

pub const Sublayer = enum { gdp, sparse_attn, moe, dense };

pub const kind_count = std.enums.values(Sublayer).len;

pub const Gdp = struct {
    n_qk_heads: u32,
    n_v_heads: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    conv_kernel_size: u32,
    num_householder: u32,
};

pub const Moe = struct {
    num_experts: u32,
    num_experts_per_tok: u32,
    num_shared_experts: u32,
    expert_hidden_dim: u32,
    expert_latent_dim: u32,
    routed_scale: f32,
};

pub const Dsa = struct {
    topk: u32,
    n_heads: u32,
    head_dim: u32,
};

pub const Mtp = struct {
    n_layers: u32,
    depth: u32,
};

pub const NemoConfig = struct {
    allocator: std.mem.Allocator,
    n_layers: u32,
    dim: u32,
    ffn_hidden_dim: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    vocab_size: u32,
    norm_eps: f32,
    gdp: Gdp,
    moe: Moe,
    dsa: Dsa,
    mtp: Mtp,
    kinds: []Sublayer,
    checkpoint_layer: []u32,
    by_kind: []u32,
    kind_offsets: [kind_count + 1]u32,

    pub fn fromParams(allocator: std.mem.Allocator, json: []const u8) Error!NemoConfig {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, json, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.Malformed,
        };
        defer parsed.deinit();

        const root = try asObject(parsed.value);
        const gdp = try section(root, "gdp");
        const moe = try section(root, "moe");
        const dsa = try section(root, "dsa");
        const mtp = try section(root, "mtp");

        const n_layers = try uintField(root, "n_layers");
        const pattern = try stringField(root, "hybrid_layer_pattern");

        const kinds = try parseKinds(allocator, pattern, n_layers);
        errdefer allocator.free(kinds);
        const checkpoint_layer = try checkpointLayers(allocator, kinds);
        errdefer allocator.free(checkpoint_layer);
        const grouped = try groupByKind(allocator, kinds);
        errdefer allocator.free(grouped.by_kind);

        return .{
            .allocator = allocator,
            .n_layers = n_layers,
            .dim = try uintField(root, "dim"),
            .ffn_hidden_dim = try uintField(root, "hidden_dim"),
            .n_heads = try uintField(root, "n_heads"),
            .n_kv_heads = try uintField(root, "n_kv_heads"),
            .head_dim = try uintField(root, "head_dim"),
            .vocab_size = try uintField(root, "vocab_size"),
            .norm_eps = try floatField(root, "norm_eps"),
            .gdp = .{
                .n_qk_heads = try uintField(gdp, "n_qk_heads"),
                .n_v_heads = try uintField(gdp, "n_v_heads"),
                .qk_head_dim = try uintField(gdp, "qk_head_dim"),
                .v_head_dim = try uintField(gdp, "v_head_dim"),
                .conv_kernel_size = try uintField(gdp, "conv_kernel_size"),
                .num_householder = try uintField(gdp, "num_householder"),
            },
            .moe = .{
                .num_experts = try uintField(moe, "num_experts"),
                .num_experts_per_tok = try uintField(moe, "num_experts_per_tok"),
                .num_shared_experts = try uintField(moe, "num_shared_experts"),
                .expert_hidden_dim = try uintField(moe, "expert_hidden_dim"),
                .expert_latent_dim = try uintField(moe, "expert_latent_dim"),
                .routed_scale = try floatField(moe, "routed_scale"),
            },
            .dsa = .{
                .topk = try uintField(dsa, "topk"),
                .n_heads = try uintField(dsa, "n_heads"),
                .head_dim = try uintField(dsa, "head_dim"),
            },
            .mtp = .{
                .n_layers = try uintField(mtp, "n_layers"),
                .depth = try uintField(mtp, "depth"),
            },
            .kinds = kinds,
            .checkpoint_layer = checkpoint_layer,
            .by_kind = grouped.by_kind,
            .kind_offsets = grouped.offsets,
        };
    }

    /// Whether `json` is the `params.json` of a Nemo checkpoint. It names the sublayer pattern.
    pub fn isParams(json: []const u8) bool {
        return std.mem.indexOf(u8, json, "\"hybrid_layer_pattern\"") != null;
    }

    pub fn deinit(self: *NemoConfig) void {
        self.allocator.free(self.kinds);
        self.allocator.free(self.checkpoint_layer);
        self.allocator.free(self.by_kind);
    }

    pub fn indicesOf(self: NemoConfig, kind: Sublayer) []const u32 {
        const k: usize = @backingInt(kind);
        return self.by_kind[self.kind_offsets[k]..self.kind_offsets[k + 1]];
    }
};

const Grouped = struct {
    by_kind: []u32,
    offsets: [kind_count + 1]u32,
};

fn parseKinds(allocator: std.mem.Allocator, pattern: []const u8, n_layers: u32) Error![]Sublayer {
    if (pattern.len != n_layers) return error.PatternLength;
    const kinds = try allocator.alloc(Sublayer, pattern.len);
    errdefer allocator.free(kinds);
    for (pattern, kinds) |letter, *kind| {
        kind.* = switch (letter) {
            'M' => .gdp,
            '*' => .sparse_attn,
            'E' => .moe,
            '-' => .dense,
            else => return error.UnknownSublayer,
        };
    }
    return kinds;
}

// A MoE sublayer keeps its tensors under the mixer that precedes it.
fn checkpointLayers(allocator: std.mem.Allocator, kinds: []const Sublayer) Error![]u32 {
    const out = try allocator.alloc(u32, kinds.len);
    errdefer allocator.free(out);
    for (kinds, out, 0..) |kind, *layer, i| {
        layer.* = switch (kind) {
            .moe => blk: {
                if (i == 0 or !isMixer(kinds[i - 1])) return error.Malformed;
                break :blk @intCast(i - 1);
            },
            else => @intCast(i),
        };
    }
    return out;
}

fn isMixer(kind: Sublayer) bool {
    return kind == .gdp or kind == .sparse_attn;
}

fn groupByKind(allocator: std.mem.Allocator, kinds: []const Sublayer) Error!Grouped {
    var counts: [kind_count]u32 = @splat(0);
    for (kinds) |kind| counts[@backingInt(kind)] += 1;
    var offsets: [kind_count + 1]u32 = undefined;
    offsets[0] = 0;
    for (counts, 1..) |count, i| offsets[i] = offsets[i - 1] + count;

    const by_kind = try allocator.alloc(u32, kinds.len);
    errdefer allocator.free(by_kind);
    var cursor = offsets;
    for (kinds, 0..) |kind, i| {
        const k = @backingInt(kind);
        by_kind[cursor[k]] = @intCast(i);
        cursor[k] += 1;
    }
    return .{ .by_kind = by_kind, .offsets = offsets };
}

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

fn stringField(obj: std.json.ObjectMap, name: []const u8) Error![]const u8 {
    return switch (try field(obj, name)) {
        .string => |s| s,
        else => error.Malformed,
    };
}
