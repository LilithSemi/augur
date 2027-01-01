//! Binds the tensors of a DeepSeek V4.1 Flash checkpoint to weight structs for each layer.
//! Matrices stay borrowed from the `Store`. Vectors are copied to `f32`.

const std = @import("std");
const augur_weights = @import("augur-weights");
const low_bit = @import("host_low_bit.zig");
const mhc = @import("mhc.zig");
const config_mod = @import("DeepseekConfig.zig");
const Context = @import("Context.zig").Context;
const quant = augur_weights.quant;
const Store = augur_weights.Store;
const Tensor = augur_weights.Tensor;
const DeepseekConfig = config_mod.DeepseekConfig;

pub const Error = augur_weights.Error || error{MissingTensor};

const streams = config_mod.streams;

pub const Attention = struct {
    q_a: Tensor,
    q_norm: []const f32,
    q_b: Tensor,
    kv: Tensor,
    kv_norm: []const f32,
    /// One matrix for each group of heads.
    o_a: []const Tensor,
    o_b: Tensor,
    /// A score for each head that competes with those of the entries and adds no value.
    sinks: []const f32,
    compressor: ?Compressor,
    index: ?Index,
};

/// Joins the tokens of a group into one entry.
pub const Compressor = struct {
    kv: Tensor,
    /// Null when each token is its own group.
    gate: ?Tensor,
    norm: []const f32,
    index_key: Tensor,
    index_norm: []const f32,
};

pub const Index = struct {
    query: Tensor,
    weights: Tensor,
};

pub const Expert = struct { gate: Tensor, up: Tensor, down: Tensor };

pub const Moe = struct {
    router: Tensor,
    bias: []const f32,
    shared: Expert,
    experts: []const Expert,
    /// The same experts in the form of `host_low_bit.packRows`, when there is memory for that.
    planes: ?[]const Planes = null,
};

/// Null stands for a matrix that stays as the file has it.
pub const Planes = struct { gate: ?[]const u8, up: ?[]const u8, down: ?[]const u8 };

pub const Engram = struct {
    /// One row for each hash.
    table: Tensor,
    kv: Tensor,
    /// `[stream][hidden]`
    gate: []const f32,
};

pub const Layer = struct {
    attention_norm: []const f32,
    attention_mix: mhc.Weights,
    attention: Attention,
    ffn_norm: []const f32,
    ffn_mix: mhc.Weights,
    moe: Moe,
    engram: ?Engram,
};

pub const Model = struct {
    arena: std.heap.ArenaAllocator,
    embedding: Tensor,
    layers: []Layer,
    norm: []const f32,
    head: Tensor,

    /// Unpacks the IQ1_S experts of every layer into memory, about 1.5 times their size in the
    /// file. Returns the bytes that takes.
    pub fn unpack(self: *Model, exec: *const Context) error{OutOfMemory}!usize {
        var total: usize = 0;
        for (self.layers) |*layer| {
            const planes = try unpackExperts(self.arena.allocator(), exec, layer.moe.experts);
            layer.moe.planes = planes;
            for (planes) |p| for ([_]?[]const u8{ p.gate, p.up, p.down }) |part| {
                total += if (part) |bytes| bytes.len else 0;
            };
        }
        return total;
    }

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub fn load(gpa: std.mem.Allocator, store: *const Store, config: *const DeepseekConfig) Error!Model {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const binder: Binder = .{ .store = store, .arena = arena.allocator() };
    const hidden: u64 = config.hidden;

    const layers = try binder.arena.alloc(Layer, config.layers);
    for (layers, 0..) |*layer, i| layer.* = try binder.at(i).layer(config);
    return .{
        .embedding = try binder.matrix("token_embd.weight", &.{ config.vocab, hidden }),
        .layers = layers,
        .norm = try binder.vector("output_norm.weight", &.{hidden}),
        .head = try binder.matrix("output.weight", &.{ config.vocab, hidden }),
        .arena = arena,
    };
}

/// `gpa` keeps the result, which has no owner that frees its parts.
pub fn unpackExperts(gpa: std.mem.Allocator, exec: *const Context, experts: []const Expert) error{OutOfMemory}![]const Planes {
    const out = try gpa.alloc(Planes, experts.len);
    const work = try gpa.alloc([3]Unpacking, experts.len);
    defer gpa.free(work);
    for (out, work, experts) |*planes, *jobs, *e| {
        for (jobs, [_]Tensor{ e.gate, e.up, e.down }) |*job, t| {
            job.* = .{ .from = &.{}, .to = &.{} };
            if (t.quant != .iq1_s or t.dims[0] % 4 != 0 or t.dims[1] % 256 != 0) continue;
            const blocks: usize = @intCast(t.dims[0] * t.dims[1] / 1024);
            job.* = .{ .from = t.data, .to = try gpa.alloc(u8, blocks * low_bit.packed_block), .rows = @intCast(t.dims[0]) };
        }
        planes.* = .{ .gate = jobs[0].result(), .up = jobs[1].result(), .down = jobs[2].result() };
    }
    exec.run(experts.len, exec.workers(), work.ptr, Unpacking.run);
    return out;
}

const Unpacking = struct {
    from: []const u8,
    to: []u8,
    rows: usize = 0,

    fn result(self: Unpacking) ?[]const u8 {
        return if (self.rows == 0) null else self.to;
    }

    fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const all: [*]const [3]Unpacking = @ptrCast(@alignCast(ctx));
        for (all[first..last]) |jobs| for (jobs) |job| {
            const groups = job.rows / 4;
            for (0..groups) |i| {
                const from = job.from.len / groups;
                const to = job.to.len / groups;
                low_bit.packRows(job.to[i * to ..][0..to], job.from[i * from ..][0..from]);
            }
        };
    }
};

const Binder = struct {
    store: *const Store,
    arena: std.mem.Allocator,
    index: ?usize = null,

    fn at(self: Binder, index: usize) Binder {
        return .{ .store = self.store, .arena = self.arena, .index = index };
    }

    fn matrix(self: Binder, name: []const u8, want: []const u64) Error!Tensor {
        var buffer: [96]u8 = undefined;
        const full = if (self.index) |i| std.fmt.bufPrint(&buffer, "blk.{d}.{s}", .{ i, name }) catch return error.Malformed else name;
        const t = self.store.tensorByName(full) catch |err| return switch (err) {
            error.TensorNotFound => error.MissingTensor,
            else => |other| other,
        };
        if (!std.mem.eql(u64, t.dims, want)) return error.Malformed;
        return t;
    }

    fn vector(self: Binder, name: []const u8, want: []const u64) Error![]const f32 {
        const t = try self.matrix(name, want);
        const out = try self.arena.alloc(f32, @intCast(try t.elementCount()));
        try quant.dequantize(t.quant, t.data, out);
        return out;
    }

    /// Cuts a tensor into `parts` matrices of `rows` by `cols` that follow each other.
    fn split(self: Binder, whole: Tensor, parts: usize, rows: u64, cols: u64) Error![]const Tensor {
        const dims = try self.arena.dupe(u64, &.{ rows, cols });
        const size: usize = @intCast(try quant.rowBytes(whole.quant, cols) * rows);
        if (whole.data.len < parts * size) return error.Malformed;
        const out = try self.arena.alloc(Tensor, parts);
        for (out, 0..) |*t, i| t.* = .{ .name = whole.name, .dims = dims, .quant = whole.quant, .data = whole.data[i * size ..][0..size] };
        return out;
    }

    fn mix(self: Binder, comptime which: []const u8, hidden: u64) Error!mhc.Weights {
        const width = streams * (streams + 2);
        return .{
            .fn_w = try self.matrix("hc_" ++ which ++ "_fn.weight", &.{ width, streams * hidden }),
            .hc_scale = try self.vector("hc_" ++ which ++ "_scale.weight", &.{3}),
            .hc_base = try self.vector("hc_" ++ which ++ "_base.weight", &.{width}),
        };
    }

    fn layer(self: Binder, config: *const DeepseekConfig) Error!Layer {
        const hidden: u64 = config.hidden;
        return .{
            .attention_norm = try self.vector("attn_norm.weight", &.{hidden}),
            .attention_mix = try self.mix("attn", hidden),
            .attention = try self.attention(config),
            .ffn_norm = try self.vector("ffn_norm.weight", &.{hidden}),
            .ffn_mix = try self.mix("ffn", hidden),
            .moe = try self.moe(config),
            .engram = try self.engram(config),
        };
    }

    fn attention(self: Binder, config: *const DeepseekConfig) Error!Attention {
        const i = self.index.?;
        const hidden: u64 = config.hidden;
        const dim: u64 = config.head_dim;
        const all = config.heads * dim;
        const reduced = @as(u64, config.o_groups) * config.o_rank;
        const o_a = try self.matrix("attn_output_a.weight", &.{ reduced, all / config.o_groups });

        const compressor: ?Compressor = if (config.writesEntries(i)) .{
            .kv = try self.matrix("attn_compressor_kv.weight", &.{ dim, hidden }),
            .gate = if (config.ratios[i] > 1) try self.matrix("attn_compressor_gate.weight", &.{ dim, hidden }) else null,
            .norm = try self.vector("attn_compressor_norm.weight", &.{dim}),
            .index_key = try self.matrix("indexer.attn_k.weight", &.{ config.index_dim, dim }),
            .index_norm = try self.vector("indexer.k_norm.weight", &.{config.index_dim}),
        } else null;
        const index: ?Index = if (config.picks(i)) .{
            .query = try self.matrix("indexer.attn_q_b.weight", &.{ @as(u64, config.index_heads) * config.index_dim, config.q_rank }),
            .weights = try self.matrix("indexer.proj.weight", &.{ config.index_heads, hidden }),
        } else null;

        return .{
            .q_a = try self.matrix("attn_q_a.weight", &.{ config.q_rank, hidden }),
            .q_norm = try self.vector("attn_q_a_norm.weight", &.{config.q_rank}),
            .q_b = try self.matrix("attn_q_b.weight", &.{ all, config.q_rank }),
            .kv = try self.matrix("attn_kv.weight", &.{ dim, hidden }),
            .kv_norm = try self.vector("attn_kv_a_norm.weight", &.{dim}),
            .o_a = try self.split(o_a, config.o_groups, config.o_rank, all / config.o_groups),
            .o_b = try self.matrix("attn_output_b.weight", &.{ hidden, reduced }),
            .sinks = try self.vector("attn_sinks.weight", &.{config.heads}),
            .compressor = compressor,
            .index = index,
        };
    }

    fn moe(self: Binder, config: *const DeepseekConfig) Error!Moe {
        const hidden: u64 = config.hidden;
        const width: u64 = config.moe.width;
        const count = config.moe.experts;
        const gates = try self.split(try self.matrix("ffn_gate_exps.weight", &.{ count, width, hidden }), count, width, hidden);
        const ups = try self.split(try self.matrix("ffn_up_exps.weight", &.{ count, width, hidden }), count, width, hidden);
        const downs = try self.split(try self.matrix("ffn_down_exps.weight", &.{ count, hidden, width }), count, hidden, width);
        const experts = try self.arena.alloc(Expert, count);
        for (experts, gates, ups, downs) |*e, gate, up, down| e.* = .{ .gate = gate, .up = up, .down = down };
        return .{
            .router = try self.matrix("ffn_gate_inp.weight", &.{ count, hidden }),
            .bias = try self.vector("exp_probs_b.bias", &.{count}),
            .shared = .{
                .gate = try self.matrix("ffn_gate_shexp.weight", &.{ width, hidden }),
                .up = try self.matrix("ffn_up_shexp.weight", &.{ width, hidden }),
                .down = try self.matrix("ffn_down_shexp.weight", &.{ hidden, width }),
            },
            .experts = experts,
        };
    }

    fn engram(self: Binder, config: *const DeepseekConfig) Error!?Engram {
        const e = config.engram;
        const slot = std.mem.indexOfScalar(u32, e.layers, @intCast(self.index.?)) orelse return null;
        const hidden: u64 = config.hidden;
        const last = (slot + 1) * e.columns() - 1;
        const rows = std.math.add(u64, e.offsets[last], e.primes[last]) catch return error.Malformed;
        return .{
            .table = try self.matrix("engram_embd.weight", &.{ rows, e.dim }),
            .kv = try self.matrix("engram_kv.weight", &.{ (streams + 1) * hidden, e.columns() * e.dim }),
            .gate = try self.vector("engram_gate.weight", &.{ streams, hidden }),
        };
    }
};
