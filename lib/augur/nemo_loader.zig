//! Binds the tensors of a Mistral 5 Nano checkpoint to per sublayer weight structs. Matrices
//! stay borrowed from the `Store` mapping. Vectors are copied to `f32` because BF16 data
//! offsets in a safetensors file are not aligned. `load` skips the multi-token prediction tensors,
//! `loadMtp` binds them, and the vision tensors are not loaded.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Store = augur_weights.Store;
const Tensor = augur_weights.Tensor;
const quant = augur_weights.quant;
const Mxfp4 = augur_weights.Mxfp4;
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Sublayer = @import("NemoConfig.zig").Sublayer;
const jit = @import("jit.zig");
const Compute = jit.Compute;
const Need = jit.Need;
const SlabPlan = jit.SlabPlan;
const Context = @import("Context.zig").Context;
const dense_quant = @import("dense_quant.zig");
const gpu_dot = @import("gpu_dot.zig");

pub const Error = augur_weights.Error || error{MissingTensor};

/// Number of residual streams, fixed by the checkpoint.
pub const streams = 3;

/// The three per stream logits of one hyper connection around a mixer or a feed forward.
pub const Connection = struct {
    read: [streams]f32,
    write: [streams]f32,
    retention: [streams]f32,
};

pub const Indexer = struct {
    wq_b: Tensor,
    wk: Tensor,
    weights_proj: Tensor,
    q_input_norm_weight: []const f32,
    q_input_norm_bias: []const f32,
    k_norm_weight: []const f32,
    k_norm_bias: []const f32,
};

pub const GdpWeights = struct {
    attention_norm: []const f32,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    wo_gate: Tensor,
    w_beta: Tensor,
    w_decay: Tensor,
    a_log: []const f32,
    dt_bias: []const f32,
    q_conv: []const f32,
    k_conv: []const f32,
    v_conv: []const f32,
    o_norm: []const f32,
    connection: Connection,
};

pub const SparseWeights = struct {
    attention_norm: []const f32,
    wq: Tensor,
    wk: Tensor,
    wv: Tensor,
    wo: Tensor,
    indexer: Indexer,
    connection: Connection,
};

pub const MoeWeights = struct {
    /// Checkpoint layer that stores these tensors and the experts.
    checkpoint_layer: u32,
    ffn_norm: []const f32,
    connection: Connection,
    gate: Tensor,
    router_biases: []const f32,
    down_proj: Tensor,
    up_proj: Tensor,
    routed_norm: []const f32,
    shortcut_pre_norm: []const f32,
    shortcut_reader: [streams]f32,
    shared_w1: Tensor,
    shared_w2: Tensor,
};

pub const DenseWeights = struct {
    ffn_norm: []const f32,
    connection: Connection,
    w1: Tensor,
    w2: Tensor,
};

pub const NemoModel = struct {
    arena: std.heap.ArenaAllocator,
    store: *const Store,
    num_experts: u32,
    tok_embeddings: Tensor,
    norm: []const f32,
    readout_logit: [streams]f32,
    output: Tensor,
    /// Each slice follows the order of `NemoConfig.indicesOf` for its kind.
    gdp: []GdpWeights,
    sparse: []SparseWeights,
    moe: []MoeWeights,
    dense: []DenseWeights,
    /// For every sublayer position, its index inside the slice of its kind.
    slot_of: []const u32,
    /// Names of every tensor bound by `load`, expert tensors excluded.
    claimed: []const []const u8,
    /// Copy of the per token matrices made by `placeResident`, owned by the model.
    resident: ?[]align(std.heap.page_size_min) u8 = null,
    /// Memory of the q8_0 copies made by `quantizeDense`, owned by the model.
    quantized: ?[]align(std.heap.page_size_min) u8 = null,
    /// The main matrices of `quantized` have codes from -7 to 7.
    four_bit: bool = false,
    /// Copies of the routed experts in the memory of each work group. The model does not own them.
    near: ?*const @import("near_experts.zig").Near = null,

    pub fn deinit(self: *NemoModel) void {
        if (self.resident) |bytes| std.heap.page_allocator.free(bytes);
        if (self.quantized) |bytes| std.heap.page_allocator.free(bytes);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Builds the view on demand. `moe_slot` indexes `moe`.
    pub fn expert(self: NemoModel, moe_slot: usize, e: usize, which: Mxfp4.Which) Error!Mxfp4.ExpertView {
        std.debug.assert(moe_slot < self.moe.len);
        if (e >= self.num_experts) return error.MissingTensor;
        return Mxfp4.expert(self.store.*, self.moe[moe_slot].checkpoint_layer, e, which) catch |err| switch (err) {
            error.TensorNotFound => error.MissingTensor,
            else => |other| other,
        };
    }
};

pub const PlaceError = error{ OutOfMemory, NotEnoughMemory, PlacementFailed };

const copy_align = 64;

/// Every matrix that decode reads in full for each token. The embedding table is left out
/// because a token reads one row of it.
pub fn tokenMatrices(model: *NemoModel, list: *std.ArrayList(*Tensor), gpa: std.mem.Allocator) !void {
    try list.append(gpa, &model.output);
    for (model.gdp) |*w| {
        for ([_]*Tensor{ &w.wq, &w.wk, &w.wv, &w.wo, &w.wo_gate, &w.w_beta, &w.w_decay }) |t| try list.append(gpa, t);
    }
    for (model.sparse) |*w| {
        for ([_]*Tensor{ &w.wq, &w.wk, &w.wv, &w.wo, &w.indexer.wq_b, &w.indexer.wk, &w.indexer.weights_proj }) |t| try list.append(gpa, t);
    }
    for (model.moe) |*w| {
        for ([_]*Tensor{ &w.gate, &w.down_proj, &w.up_proj, &w.shared_w1, &w.shared_w2 }) |t| try list.append(gpa, t);
    }
    for (model.dense) |*w| {
        for ([_]*Tensor{ &w.w1, &w.w2 }) |t| try list.append(gpa, t);
    }
}

/// Copies the per token matrices into anonymous memory spread over the NUMA nodes and points
/// the model at the copy. The policy is set before the first byte is written, so every page
/// lands where the policy says. A mapped file cannot be placed this way because its pages
/// belong to the page cache. Returns the bytes placed. The routed experts stay mapped.
pub fn placeResident(gpa: std.mem.Allocator, io: std.Io, model: *NemoModel) PlaceError!usize {
    if (model.resident != null) return 0;
    var list: std.ArrayList(*Tensor) = .empty;
    defer list.deinit(gpa);
    try tokenMatrices(model, &list, gpa);

    var total: usize = 0;
    for (list.items) |t| {
        if (t.quant != .q8_0) total += std.mem.alignForward(usize, t.data.len, copy_align);
    }
    if (total == 0) return 0;
    if (Store.memoryAvailable(io)) |free| {
        if (free < 2 * total) return error.NotEnoughMemory;
    }

    const bytes = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    errdefer std.heap.page_allocator.free(bytes);
    if (augur_weights.numa.Nodes.allowed()) |nodes| {
        if (!nodes.interleave(bytes, false)) return error.PlacementFailed;
    }
    var at: usize = 0;
    for (list.items) |t| {
        // A quantized matrix already lives in memory placed by `quantizeDense`.
        if (t.quant == .q8_0) continue;
        const dst = bytes[at..][0..t.data.len];
        @memcpy(dst, t.data);
        t.data = dst;
        at += std.mem.alignForward(usize, dst.len, copy_align);
    }
    model.resident = bytes;
    return total;
}

/// Which dense matrices `quantizeDense` converts to q8_0, and with how many bits.
pub const DenseQuant = enum {
    none,
    /// Mixer, shared expert, feed forward and latent projections.
    q8,
    /// The same, and the output head.
    q8_head,
    /// As `q8`, with codes of four bits. The indexer and the drafting head keep eight. Only the
    /// resident device model stores them in fewer bytes.
    q4,
    /// As `q4`, and the output head with eight bits.
    q4_head,

    pub fn fourBit(self: DenseQuant) bool {
        return self == .q4 or self == .q4_head;
    }
    pub fn withHead(self: DenseQuant) bool {
        return self == .q8_head or self == .q4_head;
    }
};

pub const QuantStats = struct {
    tensors: usize = 0,
    /// Bytes of bf16 that the converted matrices held.
    source_bytes: usize = 0,
    /// Bytes of the q8_0 copies.
    bytes: usize = 0,
};

pub const QuantError = PlaceError || dense_quant.Error;

/// The routing gate, the decay and beta projections and the indexer key and weight
/// projections stay bf16, because a small error there changes which experts or tokens win.
/// Returns how many matrices at the start of the list keep eight bits in each mode.
fn quantizable(model: *NemoModel, list: *std.ArrayList(*Tensor), gpa: std.mem.Allocator, head: bool) !usize {
    if (head) try list.append(gpa, &model.output);
    for (model.sparse) |*w| try list.append(gpa, &w.indexer.wq_b);
    const eight = list.items.len;
    for (model.gdp) |*w| {
        for ([_]*Tensor{ &w.wq, &w.wk, &w.wv, &w.wo, &w.wo_gate }) |t| try list.append(gpa, t);
    }
    for (model.sparse) |*w| {
        for ([_]*Tensor{ &w.wq, &w.wk, &w.wv, &w.wo }) |t| try list.append(gpa, t);
    }
    for (model.moe) |*w| {
        for ([_]*Tensor{ &w.down_proj, &w.up_proj, &w.shared_w1, &w.shared_w2 }) |t| try list.append(gpa, t);
    }
    for (model.dense) |*w| {
        for ([_]*Tensor{ &w.w1, &w.w2 }) |t| try list.append(gpa, t);
    }
    return eight;
}

fn eligible(t: *const Tensor, min_bytes: usize) bool {
    if (t.quant != .bf16 or t.rank() != 2 or t.dims[1] % dense_quant.block_elems != 0) return false;
    return t.data.len == t.dims[0] * t.dims[1] * 2 and t.data.len >= min_bytes;
}

const QuantJob = struct {
    src: []const u8,
    dst: []u8,
    cols: usize,
    four: bool,
    failed: std.atomic.Value(u16) = .init(0),

    fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *QuantJob = @ptrCast(@alignCast(ctx));
        const row_bytes = dense_quant.rowBytes(self.cols);
        for (first..last) |r| {
            const to = self.dst[r * row_bytes ..][0..row_bytes];
            const from = self.src[r * self.cols * 2 ..][0 .. self.cols * 2];
            (if (self.four) dense_quant.quantizeRow4(to, from) else dense_quant.quantizeRow(to, from)) catch |err| {
                self.failed.store(@intFromError(err), .release);
                return;
            };
        }
    }
};

const Converted = struct { stats: QuantStats = .{}, bytes: ?[]align(std.heap.page_size_min) u8 = null };

/// The matrices after the first `eight` get codes of four bits.
fn convertList(exec: *const Context, io: std.Io, list: []const *Tensor, eight: usize, min_bytes: usize) QuantError!Converted {
    var stats: QuantStats = .{};
    var total: usize = 0;
    for (list) |t| {
        if (!eligible(t, min_bytes)) continue;
        const size = t.dims[0] * dense_quant.rowBytes(@intCast(t.dims[1]));
        total += std.mem.alignForward(usize, size, copy_align);
        stats.tensors += 1;
        stats.source_bytes += t.data.len;
        stats.bytes += size;
    }
    if (total == 0) return .{};
    if (Store.memoryAvailable(io)) |free| {
        if (free < 2 * total) return error.NotEnoughMemory;
    }

    const bytes = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    errdefer std.heap.page_allocator.free(bytes);
    if (augur_weights.numa.Nodes.allowed()) |nodes| {
        if (!nodes.interleave(bytes, false)) return error.PlacementFailed;
    }

    var at: usize = 0;
    for (list, 0..) |t, i| {
        if (!eligible(t, min_bytes)) continue;
        const rows: usize = @intCast(t.dims[0]);
        const cols: usize = @intCast(t.dims[1]);
        const size = rows * dense_quant.rowBytes(cols);
        var job: QuantJob = .{ .src = t.data, .dst = bytes[at..][0..size], .cols = cols, .four = i >= eight };
        exec.run(rows, exec.workers(), &job, QuantJob.run);
        const failed = job.failed.load(.acquire);
        if (failed != 0) return @errorCast(@errorFromInt(failed));
        at += std.mem.alignForward(usize, size, copy_align);
    }

    at = 0;
    for (list) |t| {
        if (!eligible(t, min_bytes)) continue;
        const size = t.dims[0] * dense_quant.rowBytes(@intCast(t.dims[1]));
        t.data = bytes[at..][0..size];
        t.quant = .q8_0;
        at += std.mem.alignForward(usize, size, copy_align);
    }
    return .{ .stats = stats, .bytes = bytes };
}

/// Replaces the selected bf16 matrices by q8_0 copies in memory spread over the NUMA nodes.
/// Matrices under `min_bytes` of bf16 stay as they are. The model changes only when every
/// matrix converts. `DenseQuant.none` changes nothing.
pub fn quantizeDense(gpa: std.mem.Allocator, exec: *const Context, io: std.Io, model: *NemoModel, mode: DenseQuant, min_bytes: usize) QuantError!QuantStats {
    if (mode == .none or model.quantized != null) return .{};
    var list: std.ArrayList(*Tensor) = .empty;
    defer list.deinit(gpa);
    const eight = try quantizable(model, &list, gpa, mode.withHead());
    const converted = try convertList(exec, io, list.items, if (mode.fourBit()) eight else list.items.len, min_bytes);
    model.quantized = converted.bytes;
    model.four_bit = mode.fourBit();
    return converted.stats;
}

/// `quantizeDense` for the matrices of the multi token prediction head. The routing gate and the
/// indexer key and weight projections stay bf16, as in the main model.
pub fn quantizeMtp(exec: *const Context, io: std.Io, w: *MtpWeights, mode: DenseQuant, min_bytes: usize) QuantError!QuantStats {
    if (mode == .none or w.quantized != null) return .{};
    const list = mtpQuantizable(w);
    const converted = try convertList(exec, io, &list, list.len, min_bytes);
    w.quantized = converted.bytes;
    return converted.stats;
}

const Builder = struct {
    allocator: std.mem.Allocator,
    store: *const Store,
    claimed: std.ArrayList([]const u8) = .empty,

    fn tensor(self: *Builder, name: []const u8) Error!Tensor {
        const t = self.store.tensorByName(name) catch |err| switch (err) {
            error.TensorNotFound => return error.MissingTensor,
            else => |other| return other,
        };
        try self.claimed.append(self.allocator, t.name);
        return t;
    }

    fn matrix(self: *Builder, name: []const u8, want: []const u64) Error!Tensor {
        const t = try self.tensor(name);
        if (t.quant != .bf16) return error.Malformed;
        if (!std.mem.eql(u64, t.dims, want)) return error.Malformed;
        return t;
    }

    fn vec(self: *Builder, name: []const u8, want: []const u64) Error![]const f32 {
        const t = try self.tensor(name);
        if (!std.mem.eql(u64, t.dims, want)) return error.Malformed;
        const len = std.math.cast(usize, try t.elementCount()) orelse return error.Malformed;
        const out = try self.allocator.alloc(f32, len);
        try quant.dequantize(t.quant, t.data, out);
        return out;
    }

    fn triple(self: *Builder, name: []const u8) Error![streams]f32 {
        var out: [streams]f32 = undefined;
        const t = try self.tensor(name);
        if (!std.mem.eql(u64, t.dims, &[_]u64{streams})) return error.Malformed;
        try quant.dequantize(t.quant, t.data, &out);
        return out;
    }
};

const Layer = struct {
    b: *Builder,
    index: u32,
    /// Tensor name prefix before the layer index.
    root: []const u8 = "layers",

    fn name(self: Layer, buf: []u8, suffix: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "{s}.{d}.{s}", .{ self.root, self.index, suffix }) catch unreachable;
    }

    fn matrix(self: Layer, suffix: []const u8, rows: u64, cols: u64) Error!Tensor {
        var buf: [96]u8 = undefined;
        const want = [2]u64{ rows, cols };
        return self.b.matrix(self.name(&buf, suffix), &want);
    }

    fn vec(self: Layer, suffix: []const u8, len: u64) Error![]const f32 {
        var buf: [96]u8 = undefined;
        const want = [1]u64{len};
        return self.b.vec(self.name(&buf, suffix), &want);
    }

    fn conv(self: Layer, suffix: []const u8, channels: u64, taps: u64) Error![]const f32 {
        var buf: [96]u8 = undefined;
        const want = [2]u64{ channels, taps };
        return self.b.vec(self.name(&buf, suffix), &want);
    }

    fn triple(self: Layer, suffix: []const u8) Error![streams]f32 {
        var buf: [96]u8 = undefined;
        return self.b.triple(self.name(&buf, suffix));
    }

    fn connection(self: Layer, comptime prefix: []const u8) Error!Connection {
        return .{
            .read = try self.triple(prefix ++ ".reader.read_logit"),
            .write = try self.triple(prefix ++ ".writer.write_logit"),
            .retention = try self.triple(prefix ++ ".writer.discount.retention_logit"),
        };
    }
};

/// `store` must outlive the returned model.
pub fn load(allocator: std.mem.Allocator, store: *const Store, config: NemoConfig) Error!NemoModel {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    var b: Builder = .{ .allocator = arena.allocator(), .store = store };
    const a = b.allocator;

    const dim: u64 = config.dim;
    const vocab: u64 = config.vocab_size;

    const tok_embeddings = try b.matrix("tok_embeddings.weight", &.{ vocab, dim });
    var norm_buf = [1]u64{dim};
    const norm = try b.vec("norm.weight", &norm_buf);
    const readout_logit = try b.triple("wide_residual_readout.read_logit");
    const output = try b.matrix("output.weight", &.{ vocab, dim });

    const gdp = try a.alloc(GdpWeights, config.indicesOf(.gdp).len);
    const sparse = try a.alloc(SparseWeights, config.indicesOf(.sparse_attn).len);
    const moe = try a.alloc(MoeWeights, config.indicesOf(.moe).len);
    const dense = try a.alloc(DenseWeights, config.indicesOf(.dense).len);
    const slot_of = try a.alloc(u32, config.kinds.len);

    var counts: [std.enums.values(Sublayer).len]u32 = @splat(0);
    for (config.kinds, config.checkpoint_layer, slot_of) |kind, checkpoint, *slot| {
        const k = @backingInt(kind);
        const at = counts[k];
        counts[k] += 1;
        slot.* = at;
        const layer: Layer = .{ .b = &b, .index = checkpoint };
        switch (kind) {
            .gdp => gdp[at] = try loadGdp(layer, config),
            .sparse_attn => sparse[at] = try loadSparse(layer, config),
            .moe => moe[at] = try loadMoe(layer, config),
            .dense => dense[at] = try loadDense(layer, config),
        }
    }

    return .{
        .arena = arena,
        .store = store,
        .num_experts = config.moe.num_experts,
        .tok_embeddings = tok_embeddings,
        .norm = norm,
        .readout_logit = readout_logit,
        .output = output,
        .gdp = gdp,
        .sparse = sparse,
        .moe = moe,
        .dense = dense,
        .slot_of = slot_of,
        .claimed = b.claimed.items,
    };
}

fn loadGdp(l: Layer, c: NemoConfig) Error!GdpWeights {
    const g = c.gdp;
    const dim: u64 = c.dim;
    const q_channels: u64 = @as(u64, g.n_qk_heads) * g.qk_head_dim;
    const k_channels: u64 = q_channels * g.num_householder;
    const v_channels: u64 = @as(u64, g.n_v_heads) * g.num_householder * g.v_head_dim;
    const o_channels: u64 = @as(u64, g.n_v_heads) * g.v_head_dim;
    const taps: u64 = g.conv_kernel_size;
    return .{
        .attention_norm = try l.vec("attention_norm.weight", dim),
        .wq = try l.matrix("attention.wq.weight", q_channels, dim),
        .wk = try l.matrix("attention.wk.weight", k_channels, dim),
        .wv = try l.matrix("attention.wv.weight", v_channels, dim),
        .wo = try l.matrix("attention.wo.weight", dim, o_channels),
        .wo_gate = try l.matrix("attention.wo_gate.weight", o_channels, dim),
        .w_beta = try l.matrix("attention.w_beta.weight", @as(u64, g.n_v_heads) * g.num_householder, dim),
        .w_decay = try l.matrix("attention.w_decay.weight", g.n_v_heads, dim),
        .a_log = try l.vec("attention.decay.A_log", g.n_v_heads),
        .dt_bias = try l.vec("attention.decay.dt_bias", g.n_v_heads),
        .q_conv = try l.conv("attention.q_conv1d.weight", q_channels, taps),
        .k_conv = try l.conv("attention.k_conv1d.weight", k_channels, taps),
        .v_conv = try l.conv("attention.v_conv1d.weight", v_channels, taps),
        .o_norm = try l.vec("attention.o_norm.weight", g.v_head_dim * g.n_v_heads),
        .connection = try l.connection("attention_connection"),
    };
}

fn loadSparse(l: Layer, c: NemoConfig) Error!SparseWeights {
    const dim: u64 = c.dim;
    const q_rows: u64 = @as(u64, c.n_heads) * c.head_dim;
    const kv_rows: u64 = @as(u64, c.n_kv_heads) * c.head_dim;
    return .{
        .attention_norm = try l.vec("attention_norm.weight", dim),
        .wq = try l.matrix("attention.wq.weight", q_rows, dim),
        .wk = try l.matrix("attention.wk.weight", kv_rows, dim),
        .wv = try l.matrix("attention.wv.weight", kv_rows, dim),
        .wo = try l.matrix("attention.wo.weight", dim, q_rows),
        .indexer = try loadIndexer(l, c),
        .connection = try l.connection("attention_connection"),
    };
}

fn loadIndexer(l: Layer, c: NemoConfig) Error!Indexer {
    const dim: u64 = c.dim;
    const index_rows: u64 = @as(u64, c.dsa.n_heads) * c.dsa.head_dim;
    return .{
        .wq_b = try l.matrix("attention.indexer.wq_b.weight", index_rows, dim),
        .wk = try l.matrix("attention.indexer.wk.weight", c.dsa.head_dim, dim),
        .weights_proj = try l.matrix("attention.indexer.weights_proj.weight", c.dsa.n_heads, dim),
        .q_input_norm_weight = try l.vec("attention.indexer.q_input_norm.weight", dim),
        .q_input_norm_bias = try l.vec("attention.indexer.q_input_norm.bias", dim),
        .k_norm_weight = try l.vec("attention.indexer.k_norm.weight", c.dsa.head_dim),
        .k_norm_bias = try l.vec("attention.indexer.k_norm.bias", c.dsa.head_dim),
    };
}

/// The multi token prediction head: one block with a single residual stream and its own
/// sparse attention, over a latent mixture of experts. `sparse.connection`, `moe.connection`
/// and `moe.shortcut_reader` belong to the hyper connections and stay zero here.
pub const MtpWeights = struct {
    arena: std.heap.ArenaAllocator,
    store: *const Store,
    /// `[dim, 2 * dim]`, applied to the embedding norm output first and the hidden state norm output second.
    linear: Tensor,
    norm_e: []const f32,
    norm_h: []const f32,
    /// Norm of the block output before the output head.
    norm: []const f32,
    sparse: SparseWeights,
    moe: MoeWeights,
    /// Memory of the q8_0 copies made by `quantizeMtp`.
    quantized: ?[]align(std.heap.page_size_min) u8 = null,

    pub const layer_name = "mtp_layers.0";

    pub fn deinit(self: *MtpWeights) void {
        if (self.quantized) |bytes| std.heap.page_allocator.free(bytes);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn expert(self: MtpWeights, e: usize, which: Mxfp4.Which) Error!Mxfp4.ExpertView {
        return Mxfp4.expertNamed(self.store.*, layer_name, e, which) catch |err| switch (err) {
            error.TensorNotFound => error.MissingTensor,
            else => |other| other,
        };
    }
};

/// Loads the head tensors. `store` must outlive the result. A checkpoint without a head gives
/// `error.MissingTensor`.
pub fn loadMtp(allocator: std.mem.Allocator, store: *const Store, config: NemoConfig) Error!MtpWeights {
    if (config.mtp.n_layers != 1) return error.MissingTensor;
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    var b: Builder = .{ .allocator = arena.allocator(), .store = store };

    const dim: u64 = config.dim;
    const l: Layer = .{ .b = &b, .index = 0, .root = "mtp_layers" };
    const zero: Connection = .{ .read = @splat(0), .write = @splat(0), .retention = @splat(0) };
    const q_rows: u64 = @as(u64, config.n_heads) * config.head_dim;
    const kv_rows: u64 = @as(u64, config.n_kv_heads) * config.head_dim;

    const linear = try b.matrix("mtp_linear.weight", &.{ dim, 2 * dim });
    const norm_e = try b.vec("mtp_norm_e.weight", &.{dim});
    const norm_h = try b.vec("mtp_norm_h.weight", &.{dim});
    const norm = try b.vec("mtp_norm.weight", &.{dim});
    const sparse: SparseWeights = .{
        .attention_norm = try l.vec("attention_norm.weight", dim),
        .wq = try l.matrix("attention.wq.weight", q_rows, dim),
        .wk = try l.matrix("attention.wk.weight", kv_rows, dim),
        .wv = try l.matrix("attention.wv.weight", kv_rows, dim),
        .wo = try l.matrix("attention.wo.weight", dim, q_rows),
        .indexer = try loadIndexer(l, config),
        .connection = zero,
    };
    const latent: u64 = config.moe.expert_latent_dim;
    const hidden: u64 = config.moe.expert_hidden_dim;
    const moe: MoeWeights = .{
        .checkpoint_layer = 0,
        .ffn_norm = try l.vec("ffn_norm.weight", dim),
        .connection = zero,
        .gate = try l.matrix("gate.weight", config.moe.num_experts, dim),
        .router_biases = try l.vec("router_biases", config.moe.num_experts),
        .down_proj = try l.matrix("routed_expert_down_proj.weight", latent, dim),
        .up_proj = try l.matrix("routed_expert_up_proj.weight", dim, latent),
        .routed_norm = try l.vec("routed_expert_norm.weight", latent),
        .shortcut_pre_norm = try l.vec("shortcut_moe_pre_norm.weight", dim),
        .shortcut_reader = @splat(0),
        .shared_w1 = try l.matrix("shared_experts.w1.weight", hidden, dim),
        .shared_w2 = try l.matrix("shared_experts.w2.weight", dim, hidden),
    };
    return .{
        .arena = arena,
        .store = store,
        .linear = linear,
        .norm_e = norm_e,
        .norm_h = norm_h,
        .norm = norm,
        .sparse = sparse,
        .moe = moe,
    };
}

fn loadMoe(l: Layer, c: NemoConfig) Error!MoeWeights {
    const dim: u64 = c.dim;
    const latent: u64 = c.moe.expert_latent_dim;
    const hidden: u64 = c.moe.expert_hidden_dim;
    return .{
        .checkpoint_layer = l.index,
        .ffn_norm = try l.vec("ffn_norm.weight", dim),
        .connection = try l.connection("ffn_connection"),
        .gate = try l.matrix("gate.weight", c.moe.num_experts, dim),
        .router_biases = try l.vec("router_biases", c.moe.num_experts),
        .down_proj = try l.matrix("routed_expert_down_proj.weight", latent, dim),
        .up_proj = try l.matrix("routed_expert_up_proj.weight", dim, latent),
        .routed_norm = try l.vec("routed_expert_norm.weight", latent),
        .shortcut_pre_norm = try l.vec("shortcut_moe_pre_norm.weight", dim),
        .shortcut_reader = try l.triple("shortcut_moe_reader.read_logit"),
        .shared_w1 = try l.matrix("shared_experts.w1.weight", hidden, dim),
        .shared_w2 = try l.matrix("shared_experts.w2.weight", dim, hidden),
    };
}

fn loadDense(l: Layer, c: NemoConfig) Error!DenseWeights {
    const dim: u64 = c.dim;
    const hidden: u64 = c.ffn_hidden_dim;
    return .{
        .ffn_norm = try l.vec("ffn_norm.weight", dim),
        .connection = try l.connection("ffn_connection"),
        .w1 = try l.matrix("ffn.ffn.w1.weight", hidden, dim),
        .w2 = try l.matrix("ffn.ffn.w2.weight", dim, hidden),
    };
}

/// Matrices under this size cost more in launch and sync time than they save.
pub const device_floor = 1 << 20;

/// Copies the large bf16 matrices that decode reads for every token to the device, in the
/// order of `tokenMatrices`, until `budget` bytes are used. A matrix that does not go
/// stays on the host and `gemv` reads it there. Returns the bytes placed.
pub fn placeDevice(gpa: std.mem.Allocator, model: *NemoModel, engine: *Compute, budget: usize) !usize {
    var list: std.ArrayList(*Tensor) = .empty;
    defer list.deinit(gpa);
    try tokenMatrices(model, &list, gpa);
    return placeTensors(list.items, engine, budget);
}

fn placeTensors(list: []const *Tensor, engine: *Compute, budget: usize) !usize {
    var used: usize = 0;
    for (list) |t| {
        const size = deviceSize(t, t.quant == .q8_0);
        if (size == 0 or used + size > budget or !engine.fits(std.mem.alignForward(usize, size, gpu_dot.lanes * gpu_dot.packed_block))) continue;
        if (t.quant == .q8_0) try engine.q8Prepare(t.data) else try engine.bf16Prepare(t.data);
        used += size;
    }
    return used;
}

/// Bytes the matrix takes on the device, as q8_0 or as it is. Zero when it stays on the host.
fn deviceSize(t: *const Tensor, as_q8: bool) usize {
    const elems: usize = @intCast(t.dims[0] * t.dims[1]);
    if (elems * 2 < device_floor) return 0;
    if (as_q8) return elems / dense_quant.block_elems * gpu_dot.packed_block;
    if (t.quant != .bf16 or t.data.len != elems * 2 or t.dims[1] % 2 != 0) return 0;
    return t.data.len;
}

/// What `placeDevice` and `placeMtpDevice` would place without a budget, for a model that is not
/// quantized yet and will be with `mode`.
pub fn deviceNeed(gpa: std.mem.Allocator, model: *NemoModel, head: ?*MtpWeights, mode: DenseQuant) !Need {
    var all: std.ArrayList(*Tensor) = .empty;
    defer all.deinit(gpa);
    var converted: std.ArrayList(*Tensor) = .empty;
    defer converted.deinit(gpa);
    try tokenMatrices(model, &all, gpa);
    if (mode != .none) _ = try quantizable(model, &converted, gpa, mode.withHead());
    if (head) |w| {
        try all.appendSlice(gpa, &mtpMatrices(w));
        if (mode != .none) try converted.appendSlice(gpa, &mtpQuantizable(w));
    }
    var plan: SlabPlan = .{};
    for (all.items) |t| {
        const as_q8 = std.mem.indexOfScalar(*Tensor, converted.items, t) != null and eligible(t, device_floor);
        const size = deviceSize(t, as_q8);
        if (size != 0) plan.add(size);
    }
    return .{ .weights = plan.total + jit.scratch_room, .other = Need.session };
}

/// Runs every kernel that a pass needs on the matrices that `placeDevice` and
/// `placeMtpDevice` took, and makes the buffers for the largest groups, so that a device that
/// cannot do it fails now.
pub fn proveDevice(gpa: std.mem.Allocator, model: *NemoModel, head: ?*MtpWeights, engine: *Compute) !void {
    var all: std.ArrayList(*Tensor) = .empty;
    defer all.deinit(gpa);
    try tokenMatrices(model, &all, gpa);
    if (head) |w| try all.appendSlice(gpa, &mtpMatrices(w));
    var most: struct { rows: usize = 0, cols: usize = 0 } = .{};
    for (all.items) |t| {
        const taken = switch (t.quant) {
            .q8_0 => engine.q8Resident(t.data),
            .bf16 => engine.bf16Resident(t.data),
            else => false,
        };
        if (!taken) continue;
        const rows: usize = @intCast(t.dims[0]);
        const cols: usize = @intCast(t.dims[1]);
        try engine.proveDense(gpa, t.data, t.quant, rows, cols);
        if (t != &model.output) most.rows = @max(most.rows, rows);
        most.cols = @max(most.cols, cols);
    }
    if (most.cols == 0) return;
    // A group has up to six matrices and two inputs, with every number of activations.
    try engine.reserveScratch(Compute.max_acts * @max(6 * most.rows, @as(usize, @intCast(model.output.dims[0]))), Compute.max_acts * 2 * most.cols);
    return engine.session.synchronize();
}

/// Bytes of the matrices that belong on the device, whether they went there or not.
pub fn deviceWanted(gpa: std.mem.Allocator, model: *NemoModel, head: ?*MtpWeights) !usize {
    var all: std.ArrayList(*Tensor) = .empty;
    defer all.deinit(gpa);
    try tokenMatrices(model, &all, gpa);
    if (head) |w| try all.appendSlice(gpa, &mtpMatrices(w));
    var sum: usize = 0;
    for (all.items) |t| sum += deviceSize(t, t.quant == .q8_0);
    return sum;
}

pub fn mtpMatrices(w: *MtpWeights) [13]*Tensor {
    return .{
        &w.linear,              &w.sparse.wq,         &w.sparse.wk,                   &w.sparse.wv, &w.sparse.wo,
        &w.sparse.indexer.wq_b, &w.sparse.indexer.wk, &w.sparse.indexer.weights_proj, &w.moe.gate,  &w.moe.down_proj,
        &w.moe.up_proj,         &w.moe.shared_w1,     &w.moe.shared_w2,
    };
}

fn mtpQuantizable(w: *MtpWeights) [10]*Tensor {
    return .{
        &w.linear,              &w.sparse.wq,     &w.sparse.wk,   &w.sparse.wv,     &w.sparse.wo,
        &w.sparse.indexer.wq_b, &w.moe.down_proj, &w.moe.up_proj, &w.moe.shared_w1, &w.moe.shared_w2,
    };
}

/// `placeDevice` for the matrices of the multi token prediction head, so a draft runs on the card.
pub fn placeMtpDevice(w: *MtpWeights, engine: *Compute, budget: usize) !usize {
    const list = mtpMatrices(w);
    return placeTensors(&list, engine, budget);
}
