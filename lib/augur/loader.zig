//! Maps a `glm5next` checkpoint onto the `hybrid` model structs. Every quantized matrix
//! stays a `Tensor` borrowed from the `Store`'s mapping; only the handful of small vectors
//! the hybrid types need as plain `f32` get copied, along with the reshaped MLA absorption
//! matrices and the layer array itself.

const std = @import("std");
const augur_weights = @import("augur-weights");
const Store = augur_weights.Store;
const Tensor = augur_weights.Tensor;
const quant = augur_weights.quant;
const Config = @import("Config.zig").Config;
const hybrid = @import("hybrid.zig");
const mtp = @import("mtp.zig");
const kda = @import("kda.zig");
const mla_mod = @import("mla.zig");
const gemv = @import("gemv.zig");
const indexer = @import("indexer.zig");
const mhc = @import("mhc.zig");
const block = @import("block.zig");
const Context = @import("Context.zig").Context;
const jit = @import("jit.zig");

pub const Error = augur_weights.Error || error{ MissingTensor, UnsupportedArchitecture };

// Collect borrowed views before allocating, so a failed allocation or NUMA
// policy leaves every tensor pointing at its original storage.
const Active = struct {
    allocator: std.mem.Allocator,
    tensors: std.ArrayList(*Tensor) = .empty,
    bytes: usize = 0,

    fn add(self: *Active, t: *Tensor) Error!void {
        if (t.data.len == 0) return;
        try self.tensors.append(self.allocator, t);
        self.bytes = std.math.add(usize, self.bytes, t.data.len) catch return error.Malformed;
        self.bytes = std.math.add(usize, self.bytes, 63) catch return error.Malformed;
        self.bytes &= ~@as(usize, 63);
    }

    // Float vectors have already been copied by Builder.f32Vec.
    fn matrices(self: *Active, weights: anytype) Error!void {
        inline for (comptime std.meta.fieldNames(@TypeOf(weights.*))) |name| {
            if (@TypeOf(@field(weights.*, name)) == Tensor) try self.add(&@field(weights.*, name));
        }
    }

    fn sparse(self: *Active, weights: *block.SparseFfn) Error!void {
        try self.add(&weights.router);
        if (weights.packed_gate_up == null) {
            try self.add(&weights.gate_exps);
            try self.add(&weights.up_exps);
        }
        if (weights.resident_down == null) try self.add(&weights.down_exps);
        if (weights.shared) |*shared| try self.matrices(shared);
    }

    const Copy = struct {
        dst: []u8,
        src: []const u8,
        fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const work: *@This() = @ptrCast(@alignCast(ctx));
            @memcpy(work.dst[first..last], work.src[first..last]);
        }
    };

    fn copy(self: *Active, exec: *const Context, dst: []u8) void {
        var at: usize = 0;
        for (self.tensors.items) |tensor| {
            const data = dst[at..][0..tensor.data.len];
            var work = Copy{ .dst = data, .src = tensor.data };
            exec.run(data.len, @min(exec.workers(), 1 + data.len / (256 * 1024)), &work, Copy.run);
            tensor.data = data;
            at += std.mem.alignForward(usize, data.len, 64);
        }
        std.debug.assert(at == dst.len);
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    shape: hybrid.Shape,
    weights: hybrid.Weights,
    mtp_present: bool,
    /// The drafting head, when the checkpoint carries a usable one.
    mtp: ?mtp.Weights,
    active: ?[]align(std.heap.page_size_min) u8 = null,

    layers: std.ArrayList(hybrid.Layer),
    f32_owned: std.ArrayList([]f32),
    dims_owned: std.ArrayList([]u64),

    pub fn packExperts(self: *Model, exec: *const Context) Error!usize {
        return self.packOnNodes(exec, null) catch |err| switch (err) {
            error.PlacementFailed => unreachable,
            else => |e| return e,
        };
    }

    pub fn packOnNodes(self: *Model, exec: *const Context, placement: ?augur_weights.numa.Nodes) (Error || error{PlacementFailed})!usize {
        return self.packFor(exec, placement, null);
    }

    pub fn packFor(self: *Model, exec: *const Context, placement: ?augur_weights.numa.Nodes, topology: ?*const @import("pool.zig").Cluster) (Error || error{PlacementFailed})!usize {
        var bytes: usize = 0;
        for (self.layers.items) |*layer| {
            if (layer.mlp == .sparse) bytes += try layer.mlp.sparse.weights.packFor(exec, placement, topology);
        }
        return bytes;
    }

    pub fn placeDown(self: *Model, exec: *const Context, nodes: augur_weights.numa.Nodes) (Error || error{PlacementFailed})!usize {
        return self.placeDownFor(exec, nodes, null);
    }

    pub fn placeDownFor(self: *Model, exec: *const Context, nodes: augur_weights.numa.Nodes, topology: ?*const @import("pool.zig").Cluster) (Error || error{PlacementFailed})!usize {
        return self.placeDownLayout(exec, nodes, topology, false);
    }

    pub fn placeDownLayout(self: *Model, exec: *const Context, nodes: augur_weights.numa.Nodes, topology: ?*const @import("pool.zig").Cluster, expand_q6: bool) (Error || error{PlacementFailed})!usize {
        var bytes: usize = 0;
        for (self.layers.items) |*layer| {
            if (layer.mlp == .sparse) bytes += try layer.mlp.sparse.weights.placeDownLayout(exec, nodes, topology, expand_q6);
        }
        return bytes;
    }

    /// The matrices that an NVIDIA pass keeps on the device, in the groups that its launches
    /// read. The large ones come first, because a launch costs the same for a small one, and
    /// the language head comes last, because only the last token of a prompt reads it.
    pub fn deviceGroups(self: *const Model, gpa: std.mem.Allocator, drafting: bool) error{OutOfMemory}![]DeviceGroup {
        var list: DeviceGroup.List = .{ .gpa = gpa };
        errdefer list.items.deinit(gpa);
        for (self.layers.items) |*layer| {
            switch (layer.attn) {
                .kda => |*a| {
                    const w = &a.weights;
                    try list.together(&.{ w.w_q, w.w_k, w.w_v, w.w_beta, w.w_f_a, w.w_g_a });
                    try list.apart(&.{ w.w_f_b, w.w_g_b, w.o_proj });
                },
                .mla => |*a| try list.mla(&a.weights, &a.index_weights),
            }
            switch (layer.mlp) {
                .dense => |*m| try list.ffn(m.weights.gate, m.weights.up, m.weights.down),
                .sparse => |*m| if (m.weights.shared) |w| try list.ffn(w.gate, w.up, w.down),
            }
        }
        if (drafting) if (self.mtp) |*head| {
            try list.apart(&.{head.eh_proj});
            try list.mla(&head.mla_weights, &head.index_weights);
            if (head.mlp_weights.shared) |w| try list.ffn(w.gate, w.up, w.down);
        };
        std.mem.sort(DeviceGroup, list.items.items, {}, DeviceGroup.larger);
        try list.apart(&.{self.weights.lm_head});
        return list.items.toOwnedSlice(gpa);
    }

    /// The routed down matrices whose first rows can go to an NVIDIA device.
    pub fn expertDowns(self: *const Model, gpa: std.mem.Allocator) error{OutOfMemory}![]const []const u8 {
        var list: std.ArrayList([]const u8) = .empty;
        errdefer list.deinit(gpa);
        for (self.layers.items) |*layer| {
            if (layer.mlp != .sparse) continue;
            const down = layer.mlp.sparse.weights.down_exps;
            if (down.quant != .q6_k or down.rank() != 3 or down.dims[0] > 288 or
                down.dims[1] != 4096 or down.dims[2] != 2048) continue;
            try list.append(gpa, down.data);
        }
        return list.toOwnedSlice(gpa);
    }

    /// Call after packing and before any inference or device upload. The
    /// original GGUF stays mapped for metadata and scalar fallback paths.
    pub fn placeActive(self: *Model, exec: *const Context, nodes: ?augur_weights.numa.Nodes, draft: bool) (Error || error{PlacementFailed})!usize {
        if (self.active != null) return 0;
        var active = Active{ .allocator = self.allocator };
        defer active.tensors.deinit(self.allocator);
        try active.matrices(&self.weights);
        for (self.layers.items) |*layer| {
            try active.matrices(&layer.hc_attn);
            try active.matrices(&layer.hc_ffn);
            switch (layer.attn) {
                .kda => |*k| try active.matrices(&k.weights),
                .mla => |*m| {
                    // Both query views are set from the same tensor by buildMla.
                    std.debug.assert(m.w_q_a.data.ptr == m.weights.w_q_a.data.ptr);
                    try active.matrices(&m.weights);
                    try active.matrices(&m.index_weights);
                },
            }
            switch (layer.mlp) {
                .dense => |*d| try active.matrices(&d.weights),
                .sparse => |*s| try active.sparse(&s.weights),
            }
        }
        if (draft) {
            if (self.mtp) |*head| {
                try active.matrices(head);
                try active.matrices(&head.mla_weights);
                try active.matrices(&head.index_weights);
                try active.sparse(&head.mlp_weights);
            }
        }
        if (active.bytes == 0) return 0;
        const bytes = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), active.bytes);
        errdefer std.heap.page_allocator.free(bytes);
        if (nodes) |n| {
            if (!n.interleave(bytes, false)) return error.PlacementFailed;
        }
        active.copy(exec, bytes);
        for (self.layers.items) |*layer| {
            if (layer.attn == .mla) layer.attn.mla.w_q_a.data = layer.attn.mla.weights.w_q_a.data;
        }
        self.active = bytes;
        return bytes.len;
    }

    pub fn deinit(self: *Model) void {
        if (self.active) |bytes| std.heap.page_allocator.free(bytes);
        for (self.layers.items) |layer| {
            if (layer.mlp == .sparse) {
                if (layer.mlp.sparse.weights.resident_down) |bytes| std.heap.page_allocator.free(bytes);
                if (layer.mlp.sparse.weights.packed_gate_up) |bytes| std.heap.page_allocator.free(bytes);
            }
        }
        for (self.f32_owned.items) |s| self.allocator.free(s);
        self.f32_owned.deinit(self.allocator);
        for (self.dims_owned.items) |s| self.allocator.free(s);
        self.dims_owned.deinit(self.allocator);
        self.layers.deinit(self.allocator);
        self.* = undefined;
    }
};

/// Matrices that one launch reads.
pub const DeviceGroup = struct {
    matrices: [6][]const u8,
    count: usize,
    kind: augur_weights.quant.QuantType,
    cols: usize,

    /// Valid while the group stays where it is.
    pub fn view(self: *const DeviceGroup) jit.Compute.Group {
        return .{ .matrices = self.matrices[0..self.count], .kind = self.kind, .cols = self.cols };
    }

    fn larger(_: void, a: DeviceGroup, b: DeviceGroup) bool {
        return jit.Compute.deviceBytes(a.view(), false) > jit.Compute.deviceBytes(b.view(), false);
    }

    /// Follows the projections in `kda`, `mla`, `indexer` and `block`.
    const List = struct {
        gpa: std.mem.Allocator,
        items: std.ArrayList(DeviceGroup) = .empty,

        fn add(self: *List, tensors: []const Tensor) error{OutOfMemory}!void {
            var group: DeviceGroup = .{ .matrices = undefined, .count = tensors.len, .kind = tensors[0].quant, .cols = @intCast(tensors[0].dims[1]) };
            for (tensors, group.matrices[0..tensors.len]) |t, *matrix| matrix.* = t.data[0..bytesOf(t)];
            try self.items.append(self.gpa, group);
        }

        fn bytesOf(t: Tensor) usize {
            const row = augur_weights.quant.rowBytes(t.quant, t.dims[1]) catch return 0;
            const bytes: usize = @intCast(row * t.dims[0]);
            return if (bytes <= t.data.len) bytes else 0;
        }

        fn together(self: *List, tensors: []const Tensor) error{OutOfMemory}!void {
            if (!gemv.deviceGroup(tensors)) return self.apart(tensors);
            for (tensors) |t| if (bytesOf(t) == 0) return;
            return self.add(tensors);
        }

        fn apart(self: *List, tensors: []const Tensor) error{OutOfMemory}!void {
            for (tensors) |t| {
                if (t.rank() != 2) continue;
                if (gemv.deviceAlone(t.quant, @intCast(t.dims[0]), @intCast(t.dims[1]), bytesOf(t))) try self.add(&.{t});
            }
        }

        fn mla(self: *List, w: *const mla_mod.Weights, index: *const indexer.Weights) error{OutOfMemory}!void {
            return self.apart(&.{ w.w_q_a, w.w_q_b, w.w_kv_a, w.w_o, index.w_q_b_idx, index.w_k, index.w_gate });
        }

        fn ffn(self: *List, gate: Tensor, up: Tensor, down: Tensor) error{OutOfMemory}!void {
            try self.together(&.{ gate, up });
            return self.apart(&.{down});
        }
    };
};

/// Resolves and validates tensors against the `Store`, tracking every allocation it makes
/// so a failure partway through frees everything already built.
const Builder = struct {
    allocator: std.mem.Allocator,
    store: *Store,
    f32_owned: std.ArrayList([]f32) = .empty,
    dims_owned: std.ArrayList([]u64) = .empty,
    layers: std.ArrayList(hybrid.Layer) = .empty,

    fn deinit(self: *Builder) void {
        for (self.f32_owned.items) |s| self.allocator.free(s);
        self.f32_owned.deinit(self.allocator);
        for (self.dims_owned.items) |s| self.allocator.free(s);
        self.dims_owned.deinit(self.allocator);
        self.layers.deinit(self.allocator);
    }

    fn tensor(self: *Builder, name: []const u8) Error!Tensor {
        return self.store.tensorByName(name) catch |err| switch (err) {
            error.TensorNotFound => error.MissingTensor,
            else => |e| e,
        };
    }

    /// A tensor whose dims must match `want` exactly, borrowed straight from the store.
    fn matrix(self: *Builder, name: []const u8, want: []const u64) Error!Tensor {
        const t = try self.tensor(name);
        if (!std.mem.eql(u64, t.dims, want)) return error.Malformed;
        return t;
    }

    /// A rank 3 tensor `[a, b, c]` reshaped to rank 2 `[a * b, c]`, which is a plain
    /// reinterpretation of the same row major bytes. The new dims array is owned.
    fn matrix3to2(self: *Builder, name: []const u8, want3: []const u64) Error!Tensor {
        std.debug.assert(want3.len == 3);
        const t = try self.matrix(name, want3);

        const rows = std.math.mul(u64, want3[0], want3[1]) catch return error.Malformed;
        const dims = try self.allocator.alloc(u64, 2);
        errdefer self.allocator.free(dims);
        dims[0] = rows;
        dims[1] = want3[2];
        try self.dims_owned.append(self.allocator, dims);

        return .{ .name = t.name, .dims = dims, .quant = t.quant, .data = t.data };
    }

    /// Copies a tensor of dims `want` into an owned, dequantized `f32` slice. mmap
    /// alignment is not guaranteed, so even an already `f32` tensor is copied rather than
    /// reinterpreted in place.
    fn f32Vec(self: *Builder, name: []const u8, want: []const u64) Error![]const f32 {
        const t = try self.matrix(name, want);

        var total: u64 = 1;
        for (want) |d| total = std.math.mul(u64, total, d) catch return error.Malformed;
        const len = std.math.cast(usize, total) orelse return error.Malformed;

        const out = try self.allocator.alloc(f32, len);
        errdefer self.allocator.free(out);
        try quant.dequantize(t.quant, t.data, out);
        try self.f32_owned.append(self.allocator, out);
        return out;
    }
};

fn blkName(buf: []u8, i: usize, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "blk.{d}.{s}", .{ i, suffix }) catch unreachable;
}

fn blkMatrix(b: *Builder, i: usize, suffix: []const u8, want: []const u64) Error!Tensor {
    var buf: [96]u8 = undefined;
    return b.matrix(blkName(&buf, i, suffix), want);
}

fn blkMatrix3to2(b: *Builder, i: usize, suffix: []const u8, want3: []const u64) Error!Tensor {
    var buf: [96]u8 = undefined;
    return b.matrix3to2(blkName(&buf, i, suffix), want3);
}

fn blkF32(b: *Builder, i: usize, suffix: []const u8, want: []const u64) Error![]const f32 {
    var buf: [96]u8 = undefined;
    return b.f32Vec(blkName(&buf, i, suffix), want);
}

/// The same as `blkF32` but writable, for the one tensor that needs unfolding on load.
/// The buffer is loader owned either way, so handing out a mutable view is safe.
fn blkF32Mut(b: *Builder, i: usize, suffix: []const u8, want: []const u64) Error![]f32 {
    var buf: [96]u8 = undefined;
    const slice = try b.f32Vec(blkName(&buf, i, suffix), want);
    return @constCast(slice);
}

fn u32Cast(v: u64) Error!u32 {
    return std.math.cast(u32, v) orelse error.Malformed;
}

/// Every shape constant a block needs, computed once from `Config` rather than re-derived
/// per layer.
const Constants = struct {
    hidden: u64,
    heads: u64,
    kda_head_dim: u64,
    p: u64,
    conv_kernel: u64,
    qk_head_dim: u64,
    v_head_dim: u64,
    kv_lora: u64,
    q_lora: u64,
    idx_heads: u64,
    idx_di: u64,
    idx_kpool: u32,
    idx_topk: u32,
    dense_ffn: u64,
    experts: u64,
    moe_ffn: u64,
    shared_ffn: u64,
    mixes_len: u64,
    streams_hidden: u64,

    kda_eps: f32,
    mla_eps: f32,
    idx_eps: f32,
    ffn_eps: f32,
    sm_scale: f32,
    idx_w_scale: f32,
    kda_lower_bound: f32,

    router_top_k: u32,
    router_normalize: bool,
    router_scale: f32,

    swiglu_limit: []const f32,
};

fn buildKda(b: *Builder, i: usize, c: Constants) Error!struct { shape: kda.Shape, weights: kda.Weights } {
    const w_q = try blkMatrix(b, i, "attn_q.weight", &[_]u64{ c.p, c.hidden });
    const w_k = try blkMatrix(b, i, "attn_k.weight", &[_]u64{ c.p, c.hidden });
    const w_v = try blkMatrix(b, i, "attn_v.weight", &[_]u64{ c.p, c.hidden });
    const w_beta = try blkMatrix(b, i, "ssm_beta.weight", &[_]u64{ c.heads, c.hidden });
    const w_f_a = try blkMatrix(b, i, "ssm_f_a.weight", &[_]u64{ c.kda_head_dim, c.hidden });
    const w_f_b = try blkMatrix(b, i, "ssm_f_b.weight", &[_]u64{ c.p, c.kda_head_dim });
    const w_g_a = try blkMatrix(b, i, "ssm_g_a.weight", &[_]u64{ c.kda_head_dim, c.hidden });
    const w_g_b = try blkMatrix(b, i, "ssm_g_b.weight", &[_]u64{ c.p, c.kda_head_dim });
    const o_proj = try blkMatrix(b, i, "attn_output.weight", &[_]u64{ c.hidden, c.p });

    const conv_dims = [_]u64{ c.p, 1, c.conv_kernel };
    const conv_q = try blkF32(b, i, "ssm_conv1d_q.weight", &conv_dims);
    const conv_k = try blkF32(b, i, "ssm_conv1d_k.weight", &conv_dims);
    const conv_v = try blkF32(b, i, "ssm_conv1d_v.weight", &conv_dims);
    // `ssm_a` does NOT hold A_log. The GGUF conversion folds it to `-exp(A_log)`, so every
    // entry is negative, and `delta.Params.a_log` wants the log back. Taking `log(-x)` here
    // keeps the recurrence matching the paper instead of exponentiating a value that is
    // already an exponential.
    const a_log = try blkF32Mut(b, i, "ssm_a", &[_]u64{c.heads});
    for (a_log) |*v| {
        if (v.* >= 0.0) return error.Malformed;
        v.* = @log(-v.*);
    }
    const dt_bias = try blkF32(b, i, "ssm_dt.bias", &[_]u64{c.p});
    const o_norm = try blkF32(b, i, "ssm_norm.weight", &[_]u64{c.kda_head_dim});

    return .{
        .shape = .{
            .hidden = try u32Cast(c.hidden),
            .heads = try u32Cast(c.heads),
            .head_dim = try u32Cast(c.kda_head_dim),
            .conv_kernel = try u32Cast(c.conv_kernel),
            .eps = c.kda_eps,
            .lower_bound = c.kda_lower_bound,
        },
        .weights = .{
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_beta = w_beta,
            .w_f_a = w_f_a,
            .w_f_b = w_f_b,
            .w_g_a = w_g_a,
            .w_g_b = w_g_b,
            .conv_q = conv_q,
            .conv_k = conv_k,
            .conv_v = conv_v,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .o_norm = o_norm,
            .o_proj = o_proj,
        },
    };
}

const MlaResult = struct {
    shape: mla_mod.Shape,
    weights: mla_mod.Weights,
    index_shape: indexer.Shape,
    index_weights: indexer.Weights,
    w_q_a: Tensor,
    ln_q_a: []const f32,
};

fn buildMla(b: *Builder, i: usize, c: Constants) Error!MlaResult {
    const heads_qk = std.math.mul(u64, c.heads, c.qk_head_dim) catch return error.Malformed;
    const heads_v = std.math.mul(u64, c.heads, c.v_head_dim) catch return error.Malformed;

    const w_q_a = try blkMatrix(b, i, "attn_q_a.weight", &[_]u64{ c.q_lora, c.hidden });
    const ln_q_a = try blkF32(b, i, "attn_q_a_norm.weight", &[_]u64{c.q_lora});
    const w_q_b = try blkMatrix(b, i, "attn_q_b.weight", &[_]u64{ heads_qk, c.q_lora });
    const w_kv_a = try blkMatrix(b, i, "attn_kv_a_mqa.weight", &[_]u64{ c.kv_lora, c.hidden });
    const ln_kv_a = try blkF32(b, i, "attn_kv_a_norm.weight", &[_]u64{c.kv_lora});
    const w_o = try blkMatrix(b, i, "attn_output.weight", &[_]u64{ c.hidden, heads_v });
    // attn_k_b / attn_v_b already carry the orientation mla.step wants, so they are
    // only reshaped from rank 3 to rank 2, never transposed like splitKvB does.
    const w_uk = try blkMatrix3to2(b, i, "attn_k_b.weight", &[_]u64{ c.heads, c.kv_lora, c.qk_head_dim });
    const w_uv = try blkMatrix3to2(b, i, "attn_v_b.weight", &[_]u64{ c.heads, c.v_head_dim, c.kv_lora });

    const idx_heads_di = std.math.mul(u64, c.idx_heads, c.idx_di) catch return error.Malformed;

    const w_q_b_idx = try blkMatrix(b, i, "indexer.attn_q_b.weight", &[_]u64{ idx_heads_di, c.q_lora });
    const w_k = try blkMatrix(b, i, "indexer.attn_k.weight", &[_]u64{ c.idx_di, c.hidden });
    const k_norm_w = try blkF32(b, i, "indexer.k_norm.weight", &[_]u64{c.idx_di});
    const k_norm_b = try blkF32(b, i, "indexer.k_norm.bias", &[_]u64{c.idx_di});
    const w_weights = try blkF32(b, i, "indexer.proj.weight", &[_]u64{ c.idx_heads, c.hidden });
    const w_gate = try blkMatrix(b, i, "indexer_compressor_gate.weight", &[_]u64{ c.idx_di, c.hidden });
    const ape = try blkF32(b, i, "indexer_compressor_ape.weight", &[_]u64{ c.idx_kpool, c.idx_di });

    return .{
        .shape = .{
            .hidden = try u32Cast(c.hidden),
            .heads = try u32Cast(c.heads),
            .q_lora_rank = try u32Cast(c.q_lora),
            .kv_lora_rank = try u32Cast(c.kv_lora),
            .qk_head_dim = try u32Cast(c.qk_head_dim),
            .v_head_dim = try u32Cast(c.v_head_dim),
            .eps = c.mla_eps,
            .sm_scale = c.sm_scale,
        },
        .weights = .{
            .w_q_a = w_q_a,
            .ln_q_a = ln_q_a,
            .w_q_b = w_q_b,
            .w_kv_a = w_kv_a,
            .ln_kv_a = ln_kv_a,
            .w_uk = w_uk,
            .w_uv = w_uv,
            .w_o = w_o,
        },
        .index_shape = .{
            .hidden = try u32Cast(c.hidden),
            .q_lora_rank = try u32Cast(c.q_lora),
            .index_n_heads = try u32Cast(c.idx_heads),
            .index_head_dim = try u32Cast(c.idx_di),
            .index_kpool = c.idx_kpool,
            .index_topk = c.idx_topk,
            .eps = c.idx_eps,
            .w_scale = c.idx_w_scale,
        },
        .index_weights = .{
            .w_q_b_idx = w_q_b_idx,
            .w_k = w_k,
            .k_norm_w = k_norm_w,
            .k_norm_b = k_norm_b,
            .w_weights = w_weights,
            .w_gate = w_gate,
            .ape = ape,
        },
        .w_q_a = w_q_a,
        .ln_q_a = ln_q_a,
    };
}

fn buildDenseMlp(b: *Builder, i: usize, c: Constants) Error!struct { weights: block.DenseFfn, params: block.FfnParams } {
    const norm_weight = try blkF32(b, i, "ffn_norm.weight", &[_]u64{c.hidden});
    const gate = try blkMatrix(b, i, "ffn_gate.weight", &[_]u64{ c.dense_ffn, c.hidden });
    const up = try blkMatrix(b, i, "ffn_up.weight", &[_]u64{ c.dense_ffn, c.hidden });
    const down = try blkMatrix(b, i, "ffn_down.weight", &[_]u64{ c.hidden, c.dense_ffn });

    return .{
        .weights = .{ .norm_weight = norm_weight, .gate = gate, .up = up, .down = down },
        .params = .{ .eps = c.ffn_eps, .swiglu_limit = c.swiglu_limit[i] },
    };
}

fn buildSparseMlp(b: *Builder, i: usize, c: Constants) Error!struct { weights: block.SparseFfn, params: block.MoeParams } {
    const norm_weight = try blkF32(b, i, "ffn_norm.weight", &[_]u64{c.hidden});
    const router = try blkMatrix(b, i, "ffn_gate_inp.weight", &[_]u64{ c.experts, c.hidden });
    const router_bias = try blkF32(b, i, "exp_probs_b.bias", &[_]u64{c.experts});
    const gate_exps = try blkMatrix(b, i, "ffn_gate_exps.weight", &[_]u64{ c.experts, c.moe_ffn, c.hidden });
    const up_exps = try blkMatrix(b, i, "ffn_up_exps.weight", &[_]u64{ c.experts, c.moe_ffn, c.hidden });
    const down_exps = try blkMatrix(b, i, "ffn_down_exps.weight", &[_]u64{ c.experts, c.hidden, c.moe_ffn });
    const shared_gate = try blkMatrix(b, i, "ffn_gate_shexp.weight", &[_]u64{ c.shared_ffn, c.hidden });
    const shared_up = try blkMatrix(b, i, "ffn_up_shexp.weight", &[_]u64{ c.shared_ffn, c.hidden });
    const shared_down = try blkMatrix(b, i, "ffn_down_shexp.weight", &[_]u64{ c.hidden, c.shared_ffn });

    return .{
        .weights = .{
            .norm_weight = norm_weight,
            .router = router,
            .router_bias = router_bias,
            .gate_exps = gate_exps,
            .up_exps = up_exps,
            .down_exps = down_exps,
            .shared = .{ .gate = shared_gate, .up = shared_up, .down = shared_down },
        },
        // swiglu_clamp_exp and swiglu_clamp_shexp agree on every block this loader has
        // seen, and block.sparseFfn has only one clamp slot shared by the routed and
        // shared experts, so the shared expert's own clamp array goes unused.
        .params = .{
            .ffn = .{ .eps = c.ffn_eps, .swiglu_limit = c.swiglu_limit[i] },
            .router = .{ .top_k = c.router_top_k, .normalize = c.router_normalize, .scale = c.router_scale },
        },
    };
}

fn buildHc(b: *Builder, i: usize, comptime prefix: []const u8, c: Constants) Error!mhc.Weights {
    const fn_w = try blkMatrix(b, i, prefix ++ "_fn.weight", &[_]u64{ c.mixes_len, c.streams_hidden });
    const hc_scale = try blkF32(b, i, prefix ++ "_scale.weight", &[_]u64{3});
    const hc_base = try blkF32(b, i, prefix ++ "_base.weight", &[_]u64{c.mixes_len});
    return .{ .fn_w = fn_w, .hc_scale = hc_scale, .hc_base = hc_base };
}

fn buildLayer(b: *Builder, i: usize, config: Config, c: Constants) Error!hybrid.Layer {
    const attn_norm = try blkF32(b, i, "attn_norm.weight", &[_]u64{c.hidden});

    const attn_kind = config.attentionAt(i) catch return error.Malformed;
    const attn: hybrid.Attention = switch (attn_kind) {
        .linear => blk: {
            const r = try buildKda(b, i, c);
            break :blk .{ .kda = .{ .shape = r.shape, .weights = r.weights } };
        },
        .sparse => blk: {
            const r = try buildMla(b, i, c);
            break :blk .{ .mla = .{
                .shape = r.shape,
                .weights = r.weights,
                .index_shape = r.index_shape,
                .index_weights = r.index_weights,
                .w_q_a = r.w_q_a,
                .ln_q_a = r.ln_q_a,
            } };
        },
    };

    const mlp_kind = config.mlpAt(i) catch return error.Malformed;
    const mlp: hybrid.Mlp = switch (mlp_kind) {
        .dense => blk: {
            const r = try buildDenseMlp(b, i, c);
            break :blk .{ .dense = .{ .weights = r.weights, .params = r.params } };
        },
        .sparse => blk: {
            const r = try buildSparseMlp(b, i, c);
            break :blk .{ .sparse = .{ .weights = r.weights, .params = r.params } };
        },
    };

    const hc_attn = try buildHc(b, i, "hc_attn", c);
    const hc_ffn = try buildHc(b, i, "hc_ffn", c);

    return .{
        .attn_norm = attn_norm,
        .attn = attn,
        .mlp = mlp,
        .hc_attn = hc_attn,
        .hc_ffn = hc_ffn,
    };
}

/// The next token prediction block. It is an ordinary sparse attention layer with no
/// hyper-connection weights, wrapped in the three `nextn` tensors and a head norm.
fn buildMtp(b: *Builder, i: usize, c: Constants, shape: hybrid.Shape) Error!mtp.Weights {
    const r = try buildMla(b, i, c);
    const mlp = try buildSparseMlp(b, i, c);

    return .{
        .enorm = try blkF32(b, i, "nextn.enorm.weight", &[_]u64{c.hidden}),
        .hnorm = try blkF32(b, i, "nextn.hnorm.weight", &[_]u64{c.hidden}),
        .eh_proj = try blkMatrix(b, i, "nextn.eh_proj.weight", &[_]u64{ c.hidden, 2 * c.hidden }),
        .head_norm = try blkF32(b, i, "nextn.shared_head_norm.weight", &[_]u64{c.hidden}),
        .attn_norm = try blkF32(b, i, "attn_norm.weight", &[_]u64{c.hidden}),
        .mla_shape = r.shape,
        .mla_weights = .{
            .w_q_a = r.w_q_a,
            .ln_q_a = r.ln_q_a,
            .w_q_b = r.weights.w_q_b,
            .w_kv_a = r.weights.w_kv_a,
            .ln_kv_a = r.weights.ln_kv_a,
            .w_uk = r.weights.w_uk,
            .w_uv = r.weights.w_uv,
            .w_o = r.weights.w_o,
        },
        .index_shape = r.index_shape,
        .index_weights = r.index_weights,
        .mlp_weights = mlp.weights,
        .mlp_params = mlp.params,
        .shape = .{
            .hidden = shape.hidden,
            .norm_eps = shape.norm_eps,
            .rms_eps = shape.rms_eps,
        },
    };
}

pub fn load(allocator: std.mem.Allocator, store: *Store, config: Config) Error!Model {
    if (!std.mem.eql(u8, config.architecture, "glm5next")) return error.UnsupportedArchitecture;

    const hidden: u64 = config.embedding_length;
    const streams = config.hyper_connection.streams;
    if (hidden == 0 or streams == 0) return error.Malformed;

    const main_layers = std.math.sub(u32, config.block_count, config.nextn_predict_layers) catch return error.Malformed;
    const mtp_present = config.nextn_predict_layers > 0;

    const heads: u64 = config.attention.head_count;
    const p = std.math.mul(u64, heads, config.kda.head_dim) catch return error.Malformed;
    const heads_di = std.math.mul(u64, config.indexer.head_count, config.indexer.key_length) catch return error.Malformed;

    const streams_u64: u64 = streams;
    const mixes_len = std.math.add(
        u64,
        std.math.mul(u64, streams_u64, 2) catch return error.Malformed,
        std.math.mul(u64, streams_u64, streams_u64) catch return error.Malformed,
    ) catch return error.Malformed;
    const streams_hidden = std.math.mul(u64, streams_u64, hidden) catch return error.Malformed;

    const c = Constants{
        .hidden = hidden,
        .heads = heads,
        .kda_head_dim = config.kda.head_dim,
        .p = p,
        .conv_kernel = config.kda.conv_kernel,
        .qk_head_dim = config.attention.key_length_mla,
        .v_head_dim = config.attention.value_length_mla,
        .kv_lora = config.attention.kv_lora_rank,
        .q_lora = config.attention.q_lora_rank,
        .idx_heads = config.indexer.head_count,
        .idx_di = config.indexer.key_length,
        .idx_kpool = config.indexer.kpool,
        .idx_topk = config.indexer.top_k,
        .dense_ffn = config.feed_forward_length,
        .experts = config.moe.expert_count,
        .moe_ffn = config.moe.feed_forward_length,
        .shared_ffn = config.moe.shared_feed_forward_length,
        .mixes_len = mixes_len,
        .streams_hidden = streams_hidden,
        .kda_eps = config.attention.rms_eps,
        .mla_eps = config.attention.rms_eps,
        .idx_eps = config.attention.eps,
        .ffn_eps = config.attention.rms_eps,
        .sm_scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(config.attention.key_length_mla))),
        .idx_w_scale = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(heads_di))),
        .kda_lower_bound = config.kda.gate_lower_bound,
        .router_top_k = config.moe.used_count,
        .router_normalize = config.moe.weights_norm,
        .router_scale = config.moe.weights_scale,
        .swiglu_limit = config.swiglu_clamp_exp,
    };

    var b = Builder{ .allocator = allocator, .store = store };
    errdefer b.deinit();

    try b.layers.ensureTotalCapacity(allocator, main_layers);

    var i: usize = 0;
    while (i < main_layers) : (i += 1) {
        const layer = try buildLayer(&b, i, config, c);
        b.layers.appendAssumeCapacity(layer);
    }

    // The embedding table and the output head stay quantized: dequantizing both would
    // cost about 4.7 GiB of f32 where they occupy 1.1 GiB packed, and the embedding is a
    // lookup that only ever needs one row at a time.
    const embed = try b.matrix("token_embd.weight", &[_]u64{ config.vocab_size, hidden });
    const final_norm = try b.f32Vec("output_norm.weight", &[_]u64{hidden});
    const lm_head = try b.matrix("output.weight", &[_]u64{ config.vocab_size, hidden });

    // The GGUF carries no key for the hyper-connection post multiplier, so this is the
    // reference default for a checkpoint that does not state one. A checkpoint with a
    // non-default `mhc_post_mult_value` cannot be distinguished here, because the
    // conversion drops it.
    const post_mult: f32 = 2.0;

    const shape = hybrid.Shape{
        .streams = streams,
        .hidden = config.embedding_length,
        .vocab = config.vocab_size,
        .norm_eps = config.attention.rms_eps,
        .rms_eps = config.attention.rms_eps,
        .hc_eps = config.hyper_connection.epsilon,
        .post_mult = post_mult,
        .sinkhorn_repeat = config.hyper_connection.sinkhorn_iterations,
    };

    // A checkpoint that carries the block but not every tensor of it is not an error: the
    // main stack still runs, and only the drafting is unavailable.
    const mtp_weights: ?mtp.Weights = if (mtp_present)
        buildMtp(&b, main_layers, c, shape) catch null
    else
        null;

    return .{
        .allocator = allocator,
        .shape = shape,
        .weights = .{
            .embed = embed,
            .layers = b.layers.items,
            .final_norm = final_norm,
            .lm_head = lm_head,
        },
        .mtp = mtp_weights,
        .mtp_present = mtp_present,
        .layers = b.layers,
        .f32_owned = b.f32_owned,
        .dims_owned = b.dims_owned,
    };
}

test "active matrices skip resident experts and retain unpacked gate and up rows" {
    var active = Active{ .allocator = std.testing.allocator };
    defer active.tensors.deinit(std.testing.allocator);
    const data = [_]u8{ 1, 2, 3, 4 };
    const t = Tensor{ .name = "test", .dims = &.{1}, .quant = .f32, .data = &data };
    var owned: [4]u8 align(std.heap.page_size_min) = @splat(9);
    var w = block.SparseFfn{
        .router = t,
        .norm_weight = &.{},
        .router_bias = null,
        .gate_exps = t,
        .up_exps = t,
        .down_exps = t,
        .packed_gate_up = &owned,
        .resident_down = &owned,
        .shared = .{ .gate = t, .up = t, .down = t },
    };
    try active.sparse(&w);
    try std.testing.expectEqual(4, active.tensors.items.len);
    var other = w;
    other.packed_gate_up = null;
    other.resident_down = null;
    other.shared = null;
    try active.sparse(&other);
    try std.testing.expectEqual(8, active.tensors.items.len);
    var dst: [8 * 64]u8 = undefined;
    active.copy(&.{}, &dst);
    try std.testing.expect(w.gate_exps.data.ptr == data[0..].ptr);
    try std.testing.expect(w.up_exps.data.ptr == data[0..].ptr);
    try std.testing.expect(w.down_exps.data.ptr == data[0..].ptr);
    try std.testing.expect(w.shared.?.down.data.ptr != data[0..].ptr);
    for (active.tensors.items, 0..) |tensor, i| {
        try std.testing.expect(tensor.data.ptr == dst[i * 64 ..].ptr);
        try std.testing.expectEqualSlices(u8, &data, tensor.data);
    }
}
