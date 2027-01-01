//! Runtime matrix kernels. Vulcan describes them; Anvil owns compilation, memory, dispatch,
//! and synchronization. Augur consequently has no dependency on a vendor runtime or loader.

const std = @import("std");
const anvil = @import("anvil");
const ir = @import("vulcan-ir");
const gpu = @import("vulcan-gpu");
const gpu_dot = @import("gpu_dot.zig");
const numa = @import("augur-weights").numa;
const quant_mod = @import("augur-weights").quant;

const timing = @import("profile.zig");
const Function = ir.function.Function;
const Value = ir.function.Value;

pub const Error = anvil.Error;
pub const ArtifactCache = anvil.Session.ArtifactCache;

fn slabSize(payload: usize) usize {
    return std.mem.alignForward(usize, payload, 256);
}

/// What `Compute` allocates when no slab has room for `size` bytes.
fn slabBytes(size: usize) usize {
    return @max(size, if (size < 1024 * 1024) @as(usize, 1024 * 1024) else 512 * 1024 * 1024);
}

/// What a limit always keeps free of weights, for activations and results.
pub const scratch_room = 16 * 1024 * 1024;

/// Counts the device memory that weights will take, without a device. Add the packed size of
/// each group of matrices in the order that they go up.
pub const SlabPlan = struct {
    total: usize = 0,
    room: usize = 0,

    pub fn add(self: *SlabPlan, payload: usize) void {
        const size = slabSize(payload);
        if (size > self.room) {
            self.room = slabBytes(size);
            self.total += self.room;
        }
        self.room -= size;
    }
};

/// Device memory a model needs.
pub const Need = struct {
    weights: usize = 0,
    /// Carried state, and an estimate for the channel, the kernels and the activations.
    other: usize = 0,
    /// Whether a part of the model on the device is of no use.
    whole: bool = false,

    pub const session = 512 * 1024 * 1024;

    pub fn total(self: Need) usize {
        return self.weights + self.other;
    }

    /// The smallest budget that is worth a placement. A quarter of the weights still saves more
    /// time than the launches cost, by estimate.
    pub fn least(self: Need) usize {
        return if (self.whole) self.total() else self.weights / 4 + self.other;
    }
};

pub fn nvidiaDevices() u32 {
    return anvil.nvidia.deviceCount();
}

/// The memory of an NVIDIA device, or null when the driver interface does not say.
pub fn nvidiaMemory(allocator: std.mem.Allocator, ordinal: u32) Error!?u64 {
    var device = try anvil.createDevice(allocator, .nvidia, ordinal);
    defer device.deinit();
    return device.info().total_memory_bytes;
}

test "a slab plan counts what the slabs of a device take" {
    var plan: SlabPlan = .{};
    const mib = 1024 * 1024;
    plan.add(300 * mib);
    try std.testing.expectEqual(512 * mib, plan.total);
    plan.add(212 * mib);
    try std.testing.expectEqual(512 * mib, plan.total);
    plan.add(1000);
    try std.testing.expectEqual(513 * mib, plan.total);
    plan.add(700 * mib);
    try std.testing.expectEqual(1213 * mib, plan.total);
}

/// An Anvil device, session, and Augur's compiled quantized kernels. `init` takes ownership
/// of the device. This keeps backend selection outside the engine while all resource handling
/// and kernel loading stays behind Anvil's vendor-neutral interface.
pub const Compute = struct {
    const nv_widths = [_]usize{ 2048, 4096, 8192, 1536, 16384 };
    const WeightKey = struct { address: usize, bytes: usize, kind: quant_mod.QuantType = .f32 };
    const ExpertLayer = struct {
        buffer: anvil.Buffer(u8),
        rows: usize,
        bytes: usize,
    };
    const ScratchRole = enum { out, x, xd, xq };
    const ScratchSet = struct {
        f32_out: ?anvil.Buffer(f32) = null,
        f32_out_len: usize = 0,
        f32_x: ?anvil.Buffer(f32) = null,
        f32_x_len: usize = 0,
        f32_xd: ?anvil.Buffer(f32) = null,
        f32_xd_len: usize = 0,
        i8_xq: ?anvil.Buffer(i8) = null,
        i8_xq_len: usize = 0,
        staging: []align(std.heap.page_size_min) u8 = &.{},
        activation: std.ArrayList(i8) = .empty,
        pair_results: std.ArrayList(f32) = .empty,
        q6_planes: std.ArrayList(f32) = .empty,
    };
    const WeightCache = std.AutoHashMap(WeightKey, anvil.Buffer(u8));
    const GroupKey = struct {
        nv_tiles: usize = 0,
        matrices: [6]WeightKey = @splat(.{ .address = 0, .bytes = 0 }),
    };
    const GroupCache = std.AutoHashMap(GroupKey, Region);
    const Region = struct { buffer: anvil.Buffer(u8), offset: u32 };
    const Slab = struct { buffer: anvil.Buffer(u8), used: usize = 0 };
    const RegionCache = std.AutoHashMap(WeightKey, Region);
    const ScratchCache = std.AutoHashMap(std.Thread.Id, *ScratchSet);

    allocator: std.mem.Allocator,
    host: ?@import("host_dot.zig").Kernels,
    creator_thread: std.Thread.Id,
    device: anvil.Device,
    session: anvil.Session,
    f32: anvil.Kernel,
    q8_0: anvil.Kernel,
    q8_pair: [2]?anvil.Kernel = @splat(null),
    q6_pair: ?anvil.Kernel = null,
    bf16: [2]?anvil.Kernel = @splat(null),
    /// The same kernels for two activations at once.
    bf16_many: [3][2]?anvil.Kernel = @splat(@splat(null)),
    q8_many: [3]?anvil.Kernel = @splat(null),
    /// The Q8_0 row kernel with an output row and an activation offset, for grouped launches.
    q8_group: ?anvil.Kernel = null,
    /// Matrices that `q8Prepare` copied. Only these take the grouped Q8_0 path.
    q8_prepared: std.AutoHashMapUnmanaged(WeightKey, void) = .empty,
    /// Four words per lane per iteration when the row length allows it.
    bf16_wide: bool = true,
    /// Projections of a batched pass that did not take a grouped device launch.
    fallbacks: u64 = 0,
    /// Synchronizations spent on bf16 groups. Tests and the CLI read it.
    syncs: u64 = 0,
    /// Bytes in the device buffers for weights, experts and activations. Any thread may read it.
    held: std.atomic.Value(u64) = .init(0),
    /// Counts the same bytes in a place that outlives this value.
    meter: ?*std.atomic.Value(u64) = null,
    /// The part of `held` for activations and results.
    scratch_bytes: usize = 0,
    /// The most that `held` may reach. With a limit, only matrices that `prepare` or the other
    /// prepare functions took go to an NVIDIA device, and `takes` tells which ones.
    limit: ?usize = null,
    /// Submissions to the device for bf16 groups.
    launches: u64 = 0,
    nvfp4: bool = false,
    expert_rows: usize = 0,
    moe_schedule: ?MoeSchedule = null,
    route_stats: ?RouteStats = null,
    attention_time: ?*timing.LayerTiming.DeviceTime = null,
    expert_kernel: ?anvil.Kernel = null,
    expert_kernel_rows: usize = 0,
    expert_layers: std.AutoHashMapUnmanaged(usize, ExpertLayer) = .empty,
    packing_pool: ?*anvil.native.scheduler.Pool = null,
    nv_kernels: [2 * nv_widths.len]?anvil.Kernel = @splat(null),
    iq3_s: anvil.Kernel,
    iq4_xs: anvil.Kernel,
    q6_k: anvil.Kernel,
    iq3_grid: anvil.Buffer(i8),
    iq4_grid: anvil.Buffer(i8),
    half_scales: ?anvil.Buffer(f32),
    weights: WeightCache,
    groups: GroupCache,
    regions: RegionCache,
    slabs: std.ArrayList(Slab) = .empty,
    scratch_sets: ScratchCache,
    cache_mutex: std.atomic.Mutex = .unlocked,

    pub fn init(allocator: std.mem.Allocator, device_value: anvil.Device) Error!Compute {
        return initCached(allocator, device_value, null);
    }

    fn initCached(allocator: std.mem.Allocator, device_value: anvil.Device, cache: ?*ArtifactCache) Error!Compute {
        var device = device_value;
        errdefer device.deinit();
        var session = try device.createSession(allocator, try anvil.TenantId.init(1));
        errdefer session.deinit();
        session.artifacts = cache;

        var f32_func = Function.init(allocator);
        defer f32_func.deinit();
        try buildF32RowDot(&f32_func);
        var f32_kernel = try session.compile(&f32_func);
        errdefer f32_kernel.deinit(session) catch {};

        const nvidia = onNvidia(device);
        var q8_func = Function.init(allocator);
        defer q8_func.deinit();
        if (nvidia) try gpu_dot.build(&q8_func, .q8_0) else try buildQ8_0RowDot(&q8_func, false);
        var q8 = try session.compile(&q8_func);
        errdefer q8.deinit(session) catch {};

        var iq3_func = Function.init(allocator);
        defer iq3_func.deinit();
        if (nvidia) try gpu_dot.build(&iq3_func, .iq3_s) else try buildIQ3_SRowDot(&iq3_func, false);
        var iq3 = try session.compile(&iq3_func);
        errdefer iq3.deinit(session) catch {};

        var iq4_func = Function.init(allocator);
        defer iq4_func.deinit();
        if (nvidia) try gpu_dot.build(&iq4_func, .iq4_xs) else try buildIQ4_XSRowDot(&iq4_func);
        var iq4 = try session.compile(&iq4_func);
        errdefer iq4.deinit(session) catch {};

        var q6_func = Function.init(allocator);
        defer q6_func.deinit();
        if (nvidia) try gpu_dot.build(&q6_func, .q6_k) else try buildQ6_KRowDot(&q6_func);
        var q6 = try session.compile(&q6_func);
        errdefer q6.deinit(session) catch {};

        var grid = try session.createBuffer(i8, iq3s_signed_flat.len, .device_local);
        errdefer grid.deinit(session) catch {};
        try grid.upload(session, 0, &iq3s_signed_flat);
        var iq4_grid = try session.createBuffer(i8, 16, .device_local);
        errdefer iq4_grid.deinit(session) catch {};
        try iq4_grid.upload(session, 0, &quant_mod.iq_grid.kvalues_iq4nl);

        var half_scales: ?anvil.Buffer(f32) = null;
        errdefer if (half_scales) |*buf| buf.deinit(session) catch {};
        if (nvidia) {
            const values = try allocator.alloc(f32, 65536);
            defer allocator.free(values);
            for (values, 0..) |*v, bits| v.* = @floatCast(@as(f16, @bitCast(@as(u16, @intCast(bits)))));
            half_scales = try session.createBuffer(f32, values.len, .device_local);
            try half_scales.?.upload(session, 0, values);
        }
        return .{
            .host = try @import("host_dot.zig").Kernels.initCached(allocator, cache),
            .half_scales = half_scales,
            .allocator = allocator,
            .creator_thread = std.Thread.getCurrentId(),
            .device = device,
            .session = session,
            .f32 = f32_kernel,
            .q8_0 = q8,
            .iq3_s = iq3,
            .iq4_xs = iq4,
            .q6_k = q6,
            .iq3_grid = grid,
            .iq4_grid = iq4_grid,
            .weights = WeightCache.init(allocator),
            .groups = GroupCache.init(allocator),
            .regions = RegionCache.init(allocator),
            .scratch_sets = ScratchCache.init(allocator),
        };
    }

    /// Select Anvil's preferred available backend. Embedders can pass an explicit Anvil
    /// device to `init` when scheduling or tenancy policy requires one.
    pub fn initDefault(allocator: std.mem.Allocator) Error!Compute {
        return init(allocator, try anvil.createDefaultDevice(allocator));
    }

    pub fn initNamed(
        allocator: std.mem.Allocator,
        name: []const u8,
        ordinal: u32,
    ) Error!Compute {
        return initNamedCached(allocator, name, ordinal, null);
    }

    pub fn initNamedCached(allocator: std.mem.Allocator, name: []const u8, ordinal: u32, cache: ?*ArtifactCache) Error!Compute {
        if (std.mem.eql(u8, name, "auto")) return initCached(allocator, try anvil.createDefaultDevice(allocator), cache);
        const backend: anvil.BackendKind = if (std.mem.eql(u8, name, "cpu") or
            std.mem.eql(u8, name, "jit"))
            .native
        else
            std.meta.stringToEnum(anvil.BackendKind, name) orelse return error.InvalidArgument;
        return initCached(allocator, try anvil.createDevice(allocator, backend, ordinal), cache);
    }

    pub fn deinit(self: *Compute) void {
        self.release() catch |err| std.log.err("Anvil teardown failed, retaining device resources ({t})", .{err});
        self.* = undefined;
    }

    /// Gives everything back to the device. On an error the device keeps what it did not give
    /// back, which `held` and `meter` still count, and this value must not be used again.
    pub fn release(self: *Compute) Error!void {
        // A failed dispatch may still own the buffers. Keep them alive if
        // the backend cannot establish that its engines are quiescent.
        try self.session.synchronize();
        var failure: ?Error = null;
        if (self.host) |*host| host.deinit();
        var weight_it = self.weights.valueIterator();
        while (weight_it.next()) |weight| self.drop(weight, &failure);
        self.weights.deinit();
        self.groups.deinit();
        var layers = self.expert_layers.valueIterator();
        while (layers.next()) |layer| self.drop(&layer.buffer, &failure);
        self.expert_layers.deinit(self.allocator);
        self.regions.deinit();
        for (self.slabs.items) |*slab| self.drop(&slab.buffer, &failure);
        self.slabs.deinit(self.allocator);
        var scratch_it = self.scratch_sets.valueIterator();
        while (scratch_it.next()) |set_ptr| {
            const set = set_ptr.*;
            if (set.f32_out) |*buffer| self.drop(buffer, &failure);
            if (set.f32_x) |*buffer| self.drop(buffer, &failure);
            if (set.f32_xd) |*buffer| self.drop(buffer, &failure);
            if (set.i8_xq) |*buffer| self.drop(buffer, &failure);
            if (set.staging.len != 0) std.heap.page_allocator.free(set.staging);
            set.activation.deinit(self.allocator);
            set.pair_results.deinit(self.allocator);
            set.q6_planes.deinit(self.allocator);
            self.allocator.destroy(set);
        }
        self.scratch_sets.deinit();
        self.q8_prepared.deinit(self.allocator);

        // Not counted, so they only have to go.
        if (self.half_scales) |*buf| keep(&failure, buf.deinit(self.session));
        keep(&failure, self.iq3_grid.deinit(self.session));
        keep(&failure, self.iq4_grid.deinit(self.session));
        for ([_]*anvil.Kernel{ &self.iq3_s, &self.iq4_xs, &self.q6_k, &self.q8_0, &self.f32 }) |kernel| keep(&failure, kernel.deinit(self.session));
        for (&self.q8_pair) |*slot| self.dropKernel(slot, &failure);
        for (&self.nv_kernels) |*slot| self.dropKernel(slot, &failure);
        for (&self.bf16) |*slot| self.dropKernel(slot, &failure);
        for (&self.bf16_many) |*pair| for (pair) |*slot| self.dropKernel(slot, &failure);
        for (&self.q8_many) |*slot| self.dropKernel(slot, &failure);
        for ([_]*?anvil.Kernel{ &self.expert_kernel, &self.q6_pair, &self.q8_group }) |slot| self.dropKernel(slot, &failure);

        // The session cannot end while it still has resources.
        if (failure) |err| return err;
        self.session.deinit();
        self.device.deinit();
    }

    fn keep(failure: *?Error, result: Error!void) void {
        result catch |err| {
            failure.* = failure.* orelse err;
        };
    }

    fn drop(self: *Compute, buffer: anytype, failure: *?Error) void {
        const bytes = buffer.raw.byte_count;
        buffer.deinit(self.session) catch |err| return keep(failure, err);
        self.refund(bytes);
    }

    fn dropKernel(self: *Compute, slot: *?anvil.Kernel, failure: *?Error) void {
        if (slot.*) |*kernel| keep(failure, kernel.deinit(self.session));
    }

    pub fn canRun(self: *const Compute) bool {
        return self.creator_thread == std.Thread.getCurrentId();
    }

    pub fn isNvidia(self: *const Compute) bool {
        return onNvidia(self.device);
    }

    /// The fake device of Anvil stands in for a card in tests of placement and memory. It does
    /// not run kernels.
    fn onNvidia(device: anvil.Device) bool {
        return switch (device.info().id.backend) {
            .nvidia, .fake => true,
            else => false,
        };
    }

    /// Matrices that one launch multiplies with the same activation.
    pub const Group = struct { matrices: []const []const u8, kind: quant_mod.QuantType, cols: usize };

    /// Whether the kernels of this device may be used for the matrices. Always true without a
    /// limit.
    pub fn takes(self: *const Compute, group: Group) bool {
        if (self.limit == null) return true;
        if (!self.isNvidia()) {
            // The native kernels copy a matrix when they first see it, in tiles for this kind.
            const bytes = group.matrices[0];
            const first = if (group.kind == .iq4_xs) @min(bytes.len, 4096 * (group.cols / 256) * 136) else bytes.len;
            return self.weights.contains(.{ .address = @intFromPtr(bytes.ptr), .bytes = first }) or bytes.len <= self.room();
        }
        if (self.nvTiles(group)) |tiles| return self.groups.contains(groupKey(group.matrices, tiles));
        if (group.matrices.len > 1) return self.groups.contains(groupKey(group.matrices, 0));
        return self.regions.contains(regionKey(group.matrices[0], group.kind));
    }

    /// Copies the matrices to an NVIDIA device in the form that their launch reads. False when
    /// the limit has no room for them.
    pub fn prepare(self: *Compute, group: Group) Error!bool {
        if (!self.isNvidia() or self.half_scales == null) return error.InvalidArgument;
        if (self.nvTiles(group)) |tiles| {
            const key = groupKey(group.matrices, tiles);
            if (self.groups.contains(key)) return true;
            if (!self.fits(self.groupBytes(group))) return false;
            _ = try self.nvRegion(key, group.matrices, tiles, rowsOf(group) / 16);
            return true;
        }
        const payload = self.groupBytes(group);
        if (group.matrices.len == 1) {
            if (!self.regions.contains(regionKey(group.matrices[0], group.kind)) and !self.fits(payload)) return false;
            _ = try self.quantWeights(group.matrices[0], group.kind);
        } else {
            if (group.kind != .q8_0) return error.InvalidArgument;
            if (!self.groups.contains(groupKey(group.matrices, 0)) and !self.fits(payload)) return false;
            _ = try self.groupRegion(group.matrices, group.cols / 32, rowsOf(group));
        }
        return true;
    }

    /// Bytes that `prepare` takes for the group.
    pub fn groupBytes(self: *const Compute, group: Group) usize {
        return deviceBytes(group, self.nvfp4);
    }

    /// The same without a device.
    pub fn deviceBytes(group: Group, nvfp4: bool) usize {
        if (tilesOf(group, nvfp4)) |tiles| return rowsOf(group) / 16 * tiles * 576;
        var bytes: usize = 0;
        for (group.matrices) |matrix| bytes += packedSize(matrix.len, group.kind);
        return bytes;
    }

    fn rowsOf(group: Group) usize {
        var bytes: usize = 0;
        for (group.matrices) |matrix| bytes += matrix.len;
        return bytes / (group.cols / 32 * 34);
    }

    /// Bytes of a matrix in the layout of the device.
    fn packedSize(bytes: usize, kind: quant_mod.QuantType) usize {
        return switch (kind) {
            .q8_0 => std.mem.alignForward(usize, bytes / 34, gpu_dot.lanes) * gpu_dot.packed_block,
            .q6_k => std.mem.alignForward(usize, bytes / 210, 2) * gpu_dot.q6_block,
            else => bytes,
        };
    }

    fn regionKey(bytes: []const u8, kind: quant_mod.QuantType) WeightKey {
        return .{ .address = @intFromPtr(bytes.ptr), .bytes = bytes.len, .kind = kind };
    }

    fn groupKey(matrices: []const []const u8, nv_tiles: usize) GroupKey {
        var key: GroupKey = .{ .nv_tiles = nv_tiles };
        for (matrices, 0..) |matrix, i| {
            key.matrices[i] = .{ .address = @intFromPtr(matrix.ptr), .bytes = matrix.len };
            if (nv_tiles != 0) key.matrices[i].kind = .q8_0;
        }
        return key;
    }

    /// The width of the NVFP4 launch that these matrices take, or null when they take another.
    fn nvTiles(self: *const Compute, group: Group) ?usize {
        return tilesOf(group, self.nvfp4);
    }

    fn tilesOf(group: Group, nvfp4: bool) ?usize {
        if (!nvfp4 or group.kind != .q8_0 or std.mem.findScalar(usize, &nv_widths, group.cols) == null) return null;
        const tiles = group.cols / 64;
        for (group.matrices) |matrix| if (matrix.len == 0 or matrix.len % (tiles * 16 * 68) != 0) return null;
        return if (rowsOf(group) % 64 == 0) tiles else null;
    }

    /// Bytes of weights that the limit still allows.
    fn room(self: *const Compute) usize {
        const limit = self.limit orelse return std.math.maxInt(usize);
        const taken: usize = @intCast(self.held.load(.monotonic));
        return limit -| taken -| (scratch_room -| self.scratch_bytes);
    }

    /// Whether `payload` bytes of weights have a place, in a slab or in a new one.
    pub fn fits(self: *const Compute, payload: usize) bool {
        if (self.limit == null) return true;
        const size = slabSize(payload);
        for (self.slabs.items) |*slab| if (slab.used + size <= slab.buffer.raw.byte_count) return true;
        return size <= self.room();
    }

    /// Makes the buffers for results and activations of these lengths now. Without room for them
    /// a later pass would fail.
    pub fn reserveScratch(self: *Compute, results: usize, activations: usize) Error!void {
        _ = try self.f32Scratch(.out, results);
        _ = try self.f32Scratch(.xd, results);
        _ = try self.f32Scratch(.x, activations);
        _ = try self.i8Scratch(activations / 32 * 36);
    }

    /// Launches the kernels of a matrix that `bf16Prepare` or `q8Prepare` took, with every
    /// number of activations, for the same reason as `prove`.
    pub fn proveDense(self: *Compute, gpa: std.mem.Allocator, weight: []const u8, kind: quant_mod.QuantType, rows: usize, cols: usize) Error!void {
        const out = try gpa.alloc(f32, max_acts * rows);
        defer gpa.free(out);
        const x = try gpa.alloc(f32, cols);
        defer gpa.free(x);
        @memset(x, 0);
        const xq = try gpa.alloc(i8, cols);
        defer gpa.free(xq);
        @memset(xq, 0);
        const xd = x[0 .. cols / 32];
        var outs: [max_acts][]f32 = undefined;
        for (&outs, 0..) |*slice, i| slice.* = out[i * rows ..][0..rows];
        if (kind == .bf16) {
            try self.bf16Items(&.{.{ .out = outs[0], .weight = weight, .x = x }});
            for (2..max_acts + 1) |acts| try self.mixedManyItems(acts, &.{.{ .outs = outs, .weight = weight, .xs = @splat(x) }}, &.{});
        } else {
            try self.q8Items(&.{.{ .out = outs[0], .weight = weight, .xq = xq, .xd = xd }});
            for (2..max_acts + 1) |acts| try self.mixedManyItems(acts, &.{}, &.{.{ .outs = outs, .weight = weight, .xq = @splat(xq), .xd = @splat(xd) }});
        }
    }

    /// Launches the kernels of the group once, with one activation and with two, so that they
    /// are compiled, have their buffers, and fail here if they fail.
    pub fn prove(self: *Compute, gpa: std.mem.Allocator, group: Group) Error!void {
        const rows = switch (group.kind) {
            .q8_0 => rowsOf(group),
            .q6_k => group.matrices[0].len / (group.cols / 256 * 210),
            else => return error.InvalidArgument,
        };
        const out = try gpa.alloc(f32, 2 * rows);
        defer gpa.free(out);
        const x = try gpa.alloc(f32, group.cols);
        defer gpa.free(x);
        @memset(x, 0);
        const outs = [2][]f32{ out[0..rows], out[rows..] };
        if (group.kind == .q6_k) {
            try self.q6_kGemv(outs[0], group.matrices[0], rows, group.cols, x);
            return self.q6Pair(outs, group.matrices[0], .{ x, x });
        }
        const xq = try gpa.alloc(i8, group.cols);
        defer gpa.free(xq);
        @memset(xq, 0);
        const xd = x[0 .. group.cols / 32];
        if (group.matrices.len == 1) {
            try self.q8_0Gemv(outs[0], group.matrices[0], xq, xd, @intCast(xd.len));
        } else try self.q8Group(outs[0], group.matrices, xq, xd);
        return self.q8Pair(outs, group.matrices, .{ xq, xq }, .{ xd, xd });
    }

    /// Place projections with a shared input together so one launch can
    /// compute all rows with a single activation upload and result download.
    pub fn q8Group(self: *Compute, out: []f32, matrices: []const []const u8, xq: []const i8, xd: []const f32) Error!void {
        if (!self.isNvidia() or matrices.len == 0 or matrices.len > 6 or xd.len == 0 or xq.len != xd.len * 32) return error.InvalidArgument;
        if (try self.tryNvGemv(out, matrices, xq, xd, null)) return;
        const region = try self.groupRegion(matrices, xd.len, out.len);
        const result = try self.f32Scratch(.out, out.len);
        try self.launchQ8(out, result, region, xq, xd);
    }

    const NvPack = struct {
        dst: []u8,
        src: []const u8,
        tiles: usize,

        fn run(ctx: *anyopaque, start: usize, end: usize, _: usize) void {
            const work: *const NvPack = @ptrCast(@alignCast(ctx));
            // Each task owns whole 16-row groups, including their scales.
            const first = start * work.tiles;
            const last = end * work.tiles;
            gpu_dot.packNvWeights(work.dst[first * 576 .. last * 576], work.src[first * 16 * 68 .. last * 16 * 68], work.tiles);
        }
    };

    const NvSecond = struct { out: []f32, q: []const i8, d: []const f32 };

    fn tryNvGemv(self: *Compute, out: []f32, matrices: []const []const u8, xq: []const i8, xd: []const f32, second: ?NvSecond) Error!bool {
        if (!self.nvfp4 or !self.isNvidia() or out.len == 0 or out.len % 64 != 0 or xq.len != xd.len * 32) return false;
        const index = std.mem.findScalar(usize, &nv_widths, xq.len) orelse return false;
        const paired = second != null;
        const slot = &self.nv_kernels[if (paired) index + nv_widths.len else index];
        const tiles = xd.len / 2;
        const src_tile = tiles * 16 * 68;
        const dst_tile = tiles * 576;
        var total: usize = 0;
        for (matrices) |matrix| {
            if (matrix.len == 0 or matrix.len % src_tile != 0) return false;
            total += matrix.len / src_tile;
        }
        if (total != out.len / 16) return error.InvalidArgument;
        if (slot.* == null) {
            var f = Function.init(self.allocator);
            defer f.deinit();
            try gpu_dot.buildNvGemv(&f, @intCast(tiles), paired);
            slot.* = try self.session.compile(&f);
        }
        const region = try self.nvRegion(groupKey(matrices, tiles), matrices, tiles, total);
        const set = try self.scratchSet();
        const size = tiles * 40;
        const width: usize = if (paired) 2 else 1;
        try set.activation.resize(self.allocator, size * width);
        gpu_dot.packNvInput(@ptrCast(set.activation.items[0..size]), xq, xd);
        if (second) |other| gpu_dot.packNvInput(@ptrCast(set.activation.items[size..]), other.q, other.d);
        const input = try self.i8Scratch(size * width);
        const result = try self.f32Scratch(.out, out.len * width);
        const args = [_]anvil.Argument{ result.argument(), region.buffer.argument(), input.argument(), anvil.Argument.value(u32, &region.offset) };
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.submitWithUpload(.{ .kernel = &slot.*.?, .grid = try anvil.Dim3.one(@intCast(out.len / 64)), .arguments = &args }, input.raw, std.mem.sliceAsBytes(set.activation.items));
        try self.finishSubmission(submitted);
        if (self.attention_time) |t| t.record(.nvfp4, out.len, xq.len, total * dst_tile, timing.now() - submitted);
        if (second) |other| {
            try set.pair_results.resize(self.allocator, 2 * out.len);
            try self.readResult(result, set.pair_results.items);
            for (out, other.out, 0..) |*a, *b, i| {
                a.* = set.pair_results.items[2 * i] / gpu_dot.weight_multiplier;
                b.* = set.pair_results.items[2 * i + 1] / gpu_dot.weight_multiplier;
            }
        } else {
            try self.readResult(result, out);
            for (out) |*v| v.* /= gpu_dot.weight_multiplier;
        }
        return true;
    }

    fn nvRegion(self: *Compute, key: GroupKey, matrices: []const []const u8, tiles: usize, total: usize) Error!Region {
        if (self.groups.get(key)) |region| return region;
        const src_tile = tiles * 16 * 68;
        const dst_tile = tiles * 576;
        const r = try self.reserveWeights(total * dst_tile);
        const batch = @min(total, 128);
        const staging = try self.uploadScratch(batch * dst_tile);
        var offset: usize = r.offset;
        for (matrices) |matrix| {
            var src = matrix;
            while (src.len != 0) {
                const count = @min(src.len / src_tile, batch);
                const dst = staging[0 .. count * dst_tile];
                var work = NvPack{ .dst = dst, .src = src[0 .. count * src_tile], .tiles = tiles };
                if (self.packing_pool) |pool| {
                    pool.run(count, count, &work, NvPack.run);
                } else NvPack.run(&work, 0, count, 0);
                try r.buffer.upload(self.session, offset, dst);
                src = src[count * src_tile ..];
                offset += dst.len;
            }
        }
        try self.groups.put(key, r);
        return r;
    }

    fn groupRegion(self: *Compute, matrices: []const []const u8, blocks: usize, rows: usize) Error!Region {
        const row_bytes = blocks * 34;
        var bytes: usize = 0;
        for (matrices) |matrix| {
            if (matrix.len % row_bytes != 0 or matrix.len % (34 * gpu_dot.lanes) != 0) return error.InvalidArgument;
            bytes += matrix.len;
        }
        if (bytes != rows * row_bytes) return error.InvalidArgument;
        // One matrix has the same layout alone, and a limit has no room for two copies.
        if (self.limit != null and matrices.len == 1) return self.quantWeights(matrices[0], .q8_0);
        const key = groupKey(matrices, 0);
        const region = self.groups.get(key) orelse blk: {
            const packed_bytes = bytes / 34 * gpu_dot.packed_block;
            const r = try self.reserveWeights(packed_bytes);
            var offset: usize = r.offset;
            for (matrices) |matrix| {
                try self.uploadWeights(.{ .buffer = r.buffer, .offset = @intCast(offset) }, matrix, .q8_0, matrix.len / 34 * gpu_dot.packed_block);
                offset += matrix.len / 34 * gpu_dot.packed_block;
            }
            try self.groups.put(key, r);
            break :blk r;
        };
        return region;
    }

    // Anvil stages a device-local download and waits for its completion.
    // Fetch both contiguous planes together even when the callers' views
    // belong to separate allocations.
    fn downloadPair(self: *Compute, result: *anvil.Buffer(f32), outs: [2][]f32) Error!void {
        const set = try self.scratchSet();
        const rows = outs[0].len;
        try set.pair_results.resize(self.allocator, rows * 2);
        try self.readResult(result, set.pair_results.items);
        @memcpy(outs[0], set.pair_results.items[0..rows]);
        @memcpy(outs[1], set.pair_results.items[rows..]);
    }

    pub fn q8Pair(self: *Compute, outs: [2][]f32, matrices: []const []const u8, xq: [2][]const i8, xd: [2][]const f32) Error!void {
        const blocks = xd[0].len;
        const rows = outs[0].len;
        if (!self.isNvidia() or matrices.len == 0 or matrices.len > 6 or rows == 0 or rows != outs[1].len or
            blocks == 0 or xd[1].len != blocks or xq[0].len != 32 * blocks or xq[1].len != 32 * blocks) return error.InvalidArgument;
        if (self.nvfp4) {
            if (try self.tryNvGemv(outs[0], matrices, xq[0], xd[0], .{ .out = outs[1], .q = xq[1], .d = xd[1] })) return;
        }
        const region = if (matrices.len == 1) blk: {
            if (matrices[0].len != rows * blocks * 34) return error.InvalidArgument;
            break :blk try self.quantWeights(matrices[0], .q8_0);
        } else try self.groupRegion(matrices, blocks, rows);
        const tiled = blocks % gpu_dot.lanes == 0;
        const kernel = &self.q8_pair[@intFromBool(tiled)];
        if (kernel.* == null) {
            var func = Function.init(self.allocator);
            defer func.deinit();
            try gpu_dot.buildPair(&func, tiled);
            kernel.* = try self.session.compile(&func);
        }
        const result = try self.f32Scratch(.out, rows * 2);
        const set = try self.scratchSet();
        const size = blocks * 36;
        try set.activation.resize(self.allocator, 2 * size);
        if (tiled) {
            packPairTiles(set.activation.items, xq, xd);
        } else {
            for (0..2) |i| packActivation(set.activation.items[i * size ..][0..size], xq[i], xd[i]);
        }
        const q = try self.i8Scratch(2 * size);
        try self.submitGpu(&kernel.*.?, rows, result, region, q.argument(), q.argument(), self.iq4_grid.argument(), @intCast(blocks), true, std.mem.sliceAsBytes(set.activation.items));
        try self.downloadPair(result, outs);
    }

    // One device transfer for both the signed bytes and their block scales.
    // The kernel derives the scale address from the number of Q8 blocks.
    fn launchQ8(self: *Compute, out: []f32, result: *anvil.Buffer(f32), region: Region, xq: []const i8, xd: []const f32) Error!void {
        if (xq.len != 32 * xd.len or xd.len == 0) return error.InvalidArgument;
        const set = try self.scratchSet();
        const scales = std.mem.sliceAsBytes(xd);
        const size = xq.len + scales.len;
        try set.activation.resize(self.allocator, size);
        const bytes = set.activation.items;
        packActivation(bytes, xq, xd);
        const q = try self.i8Scratch(size);
        try self.gpuLaunch(&self.q8_0, out, result, region, q.argument(), q.argument(), self.iq4_grid.argument(), @intCast(xd.len), std.mem.sliceAsBytes(bytes));
    }

    // Match the weight layout for full warps. One tile holds the scale
    // plane and eight DP4A planes for each position, adjacent in memory.
    fn packPairTiles(bytes: []i8, xq: [2][]const i8, xd: [2][]const f32) void {
        const lanes = gpu_dot.lanes;
        const span = lanes * gpu_dot.packed_block;
        for (0..xd[0].len / lanes) |tile| {
            inline for (0..2) |t| {
                const dest = bytes[(tile * 2 + t) * span ..][0..span];
                const scales = xd[t][tile * lanes ..][0..lanes];
                @memcpy(dest[0 .. 4 * lanes], @as([]const i8, @ptrCast(std.mem.sliceAsBytes(scales))));
                const values = xq[t][tile * lanes * 32 ..][0 .. lanes * 32];
                for (0..lanes) |lane| {
                    inline for (0..8) |k| @memcpy(dest[((k + 1) * lanes + lane) * 4 ..][0..4], values[lane * 32 + k * 4 ..][0..4]);
                }
            }
        }
    }

    fn packActivation(bytes: []i8, xq: []const i8, xd: []const f32) void {
        // Adjacent lanes consume the same four-byte word of adjacent blocks.
        // Transpose once per launch so every row reads contiguous words.
        for (0..xd.len) |block| {
            inline for (0..8) |word| {
                @memcpy(bytes[(word * xd.len + block) * 4 ..][0..4], xq[block * 32 + word * 4 ..][0..4]);
            }
        }
        @memcpy(bytes[xq.len..], @as([]const i8, @ptrCast(std.mem.sliceAsBytes(xd))));
    }

    pub fn q8_0Gemv(
        self: *Compute,
        out: []f32,
        weight: []const u8,
        xq: []const i8,
        xd: []const f32,
        blocks: i32,
    ) Error!void {
        if (blocks > 0 and blocks == xd.len and try self.tryNvGemv(out, &.{weight}, xq, xd, null)) return;
        try self.run(&self.q8_0, out, weight, xq, xd, blocks, null);
    }

    /// Copy a bf16 matrix to the device once. Later `bf16Gemv` calls with the same slice use the copy.
    pub fn bf16Prepare(self: *Compute, weight: []const u8) Error!void {
        if (!self.isNvidia() or weight.len == 0 or weight.len % 4 != 0) return error.InvalidArgument;
        _ = try self.bf16Region(weight, true);
    }

    pub fn bf16Resident(self: *Compute, weight: []const u8) bool {
        while (!self.cache_mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.cache_mutex.unlock();
        return self.regions.contains(.{ .address = @intFromPtr(weight.ptr), .bytes = weight.len, .kind = .bf16 });
    }

    /// One matrix of `bf16Group`.
    pub fn bf16Gemv(self: *Compute, out: []f32, weight: []const u8, x: []const f32) Error!void {
        return self.bf16Group(&.{out}, &.{weight}, x);
    }

    pub const Bf16Item = struct { out: []f32, weight: []const u8, x: []const f32 };

    /// Several bf16 matrices that `bf16Prepare` copied and that share the input `x`.
    pub fn bf16Group(self: *Compute, outs: []const []f32, weights: []const []const u8, x: []const f32) Error!void {
        if (outs.len == 0 or outs.len != weights.len or outs.len > 6) return error.InvalidArgument;
        var items: [6]Bf16Item = undefined;
        for (outs, weights, 0..) |out, weight, i| items[i] = .{ .out = out, .weight = weight, .x = x };
        return self.bf16Items(items[0..outs.len]);
    }

    /// Matrices that read at most two different inputs. Both inputs go up in one upload, and each
    /// kernel variant runs as one batch, so a group costs one or two submissions, one synchronize
    /// and one download.
    pub fn bf16Items(self: *Compute, items: []const Bf16Item) Error!void {
        const pending = try self.submitBf16(items);
        try self.session.synchronize();
        self.syncs += 1;
        return self.collectBf16(items, pending);
    }

    const Bf16Pending = struct { total: usize, starts: [6]u32 };

    fn submitBf16(self: *Compute, items: []const Bf16Item) Error!Bf16Pending {
        if (items.len == 0 or items.len > 6) return error.InvalidArgument;
        var regions: [6]Region = undefined;
        var inputs: [2][]const f32 = .{ items[0].x, &.{} };
        var input_of: [6]u1 = undefined;
        var total: usize = 0;
        for (items, 0..) |item, i| {
            const x = item.x;
            if (item.out.len == 0 or x.len == 0 or x.len % 2 != 0 or item.weight.len != item.out.len * x.len * 2) return error.InvalidArgument;
            if (x.ptr == inputs[0].ptr and x.len == inputs[0].len) {
                input_of[i] = 0;
            } else if (inputs[1].len == 0 or (x.ptr == inputs[1].ptr and x.len == inputs[1].len)) {
                inputs[1] = x;
                input_of[i] = 1;
            } else return error.InvalidArgument;
            regions[i] = try self.bf16Region(item.weight, false);
            total += item.out.len;
        }
        const set = try self.scratchSet();
        const out_buffer = try self.f32Scratch(.out, total);
        const x_buffer = try self.f32Scratch(.x, inputs[0].len + inputs[1].len);
        var upload: []const u8 = std.mem.sliceAsBytes(inputs[0]);
        if (inputs[1].len != 0) {
            try set.q6_planes.resize(self.allocator, inputs[0].len + inputs[1].len);
            @memcpy(set.q6_planes.items[0..inputs[0].len], inputs[0]);
            @memcpy(set.q6_planes.items[inputs[0].len..], inputs[1]);
            upload = std.mem.sliceAsBytes(set.q6_planes.items);
        }
        var rows: [6]u32 = undefined;
        var starts: [6]u32 = undefined;
        var words: [6]u32 = undefined;
        var x_offsets: [6]u32 = undefined;
        var wide: [6]bool = undefined;
        var at: u32 = 0;
        for (items, 0..) |item, i| {
            rows[i] = @intCast(item.out.len);
            starts[i] = at;
            words[i] = @intCast(item.x.len / 2);
            x_offsets[i] = if (input_of[i] == 0) 0 else @intCast(inputs[0].len * 4);
            wide[i] = self.bf16_wide and item.x.len % 8 == 0;
            at += rows[i];
        }
        var uploaded = false;
        for ([_]bool{ false, true }) |variant| {
            const slot = &self.bf16[@intFromBool(variant)];
            var arguments: [6][8]anvil.Argument = undefined;
            var launches: [6]anvil.Launch = undefined;
            var count: usize = 0;
            for (0..items.len) |i| {
                if (wide[i] != variant) continue;
                if (slot.* == null) {
                    var f = Function.init(self.allocator);
                    defer f.deinit();
                    if (variant) try gpu_dot.buildBf16(&f, 4) else try gpu_dot.buildBf16(&f, 1);
                    slot.* = try self.session.compile(&f);
                }
                arguments[count] = .{
                    out_buffer.argument(),
                    regions[i].buffer.argument(),
                    x_buffer.argument(),
                    anvil.Argument.value(u32, &words[i]),
                    anvil.Argument.value(u32, &rows[i]),
                    anvil.Argument.value(u32, &regions[i].offset),
                    anvil.Argument.value(u32, &starts[i]),
                    anvil.Argument.value(u32, &x_offsets[i]),
                };
                launches[count] = .{
                    .kernel = &slot.*.?,
                    .grid = try anvil.Dim3.one((rows[i] * gpu_dot.lanes + gpu_dot.width - 1) / gpu_dot.width),
                    .arguments = &arguments[count],
                };
                count += 1;
            }
            if (count == 0) continue;
            try self.session.submitBatch(launches[0..count], if (uploaded) null else x_buffer.raw, if (uploaded) &.{} else upload);
            uploaded = true;
            self.launches += 1;
        }
        return .{ .total = total, .starts = starts };
    }

    /// One matrix of `q8Items`. `weight` holds q8_0 blocks. `xq` and `xd` hold the activation
    /// in blocks of 32, with one scale per block.
    pub const Q8Item = struct { out: []f32, weight: []const u8, xq: []const i8, xd: []const f32 };

    /// Copy a q8_0 matrix to the device once, in the layout of the Q8_0 kernel. Only prepared
    /// matrices take the grouped path of `q8Items`.
    pub fn q8Prepare(self: *Compute, weight: []const u8) Error!void {
        if (!self.isNvidia() or self.half_scales == null or weight.len == 0 or weight.len % 34 != 0) return error.InvalidArgument;
        _ = try self.quantWeights(weight, .q8_0);
        while (!self.cache_mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.cache_mutex.unlock();
        try self.q8_prepared.put(self.allocator, .{ .address = @intFromPtr(weight.ptr), .bytes = weight.len, .kind = .q8_0 }, {});
    }

    pub fn q8Resident(self: *Compute, weight: []const u8) bool {
        while (!self.cache_mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.cache_mutex.unlock();
        return self.q8_prepared.contains(.{ .address = @intFromPtr(weight.ptr), .bytes = weight.len, .kind = .q8_0 });
    }

    /// Prepared q8_0 matrices that read at most two different inputs. One launch set, one
    /// synchronize and one download serve the whole group.
    pub fn q8Items(self: *Compute, items: []const Q8Item) Error!void {
        return self.mixedItems(&.{}, items);
    }

    /// A group of prepared bf16 and q8_0 matrices. Each kind reads at most two inputs. The
    /// group costs one synchronize.
    pub fn mixedItems(self: *Compute, bf16_items: []const Bf16Item, q8_items: []const Q8Item) Error!void {
        if (q8_items.len == 0) return self.bf16Items(bf16_items);
        const first = if (bf16_items.len != 0) try self.submitBf16(bf16_items) else undefined;
        const second = try self.submitQ8(q8_items);
        try self.session.synchronize();
        self.syncs += 1;
        if (bf16_items.len != 0) try self.collectBf16(bf16_items, first);
        return self.collectQ8(q8_items, second);
    }

    const Q8Pending = struct { total: usize, starts: [6]u32 };

    fn submitQ8(self: *Compute, items: []const Q8Item) Error!Q8Pending {
        if (!self.isNvidia() or self.half_scales == null or items.len == 0 or items.len > 6) return error.InvalidArgument;
        var regions: [6]Region = undefined;
        var xq: [2][]const i8 = .{ items[0].xq, &.{} };
        var xd: [2][]const f32 = .{ items[0].xd, &.{} };
        var input_of: [6]u1 = undefined;
        var total: usize = 0;
        for (items, 0..) |item, i| {
            const blocks = item.xd.len;
            if (item.out.len == 0 or blocks == 0 or item.xq.len != blocks * 32 or item.weight.len != item.out.len * blocks * 34) return error.InvalidArgument;
            if (item.xq.ptr == xq[0].ptr and item.xq.len == xq[0].len) {
                input_of[i] = 0;
            } else if (xq[1].len == 0 or (item.xq.ptr == xq[1].ptr and item.xq.len == xq[1].len)) {
                xq[1] = item.xq;
                xd[1] = item.xd;
                input_of[i] = 1;
            } else return error.InvalidArgument;
            if (!self.q8Resident(item.weight)) return error.InvalidArgument;
            regions[i] = try self.quantWeights(item.weight, .q8_0);
            total += item.out.len;
        }
        const set = try self.scratchSet();
        const size0 = xd[0].len * 36;
        const size1 = xd[1].len * 36;
        try set.activation.resize(self.allocator, size0 + size1);
        packActivation(set.activation.items[0..size0], xq[0], xd[0]);
        if (size1 != 0) packActivation(set.activation.items[size0..], xq[1], xd[1]);
        const x_buffer = try self.i8Scratch(size0 + size1);
        const out_buffer = try self.f32Scratch(.xd, total);
        if (self.q8_group == null) {
            var f = Function.init(self.allocator);
            defer f.deinit();
            try gpu_dot.buildQ8Group(&f);
            self.q8_group = try self.session.compile(&f);
        }
        var blocks: [6]u32 = undefined;
        var rows: [6]u32 = undefined;
        var starts: [6]u32 = undefined;
        var x_offsets: [6]u32 = undefined;
        var arguments: [6][11]anvil.Argument = undefined;
        var launches: [6]anvil.Launch = undefined;
        var at: u32 = 0;
        for (items, 0..) |item, i| {
            blocks[i] = @intCast(item.xd.len);
            rows[i] = @intCast(item.out.len);
            starts[i] = at;
            x_offsets[i] = if (input_of[i] == 0) 0 else @intCast(size0);
            at += rows[i];
            arguments[i] = .{
                out_buffer.argument(),
                regions[i].buffer.argument(),
                x_buffer.argument(),
                x_buffer.argument(),
                self.iq4_grid.argument(),
                self.half_scales.?.argument(),
                anvil.Argument.value(u32, &blocks[i]),
                anvil.Argument.value(u32, &rows[i]),
                anvil.Argument.value(u32, &regions[i].offset),
                anvil.Argument.value(u32, &starts[i]),
                anvil.Argument.value(u32, &x_offsets[i]),
            };
            launches[i] = .{
                .kernel = &self.q8_group.?,
                .grid = try anvil.Dim3.one((rows[i] * gpu_dot.lanes + gpu_dot.width - 1) / gpu_dot.width),
                .arguments = &arguments[i],
            };
        }
        try self.session.submitBatch(launches[0..items.len], x_buffer.raw, std.mem.sliceAsBytes(set.activation.items));
        self.launches += 1;
        return .{ .total = total, .starts = starts };
    }

    fn collectQ8(self: *Compute, items: []const Q8Item, pending: Q8Pending) Error!void {
        const out_buffer = try self.f32Scratch(.xd, pending.total);
        if (items.len == 1) return out_buffer.download(self.session, 0, items[0].out);
        const set = try self.scratchSet();
        try set.pair_results.resize(self.allocator, pending.total);
        try out_buffer.download(self.session, 0, set.pair_results.items);
        for (items, 0..) |item, i| @memcpy(item.out, set.pair_results.items[pending.starts[i]..][0..item.out.len]);
    }

    fn collectBf16(self: *Compute, items: []const Bf16Item, pending: anytype) Error!void {
        const out_buffer = try self.f32Scratch(.out, pending.total);
        if (items.len == 1) return out_buffer.download(self.session, 0, items[0].out);
        const set = try self.scratchSet();
        try set.pair_results.resize(self.allocator, pending.total);
        try out_buffer.download(self.session, 0, set.pair_results.items);
        for (items, 0..) |item, i| @memcpy(item.out, set.pair_results.items[pending.starts[i]..][0..item.out.len]);
    }

    /// Most activations that one group of `mixedManyItems` takes.
    pub const max_acts = 4;

    /// A prepared bf16 matrix applied to `acts` activations: `outs[v]` is the product with `xs[v]`.
    pub const Bf16ManyItem = struct { outs: [max_acts][]f32, weight: []const u8, xs: [max_acts][]const f32 };

    /// A prepared q8_0 matrix applied to `acts` activations.
    pub const Q8ManyItem = struct { outs: [max_acts][]f32, weight: []const u8, xq: [max_acts][]const i8, xd: [max_acts][]const f32 };

    /// Groups of prepared matrices that each read the same `acts` activations, two to `max_acts`.
    /// Each kind reads at most two different activation sets, and every weight is read once for
    /// all of its activations. The group costs one synchronize, like `mixedItems`.
    pub fn mixedManyItems(self: *Compute, acts: usize, bf16_items: []const Bf16ManyItem, q8_items: []const Q8ManyItem) Error!void {
        if (acts < 2 or acts > max_acts or (bf16_items.len == 0 and q8_items.len == 0)) return error.InvalidArgument;
        const first = if (bf16_items.len != 0) try self.submitBf16Many(acts, bf16_items) else undefined;
        const second = if (q8_items.len != 0) try self.submitQ8Many(acts, q8_items) else undefined;
        try self.session.synchronize();
        self.syncs += 1;
        if (bf16_items.len != 0) try self.collectMany(.out, acts, Bf16ManyItem, bf16_items, first);
        if (q8_items.len != 0) try self.collectMany(.xd, acts, Q8ManyItem, q8_items, second);
    }

    fn sameSet(acts: usize, a: [max_acts][]const f32, b: [max_acts][]const f32) bool {
        for (0..acts) |v| if (a[v].ptr != b[v].ptr or a[v].len != b[v].len) return false;
        return true;
    }

    fn sameSetQ8(acts: usize, a: [max_acts][]const i8, b: [max_acts][]const i8) bool {
        for (0..acts) |v| if (a[v].ptr != b[v].ptr or a[v].len != b[v].len) return false;
        return true;
    }

    fn submitBf16Many(self: *Compute, acts: usize, items: []const Bf16ManyItem) Error!Bf16Pending {
        if (items.len == 0 or items.len > 6) return error.InvalidArgument;
        var regions: [6]Region = undefined;
        var inputs: [2][max_acts][]const f32 = .{ items[0].xs, @splat(&.{}) };
        var input_of: [6]u1 = undefined;
        var total: usize = 0;
        for (items, 0..) |item, i| {
            const len = item.xs[0].len;
            if (len == 0 or len % 2 != 0) return error.InvalidArgument;
            for (0..acts) |v| if (item.outs[v].len != item.outs[0].len or item.xs[v].len != len) return error.InvalidArgument;
            if (item.outs[0].len == 0 or item.weight.len != item.outs[0].len * len * 2) return error.InvalidArgument;
            if (sameSet(acts, inputs[0], item.xs)) {
                input_of[i] = 0;
            } else if (inputs[1][0].len == 0 or sameSet(acts, inputs[1], item.xs)) {
                inputs[1] = item.xs;
                input_of[i] = 1;
            } else return error.InvalidArgument;
            regions[i] = try self.bf16Region(item.weight, false);
            total += item.outs[0].len;
        }
        const set = try self.scratchSet();
        const size0 = acts * inputs[0][0].len;
        const size1 = acts * inputs[1][0].len;
        const out_buffer = try self.f32Scratch(.out, acts * total);
        const x_buffer = try self.f32Scratch(.x, size0 + size1);
        try set.q6_planes.resize(self.allocator, size0 + size1);
        for (inputs, 0..) |set_of, slot| {
            var at = slot * size0;
            for (0..acts) |v| {
                @memcpy(set.q6_planes.items[at..][0..set_of[v].len], set_of[v]);
                at += set_of[v].len;
            }
        }
        var rows: [6]u32 = undefined;
        var starts: [6]u32 = undefined;
        var words: [6]u32 = undefined;
        var x_offsets: [6]u32 = undefined;
        var wide: [6]bool = undefined;
        const all: u32 = @intCast(total);
        var at: u32 = 0;
        for (items, 0..) |item, i| {
            rows[i] = @intCast(item.outs[0].len);
            starts[i] = at;
            words[i] = @intCast(item.xs[0].len / 2);
            x_offsets[i] = if (input_of[i] == 0) 0 else @intCast(size0 * 4);
            wide[i] = self.bf16_wide and item.xs[0].len % 8 == 0;
            at += rows[i];
        }
        var uploaded = false;
        for ([_]bool{ false, true }) |variant| {
            const slot = &self.bf16_many[acts - 2][@intFromBool(variant)];
            var arguments: [6][9]anvil.Argument = undefined;
            var launches: [6]anvil.Launch = undefined;
            var count: usize = 0;
            for (0..items.len) |i| {
                if (wide[i] != variant) continue;
                if (slot.* == null) {
                    var f = Function.init(self.allocator);
                    defer f.deinit();
                    switch (acts) {
                        2 => if (variant) try gpu_dot.buildBf16Many(&f, 4, 2) else try gpu_dot.buildBf16Many(&f, 1, 2),
                        3 => if (variant) try gpu_dot.buildBf16Many(&f, 4, 3) else try gpu_dot.buildBf16Many(&f, 1, 3),
                        else => if (variant) try gpu_dot.buildBf16Many(&f, 4, 4) else try gpu_dot.buildBf16Many(&f, 1, 4),
                    }
                    slot.* = try self.session.compile(&f);
                }
                arguments[count] = .{
                    out_buffer.argument(),
                    regions[i].buffer.argument(),
                    x_buffer.argument(),
                    anvil.Argument.value(u32, &words[i]),
                    anvil.Argument.value(u32, &rows[i]),
                    anvil.Argument.value(u32, &regions[i].offset),
                    anvil.Argument.value(u32, &starts[i]),
                    anvil.Argument.value(u32, &x_offsets[i]),
                    anvil.Argument.value(u32, &all),
                };
                launches[count] = .{
                    .kernel = &slot.*.?,
                    .grid = try anvil.Dim3.one((rows[i] * gpu_dot.lanes + gpu_dot.width - 1) / gpu_dot.width),
                    .arguments = &arguments[count],
                };
                count += 1;
            }
            if (count == 0) continue;
            try self.session.submitBatch(launches[0..count], if (uploaded) null else x_buffer.raw, if (uploaded) &.{} else std.mem.sliceAsBytes(set.q6_planes.items));
            uploaded = true;
            self.launches += 1;
        }
        return .{ .total = total, .starts = starts };
    }

    fn submitQ8Many(self: *Compute, acts: usize, items: []const Q8ManyItem) Error!Q8Pending {
        if (!self.isNvidia() or self.half_scales == null or items.len == 0 or items.len > 6) return error.InvalidArgument;
        var regions: [6]Region = undefined;
        var xq: [2][max_acts][]const i8 = .{ items[0].xq, @splat(&.{}) };
        var xd: [2][max_acts][]const f32 = .{ items[0].xd, @splat(&.{}) };
        var input_of: [6]u1 = undefined;
        var total: usize = 0;
        for (items, 0..) |item, i| {
            const blocks = item.xd[0].len;
            if (item.outs[0].len == 0 or blocks == 0) return error.InvalidArgument;
            for (0..acts) |v| {
                if (item.outs[v].len != item.outs[0].len or item.xd[v].len != blocks or item.xq[v].len != blocks * 32) return error.InvalidArgument;
            }
            if (item.weight.len != item.outs[0].len * blocks * 34) return error.InvalidArgument;
            if (sameSetQ8(acts, xq[0], item.xq)) {
                input_of[i] = 0;
            } else if (xq[1][0].len == 0 or sameSetQ8(acts, xq[1], item.xq)) {
                xq[1] = item.xq;
                xd[1] = item.xd;
                input_of[i] = 1;
            } else return error.InvalidArgument;
            if (!self.q8Resident(item.weight)) return error.InvalidArgument;
            regions[i] = try self.quantWeights(item.weight, .q8_0);
            total += item.outs[0].len;
        }
        const set = try self.scratchSet();
        const size0 = acts * xd[0][0].len * 36;
        const size1 = if (xd[1][0].len == 0) 0 else acts * xd[1][0].len * 36;
        try set.activation.resize(self.allocator, size0 + size1);
        for (0..2) |slot| {
            if (slot == 1 and size1 == 0) break;
            const each = xd[slot][0].len * 36;
            for (0..acts) |v| packActivation(set.activation.items[slot * size0 + v * each ..][0..each], xq[slot][v], xd[slot][v]);
        }
        const x_buffer = try self.i8Scratch(size0 + size1);
        const out_buffer = try self.f32Scratch(.xd, acts * total);
        const kernel = &self.q8_many[acts - 2];
        if (kernel.* == null) {
            var f = Function.init(self.allocator);
            defer f.deinit();
            switch (acts) {
                2 => try gpu_dot.buildQ8Many(&f, 2),
                3 => try gpu_dot.buildQ8Many(&f, 3),
                else => try gpu_dot.buildQ8Many(&f, 4),
            }
            kernel.* = try self.session.compile(&f);
        }
        var blocks: [6]u32 = undefined;
        var rows: [6]u32 = undefined;
        var starts: [6]u32 = undefined;
        var x_offsets: [6]u32 = undefined;
        var arguments: [6][12]anvil.Argument = undefined;
        var launches: [6]anvil.Launch = undefined;
        const all: u32 = @intCast(total);
        var at: u32 = 0;
        for (items, 0..) |item, i| {
            blocks[i] = @intCast(item.xd[0].len);
            rows[i] = @intCast(item.outs[0].len);
            starts[i] = at;
            x_offsets[i] = if (input_of[i] == 0) 0 else @intCast(size0);
            at += rows[i];
            arguments[i] = .{
                out_buffer.argument(),
                regions[i].buffer.argument(),
                x_buffer.argument(),
                x_buffer.argument(),
                self.iq4_grid.argument(),
                self.half_scales.?.argument(),
                anvil.Argument.value(u32, &blocks[i]),
                anvil.Argument.value(u32, &rows[i]),
                anvil.Argument.value(u32, &regions[i].offset),
                anvil.Argument.value(u32, &starts[i]),
                anvil.Argument.value(u32, &x_offsets[i]),
                anvil.Argument.value(u32, &all),
            };
            launches[i] = .{
                .kernel = &kernel.*.?,
                .grid = try anvil.Dim3.one((rows[i] * gpu_dot.lanes + gpu_dot.width - 1) / gpu_dot.width),
                .arguments = &arguments[i],
            };
        }
        try self.session.submitBatch(launches[0..items.len], x_buffer.raw, std.mem.sliceAsBytes(set.activation.items));
        self.launches += 1;
        return .{ .total = total, .starts = starts };
    }

    /// Downloads the results of a group. Result plane `v` holds the products of activation `v`.
    fn collectMany(self: *Compute, role: ScratchRole, acts: usize, comptime Item: type, items: []const Item, pending: anytype) Error!void {
        const out_buffer = try self.f32Scratch(role, acts * pending.total);
        const set = try self.scratchSet();
        try set.pair_results.resize(self.allocator, acts * pending.total);
        try out_buffer.download(self.session, 0, set.pair_results.items);
        for (items, 0..) |item, i| {
            const n = item.outs[0].len;
            for (0..acts) |v| @memcpy(item.outs[v], set.pair_results.items[v * pending.total + pending.starts[i] ..][0..n]);
        }
    }

    pub fn f32Gemv(
        self: *Compute,
        out: []f32,
        weight: []const u8,
        x: []const f32,
        cols: i32,
    ) Error!void {
        if (out.len == 0 or weight.len == 0 or weight.len % 4 != 0 or x.len == 0 or cols <= 0) {
            return error.InvalidArgument;
        }
        const out_buffer = try self.f32Scratch(.out, out.len);
        const weight_buffer = try self.weightBuffer(weight);
        const x_buffer = try self.f32Scratch(.x, x.len);
        try x_buffer.upload(self.session, 0, x);
        const arguments = [_]anvil.Argument{
            out_buffer.argument(),
            weight_buffer.argument(),
            x_buffer.argument(),
            anvil.Argument.value(i32, &cols),
        };
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.submit(.{
            .kernel = &self.f32,
            .grid = try anvil.Dim3.one(@intCast(out.len)),
            .arguments = &arguments,
        });
        try self.finishSubmission(submitted);
        try self.readResult(out_buffer, out);
    }

    /// Stage the fixed Q6_K row prefix before inference. Publish a layer
    /// only after every expert is resident, so routing never triggers DMA
    /// of model weights or exposes a partially initialized allocation.
    pub fn prepareExpertDown(self: *Compute, weights: []const u8) Error!void {
        const rows = self.expert_rows;
        const stride = 4096 * 8 * 210;
        const count = weights.len / stride;
        if (!self.isNvidia() or !std.math.isPowerOfTwo(rows) or rows > 2048 or count == 0 or count > 288 or weights.len % stride != 0) return error.InvalidArgument;
        const key = @intFromPtr(weights.ptr);
        if (self.expert_layers.get(key)) |layer| {
            if (layer.rows != rows or layer.bytes != weights.len) return error.InvalidArgument;
            return;
        }
        if (self.expert_kernel == null) {
            var f = Function.init(self.allocator);
            defer f.deinit();
            try gpu_dot.buildExpertDown(&f, rows);
            self.expert_kernel = try self.session.compile(&f);
            self.expert_kernel_rows = rows;
        } else if (self.expert_kernel_rows != rows) return error.InvalidArgument;
        const size = rows * 8 * gpu_dot.q6_block;
        try self.expert_layers.ensureUnusedCapacity(self.allocator, 1);
        var buffer = try self.makeBuffer(u8, count * size);
        errdefer buffer.deinit(self.session) catch {};
        for (0..count) |id| {
            const src = weights[id * stride ..][0 .. rows * 8 * 210];
            try self.uploadWeights(.{ .buffer = buffer, .offset = @intCast(id * size) }, src, .q6_k, size);
        }
        self.expert_layers.putAssumeCapacity(key, .{ .buffer = buffer, .rows = rows, .bytes = weights.len });
    }

    /// Whether `prepareExpertDown` took these weights.
    pub fn expertResident(self: *const Compute, weights: []const u8) bool {
        return self.expert_layers.contains(@intFromPtr(weights.ptr));
    }

    /// Device bytes that `prepareExpertDown` takes for these weights.
    pub fn expertBytes(weights: []const u8, rows: usize) usize {
        return weights.len / (4096 * 8 * 210) * rows * 8 * gpu_dot.q6_block;
    }

    pub fn hasRoom(self: *const Compute, bytes: usize) bool {
        return bytes <= self.room();
    }

    pub fn expertDown(self: *Compute, out: []f32, weights: []const u8, choices: []const @import("ops.zig").Choice, inputs: []const f32) Error!void {
        const rows = self.expert_rows;
        const cols = 2048;
        const blocks = cols / 256;
        const count = weights.len / (4096 * blocks * 210);
        const layer = self.expert_layers.get(@intFromPtr(weights.ptr)) orelse return error.InvalidArgument;
        if (layer.rows != rows or layer.bytes != weights.len or choices.len == 0 or choices.len > 8 or
            out.len != rows * choices.len or inputs.len != cols * choices.len) return error.InvalidArgument;
        for (choices) |choice| if (choice.id >= count) return error.InvalidArgument;
        const size = rows * blocks * gpu_dot.q6_block;
        var offsets: [8]u32 = undefined;
        const set = try self.scratchSet();
        try set.q6_planes.resize(self.allocator, inputs.len);
        for (choices, 0..) |choice, i| {
            const id: usize = choice.id;
            offsets[i] = @intCast(id * size);
            packQ6Input(set.q6_planes.items[i * cols ..][0..cols], inputs[i * cols ..][0..cols]);
        }
        const x = try self.f32Scratch(.x, inputs.len);
        const ids = try self.i8Scratch(choices.len * 4);
        const result = try self.f32Scratch(.out, out.len);
        try ids.upload(self.session, 0, @ptrCast(std.mem.sliceAsBytes(offsets[0..choices.len])));
        try self.submitGpu(&self.expert_kernel.?, out.len, result, .{ .buffer = layer.buffer, .offset = 0 }, x.argument(), ids.argument(), self.iq4_grid.argument(), blocks, true, std.mem.sliceAsBytes(set.q6_planes.items));
        try self.readResult(result, out);
    }

    fn packQ6Input(planes: []f32, x: []const f32) void {
        const groups = x.len / 16;
        for (0..groups) |group| {
            inline for (0..16) |k| planes[k * groups + group] = x[group * 16 + k];
        }
    }

    /// Read the resident vocabulary matrix once for both verified positions.
    pub fn q6Pair(self: *Compute, outs: [2][]f32, weight: []const u8, xs: [2][]const f32) Error!void {
        const rows = outs[0].len;
        const cols = xs[0].len;
        if (!self.isNvidia() or rows == 0 or rows != outs[1].len or cols == 0 or cols != xs[1].len or cols % 256 != 0 or
            weight.len != rows * (cols / 256) * 210) return error.InvalidArgument;
        if (self.q6_pair == null) {
            var f = Function.init(self.allocator);
            defer f.deinit();
            try gpu_dot.buildQ6Pair(&f);
            self.q6_pair = try self.session.compile(&f);
        }
        const region = try self.quantWeights(weight, .q6_k);
        const set = try self.scratchSet();
        try set.q6_planes.resize(self.allocator, 2 * cols);
        for (xs, 0..) |x, i| packQ6Input(set.q6_planes.items[i * cols ..][0..cols], x);
        const input = try self.f32Scratch(.x, 2 * cols);
        const result = try self.f32Scratch(.out, 2 * rows);
        try self.submitGpu(&self.q6_pair.?, rows, result, region, input.argument(), input.argument(), self.iq4_grid.argument(), @intCast(cols / 256), true, std.mem.sliceAsBytes(set.q6_planes.items));
        try self.downloadPair(result, outs);
    }

    pub fn q6_kGemv(self: *Compute, out: []f32, weight: []const u8, rows: usize, cols: usize, x: []const f32) Error!void {
        if (rows != out.len or cols != x.len or rows == 0 or cols == 0) return error.InvalidArgument;
        if (cols % 256 != 0 or weight.len < rows * (cols / 256) * 210) return error.InvalidArgument;
        const region = try self.quantWeights(weight, .q6_k);
        const weight_buffer = region.buffer;
        const out_buffer = try self.f32Scratch(.out, out.len);
        const x_buffer = try self.f32Scratch(.x, x.len);
        const blocks: i32 = @intCast(cols / 256);
        if (self.half_scales != null) {
            // Each lane consumes one group of 16 activations. Store the same
            // element of successive groups together for coalesced warp reads.
            const set = try self.scratchSet();
            try set.q6_planes.resize(self.allocator, cols);
            packQ6Input(set.q6_planes.items, x);
            return self.gpuLaunch(&self.q6_k, out, out_buffer, region, x_buffer.argument(), x_buffer.argument(), self.iq4_grid.argument(), blocks, std.mem.sliceAsBytes(set.q6_planes.items));
        }
        try x_buffer.upload(self.session, 0, x);
        const arguments = [_]anvil.Argument{ out_buffer.argument(), weight_buffer.argument(), x_buffer.argument(), anvil.Argument.value(i32, &blocks) };
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.submit(.{ .kernel = &self.q6_k, .grid = try anvil.Dim3.one(@intCast(out.len)), .arguments = &arguments });
        try self.finishSubmission(submitted);
        try self.readResult(out_buffer, out);
    }

    pub fn iq3_sGemv(
        self: *Compute,
        out: []f32,
        weight: []const u8,
        xq: []const i8,
        xd: []const f32,
        blocks: i32,
    ) Error!void {
        try self.run(&self.iq3_s, out, weight, xq, xd, blocks, self.iq3_grid.argument());
    }

    pub fn iq4_xsGemv(self: *Compute, out: []f32, weight: []const u8, x: []const f32, blocks: i32) Error!void {
        if (out.len == 0 or weight.len == 0 or x.len == 0 or blocks <= 0) return error.InvalidArgument;
        const out_buffer = try self.f32Scratch(.out, out.len);
        const region = try self.quantWeights(weight, .iq4_xs);
        const weight_buffer = region.buffer;
        const x_buffer = try self.f32Scratch(.x, x.len);
        if (self.half_scales != null) return self.gpuLaunch(&self.iq4_xs, out, out_buffer, region, x_buffer.argument(), x_buffer.argument(), self.iq4_grid.argument(), blocks, std.mem.sliceAsBytes(x));
        try x_buffer.upload(self.session, 0, x);
        const cols: i32 = @intCast(x.len);
        const arguments = [_]anvil.Argument{ out_buffer.argument(), weight_buffer.argument(), x_buffer.argument(), self.iq4_grid.argument(), anvil.Argument.value(i32, &blocks), anvil.Argument.value(i32, &cols) };
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.submit(.{ .kernel = &self.iq4_xs, .grid = try anvil.Dim3.one(@intCast(out.len)), .arguments = &arguments });
        try self.finishSubmission(submitted);
        try self.readResult(out_buffer, out);
    }

    fn run(
        self: *Compute,
        kernel: *const anvil.Kernel,
        out: []f32,
        weight: []const u8,
        xq: []const i8,
        xd: []const f32,
        blocks: i32,
        grid: ?anvil.Argument,
    ) Error!void {
        if (out.len == 0 or weight.len == 0 or xq.len == 0 or xd.len == 0 or blocks <= 0) {
            return error.InvalidArgument;
        }
        const out_buffer = try self.f32Scratch(.out, out.len);
        const region = try self.quantWeights(weight, if (grid == null) .q8_0 else .iq3_s);
        const weight_buffer = region.buffer;
        if (self.isNvidia() and kernel == &self.q8_0) return self.launchQ8(out, out_buffer, region, xq, xd);
        const xq_buffer = try self.i8Scratch(xq.len);
        const xd_buffer = try self.f32Scratch(.xd, xd.len);

        try xd_buffer.upload(self.session, 0, xd);

        if (self.half_scales != null) return self.gpuLaunch(kernel, out, out_buffer, region, xq_buffer.argument(), xd_buffer.argument(), grid orelse self.iq4_grid.argument(), blocks, std.mem.sliceAsBytes(xq));
        try xq_buffer.upload(self.session, 0, xq);
        var arguments: [6]anvil.Argument = undefined;
        arguments[0] = out_buffer.argument();
        arguments[1] = weight_buffer.argument();
        arguments[2] = xq_buffer.argument();
        arguments[3] = xd_buffer.argument();
        arguments[4] = anvil.Argument.value(i32, &blocks);
        const argument_count: usize = if (grid) |value| count: {
            arguments[5] = value;
            break :count 6;
        } else 5;
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.submit(.{
            .kernel = kernel,
            .grid = try anvil.Dim3.one(@intCast(out.len)),
            .arguments = arguments[0..argument_count],
        });
        try self.finishSubmission(submitted);
        try self.readResult(out_buffer, out);
    }

    fn finishSubmission(self: *Compute, start: u64) Error!void {
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.synchronize();
        if (self.attention_time) |t| {
            t.launches += 1;
            t.submit_ns += submitted - start;
            t.sync_ns += timing.now() - submitted;
        }
    }

    fn readResult(self: *Compute, result: *anvil.Buffer(f32), out: []f32) Error!void {
        const start = if (self.attention_time != null) timing.now() else 0;
        try result.download(self.session, 0, out);
        if (self.attention_time) |t| t.download_ns += timing.now() - start;
    }

    fn gpuLaunch(self: *Compute, kernel: *const anvil.Kernel, out: []f32, buffer: *anvil.Buffer(f32), region: Region, x: anvil.Argument, xd: anvil.Argument, table: anvil.Argument, blocks: i32, upload: []const u8) Error!void {
        try self.submitGpu(kernel, out.len, buffer, region, x, xd, table, blocks, kernel == &self.q8_0 or kernel == &self.q6_k, upload);
        try self.readResult(buffer, out);
    }

    fn submitGpu(self: *Compute, kernel: *const anvil.Kernel, count: usize, buffer: *anvil.Buffer(f32), region: Region, x: anvil.Argument, xd: anvil.Argument, table: anvil.Argument, blocks: i32, warp: bool, upload: []const u8) Error!void {
        const rows: u32 = @intCast(count);
        const args = [_]anvil.Argument{ buffer.argument(), region.buffer.argument(), x, xd, table, self.half_scales.?.argument(), anvil.Argument.value(i32, &blocks), anvil.Argument.value(u32, &rows), anvil.Argument.value(u32, &region.offset) };
        const launch = anvil.Launch{ .kernel = kernel, .grid = try anvil.Dim3.one(@intCast((count * (if (warp) @as(usize, gpu_dot.lanes) else 1) + gpu_dot.width - 1) / gpu_dot.width)), .arguments = &args };
        const submitted = if (self.attention_time != null) timing.now() else 0;
        try self.session.submitWithUpload(launch, x.buffer, upload);
        try self.finishSubmission(submitted);
        if (self.attention_time) |t| {
            const ns = timing.now() - submitted;
            const n: usize = @intCast(blocks);
            if (kernel == &self.q6_k or (self.q6_pair != null and kernel == &self.q6_pair.?)) {
                t.record(.q6, count, n * 256, count * n * gpu_dot.q6_block, ns);
            } else if (kernel == &self.q8_0 or (self.q8_pair[0] != null and kernel == &self.q8_pair[0].?) or (self.q8_pair[1] != null and kernel == &self.q8_pair[1].?)) {
                t.record(.q8, count, n * 32, count * n * gpu_dot.packed_block, ns);
            }
        }
    }

    // Group immutable matrices into a small number of device allocations.
    // Each offset is relative to its own slab, so indices fit in 32 bits.
    fn quantWeights(self: *Compute, bytes: []const u8, kind: quant_mod.QuantType) Error!Region {
        if (self.half_scales == null) return .{ .buffer = try self.weightBuffer(bytes), .offset = 0 };
        const key = regionKey(bytes, kind);
        if (self.regions.get(key)) |region| return region;
        const payload = packedSize(bytes.len, kind);
        const region = try self.reserveWeights(payload);
        try self.uploadWeights(region, bytes, kind, payload);
        try self.regions.put(key, region);
        return region;
    }

    fn makeBuffer(self: *Compute, comptime T: type, count: usize) Error!anvil.Buffer(T) {
        if (count * @sizeOf(T) > self.room()) return error.OutOfMemory;
        const buffer = try self.session.createBuffer(T, count, .device_local);
        self.charge(count * @sizeOf(T));
        return buffer;
    }

    fn charge(self: *Compute, bytes: usize) void {
        _ = self.held.fetchAdd(bytes, .monotonic);
        if (self.meter) |meter| _ = meter.fetchAdd(bytes, .monotonic);
    }

    fn refund(self: *Compute, bytes: usize) void {
        _ = self.held.fetchSub(bytes, .monotonic);
        if (self.meter) |meter| _ = meter.fetchSub(bytes, .monotonic);
    }

    /// Puts a larger scratch buffer in place of the one that `slot` holds.
    fn growScratch(self: *Compute, comptime T: type, slot: *?anvil.Buffer(T), length: *usize, len: usize) Error!void {
        const bytes = len * @sizeOf(T);
        // A limit counts the old buffer too, so that one goes first.
        if (self.limit) |limit| {
            self.dropScratch(T, slot, length);
            if (bytes > limit -| self.held.load(.monotonic)) return error.OutOfMemory;
        }
        const replacement = try self.session.createBuffer(T, len, .device_local);
        self.dropScratch(T, slot, length);
        self.charge(bytes);
        self.scratch_bytes += bytes;
        slot.* = replacement;
        length.* = len;
    }

    fn dropScratch(self: *Compute, comptime T: type, slot: *?anvil.Buffer(T), length: *usize) void {
        const old = if (slot.*) |*buffer| buffer else return;
        old.deinit(self.session) catch unreachable;
        self.refund(length.* * @sizeOf(T));
        self.scratch_bytes -= length.* * @sizeOf(T);
        slot.* = null;
        length.* = 0;
    }

    fn reserveWeights(self: *Compute, payload: usize) Error!Region {
        const size = slabSize(payload);
        const slab = self.slabFor(size) orelse blk: {
            try self.slabs.ensureUnusedCapacity(self.allocator, 1);
            const bytes = if (self.limit == null) slabBytes(size) else @max(size, @min(slabBytes(size), std.mem.alignBackward(usize, self.room(), 256)));
            self.slabs.appendAssumeCapacity(.{ .buffer = try self.makeBuffer(u8, bytes) });
            break :blk &self.slabs.items[self.slabs.items.len - 1];
        };
        const region = Region{ .buffer = slab.buffer, .offset = @intCast(slab.used) };
        slab.used += size;
        return region;
    }

    fn slabFor(self: *Compute, size: usize) ?*Slab {
        const slabs = self.slabs.items;
        // A limit makes the gaps at the ends of older slabs worth a search.
        var i = slabs.len;
        while (i > 0) {
            i -= 1;
            if (slabs[i].used + size <= slabs[i].buffer.raw.byte_count) return &slabs[i];
            if (self.limit == null) return null;
        }
        return null;
    }

    /// Dedicated pages per thread and device. Set policy before packing touches
    /// the first byte, and reuse pages across all matrices in this context.
    fn uploadScratch(self: *Compute, size: usize) Error![]u8 {
        const set = try self.scratchSet();
        if (set.staging.len < size) {
            const bytes = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), size);
            if (self.device.info().numa_node) |node| {
                if (numa.Nodes.allowed()) |nodes| _ = nodes.prefer(bytes, node);
            }
            if (set.staging.len != 0) std.heap.page_allocator.free(set.staging);
            set.staging = bytes;
        }
        return set.staging[0..size];
    }

    fn uploadWeights(self: *Compute, region: Region, bytes: []const u8, kind: quant_mod.QuantType, payload: usize) Error!void {
        if (kind == .q8_0 or kind == .q6_k) {
            const batch = if (kind == .q6_k) @as(usize, 2) else gpu_dot.lanes;
            const raw = quant_mod.layout(kind).block_bytes;
            const packed_size: usize = if (kind == .q6_k) gpu_dot.q6_block else gpu_dot.packed_block;
            const tile_size = batch * packed_size;
            const batch_tiles = @max(1, (16 * 1024 * 1024) / tile_size);
            const staging = try self.uploadScratch(@min(payload, batch_tiles * tile_size));
            var cursor: usize = 0;
            while (cursor < payload) {
                const count = @min(staging.len, payload - cursor);
                const src = bytes[cursor / packed_size * raw .. @min(bytes.len, (cursor + count) / packed_size * raw)];
                if (src.len / raw * packed_size < count) @memset(staging[0..count], 0);
                if (kind == .q6_k) gpu_dot.packQ6(staging[0..count], src) else gpu_dot.packQ8(staging[0..count], src);
                try region.buffer.upload(self.session, region.offset + cursor, staging[0..count]);
                cursor += count;
            }
        } else try region.buffer.upload(self.session, region.offset, bytes);
    }

    fn weightBuffer(self: *Compute, bytes: []const u8) Error!anvil.Buffer(u8) {
        while (!self.cache_mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.cache_mutex.unlock();
        const key: WeightKey = .{ .address = @intFromPtr(bytes.ptr), .bytes = bytes.len };
        if (self.weights.getPtr(key)) |existing| return existing.*;
        var buffer = try self.makeBuffer(u8, bytes.len);
        errdefer buffer.deinit(self.session) catch {};
        try buffer.upload(self.session, 0, bytes);
        try self.weights.put(key, buffer);
        return (self.weights.getPtr(key) orelse return error.DeviceFailure).*;
    }

    fn bf16Region(self: *Compute, bytes: []const u8, create: bool) Error!Region {
        while (!self.cache_mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.cache_mutex.unlock();
        const key: WeightKey = .{ .address = @intFromPtr(bytes.ptr), .bytes = bytes.len, .kind = .bf16 };
        if (self.regions.get(key)) |existing| return existing;
        if (!create) return error.InvalidArgument;
        const region = try self.reserveWeights(bytes.len);
        try region.buffer.upload(self.session, region.offset, bytes);
        try self.regions.put(key, region);
        return region;
    }

    fn scratchSet(self: *Compute) Error!*ScratchSet {
        const id = std.Thread.getCurrentId();
        while (!self.cache_mutex.tryLock()) std.atomic.spinLoopHint();
        defer self.cache_mutex.unlock();
        if (self.scratch_sets.get(id)) |set| return set;
        const set = self.allocator.create(ScratchSet) catch return error.OutOfMemory;
        set.* = .{};
        errdefer self.allocator.destroy(set);
        try self.scratch_sets.put(id, set);
        return set;
    }

    fn f32Scratch(self: *Compute, role: ScratchRole, len: usize) Error!*anvil.Buffer(f32) {
        const set = try self.scratchSet();
        const slot: *?anvil.Buffer(f32) = switch (role) {
            .out => &set.f32_out,
            .x => &set.f32_x,
            .xd => &set.f32_xd,
            .xq => return error.InvalidArgument,
        };
        const length: *usize = switch (role) {
            .out => &set.f32_out_len,
            .x => &set.f32_x_len,
            .xd => &set.f32_xd_len,
            .xq => return error.InvalidArgument,
        };
        if (slot.* != null and length.* >= len) return &slot.*.?;
        try self.growScratch(f32, slot, length, len);
        return &slot.*.?;
    }

    fn i8Scratch(self: *Compute, len: usize) Error!*anvil.Buffer(i8) {
        const set = try self.scratchSet();
        if (set.i8_xq != null and set.i8_xq_len >= len) return &set.i8_xq.?;
        try self.growScratch(i8, &set.i8_xq, &set.i8_xq_len, len);
        return &set.i8_xq.?;
    }
};

fn buildF32RowDot(func: *Function) std.mem.Allocator.Error!void {
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const weights = try func.appendBlockParam(entry, ptr_t);
    const x = try func.appendBlockParam(entry, ptr_t);
    const cols = try func.appendBlockParam(entry, i32_t);
    const row = try func.appendBlockParam(entry, i32_t);
    try gpu.attrs.setBuiltin(func, row, .global_id_x);
    try gpu.attrs.setLocalSize(func, .{ 1, 1, 1 });
    const row_elems = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .mul, .lhs = row, .rhs = cols } });
    const row_bytes = try func.appendArithImm(entry, i32_t, .mul, row_elems, 4);
    const w = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = weights, .rhs = row_bytes } });
    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const fzero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });
    try func.setJump(entry, header, &.{ zero, fzero });
    const hi = try func.appendBlockParam(header, i32_t);
    const ha = try func.appendBlockParam(header, f32_t);
    const condition = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hi, .rhs = cols } });
    try func.appendIf(header, condition, .{ .target = body, .args = &.{ hi, ha } }, .{ .target = exit, .args = &.{ha} });
    const bi = try func.appendBlockParam(body, i32_t);
    const ba = try func.appendBlockParam(body, f32_t);
    const offset = try func.appendArithImm(body, i32_t, .mul, bi, 4);
    const wp = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = w, .rhs = offset } });
    const xp = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = offset } });
    const wv = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = wp } });
    const xv = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = xp } });
    const product = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = wv, .rhs = xv } });
    const sum = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = ba, .rhs = product } });
    const next = try func.appendArithImm(body, i32_t, .add, bi, 1);
    try func.setJump(body, header, &.{ next, sum });
    const result = try func.appendBlockParam(exit, f32_t);
    const out_offset = try func.appendArithImm(exit, i32_t, .mul, row, 4);
    const out_ptr = try func.appendInst(exit, ptr_t, .{ .arith = .{ .op = .add, .lhs = out, .rhs = out_offset } });
    try func.appendStore(exit, result, out_ptr);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
}

pub fn buildQ8_0RowDot(func: *Function, comptime host: bool) std.mem.Allocator.Error!void {
    const block_bytes = 34;
    const block_elems = 32;

    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const f16_t = try func.types.intern(.{ .float = .f16 });
    const v16 = try func.types.intern(.{ .vector = .{ .len = 16, .elem = i8_t } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });

    if (host) {
        try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    } else {
        // Splitting the f32 accumulator reassociates it, which changes rounding, so the pass that
        // does it requires the function to say that is acceptable.
        try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "fast_math", .value = .flag } });
    }
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const out = if (host) undefined else try func.appendBlockParam(entry, ptr_t);
    const weights = try func.appendBlockParam(entry, ptr_t);
    const xq = try func.appendBlockParam(entry, ptr_t);
    const xd = try func.appendBlockParam(entry, ptr_t);
    const n = try func.appendBlockParam(entry, i32_t);
    const row = if (host) try func.appendInst(entry, i32_t, .{ .iconst = 0 }) else try func.appendBlockParam(entry, i32_t);
    if (!host) {
        try gpu.attrs.setBuiltin(func, row, .global_id_x);
        try gpu.attrs.setLocalSize(func, .{ 1, 1, 1 });
    }
    const row_blocks = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .mul, .lhs = row, .rhs = n } });
    const row_bytes = try func.appendArithImm(entry, i32_t, .mul, row_blocks, block_bytes);
    const w = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = weights, .rhs = row_bytes } });

    // The dot product seed, broadcast once on the way in. `splat` and `reduce` are why this
    // is three instructions rather than an alloca zeroed a lane at a time and read back.
    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const vzero_entry = try func.appendSplat(entry, v4, zero);
    const fzero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });
    try func.setJump(entry, header, &.{ zero, fzero });

    // The header carries the induction variable and the accumulator and NOTHING else, which is
    // what lets the accumulator splitting pass recognise this as a reduction loop. The three
    // walking pointers are recomputed in the body from the base plus a constant stride, which
    // costs a multiply and an add and is what induction variable strength reduction is for.
    const hb = try func.appendBlockParam(header, i32_t);
    const htotal = try func.appendBlockParam(header, f32_t);

    const cmp = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hb, .rhs = n } });
    try func.appendIf(
        header,
        cmp,
        .{ .target = body, .args = &.{ hb, htotal } },
        .{ .target = exit, .args = &.{htotal} },
    );

    const bb = try func.appendBlockParam(body, i32_t);
    const btotal = try func.appendBlockParam(body, f32_t);

    const w_off = try func.appendArithImm(body, i32_t, .mul, bb, block_bytes);
    const bpw = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = w, .rhs = w_off } });
    const q_off = try func.appendArithImm(body, i32_t, .mul, bb, block_elems);
    const bpq = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = xq, .rhs = q_off } });
    const d_off = try func.appendArithImm(body, i32_t, .mul, bb, 4);
    const bpd = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = xd, .rhs = d_off } });

    // The block scale sits in front of its thirty two weights, and the activation carries its
    // own scale per block; the two only ever appear multiplied together.
    const half = try func.appendInst(body, f16_t, .{ .load = .{ .ptr = bpw } });
    const dw = try func.appendInst(body, f32_t, .{ .convert = .{ .value = half } });
    const dx = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = bpd } });
    const scale = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = dw, .rhs = dx } });

    // Thirty two weights against thirty two activations, sixteen lanes at a time.
    const w0 = try func.appendArithImm(body, ptr_t, .add, bpw, 2);
    const a0 = try func.appendInst(body, v16, .{ .load = .{ .ptr = w0 } });
    const q0 = try func.appendInst(body, v16, .{ .load = .{ .ptr = bpq } });
    const acc0 = try func.appendDot(body, vzero_entry, a0, q0);

    const w1 = try func.appendArithImm(body, ptr_t, .add, bpw, 18);
    const a1 = try func.appendInst(body, v16, .{ .load = .{ .ptr = w1 } });
    const q1ptr = try func.appendArithImm(body, ptr_t, .add, bpq, 16);
    const q1 = try func.appendInst(body, v16, .{ .load = .{ .ptr = q1ptr } });
    const acc1 = try func.appendDot(body, acc0, a1, q1);

    const whole = try func.appendReduce(body, .add, acc1);
    const fwhole = try func.appendInst(body, f32_t, .{ .convert = .{ .value = whole } });

    const term = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = scale, .rhs = fwhole } });
    const ntotal = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = btotal, .rhs = term } });

    const nb = try func.appendArithImm(body, i32_t, .add, bb, 1);
    try func.setJump(body, header, &.{ nb, ntotal });

    const etotal = try func.appendBlockParam(exit, f32_t);
    if (host) {
        func.setTerminator(exit, .{ .ret = ir.function.Ret.one(etotal) });
        return;
    }
    const out_off = try func.appendArithImm(exit, i32_t, .mul, row, 4);
    const out_ptr = try func.appendInst(exit, ptr_t, .{ .arith = .{ .op = .add, .lhs = out, .rhs = out_off } });
    try func.appendStore(exit, etotal, out_ptr);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
}

/// One row of an `iq3_s` matrix against an int8 activation.
///
/// `grid` is `iq3sSignedGrid()`: the codebook with the sign already folded in. Vulcan has no
/// shuffle, so spreading thirty two sign bits across lanes would mean a stack round trip per
/// group; indexing the table by the sign nibble as well reads a signed quad straight out of
/// memory instead. The table is a parameter rather than a global because a JIT buffer has no
/// linker to resolve a relocation.
/// The `iq3_s` codebook with every sign pattern applied: 512 entries by 16 nibbles by four
/// signed bytes, 32 KiB.
pub fn iq3sSignedGrid() [*]const i8 {
    return &iq3s_signed_flat;
}

const iq3s_signed_flat: [512 * 16 * 4]i8 = build: {
    @setEvalBranchQuota(400_000);
    var out: [512 * 16 * 4]i8 = undefined;
    for (0..512) |index| {
        const raw: [4]u8 = @bitCast(quant_mod.iq_grid.iq3s_grid[index]);
        for (0..16) |pattern| {
            for (0..4) |k| {
                const value: i8 = @intCast(raw[k]);
                out[(index * 16 + pattern) * 4 + k] = if ((pattern >> k) & 1 == 1) -value else value;
            }
        }
    }
    break :build out;
};

pub fn buildIQ3_SRowDot(func: *Function, comptime host: bool) std.mem.Allocator.Error!void {
    const block_bytes = 110;
    const groups = 8;
    const quads = 8;

    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const f16_t = try func.types.intern(.{ .float = .f16 });
    const v16 = try func.types.intern(.{ .vector = .{ .len = 16, .elem = i8_t } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });

    // Splitting the f32 accumulator reassociates it, which changes rounding.
    try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = if (host) "no_contract" else "fast_math", .value = .flag } });

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const out = if (host) undefined else try func.appendBlockParam(entry, ptr_t);
    const weights = try func.appendBlockParam(entry, ptr_t);
    const xq = try func.appendBlockParam(entry, ptr_t);
    const xd = try func.appendBlockParam(entry, ptr_t);
    const n = try func.appendBlockParam(entry, i32_t);
    const grid = try func.appendBlockParam(entry, ptr_t);
    const row = if (host) try func.appendInst(entry, i32_t, .{ .iconst = 0 }) else try func.appendBlockParam(entry, i32_t);
    if (!host) {
        try gpu.attrs.setBuiltin(func, row, .global_id_x);
        try gpu.attrs.setLocalSize(func, .{ 1, 1, 1 });
    }
    const row_blocks = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .mul, .lhs = row, .rhs = n } });
    const row_bytes = try func.appendArithImm(entry, i32_t, .mul, row_blocks, block_bytes);
    const w = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = weights, .rhs = row_bytes } });

    // Thirty two bytes to assemble one group's signed weights in. There is no op that builds
    // a vector from scalars, so the quads are stored and read back as two vectors.
    const slot = try func.appendInst(entry, ptr_t, .{ .alloca = .{ .elem = v16 } });
    const spare = try func.appendInst(entry, ptr_t, .{ .alloca = .{ .elem = v16 } });
    const slot_hi = spare;

    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const vzero = try func.appendSplat(entry, v4, zero);
    const fzero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });
    const one_f = try func.appendInst(entry, f32_t, .{ .fconst = 1.0 });
    const two_f = try func.appendInst(entry, f32_t, .{ .fconst = 2.0 });
    try func.setJump(entry, header, &.{ zero, fzero });

    // The header carries the induction variable and the accumulator and nothing else, which is
    // what lets the accumulator splitting pass see a reduction loop.
    const hb = try func.appendBlockParam(header, i32_t);
    const htotal = try func.appendBlockParam(header, f32_t);
    const cmp = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hb, .rhs = n } });
    try func.appendIf(
        header,
        cmp,
        .{ .target = body, .args = &.{ hb, htotal } },
        .{ .target = exit, .args = &.{htotal} },
    );

    const bb = try func.appendBlockParam(body, i32_t);
    const btotal = try func.appendBlockParam(body, f32_t);

    const w_off = try func.appendArithImm(body, i32_t, .mul, bb, block_bytes);
    const base_w = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = w, .rhs = w_off } });

    const half = try func.appendInst(body, f16_t, .{ .load = .{ .ptr = base_w } });
    const d = try func.appendInst(body, f32_t, .{ .convert = .{ .value = half } });

    var total = btotal;
    for (0..groups) |g| {
        // The group's sub-scale is a nibble of one of four bytes at offset 106.
        const scale_ptr = try func.appendArithImm(body, ptr_t, .add, base_w, 106 + @as(i64, @intCast(g / 2)));
        const scale_byte = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = scale_ptr } });
        const scale_wide = try func.appendInst(body, u32_t, .{ .convert = .{ .value = scale_byte } });
        const nib_shifted = if (g % 2 == 0)
            scale_wide
        else
            try func.appendArithImm(body, u32_t, .shr, scale_wide, 4);
        const nibble = try func.appendArithImm(body, u32_t, .bit_and, nib_shifted, 0xf);
        const nib_f = try func.appendInst(body, f32_t, .{ .convert = .{ .value = nibble } });
        const twice = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = two_f, .rhs = nib_f } });
        const factor = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = one_f, .rhs = twice } });
        const db = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = d, .rhs = factor } });

        const qh_ptr = try func.appendArithImm(body, ptr_t, .add, base_w, 66 + @as(i64, @intCast(g)));
        const qh_byte = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = qh_ptr } });
        const qh_wide = try func.appendInst(body, u32_t, .{ .convert = .{ .value = qh_byte } });

        const signs_ptr = try func.appendArithImm(body, ptr_t, .add, base_w, 74 + @as(i64, @intCast(g * 4)));
        const sign_word = try func.appendInst(body, u32_t, .{ .load = .{ .ptr = signs_ptr } });

        for (0..quads) |j| {
            const qs_ptr = try func.appendArithImm(body, ptr_t, .add, base_w, 2 + @as(i64, @intCast(g * 8 + j)));
            const qs_byte = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = qs_ptr } });
            const qs_wide = try func.appendInst(body, u32_t, .{ .convert = .{ .value = qs_byte } });

            // Grid index j of a group takes its ninth bit from bit j of the qh byte.
            const bit_down = try func.appendArithImm(body, u32_t, .shr, qh_wide, @intCast(j));
            const bit = try func.appendArithImm(body, u32_t, .bit_and, bit_down, 1);
            const bit_up = try func.appendArithImm(body, u32_t, .shl, bit, 8);
            const index = try func.appendInst(body, u32_t, .{ .arith = .{ .op = .bit_or, .lhs = qs_wide, .rhs = bit_up } });

            // Four sign bits for the four weights this quad covers.
            const sign_down = try func.appendArithImm(body, u32_t, .shr, sign_word, @intCast(j * 4));
            const sign_nib = try func.appendArithImm(body, u32_t, .bit_and, sign_down, 0xf);

            const paired = try func.appendArithImm(body, u32_t, .shl, index, 4);
            const entry_no = try func.appendInst(body, u32_t, .{ .arith = .{ .op = .bit_or, .lhs = paired, .rhs = sign_nib } });
            const byte_off = try func.appendArithImm(body, u32_t, .shl, entry_no, 2);
            const quad_ptr = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = grid, .rhs = byte_off } });
            const quad = try func.appendInst(body, u32_t, .{ .load = .{ .ptr = quad_ptr } });

            const dst = try func.appendArithImm(body, ptr_t, .add, if (j < 4) slot else slot_hi, @intCast((j % 4) * 4));
            _ = try func.appendStmtRaw(body, .{ .store = .{ .value = quad, .ptr = dst } });
        }

        const lo = try func.appendInst(body, v16, .{ .load = .{ .ptr = slot } });
        const hi = try func.appendInst(body, v16, .{ .load = .{ .ptr = slot_hi } });

        const base = try func.appendArithImm(body, i32_t, .mul, bb, 256);
        const g_off = try func.appendArithImm(body, i32_t, .add, base, @intCast(g * 32));
        const xq_lo_p = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = xq, .rhs = g_off } });
        const xq_hi_p = try func.appendArithImm(body, ptr_t, .add, xq_lo_p, 16);
        const xq_lo = try func.appendInst(body, v16, .{ .load = .{ .ptr = xq_lo_p } });
        const xq_hi = try func.appendInst(body, v16, .{ .load = .{ .ptr = xq_hi_p } });

        const acc0 = try func.appendDot(body, vzero, lo, xq_lo);
        const acc1 = try func.appendDot(body, acc0, hi, xq_hi);
        const whole = try func.appendReduce(body, .add, acc1);
        const fwhole = try func.appendInst(body, f32_t, .{ .convert = .{ .value = whole } });

        // The activation carries its own scale per block of thirty two.
        const xd_i = try func.appendArithImm(body, i32_t, .mul, bb, 8);
        const xd_at = try func.appendArithImm(body, i32_t, .add, xd_i, @intCast(g));
        const xd_off = try func.appendArithImm(body, i32_t, .mul, xd_at, 4);
        const xd_p = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = xd, .rhs = xd_off } });
        const dx = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = xd_p } });

        const scaled = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = db, .rhs = dx } });
        const term = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = scaled, .rhs = fwhole } });
        total = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = total, .rhs = term } });
    }

    const nb = try func.appendArithImm(body, i32_t, .add, bb, 1);
    try func.setJump(body, header, &.{ nb, total });

    const etotal = try func.appendBlockParam(exit, f32_t);
    if (host) {
        func.setTerminator(exit, .{ .ret = ir.function.Ret.one(etotal) });
        return;
    }
    const out_off = try func.appendArithImm(exit, i32_t, .mul, row, 4);
    const out_ptr = try func.appendInst(exit, ptr_t, .{ .arith = .{ .op = .add, .lhs = out, .rhs = out_off } });
    try func.appendStore(exit, etotal, out_ptr);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
}

/// Scalar codebook implementation of IQ4_XS. It is intentionally simple: this path is
/// primarily for portable Anvil CPU execution, and keeps all model decoding inside the kernel.
fn buildIQ4_XSRowDot(func: *Function) std.mem.Allocator.Error!void {
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const f16_t = try func.types.intern(.{ .float = .f16 });
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const weights = try func.appendBlockParam(entry, ptr_t);
    const x = try func.appendBlockParam(entry, ptr_t);
    const table = try func.appendBlockParam(entry, ptr_t);
    const n = try func.appendBlockParam(entry, i32_t);
    const cols = try func.appendBlockParam(entry, i32_t);
    const row = try func.appendBlockParam(entry, i32_t);
    try gpu.attrs.setBuiltin(func, row, .global_id_x);
    try gpu.attrs.setLocalSize(func, .{ 1, 1, 1 });
    const row_blocks = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .mul, .lhs = row, .rhs = n } });
    const row_bytes = try func.appendArithImm(entry, i32_t, .mul, row_blocks, 136);
    const base_w = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = weights, .rhs = row_bytes } });
    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const fzero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });
    try func.setJump(entry, header, &.{ zero, fzero });
    const hb = try func.appendBlockParam(header, i32_t);
    const htotal = try func.appendBlockParam(header, f32_t);
    const cmp = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hb, .rhs = n } });
    try func.appendIf(header, cmp, .{ .target = body, .args = &.{ hb, htotal } }, .{ .target = exit, .args = &.{htotal} });
    const bb = try func.appendBlockParam(body, i32_t);
    const btotal = try func.appendBlockParam(body, f32_t);
    const boff = try func.appendArithImm(body, i32_t, .mul, bb, 136);
    const bw = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = base_w, .rhs = boff } });
    const xoff_elems = try func.appendArithImm(body, i32_t, .mul, bb, 256);
    const xoff = try func.appendArithImm(body, i32_t, .mul, xoff_elems, 4);
    const bx = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = xoff } });
    const d16 = try func.appendInst(body, f16_t, .{ .load = .{ .ptr = bw } });
    const d = try func.appendInst(body, f32_t, .{ .convert = .{ .value = d16 } });
    const u16_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 16 } });
    const sh = try func.appendInst(body, u16_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, 2) } });
    const sh32 = try func.appendInst(body, i32_t, .{ .convert = .{ .value = sh } });
    var total = btotal;
    inline for (0..8) |ib| {
        const slp = try func.appendArithImm(body, ptr_t, .add, bw, 4 + @as(i64, @intCast(ib / 2)));
        const slb = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = slp } });
        var sl = try func.appendInst(body, i32_t, .{ .convert = .{ .value = slb } });
        if (ib % 2 == 1) sl = try func.appendArithImm(body, i32_t, .shr, sl, 4);
        sl = try func.appendArithImm(body, i32_t, .bit_and, sl, 0xf);
        const high = try func.appendArithImm(body, i32_t, .shr, sh32, @intCast(ib * 2));
        const high2 = try func.appendArithImm(body, i32_t, .bit_and, high, 3);
        const high4 = try func.appendArithImm(body, i32_t, .shl, high2, 4);
        const scale_i = try func.appendInst(body, i32_t, .{ .arith = .{ .op = .bit_or, .lhs = sl, .rhs = high4 } });
        const scale_f = try func.appendInst(body, f32_t, .{ .convert = .{ .value = scale_i } });
        const f32_32 = try func.appendInst(body, f32_t, .{ .fconst = 32.0 });
        const centered = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .sub, .lhs = scale_f, .rhs = f32_32 } });
        const ds = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = d, .rhs = centered } });
        const qbase = try func.appendArithImm(body, ptr_t, .add, bw, 8 + @as(i64, @intCast(ib * 16)));
        const xbase = try func.appendArithImm(body, ptr_t, .add, bx, ib * 32 * @sizeOf(f32));
        inline for (0..16) |lane| {
            const qb = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, qbase, @intCast(lane)) } });
            const qi = try func.appendInst(body, i32_t, .{ .convert = .{ .value = qb } });
            const lo = try func.appendArithImm(body, i32_t, .bit_and, qi, 15);
            const hi = try func.appendArithImm(body, i32_t, .shr, qi, 4);
            const lp = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = table, .rhs = lo } });
            const hp = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = table, .rhs = hi } });
            const lv = try func.appendInst(body, f32_t, .{ .convert = .{ .value = try func.appendInst(body, i8_t, .{ .load = .{ .ptr = lp } }) } });
            const hv = try func.appendInst(body, f32_t, .{ .convert = .{ .value = try func.appendInst(body, i8_t, .{ .load = .{ .ptr = hp } }) } });
            const xl = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, xbase, lane * @sizeOf(f32)) } });
            const xh = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, xbase, (16 + lane) * @sizeOf(f32)) } });
            const term = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = lv, .rhs = xl } }), .rhs = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = hv, .rhs = xh } }) } });
            const scaled = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = ds, .rhs = term } });
            total = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = total, .rhs = scaled } });
        }
    }
    const nb = try func.appendArithImm(body, i32_t, .add, bb, 1);
    try func.setJump(body, header, &.{ nb, total });
    const result = try func.appendBlockParam(exit, f32_t);
    const outp = try func.appendInst(exit, ptr_t, .{ .arith = .{ .op = .add, .lhs = out, .rhs = try func.appendArithImm(exit, i32_t, .mul, row, 4) } });
    try func.appendStore(exit, result, outp);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
    _ = cols;
}

fn buildQ6_KRowDot(func: *Function) std.mem.Allocator.Error!void {
    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const u32_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const f16_t = try func.types.intern(.{ .float = .f16 });
    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();
    const out = try func.appendBlockParam(entry, ptr_t);
    const weights = try func.appendBlockParam(entry, ptr_t);
    const x = try func.appendBlockParam(entry, ptr_t);
    const n = try func.appendBlockParam(entry, i32_t);
    const row = try func.appendBlockParam(entry, i32_t);
    try gpu.attrs.setBuiltin(func, row, .global_id_x);
    try gpu.attrs.setLocalSize(func, .{ 1, 1, 1 });
    const row_blocks = try func.appendInst(entry, i32_t, .{ .arith = .{ .op = .mul, .lhs = row, .rhs = n } });
    const row_bytes = try func.appendArithImm(entry, i32_t, .mul, row_blocks, 210);
    const base_w = try func.appendInst(entry, ptr_t, .{ .arith = .{ .op = .add, .lhs = weights, .rhs = row_bytes } });
    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const fzero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });
    try func.setJump(entry, header, &.{ zero, fzero });
    const hb = try func.appendBlockParam(header, i32_t);
    const htotal = try func.appendBlockParam(header, f32_t);
    const cmp = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hb, .rhs = n } });
    try func.appendIf(header, cmp, .{ .target = body, .args = &.{ hb, htotal } }, .{ .target = exit, .args = &.{htotal} });
    const bb = try func.appendBlockParam(body, i32_t);
    const btotal = try func.appendBlockParam(body, f32_t);
    const boff = try func.appendArithImm(body, i32_t, .mul, bb, 210);
    const bw = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = base_w, .rhs = boff } });
    const xoff = try func.appendArithImm(body, i32_t, .mul, bb, 256 * @sizeOf(f32));
    const bx = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = x, .rhs = xoff } });
    const d16 = try func.appendInst(body, f16_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, 208) } });
    const d = try func.appendInst(body, f32_t, .{ .convert = .{ .value = d16 } });
    var t0 = btotal;
    var t1 = fzero;
    var t2 = fzero;
    var t3 = fzero;
    inline for (0..2) |half| {
        const ql_base = half * 64;
        const qh_base = half * 32;
        const sc_base = half * 8;
        inline for (0..32) |l| {
            inline for (0..4) |q| {
                const ql_off = ql_base + l + (if (q == 1 or q == 3) 32 else 0);
                const qh_off = 128 + qh_base + l;
                const ql = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, @intCast(ql_off)) } });
                const qli = try func.appendInst(body, u32_t, .{ .convert = .{ .value = ql } });
                const nib = if (q < 2) qli else try func.appendArithImm(body, u32_t, .shr, qli, 4);
                const low = try func.appendArithImm(body, u32_t, .bit_and, nib, 15);
                const qh = try func.appendInst(body, u8_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, qh_off) } });
                const qhi = try func.appendInst(body, u32_t, .{ .convert = .{ .value = qh } });
                const qshift = @as(i64, @intCast(q * 2));
                const high0 = try func.appendArithImm(body, u32_t, .shr, qhi, qshift);
                const high = try func.appendArithImm(body, u32_t, .bit_and, high0, 3);
                const high4 = try func.appendArithImm(body, u32_t, .shl, high, 4);
                const qi_u = try func.appendInst(body, u32_t, .{ .arith = .{ .op = .bit_or, .lhs = low, .rhs = high4 } });
                const qi = try func.appendInst(body, i32_t, .{ .convert = .{ .value = qi_u } });
                const centered = try func.appendArithImm(body, i32_t, .sub, qi, 32);
                const scale = try func.appendInst(body, i8_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, 192 + sc_base + (l / 16) + q * 2) } });
                const sf = try func.appendInst(body, f32_t, .{ .convert = .{ .value = scale } });
                const qf = try func.appendInst(body, f32_t, .{ .convert = .{ .value = centered } });
                const wv = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = d, .rhs = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = sf, .rhs = qf } }) } });
                const xpos = half * 128 + q * 32 + l;
                const xpos_bytes = xpos * 4;
                const xv = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bx, @intCast(xpos_bytes)) } });
                const term = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = wv, .rhs = xv } });
                if (q == 0) t0 = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = t0, .rhs = term } }) else if (q == 1) t1 = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = t1, .rhs = term } }) else if (q == 2) t2 = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = t2, .rhs = term } }) else t3 = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = t3, .rhs = term } });
            }
        }
    }
    var total = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = t0, .rhs = t1 } });
    total = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = total, .rhs = t2 } });
    total = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = total, .rhs = t3 } });
    const nb = try func.appendArithImm(body, i32_t, .add, bb, 1);
    try func.setJump(body, header, &.{ nb, total });
    const result = try func.appendBlockParam(exit, f32_t);
    const outp = try func.appendInst(exit, ptr_t, .{ .arith = .{ .op = .add, .lhs = out, .rhs = try func.appendArithImm(exit, i32_t, .mul, row, 4) } });
    try func.appendStore(exit, result, outp);
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
}

/// One Q6_K row against `inputs` activations quantized to int8 in blocks of 32.
///
/// Sixteen values share an int8 scale, so a group is one `dot` scaled in integer, and two
/// groups are one activation block. The six bit codes are unpacked in sixteen byte lanes, and
/// the offset of 32 is a byte subtract. With `inputs` of two the decoded weights are
/// shared and the results go to the pointer after the second activation.
pub fn buildQ6_KRowDotInt(func: *Function, comptime inputs: usize) std.mem.Allocator.Error!void {
    const block_bytes = 210;

    const ptr_t = try func.types.ptrGlobal();
    const bool_t = try func.types.intern(.bool);
    const i32_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const i8_t = try func.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    const u8_t = try func.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const f32_t = try func.types.intern(.{ .float = .f32 });
    const f16_t = try func.types.intern(.{ .float = .f16 });
    const v16 = try func.types.intern(.{ .vector = .{ .len = 16, .elem = i8_t } });
    const v16u = try func.types.intern(.{ .vector = .{ .len = 16, .elem = u8_t } });
    const v4 = try func.types.intern(.{ .vector = .{ .len = 4, .elem = i32_t } });

    try func.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });

    const entry = try func.appendBlock();
    const header = try func.appendBlock();
    const body = try func.appendBlock();
    const exit = try func.appendBlock();

    const weights = try func.appendBlockParam(entry, ptr_t);
    var xq: [inputs]ir.function.Value = undefined;
    var xd: [inputs]ir.function.Value = undefined;
    xq[0] = try func.appendBlockParam(entry, ptr_t);
    xd[0] = try func.appendBlockParam(entry, ptr_t);
    const n = try func.appendBlockParam(entry, i32_t);
    if (inputs == 2) {
        xq[1] = try func.appendBlockParam(entry, ptr_t);
        xd[1] = try func.appendBlockParam(entry, ptr_t);
    }
    const out = if (inputs == 2) try func.appendBlockParam(entry, ptr_t) else undefined;

    const zero = try func.appendInst(entry, i32_t, .{ .iconst = 0 });
    const vzero = try func.appendSplat(entry, v4, zero);
    const fzero = try func.appendInst(entry, f32_t, .{ .fconst = 0.0 });

    // Byte masks and the offset, broadcast once. Shift counts are splatted where they are used
    // so that each folds into the shift instruction.
    const low_mask = try splatConst(func, entry, v16u, u8_t, 0x0f);
    const high_mask = try splatConst(func, entry, v16u, u8_t, 0x30);
    const bias = try splatConst(func, entry, v16u, u8_t, 32);

    var entry_args: [1 + inputs]ir.function.Value = undefined;
    entry_args[0] = zero;
    for (1..1 + inputs) |i| entry_args[i] = fzero;
    try func.setJump(entry, header, &entry_args);

    const hb = try func.appendBlockParam(header, i32_t);
    var htotal: [inputs]ir.function.Value = undefined;
    for (&htotal) |*t| t.* = try func.appendBlockParam(header, f32_t);
    const cmp = try func.appendInst(header, bool_t, .{ .icmp = .{ .op = .lt, .lhs = hb, .rhs = n } });
    var then_args: [1 + inputs]ir.function.Value = undefined;
    then_args[0] = hb;
    for (0..inputs) |i| then_args[1 + i] = htotal[i];
    var exit_args: [inputs]ir.function.Value = undefined;
    for (0..inputs) |i| exit_args[i] = htotal[i];
    try func.appendIf(header, cmp, .{ .target = body, .args = &then_args }, .{ .target = exit, .args = &exit_args });

    const bb = try func.appendBlockParam(body, i32_t);
    var total: [inputs]ir.function.Value = undefined;
    for (&total) |*t| t.* = try func.appendBlockParam(body, f32_t);

    const w_off = try func.appendArithImm(body, i32_t, .mul, bb, block_bytes);
    const bw = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = weights, .rhs = w_off } });
    const d16 = try func.appendInst(body, f16_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, 208) } });
    const dw = try func.appendInst(body, f32_t, .{ .convert = .{ .value = d16 } });

    var bq: [inputs]ir.function.Value = undefined;
    var bd: [inputs]ir.function.Value = undefined;
    inline for (0..inputs) |i| {
        const q_off = try func.appendArithImm(body, i32_t, .mul, bb, 256);
        bq[i] = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = xq[i], .rhs = q_off } });
        const d_off = try func.appendArithImm(body, i32_t, .mul, bb, 32);
        bd[i] = try func.appendInst(body, ptr_t, .{ .arith = .{ .op = .add, .lhs = xd[i], .rhs = d_off } });
    }

    inline for (0..2) |part| {
        var low_a: [2]ir.function.Value = undefined;
        var low_b: [2]ir.function.Value = undefined;
        var high: [2]ir.function.Value = undefined;
        inline for (0..2) |h| {
            low_a[h] = try func.appendInst(body, v16u, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, part * 64 + h * 16) } });
            low_b[h] = try func.appendInst(body, v16u, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, part * 64 + 32 + h * 16) } });
            high[h] = try func.appendInst(body, v16u, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, 128 + part * 32 + h * 16) } });
        }
        inline for (0..4) |g| {
            const chunk = part * 4 + g;
            var scaled: [inputs]ir.function.Value = undefined;
            inline for (0..inputs) |i| scaled[i] = vzero;
            inline for (0..2) |h| {
                const source = if (g % 2 == 0) low_a[h] else low_b[h];
                const low = if (g < 2)
                    try func.appendInst(body, v16u, .{ .arith = .{ .op = .bit_and, .lhs = source, .rhs = low_mask } })
                else
                    try func.appendInst(body, v16u, .{ .arith = .{ .op = .shr, .lhs = source, .rhs = try splatConst(func, body, v16u, u8_t, 4) } });
                const placed = switch (g) {
                    0 => try func.appendInst(body, v16u, .{ .arith = .{ .op = .shl, .lhs = high[h], .rhs = try splatConst(func, body, v16u, u8_t, 4) } }),
                    1 => try func.appendInst(body, v16u, .{ .arith = .{ .op = .shl, .lhs = high[h], .rhs = try splatConst(func, body, v16u, u8_t, 2) } }),
                    2 => high[h],
                    else => try func.appendInst(body, v16u, .{ .arith = .{ .op = .shr, .lhs = high[h], .rhs = try splatConst(func, body, v16u, u8_t, 2) } }),
                };
                const bits = try func.appendInst(body, v16u, .{ .arith = .{ .op = .bit_and, .lhs = placed, .rhs = high_mask } });
                const code = try func.appendInst(body, v16u, .{ .arith = .{ .op = .bit_or, .lhs = low, .rhs = bits } });
                const centered = try func.appendInst(body, v16u, .{ .arith = .{ .op = .sub, .lhs = code, .rhs = bias } });
                const codes = try func.appendInst(body, v16, .{ .unary = .{ .op = .reinterpret, .value = centered } });

                const sc = try func.appendInst(body, i8_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bw, 192 + part * 8 + g * 2 + h) } });
                const sc32 = try func.appendInst(body, i32_t, .{ .convert = .{ .value = sc } });
                const scale = try func.appendSplat(body, v4, sc32);
                inline for (0..inputs) |i| {
                    const a = try func.appendInst(body, v16, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bq[i], chunk * 32 + h * 16) } });
                    const product = try func.appendDot(body, vzero, codes, a);
                    const weighted = try func.appendInst(body, v4, .{ .arith = .{ .op = .mul, .lhs = product, .rhs = scale } });
                    scaled[i] = if (h == 0) weighted else try func.appendInst(body, v4, .{ .arith = .{ .op = .add, .lhs = scaled[i], .rhs = weighted } });
                }
            }
            inline for (0..inputs) |i| {
                const sum = try func.appendReduce(body, .add, scaled[i]);
                const fsum = try func.appendInst(body, f32_t, .{ .convert = .{ .value = sum } });
                const dx = try func.appendInst(body, f32_t, .{ .load = .{ .ptr = try func.appendArithImm(body, ptr_t, .add, bd[i], chunk * 4) } });
                const factor = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = dw, .rhs = dx } });
                const term = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .mul, .lhs = factor, .rhs = fsum } });
                total[i] = try func.appendInst(body, f32_t, .{ .arith = .{ .op = .add, .lhs = total[i], .rhs = term } });
            }
        }
    }

    const nb = try func.appendArithImm(body, i32_t, .add, bb, 1);
    var next_args: [1 + inputs]ir.function.Value = undefined;
    next_args[0] = nb;
    for (0..inputs) |i| next_args[1 + i] = total[i];
    try func.setJump(body, header, &next_args);

    var result: [inputs]ir.function.Value = undefined;
    for (&result) |*r| r.* = try func.appendBlockParam(exit, f32_t);
    if (inputs == 1) {
        func.setTerminator(exit, .{ .ret = ir.function.Ret.one(result[0]) });
        return;
    }
    try func.appendStore(exit, result[0], out);
    try func.appendStore(exit, result[1], try func.appendArithImm(exit, ptr_t, .add, out, 4));
    func.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
}

fn splatConst(func: *Function, block: ir.function.Block, vec: ir.types.Type, scalar_t: ir.types.Type, value: i32) std.mem.Allocator.Error!ir.function.Value {
    return func.appendSplat(block, vec, try func.appendInst(block, scalar_t, .{ .iconst = value }));
}

test "the generated q8_0 row kernel matches a scalar reference" {
    const allocator = std.testing.allocator;

    var compute = Compute.initDefault(allocator) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();

    var prng = std.Random.DefaultPrng.init(0x5d07);
    const rand = prng.random();

    // Several block counts, including one, so a miscounted loop cannot hide.
    for ([_]usize{ 1, 2, 8, 33, 65, 128 }) |blocks| {
        const w = try allocator.alloc(u8, blocks * 34);
        defer allocator.free(w);
        const xq = try allocator.alloc(i8, blocks * 32);
        defer allocator.free(xq);
        const xd = try allocator.alloc(f32, blocks);
        defer allocator.free(xd);

        rand.bytes(w);
        for (xq) |*v| v.* = @bitCast(rand.int(u8));
        for (xd, 0..) |*v, b| {
            // A sane f16 scale per block, since a random one is often a NaN.
            const scale: f16 = @floatCast(rand.float(f32) * 0.05 + 0.001);
            std.mem.writeInt(u16, w[b * 34 ..][0..2], @bitCast(scale), .little);
            v.* = rand.float(f32) * 0.02 + 0.001;
        }

        var want: f32 = 0.0;
        for (0..blocks) |b| {
            const dw: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, w[b * 34 ..][0..2], .little))));
            var acc: i32 = 0;
            for (0..32) |j| {
                acc += @as(i32, @as(i8, @bitCast(w[b * 34 + 2 + j]))) * @as(i32, xq[b * 32 + j]);
            }
            want += dw * xd[b] * @as(f32, @floatFromInt(acc));
        }

        var result: [1]f32 = undefined;
        try compute.q8_0Gemv(&result, w, xq, xd, @intCast(blocks));
        const got = result[0];
        try std.testing.expect(@abs(want - got) <= 1e-4 * @max(1.0, @abs(want)));
    }
}

test "Anvil CPU JIT executes the f32 matrix kernel" {
    const allocator = std.testing.allocator;
    var compute = Compute.initNamed(allocator, "cpu", 0) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();

    const weights = [_]f32{
        1.0,  2.0, 3.0,
        -1.0, 0.5, 4.0,
    };
    const x = [_]f32{ 2.0, -1.0, 0.5 };
    var out: [2]f32 = undefined;
    try compute.f32Gemv(&out, std.mem.sliceAsBytes(&weights), &x, 3);
    try std.testing.expectEqualSlices(f32, &.{ 1.5, -0.5 }, &out);
}

test "the generated iq3_s row kernel matches the zig dot" {
    const allocator = std.testing.allocator;

    var compute = Compute.initDefault(allocator) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();

    var prng = std.Random.DefaultPrng.init(0x13a7);
    const rand = prng.random();

    // Several block counts, including one, so a miscounted loop cannot hide.
    for ([_]usize{ 1, 2, 8, 16, 32 }) |blocks| {
        const row = try allocator.alloc(u8, blocks * 110);
        defer allocator.free(row);
        rand.bytes(row);
        // A plausible block scale, so a wild exponent cannot swamp the comparison.
        for (0..blocks) |b| {
            const scale: f16 = @floatCast(0.002 + 0.01 * rand.float(f32));
            std.mem.writeInt(u16, row[b * 110 ..][0..2], @bitCast(scale), .little);
        }

        const xq = try allocator.alloc(i8, blocks * 256);
        defer allocator.free(xq);
        for (xq) |*v| v.* = @intCast(@as(i32, rand.intRangeAtMost(i8, -127, 127)));
        const xd = try allocator.alloc(f32, blocks * 8);
        defer allocator.free(xd);
        for (xd) |*v| v.* = 0.001 + 0.01 * rand.float(f32);

        var result: [1]f32 = undefined;
        try compute.iq3_sGemv(&result, row, xq, xd, @intCast(blocks));
        const got = result[0];
        const want = reference(row, xq, xd, blocks);

        // The generated kernel splits its accumulator, so this is rounding agreement rather
        // than equality. Measured against the scale of the terms, not the result, which can
        // cancel to near nothing.
        var scale: f32 = 0;
        for (xd) |v| scale += v * 256.0 * 127.0 * 15.0;
        if (@abs(got - want) / scale > 1e-6) {
            std.debug.print("blocks {d}: got {d} want {d}\n", .{ blocks, got, want });
            return error.TestUnexpectedResult;
        }
    }
}

fn checkQuantizedRows(compute: *Compute) !void {
    var rng = std.Random.DefaultPrng.init(0xcafe);
    const random = rng.random();
    const blocks = 8;
    var x: [blocks * 256]f32 = undefined;
    for (&x) |*v| v.* = random.float(f32) * 2 - 1;
    inline for (.{ quant_mod.QuantType.iq4_xs, quant_mod.QuantType.q6_k }) |kind| {
        const stride = if (kind == .iq4_xs) 136 else 210;
        const offset = if (kind == .iq4_xs) 0 else 208;
        var got: [3]f32 = undefined;
        var bytes: [got.len * blocks * stride]u8 = undefined;
        random.bytes(&bytes);
        for (0..got.len * blocks) |i| {
            std.mem.writeInt(u16, bytes[i * stride + offset ..][0..2], @bitCast(@as(f16, 0.001)), .little);
        }
        if (kind == .iq4_xs)
            try compute.iq4_xsGemv(&got, &bytes, &x, blocks)
        else
            try compute.q6_kGemv(&got, &bytes, got.len, x.len, &x);
        for (got, 0..) |value, i| {
            var decoded: [x.len]f32 = undefined;
            try quant_mod.dequantize(kind, bytes[i * blocks * stride ..][0 .. blocks * stride], &decoded);
            var want: f32 = 0;
            for (decoded, x) |w, v| want += w * v;
            try std.testing.expectApproxEqAbs(want, value, 0.001 * @max(1, @abs(want)));
        }
    }
}

test "native multi-block quantized rows" {
    var compute = try Compute.initNamed(std.testing.allocator, "native", 0);
    defer compute.deinit();
    try checkQuantizedRows(&compute);
}

test "NVIDIA multi-block quantized rows" {
    try @import("card_test.zig").need();
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();
    try checkQuantizedRows(&compute);
}

test "the generated q6_k row kernel matches dequantization" {
    const allocator = std.testing.allocator;
    var compute = Compute.initNamed(allocator, "cpu", 0) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();
    var row: [210]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x6a6b);
    prng.random().bytes(&row);
    std.mem.writeInt(u16, row[208..210], @bitCast(@as(f16, 0.01)), .little);
    var x: [256]f32 = undefined;
    for (&x) |*v| v.* = prng.random().float(f32) * 2.0 - 1.0;
    var decoded: [256]f32 = undefined;
    try quant_mod.dequantize(.q6_k, &row, &decoded);
    var want: f32 = 0;
    for (decoded, x) |w, v| want += w * v;
    var got: [1]f32 = undefined;
    try compute.q6_kGemv(&got, &row, 1, 256, &x);
    try std.testing.expect(@abs(got[0] - want) <= 1e-3 * @max(1.0, @abs(want)));
}

/// A plain scalar `iq3_s` dot, written out from the format rather than from the kernel, so the
/// two cannot share a mistake.
fn reference(row: []const u8, xq: []const i8, xd: []const f32, blocks: usize) f32 {
    var total: f32 = 0;
    for (0..blocks) |b| {
        const at = b * 110;
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, row[at..][0..2], .little))));
        const qs = row[at + 2 ..][0..64];
        const qh = row[at + 66 ..][0..8];
        const signs = row[at + 74 ..][0..32];
        const scales = row[at + 106 ..][0..4];

        for (0..8) |g| {
            const nibble = if (g % 2 == 0) scales[g / 2] & 0xf else scales[g / 2] >> 4;
            const db = d * (1.0 + 2.0 * @as(f32, @floatFromInt(nibble)));

            var sum: i32 = 0;
            for (0..32) |k| {
                const j = k / 4;
                const index = @as(u16, qs[g * 8 + j]) |
                    (@as(u16, (qh[g] >> @as(u3, @intCast(j))) & 1) << 8);
                const raw: [4]u8 = @bitCast(quant_mod.iq_grid.iq3s_grid[index]);
                const magnitude: i32 = raw[k % 4];
                const bit = (signs[g * 4 + k / 8] >> @as(u3, @intCast(k % 8))) & 1;
                const value: i32 = if (bit == 1) -magnitude else magnitude;
                sum += value * @as(i32, xq[b * 256 + g * 32 + k]);
            }
            total += db * xd[b * 8 + g] * @as(f32, @floatFromInt(sum));
        }
    }
    return total;
}

test "NVIDIA grouped projections preserve matrix order and signed values" {
    try @import("card_test.zig").need();
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();
    var weights: [3][32 * 34]u8 = undefined;
    for (&weights, 0..) |*matrix, i| {
        @memset(matrix, @bitCast(-@as(i8, @intCast(i + 1))));
        for (0..32) |b| std.mem.writeInt(u16, matrix[34 * b ..][0..2], @bitCast(@as(f16, 1)), .little);
    }
    const xq: [32]i8 = @splat(-2);
    var out: [3 * 32]f32 = undefined;
    for ([_][3]usize{ .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 0, 1, 2 } }) |order| {
        try compute.q8Group(&out, &.{ &weights[order[0]], &weights[order[1]], &weights[order[2]] }, &xq, &.{1});
        for (out, 0..) |value, i| try std.testing.expectEqual(@as(f32, @floatFromInt(64 * (1 + order[i / 32]))), value);
    }
    try std.testing.expectEqual(2, compute.groups.count());
}

test "NVIDIA Q6_K pads an odd last tile without mixing rows" {
    try @import("card_test.zig").need();
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();

    const blocks = 3;
    var result: [3]f32 = undefined;
    var weight: [result.len * blocks * 210]u8 = @splat(0);
    for (0..result.len * blocks) |i| {
        const block = weight[210 * i ..][0..210];
        @memset(block[192..208], @intCast(i + 1));
        std.mem.writeInt(u16, block[208..210], @bitCast(@as(f16, 1)), .little);
    }
    var x: [blocks * 256]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt((i * 7 + i / 16) % 17);
    try compute.q6_kGemv(&result, &weight, result.len, x.len, &x);
    var y = x;
    std.mem.reverse(f32, &y);
    var second: [3]f32 = undefined;
    var both: [2][3]f32 = undefined;
    try compute.q6_kGemv(&second, &weight, second.len, y.len, &y);
    try compute.q6Pair(.{ &both[0], &both[1] }, &weight, .{ &x, &y });
    try std.testing.expectEqualSlices(f32, &result, &both[0]);
    try std.testing.expectEqualSlices(f32, &second, &both[1]);
    for (result, 0..) |value, row| {
        var expected: f32 = 0;
        for (x, 0..) |v, i| expected += -32 * v * @as(f32, @floatFromInt(row * blocks + i / 256 + 1));
        try std.testing.expectEqual(expected, value);
    }
}

test "NVIDIA paired Q8 matches separate launches for partial and complete warps" {
    try @import("card_test.zig").need();
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();
    inline for (.{ 35, 32, 48, 128, 256, 512 }) |blocks| {
        const rows = 64;
        var weights: [rows * 34 * blocks]u8 = undefined;
        var rng = std.Random.DefaultPrng.init(214);
        rng.random().bytes(&weights);
        for (0..blocks * rows) |i| std.mem.writeInt(u16, weights[34 * i ..][0..2], @bitCast(@as(f16, 0.25)), .little);
        var xq: [2][32 * blocks]i8 = undefined;
        var xd: [2][blocks]f32 = undefined;
        var expected: [2][rows]f32 = undefined;
        var actual: [2][rows]f32 = undefined;
        rng.random().bytes(std.mem.asBytes(&xq));
        for (0..2) |i| {
            for (&xd[i]) |*v| v.* = rng.random().float(f32);
            try compute.q8_0Gemv(&expected[i], &weights, &xq[i], &xd[i], blocks);
        }
        const half = weights.len / 2;
        for ([_][]const []const u8{ &.{&weights}, &.{ weights[0..half], weights[half..] } }) |matrices| {
            // Alternate the input planes on the same scratch allocation.
            // A grid reading the previous upload must fail this comparison.
            for (0..8) |iteration| {
                const a = iteration % 2;
                try compute.q8Pair(.{ &actual[0], &actual[1] }, matrices, .{ &xq[a], &xq[1 - a] }, .{ &xd[a], &xd[1 - a] });
                try std.testing.expectEqualSlices(f32, &expected[a], &actual[0]);
                try std.testing.expectEqualSlices(f32, &expected[1 - a], &actual[1]);
            }
        }
    }
}

test "NVIDIA Anvil decodes GGUF NVFP4 pairs in split-half order" {
    try @import("card_test.zig").need();
    const nv = @import("vulcan-target").nvidia.nvfp4;
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();
    const session = compute.session;
    var f = Function.init(std.testing.allocator);
    defer f.deinit();
    const b = try f.appendBlock();
    const ptr = try f.types.ptrGlobal();
    const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const float = try f.types.intern(.{ .float = .f32 });
    const dst = try f.appendBlockParam(b, ptr);
    const src = try f.appendBlockParam(b, ptr);
    const tid = try f.appendBlockParam(b, word);
    try gpu.attrs.setBuiltin(&f, tid, .global_id_x);
    try gpu.attrs.setLocalSize(&f, .{ 32, 1, 1 });
    const group = try f.appendArithImm(b, word, .shr, tid, 3);
    const scale_ptr = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = src, .rhs = group } });
    const scale = try f.appendInst(b, byte, .{ .load = .{ .ptr = scale_ptr } });
    const unit = try f.appendInst(b, float, .{ .fconst = 1 });
    const scales = try nv.Scale.init(&f, b, scale, unit, .multiply, .multiply);
    const base = try f.appendArithImm(b, ptr, .add, src, 4);
    const packed_ptr = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = tid } });
    const values = try scales.dequantize(&f, b, try nv.Pair.load(&f, b, packed_ptr));
    const extra = try f.appendArithImm(b, word, .mul, group, 8);
    const index = try f.appendInst(b, word, .{ .arith = .{ .op = .add, .lhs = tid, .rhs = extra } });
    const offset = try f.appendArithImm(b, word, .mul, index, 4);
    const out = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = dst, .rhs = offset } });
    try f.appendStore(b, values[0], out);
    try f.appendStore(b, values[1], try f.appendArithImm(b, ptr, .add, out, 32));
    f.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    var kernel = try session.compile(&f);
    defer kernel.deinit(session) catch unreachable;
    var weights: [36]u8 = undefined;
    weights[0..4].* = .{ 1, 0x38, 0x45, 0x7e };
    for (weights[4..], 0..) |*v, i| v.* = @truncate(i * 37);
    var expected: [64]f32 = undefined;
    try quant_mod.dequantize(.nvfp4, &weights, &expected);
    var source = try session.createBuffer(u8, 36, .device_local);
    defer source.deinit(session) catch unreachable;
    try source.upload(session, 0, &weights);
    var result = try session.createBuffer(f32, 64, .device_local);
    defer result.deinit(session) catch unreachable;
    try session.submit(.{ .kernel = &kernel, .grid = try anvil.Dim3.one(1), .arguments = &.{ result.argument(), source.argument() } });
    try session.synchronize();
    var actual: [64]f32 = undefined;
    try result.download(session, 0, &actual);
    try std.testing.expectEqualSlices(f32, &expected, &actual);
}

test "NVIDIA Anvil executes a block-scaled NVFP4 Tensor Core tile" {
    try @import("card_test.zig").need();
    const nv = @import("vulcan-target").nvidia.nvfp4;
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();
    const session = compute.session;
    var f = Function.init(std.testing.allocator);
    defer f.deinit();
    const b = try f.appendBlock();
    const ptr = try f.types.ptrGlobal();
    const word = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const base = try f.appendBlockParam(b, ptr);
    const lane = try f.appendBlockParam(b, word);
    try gpu.attrs.setBuiltin(&f, lane, .lane_id);
    try gpu.attrs.setLocalSize(&f, .{ 32, 1, 1 });
    const offset = try f.appendArithImm(b, word, .mul, lane, 64);
    const row = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = offset } });
    const tile = nv.Mma{
        .dst = try f.appendArithImm(b, ptr, .add, row, 48),
        .a = row,
        .b = try f.appendArithImm(b, ptr, .add, row, 16),
        .acc = try f.appendArithImm(b, ptr, .add, row, 32),
        .scale_a = try f.appendInst(b, word, .{ .load = .{ .ptr = try f.appendArithImm(b, ptr, .add, row, 24) } }),
        .scale_b = try f.appendInst(b, word, .{ .load = .{ .ptr = try f.appendArithImm(b, ptr, .add, row, 28) } }),
    };
    try tile.emit(&f, b);
    f.setTerminator(b, .{ .ret = ir.function.Ret.none() });
    var kernel = try session.compile(&f);
    defer kernel.deinit(session) catch unreachable;
    var records: [32][16]u32 = undefined;
    for (&records, 0..) |*r, i| {
        @memset(r[0..4], 0x22222222); // E2M1 ones
        @memset(r[4..6], 0x44444444); // E2M1 twos
        r[6] = 0x38383838; // UE4M3 scale 1
        r[7] = 0x40404040; // UE4M3 scale 2
        for (0..4) |j| r[8 + j] = @bitCast(@as(f32, @floatFromInt(i * 4 + j)));
        @memset(r[12..], 0);
    }
    var buffer = try session.createBuffer(u32, 32 * 16, .device_local);
    defer buffer.deinit(session) catch unreachable;
    const words = std.mem.bytesAsSlice(u32, std.mem.asBytes(&records));
    try buffer.upload(session, 0, words);
    try session.submit(.{ .kernel = &kernel, .grid = try anvil.Dim3.one(1), .arguments = &.{buffer.argument()} });
    try session.synchronize();
    try buffer.download(session, 0, words);
    for (records, 0..) |r, i| for (0..4) |j| {
        const expected: f32 = @floatFromInt(256 + i * 4 + j);
        try std.testing.expectEqual(expected, @as(f32, @bitCast(r[12 + j])));
    };
}

test "NVIDIA NVFP4 GEMV accumulates multiple tiles and keeps grouped slab offsets distinct" {
    try @import("card_test.zig").need();
    const alloc = std.testing.allocator;
    var compute = try Compute.initNamed(alloc, "nvidia", 0);
    defer compute.deinit();
    compute.nvfp4 = true;
    const pool = try anvil.native.scheduler.Pool.init(alloc, 3);
    defer pool.deinit(alloc);
    compute.packing_pool = pool;
    defer compute.packing_pool = null;
    const rows = 64;
    const cols = 2048;
    const stride = cols / 32 * 34;
    const weights = try alloc.alloc(u8, rows * stride);
    defer alloc.free(weights);
    var q: [cols]i8 = undefined;
    var d: [cols / 32]f32 = undefined;
    var expected: [rows]f32 = @splat(0);
    for (&d, 0..) |*scale, i| {
        scale.* = if (i % 3 == 0) 0.25 else 0.5;
        for (0..32) |j| q[i * 32 + j] = if ((i + j) % 3 == 0) -3 else 6;
    }
    for (0..rows) |row| for (0..cols / 32) |i| {
        const block = weights[row * stride + i * 34 ..][0..34];
        const scale: f16 = if ((row + i) % 3 == 0) 0.00390625 else 0.0078125;
        std.mem.writeInt(u16, block[0..2], @bitCast(scale), .little);
        for (0..32) |j| {
            const value: i8 = if ((row + j + i) % 5 == 0) -3 else 6;
            block[2 + j] = @bitCast(value);
            expected[row] += @as(f32, scale) * d[i] * @as(f32, @floatFromInt(value * q[i * 32 + j]));
        }
    };
    var actual: [rows]f32 = undefined;
    try compute.q8_0Gemv(&actual, weights, &q, &d, d.len);
    try std.testing.expectEqualSlices(f32, &expected, &actual);
    try std.testing.expect(compute.nv_kernels[0] != null);
    const half = rows / 2;
    for (0..2) |_| {
        try compute.q8Group(&actual, &.{ weights[stride * half ..], weights[0 .. stride * half] }, &q, &d);
        try std.testing.expectEqualSlices(f32, expected[half..], actual[0..half]);
        try std.testing.expectEqualSlices(f32, expected[0..half], actual[half..]);
    }
    var q2: [cols]i8 = undefined;
    var d2: [cols / 32]f32 = undefined;
    for (&q2, 0..) |*v, i| v.* = @as(i8, @intCast(i % 15)) - 7;
    for (&d2, 0..) |*v, i| v.* = if (i % 2 == 0) 0.0625 else 0.375;
    var other: [rows]f32 = undefined;
    try compute.q8_0Gemv(&other, weights, &q2, &d2, d.len);
    var paired: [2][rows]f32 = undefined;
    try compute.q8Pair(.{ &paired[0], &paired[1] }, &.{weights}, .{ &q, &q2 }, .{ &d, &d2 });
    try std.testing.expect(compute.nv_kernels[Compute.nv_widths.len] != null);
    try std.testing.expectEqualSlices(f32, &expected, &paired[0]);
    try std.testing.expectEqualSlices(f32, &other, &paired[1]);
    try std.testing.expectEqual(2, compute.groups.count());
}

test "NVIDIA paired vocabulary projection reuses cached Q6_K rows for unrelated positions" {
    try @import("card_test.zig").need();
    var compute = try Compute.initNamed(std.testing.allocator, "nvidia", 0);
    defer compute.deinit();
    const rows = 65;
    const blocks = 16;
    var raw: [rows * blocks * 210]u8 = undefined;
    var rng = std.Random.DefaultPrng.init(8321);
    rng.random().bytes(&raw);
    for (0..rows * blocks) |i| {
        const scale: f16 = @floatCast(rng.random().float(f32) * 0.001);
        std.mem.writeInt(u16, raw[i * 210 + 208 ..][0..2], @bitCast(scale), .little);
    }
    var inputs: [2][blocks * 256]f32 = undefined;
    var single: [2][rows]f32 = undefined;
    var both: [2][rows]f32 = undefined;
    for (&inputs, &single) |*x, *y| {
        for (x) |*v| v.* = rng.random().float(f32) * 2 - 1;
        try compute.q6_kGemv(y, &raw, rows, x.len, x);
    }
    for (0..2) |i| {
        try compute.q6Pair(.{ &both[0], &both[1] }, &raw, .{ &inputs[i], &inputs[1 - i] });
        try std.testing.expectEqualSlices(f32, &single[i], &both[0]);
        try std.testing.expectEqualSlices(f32, &single[1 - i], &both[1]);
    }
    try std.testing.expectEqual(1, compute.regions.count());
}

test "NVIDIA paired NVFP4 preserves independent scales and grouped row order across projection widths" {
    try @import("card_test.zig").need();
    const alloc = std.testing.allocator;
    var compute = try Compute.initNamed(alloc, "nvidia", 0);
    defer compute.deinit();
    compute.nvfp4 = true;
    var rng = std.Random.DefaultPrng.init(735912);
    const rows = 128;
    for (Compute.nv_widths, 0..) |cols, index| {
        const raw = try alloc.alloc(u8, rows * (cols / 32) * 34);
        defer alloc.free(raw);
        rng.random().bytes(raw);
        for (0..raw.len / 34) |i| {
            const scale: f16 = @floatCast(rng.random().float(f32) * 0.002);
            std.mem.writeInt(u16, raw[i * 34 ..][0..2], @bitCast(scale), .little);
        }
        const mats = [_][]const u8{ raw[raw.len / 2 ..], raw[0 .. raw.len / 2] };
        var q: [2][16384]i8 = undefined;
        var d: [2][512]f32 = undefined;
        var serial: [2][rows]f32 = undefined;
        var pair: [2][rows]f32 = undefined;
        for (0..2) |i| {
            rng.random().bytes(std.mem.asBytes(&q[i]));
            for (&d[i]) |*v| v.* = rng.random().float(f32) * (if (i == 0) @as(f32, 0.01) else 0.25);
            try compute.q8Group(&serial[i], &mats, q[i][0..cols], d[i][0 .. cols / 32]);
        }
        for (0..2) |i| {
            try compute.q8Pair(.{ &pair[i], &pair[1 - i] }, &mats, .{ q[i][0..cols], q[1 - i][0..cols] }, .{ d[i][0 .. cols / 32], d[1 - i][0 .. cols / 32] });
            try std.testing.expect(compute.nv_kernels[Compute.nv_widths.len + index] != null);
            for (0..2) |j| try std.testing.expectEqualSlices(f32, &serial[j], &pair[j]);
        }
    }
}

/// Decode-only counters for a compute session's paired routed projections.
pub const RouteStats = struct {
    pairs: u64 = 0,
    distinct: u64 = 0,
    selections: u64 = 0,
    paired_bytes: u64 = 0,
    separate_bytes: u64 = 0,
    split_down: u64 = 0,

    /// Logical weight bytes issued by the kernels, independent of cache hits.
    pub fn record(self: *RouteStats, selected: usize, unique: usize, gate_up: usize, down: usize, shared_down: bool) void {
        self.pairs += 1;
        self.distinct += unique;
        self.selections += selected;
        self.paired_bytes += unique * gate_up + (if (shared_down) unique else selected) * down;
        self.separate_bytes += selected * (gate_up + down);
        self.split_down += @intFromBool(!shared_down);
    }
};

test "route accounting counts repeated Q6 down reads separately" {
    var stats = RouteStats{};
    stats.record(16, 13, 200, 100, true);
    stats.record(16, 12, 200, 150, false);
    try std.testing.expectEqual(2, stats.pairs);
    try std.testing.expectEqual(25, stats.distinct);
    try std.testing.expectEqual(32, stats.selections);
    try std.testing.expectEqual(8700, stats.paired_bytes);
    try std.testing.expectEqual(10400, stats.separate_bytes);
    try std.testing.expectEqual(1, stats.split_down);
}

/// Cost of running the shared GPU expert during either CPU projection.
/// A table belongs to one compute session, so observations never cross devices.
pub const MoeSchedule = struct {
    pub const Cost = struct {
        ns: [2]f64 = @splat(0),
        samples: [2]usize = @splat(0),
        down: bool = false,

        pub fn choose(self: *const Cost) bool {
            const total = self.samples[0] + self.samples[1];
            if (total < 12) return (total % 4 == 1 or total % 4 == 2);
            return if (total % 32 == 31) !self.down else self.down;
        }

        pub fn observe(self: *Cost, down: bool, elapsed: u64) void {
            const i = @intFromBool(down);
            self.samples[i] += 1;
            const value: f64 = @floatFromInt(elapsed);
            const old = self.ns[i];
            // Ignore the first dispatch on each path, including lazy uploads.
            if (self.samples[i] <= 1) return;
            self.ns[i] = if (old == 0) value else old + (std.math.clamp(value, old / 2, old * 2) - old) / @min(@as(f64, @floatFromInt(self.samples[i] - 1)), 8);
            if (@min(self.samples[0], self.samples[1]) >= 6 and
                self.ns[@intFromBool(!self.down)] < self.ns[@intFromBool(self.down)] * 0.95)
                self.down = !self.down;
        }
    };
    // Each of the two tokens routes to k experts. Their union has k..2k entries.
    pairs: [8][9]Cost = @splat(@splat(.{})),
    singles: [8]Cost = @splat(.{}),
};

test "MoE scheduling measures both paths separately for each expert footprint" {
    var plan = MoeSchedule{};
    const cost = &plan.pairs[7][3];
    for (0..12) |_| {
        const down = cost.choose();
        cost.observe(down, if (down) 70 else 100);
    }
    try std.testing.expect(cost.choose());
    try std.testing.expectEqualSlices(usize, &.{ 6, 6 }, &cost.samples);
    try std.testing.expect(!plan.pairs[7][4].choose());
    for (0..32) |_| {
        const down = cost.choose();
        cost.observe(down, if (down) 180 else 100);
    }
    try std.testing.expect(!cost.choose());
}

test "persistent Anvil cache executes across sessions and rejects a damaged entry" {
    const builtin = @import("builtin");
    if (builtin.os.tag != .linux or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const path = try allocator.print(".zig-cache/tmp/{s}/kernels", .{tmp.sub_path});
    defer allocator.free(path);
    for (0..3) |pass| {
        var cache = try ArtifactCache.open(std.testing.io, path);
        defer cache.close();
        var compute = try Compute.initNamedCached(allocator, "cpu", 0, &cache);
        defer compute.deinit();
        const weights = [_]f32{ 1, 2, 3, -1, 0.5, 4 };
        var result: [2]f32 = undefined;
        try compute.f32Gemv(&result, std.mem.sliceAsBytes(&weights), &.{ 2, -1, 0.5 }, 3);
        try std.testing.expectEqualSlices(f32, &.{ 1.5, -0.5 }, &result);
        // Five kernels of Compute itself, and one per field of the host kernel set when it exists.
        const count: usize = if (compute.host == null) 5 else 5 + @typeInfo(@import("host_dot.zig").Kernels).@"struct".field_names.len;
        const misses = ([_]usize{ count, 0, 1 })[pass];
        try std.testing.expectEqual(misses, cache.misses);
        try std.testing.expectEqual(misses, cache.writes);
        try std.testing.expectEqual(count - misses, cache.hits);
        if (pass == 1) {
            var dir = try tmp.dir.openDir(std.testing.io, "kernels", .{ .iterate = true });
            defer dir.close(std.testing.io);
            var iter = dir.iterate();
            const entry = (try iter.next(std.testing.io)).?;
            try dir.writeFile(std.testing.io, .{ .sub_path = entry.name, .data = &(@as([64]u8, @splat(0))) });
        }
    }
}

test "NVIDIA persistent SASS cache restores quantized kernels into a fresh session" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    try @import("card_test.zig").need();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const allocator = std.testing.allocator;
    const path = try allocator.print(".zig-cache/tmp/{s}/sass", .{tmp.sub_path});
    defer allocator.free(path);
    for (0..2) |pass| {
        var cache = try ArtifactCache.open(std.testing.io, path);
        defer cache.close();
        var compute = try Compute.initNamedCached(allocator, "nvidia", 0, &cache);
        defer compute.deinit();
        try checkQuantizedRows(&compute);
        if (pass == 0) {
            try std.testing.expect(cache.writes >= 5);
            try std.testing.expectEqual(0, cache.hits);
        } else {
            try std.testing.expect(cache.hits >= 5);
            try std.testing.expectEqual(0, cache.misses);
        }
    }
}
