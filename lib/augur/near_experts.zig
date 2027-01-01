//! A copy of the routed experts for a cluster. Each work group keeps a block of rows of every
//! matrix in its own memory, in proportion to its workers, so all groups have work whatever
//! experts a token takes.
const std = @import("std");
const weights = @import("augur-weights");
const mxfp4_int = @import("mxfp4_int.zig");
const mxfp4 = @import("mxfp4_gemv.zig");
const pool_mod = @import("pool.zig");
const Context = @import("Context.zig").Context;
const loader = @import("nemo_loader.zig");

const page = std.heap.page_size_min;
const block = mxfp4_int.block;

/// Slices of the rows of one matrix. A slice is one task of the pool.
pub const ways = 32;

pub const Error = loader.Error || loader.PlaceError;
pub const Part = weights.Mxfp4.Which;

/// Where the packed matrices come from.
pub const Source = struct {
    ctx: *const anyopaque,
    layers: usize,
    experts: usize,
    latent: usize,
    hidden: usize,
    view: *const fn (ctx: *const anyopaque, layer: usize, e: usize, part: Part) loader.Error!mxfp4.ExpertView,
};

const Matrix = struct {
    rows: usize,
    /// Weight bytes and scale bytes of one row.
    bytes: usize,
    scales: usize,
    /// Rows that a slice cannot divide.
    unit: usize,

    fn row(self: Matrix, nth: usize) usize {
        return self.rows / self.unit * nth / ways * self.unit;
    }
    fn size(self: Matrix, bank: *const Bank) usize {
        return (self.row(bank.end) - self.row(bank.first)) * (self.bytes + self.scales);
    }
};

/// The slices `first..end` of every matrix, in the memory of one work group. The pool workers of
/// the group end at `workers_end`.
pub const Bank = struct { bytes: []align(page) u8, first: usize, end: usize, stride: usize, workers_end: usize };

/// Rows of one matrix from row `first`, in the layout of `mxfp4_int.interleave`.
pub const Rows = struct { weights: [*]const u8, scales: [*]const u8, first: usize };

pub const Task = struct { bank: *const Bank, expert: usize, nth: usize };

pub const Near = struct {
    allocator: std.mem.Allocator,
    banks: []Bank,
    matrices: std.EnumArray(Part, Matrix),
    experts: usize,
    /// Memory of all banks.
    total: usize,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, exec: *const Context, groups: []const pool_mod.WorkGroup, source: Source) Error!Near {
        if (source.latent % block != 0 or source.hidden % block != 0) return error.Malformed;
        var self = Near{
            .allocator = allocator,
            .banks = try allocator.alloc(Bank, groups.len),
            .experts = source.experts,
            .matrices = .init(.{
                // The rows of the first product are quantized in blocks for the second one.
                .w1 = .{ .rows = source.hidden, .bytes = source.latent / 2, .scales = source.latent / block, .unit = block },
                .w2 = .{ .rows = source.latent, .bytes = source.hidden / 2, .scales = source.hidden / block, .unit = 4 },
            }),
            .total = 0,
        };
        var made: usize = 0;
        errdefer {
            for (self.banks[0..made]) |bank| std.posix.munmap(bank.bytes);
            allocator.free(self.banks);
        }
        var workers: usize = 0;
        for (groups) |group| workers += group.count;
        const count = source.layers * source.experts;
        for (self.banks, groups) |*bank, group| {
            bank.* = .{ .bytes = undefined, .first = ways * group.first / workers, .end = ways * (group.first + group.count) / workers, .stride = 0, .workers_end = group.first + group.count };
            const size = self.matrices.get(.w1).size(bank) + self.matrices.get(.w2).size(bank);
            bank.stride = std.mem.alignForward(usize, size, 64);
            self.total += count * bank.stride;
        }
        if (weights.Store.memoryAvailable(io)) |free| {
            if (free < self.total + self.total / 8) return error.NotEnoughMemory;
        }
        const nodes = weights.numa.Nodes.allowed();
        for (self.banks, groups) |*bank, group| {
            // An allocator can write to new memory before the policy is set.
            bank.bytes = std.posix.mmap(null, @max(count * bank.stride, 1), .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE, .ANONYMOUS = true }, -1, 0) catch return error.OutOfMemory;
            made += 1;
            if (nodes) |n| if (!n.prefer(bank.bytes, group.node)) return error.PlacementFailed;
        }
        var fill = Fill{ .near = &self, .source = source };
        exec.run(count, exec.workers(), &fill, Fill.range);
        const code = fill.first_error.load(.acquire);
        if (code != 0) return @errorCast(@errorFromInt(code));
        return self;
    }

    pub fn deinit(self: *Near) void {
        for (self.banks) |bank| std.posix.munmap(bank.bytes);
        self.allocator.free(self.banks);
        self.* = undefined;
    }

    pub fn rows(self: *const Near, layer: usize, e: usize, part: Part, bank: *const Bank) Rows {
        const m = self.matrices.get(part);
        const first = m.row(bank.first);
        const skip = if (part == .w1) 0 else self.matrices.get(.w1).size(bank);
        const at = bank.bytes.ptr + (layer * self.experts + e) * bank.stride + skip;
        return .{ .weights = at, .scales = at + (m.row(bank.end) - first) * m.bytes, .first = first };
    }

    /// Task `index` of `count * ways` for `count` experts. The tasks of a bank are together, in
    /// the order of the work groups, so the pool gives them to the workers of that group first.
    pub fn task(self: *const Near, index: usize, count: usize) Task {
        for (self.banks) |*bank| {
            if (index >= count * bank.end) continue;
            const inside = index - count * bank.first;
            const each = bank.end - bank.first;
            return .{ .bank = bank, .expert = inside / each, .nth = bank.first + inside % each };
        }
        unreachable;
    }

    /// The bank of a pool worker.
    pub fn home(self: *const Near, worker: usize) usize {
        for (self.banks, 0..) |bank, i| if (worker < bank.workers_end) return i;
        return 0;
    }

    /// The rows of slice `nth`.
    pub fn slice(self: *const Near, part: Part, nth: usize) [2]usize {
        const m = self.matrices.get(part);
        return .{ m.row(nth), m.row(nth + 1) };
    }
};

const Fill = struct {
    near: *const Near,
    source: Source,
    first_error: std.atomic.Value(u16) = .init(0),

    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *Fill = @ptrCast(@alignCast(ctx));
        for (first..last) |i| self.one(i) catch |err| self.first_error.store(@intFromError(err), .release);
    }

    fn one(self: *Fill, index: usize) loader.Error!void {
        const layer = index / self.near.experts;
        const e = index % self.near.experts;
        for (std.enums.values(Part)) |part| {
            const m = self.near.matrices.get(part);
            const view = try self.source.view(self.source.ctx, layer, e, part);
            if (view.w.data.len != m.rows * m.bytes or view.scale.data.len != m.rows * m.scales) return error.Malformed;
            for (self.near.banks) |*bank| {
                const to = self.near.rows(layer, e, part, bank);
                const count = m.row(bank.end) - to.first;
                var row: usize = 0;
                while (row < count) : (row += 4) {
                    const from = to.first + row;
                    mxfp4_int.interleave(
                        @constCast(to.weights)[row * m.bytes ..][0 .. 4 * m.bytes],
                        @constCast(to.scales)[row * m.scales ..][0 .. 4 * m.scales],
                        view.w.data[from * m.bytes ..][0 .. 4 * m.bytes],
                        view.scale.data[from * m.scales ..][0 .. 4 * m.scales],
                        m.scales,
                    );
                }
            }
        }
    }
};
