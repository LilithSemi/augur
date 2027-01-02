//! Products of matrices with the inputs of many tokens. A weight row is unpacked once and then
//! meets all of them. The result for a token does not depend on the tokens beside it.

const std = @import("std");
const augur_weights = @import("augur-weights");
const four = @import("host_four.zig");
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const quant = augur_weights.quant;
const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error;

/// Rows of values, and the same values as eight bit integers in groups of 32.
pub const Inputs = struct {
    cols: usize,
    values: []f32,
    q: []i8,
    d: []f32,
    /// Eight times the sum of each group of `q`.
    sums: []i32,

    pub fn alloc(a: std.mem.Allocator, rows: usize, cols: usize) error{OutOfMemory}!Inputs {
        var self = try allocBytes(a, rows, cols);
        self.values = try a.alloc(f32, rows * cols);
        return self;
    }

    /// Inputs that only ever exist as integers.
    pub fn allocBytes(a: std.mem.Allocator, rows: usize, cols: usize) error{OutOfMemory}!Inputs {
        return .{
            .cols = cols,
            .values = &.{},
            .q = try a.alloc(i8, rows * cols),
            .d = try a.alloc(f32, rows * (cols / 32)),
            .sums = try a.alloc(i32, rows * (cols / 32)),
        };
    }

    pub fn row(self: *const Inputs, i: usize) []f32 {
        return self.values[i * self.cols ..][0..self.cols];
    }

    /// The same memory with every row cut into `parts` rows.
    pub fn cut(self: *const Inputs, parts: usize) Inputs {
        std.debug.assert(self.cols % parts == 0 and (self.cols / parts % 32 == 0 or self.cols < 32 * parts));
        var out = self.*;
        out.cols = self.cols / parts;
        return out;
    }

    /// Makes the integers of row `i`. Columns after the last whole group of 32 have none.
    pub fn round(self: *const Inputs, exec: *const Context, i: usize) void {
        self.roundPart(exec, i, 0, self.row(i));
    }

    /// The same for the columns from `first` on, which have the values of `x`.
    pub fn roundPart(self: *const Inputs, exec: *const Context, i: usize, first: usize, x: []const f32) void {
        const groups = x.len / 32;
        if (groups == 0) return;
        const group = i * (self.cols / 32) + first / 32;
        const q = self.q[i * self.cols + first ..][0 .. groups * 32];
        gemv.roundInput(exec, x[0..q.len], q, self.d[group..][0..groups]);
        for (self.sums[group..][0..groups], 0..) |*sum, g| sum.* = gemv.eightSums(q[32 * g ..][0..32]);
    }

    pub fn view(self: *const Inputs, i: usize) four.Input {
        const group = i * (self.cols / 32);
        return .{ .q = self.q[i * self.cols ..].ptr, .d = self.d[group..].ptr, .sums = self.sums[group..].ptr };
    }
};

/// A matrix times one input of each token. Token `t` reads row `first + t * step` of `in`.
pub const Product = struct {
    matrix: Tensor,
    in: *const Inputs,
    first: usize = 0,
    step: usize = 1,
    out: Out,

    pub const Out = union(enum) {
        rows: struct { base: []f32, stride: usize },
        list: []const []f32,

        fn of(self: Out, t: usize) []f32 {
            return switch (self) {
                .rows => |r| r.base[t * r.stride ..],
                .list => |list| list[t],
            };
        }
    };
};

/// Products that one call takes.
pub const max_products = 16;
const row_tile = 32;
/// The integers of this many inputs fit in the private cache of a core.
pub const token_tile = 64;

/// What the workers need to unpack rows of up to `cols` columns.
pub const Rooms = struct {
    groups: []four.Group,
    each: usize,

    pub fn alloc(a: std.mem.Allocator, workers: usize, cols: usize) error{OutOfMemory}!Rooms {
        const each = cols / 32;
        return .{ .groups = try a.alloc(four.Group, workers * each), .each = each };
    }

    pub fn of(self: *const Rooms, slot: usize, cols: usize) []four.Group {
        return self.groups[slot * self.each ..][0 .. cols / 32];
    }
};

/// Whether the integer kernels run this matrix.
pub fn unpacks(matrix: Tensor) bool {
    return matrix.dims[0] % 4 == 0 and four.supports(matrix.quant, @intCast(matrix.dims[1]));
}

/// Runs the products for `count` tokens. They must not read what another one writes.
pub fn multiply(exec: *const Context, kernels: ?*const four.Kernels, products: []const Product, count: usize, rooms: *const Rooms) Error!void {
    std.debug.assert(products.len <= max_products);
    var work: Work = .{ .exec = exec, .kernels = kernels, .products = products, .count = count, .rooms = rooms };
    work.spans = (count + token_tile - 1) / token_tile;
    for (products, work.ends[0..products.len]) |p, *end| {
        const rows: usize = @intCast(p.matrix.dims[0]);
        const size = std.math.mul(u64, rows, try quant.rowBytes(p.matrix.quant, p.matrix.dims[1])) catch return error.Malformed;
        if (p.matrix.data.len < size) return error.Malformed;
        std.debug.assert(p.in.cols == p.matrix.dims[1]);
        work.total += (rows + row_tile - 1) / row_tile * work.spans;
        end.* = work.total;
    }
    exec.runChunked(work.total, exec.workers(), 16, &work, Work.run, null);
    if (work.failed.load(.monotonic)) return error.Malformed;
}

const Work = struct {
    exec: *const Context,
    kernels: ?*const four.Kernels,
    products: []const Product,
    count: usize,
    rooms: *const Rooms,
    spans: usize = 0,
    total: usize = 0,
    ends: [max_products]usize = undefined,
    failed: std.atomic.Value(bool) = .init(false),

    fn run(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Work = @ptrCast(@alignCast(ctx));
        var at = first;
        var index: usize = 0;
        while (at < last) : (at += 1) {
            while (at >= self.ends[index]) index += 1;
            const place = at - if (index == 0) 0 else self.ends[index - 1];
            self.tile(&self.products[index], place / self.spans, place % self.spans, slot) catch self.failed.store(true, .monotonic);
        }
    }

    fn tile(self: *Work, p: *const Product, block: usize, span: usize, slot: usize) Error!void {
        const rows: usize = @intCast(p.matrix.dims[0]);
        const cols = p.in.cols;
        const from = block * row_tile;
        const to = @min(rows, from + row_tile);
        const tokens = [2]usize{ span * token_tile, @min(self.count, (span + 1) * token_tile) };
        const size: usize = @intCast(try quant.rowBytes(p.matrix.quant, cols));
        if (self.kernels) |kernels| if (unpacks(p.matrix)) {
            const groups = self.rooms.of(slot, cols);
            var r = from;
            while (r < to) : (r += 4) {
                four.unpack(p.matrix.quant, groups, p.matrix.data[r * size ..][0 .. 4 * size]);
                for (tokens[0]..tokens[1]) |t| kernels.call(p.matrix.quant, groups, p.in.view(p.first + t * p.step), p.out.of(t)[r..][0..4]);
            }
            return;
        };
        const rows_data = p.matrix.data[from * size ..][0 .. (to - from) * size];
        if (p.matrix.quant == .f32) {
            var outs: [token_tile][]f32 = undefined;
            var xs: [token_tile][]const f32 = undefined;
            const n = tokens[1] - tokens[0];
            for (outs[0..n], xs[0..n], tokens[0]..) |*out, *x, t| {
                out.* = p.out.of(t)[from..to];
                x.* = p.in.row(p.first + t * p.step);
            }
            if (gemv.floatRows(self.exec, outs[0..n], rows_data, cols, xs[0..n])) return;
        }
        // The general path reads a row again for each token. `x` stands for scratch, which only
        // limits the workers of a range that starts here.
        for (tokens[0]..tokens[1]) |t| {
            const x = p.in.row(p.first + t * p.step);
            try gemv.gemv(self.exec, p.out.of(t)[from..to], rows_data, p.matrix.quant, to - from, cols, x, x);
        }
    }
};

test "many inputs give the bits of one input, for every format and block" {
    const gpa = std.testing.allocator;
    var scope = try @import("host_scope_test.zig").Scope.init(gpa);
    defer scope.deinit();
    var kernels = (try four.Kernels.init(gpa, null)).?;
    defer kernels.deinit();
    const pool = try @import("pool.zig").Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    const exec: Context = .{ .compute = &scope.engine, .pool = pool, .ways = pool.slots() };
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = 36;
    const cols = 256;
    const most = token_tile + 3;
    var prng = std.Random.DefaultPrng.init(17);
    const random = prng.random();
    const in: Inputs = try .alloc(a, 2 * most, cols);
    for (in.values) |*v| v.* = random.floatNorm(f32);
    for (0..2 * most) |i| in.round(&exec, i);
    const rooms: Rooms = try .alloc(a, exec.workers(), cols);
    var products: [7]Product = undefined;
    for (&products, [_]augur_weights.QuantType{ .q8_0, .q6_k, .q4_k, .iq1_s, .f32, .bf16, .q5_k }, 0..) |*p, kind, i| {
        const data = try a.alloc(u8, @intCast(rows * try quant.rowBytes(kind, cols)));
        if (kind == .f32) {
            for (std.mem.bytesAsSlice(f32, data)) |*v| v.* = random.floatNorm(f32);
        } else four.sample(random, kind, data);
        if (kind == .bf16) for (0..data.len / 2) |k| std.mem.writeInt(u16, data[2 * k ..][0..2], @truncate(@as(u32, @bitCast(random.floatNorm(f32))) >> 16), .little);
        p.* = .{
            .matrix = .{ .name = "", .dims = &.{ rows, cols }, .quant = kind, .data = data },
            .in = &in,
            .first = i % 2,
            .step = 2,
            .out = .{ .rows = .{ .base = try a.alloc(f32, most * (rows + 1)), .stride = rows + 1 } },
        };
    }
    for ([_]usize{ 1, 3, most }) |count| {
        for (&products) |*p| @memset(p.out.rows.base, 7);
        try multiply(&exec, &kernels, &products, count, &rooms);
        for (&products) |*p| for (0..most) |t| {
            const got = p.out.of(t)[0 .. rows + 1];
            try std.testing.expectEqual(7, got[rows]);
            if (t >= count) {
                try std.testing.expectEqual(7, got[0]);
                continue;
            }
            var want: [rows]f32 = undefined;
            const i = p.first + t * p.step;
            // `gemv` has no integer kernel for Q4_K and IQ1_S, which the test of the kernels covers.
            switch (p.matrix.quant) {
                .q4_k, .iq1_s => for (&want, 0..) |*w, r| {
                    var plain: [cols]f32 = undefined;
                    const size = p.matrix.data.len / rows;
                    try quant.dequantize(p.matrix.quant, p.matrix.data[r * size ..][0..size], &plain);
                    var sum: f64 = 0;
                    for (plain, in.q[i * cols ..][0..cols], 0..) |x, q, c| sum += @as(f64, x) * @as(f64, @floatFromInt(q)) * in.d[i * (cols / 32) + c / 32];
                    w.* = @floatCast(sum);
                },
                else => try gemv.gemvWith(&exec, .{ .q6_integer = true }, &want, p.matrix.data, p.matrix.quant, rows, cols, in.row(i), in.values),
            }
            for (want, got[0..rows]) |w, g| {
                if (p.matrix.quant == .q4_k or p.matrix.quant == .iq1_s) try std.testing.expectApproxEqAbs(w, g, 1e-3) else try std.testing.expectEqual(w, g);
            }
        };
    }
}
