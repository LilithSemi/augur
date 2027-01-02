//! Runs the routed experts of a DeepSeek layer on the host for all tokens of a pass. An expert
//! takes its tokens together, so its rows are unpacked once.

const std = @import("std");
const anvil = @import("anvil");
const augur_weights = @import("augur-weights");
const four = @import("host_four.zig");
const gemv = @import("gemv.zig");
const loader = @import("deepseek_loader.zig");
const low_bit = @import("host_low_bit.zig");
const many = @import("many_gemv.zig");
const ops = @import("ops.zig");
const Context = @import("Context.zig").Context;
const DeepseekConfig = @import("DeepseekConfig.zig").DeepseekConfig;
const Tensor = augur_weights.Tensor;

pub const Error = augur_weights.Error || error{ComputeFailed};

/// Rows of the first two matrices in one task. The result is rounded in groups of this size.
const tile = 32;
/// Rows of the last matrix in one task.
const down_tile = 16;
/// With this many tokens it is faster to unpack the rows of the file than to read `planes`.
const many_members = 8;

pub const Kernels = struct {
    four: four.Kernels,
    /// For experts that `loader.Model.unpack` has unpacked.
    planes: low_bit.Kernels,

    /// Null when the host has no native kernels.
    pub fn init(gpa: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) anvil.Error!?Kernels {
        var rows = try four.Kernels.init(gpa, cache) orelse return null;
        errdefer rows.deinit();
        return .{ .four = rows, .planes = (try low_bit.Kernels.init(gpa, cache)).? };
    }

    pub fn deinit(self: *Kernels) void {
        self.four.deinit();
        self.planes.deinit();
    }
};

/// Whether the kernels take the experts of this layer. The formats of the three matrices may
/// differ.
pub fn supports(moe: *const loader.Moe) bool {
    const e = moe.experts[0];
    if (e.gate.dims[0] % tile != 0 or e.down.dims[0] % down_tile != 0) return false;
    for ([_]Tensor{ e.gate, e.up, e.down }) |t| if (!many.unpacks(t)) return false;
    return true;
}

pub const Work = struct {
    moe: DeepseekConfig.Moe,
    /// The chosen experts in ascending order.
    touched: []u32,
    /// Where the members of each expert start. A member is a place in the list of choices.
    starts: []u32,
    members: []u32,
    /// The inner values of each choice.
    inner: many.Inputs,
    /// For each worker the two inputs of the gated unit, `[member][tile]`.
    gate: []f32,
    up: []f32,
    /// For each worker the vectors of the general path.
    plain: []f32,

    pub fn alloc(a: std.mem.Allocator, workers: usize, moe: DeepseekConfig.Moe, hidden: usize, width: usize) error{OutOfMemory}!Work {
        return .{
            .moe = moe,
            .touched = try a.alloc(u32, moe.experts),
            .starts = try a.alloc(u32, moe.experts + 1),
            .members = try a.alloc(u32, width * moe.used),
            .inner = try .allocBytes(a, width * moe.used, moe.width),
            .gate = try a.alloc(f32, workers * width * tile),
            .up = try a.alloc(f32, workers * width * tile),
            .plain = try a.alloc(f32, workers * (3 * moe.width + hidden)),
        };
    }

    /// Adds the output of the chosen experts to the rows of `out`. `choices` has the same number for
    /// each token, in ascending order.
    pub fn run(self: *Work, exec: *const Context, kernels: ?*const Kernels, moe: *const loader.Moe, choices: []const ops.Choice, in: *const many.Inputs, out: []f32, rooms: *const many.Rooms) Error!void {
        var pass: Pass = .{ .work = self, .exec = exec, .moe = moe, .choices = choices, .in = in, .out = out, .rooms = rooms };
        const k = kernels orelse return pass.runPlain();
        if (!supports(moe)) return pass.runPlain();
        pass.kernels = k;
        pass.touched = self.group(choices);
        // The first region makes the inner values. The second one runs over the rows of the
        // output, so that a row belongs to one worker and adds its experts in order.
        exec.runChunked(pass.touched.len * self.moe.width / tile, exec.workers(), 16, &pass, Pass.project, null);
        exec.runChunked(in.cols / down_tile, exec.workers(), 16, &pass, Pass.collect, null);
    }

    /// Lists the tokens of each expert and returns the experts that have any.
    fn group(self: *Work, choices: []const ops.Choice) []const u32 {
        @memset(self.starts, 0);
        for (choices) |c| self.starts[c.id + 1] += 1;
        var count: usize = 0;
        for (self.starts[1..], 0..) |*start, id| {
            if (start.* != 0) {
                self.touched[count] = @intCast(id);
                count += 1;
            }
            start.* += self.starts[id];
        }
        for (choices, 0..) |c, i| {
            self.members[self.starts[c.id]] = @intCast(i);
            self.starts[c.id] += 1;
        }
        // Each start is now that of the next expert.
        std.mem.copyBackwards(u32, self.starts[1..], self.starts[0..self.moe.experts]);
        self.starts[0] = 0;
        return self.touched[0..count];
    }

    fn membersOf(self: *const Work, id: usize) []const u32 {
        return self.members[self.starts[id]..self.starts[id + 1]];
    }
};

const Pass = struct {
    work: *Work,
    exec: *const Context,
    kernels: *const Kernels = undefined,
    moe: *const loader.Moe,
    choices: []const ops.Choice,
    in: *const many.Inputs,
    out: []f32,
    rooms: *const many.Rooms,
    touched: []const u32 = &.{},
    failed: std.atomic.Value(bool) = .init(false),

    fn project(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Pass = @ptrCast(@alignCast(ctx));
        const work = self.work;
        const tiles = work.moe.width / tile;
        const room = work.gate.len / self.exec.workers();
        const gate = work.gate[slot * room ..][0..room];
        const up = work.up[slot * room ..][0..room];
        for (first..last) |index| {
            const id = self.touched[index / tiles];
            const block = index % tiles;
            const members = work.membersOf(id);
            const expert = &self.moe.experts[id];
            const planes = if (self.planesFor(members)) |p| &p[id] else null;
            self.rows(expert.gate, if (planes) |p| p.gate else null, block, .{ .members = members, .out = gate, .slot = slot });
            self.rows(expert.up, if (planes) |p| p.up else null, block, .{ .members = members, .out = up, .slot = slot });
            for (members, 0..) |member, m| {
                var act: [tile]f32 = undefined;
                ops.swigluClamp(&act, gate[m * tile ..][0..tile], up[m * tile ..][0..tile], 1, work.moe.limit);
                work.inner.roundPart(self.exec, member, block * tile, &act);
            }
        }
    }

    fn planesFor(self: *const Pass, members: []const u32) ?[]const loader.Planes {
        return if (members.len < many_members) self.moe.planes else null;
    }

    const Target = struct { members: []const u32, out: []f32, slot: usize };

    /// The products of `tile` rows with the inputs of all members.
    fn rows(self: *const Pass, matrix: Tensor, planes: ?[]const u8, block: usize, to: Target) void {
        for (0..tile / 4) |k| {
            const quad = self.open(matrix, planes, block * tile / 4 + k, to.slot);
            for (to.members, 0..) |member, m| quad.times(self.kernels, self.in.view(member / self.work.moe.used), to.out[m * tile + 4 * k ..][0..4]);
        }
    }

    fn collect(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Pass = @ptrCast(@alignCast(ctx));
        const work = self.work;
        for (self.touched) |id| {
            const members = work.membersOf(id);
            const planes = if (self.planesFor(members)) |p| p[id].down else null;
            for (first * down_tile / 4..last * down_tile / 4) |k| {
                const quad = self.open(self.moe.experts[id].down, planes, k, slot);
                for (members) |member| {
                    var part: [4]f32 = undefined;
                    quad.times(self.kernels, work.inner.view(member), &part);
                    const weight = self.choices[member].weight;
                    const to = self.out[member / work.moe.used * self.in.cols + 4 * k ..][0..4];
                    for (to, part) |*o, v| o.* += weight * v;
                }
            }
        }
    }

    /// Four rows that are ready for products.
    const Quad = struct {
        kind: augur_weights.QuantType,
        groups: []const four.Group,
        planes: ?[*]const u8,

        fn times(self: *const Quad, kernels: *const Kernels, x: four.Input, out: *[4]f32) void {
            if (self.planes) |p| return kernels.planes.call(p, x, self.groups.len / 8, out);
            kernels.four.call(self.kind, self.groups, x, out);
        }
    };

    fn open(self: *const Pass, matrix: Tensor, planes: ?[]const u8, index: usize, slot: usize) Quad {
        const cols: usize = @intCast(matrix.dims[1]);
        const groups = self.rooms.of(slot, cols);
        if (planes) |p| return .{ .kind = matrix.quant, .groups = groups, .planes = p.ptr + index * (cols / 256) * low_bit.packed_block };
        const layout = augur_weights.quant.layout(matrix.quant);
        const size = cols / layout.block_elems * layout.block_bytes;
        four.unpack(matrix.quant, groups, matrix.data[4 * index * size ..][0 .. 4 * size]);
        // The rows of these formats are so short that the core does not fetch the next ones in
        // time. The others are slower with it.
        if (matrix.quant == .iq1_s or matrix.quant == .iq2_xxs) {
            const next = matrix.data[4 * (index + 1) * size ..];
            var at: usize = 0;
            while (at < @min(next.len, 4 * size)) : (at += 64) @prefetch(&next[at], .{ .locality = 2 });
        }
        return .{ .kind = matrix.quant, .groups = groups, .planes = null };
    }

    /// Takes every format, one token at a time.
    fn runPlain(self: *Pass) Error!void {
        const count = self.choices.len / self.work.moe.used;
        // One token runs here, so that its products can use all workers.
        if (count == 1) plainTokens(self, 0, 1, 0) else self.exec.runChunked(count, self.exec.workers(), 16, self, plainTokens, null);
        if (self.failed.load(.monotonic)) return error.Malformed;
    }

    fn plainTokens(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        const self: *Pass = @ptrCast(@alignCast(ctx));
        for (first..last) |t| self.plainToken(t, slot) catch self.failed.store(true, .monotonic);
    }

    fn plainToken(self: *Pass, t: usize, slot: usize) Error!void {
        const width = self.work.moe.width;
        const hidden = self.in.cols;
        const size = 3 * width + hidden;
        const room = self.work.plain[slot * size ..][0..size];
        const gate = room[0..width];
        const up = room[width..][0..width];
        const act = room[2 * width ..][0..width];
        const part = room[3 * width ..];
        const used = self.work.moe.used;
        for (self.choices[t * used ..][0..used]) |c| {
            const e = &self.moe.experts[c.id];
            try self.multiply(gate, e.gate, self.in.row(t));
            try self.multiply(up, e.up, self.in.row(t));
            ops.swigluClamp(act, gate, up, 1, self.work.moe.limit);
            for (act) |*v| v.* *= c.weight;
            try self.multiply(part, e.down, act);
            for (self.out[t * hidden ..][0..hidden], part) |*o, v| o.* += v;
        }
    }

    fn multiply(self: *const Pass, out: []f32, matrix: Tensor, x: []const f32) Error!void {
        // The size of the scratch sets the number of workers, and no kernel writes to it.
        const scratch: []f32 = @ptrCast(std.mem.sliceAsBytes(self.rooms.groups));
        return gemv.gemvTensor(self.exec, out, matrix, x, scratch);
    }
};

test "experts of every format give the output of the decoded weights, for any block" {
    const gpa = std.testing.allocator;
    var kernels = try Kernels.init(gpa, null) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var scope = try @import("host_scope_test.zig").Scope.init(gpa);
    defer scope.deinit();
    const pool = try @import("pool.zig").Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    const exec: Context = .{ .compute = &scope.engine, .pool = pool, .ways = pool.slots() };
    const width = 256;
    const hidden = 512;
    const tokens = 5;
    var prng = std.Random.DefaultPrng.init(12);
    const random = prng.random();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const settings: DeepseekConfig.Moe = .{ .experts = 4, .used = 2, .width = width, .scale = 1, .limit = 10 };
    const in: many.Inputs = try .alloc(a, tokens, hidden);
    for (in.values) |*v| v.* = random.floatNorm(f32);
    for (0..tokens) |t| in.round(&exec, t);
    const rooms: many.Rooms = try .alloc(a, exec.workers(), hidden);
    var work: Work = try .alloc(a, exec.workers(), settings, hidden, tokens);
    var choices: [2 * tokens]ops.Choice = undefined;
    for (0..tokens) |t| {
        choices[2 * t] = .{ .id = @intCast(t % 2), .weight = 0.7 };
        choices[2 * t + 1] = .{ .id = @intCast(2 + t / 4), .weight = 0.4 };
    }

    // The files of one name mix formats: the gate and the up matrix first, then the down matrix.
    const Kind = augur_weights.QuantType;
    for ([_][2]Kind{ .{ .iq1_s, .iq2_xxs }, .{ .iq1_s, .iq1_s }, .{ .q4_k, .q6_k }, .{ .q4_k, .q4_k }, .{ .q8_0, .q8_0 }, .{ .q5_k, .q5_k } }) |kinds| {
        var list: [4]loader.Expert = undefined;
        for (&list) |*e| e.* = .{
            .gate = try randomTensor(a, random, kinds[0], &.{ width, hidden }),
            .up = try randomTensor(a, random, kinds[0], &.{ width, hidden }),
            .down = try randomTensor(a, random, kinds[1], &.{ hidden, width }),
        };
        var moe: loader.Moe = .{ .router = undefined, .bias = &.{}, .shared = undefined, .experts = &list };
        try std.testing.expectEqual(kinds[0] != .q5_k, supports(&moe));
        var want: [tokens][hidden]f64 = @splat(@splat(1));
        for (choices, 0..) |c, i| try addDecoded(a, &list[c.id], in.row(i / 2), c.weight, &want[i / 2]);
        var first: [tokens][hidden]f32 = undefined;
        for (0..3) |round| {
            // The last round reads the unpacked form, which only IQ1_S has.
            if (round == 2) moe.planes = try loader.unpackExperts(a, &exec, &list);
            var out: [tokens][hidden]f32 = @splat(@splat(1));
            if (round == 1) {
                for (0..tokens) |t| {
                    const one: many.Inputs = try .alloc(a, 1, hidden);
                    @memcpy(one.values, in.row(t));
                    one.round(&exec, 0);
                    try work.run(&exec, &kernels, &moe, choices[2 * t ..][0..2], &one, &out[t], &rooms);
                }
            } else try work.run(&exec, &kernels, &moe, &choices, &in, @ptrCast(&out), &rooms);
            if (round == 0) first = out;
            for (want, out, first) |w, o, f| {
                var peak: f64 = 0;
                for (w) |v| peak = @max(peak, @abs(v));
                for (w, o) |x, y| try std.testing.expectApproxEqAbs(x, y, 1e-4 * peak);
                try std.testing.expectEqualSlices(f32, &f, &o);
            }
        }
    }
}

fn randomTensor(a: std.mem.Allocator, random: std.Random, kind: augur_weights.QuantType, dims: []const u64) !Tensor {
    const data = try a.alloc(u8, @intCast(dims[0] * try augur_weights.quant.rowBytes(kind, dims[1])));
    four.sample(random, kind, data);
    return .{ .name = "", .dims = try a.dupe(u64, dims), .quant = kind, .data = data };
}

fn addDecoded(a: std.mem.Allocator, e: *const loader.Expert, x: []const f32, weight: f32, out: []f64) !void {
    const gate = try decodedProduct(a, e.gate, x);
    const up = try decodedProduct(a, e.up, x);
    const act = try a.alloc(f32, gate.len);
    ops.swigluClamp(act, gate, up, 1, 10);
    for (out, try decodedProduct(a, e.down, act)) |*o, v| o.* += weight * v;
}

fn decodedProduct(a: std.mem.Allocator, t: Tensor, exact: []const f32) ![]f32 {
    const x = try a.dupe(f32, exact);
    if (many.unpacks(t)) {
        // The kernels round their input to eight bits.
        const in: many.Inputs = try .allocBytes(a, 1, x.len);
        in.roundPart(&.{}, 0, 0, exact);
        for (x, in.q, 0..) |*v, q, i| v.* = @as(f32, @floatFromInt(q)) * in.d[i / 32];
    }
    const plain = try a.alloc(f32, t.dims[0] * t.dims[1]);
    try augur_weights.quant.dequantize(t.quant, t.data, plain);
    const out = try a.alloc(f32, t.dims[0]);
    for (out, 0..) |*o, r| {
        o.* = 0;
        for (plain[r * x.len ..][0..x.len], x) |w, v| o.* += w * v;
    }
    return out;
}
