//! Products of four matrix rows that are unpacked to bytes, built as Vulcan IR.
//!
//! A pass over many tokens reads a row once for each of them, so it unpacks the row once and
//! then multiplies bytes. It is faster than the kernels for packed rows for one token too, and
//! gives their bits where there is one.

const std = @import("std");
const anvil = @import("anvil");
const ir = @import("vulcan-ir");
const quant = @import("augur-weights").quant;
const gemv = @import("gemv.zig");
const B = @import("host_ir.zig");

const V = ir.function.Value;
const Cache = ?*anvil.Session.ArtifactCache;
const QuantType = quant.QuantType;
const grids = quant.iq_grid;
const Bytes = @Vector(16, u8);

/// Four rows at 32 columns.
pub const Group = extern struct {
    /// Four columns of a row stand together, then the same columns of the next row.
    codes: [2][4][16]u8 align(16),
    sizes: [4]i32,
    /// For the last 16 columns of Q6_K, or what Q4_K takes off.
    others: [4]i32,
    scale: [4]f32,
    offset: [4]f32,
};

/// An input in groups of 32 values: `q` times the scale in `d`. `sums` holds eight times the sum
/// of each group of `q`.
pub const Input = struct {
    q: [*]const i8,
    d: [*]const f32,
    sums: [*]const i32,
};

const Kernel = anvil.native.HostKernel(*const fn ([*]const Group, [*]const i8, [*]const f32, [*]const i32, usize, *[4]f32) callconv(.c) void);

const Form = enum {
    /// A scale for each group.
    plain,
    /// Two whole sizes in each group, as Q6_K has.
    halves,
    /// A size and a part to take off.
    offset,
    /// A size for each group, and one scale for eight groups that comes last.
    nested,
};

fn formOf(kind: QuantType) ?Form {
    return switch (kind) {
        .q8_0 => .plain,
        .q6_k => .halves,
        .q4_k => .offset,
        .iq1_s, .iq2_xxs => .nested,
        else => null,
    };
}

/// Whether `unpack` takes rows of `cols` columns.
pub fn supports(kind: QuantType, cols: usize) bool {
    const form = formOf(kind) orelse return false;
    return cols != 0 and cols % @as(usize, if (form == .plain) 32 else 256) == 0;
}

pub const Kernels = struct {
    forms: std.EnumArray(Form, Kernel),

    /// Null when the host has no native kernels.
    pub fn init(gpa: std.mem.Allocator, cache: Cache) anvil.Error!?Kernels {
        if (!anvil.native.isAvailable()) return null;
        var self: Kernels = .{ .forms = .initUndefined() };
        var made: usize = 0;
        errdefer for (std.enums.values(Form)[0..made]) |form| self.forms.getPtr(form).deinit();
        for (std.enums.values(Form)) |form| {
            self.forms.set(form, try build(gpa, cache, form));
            made += 1;
        }
        return self;
    }

    pub fn deinit(self: *Kernels) void {
        for (&self.forms.values) |*kernel| kernel.deinit();
    }

    /// The products of the four rows in `groups` with one input.
    pub fn call(self: *const Kernels, kind: QuantType, groups: []const Group, x: Input, out: *[4]f32) void {
        const form = formOf(kind).?;
        const count = if (form == .nested) groups.len / 8 else groups.len;
        self.forms.getPtrConst(form).call(groups.ptr, x.q, x.d, x.sums, count, out);
    }
};

fn build(gpa: std.mem.Allocator, cache: Cache, form: Form) !Kernel {
    var f = ir.function.Function.init(gpa);
    defer f.deinit();
    var b = try B.init(&f);
    const rows = try b.arg(b.ptr);
    const q = try b.arg(b.ptr);
    const d = try b.arg(b.ptr);
    const sums = try b.arg(b.ptr);
    const count = try b.arg(b.size);
    const out = try b.arg(b.ptr);
    const zero = try b.splat(b.vi, try b.icon(b.int, 0));
    const none = try b.splat(b.vf, try b.num(0));
    var total = [1]V{none};
    const l = try b.begin(count, &total);
    const steps: usize = if (form == .nested) 8 else 1;
    const w = try b.index(rows, l.i, steps * @sizeOf(Group));
    const x = try b.index(q, l.i, steps * 32);
    const dx = try b.index(d, l.i, steps * 4);
    const sx = try b.index(sums, l.i, steps * 4);
    var inner = none;
    for (0..steps) |g| {
        const at = g * @sizeOf(Group);
        var acc: [2]V = @splat(zero);
        for (0..2) |h| {
            const values = try b.load(b.vs, x, 32 * g + 16 * h);
            const to = &acc[if (form == .halves) h else 0];
            for (0..4) |k| to.* = try f.appendDotLane(b.bb, to.*, try b.load(b.vs, w, at + 64 * h + 16 * k), values, @intCast(k));
        }
        const size = if (form == .plain) undefined else try b.load(b.vi, w, at + @offsetOf(Group, "sizes"));
        const other = if (form == .halves or form == .offset) try b.load(b.vi, w, at + @offsetOf(Group, "others")) else undefined;
        const whole = switch (form) {
            .plain => acc[0],
            .halves => try b.add(try b.mul(acc[0], size), try b.mul(acc[1], other)),
            .offset, .nested => try b.mul(acc[0], size),
        };
        const value = try b.cast(b.vf, whole);
        const factor = try b.broadcast(dx, 4 * g);
        if (form == .nested) {
            inner = try b.add(inner, try b.mul(value, factor));
            continue;
        }
        const scale = try b.load(b.vf, w, @offsetOf(Group, "scale"));
        total[0] = try b.add(total[0], try b.mul(try b.mul(scale, factor), value));
        if (form == .offset) {
            const sum = try b.splat(b.vi, try b.load(b.int, sx, 0));
            const less = try b.mul(try b.load(b.vf, w, @offsetOf(Group, "offset")), factor);
            total[0] = try b.bin(.sub, total[0], try b.mul(less, try b.cast(b.vf, try b.mul(other, sum))));
        }
    }
    if (form == .nested) total[0] = try b.add(total[0], try b.mul(inner, try b.load(b.vf, w, @offsetOf(Group, "scale"))));
    try b.end(l, 1, &total);
    try b.store(total[0], out, 0);
    b.ret(null);
    return b.compile(Kernel, cache);
}

/// Unpacks the four rows that follow each other in `src`.
pub fn unpack(kind: QuantType, dst: []Group, src: []const u8) void {
    const size = quant.layout(kind).block_bytes;
    const blocks = src.len / 4 / size;
    std.debug.assert(src.len == 4 * blocks * size and dst.len * 32 == blocks * quant.layout(kind).block_elems);
    const each = dst.len / blocks;
    for (0..blocks) |i| {
        var from: [4][]const u8 = undefined;
        for (&from, 0..) |*row, r| row.* = src[(r * blocks + i) * size ..][0..size];
        const to = dst[i * each ..][0..each];
        switch (kind) {
            .q8_0 => unpackQ8(&to[0], from),
            .q6_k => unpackQ6(to[0..8], from),
            .q4_k => unpackQ4(to[0..8], from),
            .iq1_s => unpackIQ1(to[0..8], from),
            .iq2_xxs => unpackIQ2(to[0..8], from),
            else => unreachable,
        }
    }
}

fn half(bytes: *const [2]u8) f32 {
    return @as(f16, @bitCast(std.mem.readInt(u16, bytes, .little)));
}

/// Puts four columns of each row side by side.
inline fn interleave(out: *[4][16]u8, rows: [4]Bytes) void {
    const W = @Vector(4, u32);
    const a: W = @bitCast(rows[0]);
    const b: W = @bitCast(rows[1]);
    const c: W = @bitCast(rows[2]);
    const d: W = @bitCast(rows[3]);
    const low: @Vector(4, i32) = .{ 0, ~@as(i32, 0), 1, ~@as(i32, 1) };
    const high: @Vector(4, i32) = .{ 2, ~@as(i32, 2), 3, ~@as(i32, 3) };
    const ab: [2]W = .{ @shuffle(u32, a, b, low), @shuffle(u32, a, b, high) };
    const cd: [2]W = .{ @shuffle(u32, c, d, low), @shuffle(u32, c, d, high) };
    inline for (0..2) |i| {
        out[2 * i] = @bitCast(@shuffle(u32, ab[i], cd[i], @Vector(4, i32){ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }));
        out[2 * i + 1] = @bitCast(@shuffle(u32, ab[i], cd[i], @Vector(4, i32){ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }));
    }
}

fn unpackQ8(to: *Group, from: [4][]const u8) void {
    inline for (0..2) |h| {
        var rows: [4]Bytes = undefined;
        for (&rows, from) |*row, bytes| row.* = bytes[2 + 16 * h ..][0..16].*;
        interleave(&to.codes[h], rows);
    }
    for (&to.scale, from) |*s, bytes| s.* = half(bytes[0..2]);
}

fn unpackQ6(to: *[8]Group, from: [4][]const u8) void {
    var scale: [4]f32 = undefined;
    for (&scale, from) |*s, bytes| s.* = half(bytes[208..210]);
    inline for (0..8) |g| {
        const part = g / 4;
        inline for (0..2) |h| {
            var rows: [4]Bytes = undefined;
            for (&rows, from) |*row, bytes| {
                const low: Bytes = bytes[part * 64 + g % 2 * 32 + 16 * h ..][0..16].*;
                const high: Bytes = bytes[128 + part * 32 + 16 * h ..][0..16].*;
                const nibble = if (g % 4 < 2) low & @as(Bytes, @splat(15)) else low >> @splat(4);
                const bits = high >> @splat(g % 4 * 2) & @as(Bytes, @splat(3));
                row.* = (nibble | bits << @splat(4)) -% @as(Bytes, @splat(32));
            }
            interleave(&to[g].codes[h], rows);
            const sizes = if (h == 0) &to[g].sizes else &to[g].others;
            for (sizes, from) |*s, bytes| s.* = @as(i8, @bitCast(bytes[192 + 2 * g + h]));
        }
        to[g].scale = scale;
    }
}

fn unpackQ4(to: *[8]Group, from: [4][]const u8) void {
    var scale: [4]f32 = undefined;
    var offset: [4]f32 = undefined;
    for (&scale, &offset, from) |*s, *o, bytes| {
        s.* = half(bytes[0..2]);
        // The sums of the input hold eight times their value.
        o.* = half(bytes[2..4]) / 8;
    }
    inline for (0..8) |g| {
        inline for (0..2) |h| {
            var rows: [4]Bytes = undefined;
            for (&rows, from) |*row, bytes| {
                const both: Bytes = bytes[16 + g / 2 * 32 + 16 * h ..][0..16].*;
                row.* = if (g % 2 == 0) both & @as(Bytes, @splat(15)) else both >> @splat(4);
            }
            interleave(&to[g].codes[h], rows);
        }
        for (&to[g].sizes, &to[g].others, from) |*s, *o, bytes| {
            const first = bytes[4 + g % 4];
            const second = bytes[8 + g % 4];
            s.* = if (g < 4) first & 63 else bytes[8 + g] & 15 | first >> 6 << 4;
            o.* = if (g < 4) second & 63 else bytes[8 + g] >> 4 | second >> 6 << 4;
        }
        to[g].scale = scale;
        to[g].offset = offset;
    }
}

fn unpackIQ1(to: *[8]Group, from: [4][]const u8) void {
    // The entries are stored for the whole block before a vector reads them, because a vector
    // load waits for stores that are still on their way.
    var entries: [4][8][4]u64 = undefined;
    for (&entries, from) |*row, bytes| for (row, 0..) |*group, g| {
        const high = std.mem.readInt(u16, bytes[34 + 2 * g ..][0..2], .little);
        for (group, bytes[2 + 4 * g ..][0..4], 0..) |*e, low, k| e.* = grids.iq1s_grid[low | @as(usize, high >> @intCast(3 * k) & 7) << 8];
    };
    for (to, 0..) |*group, g| {
        var ends: [4]Bytes = undefined;
        for (&ends, &group.sizes, &group.scale, from) |*end, *s, *scale, bytes| {
            const high = std.mem.readInt(u16, bytes[34 + 2 * g ..][0..2], .little);
            // The format adds an eighth to each weight, or takes it away when the top bit is set.
            end.* = @splat(if (high & 0x8000 != 0) 255 else 1);
            s.* = 8 * (2 * @as(i32, high >> 12 & 7) + 1);
            scale.* = half(bytes[0..2]) / 64;
        }
        for (&group.codes, 0..) |*codes, h| {
            var rows: [4]Bytes = undefined;
            for (&rows, &entries, ends) |*row, *e, end| row.* = (@as(Bytes, @bitCast(e[g][2 * h ..][0..2].*)) << @splat(3)) +% end;
            interleave(codes, rows);
        }
    }
}

/// Stores the entries first for the same reason.
fn unpackIQ2(to: *[8]Group, from: [4][]const u8) void {
    var entries: [4][8][4]u64 = undefined;
    for (&entries, from) |*row, bytes| for (row, 0..) |*group, g| {
        const high = std.mem.readInt(u32, bytes[6 + 8 * g ..][0..4], .little);
        for (group, bytes[2 + 8 * g ..][0..4], 0..) |*e, low, k| {
            const mask = sign_masks[high >> @intCast(7 * k) & 127];
            // Flipping the bits and adding one negates. No size is zero, so no byte carries over.
            e.* = (grids.iq2xxs_grid[low] ^ mask) + (mask & 0x0101010101010101);
        }
    };
    for (to, 0..) |*group, g| {
        for (&group.sizes, &group.scale, from) |*s, *scale, bytes| {
            s.* = 2 * @as(i32, bytes[9 + 8 * g] >> 4) + 1;
            scale.* = half(bytes[0..2]) / 8;
        }
        for (&group.codes, 0..) |*codes, h| {
            var rows: [4]Bytes = undefined;
            for (&rows, &entries) |*row, *e| row.* = @bitCast(e[g][2 * h ..][0..2].*);
            interleave(codes, rows);
        }
    }
}

/// All bits of a byte are set where the sign is negative.
const sign_masks: [128]u64 = build: {
    @setEvalBranchQuota(20_000);
    var out: [128]u64 = undefined;
    for (&out, 0..) |*mask, i| {
        var bytes: [8]u8 = undefined;
        for (&bytes, grids.kmask_iq2xs) |*b, bit| b.* = if (grids.ksigns_iq2xs[i] & bit != 0) 255 else 0;
        mask.* = @bitCast(bytes);
    }
    break :build out;
};

const testing = std.testing;
const columns = 512;

/// Random rows with scales of a usual size.
pub fn sample(random: std.Random, kind: QuantType, rows: []u8) void {
    random.bytes(rows);
    const size = quant.layout(kind).block_bytes;
    const at: []const usize = switch (kind) {
        .q6_k => &.{208},
        .q4_k, .q5_k => &.{ 0, 2 },
        else => &.{0},
    };
    for (0..rows.len / size) |i| for (at) |offset| {
        rows[i * size + offset ..][0..2].* = @bitCast(@as(f16, @floatCast(random.float(f32) * 0.01 + 0.001)));
    };
}

test "four unpacked rows give the products of the decoded weights and of the packed kernels" {
    const gpa = testing.allocator;
    var kernels = try Kernels.init(gpa, null) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var host = try @import("host_dot.zig").Kernels.init(gpa) orelse return error.SkipZigTest;
    defer host.deinit();
    var prng = std.Random.DefaultPrng.init(907);
    const random = prng.random();
    var x: [columns]f32 = undefined;
    var input: gemv.QuantX = .{};
    var bytes: [4 * columns / 32 * 34]u8 = undefined;
    for ([_]QuantType{ .q8_0, .q6_k, .q4_k, .iq1_s, .iq2_xxs }) |kind| for (0..20) |_| {
        for (&x) |*v| v.* = random.floatNorm(f32);
        input.fill(&.{}, &x);
        input.fillOffsets();
        const size: usize = @intCast(try quant.rowBytes(kind, columns));
        const rows = bytes[0 .. 4 * size];
        sample(random, kind, rows);
        var groups: [columns / 32]Group = undefined;
        unpack(kind, &groups, rows);
        var got: [4]f32 = undefined;
        kernels.call(kind, &groups, .{ .q = &input.q, .d = &input.d, .sums = &input.offsets }, &got);
        for (got, 0..) |v, r| {
            const row = rows[r * size ..][0..size];
            var weights: [columns]f32 = undefined;
            try quant.dequantize(kind, row, &weights);
            var want: f64 = 0;
            var peak: f64 = 0;
            for (weights, input.q[0..columns], 0..) |w, c, i| {
                const term = @as(f64, w) * @as(f64, @floatFromInt(c)) * input.d[i / 32];
                want += term;
                peak += @abs(term);
            }
            try testing.expectApproxEqAbs(want, v, 1e-6 * peak);
            const one: f32 = switch (kind) {
                .q8_0 => host.q8.call(row.ptr, &input.q, &input.d, columns / 32),
                .q6_k => host.q6_int.call(row.ptr, &input.q, &input.d, columns / 256),
                else => continue,
            };
            try testing.expectEqual(one, v);
        }
    };
}
