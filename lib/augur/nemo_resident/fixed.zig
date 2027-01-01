//! Routed experts that stay on the device. The device finds them in the route of a token by
//! itself, and the host skips them.
const std = @import("std");
const a = @import("anvil");
const ir = @import("vulcan-ir");
const g = @import("gdp_ir.zig");
const mx = @import("../mxfp4_int.zig");
const Pick = @import("../expert_list.zig").Pick;
const View = @import("augur-weights").Mxfp4.ExpertView;
const F = ir.function.Function;
const V = ir.function.Value;
const B = g.B;
const X = g.X;

pub const layers = 28;
pub const ids = 512;
const top = 10;
const jobs = g.width * top;
pub const expert_bytes = g.Long.expert_bytes;
const matrix_words = g.Long.matrix_words;
const matrix_blocks = 4096 * 768 / 32;

/// The weight buffer starts with the block scales and the place of every expert plus one.
const table = 256;
const head_words = table + layers * ids;

/// A packed vector holds the even values of each block, then the odd ones, then the scales.
fn packedWords(comptime blocks: comptime_int) comptime_int {
    return blocks * 9;
}
const hidden = g.width * packedWords(24);
const activated = hidden + jobs * 4096;
const output = activated + jobs * packedWords(128);
const scratch_words = output + jobs * 768;

/// Device memory for `n` experts.
pub fn need(n: usize) usize {
    return if (n == 0) 0 else 4 * (head_words + scratch_words) + n * expert_bytes;
}

pub const Op = enum { quant, up, activate, down, gather };

pub const Fixed = struct {
    session: a.Session,
    weights: a.Buffer(u8),
    scratch: a.Buffer(f32),
    kernels: [std.enums.values(Op).len]a.Kernel,
    held: [layers][ids]bool,
    places: [layers][ids]u32,
    count: usize,

    /// Room for `most` experts, or fewer when the device has no room for them and `spare` more
    /// bytes. Null when none fits. `put` fills it, and `publish` ends that.
    pub fn init(alloc: std.mem.Allocator, session: a.Session, most: usize, spare: usize) !?Fixed {
        if (most == 0) return null;
        var cushion = session.createBuffer(u8, @max(spare, 4), .device_local) catch |err| return none(err);
        defer cushion.deinit(session) catch {};
        var scratch = session.createBuffer(f32, scratch_words, .device_local) catch |err| return none(err);
        errdefer scratch.deinit(session) catch {};
        var n = most;
        var weights = while (n > 0) : (n -= @max(1, n / 32)) {
            break session.createBuffer(u8, 4 * head_words + n * expert_bytes, .device_local) catch |err| {
                _ = try none(err);
                continue;
            };
        } else {
            try scratch.deinit(session);
            return null;
        };
        errdefer weights.deinit(session) catch {};

        var self = Fixed{ .session = session, .weights = weights, .scratch = scratch, .kernels = undefined, .held = @splat(@splat(false)), .places = @splat(@splat(0)), .count = n };
        var made: usize = 0;
        errdefer for (self.kernels[0..made]) |*k| k.deinit(session) catch {};
        inline for (std.enums.values(Op)) |op| {
            var f = F.init(alloc);
            defer f.deinit();
            try build(&f, op);
            self.kernels[made] = try session.compile(&f);
            made += 1;
        }
        return self;
    }

    /// Copies an expert to place `i`. `bytes` is a work area of `expert_bytes`.
    pub fn put(self: *Fixed, i: usize, pick: Pick, up: View, down: View, bytes: []u8) !void {
        if (i >= self.count or pick.layer >= layers or pick.id >= ids or self.held[pick.layer][pick.id]) return error.Shape;
        var at: usize = 0;
        for ([_][]const u8{ up.w.data, up.scale.data, down.w.data, down.scale.data }) |part| {
            if (at + part.len > bytes.len) return error.Shape;
            @memcpy(bytes[at..][0..part.len], part);
            at += part.len;
        }
        if (at != expert_bytes) return error.Shape;
        try self.weights.upload(self.session, 4 * head_words + i * expert_bytes, bytes[0..at]);
        self.places[pick.layer][pick.id] = @intCast(i + 1);
        self.held[pick.layer][pick.id] = true;
    }

    pub fn publish(self: *Fixed) !void {
        try self.weights.upload(self.session, 0, std.mem.asBytes(&mx.scales));
        try self.weights.upload(self.session, 4 * table, std.mem.asBytes(&self.places));
    }

    fn none(err: anyerror) !?Fixed {
        return switch (err) {
            error.DeviceFailure, error.OutOfMemory => null,
            else => err,
        };
    }

    pub fn deinit(self: *Fixed) void {
        for (&self.kernels) |*k| k.deinit(self.session) catch unreachable;
        self.weights.deinit(self.session) catch unreachable;
        self.scratch.deinit(self.session) catch unreachable;
    }

    pub fn deviceBytes(self: *const Fixed) usize {
        return need(self.count);
    }
};

/// Warps per row of the grid of `op`, and rows per token.
pub fn grid(op: Op) [2]usize {
    return switch (op) {
        .quant, .gather => .{ 24, 1 },
        .up => .{ 4096, top },
        .activate => .{ 128, top },
        .down => .{ 768, top },
    };
}

/// The place plus one of expert `k` in the route of `token`, or zero.
fn place(s: *B, token: V, k: V) !V {
    const id = try s.get(s.work, try s.add(try s.times(token, 788), k), X.packet + 768);
    const index = try s.imm(.bit_and, try g.bits(s, try s.add(id, try s.c(12582912)), s.u), ids - 1);
    return g.bits(s, try s.get(s.m, try s.add(try s.times(s.base[0], ids), index), table), s.u);
}

fn returnUnless(s: *B, cond: V) !void {
    const body = try s.f.appendBlock();
    const end = try s.f.appendBlock();
    try s.f.appendIf(s.b, cond, .{ .target = body, .args = &.{} }, .{ .target = end, .args = &.{} });
    s.f.setTerminator(end, .{ .ret = ir.function.Ret.none() });
    s.b = body;
}

pub fn build(f: *F, comptime op: Op) std.mem.Allocator.Error!void {
    var s = try B.initSize(f, 32);
    switch (op) {
        .quant => {
            const i = try s.add(try s.times(s.y, 788), s.tid);
            try pack(&s, try s.get(s.work, i, X.packet), 24, try s.times(s.y, packedWords(24)), 0);
        },
        .gather => {
            const first = try s.times(s.y, top);
            const at = try s.add(try s.times(first, 768), s.tid);
            const sum = try s.index(768);
            var v = try s.get(s.work, sum, X.sum);
            inline for (0..top) |k| {
                const have = try s.cmp(.ne, try place(&s, s.y, try s.num(k)), try s.num(0));
                const weight = try s.get(s.work, try s.times(s.y, 788), X.packet + 768 + top + k);
                const part = try s.mul(weight, try s.get(s.state, at, output + k * 768));
                v = try s.add(v, try s.sel(have, part, try s.c(0)));
            }
            try s.put(s.work, sum, X.sum, v);
        },
        else => {
            // The math helper has to be a parameter of the first block.
            if (op == .activate) _ = try s.trans(1, try s.c(0));
            const token = try s.imm(.shr, try s.times(s.y, 6554), 16);
            const slot = try place(&s, token, try s.sub(s.y, try s.times(token, top)));
            try returnUnless(&s, try s.cmp(.ne, slot, try s.num(0)));
            if (op == .activate) {
                const x = try s.get(s.state, try s.index(4096), hidden);
                const y = try g.maxv(&s, try s.c(0), try s.mul(try s.c(16), try s.tanh(try s.mul(x, try s.c(1.0 / 16.0)))));
                try pack(&s, try s.mul(y, y), 128, try s.times(s.y, packedWords(128)), activated);
            } else try product(&s, op == .down, token, try s.sub(slot, try s.num(1)));
        },
    }
    f.setTerminator(s.b, .{ .ret = ir.function.Ret.none() });
}

/// Rounds one block per warp to signed bytes, and writes it as part of a packed vector.
fn pack(s: *B, x: V, comptime blocks: usize, base: V, offset: i64) !void {
    const lane = try s.lane();
    const block = try s.warp();
    const z = try s.c(0);
    var peak = try g.maxv(s, x, try s.neg(x));
    for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| peak = try g.maxv(s, peak, try g.sh(s, peak, mask));
    const scale = try s.mul(peak, try s.c(1.0 / 127.0));
    const q = try s.op(.div, x, try s.sel(try s.cmp(.gt, peak, z), scale, try s.c(1)));
    const raw = try g.bits(s, try s.add(q, try s.c(12582912)), s.u);
    var v = try s.op(.shl, try s.imm(.bit_and, raw, 255), try s.times(try s.imm(.bit_and, try s.imm(.shr, lane, 1), 3), 8));
    for ([_]i64{ 2, 4 }) |mask| v = try s.op(.bit_or, v, try g.bits(s, try g.sh(s, try g.bits(s, v, s.fp), mask), s.u));
    const odd = try s.times(try s.imm(.bit_and, lane, 1), 4 * blocks);
    const word = try s.add(try s.times(block, 4), try s.imm(.shr, lane, 3));
    try returnUnless(s, try s.cmp(.eq, try s.imm(.bit_and, lane, 6), try s.num(0)));
    try s.put(s.state, try s.add(base, try s.add(odd, word)), offset, v);
    try s.leader();
    try s.put(s.state, try s.add(base, block), offset + 8 * blocks, scale);
}

/// One row per warp. Each lane multiplies the eight weights of one word, straight from MXFP4.
fn product(s: *B, comptime down: bool, token: V, slot: V) !void {
    const f = s.f;
    const blocks = if (down) 128 else 24;
    const int = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const row = try s.warp();
    // Two halves, because the offset of a late expert does not fit in 32 bits.
    const half = try s.times(slot, expert_bytes / 2);
    const w = try s.add(try s.add(s.m, half), half);
    const matrix = head_words + if (down) matrix_words else 0;
    const x = if (down) try s.times(s.y, packedWords(blocks)) else try s.times(token, packedWords(blocks));
    const input = if (down) activated else 0;

    const loop = try g.Fold.begin(s, try s.num(4 * blocks), &.{try s.c(0)});
    const j = try s.add(loop.cursor, try s.lane());
    const block = try s.imm(.shr, j, 2);
    const word = try g.bits(s, try s.get(w, try s.add(try s.times(row, 4 * blocks), j), matrix), s.u);
    const at = try s.add(try s.times(row, blocks), block);
    const exps = try g.bits(s, try s.get(w, try s.imm(.shr, at, 2), matrix + 4 * matrix_blocks), s.u);
    const code = try s.imm(.bit_and, try s.op(.shr, exps, try s.times(try s.imm(.bit_and, at, 3), 8)), 255);
    var dot = try f.appendInst(s.b, int, .{ .iconst = 0 });
    for ([_]V{ word, try s.imm(.shr, word, 4) }, [_]i64{ 0, 4 * blocks }) |nibbles, part| {
        const weights = try g.bits(s, try g.unpackHot(s, nibbles), int);
        const values = try g.bits(s, try s.get(s.state, try s.add(x, j), input + part), int);
        dot = try f.appendCall(s.b, int, "vulcan.gpu.dp4a.s32", &.{ weights, values, dot });
    }
    const scale = try s.mul(try s.get(s.m, code, 0), try s.get(s.state, try s.add(x, block), input + 8 * blocks));
    try loop.end(s, &.{try s.add(loop.acc[0], try s.mul(scale, try g.asFloat(s, dot)))});
    const sum = try s.reduce(loop.acc[0]);
    try s.leader();
    const rows = if (down) 768 else 4096;
    try s.put(s.state, try s.add(try s.times(s.y, rows), row), if (down) output else hidden, sum);
}

test "Nemo fixed experts compile every program" {
    const alloc = std.testing.allocator;
    inline for (std.enums.values(Op)) |op| {
        var f = F.init(alloc);
        defer f.deinit();
        try build(&f, op);
        var kernel = try a.nvidia.compileOffline(alloc, &f);
        defer kernel.deinit(alloc);
        try std.testing.expect(kernel.code.len > 0);
    }
}

test "Nemo fixed experts take no memory without a list" {
    try std.testing.expectEqual(0, need(0));
    try std.testing.expectEqual(expert_bytes, need(9) - need(8));
    try std.testing.expectEqual(4096 * 768 + 2 * 4096 * 768 / 32, expert_bytes);
}
