const std = @import("std");
const ir = @import("vulcan-ir");
const gpu = @import("vulcan-gpu");
const dot = @import("../gpu_dot.zig");
const F = ir.function.Function;
const V = ir.function.Value;
const T = ir.types.Type;
const E = std.mem.Allocator.Error;
pub const dim = 3072;
pub const channels = 16896;
pub const proj = 18528;
pub const values = 1536;
pub const matrix = 196608;
pub const history = channels * 3;
pub const version = matrix + history;
pub const meta = dim + channels * 4 + 24 * 2 + values + 9;
pub const weight_bytes = (proj + values) * dim * 2;
pub const Stage = enum { read, norm, input, conv, recur, gate, output, write };
pub const stages = std.enums.values(Stage);
/// Most positions in one pass.
pub const width = 48;
/// Positions that one run of the longest kernels handles.
pub const unroll = 8;
/// A longer window repeats the longest kernels, which commit only the bank after its last position.
/// The third base holds the number of positions of a run and the fourth its first position.
pub const window_banks = 2;
pub const Layout = struct {
    pub const resid = 0;
    pub const mixed = width * dim * 3;
    pub const sums = mixed + width * dim;
    pub const x = sums + width * 96;
    pub const projections = x + width * dim;
    pub const activated = projections + width * proj;
    pub const core = activated + width * channels;
    pub const normed = core + width * values;
    pub const update = normed + width * values;
    pub const result = update + width * dim;
    pub const size = result + width * dim * 3;
};
const L = Layout;
pub const B = struct {
    f: *F,
    b: ir.function.Block,
    u: T,
    fp: T,
    tid: V,
    y: V,
    work: V,
    m: V,
    state: V,
    base: [4]V,
    math: ?V = null,
    pub fn init(f: *F) E!B {
        return initSize(f, 32);
    }
    pub fn initSize(f: *F, threads: u32) E!B {
        const b = try f.appendBlock();
        const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
        const fp = try f.types.intern(.{ .float = .f32 });
        const ptr = try f.types.ptrGlobal();
        const work = try f.appendBlockParam(b, ptr);
        const m = try f.appendBlockParam(b, ptr);
        const state = try f.appendBlockParam(b, ptr);
        const off = try f.appendBlockParam(b, u);
        var base: [4]V = undefined;
        for (&base) |*v| v.* = try f.appendBlockParam(b, u);
        const tid = try f.appendBlockParam(b, u);
        const y = try f.appendBlockParam(b, u);
        try gpu.attrs.setBuiltin(f, tid, .global_id_x);
        try gpu.attrs.setBuiltin(f, y, .global_id_y);
        try gpu.attrs.setLocalSize(f, .{ threads, 1, 1 });
        const mp = try f.appendInst(b, ptr, .{ .arith = .{ .op = .add, .lhs = m, .rhs = off } });
        return .{ .f = f, .b = b, .u = u, .fp = fp, .work = work, .m = mp, .state = state, .base = base, .tid = tid, .y = y };
    }
    pub fn op(s: *B, tag: ir.function.BinOp, a: V, b: V) E!V {
        if (tag == .div) return s.mul(a, try s.f.appendCall(s.b, s.fp, "vulcan.gpu.rcp_approx.f32", &.{b}));
        return s.f.appendInst(s.b, s.f.valueType(a), .{ .arith = .{ .op = tag, .lhs = a, .rhs = b } });
    }
    pub fn imm(s: *B, tag: ir.function.BinOp, a: V, i: i64) E!V {
        return s.f.appendArithImm(s.b, s.f.valueType(a), tag, a, i);
    }
    pub fn add(s: *B, a: V, b: V) E!V {
        return s.op(.add, a, b);
    }
    pub fn sub(s: *B, a: V, b: V) E!V {
        return s.op(.sub, a, b);
    }
    pub fn mul(s: *B, a: V, b: V) E!V {
        return s.op(.mul, a, b);
    }
    pub fn plus(s: *B, a: V, i: i64) E!V {
        return if (i == 0) a else s.imm(.add, a, i);
    }
    pub fn times(s: *B, a: V, i: i64) E!V {
        return s.imm(.mul, a, i);
    }
    pub fn c(s: *B, x: f64) E!V {
        return s.f.appendInst(s.b, s.fp, .{ .fconst = x });
    }
    pub fn num(s: *B, x: i64) E!V {
        return s.f.appendInst(s.b, s.u, .{ .iconst = x });
    }
    pub fn addr(s: *B, p: V, i: V, o: i64) E!V {
        const ptr = try s.add(p, try s.times(try s.plus(i, o), 4));
        try s.f.addAttr(.{ .value = ptr }, .{ .@"align" = 4 });
        return ptr;
    }
    /// The address `base[3]` rows after `p`.
    pub fn rows(s: *B, p: V, stride: i64) E!V {
        return s.add(p, try s.times(s.base[3], 4 * stride));
    }
    /// The address of word `i` of the state buffer. The buffer can be larger than 4 GiB, so a
    /// 32 bit byte offset does not reach all of it.
    pub fn stateAt(s: *B, i: V) E!V {
        var p = s.state;
        for (0..4) |_| p = try s.add(p, i);
        try s.f.addAttr(.{ .value = p }, .{ .@"align" = 4 });
        return p;
    }
    pub fn get(s: *B, p: V, i: V, o: i64) E!V {
        return s.f.appendInst(s.b, s.fp, .{ .load = .{ .ptr = try s.addr(p, i, o) } });
    }
    pub fn put(s: *B, p: V, i: V, o: i64, v: V) E!void {
        try s.f.appendStore(s.b, v, try s.addr(p, i, o));
    }
    pub fn cmp(s: *B, tag: ir.function.CmpOp, a: V, b: V) E!V {
        return s.f.appendInst(s.b, try s.f.types.intern(.bool), .{ .icmp = .{ .op = tag, .lhs = a, .rhs = b } });
    }
    pub fn sel(s: *B, p: V, a: V, b: V) E!V {
        return s.f.appendInst(s.b, s.f.valueType(a), .{ .select = .{ .cond = p, .then = a, .@"else" = b } });
    }
    pub fn trans(s: *B, k: i64, a: V) E!V {
        if (s.math == null) {
            const m = try s.f.appendBlockParam(s.b, try s.f.types.ptrGlobal());
            try s.f.addAttr(.{ .value = m }, .{ .custom = .{ .namespace = "vulcan.gpu", .key = "math_fn", .value = .flag } });
            s.math = m;
        }
        const i = try s.f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        const code = try s.f.appendInst(s.b, i, .{ .iconst = k });
        return s.f.appendCallIndirect(s.b, s.fp, s.math.?, &.{ code, a, try s.c(0) });
    }
    pub fn neg(s: *B, x: V) E!V {
        return s.sub(try s.c(0), x);
    }
    pub fn sigmoid(s: *B, x: V) E!V {
        return s.op(.div, try s.c(1), try s.add(try s.c(1), try s.trans(1, try s.neg(x))));
    }
    pub fn silu(s: *B, x: V) E!V {
        return s.mul(x, try s.sigmoid(x));
    }
    pub fn expm1(s: *B, x: V) E!V {
        var t = try s.c(1.0 / 120.0);
        for ([_]f64{ 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0 }) |k| t = try s.add(try s.c(k), try s.mul(x, t));
        return s.sel(try s.cmp(.lt, try s.mul(x, x), try s.c(0.015625)), try s.mul(x, t), try s.sub(try s.trans(1, x), try s.c(1)));
    }
    pub fn tanh(s: *B, x: V) E!V {
        const negx = try s.cmp(.lt, x, try s.c(0));
        const a = try s.sel(negx, x, try s.neg(x));
        const e = try s.expm1(try s.add(a, a));
        const t = try s.op(.div, e, try s.add(e, try s.c(2)));
        return s.sel(negx, t, try s.neg(t));
    }
    pub fn decay(s: *B, x: V, a: V) E!V {
        const z = try s.c(0);
        const positive = try s.cmp(.gt, x, z);
        const e = try s.trans(1, try s.sel(positive, try s.neg(x), x));
        const log = try s.trans(2, try s.add(try s.c(1), e));
        const soft = try s.add(try s.sel(positive, x, z), try s.sel(try s.cmp(.lt, e, try s.c(0.0001)), e, log));
        return s.trans(1, try s.neg(try s.mul(try s.trans(1, a), soft)));
    }
    pub fn reduce(s: *B, x: V) E!V {
        var t = x;
        for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| t = try s.add(t, try s.f.appendCall(s.b, s.fp, "vulcan.gpu.shuffle_xor.f32", &.{ t, try s.num(mask) }));
        return t;
    }
    pub fn inv(s: *B, x: V, scale: f64, eps: f64) E!V {
        const v = try s.add(try s.mul(x, try s.c(scale)), try s.c(eps));
        return s.op(.div, try s.c(1), try s.f.appendInst(s.b, s.fp, .{ .unary = .{ .op = .sqrt, .value = v } }));
    }
    pub fn lane(s: *B) E!V {
        return s.imm(.bit_and, s.tid, 31);
    }
    pub fn warp(s: *B) E!V {
        return s.imm(.shr, s.tid, 5);
    }
    pub fn index(s: *B, stride: i64) E!V {
        return s.add(s.tid, try s.times(s.y, stride));
    }
    pub fn leader(s: *B) E!void {
        const write = try s.f.appendBlock();
        const end = try s.f.appendBlock();
        const first = try s.cmp(.eq, try s.lane(), try s.num(0));
        try s.f.appendIf(s.b, first, .{ .target = write, .args = &.{} }, .{ .target = end, .args = &.{} });
        s.f.setTerminator(end, .{ .ret = ir.function.Ret.none() });
        s.b = write;
    }
};
pub const lanes = 16;
pub const record_words = 66;
pub const records = X.partial;

pub fn build(f: *F, comptime stage: Stage, comptime n: usize) E!void {
    return mixer(f, stage, n, false);
}

pub fn mixer(f: *F, comptime stage: Stage, comptime n: usize, comptime independent: bool) E!void {
    @setEvalBranchQuota(50000);
    if (stage == .input or stage == .output) return dot.buildBf16Many(f, 4, n);
    var s = try B.init(f);
    const w = s.work;
    if (independent) {
        const ix = try s.add(try s.times(s.y, record_words), s.base[0]);
        s.base[0] = try bits(&s, try s.get(w, ix, records), s.u);
        s.base[1] = try bits(&s, try s.get(w, ix, records + 1), s.u);
        s.base[3] = s.y;
    }
    const gates = dim + 4 * channels + 48 + values;
    switch (stage) {
        .read => {
            const r = try s.index(3 * dim);
            var x = try s.c(0);
            for (0..3) |j| x = try s.add(x, try s.mul(try s.get(w, r, @intCast(j * dim)), try s.sigmoid(try s.get(s.m, try s.num(gates), @intCast(j)))));
            try s.put(w, try s.index(dim), L.mixed, x);
            const sum = try s.reduce(try s.mul(x, x));
            const i = try s.add(try s.warp(), try s.times(s.y, 96));
            try s.leader();
            try s.put(w, i, L.sums, sum);
        },
        .norm => {
            const i = try s.index(dim);
            const j = try s.add(try s.times(s.y, 96), try s.lane());
            var sum = try s.get(w, j, L.sums);
            for (1..3) |k| sum = try s.add(sum, try s.get(w, j, @intCast(L.sums + 32 * k)));
            const inv = try s.inv(try s.reduce(sum), 1.0 / 3072.0, 1e-5);
            try s.put(w, i, L.x, try s.mul(try s.mul(try s.get(w, i, L.mixed), inv), try s.get(s.m, s.tid, 0)));
        },
        .conv => {
            const block = try s.times(try s.warp(), 128);
            const first = try s.add(block, try s.lane());
            const from = if (independent or n > window_banks) try s.rows(w, proj) else w;
            const to = if (independent or n > window_banks) try s.rows(w, channels) else w;
            var raw: [4]V = undefined;
            var hist: [4][3]V = undefined;
            const old_bank = try s.stateAt(s.base[0]);
            for (0..4) |j| {
                const i = try s.plus(first, @intCast(32 * j));
                for (0..3) |k| hist[j][k] = try s.get(old_bank, i, @intCast(matrix + channels * k));
            }
            for (0..n) |t| {
                const new_bank: ?V = if (n <= window_banks or t == n - 1) try s.stateAt(s.base[if (n > window_banks) 1 else t + 1]) else null;
                var sum = try s.c(0);
                for (0..4) |j| {
                    const i = try s.plus(first, @intCast(32 * j));
                    const input = try s.get(from, i, @intCast(L.projections + t * proj));
                    var val = try s.c(0);
                    for (0..4) |k| {
                        const tap = try s.get(s.m, try s.times(i, 4), @intCast(dim + k));
                        val = try s.add(val, try s.mul(tap, if (k < 3) hist[j][k] else input));
                    }
                    const next = [3]V{ hist[j][1], hist[j][2], input };
                    if (n > window_banks) {
                        const live = try s.cmp(.lt, try s.num(@intCast(t)), s.base[2]);
                        for (&hist[j], next) |*old, new| old.* = try s.sel(live, new, old.*);
                    } else hist[j] = next;
                    if (new_bank) |bank| {
                        for (0..3) |k| try s.put(bank, i, @intCast(matrix + channels * k), hist[j][k]);
                    }
                    raw[j] = try s.silu(val);
                    sum = try s.add(sum, try s.mul(raw[j], raw[j]));
                }
                const inv = try s.inv(try s.reduce(sum), 1, 1e-6);
                const scale = try s.sel(try s.cmp(.lt, block, try s.num(dim)), try s.mul(inv, try s.c(1.0 / @sqrt(128.0))), try s.sel(try s.cmp(.lt, block, try s.num(4 * dim)), inv, try s.c(1)));
                for (0..4) |j| try s.put(to, first, @intCast(L.activated + t * channels + 32 * j), try s.mul(raw[j], scale));
            }
        },
        .recur => {
            const row = try s.warp();
            const h = try s.imm(.shr, row, 6);
            const r = try s.imm(.bit_and, row, 63);
            const lane = try s.lane();
            const at = try s.add(try s.times(row, 128), lane);
            const q = try s.add(try s.times(h, 128), lane);
            const key = try s.add(try s.times(h, 384), lane);
            const v = try s.add(try s.times(h, 192), r);
            const from = if (independent or n > window_banks) try s.rows(w, proj) else w;
            const active = if (independent or n > window_banks) try s.rows(w, channels) else w;
            const to = if (independent or n > window_banks) try s.rows(w, values) else w;
            var a: [4]V = undefined;
            var results: [n]V = undefined;
            const old_bank = try s.stateAt(s.base[0]);
            for (0..4) |j| a[j] = try s.get(old_bank, at, @intCast(32 * j));
            for (0..n) |t| {
                const offset = L.projections + t * proj;
                const x = try s.add(try s.get(from, h, @intCast(offset + channels + values)), try s.get(s.m, h, dim + channels * 4 + 24));
                const decay = try s.decay(x, try s.get(s.m, h, dim + channels * 4));
                const before = a;
                for (&a) |*e| e.* = try s.mul(e.*, decay);
                for (0..3) |u| {
                    const beta = try s.sigmoid(try s.get(from, try s.times(h, 3), @intCast(offset + channels + values + 24 + u)));
                    const value = try s.get(active, v, @intCast(L.activated + t * channels + 4 * dim + 64 * u));
                    var ks: [4]V = undefined;
                    var sum = try s.c(0);
                    for (0..4) |j| {
                        ks[j] = try s.get(active, key, @intCast(L.activated + t * channels + dim + 128 * u + 32 * j));
                        sum = try s.add(sum, try s.mul(ks[j], a[j]));
                    }
                    const delta = try s.mul(beta, try s.sub(value, try s.reduce(sum)));
                    for (0..4) |j| a[j] = try s.add(a[j], try s.mul(delta, ks[j]));
                }
                if (n > window_banks) {
                    const live = try s.cmp(.lt, try s.num(@intCast(t)), s.base[2]);
                    for (&a, before) |*new, old| new.* = try s.sel(live, new.*, old);
                }
                const new_bank: ?V = if (n <= window_banks or t == n - 1) try s.stateAt(s.base[if (n > window_banks) 1 else t + 1]) else null;
                var sum = try s.c(0);
                for (0..4) |j| {
                    if (new_bank) |bank| try s.put(bank, at, @intCast(32 * j), a[j]);
                    sum = try s.add(sum, try s.mul(a[j], try s.get(active, q, @intCast(L.activated + t * channels + 32 * j))));
                }
                results[t] = try s.mul(try s.reduce(sum), try s.silu(try s.get(from, row, @intCast(offset + channels))));
            }
            try s.leader();
            for (results, 0..) |val, t| try s.put(to, row, @intCast(L.core + t * values), val);
        },
        .gate => {
            const i = try s.add(try s.times(try s.warp(), 64), try s.lane());
            const a = try s.add(i, try s.times(s.y, values));
            const x = try s.get(w, a, L.core);
            const y = try s.get(w, a, L.core + 32);
            const inv = try s.inv(try s.reduce(try s.add(try s.mul(x, x), try s.mul(y, y))), 1.0 / 64.0, 1e-5);
            for ([_]V{ x, y }, 0..) |val, j| try s.put(w, a, @intCast(L.normed + j * 32), try s.mul(try s.mul(val, inv), try s.get(s.m, i, @intCast(dim + 4 * channels + 48 + j * 32))));
        },
        .write => {
            const i = try s.index(3 * dim);
            const x = try s.get(w, try s.index(dim), L.update);
            for (0..3) |j| {
                const keep = try s.sub(try s.c(1), try s.mul(try s.c(0.1), try s.sigmoid(try s.neg(try s.get(s.m, try s.num(gates + 6), @intCast(j))))));
                const gain = try s.mul(try s.c(2), try s.sigmoid(try s.get(s.m, try s.num(gates + 3), @intCast(j))));
                try s.put(w, i, @intCast(L.result + j * dim), try s.add(try s.mul(keep, try s.get(w, i, @intCast(j * dim))), try s.mul(gain, x)));
            }
        },
        else => unreachable,
    }
    f.setTerminator(s.b, .{ .ret = ir.function.Ret.none() });
}

// Common IR for device-resident GDP and the shortcut MoE.
pub const X = struct {
    pub const q = L.size;
    pub const logits = q + width * 384 * 9;
    pub const candidates = logits + width * 512;
    pub const packet = candidates + width * 20;
    pub const sum = packet + width * 788;
    pub const hidden = sum + width * 768;
    pub const shared = hidden + width * 12288;
    pub const head = shared + width * dim;
    pub const partial = head + width * 262144;
    pub const ids = partial + 3 * 2048;
    pub const size = ids + 3;
    pub const bias = 0;
    pub const shortcut = 512;
    pub const ffn = shortcut + dim + 3;
    pub const routed = ffn + dim + 9;
    pub const count = routed + 768;
};
pub const Extra = enum { quant_tile, quant, shortcut, post, ffnorm, rank, order, activation, latent, combine, dense_act, dense_write, maxima, winner, query_norm, cache, index_score, pick, attention_scores, softmax, values_sum, advance, single_norm };
pub fn sh(s: *B, x: V, mask: i64) E!V {
    return s.f.appendCall(s.b, s.fp, "vulcan.gpu.shuffle_xor.f32", &.{ x, try s.num(mask) });
}
pub fn bits(s: *B, x: V, ty: T) E!V {
    return s.f.appendInst(s.b, ty, .{ .unary = .{ .op = .reinterpret, .value = x } });
}
pub fn asFloat(s: *B, x: V) E!V {
    return s.f.appendInst(s.b, s.fp, .{ .convert = .{ .value = x } });
}
pub fn maxv(s: *B, x: V, y: V) E!V {
    return s.sel(try s.cmp(.gt, x, y), x, y);
}
pub const pick_threads = 512;
const PickKeys = [S.window / pick_threads]V;

// Find the largest threshold with at least 2048 keys at or above it.
fn cutoff(s: *B, tile: V, keys: PickKeys, first: i64) E!V {
    const f = s.f;
    const head = try f.appendBlock();
    const body = try f.appendBlock();
    const done = try f.appendBlock();
    const zero = try s.num(0);
    try f.setJump(s.b, head, &.{ try s.num(first), zero });
    s.b = head;
    const bit = try f.appendBlockParam(head, s.u);
    const prefix = try f.appendBlockParam(head, s.u);
    try f.appendIf(head, try s.cmp(.gt, bit, zero), .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
    s.b = body;
    const trial = try s.op(.bit_or, prefix, bit);
    const z = try s.c(0);
    const one = try s.c(1);
    var count = z;
    for (keys) |key| count = try s.add(count, try s.sel(try s.cmp(.lt, key, trial), z, one));

    // Each lane stores its warp total. Read one copy per warp per half warp.
    const warps = pick_threads / 32;
    const lane = try s.lane();
    const source = try s.add(try s.times(try s.imm(.bit_and, lane, warps - 1), 32), lane);
    try s.put(tile, s.tid, 0, try s.reduce(count));
    try f.appendBarrier(body, .workgroup);
    const total = try s.reduce(try s.get(tile, source, 0));
    try f.appendBarrier(body, .workgroup);
    const next = try s.sel(try s.cmp(.lt, total, try s.c(2048 * (32 / warps))), prefix, trial);
    try f.setJump(body, head, &.{ try s.imm(.shr, bit, 1), next });
    s.b = done;
    return prefix;
}

fn scoreKey(s: *B, i: V) E!V {
    const zero = try s.num(0);
    const sign = try s.num(0x80000000);
    const raw = try bits(s, try s.get(s.work, i, S.scores), s.u);
    const mag = try s.imm(.bit_and, raw, 0x7fffffff);
    // Merge signed zeros. NaNs never outrank a score in the original comparison.
    const value = try s.sel(try s.cmp(.eq, mag, zero), zero, raw);
    const flip = try s.sel(try s.cmp(.lt, value, sign), sign, try s.num(0xffffffff));
    const ordered = try s.op(.bit_xor, value, flip);
    return try s.sel(try s.cmp(.gt, mag, try s.num(0x7f800000)), zero, ordered);
}

fn radixPick(s: *B) E!void {
    const f = s.f;
    const ty = try f.types.intern(.{ .array = .{ .len = pick_threads, .elem = s.fp } });
    const tile = try f.appendInst(s.b, try f.types.intern(.{ .ptr = .shared }), .{ .alloca = .{ .elem = ty } });
    const row = try s.times(s.y, S.window);
    const zero = try s.num(0);
    var keys: PickKeys = undefined;
    for (&keys, 0..) |*key, j| {
        const token = try s.plus(s.tid, @intCast(j * pick_threads));
        const valid = try s.cmp(.lt, token, s.base[2]);
        const i = try s.add(row, try s.sel(valid, token, zero));
        key.* = try s.sel(valid, try scoreKey(s, i), zero);
    }
    const score = try cutoff(s, tile, keys, 0x80000000);
    var ranks: PickKeys = undefined;
    for (&ranks, keys, 0..) |*rank, key, j| {
        const earlier = try s.sub(try s.num(@intCast(S.window - j * pick_threads)), s.tid);
        const tie = try s.sel(try s.cmp(.eq, key, score), earlier, zero);
        rank.* = try s.sel(try s.cmp(.gt, key, score), try s.num(S.window + 1), tie);
    }
    const last = try cutoff(s, tile, ranks, S.window);
    const head = try f.appendBlock();
    const write = try f.appendBlock();
    const end = try f.appendBlock();
    try f.setJump(s.b, head, &.{s.tid});
    s.b = head;
    const token = try f.appendBlockParam(head, s.u);
    try f.appendIf(head, try s.cmp(.lt, token, s.base[2]), .{ .target = write, .args = &.{} }, .{ .target = end, .args = &.{} });
    s.b = write;
    const i = try s.add(row, token);
    const key = try scoreKey(s, i);
    const one = try s.c(1);
    const z = try s.c(0);
    const tie = try s.sel(try s.cmp(.lt, try s.sub(try s.num(S.window), token), last), z, one);
    const keep = try s.sel(try s.cmp(.gt, key, score), one, try s.sel(try s.cmp(.eq, key, score), tie, z));
    try s.put(s.work, i, S.mask, try s.sel(try s.cmp(.eq, key, zero), one, keep));
    try f.setJump(write, head, &.{try s.plus(token, pick_threads)});
    s.b = end;
}

pub fn extra(f: *F, comptime stage: Extra) E!void {
    @setEvalBranchQuota(100000);
    var s = try B.initSize(f, if (stage == .pick) pick_threads else 32);
    const w = s.work;
    const z = try s.c(0);
    if (stage == .cache or stage == .index_score or stage == .attention_scores or stage == .values_sum or stage == .softmax or stage == .pick) {
        const split = try s.cmp(.gt, s.base[3], try s.num(1));
        const ix = try s.times(s.y, record_words);
        const pos = try bits(&s, try s.get(w, ix, records + 64), s.u);
        const offset = try bits(&s, try s.get(w, ix, records + 65), s.u);
        s.base[0] = try s.sel(split, try s.sub(pos, s.y), s.base[0]);
        s.base[1] = try s.sel(split, try s.add(offset, s.base[1]), s.base[1]);
        const len = try s.imm(.bit_and, try s.plus(pos, 32), 0xffffffe0);
        if (stage == .softmax or stage == .values_sum or stage == .pick) s.base[2] = try s.sel(split, len, s.base[2]);
        s.base[3] = try s.sel(split, try s.imm(.shr, pos, 11), s.base[3]);
    }
    switch (stage) {
        .single_norm => {
            const i = try s.lane();
            var sum = z;
            for (0..96) |k| {
                const v = try s.get(w, try s.add(s.base[0], i), @intCast(k * 32));
                sum = try s.add(sum, try s.mul(v, v));
            }
            const inv = try s.inv(try s.reduce(sum), 1.0 / 3072.0, 1e-5);
            const v = try s.get(w, try s.add(s.base[0], s.tid), 0);
            const gain = try s.get(s.m, try s.add(s.base[2], s.tid), 0);
            try s.put(w, try s.add(s.base[1], s.tid), 0, try s.mul(try s.mul(v, inv), gain));
        },
        .advance => {
            const i = try s.index(3 * dim);
            try s.put(w, i, 0, try s.get(w, i, L.result));
        },
        .query_norm, .cache => {
            const query = stage == .query_norm;
            const len = if (query) 3072 else 128;
            const input = if (query) L.x else S.raw;
            const wi = if (query) S.qw else S.kw;
            const j = try s.add(try s.times(s.y, len), try s.lane());
            var total = z;
            for (0..len / 32) |k| total = try s.add(total, try s.get(w, j, @intCast(input + 32 * k)));
            const mean = try s.mul(try s.reduce(total), try s.c(1.0 / @as(f64, len)));
            var varsum = z;
            for (0..len / 32) |k| {
                const delta = try s.sub(try s.get(w, j, @intCast(input + 32 * k)), mean);
                varsum = try s.add(varsum, try s.mul(delta, delta));
            }
            const inv = try s.inv(try s.reduce(varsum), 1.0 / @as(f64, len), 1e-6);
            const i = try s.index(len);
            const norm = try s.mul(try s.sub(try s.get(w, i, input), mean), inv);
            const val = try s.add(try s.mul(norm, try s.get(s.m, s.tid, wi)), try s.get(s.m, s.tid, wi + len));
            if (query) try s.put(w, i, S.qin, val) else {
                const row = try s.add(s.base[0], s.y);
                const at = try s.times(row, 640);
                const kept = try s.stateAt(s.base[1]);
                try s.put(kept, try s.add(at, s.tid), 512, val);
                for (0..4) |t| try s.put(kept, try s.add(at, s.tid), @intCast(t * 128), try s.get(w, try s.index(4608), @intCast(S.qkv + 4096 + t * 128)));
            }
        },
        .index_score => {
            const token = try s.warp();
            const lane = try s.lane();
            const key = try s.add(try s.times(token, 640), lane);
            const kept = try s.stateAt(s.base[1]);
            var score = z;
            for (0..4) |h| {
                var dotv = z;
                for (0..4) |j| {
                    const q = try s.get(w, try s.add(try s.times(s.y, 512), lane), @intCast(S.iq + h * 128 + j * 32));
                    dotv = try s.add(dotv, try s.mul(q, try s.get(kept, key, @intCast(512 + j * 32))));
                }
                const gain = try s.mul(try s.get(w, try s.times(s.y, 4), @intCast(S.iw + h)), try s.c(1.0 / @sqrt(@as(f64, 512))));
                score = try s.add(score, try s.mul(gain, try maxv(&s, z, try s.reduce(dotv))));
            }
            const valid = try s.cmp(.lt, token, try s.plus(try s.add(s.base[0], s.y), 1));
            const dest = try s.add(try s.times(s.y, S.window), token);
            try s.leader();
            try s.put(w, dest, S.scores, try s.sel(valid, score, try s.c(-1e30)));
        },
        .pick => try radixPick(&s),
        .attention_scores => {
            const warp = try s.warp();
            const token = try s.imm(.shr, warp, 4);
            const h = try s.imm(.bit_and, warp, 15);
            const key = try s.add(try s.times(token, 640), try s.lane());
            const kept = try s.stateAt(s.base[1]);
            const q = try s.add(try s.add(try s.times(s.y, 4608), try s.times(h, 256)), try s.lane());
            var sum = z;
            for (0..8) |k| sum = try s.add(sum, try s.mul(try s.get(w, q, @intCast(S.qkv + 32 * k)), try s.get(kept, key, @intCast(32 * k))));
            const raw = try s.mul(try s.reduce(sum), try s.c(0.0625));
            const i = try s.add(try s.times(s.y, S.window), token);
            const valid = try s.cmp(.lt, token, try s.plus(try s.add(s.base[0], s.y), 1));
            const use = try s.sel(try s.cmp(.eq, s.base[3], try s.num(0)), try s.c(1), try s.get(w, i, S.mask));
            const score = try s.sel(valid, try s.sel(try s.cmp(.gt, use, z), raw, try s.c(-1e30)), try s.c(-1e30));
            const dest = try s.add(try s.times(try s.add(try s.times(s.y, 16), h), S.window), token);
            try s.leader();
            try s.put(w, dest, S.att, score);
        },
        .softmax => {
            _ = try s.trans(1, z);
            const j = try s.add(try s.times(try s.add(try s.times(s.y, 16), try s.warp()), S.window), try s.lane());
            const reduceMax = try Fold.begin(&s, s.base[2], &.{try s.c(-1e30)});
            try reduceMax.end(&s, &.{try maxv(&s, reduceMax.acc[0], try s.get(w, try s.add(j, reduceMax.cursor), S.att))});
            var peak = reduceMax.acc[0];
            for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| peak = try maxv(&s, peak, try sh(&s, peak, mask));
            const expLoop = try Fold.begin(&s, s.base[2], &.{z});
            const at = try s.add(j, expLoop.cursor);
            const v = try s.trans(1, try s.sub(try s.get(w, at, S.att), peak));
            try s.put(w, at, S.att, v);
            try expLoop.end(&s, &.{try s.add(expLoop.acc[0], v)});
            const inv = try s.op(.div, try s.c(1), try s.reduce(expLoop.acc[0]));
            const scaleLoop = try Fold.begin(&s, s.base[2], &.{});
            const to = try s.add(j, scaleLoop.cursor);
            try s.put(w, to, S.att, try s.mul(inv, try s.get(w, to, S.att)));
            try scaleLoop.end(&s, &.{});
        },
        .values_sum => {
            const channel = try s.warp();
            const h = try s.imm(.shr, channel, 8);
            const dest = try s.add(try s.times(s.y, 4096), channel);
            const row = try s.times(try s.add(try s.times(s.y, 16), h), S.window);
            const col = try s.imm(.bit_and, channel, 255);
            const kept = try s.stateAt(s.base[1]);
            const loop = try Fold.begin(&s, s.base[2], &.{z});
            const token = try s.add(loop.cursor, try s.lane());
            const val = try s.get(kept, try s.add(col, try s.times(token, 640)), 256);
            const p = try s.get(w, try s.add(row, token), S.att);
            const prod = try s.sel(try s.cmp(.gt, p, z), try s.mul(val, p), z);
            try loop.end(&s, &.{try s.add(loop.acc[0], prod)});
            const out = try s.reduce(loop.acc[0]);
            try s.leader();
            try s.put(w, dest, S.out, out);
        },
        .maxima, .winner => {
            const first = stage == .maxima;
            const stride = if (first) 262144 else 1024;
            const start = try s.add(try s.times(s.y, stride), if (first) try s.add(try s.times(try s.warp(), 256), try s.lane()) else try s.lane());
            var top = try s.c(-3.4028234663852886e38);
            var index = try s.c(262144);
            for (0..if (first) @as(usize, 8) else 32) |k| {
                const j = try s.plus(start, @intCast(k * 32));
                const score = try s.get(w, j, if (first) X.head else X.partial);
                const token = if (first) try asFloat(&s, try s.imm(.bit_and, j, 262143)) else try s.get(w, j, X.partial + 3072);
                try choose(&s, &top, &index, score, token);
            }
            for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| try choose(&s, &top, &index, try sh(&s, top, mask), try sh(&s, index, mask));
            const dest = try s.add(try s.times(s.y, 1024), try s.warp());
            try s.leader();
            if (first) {
                try s.put(w, dest, X.partial, top);
                try s.put(w, dest, X.partial + 3072, index);
            } else try s.put(w, s.y, X.ids, try s.sub(try bits(&s, try s.add(index, try s.c(12582912)), s.u), try s.num(0x4b400000)));
        },
        .quant, .quant_tile => {
            // Each warp covers one block. Reduce its maximum then pack four signed bytes per word.
            const blocks = s.base[1];
            const b = try s.warp();
            const j = try s.add(try s.mul(s.y, blocks), b);
            const x = try s.get(w, try s.add(s.base[0], try s.add(try s.times(j, 32), try s.lane())), 0);
            var peak = try maxv(&s, x, try s.neg(x));
            for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| peak = try maxv(&s, peak, try sh(&s, peak, mask));
            const scale = try s.mul(peak, try s.c(1.0 / 127.0));
            const q = try s.op(.div, x, try s.sel(try s.cmp(.gt, peak, z), scale, try s.c(1)));
            const raw = try bits(&s, try s.add(q, try s.c(12582912)), s.u);
            const lane = try s.lane();
            var v = try s.op(.shl, try s.imm(.bit_and, raw, 255), try s.times(try s.imm(.bit_and, lane, 3), 8));
            for ([_]i64{ 1, 2 }) |mask| v = try s.op(.bit_or, v, try bits(&s, try sh(&s, try bits(&s, v, s.fp), mask), s.u));
            const start = try s.add(try s.mul(try s.times(s.y, 9), blocks), b);
            const ix = if (stage == .quant_tile) try Long.packedX(&s, blocks, b, s.y, try s.imm(.shr, lane, 2)) else undefined;
            const out = if (stage == .quant_tile) ix[0] else try s.add(start, try s.mul(try s.imm(.shr, lane, 2), blocks));
            const sc = if (stage == .quant_tile) ix[1] else try s.add(start, try s.times(blocks, 8));
            const body = try f.appendBlock();
            const end = try f.appendBlock();
            try f.appendIf(s.b, try s.cmp(.eq, try s.imm(.bit_and, lane, 3), try s.num(0)), .{ .target = body, .args = &.{} }, .{ .target = end, .args = &.{} });
            f.setTerminator(end, .{ .ret = ir.function.Ret.none() });
            s.b = body;
            try s.put(w, out, X.q, v);
            try s.leader();
            try s.put(w, sc, X.q, scale);
        },
        .shortcut, .post => {
            const shortcut = stage == .shortcut;
            const r = try s.index(3 * dim);
            var x = z;
            for (0..3) |j| x = try s.add(x, try s.mul(try s.get(w, r, @intCast((if (shortcut) 0 else L.result) + j * dim)), try s.sigmoid(try s.get(s.m, try s.num((if (shortcut) X.shortcut else X.ffn) + dim), @intCast(j)))));
            try s.put(w, try s.index(dim), L.mixed, x);
            const sum = try s.reduce(try s.mul(x, x));
            const i = try s.add(try s.warp(), try s.times(s.y, 96));
            try s.leader();
            try s.put(w, i, L.sums, sum);
        },
        .ffnorm => {
            const i = try s.index(dim);
            const j = try s.add(try s.times(s.y, 96), try s.lane());
            var sum = try s.get(w, j, L.sums);
            for (1..3) |k| sum = try s.add(sum, try s.get(w, j, @intCast(L.sums + 32 * k)));
            const inv = try s.inv(try s.reduce(sum), 1.0 / 3072.0, 1e-5);
            try s.put(w, i, L.x, try s.mul(try s.mul(try s.get(w, i, L.mixed), inv), try s.get(s.m, try s.add(s.base[0], s.tid), 0)));
        },
        .rank => {
            // One warp per candidate. Count strictly better keys, breaking ties by ascending id.
            const id = try s.warp();
            const start = try s.times(s.y, 512);
            const score = try s.sigmoid(try s.get(w, try s.add(start, id), X.logits));
            const value = try s.add(score, try s.get(s.m, id, X.bias));
            var count = z;
            for (0..16) |k| {
                const other = try s.plus(try s.lane(), @intCast(k * 32));
                const key = try s.add(try s.sigmoid(try s.get(w, try s.add(start, other), X.logits)), try s.get(s.m, other, X.bias));
                const one = try s.c(1);
                const tie = try s.sel(try s.cmp(.lt, other, id), one, z);
                count = try s.add(count, try s.sel(try s.cmp(.gt, key, value), one, try s.sel(try s.cmp(.eq, key, value), tie, z)));
            }
            const rank = try s.reduce(count);
            const offset = try s.imm(.bit_and, try bits(&s, try s.add(rank, try s.c(12582912)), s.u), 1023);
            const dest = try s.add(try s.times(s.y, 20), offset);
            const valid = try s.cmp(.lt, offset, try s.num(10));
            const body = try f.appendBlock();
            const end = try f.appendBlock();
            try f.appendIf(s.b, valid, .{ .target = body, .args = &.{} }, .{ .target = end, .args = &.{} });
            f.setTerminator(end, .{ .ret = ir.function.Ret.none() });
            s.b = body;
            try s.leader();
            try s.put(w, dest, X.candidates, try asFloat(&s, id));
            try s.put(w, dest, X.candidates + 10, score);
        },
        .order => {
            const start = try s.times(s.y, 20);
            const i = try s.add(start, try s.warp());
            const id = try s.get(w, i, X.candidates);
            var count = try s.num(0);
            var sum = z;
            for (0..10) |k| {
                const oid = try s.get(w, start, @intCast(X.candidates + k));
                count = try s.add(count, try s.sel(try s.cmp(.lt, oid, id), try s.num(1), try s.num(0)));
                sum = try s.add(sum, try s.get(w, start, @intCast(X.candidates + 10 + k)));
            }
            const weight = try s.mul(try s.op(.div, try s.get(w, i, X.candidates + 10), try s.add(sum, try s.c(1e-20))), try s.c(3.16));
            const dest = try s.add(try s.times(s.y, 788), count);
            try s.leader();
            try s.put(w, dest, X.packet + 768, id);
            try s.put(w, dest, X.packet + 778, weight);
        },
        .activation, .dense_act => {
            const i = try s.index(if (stage == .activation) 4096 else 12288);
            const x = try s.get(w, i, X.hidden);
            const y = try maxv(&s, z, try s.mul(try s.c(16), try s.tanh(try s.mul(x, try s.c(1.0 / 16.0)))));
            try s.put(w, i, X.hidden, try s.mul(y, y));
        },
        .latent => {
            const j = try s.add(try s.times(s.y, 768), try s.lane());
            var sum = z;
            for (0..24) |k| {
                const x = try s.get(w, j, @intCast(X.sum + 32 * k));
                sum = try s.add(sum, try s.mul(x, x));
            }
            const inv = try s.inv(try s.reduce(sum), 1.0 / 768.0, 1e-5);
            const i = try s.index(768);
            try s.put(w, i, L.x, try s.mul(try s.mul(try s.get(w, i, X.sum), inv), try s.get(s.m, s.tid, X.routed)));
        },
        .combine, .dense_write => {
            const i = try s.index(3 * dim);
            const j = try s.index(dim);
            const x = if (stage == .combine) try s.add(try s.get(w, j, L.update), try s.get(w, j, X.shared)) else try s.get(w, j, L.update);
            for (0..3) |k| {
                const keep = try s.sub(try s.c(1), try s.mul(try s.c(0.1), try s.sigmoid(try s.neg(try s.get(s.m, try s.num(X.ffn + dim + 6), @intCast(k))))));
                const gain = try s.mul(try s.c(2), try s.sigmoid(try s.get(s.m, try s.num(X.ffn + dim + 3), @intCast(k))));
                try s.put(w, i, @intCast(k * dim), try s.add(try s.mul(keep, try s.get(w, i, @intCast(L.result + k * dim))), try s.mul(gain, x)));
            }
        },
    }
    f.setTerminator(s.b, .{ .ret = ir.function.Ret.none() });
}
fn choose(s: *B, top: *V, index: *V, score: V, token: V) E!void {
    const better = try s.cmp(.gt, score, top.*);
    const tied = try s.cmp(.eq, score, top.*);
    const earlier = try s.sel(try s.cmp(.lt, token, index.*), token, index.*);
    index.* = try s.sel(better, token, try s.sel(tied, earlier, index.*));
    top.* = try s.sel(better, score, top.*);
}
pub const S = struct {
    pub const window = 8192;
    pub const qkv = X.head;
    pub const qin = qkv + width * 4608;
    pub const raw = qin + width * 3072;
    pub const iw = raw + width * 128;
    pub const iq = iw + width * 4;
    pub const scores = iq + width * 512;
    pub const mask = scores + width * window;
    pub const att = mask + width * window;
    pub const out = att + width * 16 * window;
    pub const qw = 512 + dim + 3;
    pub const kw = qw + 2 * dim;
    pub const meta_len = kw + 256;
    pub const cache_len = window * 640;
    comptime {
        if (out + width * 4096 > X.partial) @compileError("workspace");
    }
};
pub const Fold = struct {
    header: ir.function.Block,
    done: ir.function.Block,
    cursor: V,
    acc: [1]V,
    pub fn begin(s: *B, limit: V, init: []const V) E!Fold {
        const f = s.f;
        const h = try f.appendBlock();
        const body = try f.appendBlock();
        const done = try f.appendBlock();
        var start: [2]V = undefined;
        start[0] = try s.num(0);
        @memcpy(start[1..][0..init.len], init);
        try f.setJump(s.b, h, start[0 .. 1 + init.len]);
        s.b = h;
        const cursor = try f.appendBlockParam(h, s.u);
        var acc: [1]V = undefined;
        if (init.len != 0) acc[0] = try f.appendBlockParam(h, s.fp);
        try f.appendIf(h, try s.cmp(.lt, cursor, limit), .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
        s.b = body;
        return .{ .header = h, .done = done, .cursor = cursor, .acc = acc };
    }
    pub fn end(self: Fold, s: *B, v: []const V) E!void {
        var args: [2]V = undefined;
        args[0] = try s.plus(self.cursor, 32);
        @memcpy(args[1..][0..v.len], v);
        try s.f.setJump(s.b, self.header, args[0 .. 1 + v.len]);
        s.b = self.done;
    }
};
const Quad = struct {
    header: ir.function.Block,
    done: ir.function.Block,
    cursor: V,
    acc: [4]V,
    fn begin(s: *B, limit: V, init: []const V) E!Quad {
        const f = s.f;
        const h = try f.appendBlock();
        const body = try f.appendBlock();
        const done = try f.appendBlock();
        var start: [4 + 1]V = undefined;
        start[0] = try s.num(0);
        @memcpy(start[1..][0..init.len], init);
        try f.setJump(s.b, h, start[0 .. 1 + init.len]);
        s.b = h;
        const cursor = try f.appendBlockParam(h, s.u);
        var acc: [4]V = undefined;
        for (acc[0..init.len], init) |*v, x| v.* = try f.appendBlockParam(h, f.valueType(x));
        try f.appendIf(h, try s.cmp(.lt, cursor, limit), .{ .target = body, .args = &.{} }, .{ .target = done, .args = &.{} });
        s.b = body;
        return .{ .header = h, .done = done, .cursor = cursor, .acc = acc };
    }
    fn end(self: Quad, s: *B, v: []const V) E!void {
        var args: [4 + 1]V = undefined;
        args[0] = try s.plus(self.cursor, 4);
        @memcpy(args[1..][0..v.len], v);
        try s.f.setJump(s.b, self.header, args[0 .. 1 + v.len]);
        s.b = self.done;
    }
};
pub fn unpackHot(s: *B, v: V) E!V {
    const ones = 0x01010101;
    const m = try s.imm(.bit_and, v, 7 * ones);
    const high = try s.imm(.bit_and, try s.imm(.shr, v, 2), ones);
    const low = try s.imm(.bit_and, m, 3 * ones);
    const flag = try s.times(high, 3);
    const both = try s.op(.bit_and, try s.op(.bit_and, high, m), try s.imm(.shr, m, 1));
    const mag = try s.add(m, try s.add(try s.op(.bit_and, flag, low), try s.times(both, 2)));
    const sign = try s.imm(.bit_and, try s.imm(.shr, v, 3), ones);
    const neg = try s.imm(.bit_xor, try s.sub(try s.num(0x80808080), mag), 0x80808080);
    const mask = try s.times(sign, 255);
    return s.op(.bit_xor, mag, try s.op(.bit_and, mask, try s.op(.bit_xor, mag, neg)));
}

pub const Long = struct {
    pub const tile = 32;
    pub const slab = 16;
    pub const maximum = 2048;
    pub const matrix_words = 4096 * 768 / 32 * 17 / 4;
    pub const expert_bytes = matrix_words * 8;
    const matrix_blocks = 4096 * 768 / 32;
    const expanded = matrix_blocks * 9;
    pub const descriptors = 256;
    pub const max_tiles = maximum * 10 / tile + 512;
    pub const routes = descriptors + max_tiles;
    pub const input = routes + maximum * 20;
    const intermediate = input + max_tiles * tile * 24 * 9;
    const quantized = intermediate + max_tiles * tile * 4096;
    const output = quantized + max_tiles * tile * 128 * 9;
    const weights = output + max_tiles * tile * 768;
    pub const residual = weights + slab * 2 * expanded;
    pub const shared = residual + maximum * 9216;
    pub const size = shared + maximum * 3072;

    pub const Op = enum { dense, unpack, up, activate, down, pack, pack_nibbles, gather };
    // The original Q8 buffer stays in place for narrow products.
    fn pack(s: *B, comptime nibbles: bool) E!void {
        const blocks = s.base[0];
        const rows = s.base[1];
        const row = try s.add(try s.times(s.y, 8), try s.imm(.bit_and, s.tid, 7));
        const b = try s.imm(.shr, s.tid, 3);
        const j = try s.add(try s.mul(row, blocks), b);
        const src = try s.add(try s.times(try s.imm(.shr, j, 5), if (nibbles) 160 else 288), try s.imm(.bit_and, j, 31));
        const group = try s.add(try s.mul(s.y, blocks), b);
        const lo = try s.imm(.bit_and, s.tid, 7);
        const start = try s.add(s.base[2], try s.add(try s.times(group, 64), try s.times(lo, 8)));
        inline for (0..8) |k| {
            const word = k / 2 + k % 2 * 4;
            const v = if (nibbles) blk: {
                const both = try bits(s, try s.get(s.m, src, (1 + word / 2) * 32), s.u);
                break :blk try bits(s, try s.imm(.bit_and, if (word % 2 == 0) try s.imm(.shl, both, 4) else both, 0xf0f0f0f0), s.fp);
            } else try s.get(s.m, src, (1 + word) * 32);
            try s.put(s.work, start, k, v);
        }
        const sc = try s.add(s.base[2], try s.add(try s.times(try s.mul(rows, blocks), 8), try s.add(try s.times(group, 8), lo)));
        try s.put(s.work, sc, 0, try s.get(s.m, src, 0));
    }

    pub fn build(f: *F, comptime op: Op) E!void {
        var s = try B.initSize(f, switch (op) {
            .dense, .up, .down => 64,
            else => 32,
        });
        switch (op) {
            .dense, .up, .down => try product(&s, op),
            .activate => try activate(&s),
            .unpack => try unpack(&s),
            .pack => try pack(&s, false),
            .pack_nibbles => try pack(&s, true),
            .gather => {
                const t = try s.add(s.y, s.base[0]);
                const at = try s.times(t, 20);
                var v = try s.c(0);
                inline for (0..10) |i| {
                    const row = try bits(&s, try s.get(s.state, at, routes + 2 * i), s.u);
                    const scale = try s.get(s.state, at, routes + 2 * i + 1);
                    v = try s.add(v, try s.mul(scale, try s.get(s.state, try s.add(row, s.tid), output)));
                }
                try s.put(s.work, try s.index(768), X.sum, v);
            },
        }
        f.setTerminator(s.b, .{ .ret = ir.function.Ret.none() });
    }

    fn unpack(s: *B) E!void {
        const down = try s.imm(.bit_and, s.y, 1);
        const row = try s.imm(.shr, s.tid, 2);
        const k = try s.imm(.bit_and, s.tid, 3);
        const start = try s.times(s.y, matrix_words);
        const word = try bits(s, try s.get(s.m, try s.add(start, s.tid), 0), s.u);
        const dst = try s.plus(try s.times(s.y, expanded), weights);
        // Grid X indexes a four-byte word of a matrix. Map via a constant divisor per shape.
        const index = try s.sel(try s.cmp(.eq, down, try s.num(0)), try packedIndex(s, row, 24), try packedIndex(s, row, 128));
        const pos = try s.add(dst, try s.times(try s.add(try s.times(index, 4), k), 2));
        try s.put(s.work, pos, 0, try bits(s, try unpackHot(s, word), s.fp));
        try s.put(s.work, pos, 1, try bits(s, try unpackHot(s, try s.imm(.shr, word, 4)), s.fp));
        const body = try s.f.appendBlock();
        const end = try s.f.appendBlock();
        try s.f.appendIf(s.b, try s.cmp(.eq, k, try s.num(0)), .{ .target = body, .args = &.{} }, .{ .target = end, .args = &.{} });
        s.f.setTerminator(end, .{ .ret = ir.function.Ret.none() });
        s.b = body;
        const exps = try bits(s, try s.get(s.m, try s.add(start, try s.imm(.shr, row, 2)), matrix_blocks * 4), s.u);
        const code = try s.imm(.bit_and, try s.op(.shr, exps, try s.times(try s.imm(.bit_and, row, 3), 8)), 255);
        try s.put(s.work, try s.add(dst, index), matrix_blocks * 8, try s.get(s.state, code, 0));
    }
    fn packedIndex(s: *B, j: V, comptime blocks: usize) E!V {
        // floor(j/24) is exact for j below 98304.
        const row = if (blocks == 128) try s.imm(.shr, j, 7) else try s.imm(.shr, try s.times(try s.imm(.shr, j, 3), 43691), 17);
        const b = try s.sub(j, try s.times(row, blocks));
        return s.add(try s.times(try s.add(try s.times(try s.imm(.shr, row, 3), blocks), b), 8), try s.imm(.bit_and, row, 7));
    }
    fn product(s: *B, comptime op: Op) E!void {
        const dense = op == .dense;
        const down = op == .down;
        const f = s.f;
        const blocks = if (dense) s.base[0] else try s.num(if (down) 128 else 24);
        const rows = if (dense) s.base[1] else try s.num(if (down) 768 else 4096);
        const stride = if (dense) s.base[3] else rows;
        const job = if (dense) try s.num(0) else try s.add(s.y, s.base[0]);
        const slot = if (dense) undefined else try bits(s, try s.get(s.work, job, descriptors), s.u);
        const w = if (dense) s.m else try s.addr(s.work, try s.times(slot, 2 * expanded), weights + if (down) expanded else 0);
        const x = if (dense) try s.addr(s.state, job, X.q) else try s.addr(s.state, try s.mul(job, try s.times(blocks, tile * 9)), if (down) quantized else input);
        const dst = if (dense) s.base[2] else try s.plus(try s.mul(job, try s.times(rows, tile)), if (down) output else intermediate);
        const lane = try s.lane();
        const tid = try s.imm(.bit_and, s.tid, 63);
        const row = try s.imm(.shr, s.tid, 6);
        const pos = try s.imm(.shr, tid, 5);
        const col = try s.times(try s.imm(.bit_and, lane, 3), 2);
        const group = try s.imm(.shr, lane, 2);
        const dest = try s.add(dst, try s.add(try s.add(try s.times(row, 8), col), try s.mul(try s.add(try s.times(pos, 16), group), stride)));
        const sm = try f.appendInst(s.b, try f.types.intern(.{ .ptr = .shared }), .{ .alloca = .{ .elem = try f.types.intern(.{ .array = .{ .elem = s.u, .len = 256 } }) } });
        const seed: [4]V = @splat(try s.c(0));
        const loop = try Quad.begin(s, blocks, &seed);
        const wb = try s.add(try s.mul(row, blocks), loop.cursor);
        const xb = try s.add(try s.mul(pos, blocks), loop.cursor);
        const i = try s.times(tid, 4);
        try f.appendVoidCall(s.b, "vulcan.nvidia.stage_tile", &.{ try s.addr(sm, i, 0), try s.addr(w, try s.add(try s.times(wb, 64), i), 0) });
        try f.appendBarrier(s.b, .workgroup);
        const bp = try s.addr(sm, try s.times(lane, 2), 0);
        const ap = try s.addr(x, try s.add(try s.times(xb, 128), try s.times(lane, 4)), 0);
        const xs = try s.addr(x, try s.add(try s.times(blocks, tile * 8), try s.add(try s.times(xb, 16), try s.times(group, 2))), 0);
        const ws = try s.addr(w, try s.add(try s.times(try s.mul(rows, blocks), 8), try s.add(try s.times(wb, 8), col)), 0);
        const args = [_]V{ ap, bp, xs, ws } ++ loop.acc;
        var sum: [4]V = undefined;
        inline for (&sum, 0..) |*v, k| v.* = try f.appendCall(s.b, s.fp, std.fmt.comptimePrint("vulcan.nvidia.scaled_imma4.{}", .{k}), &args);
        try f.appendBarrier(s.b, .workgroup);
        try loop.end(s, &sum);
        inline for (0..4) |k| try s.put(s.work, if (k < 2) dest else try s.add(dest, try s.times(stride, 8)), k % 2, loop.acc[k]);
    }
    fn packedX(s: *B, blocks: V, b: V, pos: V, plane: V) E![2]V {
        const i = try s.add(try s.mul(try s.imm(.shr, pos, 4), blocks), b);
        const pair = try s.imm(.bit_and, try s.imm(.shr, pos, 3), 1);
        const low = try s.imm(.bit_and, pos, 7);
        const group = try s.add(try s.times(low, 4), try s.imm(.bit_and, plane, 3));
        const at = try s.add(try s.times(i, 128), try s.add(try s.times(group, 4), try s.add(pair, try s.times(try s.imm(.shr, plane, 2), 2))));
        const sc = try s.add(try s.times(blocks, tile * 8), try s.add(try s.times(i, 16), try s.add(try s.times(low, 2), pair)));
        return .{ at, sc };
    }
    fn activate(s: *B) E!void {
        const f = s.f;
        const w = s.work;
        const z = try s.c(0);
        const blocks = 128;
        const pos = try s.add(s.y, try s.times(s.base[0], tile));
        const b = try s.warp();
        const lane = try s.lane();
        const src = try s.add(try s.times(pos, 4096), try s.add(try s.times(b, 32), lane));
        var x = try s.get(s.state, src, intermediate);
        {
            const y = try maxv(s, z, try s.mul(try s.c(16), try s.tanh(try s.mul(x, try s.c(1.0 / 16.0)))));
            x = try s.mul(y, y);
        }
        var peak = try maxv(s, x, try s.neg(x));
        for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| peak = try maxv(s, peak, try sh(s, peak, mask));
        const scale = try s.mul(peak, try s.c(1.0 / 127.0));
        const q = try s.op(.div, x, try s.sel(try s.cmp(.gt, peak, z), scale, try s.c(1)));
        const raw = try bits(s, try s.add(q, try s.c(12582912)), s.u);
        var v = try s.op(.shl, try s.imm(.bit_and, raw, 255), try s.times(try s.imm(.bit_and, try s.imm(.shr, lane, 1), 3), 8));
        for ([_]i64{ 2, 4 }) |mask| v = try s.op(.bit_or, v, try bits(s, try sh(s, try bits(s, v, s.fp), mask), s.u));
        const plane = try s.add(try s.imm(.shr, lane, 3), try s.times(try s.imm(.bit_and, lane, 1), 4));
        const ix = try packedX(s, try s.num(blocks), b, try s.imm(.bit_and, pos, 31), plane);
        const base = try s.times(try s.imm(.shr, pos, 5), 32 * 9 * blocks);
        const body = try f.appendBlock();
        const end = try f.appendBlock();
        try f.appendIf(s.b, try s.cmp(.eq, try s.imm(.bit_and, lane, 6), try s.num(0)), .{ .target = body, .args = &.{} }, .{ .target = end, .args = &.{} });
        f.setTerminator(end, .{ .ret = ir.function.Ret.none() });
        s.b = body;
        try s.put(w, try s.add(base, ix[0]), quantized, v);
        try s.leader();
        try s.put(w, try s.add(base, ix[1]), quantized, scale);
    }
};
