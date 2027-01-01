//! Elementwise and reduction kernels for the host scheduler, written as Vulcan IR.
const std = @import("std");
const anvil = @import("anvil");
const ir = @import("vulcan-ir");
const HostKernel = anvil.native.HostKernel;

const Function = ir.function.Function;
const Value = ir.function.Value;
const Block = ir.function.Block;
const Type = ir.types.Type;

/// out[j] = sum over streams s, in order, of weights[s] * residual[s * hidden + j].
pub const LayerInput = HostKernel(*const fn ([*]f32, [*]const f32, [*]const f32, i32, i32) callconv(.c) void);

const Types = struct {
    ptr: Type,
    int: Type,
    float: Type,
    boolean: Type,

    fn init(f: *Function) !Types {
        return .{
            .ptr = try f.types.ptrGlobal(),
            .int = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } }),
            .float = try f.types.intern(.{ .float = .f32 }),
            .boolean = try f.types.intern(.bool),
        };
    }
};

fn vectorOf(f: *Function, t: Types, comptime lanes: u32) !Type {
    if (lanes == 1) return t.float;
    return f.types.intern(.{ .vector = .{ .len = lanes, .elem = t.float } });
}

fn address(f: *Function, t: Types, block: Block, base: Value, index: Value, byte_scale: i64) !Value {
    const offset = try f.appendArithImm(block, t.int, .mul, index, byte_scale);
    return f.appendInst(block, t.ptr, .{ .arith = .{ .op = .add, .lhs = base, .rhs = offset } });
}

const Params = struct {
    out: Value,
    residual: Value,
    weights: Value,
    hidden: Value,
    streams: Value,
};

/// One column loop. `lanes` columns form a vector and `unroll` vectors share an iteration.
/// The stream loop sits inside, so each lane multiplies and adds in stream order.
fn columnLoop(f: *Function, t: Types, p: Params, header: Block, col: Value, after: Block, comptime lanes: u32, comptime unroll: u32) !void {
    const vec = try vectorOf(f, t, lanes);
    const width: i64 = lanes * unroll;
    const body = try f.appendBlock();
    const stream = try f.appendBlock();
    const finish = try f.appendBlock();

    const limit = try f.appendArithImm(header, t.int, .add, col, width - 1);
    const more_cols = try f.appendInst(header, t.boolean, .{ .icmp = .{ .op = .lt, .lhs = limit, .rhs = p.hidden } });
    try f.appendIf(header, more_cols, .{ .target = body, .args = &.{} }, .{ .target = after, .args = &.{col} });

    const zero = try f.appendInst(body, t.int, .{ .iconst = 0 });
    const fzero = try f.appendInst(body, t.float, .{ .fconst = 0 });
    const vzero = if (lanes == 1) fzero else try f.appendSplat(body, vec, fzero);
    var start: [1 + unroll]Value = undefined;
    start[0] = zero;
    for (start[1..]) |*v| v.* = vzero;
    try f.setJump(body, stream, &start);

    const s = try f.appendBlockParam(stream, t.int);
    var acc: [unroll]Value = undefined;
    for (&acc) |*a| a.* = try f.appendBlockParam(stream, vec);
    const wptr = try address(f, t, stream, p.weights, s, 4);
    const w = try f.appendInst(stream, t.float, .{ .load = .{ .ptr = wptr } });
    const wv = if (lanes == 1) w else try f.appendSplat(stream, vec, w);
    const row = try f.appendInst(stream, t.int, .{ .arith = .{ .op = .mul, .lhs = s, .rhs = p.hidden } });
    const index = try f.appendInst(stream, t.int, .{ .arith = .{ .op = .add, .lhs = row, .rhs = col } });
    const base = try address(f, t, stream, p.residual, index, 4);
    var next: [1 + unroll]Value = undefined;
    for (&acc, 0..) |*a, k| {
        const at = try f.appendArithImm(stream, t.ptr, .add, base, @intCast(4 * lanes * k));
        const x = try f.appendInst(stream, vec, .{ .load = .{ .ptr = at } });
        const product = try f.appendInst(stream, vec, .{ .arith = .{ .op = .mul, .lhs = wv, .rhs = x } });
        next[1 + k] = try f.appendInst(stream, vec, .{ .arith = .{ .op = .add, .lhs = a.*, .rhs = product } });
    }
    const s1 = try f.appendArithImm(stream, t.int, .add, s, 1);
    next[0] = s1;
    const more = try f.appendInst(stream, t.boolean, .{ .icmp = .{ .op = .lt, .lhs = s1, .rhs = p.streams } });
    try f.appendIf(stream, more, .{ .target = stream, .args = &next }, .{ .target = finish, .args = next[1..] });

    var done: [unroll]Value = undefined;
    for (&done) |*d| d.* = try f.appendBlockParam(finish, vec);
    const out = try address(f, t, finish, p.out, col, 4);
    for (done, 0..) |d, k| {
        const at = try f.appendArithImm(finish, t.ptr, .add, out, @intCast(4 * lanes * k));
        try f.appendStore(finish, d, at);
    }
    const advance = try f.appendArithImm(finish, t.int, .add, col, width);
    try f.setJump(finish, header, &.{advance});
}

pub fn buildLayerInput(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !LayerInput {
    var f = Function.init(allocator);
    defer f.deinit();
    try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const t = try Types.init(&f);
    const entry = try f.appendBlock();
    const wide = try f.appendBlock();
    const single = try f.appendBlock();
    const exit = try f.appendBlock();
    const p = Params{
        .out = try f.appendBlockParam(entry, t.ptr),
        .residual = try f.appendBlockParam(entry, t.ptr),
        .weights = try f.appendBlockParam(entry, t.ptr),
        .hidden = try f.appendBlockParam(entry, t.int),
        .streams = try f.appendBlockParam(entry, t.int),
    };
    const zero = try f.appendInst(entry, t.int, .{ .iconst = 0 });
    try f.setJump(entry, wide, &.{zero});
    const wide_col = try f.appendBlockParam(wide, t.int);
    const single_col = try f.appendBlockParam(single, t.int);
    _ = try f.appendBlockParam(exit, t.int);
    try columnLoop(&f, t, p, wide, wide_col, single, 4, 4);
    try columnLoop(&f, t, p, single, single_col, exit, 1, 1);
    f.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
    return LayerInput.compileCached(allocator, &f, cache);
}

/// Keep one dependency chain per token so the norm matches scalar accumulation.
pub const SumSquares = HostKernel(*const fn ([*]const f32, i32) callconv(.c) f32);
pub const PairSquares = HostKernel(*const fn (*[2]f32, [*]const f32, [*]const f32, i32) callconv(.c) void);

pub fn buildSumSquares(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !SumSquares {
    return buildSquares(allocator, cache, false);
}

pub fn buildPairSquares(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !PairSquares {
    return buildSquares(allocator, cache, true);
}

fn buildSquares(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache, comptime pair: bool) !if (pair) PairSquares else SumSquares {
    var f = Function.init(allocator);
    defer f.deinit();
    try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const t = try Types.init(&f);
    const entry = try f.appendBlock();
    const head = try f.appendBlock();
    const body = try f.appendBlock();
    const done = try f.appendBlock();
    const count = if (pair) 2 else 1;
    const out = if (pair) try f.appendBlockParam(entry, t.ptr) else undefined;
    var inputs: [count]Value = undefined;
    for (&inputs) |*input| input.* = try f.appendBlockParam(entry, t.ptr);
    const n = try f.appendBlockParam(entry, t.int);
    const zero = try f.appendInst(entry, t.float, .{ .fconst = 0 });
    var args: [1 + count]Value = @splat(zero);
    args[0] = try f.appendInst(entry, t.int, .{ .iconst = 0 });
    try f.setJump(entry, head, &args);
    const i = try f.appendBlockParam(head, t.int);
    var sums: [count]Value = undefined;
    for (&sums) |*s| s.* = try f.appendBlockParam(head, t.float);
    const more = try f.appendInst(head, t.boolean, .{ .icmp = .{ .op = .lt, .lhs = i, .rhs = n } });
    try f.appendIf(head, more, .{ .target = body, .args = &.{} }, .{ .target = done, .args = &sums });
    const lanes = if (pair) 4 else 1;
    const ty = try vectorOf(&f, t, lanes);
    var squares: [count]Value = undefined;
    for (inputs, &squares) |input, *sq| {
        const p = try address(&f, t, body, input, i, 4);
        const x = try f.appendInst(body, ty, .{ .load = .{ .ptr = p } });
        sq.* = try arith(&f, body, ty, .mul, x, x);
    }
    for (sums, squares, args[1..]) |sum, sq, *next| {
        next.* = if (pair) try f.appendOrderedSum(body, sum, sq) else try arith(&f, body, ty, .add, sum, sq);
    }
    args[0] = try f.appendArithImm(body, t.int, .add, i, lanes);
    try f.setJump(body, head, &args);
    const a = try f.appendBlockParam(done, t.float);
    if (pair) {
        const b = try f.appendBlockParam(done, t.float);
        try f.appendStore(done, a, out);
        try f.appendStore(done, b, try f.appendArithImm(done, t.ptr, .add, out, 4));
        f.setTerminator(done, .{ .ret = ir.function.Ret.none() });
        return PairSquares.compileCached(allocator, &f, cache);
    }
    f.setTerminator(done, .{ .ret = ir.function.Ret.one(a) });
    return SumSquares.compileCached(allocator, &f, cache);
}

pub const Sinkhorn4 = HostKernel(*const fn ([*]f32, i32, [*]const f32) callconv(.c) void);

/// Each vector is a row. Keep the matrix in registers between alternating
/// column and row passes. The final pass normalizes columns only.
pub fn buildSinkhorn4(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !Sinkhorn4 {
    var f = Function.init(allocator);
    defer f.deinit();
    try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const t = try Types.init(&f);
    const vec = try vectorOf(&f, t, 4);
    const entry = try f.appendBlock();
    const cols = try f.appendBlock();
    const rows = try f.appendBlock();
    const done = try f.appendBlock();
    const matrix = try f.appendBlockParam(entry, t.ptr);
    const repeat = try f.appendBlockParam(entry, t.int);
    const eps_ptr = try f.appendBlockParam(entry, t.ptr);
    const eps = try f.appendInst(entry, t.float, .{ .load = .{ .ptr = eps_ptr } });
    const zero = try f.appendInst(entry, t.float, .{ .fconst = 0 });
    const veps = try f.appendSplat(entry, vec, eps);
    var sum = try f.appendSplat(entry, vec, zero);
    var ptrs: [4]Value = undefined;
    var args: [5]Value = undefined;
    args[0] = repeat;
    for (&ptrs, args[1..], 0..) |*p, *v, i| {
        p.* = try f.appendArithImm(entry, t.ptr, .add, matrix, @intCast(16 * i));
        v.* = try f.appendInst(entry, vec, .{ .load = .{ .ptr = p.* } });
    }
    try f.setJump(entry, cols, &args);
    const left = try f.appendBlockParam(cols, t.int);
    var data: [4]Value = undefined;
    for (&data) |*v| v.* = try f.appendBlockParam(cols, vec);
    for (data) |v| sum = try arith(&f, cols, vec, .add, sum, v);
    const denom = try arith(&f, cols, vec, .add, sum, veps);
    for (&data) |*v| v.* = try arith(&f, cols, vec, .div, v.*, denom);
    args[0] = try f.appendArithImm(cols, t.int, .sub, left, 1);
    const z = try f.appendInst(cols, t.int, .{ .iconst = 0 });
    const more = try f.appendInst(cols, t.boolean, .{ .icmp = .{ .op = .gt, .lhs = args[0], .rhs = z } });
    try f.appendIf(cols, more, .{ .target = rows, .args = &.{} }, .{ .target = done, .args = &.{} });
    for (data, args[1..], ptrs) |v, *next, p| {
        const total = try f.appendOrderedSum(rows, zero, v);
        const d = try arith(&f, rows, t.float, .add, total, eps);
        next.* = try arith(&f, rows, vec, .div, v, try f.appendSplat(rows, vec, d));
        try f.appendStore(done, v, p);
    }
    try f.setJump(rows, cols, &args);
    f.setTerminator(done, .{ .ret = ir.function.Ret.none() });
    return Sinkhorn4.compileCached(allocator, &f, cache);
}

/// out[i] = exp(x[i]) for a count that is a multiple of eight.
pub const ExpF32 = HostKernel(*const fn ([*]f32, [*]const f32, i32) callconv(.c) void);

const exp_coefficients = [_]f64{ 1.9875691500e-4, 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1 };

fn splatFloat(f: *Function, t: Types, block: Block, vec: Type, value: f64) !Value {
    return f.appendSplat(block, vec, try f.appendInst(block, t.float, .{ .fconst = value }));
}

fn arith(f: *Function, block: Block, ty: Type, op: ir.function.BinOp, lhs: Value, rhs: Value) !Value {
    return f.appendInst(block, ty, .{ .arith = .{ .op = op, .lhs = lhs, .rhs = rhs } });
}

/// Cody and Waite range reduction, a degree five polynomial, and a power of two built in the exponent field.
fn expVector(f: *Function, block: Block, vec: Type, ivec: Type, c: ExpConstants, x: Value) !Value {
    const scaled = try arith(f, block, vec, .mul, x, c.log2e);
    const biased = try arith(f, block, vec, .add, scaled, c.magic);
    const n = try arith(f, block, vec, .sub, biased, c.magic);
    var r = try arith(f, block, vec, .sub, x, try arith(f, block, vec, .mul, n, c.ln2_hi));
    r = try arith(f, block, vec, .sub, r, try arith(f, block, vec, .mul, n, c.ln2_lo));
    const r2 = try arith(f, block, vec, .mul, r, r);
    var p = c.poly[0];
    for (c.poly[1..]) |coefficient| {
        p = try arith(f, block, vec, .add, try arith(f, block, vec, .mul, p, r), coefficient);
    }
    // p is the r squared coefficient, and the series is 1 + r + r2 * p.
    const tail = try arith(f, block, vec, .mul, p, r2);
    const y = try arith(f, block, vec, .add, try arith(f, block, vec, .add, tail, r), c.one);
    const whole = try f.appendInst(block, ivec, .{ .convert = .{ .value = n } });
    const exponent = try arith(f, block, ivec, .shl, try arith(f, block, ivec, .add, whole, c.bias), c.shift);
    const power = try f.appendInst(block, vec, .{ .unary = .{ .op = .reinterpret, .value = exponent } });
    return arith(f, block, vec, .mul, y, power);
}

const ExpConstants = struct {
    log2e: Value,
    magic: Value,
    ln2_hi: Value,
    ln2_lo: Value,
    one: Value,
    poly: [6]Value,
    bias: Value,
    shift: Value,
};

/// The argument has to lie in [-87.3, 88.3]. Past either end the exponent field overflows and the result is not finite.
pub fn buildExp(allocator: std.mem.Allocator, cache: ?*anvil.Session.ArtifactCache) !ExpF32 {
    var f = Function.init(allocator);
    defer f.deinit();
    try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const t = try Types.init(&f);
    const vec = try vectorOf(&f, t, 4);
    const ivec = try f.types.intern(.{ .vector = .{ .len = 4, .elem = t.int } });
    const entry = try f.appendBlock();
    const body = try f.appendBlock();
    const exit = try f.appendBlock();
    const out = try f.appendBlockParam(entry, t.ptr);
    const x = try f.appendBlockParam(entry, t.ptr);
    const n = try f.appendBlockParam(entry, t.int);
    var c: ExpConstants = undefined;
    c.log2e = try splatFloat(&f, t, entry, vec, 1.44269504088896341);
    c.magic = try splatFloat(&f, t, entry, vec, 12582912.0);
    c.ln2_hi = try splatFloat(&f, t, entry, vec, 0.693359375);
    c.ln2_lo = try splatFloat(&f, t, entry, vec, -2.12194440e-4);
    c.one = try splatFloat(&f, t, entry, vec, 1.0);
    for (&c.poly, exp_coefficients) |*slot, value| slot.* = try splatFloat(&f, t, entry, vec, value);
    c.bias = try f.appendSplat(entry, ivec, try f.appendInst(entry, t.int, .{ .iconst = 127 }));
    c.shift = try f.appendSplat(entry, ivec, try f.appendInst(entry, t.int, .{ .iconst = 23 }));
    const zero = try f.appendInst(entry, t.int, .{ .iconst = 0 });
    try f.setJump(entry, body, &.{zero});

    const i = try f.appendBlockParam(body, t.int);
    const src = try address(&f, t, body, x, i, 4);
    const dst = try address(&f, t, body, out, i, 4);
    for (0..2) |k| {
        const off: i64 = @intCast(16 * k);
        const v = try f.appendInst(body, vec, .{ .load = .{ .ptr = try f.appendArithImm(body, t.ptr, .add, src, off) } });
        const e = try expVector(&f, body, vec, ivec, c, v);
        try f.appendStore(body, e, try f.appendArithImm(body, t.ptr, .add, dst, off));
    }
    const next = try f.appendArithImm(body, t.int, .add, i, 8);
    const more = try f.appendInst(body, t.boolean, .{ .icmp = .{ .op = .lt, .lhs = next, .rhs = n } });
    try f.appendIf(body, more, .{ .target = body, .args = &.{next} }, .{ .target = exit, .args = &.{} });
    f.setTerminator(exit, .{ .ret = ir.function.Ret.none() });
    return ExpF32.compileCached(allocator, &f, cache);
}
