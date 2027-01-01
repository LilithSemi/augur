//! Typed Vulcan IR operations shared by the host kernels. All offsets are bytes.

const ir = @import("vulcan-ir");
const anvil = @import("anvil");
const V = ir.function.Value;
const T = ir.types.Type;
const Op = ir.function.BinOp;
const F = ir.function.Function;
const B = @This();

f: *F,
bb: ir.function.Block,
ptr: T,
size: T,
int: T,
byte: T,
signed: T,
short: T,
half: T,
float: T,
boolean: T,
vf: T,
vi: T,
vb: T,
vs: T,

pub fn init(f: *F) !B {
    try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const float = try f.types.intern(.{ .float = .f32 });
    const int = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    const byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } });
    const signed = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 8 } });
    return .{
        .f = f,
        .bb = try f.appendBlock(),
        .ptr = try f.types.ptrGlobal(),
        .size = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = @bitSizeOf(usize) } }),
        .int = int,
        .byte = byte,
        .signed = signed,
        .short = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 16 } }),
        .half = try f.types.intern(.{ .float = .f16 }),
        .float = float,
        .boolean = try f.types.intern(.bool),
        .vf = try f.types.intern(.{ .vector = .{ .len = 4, .elem = float } }),
        .vi = try f.types.intern(.{ .vector = .{ .len = 4, .elem = int } }),
        .vb = try f.types.intern(.{ .vector = .{ .len = 16, .elem = byte } }),
        .vs = try f.types.intern(.{ .vector = .{ .len = 16, .elem = signed } }),
    };
}
pub fn arg(b: B, t: T) !V {
    return b.f.appendBlockParam(b.bb, t);
}
pub fn icon(b: B, t: T, x: i64) !V {
    return b.f.appendInst(b.bb, t, .{ .iconst = x });
}
pub fn num(b: B, x: f64) !V {
    return b.f.appendInst(b.bb, b.float, .{ .fconst = x });
}
pub fn bin(b: B, op: Op, x: V, y: V) !V {
    return b.f.appendInst(b.bb, b.f.valueType(x), .{ .arith = .{ .op = op, .lhs = x, .rhs = y } });
}
pub fn imm(b: B, op: Op, x: V, y: i64) !V {
    const t = b.f.valueType(x);
    return switch (b.f.types.type_kind(t)) {
        .vector => |v| b.bin(op, x, try b.splat(t, try b.icon(v.elem, y))),
        else => b.f.appendArithImm(b.bb, t, op, x, y),
    };
}
pub fn add(b: B, x: V, y: V) !V {
    return b.bin(.add, x, y);
}
pub fn mul(b: B, x: V, y: V) !V {
    return b.bin(.mul, x, y);
}
pub fn index(b: B, p: V, i: V, stride: usize) !V {
    return b.add(p, if (stride == 1) i else try b.imm(.mul, i, @intCast(stride)));
}
pub fn at(b: B, p: V, n: usize) !V {
    return if (n == 0) p else b.imm(.add, p, @intCast(n));
}
pub fn load(b: B, t: T, p: V, n: usize) !V {
    return b.f.appendInst(b.bb, t, .{ .load = .{ .ptr = try b.at(p, n) } });
}
pub fn store(b: B, x: V, p: V, n: usize) !void {
    try b.f.appendStore(b.bb, x, try b.at(p, n));
}
pub fn cast(b: B, t: T, x: V) !V {
    return b.f.appendInst(b.bb, t, .{ .convert = .{ .value = x } });
}
pub fn bits(b: B, t: T, x: V) !V {
    return b.f.appendInst(b.bb, t, .{ .unary = .{ .op = .reinterpret, .value = x } });
}
pub fn splat(b: B, t: T, x: V) !V {
    return b.f.appendSplat(b.bb, t, x);
}
pub fn broadcast(b: B, p: V, n: usize) !V {
    return b.splat(b.vf, try b.load(b.float, p, n));
}
pub fn halfScale(b: B, p: V, n: usize) !V {
    return b.cast(b.float, try b.load(b.half, p, n));
}
pub fn lane(b: B, x: V, i: usize) !V {
    return b.f.appendInst(b.bb, b.f.types.type_kind(b.f.valueType(x)).vector.elem, .{ .extract = .{ .aggregate = x, .index = @intCast(i) } });
}
pub fn dot(b: B, acc: V, x: V, y: V) !V {
    return b.f.appendDot(b.bb, acc, x, y);
}
pub fn choose(b: B, op: ir.function.CmpOp, x: V, y: V, yes: V, no: V) !V {
    const cond = try b.f.appendInst(b.bb, b.boolean, .{ .icmp = .{ .op = op, .lhs = x, .rhs = y } });
    return b.f.appendInst(b.bb, b.f.valueType(yes), .{ .select = .{ .cond = cond, .then = yes, .@"else" = no } });
}
pub fn field(b: B, x: V, shift: usize, mask: i64) !V {
    return b.imm(.bit_and, if (shift == 0) x else try b.imm(.shr, x, @intCast(shift)), mask);
}
pub fn ret(b: B, x: ?V) void {
    b.f.setTerminator(b.bb, .{ .ret = if (x) |v| ir.function.Ret.one(v) else ir.function.Ret.none() });
}

// All callers have positive extents. Carry the accumulators through block
// parameters so the backend owns register assignment and spill decisions.
pub const Loop = struct { body: ir.function.Block, i: V, limit: V };
pub fn begin(b: *B, limit: V, sums: []V) !Loop {
    const body = try b.f.appendBlock();
    var args: [17]V = undefined;
    args[0] = try b.icon(b.size, 0);
    @memcpy(args[1..][0..sums.len], sums);
    try b.f.setJump(b.bb, body, args[0 .. 1 + sums.len]);
    b.bb = body;
    const i = try b.arg(b.size);
    for (sums) |*s| s.* = try b.arg(b.f.valueType(s.*));
    return .{ .body = body, .i = i, .limit = limit };
}
pub fn end(b: *B, l: Loop, step: usize, sums: []V) !void {
    const done = try b.f.appendBlock();
    var args: [17]V = undefined;
    args[0] = try b.imm(.add, l.i, @intCast(step));
    @memcpy(args[1..][0..sums.len], sums);
    const more = try b.f.appendInst(b.bb, b.boolean, .{ .icmp = .{ .op = .lt, .lhs = args[0], .rhs = l.limit } });
    try b.f.appendIf(b.bb, more, .{ .target = l.body, .args = args[0 .. 1 + sums.len] }, .{ .target = done, .args = sums });
    b.bb = done;
    for (sums) |*s| s.* = try b.arg(b.f.valueType(s.*));
}
pub fn compile(b: B, comptime Kernel: type, cache: ?*anvil.Session.ArtifactCache) !Kernel {
    return Kernel.compileCached(b.f.allocator, b.f, cache);
}
