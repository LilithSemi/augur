//! Packed GGUF row kernels for Anvil's NVIDIA backend. The scale table maps
//! every binary16 bit pattern to f32 without requiring f16 IR support.
const ir = @import("vulcan-ir");
const gpu = @import("vulcan-gpu");
const std = @import("std");
const V = ir.function.Value;
const T = ir.types.Type;
const E = std.mem.Allocator.Error;
const Builder = struct {
    f: *ir.function.Function,
    b: ir.function.Block,
    u: T,
    byte: T,
    fp: T,

    fn op(s: Builder, tag: ir.function.BinOp, a: V, b: V) E!V {
        return s.f.appendInst(s.b, s.f.valueType(a), .{ .arith = .{ .op = tag, .lhs = a, .rhs = b } });
    }
    fn imm(s: Builder, tag: ir.function.BinOp, a: V, n: i64) E!V {
        return s.f.appendArithImm(s.b, s.f.valueType(a), tag, a, n);
    }
    fn load(s: Builder, ty: T, p: V) E!V {
        return s.f.appendInst(s.b, ty, .{ .load = .{ .ptr = p } });
    }
    fn octet(s: Builder, p: V, off: i64) E!V {
        const v = try s.load(s.byte, try s.imm(.add, p, off));
        return s.f.appendInst(s.b, s.u, .{ .convert = .{ .value = v } });
    }
    fn float(s: Builder, a: V) E!V {
        return s.f.appendInst(s.b, s.fp, .{ .convert = .{ .value = a } });
    }
    fn centered(s: Builder, a: V, bias: f64) E!V {
        return s.op(.sub, try s.float(a), try s.f.appendInst(s.b, s.fp, .{ .fconst = bias }));
    }
    fn signedByte(s: Builder, p: V, off: i64) E!V {
        return s.centered(try s.imm(.bit_xor, try s.octet(p, off), 128), 128);
    }
    fn bits(s: Builder, x: V, shift: V, mask: i64) E!V {
        return s.imm(.bit_and, try s.op(.shr, x, shift), mask);
    }
};

pub const width = 64;
pub const lanes = 32;
pub const packed_block = 36;

// Each warp reads one contiguous plane of 32 words per load. Store the
// scale in f32 so the hot loop does not need a dependent table lookup.
pub fn packQ8(dst: []u8, src: []const u8) void {
    for (0..src.len / 34) |j| {
        const raw = src[j * 34 ..][0..34];
        const p = dst[(j / lanes) * lanes * packed_block + (j % lanes) * 4 ..];
        const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[0..2], .little))));
        std.mem.writeInt(u32, p[0..4], @bitCast(scale), .little);
        inline for (0..8) |k| @memcpy(p[(k + 1) * lanes * 4 ..][0..4], raw[2 + k * 4 ..][0..4]);
    }
}

pub const nibble_block = 20;

/// Packs q8_0 blocks with codes from -7 to 7 into four words of four bit codes and an f32 scale.
/// Byte `i` of word `p` has code `i` of word `2p` of the block in its low half and of word
/// `2p + 1` in its high half. The kernel moves each code to the high half of a byte, which
/// multiplies it by 16, so the scale is divided by 16.
pub fn packNibbles(dst: []u8, src: []const u8) error{OutOfRange}!void {
    for (0..src.len / 34) |j| {
        const raw = src[j * 34 ..][0..34];
        const p = dst[(j / lanes) * lanes * nibble_block + (j % lanes) * 4 ..];
        const scale = @as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[0..2], .little))))) / 16;
        std.mem.writeInt(u32, p[0..4], @bitCast(scale), .little);
        for (0..4) |w| for (0..4) |i| {
            const low: i8 = @bitCast(raw[2 + w * 8 + i]);
            const high: i8 = @bitCast(raw[2 + w * 8 + 4 + i]);
            if (@abs(low) > 7 or @abs(high) > 7) return error.OutOfRange;
            p[(w + 1) * lanes * 4 + i] = (@as(u8, @bitCast(low)) & 15) | (@as(u8, @bitCast(high)) << 4);
        };
    }
}

/// Selects the high half of each byte of a word.
pub const high_halves: i64 = @as(i32, @bitCast(@as(u32, 0xf0f0f0f0)));

// Decode the reused output head once. Keep each signed six-bit value in a
// byte and combine the group scale with the binary16 scale losslessly.
pub const q6_block = 16 * 20;
pub fn packQ6(dst: []u8, src: []const u8) void {
    for (0..src.len / 210) |j| {
        const raw = src[j * 210 ..][0..210];
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[208..210], .little))));
        for (0..16) |g| {
            const idx = j * 16 + g;
            const p = dst[(idx / lanes) * lanes * 20 + (idx % lanes) * 4 ..];
            const scale = d * @as(f32, @floatFromInt(@as(i8, @bitCast(raw[192 + g]))));
            std.mem.writeInt(u32, p[0..4], @bitCast(scale), .little);
            for (0..16) |k| {
                const lo = raw[(g / 8) * 64 + (g % 4) * 16 + k] >> @intCast(g & 4);
                const hi = raw[128 + (g / 8) * 32 + (g % 2) * 16 + k] >> @intCast(g & 6);
                p[(1 + k / 4) * lanes * 4 + k % 4] = ((lo & 15) | ((hi & 3) << 4));
            }
        }
    }
}

pub fn build(f: *ir.function.Function, comptime kind: @import("augur-weights").quant.QuantType) E!void {
    return buildKernel(f, kind, false, 0, false, false);
}

/// The Q8_0 row kernel with two more arguments: the first output row and the byte offset of
/// the activation. Several matrices then share one result buffer and one activation upload.
pub fn buildQ8Group(f: *ir.function.Function) E!void {
    return buildKernel(f, .q8_0, false, 0, false, true);
}

pub fn buildQ6Pair(f: *ir.function.Function) E!void {
    return buildKernel(f, .q6_k, true, 0, false, false);
}

pub fn buildPair(f: *ir.function.Function, tiled: bool) E!void {
    if (tiled) return buildKernel(f, .q8_0, true, 0, true, false);
    return buildKernel(f, .q8_0, true, 0, false, false);
}

/// Each selected expert contributes a power-of-two prefix of output rows.
/// The offset table selects resident weights in routing order.
pub fn buildExpertDown(f: *ir.function.Function, rows: usize) E!void {
    std.debug.assert(std.math.isPowerOfTwo(rows));
    return buildKernel(f, .q6_k, false, rows, false, false);
}

fn buildKernel(f: *ir.function.Function, comptime kind: @import("augur-weights").quant.QuantType, comptime pair: bool, expert_rows: usize, comptime tiled: bool, comptime grouped: bool) E!void {
    // The generic tail mask rounds each product before accumulation.
    // Preserve that order when the full-warp kernel removes the mask.
    if (tiled) try f.addAttr(.func, .{ .custom = .{ .namespace = "vulcan", .key = "no_contract", .value = .flag } });
    const entry = try f.appendBlock();
    const header = try f.appendBlock();
    const body = try f.appendBlock();
    const store = try f.appendBlock();
    const done = try f.appendBlock();
    const p = try f.types.ptrGlobal();
    const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const fp = try f.types.intern(.{ .float = .f32 });
    const flag = try f.types.intern(.bool);
    var s = Builder{ .f = f, .b = entry, .u = u, .fp = fp, .byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } }) };
    const out = try f.appendBlockParam(entry, p);
    const slab = try f.appendBlockParam(entry, p);
    const x = try f.appendBlockParam(entry, p);
    const xd = try f.appendBlockParam(entry, p);
    const table = try f.appendBlockParam(entry, p);
    const scales = try f.appendBlockParam(entry, p);
    const blocks = try f.appendBlockParam(entry, u);
    const rows = try f.appendBlockParam(entry, u);
    const offset = try f.appendBlockParam(entry, u);
    const first_out = if (grouped) try f.appendBlockParam(entry, u) else undefined;
    const x_offset = if (grouped) try f.appendBlockParam(entry, u) else undefined;
    const tid = try f.appendBlockParam(entry, u);
    try gpu.attrs.setBuiltin(f, tid, .global_id_x);
    const warp = kind == .q8_0 or kind == .q6_k;
    const row = if (warp) try s.imm(.shr, tid, 5) else tid;
    try gpu.attrs.setLocalSize(f, .{ width, 1, 1 });
    const stride = @import("augur-weights").quant.layout(kind).block_bytes;
    const groups = switch (kind) {
        .q8_0 => 1,
        .q6_k => 16,
        else => 8,
    };
    var weights = try s.op(.add, slab, offset);
    var local_row = row;
    var input = if (grouped) try s.op(.add, x, x_offset) else x;
    if (expert_rows != 0) {
        const expert = try s.imm(.shr, row, std.math.log2_int(usize, expert_rows));
        local_row = try s.imm(.bit_and, row, @intCast(expert_rows - 1));
        const address = try s.op(.add, xd, try s.imm(.mul, expert, 4));
        weights = try s.op(.add, weights, try s.load(u, address));
        input = try s.op(.add, x, try s.imm(.mul, try s.op(.mul, expert, blocks), 256 * 4));
    }
    const first = try s.op(.mul, blocks, local_row);
    const base = if (warp) weights else try s.op(.add, weights, try s.imm(.mul, first, stride));
    const limit = try s.imm(.mul, blocks, groups);
    const activation_scales = if (!tiled and kind == .q8_0) try s.op(.add, input, try s.imm(.mul, blocks, 32)) else xd;
    const zero = try f.appendInst(entry, u, .{ .iconst = 0 });
    const start = if (warp) try s.imm(.bit_and, tid, 31) else zero;
    // A complete warp consumes adjacent 32-block tiles for both inputs.
    // Hoist the row and lane offsets out of the loop.
    const lane_bytes = if (tiled) try s.imm(.mul, start, 4) else zero;
    const row_base = if (tiled) try s.op(.add, base, try s.op(.add, try s.imm(.mul, first, packed_block), lane_bytes)) else base;
    const activation_base = if (tiled) try s.op(.add, input, lane_bytes) else input;
    const z = try f.appendInst(entry, fp, .{ .fconst = 0 });
    const valid = try f.appendInst(entry, flag, .{ .icmp = .{ .op = .lt, .lhs = row, .rhs = rows } });
    try f.appendIf(entry, valid, .{ .target = header, .args = if (pair) &.{ zero, z, z } else &.{ zero, z } }, .{ .target = done, .args = &.{} });
    const cursor = try f.appendBlockParam(header, u);
    const acc = try f.appendBlockParam(header, fp);
    const acc2 = if (pair) try f.appendBlockParam(header, fp) else z;
    const more = try f.appendInst(header, flag, .{ .icmp = .{ .op = .lt, .lhs = cursor, .rhs = limit } });
    try f.appendIf(header, more, .{ .target = body, .args = &.{} }, .{ .target = store, .args = &.{} });
    s.b = body;
    // All lanes must reach each shuffle together. On a partial final
    // iteration, inactive lanes read element zero and contribute nothing.
    const lane_index = if (warp and !tiled) try s.op(.add, cursor, start) else cursor;
    const active = if (warp and !tiled) try f.appendInst(body, flag, .{ .icmp = .{ .op = .lt, .lhs = lane_index, .rhs = limit } }) else undefined;
    const j = if (warp and !tiled) try f.appendInst(body, u, .{ .select = .{ .cond = active, .then = lane_index, .@"else" = zero } }) else cursor;
    const block = if (groups == 1) j else try s.imm(.shr, j, std.math.log2_int(usize, groups));
    const g = try s.imm(.bit_and, j, groups - 1);
    const index = if (warp and !tiled) try s.op(.add, try s.imm(.mul, first, groups), j) else block;
    const displacement = if (tiled) try s.imm(.mul, cursor, packed_block) else if (warp) try s.op(.add, try s.imm(.mul, try s.imm(.shr, index, 5), lanes * (if (kind == .q6_k) 20 else packed_block)), try s.imm(.mul, try s.imm(.bit_and, index, 31), 4)) else try s.imm(.mul, index, stride);
    const w = try s.op(.add, row_base, displacement);
    const off = if (kind == .q6_k) 208 else 0;
    const half = if (warp) zero else try s.op(.bit_or, try s.octet(w, off), try s.imm(.shl, try s.octet(w, off + 1), 8));
    if (warp) try f.addAttr(.{ .value = w }, .{ .@"align" = 4 });
    var d = if (warp) try s.load(fp, w) else try s.load(fp, try s.op(.add, scales, try s.imm(.mul, half, 4)));
    const weight_scale = d;
    const quant = kind == .q8_0 or kind == .iq3_s;
    const xp = if (tiled) try s.op(.add, activation_base, try s.imm(.mul, cursor, 2 * packed_block)) else try s.op(.add, input, try s.imm(.mul, j, if (warp) 4 else if (quant) 32 else 128));
    if (quant) d = try s.op(.mul, d, try s.load(fp, if (tiled) xp else try s.op(.add, activation_scales, try s.imm(.mul, j, 4))));
    var sum = z;
    var term2 = z;
    if (kind == .q8_0) {
        const int = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
        try f.addAttr(.{ .value = xp }, .{ .@"align" = 4 });
        var dot = try f.appendInst(body, int, .{ .iconst = 0 });
        var dot2 = dot;
        const next = if (tiled) try f.appendInst(body, u, .{ .iconst = lanes * packed_block }) else if (pair) try s.imm(.mul, blocks, 36) else zero;
        if (tiled) {
            // Issue all independent loads before either DP4A chain consumes
            // them. Each weight word feeds both positions in the same order.
            var words: [8]V = undefined;
            var first_words: [8]V = undefined;
            var second_words: [8]V = undefined;
            for (0..8) |k| {
                const plane_offset: i64 = @intCast((k + 1) * lanes * 4);
                words[k] = try s.load(int, try s.imm(.add, w, plane_offset));
                first_words[k] = try s.load(int, try s.imm(.add, xp, plane_offset));
                second_words[k] = try s.load(int, try s.imm(.add, xp, plane_offset + lanes * packed_block));
            }
            for (words, first_words, second_words) |word, a, b| {
                dot = try f.appendCall(body, int, "vulcan.gpu.dp4a.s32", &.{ word, a, dot });
                dot2 = try f.appendCall(body, int, "vulcan.gpu.dp4a.s32", &.{ word, b, dot2 });
            }
        } else for (0..8) |k| {
            const a = try s.load(int, try s.imm(.add, w, @intCast((k + 1) * lanes * 4)));
            const plane = if (k == 0) xp else try s.op(.add, xp, try s.imm(.mul, blocks, @intCast(k * 4)));
            const b = try s.load(int, plane);
            dot = try f.appendCall(body, int, "vulcan.gpu.dp4a.s32", &.{ a, b, dot });
            if (pair) {
                const b2 = try s.load(int, try s.op(.add, plane, next));
                dot2 = try f.appendCall(body, int, "vulcan.gpu.dp4a.s32", &.{ a, b2, dot2 });
            }
        }
        if (pair) {
            const scale2 = try s.load(fp, if (tiled) try s.op(.add, xp, next) else try s.op(.add, try s.op(.add, activation_scales, next), try s.imm(.mul, j, 4)));
            term2 = try s.op(.mul, try s.op(.mul, weight_scale, scale2), try s.float(dot2));
        }
        sum = try s.float(dot);
    } else if (kind == .q6_k) {
        try f.addAttr(.{ .value = xp }, .{ .@"align" = 4 });
        const next = if (pair) try s.imm(.mul, blocks, 256 * 4) else zero;
        var sum2 = z;
        for (0..4) |word| {
            const packed_values = try s.load(u, try s.imm(.add, w, @intCast((word + 1) * lanes * 4)));
            for (0..4) |k| {
                const bits = try s.imm(.bit_and, try s.imm(.shr, packed_values, @intCast(k * 8)), 63);
                const val = try s.centered(bits, 32);
                const plane = if (word == 0 and k == 0) xp else try s.op(.add, xp, try s.imm(.mul, limit, @intCast((word * 4 + k) * 4)));
                const activation = try s.load(fp, plane);
                sum = try s.op(.add, sum, try s.op(.mul, val, activation));
                if (pair) {
                    const activation2 = try s.load(fp, try s.op(.add, plane, next));
                    sum2 = try s.op(.add, sum2, try s.op(.mul, val, activation2));
                }
            }
        }
        if (pair) term2 = try s.op(.mul, d, sum2);
    } else {
        const sl = try s.octet(try s.op(.add, w, try s.imm(.shr, g, 1)), if (kind == .iq3_s) 106 else 4);
        const nib = try s.bits(sl, try s.imm(.mul, try s.imm(.bit_and, g, 1), 4), 15);
        if (kind == .iq4_xs) {
            const sh = try s.op(.bit_or, try s.octet(w, 2), try s.imm(.shl, try s.octet(w, 3), 8));
            const high = try s.bits(sh, try s.imm(.mul, g, 2), 3);
            d = try s.op(.mul, d, try s.centered(try s.op(.bit_or, nib, try s.imm(.shl, high, 4)), 32));
            const qs = try s.op(.add, w, try s.imm(.mul, g, 16));
            for (0..16) |k| {
                const q = try s.octet(qs, @intCast(8 + k));
                inline for (0..2) |part| {
                    const idx = if (part == 0) try s.imm(.bit_and, q, 15) else try s.imm(.shr, q, 4);
                    const v = try s.signedByte(try s.op(.add, table, idx), 0);
                    sum = try s.op(.add, sum, try s.op(.mul, v, try s.load(fp, try s.imm(.add, xp, @intCast((part * 16 + k) * 4)))));
                }
            }
        } else {
            d = try s.op(.mul, d, try s.float(try s.imm(.add, try s.imm(.mul, nib, 2), 1)));
            const high = try s.octet(try s.op(.add, w, g), 66);
            const qs = try s.op(.add, w, try s.imm(.mul, g, 8));
            const signs = try s.op(.add, w, try s.imm(.mul, g, 4));
            for (0..8) |k| {
                const h = try s.imm(.bit_and, try s.imm(.shr, high, @intCast(k)), 1);
                const idx = try s.op(.bit_or, try s.octet(qs, @intCast(2 + k)), try s.imm(.shl, h, 8));
                const pattern = try s.imm(.bit_and, try s.imm(.shr, try s.octet(signs, @intCast(74 + k / 2)), @intCast(k % 2 * 4)), 15);
                const quad = try s.op(.add, table, try s.op(.add, try s.imm(.mul, idx, 64), try s.imm(.mul, pattern, 4)));
                for (0..4) |m| sum = try s.op(.add, sum, try s.op(.mul, try s.signedByte(quad, @intCast(m)), try s.signedByte(xp, @intCast(k * 4 + m))));
            }
        }
    }
    const term = try s.op(.mul, d, sum);
    const contribution = if (warp and !tiled) try f.appendInst(body, fp, .{ .select = .{ .cond = active, .then = term, .@"else" = z } }) else term;
    const total = try s.op(.add, acc, contribution);
    const advance = try s.imm(.add, cursor, if (warp) lanes else 1);
    if (pair) {
        const second = if (tiled) term2 else try f.appendInst(body, fp, .{ .select = .{ .cond = active, .then = term2, .@"else" = z } });
        try f.setJump(body, header, &.{ advance, total, try s.op(.add, acc2, second) });
    } else try f.setJump(body, header, &.{ advance, total });
    s.b = store;
    var result = acc;
    var result2 = acc2;
    if (warp) {
        for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| {
            const m = try f.appendInst(store, u, .{ .iconst = mask });
            const other = try f.appendCall(store, fp, "vulcan.gpu.shuffle_xor.f32", &.{ result, m });
            result = try s.op(.add, result, other);
            if (pair) {
                const other2 = try f.appendCall(store, fp, "vulcan.gpu.shuffle_xor.f32", &.{ result2, m });
                result2 = try s.op(.add, result2, other2);
            }
        }
        const write = try f.appendBlock();
        const leader = try f.appendInst(store, flag, .{ .icmp = .{ .op = .eq, .lhs = start, .rhs = zero } });
        try f.appendIf(store, leader, .{ .target = write, .args = &.{} }, .{ .target = done, .args = &.{} });
        s.b = write;
    }
    const out_row = if (grouped) try s.op(.add, row, first_out) else row;
    try f.appendStore(s.b, result, try s.op(.add, out, try s.imm(.mul, out_row, 4)));
    if (pair) try f.appendStore(s.b, result2, try s.op(.add, out, try s.imm(.mul, try s.op(.add, row, rows), 4)));
    try f.setJump(s.b, done, &.{});
    f.setTerminator(done, .{ .ret = ir.function.Ret.none() });
}

pub fn buildNvGemv(f: *ir.function.Function, tiles: u16, paired: bool) E!void {
    const b = try f.appendBlock();
    const p = try f.types.ptrGlobal();
    const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const s = Builder{ .f = f, .b = b, .u = u, .fp = try f.types.intern(.{ .float = .f32 }), .byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } }) };
    const dst = try f.appendBlockParam(b, p);
    const a = try f.appendBlockParam(b, p);
    const x = try f.appendBlockParam(b, p);
    const offset = try f.appendBlockParam(b, u);
    const tid = try f.appendBlockParam(b, u);
    try gpu.attrs.setBuiltin(f, tid, .global_id_x);
    try gpu.attrs.setLocalSize(f, .{ 128, 1, 1 });
    const lane = try s.imm(.bit_and, tid, 31);
    const warp = try s.imm(.shr, tid, 5);
    const quad = try s.imm(.shr, lane, 2);
    const tile = try s.op(.add, try s.op(.add, a, offset), try s.imm(.mul, warp, @as(i64, tiles) * 576));
    const scale = try s.op(.add, try s.imm(.mul, quad, 8), try s.imm(.mul, try s.imm(.bit_and, lane, 1), 4));
    const output = try s.op(.add, try s.imm(.mul, warp, 64), try s.imm(.mul, quad, 4));
    // The MMA B fragment is indexed by column (quad). Quad leaders own columns 0 and 1.
    const input = if (paired) try s.op(.add, x, try s.imm(.mul, try s.imm(.bit_and, quad, 1), @as(i64, tiles) * 40)) else x;
    const gemv = @import("vulcan-target").nvidia.nvfp4.Gemv{
        .dst = try s.op(.add, dst, if (paired) try s.imm(.mul, output, 2) else output),
        .paired = paired,
        .a = try s.op(.add, tile, try s.imm(.mul, lane, 16)),
        .b = try s.op(.add, input, try s.imm(.mul, try s.imm(.bit_and, lane, 3), 8)),
        .scale_a = try s.op(.add, try s.imm(.add, tile, 512), scale),
        .scale_b = try s.imm(.add, input, 32),
        .tiles = tiles,
    };
    try gemv.emit(f, b);
    f.setTerminator(b, .{ .ret = ir.function.Ret.none() });
}

// Each 16-element group gets a UE4M3 scale. The power-of-two tensor
// multiplier keeps small model weights out of the scale's subnormal range.
pub const weight_multiplier: f32 = 256;
fn pack16(values: [16]f32, out: *[8]u8) u8 {
    var peak: f32 = 0;
    for (values) |v| peak = @max(peak, @abs(v));
    const scale: u8 = @intCast(ir.low_float.encode(.f8_e4m3, peak / 6));
    const d = ir.low_float.decode(.f8_e4m3, scale) catch unreachable;
    const inv = if (d > 0) 1 / d else 0;
    for (out, 0..) |*byte, i| {
        const lo = ir.nvfp4.encodeE2M1(values[2 * i] * inv);
        const hi = ir.nvfp4.encodeE2M1(values[2 * i + 1] * inv);
        byte.* = lo | (hi << 4);
    }
    return scale;
}

pub fn packNvWeights(dst: []u8, src: []const u8, tiles: usize) void {
    std.debug.assert(dst.len % 576 == 0 and src.len == dst.len / 576 * 16 * 68);
    for (0..dst.len / 576) |i| {
        const tile = dst[i * 576 ..][0..576];
        for (0..16) |row| {
            const start = ((i / tiles * 16 + row) * tiles + i % tiles) * 68;
            for (0..4) |g| {
                const block = src[start + g / 2 * 34 ..][0..34];
                const d = @as(f32, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[0..2], .little))))) * weight_multiplier;
                var values: [16]f32 = undefined;
                for (&values, block[2 + g % 2 * 16 ..][0..16]) |*v, q| v.* = d * @as(f32, @floatFromInt(@as(i8, @bitCast(q))));
                var bytes: [8]u8 = undefined;
                tile[512 + row % 8 * 8 + row / 8 * 4 + g] = pack16(values, &bytes);
                for (0..2) |j| {
                    const lane = row % 8 * 4 + g % 2 * 2 + j;
                    const word = row / 8 + g / 2 * 2;
                    @memcpy(tile[lane * 16 + word * 4 ..][0..4], bytes[j * 4 ..][0..4]);
                }
            }
        }
    }
}

pub fn packNvInput(dst: []u8, q: []const i8, d: []const f32) void {
    std.debug.assert(q.len == d.len * 32 and q.len % 64 == 0 and dst.len == q.len / 64 * 40);
    for (0..q.len / 64) |i| {
        const tile = dst[i * 40 ..][0..40];
        for (0..4) |g| {
            var values: [16]f32 = undefined;
            for (&values, q[i * 64 + g * 16 ..][0..16]) |*v, x| v.* = d[i * 2 + g / 2] * @as(f32, @floatFromInt(x));
            var bytes: [8]u8 = undefined;
            tile[32 + g] = pack16(values, &bytes);
            for (0..2) |j| @memcpy(tile[(g % 2 * 2 + j) * 8 + g / 2 * 4 ..][0..4], bytes[j * 4 ..][0..4]);
        }
        @memset(tile[36..], 0);
    }
}

/// One warp per row of a bf16 matrix. A lane reads one 32 bit word, which holds two weights,
/// and widens each by placing its bits in the top half of an f32.
pub fn buildBf16(f: *ir.function.Function, comptime k: u32) E!void {
    return bf16Kernel(f, k, 1);
}

/// The same kernel for `acts` activations that follow each other in the input buffer. Every
/// weight word is read once and feeds every sum, each in the order of the single kernel, so
/// each result equals the single kernel's. Result `v` goes `v * plane` rows after the first.
pub fn buildBf16Many(f: *ir.function.Function, comptime k: u32, comptime acts: u32) E!void {
    return bf16Kernel(f, k, acts);
}

fn bf16Kernel(f: *ir.function.Function, comptime k: u32, comptime acts: u32) E!void {
    const many = acts > 1;
    const entry = try f.appendBlock();
    const header = try f.appendBlock();
    const body = try f.appendBlock();
    const store = try f.appendBlock();
    const write = try f.appendBlock();
    const done = try f.appendBlock();
    const p = try f.types.ptrGlobal();
    const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const fp = try f.types.intern(.{ .float = .f32 });
    const flag = try f.types.intern(.bool);
    var s = Builder{ .f = f, .b = entry, .u = u, .fp = fp, .byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } }) };
    const out = try f.appendBlockParam(entry, p);
    const weights = try f.appendBlockParam(entry, p);
    const x = try f.appendBlockParam(entry, p);
    const words = try f.appendBlockParam(entry, u);
    const rows = try f.appendBlockParam(entry, u);
    const offset = try f.appendBlockParam(entry, u);
    const first_out = try f.appendBlockParam(entry, u);
    const x_offset = try f.appendBlockParam(entry, u);
    const plane = if (many) try f.appendBlockParam(entry, u) else undefined;
    const tid = try f.appendBlockParam(entry, u);
    try gpu.attrs.setBuiltin(f, tid, .global_id_x);
    try gpu.attrs.setLocalSize(f, .{ width, 1, 1 });
    const row = try s.imm(.shr, tid, 5);
    const lane = try s.imm(.bit_and, tid, 31);
    const row_base = try s.op(.add, try s.op(.add, weights, offset), try s.imm(.mul, try s.op(.mul, row, words), 4));
    const groups = if (k == 1) words else try s.imm(.shr, words, std.math.log2_int(u32, k));
    const input = try s.op(.add, x, x_offset);
    const trips = try s.imm(.shr, try s.imm(.add, groups, 31), 5);
    const zero = try f.appendInst(entry, u, .{ .iconst = 0 });
    const z = try f.appendInst(entry, fp, .{ .fconst = 0 });
    const valid = try f.appendInst(entry, flag, .{ .icmp = .{ .op = .lt, .lhs = row, .rhs = rows } });
    var start: [1 + acts]V = undefined;
    start[0] = zero;
    for (start[1..]) |*v| v.* = z;
    try f.appendIf(entry, valid, .{ .target = header, .args = &start }, .{ .target = done, .args = &.{} });

    const trip = try f.appendBlockParam(header, u);
    var acc: [acts]V = undefined;
    for (&acc) |*a| a.* = try f.appendBlockParam(header, fp);
    const more = try f.appendInst(header, flag, .{ .icmp = .{ .op = .lt, .lhs = trip, .rhs = trips } });
    try f.appendIf(header, more, .{ .target = body, .args = &.{} }, .{ .target = store, .args = &.{} });

    s.b = body;
    // Every lane runs the same number of trips so the shuffles below see a whole warp.
    const slot = try s.op(.add, try s.imm(.mul, trip, lanes), lane);
    const active = try f.appendInst(body, flag, .{ .icmp = .{ .op = .lt, .lhs = slot, .rhs = groups } });
    const cursor = try f.appendInst(body, u, .{ .select = .{ .cond = active, .then = slot, .@"else" = zero } });
    const wp = try s.op(.add, row_base, try s.imm(.mul, cursor, 4 * k));
    try f.addAttr(.{ .value = wp }, .{ .@"align" = 4 });
    var words_in: [k]V = undefined;
    inline for (0..k) |j| words_in[j] = try s.load(u, try s.imm(.add, wp, 4 * j));
    var xs: [acts][2 * k]V = undefined;
    inline for (0..acts) |v| {
        // Activation `v` starts `v` activation lengths after the first.
        const base = try s.op(.add, input, try s.imm(.mul, cursor, 8 * k));
        const xp = if (v == 0) base else try s.op(.add, base, try s.imm(.mul, words, 8 * v));
        try f.addAttr(.{ .value = xp }, .{ .@"align" = 4 });
        inline for (0..2 * k) |j| xs[v][j] = try s.load(fp, try s.imm(.add, xp, 4 * j));
    }
    var next: [1 + acts]V = undefined;
    next[0] = try s.imm(.add, trip, 1);
    inline for (0..acts) |v| {
        var total = acc[v];
        inline for (0..k) |j| {
            const low = try f.appendInst(body, fp, .{ .unary = .{ .op = .reinterpret, .value = try s.imm(.shl, words_in[j], 16) } });
            const high = try f.appendInst(body, fp, .{ .unary = .{ .op = .reinterpret, .value = try s.imm(.bit_and, words_in[j], 0xffff0000) } });
            total = try s.op(.add, total, try s.op(.mul, low, xs[v][2 * j]));
            total = try s.op(.add, total, try s.op(.mul, high, xs[v][2 * j + 1]));
        }
        next[1 + v] = try f.appendInst(body, fp, .{ .select = .{ .cond = active, .then = total, .@"else" = acc[v] } });
    }
    try f.setJump(body, header, &next);

    s.b = store;
    var result = acc;
    for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| {
        const m = try f.appendInst(store, u, .{ .iconst = mask });
        inline for (0..acts) |v| {
            const other = try f.appendCall(store, fp, "vulcan.gpu.shuffle_xor.f32", &.{ result[v], m });
            result[v] = try s.op(.add, result[v], other);
        }
    }
    const leader = try f.appendInst(store, flag, .{ .icmp = .{ .op = .eq, .lhs = lane, .rhs = try f.appendInst(store, u, .{ .iconst = 0 }) } });
    try f.appendIf(store, leader, .{ .target = write, .args = &.{} }, .{ .target = done, .args = &.{} });
    s.b = write;
    const out_row = try s.op(.add, row, first_out);
    inline for (0..acts) |v| {
        const at = if (v == 0) out_row else try s.op(.add, out_row, try s.imm(.mul, plane, v));
        try f.appendStore(write, result[v], try s.op(.add, out, try s.imm(.mul, at, 4)));
    }
    try f.setJump(write, done, &.{});
    f.setTerminator(done, .{ .ret = ir.function.Ret.none() });
}

/// The grouped Q8_0 row kernel for `acts` activations that follow each other in the input
/// buffer, `blocks * 36` bytes apart. Each result equals the single grouped kernel's. Result `v`
/// goes `v * plane` rows after the first.
pub fn buildQ8Many(f: *ir.function.Function, comptime acts: u32) E!void {
    return blockMany(f, acts, false);
}

/// `buildQ8Many` for the blocks of `packNibbles`.
pub fn buildQ4Many(f: *ir.function.Function, comptime acts: u32) E!void {
    return blockMany(f, acts, true);
}

fn blockMany(f: *ir.function.Function, comptime acts: u32, comptime nibbles: bool) E!void {
    const entry = try f.appendBlock();
    const header = try f.appendBlock();
    const body = try f.appendBlock();
    const store = try f.appendBlock();
    const write = try f.appendBlock();
    const done = try f.appendBlock();
    const p = try f.types.ptrGlobal();
    const u = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 32 } });
    const fp = try f.types.intern(.{ .float = .f32 });
    const flag = try f.types.intern(.bool);
    const int = try f.types.intern(.{ .int = .{ .signedness = .signed, .bits = 32 } });
    var s = Builder{ .f = f, .b = entry, .u = u, .fp = fp, .byte = try f.types.intern(.{ .int = .{ .signedness = .unsigned, .bits = 8 } }) };
    const out = try f.appendBlockParam(entry, p);
    const slab = try f.appendBlockParam(entry, p);
    const x = try f.appendBlockParam(entry, p);
    _ = try f.appendBlockParam(entry, p);
    _ = try f.appendBlockParam(entry, p);
    _ = try f.appendBlockParam(entry, p);
    const blocks = try f.appendBlockParam(entry, u);
    const rows = try f.appendBlockParam(entry, u);
    const offset = try f.appendBlockParam(entry, u);
    const first_out = try f.appendBlockParam(entry, u);
    const x_offset = try f.appendBlockParam(entry, u);
    const plane = try f.appendBlockParam(entry, u);
    const tid = try f.appendBlockParam(entry, u);
    try gpu.attrs.setBuiltin(f, tid, .global_id_x);
    try gpu.attrs.setLocalSize(f, .{ width, 1, 1 });
    const row = try s.imm(.shr, tid, 5);
    const start = try s.imm(.bit_and, tid, 31);
    const weights = try s.op(.add, slab, offset);
    const input = try s.op(.add, x, x_offset);
    const first = try s.op(.mul, blocks, row);
    const next = try s.imm(.mul, blocks, 36);
    const activation_scales = try s.op(.add, input, try s.imm(.mul, blocks, 32));
    const zero = try f.appendInst(entry, u, .{ .iconst = 0 });
    const z = try f.appendInst(entry, fp, .{ .fconst = 0 });
    const valid = try f.appendInst(entry, flag, .{ .icmp = .{ .op = .lt, .lhs = row, .rhs = rows } });
    var begin: [1 + acts]V = undefined;
    begin[0] = zero;
    for (begin[1..]) |*v| v.* = z;
    try f.appendIf(entry, valid, .{ .target = header, .args = &begin }, .{ .target = done, .args = &.{} });

    const cursor = try f.appendBlockParam(header, u);
    var acc: [acts]V = undefined;
    for (&acc) |*a| a.* = try f.appendBlockParam(header, fp);
    const more = try f.appendInst(header, flag, .{ .icmp = .{ .op = .lt, .lhs = cursor, .rhs = blocks } });
    try f.appendIf(header, more, .{ .target = body, .args = &.{} }, .{ .target = store, .args = &.{} });

    s.b = body;
    const lane_index = try s.op(.add, cursor, start);
    const active = try f.appendInst(body, flag, .{ .icmp = .{ .op = .lt, .lhs = lane_index, .rhs = blocks } });
    const j = try f.appendInst(body, u, .{ .select = .{ .cond = active, .then = lane_index, .@"else" = zero } });
    const index = try s.op(.add, first, j);
    const displacement = try s.op(.add, try s.imm(.mul, try s.imm(.shr, index, 5), lanes * (if (nibbles) nibble_block else packed_block)), try s.imm(.mul, try s.imm(.bit_and, index, 31), 4));
    const w = try s.op(.add, weights, displacement);
    try f.addAttr(.{ .value = w }, .{ .@"align" = 4 });
    const weight_scale = try s.load(fp, w);
    const xp = try s.op(.add, input, try s.imm(.mul, j, 4));
    try f.addAttr(.{ .value = xp }, .{ .@"align" = 4 });
    var dots: [acts]V = undefined;
    for (&dots) |*d| d.* = try f.appendInst(body, int, .{ .iconst = 0 });
    var pair: V = undefined;
    for (0..8) |k| {
        const a = if (nibbles) blk: {
            if (k % 2 == 0) pair = try s.load(int, try s.imm(.add, w, @intCast((k / 2 + 1) * lanes * 4)));
            break :blk try s.imm(.bit_and, if (k % 2 == 0) try s.imm(.shl, pair, 4) else pair, high_halves);
        } else try s.load(int, try s.imm(.add, w, @intCast((k + 1) * lanes * 4)));
        const lane_plane = if (k == 0) xp else try s.op(.add, xp, try s.imm(.mul, blocks, @intCast(k * 4)));
        inline for (0..acts) |v| {
            const at = if (v == 0) lane_plane else try s.op(.add, lane_plane, try s.imm(.mul, next, v));
            const b = try s.load(int, at);
            dots[v] = try f.appendCall(body, int, "vulcan.gpu.dp4a.s32", &.{ a, b, dots[v] });
        }
    }
    var jump: [1 + acts]V = undefined;
    jump[0] = try s.imm(.add, cursor, lanes);
    inline for (0..acts) |v| {
        const scale_at = try s.op(.add, if (v == 0) activation_scales else try s.op(.add, activation_scales, try s.imm(.mul, next, v)), try s.imm(.mul, j, 4));
        const d = try s.op(.mul, weight_scale, try s.load(fp, scale_at));
        const term = try s.op(.mul, d, try s.float(dots[v]));
        const contribution = try f.appendInst(body, fp, .{ .select = .{ .cond = active, .then = term, .@"else" = z } });
        jump[1 + v] = try s.op(.add, acc[v], contribution);
    }
    try f.setJump(body, header, &jump);

    s.b = store;
    var result = acc;
    for ([_]i64{ 16, 8, 4, 2, 1 }) |mask| {
        const m = try f.appendInst(store, u, .{ .iconst = mask });
        inline for (0..acts) |v| {
            const other = try f.appendCall(store, fp, "vulcan.gpu.shuffle_xor.f32", &.{ result[v], m });
            result[v] = try s.op(.add, result[v], other);
        }
    }
    const leader = try f.appendInst(store, flag, .{ .icmp = .{ .op = .eq, .lhs = start, .rhs = zero } });
    try f.appendIf(store, leader, .{ .target = write, .args = &.{} }, .{ .target = done, .args = &.{} });
    s.b = write;
    const out_row = try s.op(.add, row, first_out);
    inline for (0..acts) |v| {
        const at = if (v == 0) out_row else try s.op(.add, out_row, try s.imm(.mul, plane, v));
        try f.appendStore(write, result[v], try s.op(.add, out, try s.imm(.mul, at, 4)));
    }
    try f.setJump(write, done, &.{});
    f.setTerminator(done, .{ .ret = ir.function.Ret.none() });
}
