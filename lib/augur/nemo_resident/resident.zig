const std = @import("std");
const a = @import("anvil");
const ir = @import("vulcan-ir");
const g = @import("gdp_ir.zig");
const dot = @import("../gpu_dot.zig");
const loader = @import("../nemo_loader.zig");
const dq = @import("../dense_quant.zig");
const c = @import("chain.zig");
const fixed = @import("fixed.zig");
const Share = @import("share.zig").Share;
const Range = @import("share.zig").Range;
const L = g.Layout;
const X = g.X;
const d = g.dim;
const F = ir.function.Function;
const large = g.proj - 96;
fn qbytes(rows: usize, cols: usize) usize {
    return rows * cols / 32 * 36;
}
const small = qbytes(large, d);
const output = small + 96 * d * 2;
pub const mixer_bytes = output + qbytes(d, g.values);
const down = 512 * d * 2;
const up = down + qbytes(768, d);
const w1 = up + qbytes(d, 768);
const w2 = w1 + qbytes(4096, d);
pub const moe_bytes = w2 + qbytes(d, 4096);
const T = @import("augur-weights").Tensor;

/// The form of the output head on the device. It is the last matrix in its buffer, so only the
/// size of the buffer depends on it.
pub const Head = enum {
    bf16,
    q8,

    pub fn of(t: T) error{Shape}!Head {
        if (t.rank() != 2 or t.dims[0] != vocab or t.dims[1] != d) return error.Shape;
        return switch (t.quant) {
            .bf16 => .bf16,
            .q8_0 => .q8,
            else => error.Shape,
        };
    }

    fn bytes(self: Head) usize {
        return switch (self) {
            .bf16 => vocab * d * 2,
            .q8 => qbytes(vocab, d),
        };
    }
};
const vocab = 262144;

/// How the dense matrices of the main model are on the device. The matrices of the indexer and
/// of the drafting head are always `q8`.
pub const Format = enum { q8, q4 };

/// A record of the main model. Its bytes in `kept` are the same in each `Format`.
const Record = struct {
    size: usize,
    n: usize,
    kept: [2]usize,

    /// Device bytes before `at` of a record with four bit matrices.
    fn before(r: Record, at: usize) usize {
        const same = std.math.clamp(at, r.kept[0], r.kept[1]) - r.kept[0];
        return same + (at - same) / dot.packed_block * dot.nibble_block;
    }
};
const mixers = Record{ .size = mixer_bytes, .n = 32, .kept = .{ small, output } };
const tail = [_]Record{
    .{ .size = moe_bytes, .n = 28, .kept = .{ 0, down } },
    .{ .size = dense_bytes, .n = 4, .kept = .{ 0, 0 } },
    .{ .size = sparse_bytes, .n = 8, .kept = .{ ik_offset, wo_offset } },
};

fn recordBytes(format: Format, r: Record) usize {
    return if (format == .q4) r.before(r.size) else r.size;
}
pub fn mixerBytes(format: Format) usize {
    return recordBytes(format, mixers);
}
pub fn moeBytes(format: Format) usize {
    return recordBytes(format, tail[0]);
}

/// Whether a matrix has four bit codes. Commands and records use the offsets of `Format.q8` in the
/// whole model.
fn fourBit(format: Format, moe: bool, offset: usize) bool {
    if (format == .q8) return false;
    var left = offset;
    for (if (moe) &tail else &[_]Record{mixers}) |r| {
        const at = left % r.size;
        if (left < r.n * r.size) return at < r.kept[0] or at >= r.kept[1];
        left -= r.n * r.size;
    }
    return false;
}

/// The place of a matrix in the weights of a device that holds `share`.
fn place(format: Format, share: Share, moe: bool, offset: usize) error{Shape}!usize {
    const records: []const Record = if (moe) &tail else &.{mixers};
    const held: []const Range = if (moe) &.{ share.moe, share.dense, share.sparse } else &.{share.gdp};
    var left = offset;
    var sum: usize = 0;
    for (records, held) |r, range| {
        const size = recordBytes(format, r);
        if (left < r.n * r.size) {
            const i = left / r.size;
            const at = left % r.size;
            if (!range.has(i)) return error.Shape;
            return sum + (i - range.from) * size + if (format == .q4) r.before(at) else at;
        }
        left -= r.n * r.size;
        sum += range.len() * size;
    }
    return if (moe and share.last) sum + left else error.Shape;
}
const Writer = struct {
    bytes: []u8,
    meta: []f32,
    at: usize = 0,
    at_meta: usize = 0,
    format: Format = .q8,
    fn main(s: *Writer, t: T) !void {
        if (s.format == .q8) return s.append(t, true);
        const rows = t.dims[0];
        const cols = t.dims[1];
        const len = rows * cols / 32 * dot.nibble_block;
        if (t.rank() != 2 or s.at + len > s.bytes.len or cols % 32 != 0 or rows * cols % 1024 != 0) return error.Shape;
        const out = s.bytes[s.at..][0..len];
        if (t.quant == .q8_0) {
            if (t.data.len != rows * dq.rowBytes(cols)) return error.Shape;
            try dot.packNibbles(out, t.data);
        } else if (t.quant == .bf16) {
            var block: [34 * 32]u8 = undefined;
            if (t.data.len != rows * cols * 2) return error.Shape;
            for (0..rows * cols / 1024) |b| {
                try dq.quantizeRow4(&block, t.data[b * 2048 ..][0..2048]);
                try dot.packNibbles(out[b * 640 ..][0..640], &block);
            }
        } else return error.Quant;
        s.at += len;
    }
    fn append(s: *Writer, t: T, q: bool) !void {
        const rows = t.dims[0];
        const cols = t.dims[1];
        const len = if (q) qbytes(rows, cols) else rows * cols * 2;
        if (t.rank() != 2 or s.at + len > s.bytes.len or cols % 32 != 0 or rows * cols % 1024 != 0) return error.Shape;
        const out = s.bytes[s.at..][0..len];
        if (q) {
            if (t.quant == .q8_0) {
                if (t.data.len != rows * dq.rowBytes(cols)) return error.Shape;
                dot.packQ8(out, t.data);
            } else if (t.quant == .bf16) {
                var block: [34 * 32]u8 = undefined;
                if (t.data.len != rows * cols * 2) return error.Shape;
                for (0..rows * cols / 1024) |b| {
                    try dq.quantizeRow(&block, t.data[b * 2048 ..][0..2048]);
                    dot.packQ8(out[b * 1152 ..][0..1152], &block);
                }
            } else return error.Quant;
        } else {
            if (t.quant != .bf16 or len != t.data.len) return error.Shape;
            @memcpy(out, t.data);
        }
        s.at += len;
    }
    fn vec(s: *Writer, v: []const f32) !void {
        if (s.at_meta + v.len > s.meta.len) return error.Shape;
        @memcpy(s.meta[s.at_meta..][0..v.len], v);
        s.at_meta += v.len;
    }
};
pub fn packMixer(w: loader.GdpWeights, format: Format, b: []u8, m: []f32) !void {
    var s = Writer{ .bytes = b, .meta = m, .format = format };
    for ([_]T{ w.wq, w.wk, w.wv, w.wo_gate }) |t| try s.main(t);
    if (s.at != (if (format == .q4) mixers.before(small) else small)) return error.Shape;
    try s.append(w.w_decay, false);
    try s.append(w.w_beta, false);
    try s.main(w.wo);
    for ([_][]const f32{ w.attention_norm, w.q_conv, w.k_conv, w.v_conv, w.a_log, w.dt_bias, w.o_norm, &w.connection.read, &w.connection.write, &w.connection.retention }) |v| try s.vec(v);
    if (s.at != recordBytes(format, mixers) or s.at_meta != g.meta) return error.Shape;
}
pub fn packMoe(w: loader.MoeWeights, format: Format, b: []u8, m: []f32) !void {
    var s = Writer{ .bytes = b, .meta = m, .format = format };
    try s.append(w.gate, false);
    for ([_]T{ w.down_proj, w.up_proj, w.shared_w1, w.shared_w2 }) |t| try s.main(t);
    for ([_][]const f32{ w.router_biases, w.shortcut_pre_norm, &w.shortcut_reader, w.ffn_norm, &w.connection.read, &w.connection.write, &w.connection.retention, w.routed_norm }) |v| try s.vec(v);
    if (s.at != recordBytes(format, tail[0]) or s.at_meta != X.count) return error.Shape;
}
const Group = @import("group.zig").Group;
/// Anvil keeps this many parameter blocks per kernel in one submission.
const max_repeats = 8;
const Kind = enum { read, norm, gate, write, conv, recur, bf, q8, quant, shortcut, post, ffnorm, rank, order, activation, latent, combine, dense_act, dense_write, maxima, winner, query_norm, cache, index_score, pick, attention_scores, softmax, values_sum, advance, single_norm, row_conv, row_recur };
fn id(k: Kind, n: usize) usize {
    if (k == .q8 and n == 3) return count - 1;
    const j: usize = @backingInt(k);
    return if (j < 4) j else if (j < 8) (if (n > g.window_banks) @as(usize, 3) else n) * 4 + (j - 4) else j + 8;
}
const count = std.enums.values(Kind).len + 9;
/// The last programs are `buildQ4Many`, and only a plan of `Format.q4` compiles them.
const total = count + nibble_widths.len;
const nibble_widths = [_]usize{ 1, 2, 3, g.unroll };
fn nibbleId(n: usize) usize {
    return count + @min(n, nibble_widths.len) - 1;
}
fn emit(f: *F, comptime k: Kind, comptime n: usize) !void {
    switch (k) {
        .row_conv => try g.mixer(f, .conv, 1, true),
        .row_recur => try g.mixer(f, .recur, 1, true),
        .q8 => try dot.buildQ8Many(f, n),
        .bf => try dot.buildBf16Many(f, 4, n),
        .read, .norm, .gate, .write, .conv, .recur => try g.build(f, @field(g.Stage, @tagName(k)), n),
        else => try g.extra(f, @field(g.Extra, @tagName(k))),
    }
}
pub const Programs = struct {
    f: [total]F = undefined,
    pub fn init(alloc: std.mem.Allocator) !Programs {
        @setEvalBranchQuota(100000);
        var p: Programs = undefined;
        var made: [total]bool = @splat(false);
        errdefer for (&p.f, made) |*f, ok| {
            if (ok) f.deinit();
        };
        inline for ([_]usize{ 1, 2, g.unroll }) |n| inline for (std.enums.values(Kind)) |k| {
            const j = comptime id(k, n);
            if (comptime n == 1 or (@backingInt(k) >= 4 and @backingInt(k) < 8)) {
                p.f[j] = F.init(alloc);
                emit(&p.f[j], k, n) catch |e| {
                    p.f[j].deinit();
                    return e;
                };
                made[j] = true;
            }
        };
        p.f[count - 1] = F.init(alloc);
        made[count - 1] = true;
        try emit(&p.f[count - 1], .q8, 3);
        inline for (nibble_widths, count..) |n, j| {
            p.f[j] = F.init(alloc);
            made[j] = true;
            try dot.buildQ4Many(&p.f[j], n);
        }
        return p;
    }
    pub fn deinit(p: *Programs) void {
        for (&p.f) |*f| f.deinit();
    }
};
const Cmd = struct { k: Kind, x: usize, y: usize, args: [6]u32, moe: bool, fixed: ?fixed.Op = null, at: ?usize = null };
fn programs(format: Format) usize {
    return if (format == .q4) total else count;
}
fn kernelOf(format: Format, cmd: *const Cmd, n: usize) usize {
    return if (cmd.k == .q8 and fourBit(format, cmd.moe, cmd.args[2])) nibbleId(n) else id(cmd.k, n);
}
pub const Batch = struct {
    independent: bool = false,
    tiles: ?*Products = null,
    is_gdp: bool = false,
    head: Head = .bf16,
    n: usize,
    layer: usize,
    slot: usize,
    cmd: [96]Cmd = undefined,
    len: usize = 0,
    fn op(b: *Batch, k: Kind, warps: usize, ys: usize, moe: bool, bases: [4]u32) void {
        b.cmd[b.len] = .{ .k = k, .x = warps, .y = ys, .moe = moe, .args = .{ @intCast(if (moe) b.slot * X.count * 4 else b.layer * g.meta * 4), bases[0], bases[1], bases[2], bases[3], 0 } };
        b.len += 1;
    }
    /// Repeats a recurrent kernel over the window. Later runs continue in the bank of the first.
    fn recurrent(b: *Batch, k: Kind, warps: usize, bases: [4]u32) void {
        if (b.independent) return b.op(if (k == .conv) .row_conv else .row_recur, warps, b.n, false, .{ @intCast(2 * b.layer), 0, 0, 0 });
        if (b.n <= g.window_banks) return b.op(k, warps, 1, false, bases);
        var first: usize = 0;
        while (first < b.n) : (first += g.unroll) {
            const from = if (first == 0) bases[0] else bases[1];
            b.op(k, warps, 1, false, .{ from, bases[1], @intCast(@min(b.n - first, g.unroll)), @intCast(first) });
        }
    }
    fn extra(b: *Batch, k: Kind, warps: usize, offset: usize) void {
        b.op(k, warps, b.n, true, .{ @intCast(offset), 0, 0, 0 });
    }
    fn dotCmd(b: *Batch, moe: bool, q: bool, rows: usize, cols: usize, offset: usize, src: usize, dest: usize, stride: usize) void {
        if (q) b.op(.quant, cols / 32, b.n, moe, .{ @intCast(src), @intCast(cols / 32), 0, 0 });
        const step = if (q) cols / 32 * 36 else cols * 4;
        var first: usize = 0;
        while (first < b.n) : (first += g.unroll) {
            b.cmd[b.len] = .{ .k = if (q) .q8 else .bf, .x = rows / 2, .y = 1, .moe = moe, .args = .{ @intCast(if (q) cols / 32 else cols / 2), @intCast(rows), @intCast(offset + if (moe) b.slot * moe_bytes else b.layer * mixer_bytes), @intCast(dest + first * stride), @intCast((if (q) 4 * X.q else 4 * src) + first * step), @intCast(stride) } };
            b.len += 1;
        }
    }
    pub fn draftBegin(b: *Batch) void {
        b.op(.single_norm, 96, 1, true, .{ g.Layout.activated, L.mixed, 0, 0 });
        b.op(.single_norm, 96, 1, true, .{ g.Layout.activated + d, L.mixed + d, d, 0 });
        b.dotCmd(true, true, d, 2 * d, moe_bytes, L.mixed, 0, d);
        b.slot = 0;
        b.route();
    }
    pub fn draftEnd(b: *Batch) void {
        b.combine();
        b.greedy();
    }
    pub fn route(b: *Batch) void {
        b.extra(.shortcut, 96, 0);
        b.extra(.ffnorm, 96, X.shortcut);
        b.dotCmd(true, false, 512, d, 0, L.x, X.logits, 512);
        b.extra(.rank, 512, 0);
        b.extra(.order, 10, 0);
        b.dotCmd(true, true, 768, d, down, L.x, X.packet, 788);
    }
    pub fn mixer(b: *Batch, bases: [4]u32) void {
        b.op(.read, 96, b.n, false, bases);
        b.op(.norm, 96, b.n, false, bases);
        b.dotCmd(false, true, large, d, 0, L.x, L.projections, g.proj);
        b.dotCmd(false, false, 96, d, small, L.x, L.projections + large, g.proj);
        b.recurrent(.conv, g.channels / 128, bases);
        b.recurrent(.recur, g.values, bases);
        b.op(.gate, 24, b.n, false, bases);
        b.dotCmd(false, true, d, g.values, output, L.normed, L.update, d);
        b.op(.write, 96, b.n, false, bases);
    }
    pub fn advance(b: *Batch) void {
        b.extra(.advance, 288, 0);
    }
    pub fn shared(b: *Batch) void {
        b.extra(.post, 96, 0);
        b.extra(.ffnorm, 96, X.ffn);
        b.dotCmd(true, true, 4096, d, w1, L.x, X.hidden, 4096);
        b.extra(.activation, 128, 0);
        b.dotCmd(true, true, d, 4096, w2, X.hidden, X.shared, d);
    }
    /// The outputs of the routed experts on the device, for the packet of the last route.
    pub fn fixedExperts(b: *Batch) void {
        for ([_]fixed.Op{ .quant, .up, .activate, .down }) |step| b.fixedOp(step);
    }
    pub fn fixedOp(b: *Batch, step: fixed.Op) void {
        const size = fixed.grid(step);
        b.op(.read, size[0], size[1] * b.n, true, .{ @intCast(b.slot), 0, 0, 0 });
        b.cmd[b.len - 1].args[0] = 0;
        b.cmd[b.len - 1].fixed = step;
    }
    pub fn combine(b: *Batch) void {
        b.extra(.latent, 24, 0);
        b.dotCmd(true, true, d, 768, up, L.x, L.update, d);
        b.extra(.combine, 96, 0);
    }
    pub fn dense(b: *Batch, index: usize) void {
        const start = b.len;
        const slot = b.slot;
        b.slot = 0;
        b.extra(.post, 96, 0);
        b.extra(.ffnorm, 96, X.ffn);
        b.dotCmd(true, true, 12288, d, 0, L.x, X.hidden, 12288);
        b.extra(.dense_act, 384, 0);
        b.dotCmd(true, true, d, 12288, dense_bytes / 2, X.hidden, L.update, d);
        b.extra(.dense_write, 96, 0);
        b.rebase(start, dense_start + index * dense_bytes, 28 * X.count + index * X.count);
        b.slot = slot;
    }
    fn rebase(b: *Batch, start: usize, bytes: usize, meta: usize) void {
        for (b.cmd[start..b.len]) |*opx| {
            if (opx.k == .bf or opx.k == .q8) opx.args[2] += @intCast(bytes) else opx.args[0] = @intCast(meta * 4);
        }
    }
    pub fn scores(b: *Batch) void {
        b.finalNorm();
        b.dotCmd(true, b.head == .q8, vocab, d, head_start, L.x, X.head, vocab);
    }
    fn finalNorm(b: *Batch) void {
        const start = b.len;
        b.extra(.shortcut, 96, 0);
        b.extra(.ffnorm, 96, X.shortcut);
        b.rebase(start, head_start, 32 * X.count);
    }
    /// The vocabulary scores of the last position, after `finalNorm`.
    fn lastScores(b: *Batch, row: usize) void {
        b.dotCmd(true, b.head == .q8, vocab, d, head_start, L.x + row * d, X.head, vocab);
    }
    pub fn greedy(b: *Batch) void {
        const start = b.len;
        const slot = b.slot;
        b.slot = 0;
        b.extra(.shortcut, 96, 0);
        b.extra(.ffnorm, 96, X.shortcut);
        b.dotCmd(true, b.head == .q8, vocab, d, 0, L.x, X.head, vocab);
        b.extra(.maxima, 1024, 0);
        b.extra(.winner, 1, 0);
        b.rebase(start, head_start, 32 * X.count);
        b.slot = slot;
    }
    pub fn sparse(b: *Batch, index: usize, start_pos: usize, cache_offset: usize) !void {
        const positions = if (b.independent) @as(usize, 1) else b.n;
        if (b.n < 1 or b.n > g.width or start_pos > g.S.window - positions or index >= 8) return error.Full;
        const S = g.S;
        const first = b.len;
        const slot = b.slot;
        b.slot = 0;
        defer b.slot = slot;
        const select = start_pos + positions > 2048;
        const limit = std.mem.alignForward(usize, start_pos + positions, 32);
        const args = [4]u32{ @intCast(start_pos), @intCast(cache_offset), @intCast(limit), if (b.independent) 2 else @intFromBool(select) };
        b.extra(.shortcut, 96, 0);
        b.extra(.ffnorm, 96, X.shortcut);
        b.dotCmd(true, true, 4608, d, 0, L.x, S.qkv, 4608);
        b.dotCmd(true, false, 128, d, ik_offset, L.x, S.raw, 128);
        b.op(.cache, 4, b.n, true, args);
        if (select) {
            b.dotCmd(true, false, 4, d, iw_offset, L.x, S.iw, 4);
            b.extra(.query_norm, 96, 0);
            b.dotCmd(true, true, 512, d, iq_offset, S.qin, S.iq, 512);
            b.op(.index_score, limit, b.n, true, args);
            b.op(.pick, 1, b.n, true, args);
        }
        b.op(.attention_scores, limit * 16, b.n, true, args);
        b.op(.softmax, 16, b.n, true, args);
        b.op(.values_sum, 4096, b.n, true, args);
        b.dotCmd(true, true, d, 4096, wo_offset, S.out, L.update, d);
        b.op(.write, 96, b.n, true, args);
        b.rebase(first, tail_end + index * sparse_bytes, 33 * X.count + index * sparse_meta);
    }
};

const Buf = a.Buffer(f32);
const Bytes = a.Buffer(u8);
const Long = g.Long;
const Op = Long.Op;
pub const scratch_bytes = mixer_bytes + dense_bytes;
pub const Products = struct {
    gw: Bytes,
    ew: Bytes,
    session: a.Session,
    kernels: [std.enums.values(Op).len]a.Kernel = undefined,
    quant: a.Kernel,
    fn address(moe: bool, offset: usize) u32 {
        comptime std.debug.assert(dense_bytes >= moe_bytes + sparse_bytes);
        if (!moe) return @intCast(offset % mixer_bytes);
        if (offset >= tail_end) return @intCast(moe_bytes + (offset - tail_end) % sparse_bytes);
        if (offset >= dense_start) return @intCast((offset - dense_start) % dense_bytes);
        return @intCast(offset % moe_bytes);
    }
    pub fn prepare(self: *Products, p: *Plan, gdp: bool, layer: usize, is_dense: bool, routed: bool, slot: usize) !void {
        if (gdp) try self.mixer(p, layer) else try self.sparse(p, layer);
        if (is_dense) try self.dense(p, slot);
        if (routed) try self.moeWeights(p, slot);
    }
    pub fn prepareShared(self: *Products, p: *Plan, i: usize) !void {
        const at = i * moe_bytes;
        try self.packMatrix(p, true, at + w1, 4096, d);
        try self.packMatrix(p, true, at + w2, d, 4096);
    }
    pub fn mixer(self: *Products, p: *Plan, i: usize) !void {
        try self.packMatrix(p, false, i * mixer_bytes, large, d);
        try self.packMatrix(p, false, i * mixer_bytes + output, d, g.values);
    }
    pub fn moeWeights(self: *Products, p: *Plan, i: usize) !void {
        const at = i * moe_bytes;
        try self.packMatrix(p, true, at + down, 768, d);
        try self.packMatrix(p, true, at + up, d, 768);
        try self.packMatrix(p, true, at + w1, 4096, d);
        try self.packMatrix(p, true, at + w2, d, 4096);
    }
    fn dense(self: *Products, p: *Plan, i: usize) !void {
        const at = dense_start + i * dense_bytes;
        try self.packMatrix(p, true, at, 12288, d);
        try self.packMatrix(p, true, at + dense_bytes / 2, d, 12288);
    }
    pub fn sparse(self: *Products, p: *Plan, i: usize) !void {
        const at = tail_end + i * sparse_bytes;
        try self.packMatrix(p, true, at, 4608, d);
        try self.packMatrix(p, true, at + iq_offset, 512, d);
        try self.packMatrix(p, true, at + wo_offset, d, 4096);
    }
    fn packMatrix(self: *Products, p: *Plan, moe: bool, offset: usize, rows: usize, cols: usize) !void {
        const dst = if (moe) self.ew else self.gw;
        const src = if (moe) p.ew else p.gw;
        const v = [_]u32{ @intCast(try place(p.format, p.share, moe, offset)), @intCast(cols / 32), @intCast(rows), address(moe, offset) / 4, 0 };
        var args: [8]a.Argument = undefined;
        args[0] = dst.argument();
        args[1] = src.argument();
        args[2] = src.argument();
        for (args[3..], &v) |*arg, *x| arg.* = a.Argument.value(u32, x);
        const launch = [_]a.Launch{.{ .kernel = &self.kernels[@backingInt(if (fourBit(p.format, moe, offset)) Op.pack_nibbles else Op.pack)], .grid = try a.Dim3.init(@intCast(cols / 128), @intCast(rows / 8), 1), .arguments = &args }};
        try self.session.submitAlongside(&launch, null);
    }

    pub fn init(p: *Plan, alloc: std.mem.Allocator) !Products {
        const session = p.session;
        var q = F.init(alloc);
        defer q.deinit();
        try g.extra(&q, .quant_tile);
        var gw = try session.createBuffer(u8, mixer_bytes, .device_local);
        errdefer gw.deinit(session) catch {};
        var ew = try session.createBuffer(u8, dense_bytes, .device_local);
        errdefer ew.deinit(session) catch {};
        var self = Products{ .gw = gw, .ew = ew, .session = session, .quant = try session.compile(&q) };
        errdefer self.quant.deinit(session) catch {};
        var made: usize = 0;
        errdefer for (self.kernels[0..made]) |*k| k.deinit(session) catch {};
        inline for (std.enums.values(Op)) |op| {
            var f = F.init(alloc);
            defer f.deinit();
            try Long.build(&f, op);
            self.kernels[made] = try session.compile(&f);
            made += 1;
        }
        return self;
    }
    pub fn prove(self: *Products, p: *Plan) !void {
        const first = p.share.gdp.from;
        try self.packMatrix(p, false, first * mixer_bytes, 8, 128);
        if (p.format == .q4) try self.packMatrix(p, false, first * mixer_bytes + small, 8, 128);
        var b = Batch{ .n = Long.tile, .layer = first, .slot = 0 };
        b.dotCmd(false, true, 8, 128, 0, L.x, L.update, 8);
        p.wide = self;
        defer p.wide = null;
        try p.submit(&b, null);
    }
    pub fn deinit(self: *Products) void {
        self.ew.deinit(self.session) catch unreachable;
        self.gw.deinit(self.session) catch unreachable;
        for (&self.kernels) |*k| k.deinit(self.session) catch unreachable;
        self.quant.deinit(self.session) catch unreachable;
    }
};
/// Elements of the buffers of a plan.
const Sizes = struct {
    work: usize,
    state: usize,
    gm: usize,
    em: usize,
    gw: usize,
    ew: usize,

    fn of(share: Share, head: Head, format: Format) Sizes {
        var ew = if (share.last) head_start - mtpw + head.bytes() else 0;
        for (tail, [_]Range{ share.moe, share.dense, share.sparse }) |r, range| ew += range.len() * recordBytes(format, r);
        return .{
            .work = X.size,
            .state = stateWords(share),
            .gm = 32 * g.meta,
            .em = mtpm + 3 * X.count + sparse_meta,
            .gw = share.gdp.len() * mixerBytes(format),
            .ew = ew,
        };
    }
};

/// Values that a conversation keeps on a device: four banks per GDP layer, then the caches. The
/// check of the programs uses one cache also where no layer does.
pub fn stateWords(share: Share) usize {
    const caches: usize = @max(1, share.sparse.len() + @intFromBool(share.last));
    return 4 * share.gdp.len() * g.version + caches * g.S.cache_len;
}

/// The place of a cache in the state of the whole model. The drafting head has the last one.
pub fn cacheOffset(i: usize) usize {
    return 32 * 4 * g.version + i * g.S.cache_len;
}

/// Device memory of a plan for `states` conversations: the weights, and all the rest.
pub fn planBytes(share: Share, states: usize, head: Head, format: Format) struct { weights: usize, other: usize } {
    const s = Sizes.of(share, head, format);
    return .{ .weights = s.gw + s.ew, .other = 4 * (s.work + s.gm + s.em + states * s.state) };
}

pub const Plan = struct {
    fn reserve(session: a.Session, comptime Element: type, n: usize) !a.Buffer(Element) {
        return session.createBuffer(Element, n, .device_local) catch |err| switch (err) {
            error.DeviceFailure, error.OutOfMemory => error.ResidentCapacity,
            else => err,
        };
    }
    /// Added to the offsets of banks and caches in the state of the whole model. They wrap.
    bank_base: u32 = 0,
    cache_base: u32 = 0,
    independent: bool = false,
    session: a.Session,
    wide: ?*Products = null,
    fixed: ?*fixed.Fixed = null,
    work: Buf,
    state: Buf,
    gm: Buf,
    em: Buf,
    gw: Bytes,
    ew: Bytes,
    format: Format = .q8,
    /// Those of `buildQ4Many` are only there in `Format.q4`.
    kernels: [total]a.Kernel = undefined,
    slots: [32]c.Slots = @splat(.{}),
    share: Share,
    sparse_len: [8]usize = @splat(0),
    pending: [8]usize = @splat(0),
    sparse_ready: [8]bool = @splat(false),
    tail_loaded: bool = false,
    head: Head = .bf16,
    loaded: [32]bool = @splat(false),
    loaded_moe: [28]bool = @splat(false),
    pub fn init(session: a.Session, p: *Programs, share: Share) !Plan {
        return initSlots(session, p, share, 1, .bf16, .q8);
    }
    pub fn initSlots(session: a.Session, p: *Programs, share: Share, slots_n: usize, head: Head, format: Format) !Plan {
        const sizes = Sizes.of(share, head, format);
        var work = try reserve(session, f32, sizes.work);
        errdefer work.deinit(session) catch {};
        var state = try reserve(session, f32, slots_n * sizes.state);
        errdefer state.deinit(session) catch {};
        var gm = try reserve(session, f32, sizes.gm);
        errdefer gm.deinit(session) catch {};
        var em = try reserve(session, f32, sizes.em);
        errdefer em.deinit(session) catch {};
        var gw = try reserve(session, u8, sizes.gw);
        errdefer gw.deinit(session) catch {};
        var ew = try reserve(session, u8, sizes.ew);
        errdefer ew.deinit(session) catch {};
        var self = Plan{ .session = session, .work = work, .state = state, .gm = gm, .em = em, .gw = gw, .ew = ew, .share = share, .head = head, .format = format };
        self.seat(0);
        var made: usize = 0;
        errdefer for (self.kernels[0..made]) |*k| k.deinit(session) catch {};
        const n = programs(format);
        for (p.f[0..n], self.kernels[0..n]) |*f, *k| {
            k.* = try session.compile(f);
            made += 1;
        }
        return self;
    }
    /// Makes the plan use the state of one conversation.
    pub fn seat(p: *Plan, index: usize) void {
        const start = index * stateWords(p.share);
        const caches = start + 4 * p.share.gdp.len() * g.version;
        p.bank_base = @as(u32, @intCast(start)) -% @as(u32, @intCast(p.share.gdp.from * 4 * g.version));
        p.cache_base = @as(u32, @intCast(caches)) -% @as(u32, @intCast(cacheOffset(p.share.sparse.from)));
    }
    /// The place of a bank in the buffer of states.
    pub fn bankAt(p: *const Plan, layer: usize, bank: usize) usize {
        return p.bank_base +% @as(u32, @intCast((layer * 4 + bank) * g.version));
    }
    pub fn cacheAt(p: *const Plan, i: usize) usize {
        return p.cache_base +% @as(u32, @intCast(cacheOffset(i)));
    }
    // Use a spare state bank and one work group per program.
    fn probe(format: Format, share: Share, n: usize, seen: *[total]bool) !Batch {
        var b = Batch{ .n = n, .layer = 0, .slot = 0 };
        var banks: [4]u32 = undefined;
        for (&banks, 0..) |*bank, i| bank.* = @intCast((share.gdp.from * 4 + i) * g.version);
        b.mixer(banks);
        if (n == 1) {
            b.op(.row_conv, 1, 1, false, @splat(0));
            b.op(.row_recur, 1, 1, false, @splat(0));
            b.route();
            b.shared();
            b.combine();
            b.dense(0);
            b.greedy();
            b.advance();
            b.op(.single_norm, 1, 1, true, .{ L.activated, L.mixed, 0, 0 });
            try b.sparse(0, 2048, cacheOffset(share.sparse.from));
        }
        // The indexer brings the eight bit programs of the wider batches.
        if (n > 1 and format == .q4) try b.sparse(0, 2048, cacheOffset(share.sparse.from));
        const cmds = b.cmd[0..b.len];
        b.len = 0;
        for (cmds) |cmd| {
            const i = kernelOf(format, &cmd, n);
            if (seen[i]) continue;
            seen[i] = true;
            b.cmd[b.len] = cmd;
            b.cmd[b.len].x = 1;
            b.cmd[b.len].y = 1;
            // Every device has weights there, also when it does not hold this matrix.
            b.cmd[b.len].at = 0;
            b.len += 1;
        }
        return b;
    }
    pub fn heldOf(p: *const Plan, slot: usize) ?*const [512]bool {
        return if (p.fixed) |own| &own.held[slot] else null;
    }
    pub fn prove(p: *Plan) !void {
        const bank = [_]u32{ 0, g.version };
        try p.work.upload(p.session, g.records, @ptrCast(bank[0..]));
        var seen: [total]bool = @splat(false);
        for ([_]usize{ 1, 2, g.unroll, 3 }) |n| {
            const batch = try probe(p.format, p.share, n, &seen);
            try p.submit(&batch, null);
        }
        if (p.fixed != null) {
            var b = Batch{ .n = 1, .layer = 0, .slot = 0 };
            b.fixedExperts();
            b.fixedOp(.gather);
            try p.submit(&b, null);
        }
    }

    test "Nemo resident placement checks every program once" {
        for (std.enums.values(Format)) |format| {
            var seen: [total]bool = @splat(false);
            var found: usize = 0;
            for ([_]usize{ 1, 2, g.unroll, 3 }) |n| found += (try probe(format, .whole, n, &seen)).len;
            try std.testing.expectEqual(programs(format), found);
        }
    }

    pub fn deinit(p: *Plan) void {
        for (p.kernels[0..programs(p.format)]) |*k| k.deinit(p.session) catch unreachable;
        inline for (.{ "work", "state", "gm", "em", "gw", "ew" }) |key| @field(p, key).deinit(p.session) catch unreachable;
    }
    pub fn mtpLoad(p: *Plan, w: *const loader.MtpWeights, alloc: std.mem.Allocator) !void {
        const drafts = try place(p.format, p.share, true, mtpw);
        const con = loader.Connection{ .read = .{ 100, -100, -100 }, .write = .{ 0, -100, -100 }, .retention = @splat(100) };
        var sw = w.sparse;
        sw.connection = con;
        var mw = w.moe;
        mw.connection = con;
        mw.shortcut_reader = con.read;
        const buf = try alloc.alloc(u8, moe_bytes);
        defer alloc.free(buf);
        const m = try alloc.alloc(f32, sparse_meta);
        defer alloc.free(m);
        try packMoe(mw, .q8, buf, m);
        try p.ew.upload(p.session, drafts, buf);
        try p.em.upload(p.session, mtpm, m[0..X.count]);
        try packSparse(sw, .q8, buf, m);
        try p.ew.upload(p.session, drafts + moe_bytes, buf[0..sparse_bytes]);
        try p.em.upload(p.session, mtpm + X.count, m);
        try p.ew.upload(p.session, drafts + moe_bytes + sparse_bytes, try packLinear(w.linear, buf));
        @memcpy(m[0..d], w.norm_e);
        @memcpy(m[d .. 2 * d], w.norm_h);
        try p.em.upload(p.session, mtpm + X.count + sparse_meta, m[0..X.count]);
        @memcpy(m[X.shortcut..][0..d], w.norm);
        @memcpy(m[X.shortcut + d ..][0..3], &con.read);
        try p.em.upload(p.session, mtpm + 2 * X.count + sparse_meta, m[0..X.count]);
    }
    pub fn mtpSubmit(p: *Plan, b: *Batch, task: ?a.Session.Alongside) !void {
        for (b.cmd[0..b.len]) |*op| {
            if (op.k == .bf or op.k == .q8) {
                const x = op.args[2];
                op.args[2] = @intCast(if (x == head_start) head_start else if (x >= tail_end) mtpw + moe_bytes + (x - tail_end) else if (x == 2 * moe_bytes) mtpw + moe_bytes + sparse_bytes else mtpw + x);
            } else {
                const index = op.args[0] / 4;
                op.args[0] = @intCast(4 * (mtpm + @as(usize, if (index == 33 * X.count) X.count else if (index == 32 * X.count) 2 * X.count + sparse_meta else if (index == X.count) X.count + sparse_meta else 0)));
            }
        }
        try p.submit(b, task);
    }
    pub fn loadSparse(p: *Plan, index: usize, w: loader.SparseWeights, alloc: std.mem.Allocator) !void {
        if (!p.share.sparse.has(index)) return error.Shape;
        p.sparse_ready[index] = false;
        const b = try alloc.alloc(u8, recordBytes(p.format, tail[2]));
        defer alloc.free(b);
        const m = try alloc.alloc(f32, sparse_meta);
        defer alloc.free(m);
        try packSparse(w, p.format, b, m);
        try p.ew.upload(p.session, try place(p.format, p.share, true, tail_end + index * sparse_bytes), b);
        try p.em.upload(p.session, 33 * X.count + index * sparse_meta, m);
        p.sparse_len[index] = 0;
        p.sparse_ready[index] = true;
    }
    pub fn sparseOverlap(p: *Plan, n: usize, index: usize, slot: usize, group: *Group) !void {
        if (index >= 8 or !p.sparse_ready[index] or p.pending[index] != 0 or !p.hasMoe(slot)) return error.Shape;
        var b = Batch{ .n = n, .layer = 0, .slot = slot };
        try b.sparse(index, p.sparse_len[index], cacheOffset(index));
        b.shared();
        if (group.on_device) b.fixedExperts();
        try p.submitBeside(&b, group);
        p.pending[index] = n;
    }
    pub fn keepSparse(p: *Plan, index: usize, k: usize) !void {
        if (index >= 8 or p.pending[index] == 0 or k > p.pending[index]) return error.BadPrefix;
        p.sparse_len[index] += k;
        p.pending[index] = 0;
    }
    pub fn loadTail(p: *Plan, alloc: std.mem.Allocator, model: *const loader.NemoModel) !void {
        const buf = try alloc.alloc(u8, recordBytes(p.format, tail[1]));
        defer alloc.free(buf);
        var m: [X.count]f32 = undefined;
        if (model.dense.len != 4 or try Head.of(model.output) != p.head) return error.Shape;
        for (p.share.dense.from..p.share.dense.to) |i| {
            try packDense(model.dense[i], p.format, buf, &m);
            try p.ew.upload(p.session, try place(p.format, p.share, true, dense_start + dense_bytes * i), buf);
            try p.em.upload(p.session, (28 + i) * X.count, &m);
        }
        p.tail_loaded = true;
        if (!p.share.last) return;
        errdefer p.tail_loaded = false;
        try packHead(model, &m);
        try p.loadHead(alloc, model.output);
        try p.em.upload(p.session, 32 * X.count, &m);
    }
    fn loadHead(p: *Plan, alloc: std.mem.Allocator, t: T) !void {
        const start = try place(p.format, p.share, true, head_start);
        if (p.head == .bf16) {
            if (t.data.len != p.head.bytes()) return error.Shape;
            return p.ew.upload(p.session, start, t.data);
        }
        // Packed in parts, because the whole of it takes 0.84 GiB.
        const rows = 4096;
        const buf = try alloc.alloc(u8, qbytes(rows, d));
        defer alloc.free(buf);
        const size = rows * dq.rowBytes(d);
        if (t.data.len != vocab / rows * size) return error.Shape;
        for (0..vocab / rows) |i| {
            const part: T = .{ .name = t.name, .dims = &.{ rows, d }, .quant = t.quant, .data = t.data[i * size ..][0..size] };
            try p.ew.upload(p.session, start + i * buf.len, try packLinear(part, buf));
        }
    }
    pub fn denseStep(p: *Plan, n: usize, layer: usize, index: usize, hidden: bool, ids: ?[]u32) !void {
        if (!p.tail_loaded or !p.share.dense.has(index) or !p.hasMixer(layer) or (ids != null and (ids.?.len != n or index != 3))) return error.Shape;
        var b = Batch{ .n = n, .layer = layer, .slot = 0, .head = p.head };
        b.mixer(try p.slots[layer].begin(n, layer));
        errdefer p.slots[layer].pending = 0;
        b.dense(index);
        if (ids != null) b.greedy() else if (hidden and index == 3) b.finalNorm();
        try p.submit(&b, null);
        if (ids) |out| try p.work.download(p.session, X.ids, @ptrCast(out));
    }
    pub fn scoreLast(p: *Plan, n: usize) !void {
        if (n == 0 or n > g.width or !p.tail_loaded or !p.share.last) return error.Shape;
        var b = Batch{ .n = 1, .layer = 0, .slot = 0, .head = p.head };
        b.lastScores(n - 1);
        try p.submit(&b, null);
    }
    pub fn loadMixer(p: *Plan, i: usize, b: []const u8, m: []const f32, initial: []const f32) !void {
        if (!p.share.gdp.has(i) or b.len != mixerBytes(p.format) or m.len != g.meta or initial.len != g.version) return error.Shape;
        p.loaded[i] = false;
        try p.gw.upload(p.session, try place(p.format, p.share, false, i * mixer_bytes), b);
        try p.gm.upload(p.session, i * g.meta, m);
        try p.state.upload(p.session, p.bankAt(i, 0), initial);
        p.slots[i] = .{};
        p.loaded[i] = true;
    }
    pub fn loadMoe(p: *Plan, i: usize, b: []const u8, m: []const f32) !void {
        if (!p.share.moe.has(i) or b.len != moeBytes(p.format) or m.len != X.count) return error.Shape;
        p.loaded_moe[i] = false;
        try p.ew.upload(p.session, try place(p.format, p.share, true, i * moe_bytes), b);
        try p.em.upload(p.session, i * X.count, m);
        p.loaded_moe[i] = true;
    }
    fn hasMixer(p: *const Plan, i: usize) bool {
        return p.share.gdp.has(i) and p.loaded[i];
    }
    fn hasMoe(p: *const Plan, i: usize) bool {
        return p.share.moe.has(i) and p.loaded_moe[i];
    }
    pub fn submit(p: *Plan, b: *const Batch, task: ?a.Session.Alongside) !void {
        if (b.n == 0 or b.n > g.width or b.len == 0 or b.len > b.cmd.len) return error.Shape;
        var launches: [a.Session.max_ordered]a.Launch = undefined;
        var args: [a.Session.max_ordered][12]a.Argument = undefined;
        var values: [a.Session.max_ordered][5]u32 = undefined;
        var input: [a.Session.max_ordered][6]u32 = undefined;
        const wide = if (b.n == Long.tile or b.independent) p.wide else null;
        var used: [total]u8 = @splat(0);
        var i: usize = 0;
        for (b.cmd[0..b.len]) |*cmd| {
            if (cmd.fixed) |step| {
                const own = p.fixed orelse return error.Shape;
                if (i == launches.len) {
                    if (task != null) return error.Shape;
                    try p.session.submitAlongside(launches[0..i], null);
                    used = @splat(0);
                    i = 0;
                }
                const aa = &args[i];
                aa[0..3].* = .{ p.work.argument(), own.weights.argument(), own.scratch.argument() };
                input[i] = cmd.args;
                for (aa[3..8], input[i][0..5]) |*arg, *v| arg.* = a.Argument.value(u32, v);
                launches[i] = .{ .kernel = &own.kernels[@backingInt(step)], .grid = try a.Dim3.init(@intCast(cmd.x), @intCast(cmd.y), 1), .arguments = aa[0..8] };
                i += 1;
                continue;
            }
            const width = if (p.independent and (cmd.k == .bf or cmd.k == .q8)) g.unroll else b.n;
            const kernel = kernelOf(p.format, cmd, width);
            if (wide != null and cmd.k == .q8 and cmd.args[4] != 4 * X.q) continue;
            if (i == launches.len or used[kernel] == max_repeats) {
                if (task != null) return error.Shape;
                try p.session.submitAlongside(launches[0..i], null);
                used = @splat(0);
                i = 0;
            }
            used[kernel] += 1;
            const aa = &args[i];
            aa[0] = p.work.argument();
            const mat = cmd.k == .bf or cmd.k == .q8;
            aa[1] = if (mat) (if (cmd.moe) p.ew else p.gw).argument() else (if (cmd.moe) p.em else p.gm).argument();
            aa[2] = if (mat) p.work.argument() else p.state.argument();
            const start: usize = if (cmd.k == .q8) 6 else 3;
            for (aa[3..start]) |*arg| arg.* = aa[0];
            const scalars: usize = if (!mat or (cmd.k == .bf and width == 1)) 5 else 6;
            input[i] = cmd.args;
            if (mat) input[i][2] = @intCast(cmd.at orelse try place(p.format, p.share, cmd.moe, cmd.args[2]));
            if (!b.independent) switch (cmd.k) {
                .conv, .recur => {
                    input[i][1] +%= p.bank_base;
                    input[i][2] +%= p.bank_base;
                    if (b.n == 2) input[i][3] +%= p.bank_base;
                },
                .cache, .index_score, .attention_scores, .values_sum => input[i][2] +%= p.cache_base,
                else => {},
            };
            for (aa[start..][0..scalars], input[i][0..scalars]) |*arg, *v| arg.* = a.Argument.value(u32, v);
            launches[i] = .{ .kernel = &p.kernels[kernel], .grid = try a.Dim3.init(@intCast(cmd.x), @intCast(cmd.y), 1), .arguments = aa[0 .. start + scalars] };
            if (wide) |products| {
                if (cmd.k == .quant) launches[i].kernel = &products.quant;
                if (cmd.k == .q8) {
                    aa[1] = (if (cmd.moe) products.ew else products.gw).argument();
                    values[i] = .{ Products.address(cmd.moe, cmd.args[2]), cmd.args[0], cmd.args[1], cmd.args[3], cmd.args[5] };
                    for (aa[3..8], &values[i]) |*arg, *v| arg.* = a.Argument.value(u32, v);
                    launches[i] = .{ .kernel = &products.kernels[@backingInt(Op.dense)], .grid = try a.Dim3.init(@intCast(cmd.x / 4), 1, 1), .arguments = aa[0..8] };
                }
            }
            i += 1;
        }
        if (i != 0) try p.session.submitAlongside(launches[0..i], task);
    }
    const Beside = struct {
        plan: *Plan,
        batch: *const Batch,
        err: ?anyerror = null,
        fn run(ctx: *anyopaque) void {
            const s: *Beside = @ptrCast(@alignCast(ctx));
            s.runBatch() catch |err| {
                s.err = err;
            };
        }
        fn runBatch(s: *Beside) !void {
            if (s.batch.tiles) |tiles| {
                if (s.batch.is_gdp) try tiles.mixer(s.plan, s.batch.layer) else try tiles.sparse(s.plan, s.batch.layer);
                try tiles.prepareShared(s.plan, s.batch.slot);
                s.plan.wide = tiles;
            }
            defer s.plan.wide = null;
            s.plan.submit(s.batch, null) catch |err| {
                s.err = err;
            };
        }
    };
    /// Runs the batch and the experts of `group` at the same time.
    pub fn submitBeside(p: *Plan, b: *const Batch, group: *Group) !void {
        if (b.n <= g.unroll and b.tiles == null) return p.submit(b, group.task());
        // A long batch needs several submissions, so the caller drives the device while the pool works.
        var beside = Beside{ .plan = p, .batch = b };
        group.during = .{ .ctx = &beside, .run = Beside.run };
        defer group.during = null;
        const task = group.task();
        task.run(task.ctx);
        if (beside.err) |err| return err;
    }
    // After the first route, a consecutive GDP/MoE pair needs two compute submissions.
    pub fn route(p: *Plan, n: usize, slot: usize, packet: []f32) !void {
        if (n < 1 or n > g.width or !p.hasMoe(slot) or packet.len != n * 788) return error.Shape;
        var b = Batch{ .n = n, .layer = 0, .slot = slot };
        b.route();
        try p.submit(&b, null);
        try p.work.download(p.session, X.packet, packet);
    }
    pub fn overlap(p: *Plan, n: usize, layer: usize, slot: usize, group: *Group) !void {
        if (!p.hasMixer(layer) or !p.hasMoe(slot)) return error.Shape;
        var b = Batch{ .n = n, .layer = layer, .slot = slot };
        b.mixer(try p.slots[layer].begin(n, layer));
        errdefer p.slots[layer].pending = 0;
        b.shared();
        if (group.on_device) b.fixedExperts();
        try p.submitBeside(&b, group);
    }
    /// `add_fixed` adds the experts on the device to `sums`, which has the others.
    pub fn finish(p: *Plan, n: usize, slot: usize, sums: []const f32, add_fixed: bool, next: ?usize, next_packet: []f32) !void {
        if (n < 1 or n > g.width or !p.hasMoe(slot) or sums.len != n * 768) return error.Shape;
        var b = Batch{ .n = n, .layer = 0, .slot = slot };
        if (add_fixed) b.fixedOp(.gather);
        b.combine();
        if (next) |k| {
            if (!p.hasMoe(k) or next_packet.len != n * 788) return error.Shape;
            b.slot = k;
            b.route();
        }
        try p.work.upload(p.session, X.sum, sums);
        try p.submit(&b, null);
        if (next != null) try p.work.download(p.session, X.packet, next_packet);
    }
};
pub const dense_bytes = qbytes(12288, d) * 2;
pub const dense_start = moe_bytes * 28;
/// The eight sparse layers come after the dense ones, then the drafting head and the output head.
pub const tail_end = dense_start + 4 * dense_bytes;
pub fn packLinear(t: T, buf: []u8) ![]const u8 {
    var w = Writer{ .bytes = buf, .meta = &.{} };
    try w.append(t, true);
    return buf[0..w.at];
}
pub fn packDense(w: loader.DenseWeights, format: Format, b: []u8, m: []f32) !void {
    @memset(m, 0);
    var s = Writer{ .bytes = b, .meta = m, .format = format, .at_meta = X.ffn };
    try s.main(w.w1);
    try s.main(w.w2);
    for ([_][]const f32{ w.ffn_norm, &w.connection.read, &w.connection.write, &w.connection.retention }) |v| try s.vec(v);
    if (s.at != recordBytes(format, tail[1]) or s.at_meta != X.routed) return error.Shape;
}
pub fn packHead(model: *const loader.NemoModel, m: []f32) !void {
    @memset(m, 0);
    var s = Writer{ .bytes = &.{}, .meta = m, .at_meta = X.shortcut };
    try s.vec(model.norm);
    try s.vec(&model.readout_logit);
}

const ik_offset = qbytes(4608, d);
const iw_offset = ik_offset + 128 * d * 2;
const iq_offset = iw_offset + 4 * d * 2;
const wo_offset = iq_offset + qbytes(512, d);
pub const sparse_bytes = wo_offset + qbytes(d, 4096);
pub const sparse_meta = g.meta + g.S.meta_len;
pub fn packSparse(w: loader.SparseWeights, format: Format, b: []u8, m: []f32) !void {
    @memset(m, 0);
    var s = Writer{ .bytes = b, .meta = m, .format = format, .at_meta = X.shortcut };
    for ([_]T{ w.wq, w.wk, w.wv }) |t| try s.main(t);
    try s.append(w.indexer.wk, false);
    try s.append(w.indexer.weights_proj, false);
    try s.append(w.indexer.wq_b, true);
    try s.main(w.wo);
    try s.vec(w.attention_norm);
    try s.vec(&w.connection.read);
    s.at_meta = g.meta - 9;
    try s.vec(&w.connection.read);
    try s.vec(&w.connection.write);
    try s.vec(&w.connection.retention);
    s.at_meta = g.S.qw;
    for ([_][]const f32{ w.indexer.q_input_norm_weight, w.indexer.q_input_norm_bias, w.indexer.k_norm_weight, w.indexer.k_norm_bias }) |v| try s.vec(v);
    if (s.at != recordBytes(format, tail[2]) or s.at_meta != g.S.meta_len) return error.Shape;
}
const mtpw = tail_end + 8 * sparse_bytes;
pub const head_start = mtpw + moe_bytes + sparse_bytes + qbytes(d, 2 * d);
const mtpm = 33 * X.count + 8 * sparse_meta;
pub const mtpCache = cacheOffset(8);

test {
    _ = Plan;
}

test "Nemo resident output head in eight bits reads quantized inputs and changes one size" {
    var plain = Batch{ .n = 9, .layer = 0, .slot = 3 };
    var small_head = Batch{ .n = 9, .layer = 0, .slot = 3, .head = .q8 };
    plain.greedy();
    small_head.greedy();
    try std.testing.expectEqual(plain.len + 1, small_head.len);
    var heads: usize = 0;
    for (small_head.cmd[0..small_head.len]) |cmd| {
        try std.testing.expect(cmd.k != .bf);
        if (cmd.k == .quant) try std.testing.expectEqual(9, cmd.y);
        if (cmd.k != .q8) continue;
        // Eight positions fit in one launch, and the ninth takes another.
        try std.testing.expectEqual(head_start, cmd.args[2]);
        try std.testing.expectEqual(X.head + heads * g.unroll * vocab, cmd.args[3]);
        try std.testing.expectEqual(4 * X.q + heads * g.unroll * d / 32 * 36, cmd.args[4]);
        heads += 1;
    }
    try std.testing.expectEqual(2, heads);

    const one = planBytes(.whole, 8, .bf16, .q8);
    const other = planBytes(.whole, 8, .q8, .q8);
    try std.testing.expectEqual(one.other, other.other);
    try std.testing.expectEqual(vocab * d * 2 - vocab * d / 32 * 36, one.weights - other.weights);
    try std.testing.expect(head_start % 16 == 0 and head_start + Head.bytes(.bf16) < std.math.maxInt(u32));
}

test "Nemo resident sparse selection starts after position 2048" {
    for ([_]usize{ 2047, 2048, 4096, 8190 }) |start| {
        var b = Batch{ .n = if (start == 8190) 2 else 1, .layer = 0, .slot = 0 };
        try b.sparse(0, start, mtpCache);
        var picked = false;
        for (b.cmd[0..b.len]) |op| if (op.k == .pick) {
            picked = true;
            try std.testing.expectEqual(1, op.x);
            try std.testing.expectEqual(b.n, op.y);
            try std.testing.expectEqual(std.mem.alignForward(usize, start + b.n, 32), op.args[3]);
        };
        try std.testing.expectEqual(start >= 2048, picked);
        b.shared();
        try std.testing.expect(b.len <= 32);
    }
    var b = Batch{ .n = 2, .layer = 0, .slot = 0 };
    try std.testing.expectError(error.Full, b.sparse(0, 8191, mtpCache));
}

test "Nemo resident long block kernels lower without spills" {
    const alloc = std.testing.allocator;
    inline for ([_]Kind{ .row_conv, .row_recur, .cache, .index_score, .pick, .attention_scores, .softmax, .values_sum }) |kind| {
        var f = F.init(alloc);
        defer f.deinit();
        try emit(&f, kind, 1);
        var k = try a.nvidia.compileOffline(alloc, &f);
        defer k.deinit(alloc);
        try std.testing.expectEqual(0, k.launch.local_bytes);
    }
    inline for (std.enums.values(Op)) |op| {
        var f = F.init(alloc);
        defer f.deinit();
        try Long.build(&f, op);
        var k = try a.nvidia.compileOffline(alloc, &f);
        defer k.deinit(alloc);
        try std.testing.expectEqual(0, k.launch.local_bytes);
        if (op == .dense or op == .up or op == .down) try std.testing.expectEqual(1024, k.launch.shared_bytes);
    }
    var f = F.init(alloc);
    defer f.deinit();
    try g.extra(&f, .quant_tile);
    var k = try a.nvidia.compileOffline(alloc, &f);
    defer k.deinit(alloc);
    try std.testing.expectEqual(0, k.launch.local_bytes);
    try std.testing.expect(total + std.enums.values(Op).len + 1 <= 64);
}

test "Nemo resident Q8 products share offsets for narrow and wide batches" {
    for ([_]usize{ 1, 2, 3, 5, 8, Long.tile }) |n| {
        var batch = Batch{ .n = n, .layer = 0, .slot = 0 };
        try batch.sparse(7, 2049, mtpCache);
        var products: usize = 0;
        const offsets = [_]usize{ 0, iq_offset, wo_offset };
        for (batch.cmd[0..batch.len]) |cmd| {
            if (cmd.k != .q8 or cmd.args[4] != 4 * X.q) continue;
            try std.testing.expectEqual(tail_end + 7 * sparse_bytes + offsets[products], cmd.args[2]);
            try std.testing.expectEqual(cmd.args[1], cmd.x * 2);
            products += 1;
        }
        try std.testing.expectEqual(3, products);
    }
    try std.testing.expectEqual(32, Long.tile);
    try std.testing.expect(Long.max_tiles * Long.tile <= std.math.maxInt(u16));
}

test "Nemo resident layer scratch offsets preserve all matrix boundaries" {
    try std.testing.expectEqual(output, Products.address(false, 31 * mixer_bytes + output));
    try std.testing.expectEqual(moe_bytes + wo_offset, Products.address(true, tail_end + 7 * sparse_bytes + wo_offset));
    try std.testing.expectEqual(dense_bytes / 2, Products.address(true, dense_start + 3 * dense_bytes + dense_bytes / 2));
    try std.testing.expectEqual(w2, Products.address(true, 27 * moe_bytes + w2));
    try std.testing.expect(dense_bytes >= moe_bytes + sparse_bytes);
}

test "Nemo resident four bit layout packs the main matrices and keeps the others" {
    const saved = 32 * rebate(mixer_bytes - 96 * d * 2) + 28 * rebate(moe_bytes - down) + 4 * rebate(dense_bytes) + 8 * rebate(sparse_bytes - (wo_offset - ik_offset));
    const eight = planBytes(.whole, 8, .bf16, .q8);
    const four = planBytes(.whole, 8, .bf16, .q4);
    try std.testing.expectEqual(eight.other, four.other);
    try std.testing.expectEqual(saved, eight.weights - four.weights);

    const spots = [_]struct { bool, usize, usize, bool }{
        .{ false, 0, 0, true },
        .{ false, small, small / 36 * 20, false },
        .{ false, mixer_bytes, mixerBytes(.q4), true },
        .{ true, 0, 0, false },
        .{ true, down, down, true },
        .{ true, dense_start, 28 * moeBytes(.q4), true },
    };
    for (spots) |s| {
        try std.testing.expectEqual(s[2], try place(.q4, .whole, s[0], s[1]));
        try std.testing.expectEqual(s[3], fourBit(.q4, s[0], s[1]));
    }
    for ([_]usize{ ik_offset, iw_offset, iq_offset }) |at| try std.testing.expect(!fourBit(.q4, true, tail_end + 7 * sparse_bytes + at));
    try std.testing.expect(fourBit(.q4, true, tail_end + 7 * sparse_bytes + wo_offset));
    for ([_]usize{ mtpw + down, mtpw + moe_bytes, head_start }) |at| try std.testing.expect(!fourBit(.q4, true, at));
    try std.testing.expectEqual(head_start - mtpw, try place(.q4, .whole, true, head_start) - try place(.q4, .whole, true, mtpw));
    for ([_]usize{ 0, dense_start, tail_end, head_start }) |at| try std.testing.expectEqual(at, try place(.q8, .whole, true, at));
}

test "two shares hold the weights and the state of the whole model once" {
    const parts = [_]Share{
        .{ .steps = .{ .to = 5 }, .gdp = .{ .to = 3 }, .moe = .{}, .dense = .{ .to = 2 }, .sparse = .{}, .last = false },
        .{ .steps = .{ .from = 5, .to = 72 }, .gdp = .{ .from = 3, .to = 32 }, .moe = .{ .to = 28 }, .dense = .{ .from = 2, .to = 4 }, .sparse = .{ .to = 8 }, .last = true },
    };
    for (std.enums.values(Format)) |format| {
        const all = planBytes(.whole, 1, .q8, format);
        const low = planBytes(parts[0], 1, .q8, format);
        const high = planBytes(parts[1], 1, .q8, format);
        try std.testing.expectEqual(all.weights, low.weights + high.weights);
        try std.testing.expectEqual(0, try place(format, parts[1], false, 3 * mixer_bytes));
        try std.testing.expectEqual(28 * moeBytes(format), try place(format, parts[1], true, dense_start + 2 * dense_bytes));
        try std.testing.expectEqual(high.weights - 29 * mixerBytes(format) - Head.bytes(.q8), try place(format, parts[1], true, head_start));
        try std.testing.expectError(error.Shape, place(format, parts[0], false, 3 * mixer_bytes));
        try std.testing.expectError(error.Shape, place(format, parts[0], true, 0));
        try std.testing.expectError(error.Shape, place(format, parts[0], true, head_start));
        try std.testing.expectError(error.Shape, place(format, parts[1], true, dense_start));
    }
    // The first share has one spare cache.
    try std.testing.expectEqual(stateWords(.whole) + g.S.cache_len, stateWords(parts[0]) + stateWords(parts[1]));

    var plan: Plan = undefined;
    plan.share = parts[1];
    const size = stateWords(parts[1]);
    plan.seat(2);
    try std.testing.expectEqual(2 * size, plan.bankAt(3, 0));
    try std.testing.expectEqual(2 * size + 29 * 4 * g.version, plan.cacheAt(0));
    try std.testing.expectEqual(3 * size - g.S.cache_len, plan.cacheAt(8));
    plan.share = .whole;
    plan.seat(1);
    try std.testing.expectEqual(plan.bank_base, plan.cache_base);
    try std.testing.expectEqual(stateWords(.whole) + mtpCache, plan.cacheAt(8));
}

fn rebate(bytes: usize) usize {
    return bytes / 36 * 16;
}
