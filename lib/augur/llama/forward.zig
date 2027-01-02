//! One pass of a dense decoder over a list of rows. A row is one token of one chat at one
//! position. The rows of a pass can be a block of a prompt, one token for each of several chats,
//! or one token: the code is the same.
//!
//! Every matrix product goes through `gemv`. The code here reads the weights directly only for
//! the embedding row and for the norms. A pass allocates nothing: a state owns the buffers of
//! its rows.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv = @import("../gemv.zig");
const vector = @import("../vector.zig");
const Context = @import("../Context.zig").Context;
const config_mod = @import("Config.zig");
const Rope = @import("Rope.zig");
const Weights = @import("Weights.zig").Weights;

const Config = config_mod.Config;
const Tensor = augur_weights.Tensor;
const Vec = vector.Vec;
const lanes = vector.lanes;

pub const Error = augur_weights.Error || error{ Full, MissingTensor, WrongShape, OutOfMemory };

/// How the keys and values of a chat are kept. A bf16 is the top half of an f32, rounded to
/// nearest even when the value goes in.
pub const KvFormat = enum { f32, bf16 };

/// Most rows of one pass when the caller does not say.
pub const default_rows = 64;

/// Keys that one tile of scores holds.
const key_block = 64;

/// One table of row views: `mut[r]` and `view[r]` are the same memory.
const Table = struct {
    mut: [][]f32,
    view: [][]const f32,

    fn init(gpa: std.mem.Allocator, memory: []f32, rows: usize, width: usize) error{OutOfMemory}!Table {
        const mut = try gpa.alloc([]f32, rows);
        errdefer gpa.free(mut);
        const view = try gpa.alloc([]const f32, rows);
        for (mut, view, 0..) |*m, *v, r| {
            m.* = memory[r * width ..][0..width];
            v.* = m.*;
        }
        return .{ .mut = mut, .view = view };
    }

    fn free(self: Table, gpa: std.mem.Allocator) void {
        gpa.free(self.view);
        gpa.free(self.mut);
    }
};

/// The buffers of the rows of a pass.
const Rows = struct {
    max: usize,
    memory: []f32,
    x: Table,
    h: Table,
    q: Table,
    k: Table,
    v: Table,
    att: Table,
    o: Table,
    gate: Table,
    up: Table,
    cos: []f32,
    sin: []f32,
    freqs: []f32,
    scratch: []f32,
    batch: gemv.BatchScratch,
    /// The outputs and inputs of the head, for the rows that want logits.
    head_out: [][]f32,
    head_in: [][]const f32,

    fn init(gpa: std.mem.Allocator, exec: *const Context, config: *const Config, max: usize) error{OutOfMemory}!Rows {
        const hidden: usize = config.hidden;
        const q_width = config.qWidth();
        const kv_width = config.kvWidth();
        const ffn: usize = config.ffn;
        const half: usize = config.head_dim / 2;
        const total = max * (3 * hidden + 2 * q_width + 2 * kv_width + 2 * ffn + 2 * half);
        const memory = try gpa.alloc(f32, total + config.head_dim / 2);
        errdefer gpa.free(memory);
        var at: usize = 0;
        const take = struct {
            fn run(buffer: []f32, cursor: *usize, n: usize) []f32 {
                defer cursor.* += n;
                return buffer[cursor.*..][0..n];
            }
        }.run;
        const x = try Table.init(gpa, take(memory, &at, max * hidden), max, hidden);
        errdefer x.free(gpa);
        const h = try Table.init(gpa, take(memory, &at, max * hidden), max, hidden);
        errdefer h.free(gpa);
        const o = try Table.init(gpa, take(memory, &at, max * hidden), max, hidden);
        errdefer o.free(gpa);
        const q = try Table.init(gpa, take(memory, &at, max * q_width), max, q_width);
        errdefer q.free(gpa);
        const att = try Table.init(gpa, take(memory, &at, max * q_width), max, q_width);
        errdefer att.free(gpa);
        const k = try Table.init(gpa, take(memory, &at, max * kv_width), max, kv_width);
        errdefer k.free(gpa);
        const v = try Table.init(gpa, take(memory, &at, max * kv_width), max, kv_width);
        errdefer v.free(gpa);
        const gate = try Table.init(gpa, take(memory, &at, max * ffn), max, ffn);
        errdefer gate.free(gpa);
        const up = try Table.init(gpa, take(memory, &at, max * ffn), max, ffn);
        errdefer up.free(gpa);
        const cos = take(memory, &at, max * half);
        const sin = take(memory, &at, max * half);
        const freqs = take(memory, &at, half);
        const widest = @max(hidden, @max(q_width, ffn));
        const scratch = try gpa.alloc(f32, gemv.scratchLen(exec, widest));
        errdefer gpa.free(scratch);
        const batch = try gemv.BatchScratch.alloc(gpa, exec, max, widest);
        errdefer batch.free(gpa);
        const head_out = try gpa.alloc([]f32, max);
        errdefer gpa.free(head_out);
        const head_in = try gpa.alloc([]const f32, max);
        return .{
            .max = max,
            .memory = memory,
            .x = x,
            .h = h,
            .q = q,
            .k = k,
            .v = v,
            .att = att,
            .o = o,
            .gate = gate,
            .up = up,
            .cos = cos,
            .sin = sin,
            .freqs = freqs,
            .scratch = scratch,
            .batch = batch,
            .head_out = head_out,
            .head_in = head_in,
        };
    }

    fn free(self: Rows, gpa: std.mem.Allocator) void {
        gpa.free(self.head_in);
        gpa.free(self.head_out);
        self.batch.free(gpa);
        gpa.free(self.scratch);
        inline for (.{ "x", "h", "q", "k", "v", "att", "o", "gate", "up" }) |name| @field(self, name).free(gpa);
        gpa.free(self.memory);
    }
};

/// The chat that a row belongs to: its keys and values, and the scores of its last token.
pub const State = struct {
    gpa: std.mem.Allocator,
    config: Config,
    window: usize,
    /// Tokens whose keys and values are in the cache.
    len: usize,
    format: KvFormat,
    /// `[layer][kv head][position][head_dim]`. Only the pair of the format has room.
    keys: []f32,
    values: []f32,
    keys16: []u16,
    values16: []u16,
    logits: []f32,
    rows: Rows,

    /// `window` positions and `max_rows` rows in one pass. The state keeps the width of the
    /// pool that `exec` has now, so it must not run on a wider one.
    pub fn alloc(
        gpa: std.mem.Allocator,
        exec: *const Context,
        config: *const Config,
        weights: *const Weights,
        window: usize,
        format: KvFormat,
        max_rows: usize,
    ) Error!State {
        if (window == 0 or max_rows == 0) return error.Malformed;
        const per_layer = std.math.mul(usize, config.kvWidth(), window) catch return error.Malformed;
        const total = std.math.mul(usize, per_layer, config.layers) catch return error.Malformed;
        const wide: usize = if (format == .f32) total else 0;
        const narrow: usize = if (format == .bf16) total else 0;
        const keys = try gpa.alloc(f32, wide);
        errdefer gpa.free(keys);
        const values = try gpa.alloc(f32, wide);
        errdefer gpa.free(values);
        const keys16 = try gpa.alloc(u16, narrow);
        errdefer gpa.free(keys16);
        const values16 = try gpa.alloc(u16, narrow);
        errdefer gpa.free(values16);
        const logits = try gpa.alloc(f32, config.vocab);
        errdefer gpa.free(logits);
        @memset(logits, 0);
        var rows = try Rows.init(gpa, exec, config, max_rows);
        errdefer rows.free(gpa);
        Rope.frequencies(rows.freqs, config, weights.rope_factors);
        return .{
            .gpa = gpa,
            .config = config.*,
            .window = window,
            .len = 0,
            .format = format,
            .keys = keys,
            .values = values,
            .keys16 = keys16,
            .values16 = values16,
            .logits = logits,
            .rows = rows,
        };
    }

    pub fn free(self: *State) void {
        self.rows.free(self.gpa);
        self.gpa.free(self.logits);
        self.gpa.free(self.values16);
        self.gpa.free(self.keys16);
        self.gpa.free(self.values);
        self.gpa.free(self.keys);
        self.* = undefined;
    }

    pub fn reset(self: *State) void {
        self.len = 0;
    }

    pub fn setOptions(self: *State, options: gemv.Options) void {
        self.rows.batch.options = options;
    }

    /// Makes this state hold what `other` holds. Both need the same shape and this one needs
    /// room for all of the positions of the other.
    pub fn copyFrom(self: *State, other: *const State) void {
        std.debug.assert(other.len <= self.window and self.format == other.format);
        self.len = other.len;
        @memcpy(self.logits, other.logits);
        const per_head_src = other.window * self.config.head_dim;
        const per_head_dst = self.window * self.config.head_dim;
        const heads = self.config.layers * self.config.kv_heads;
        const used = other.len * self.config.head_dim;
        for (0..heads) |i| {
            switch (self.format) {
                .f32 => {
                    @memcpy(self.keys[i * per_head_dst ..][0..used], other.keys[i * per_head_src ..][0..used]);
                    @memcpy(self.values[i * per_head_dst ..][0..used], other.values[i * per_head_src ..][0..used]);
                },
                .bf16 => {
                    @memcpy(self.keys16[i * per_head_dst ..][0..used], other.keys16[i * per_head_src ..][0..used]);
                    @memcpy(self.values16[i * per_head_dst ..][0..used], other.values16[i * per_head_src ..][0..used]);
                },
            }
        }
    }
};

/// A place in the pass where a caller can look at the residual stream of every row.
pub const Stage = enum { embedded, attention, block, normalized };

pub const Probe = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, stage: Stage, layer: usize, rows: []const Row, x: []const []const f32) void,
};

pub const Row = struct {
    state: *State,
    token: u32,
    /// The position of the token in its chat. It is the number of tokens the chat had before.
    pos: u32,
    /// Whether the pass writes the scores of the next token into `state.logits`.
    logits: bool,
};

fn rms(out: []f32, x: []const f32, w: []const f32, eps: f32) void {
    const mean = vector.sumSquares(x) / @as(f32, @floatFromInt(x.len));
    const scale = 1.0 / @sqrt(mean + eps);
    var i: usize = 0;
    while (i + lanes <= x.len) : (i += lanes) {
        const a: Vec = x[i..][0..lanes].*;
        const b: Vec = w[i..][0..lanes].*;
        out[i..][0..lanes].* = a * @as(Vec, @splat(scale)) * b;
    }
    while (i < x.len) : (i += 1) out[i] = x[i] * scale * w[i];
}

fn addBias(table: Table, n: usize, bias: []const f32) void {
    for (table.mut[0..n]) |row| for (row, bias) |*v, b| {
        v.* += b;
    };
}

fn addInto(x: Table, y: Table, n: usize) void {
    for (x.mut[0..n], y.view[0..n]) |row, add| {
        var i: usize = 0;
        while (i + lanes <= row.len) : (i += lanes) {
            const a: Vec = row[i..][0..lanes].*;
            const b: Vec = add[i..][0..lanes].*;
            row[i..][0..lanes].* = a + b;
        }
        while (i < row.len) : (i += 1) row[i] += add[i];
    }
}

/// The product of each matrix with the rows of its input. One row takes the path of a single
/// vector.
fn project(exec: *const Context, rows: *Rows, n: usize, items: []const Project) Error!void {
    if (n == 1) {
        var list: [6]gemv.Projection = undefined;
        for (items, list[0..items.len]) |item, *to| to.* = .{ .out = item.out.mut[0], .tensor = item.tensor, .x = item.in.view[0] };
        return gemv.projectMany(exec, list[0..items.len], rows.scratch);
    }
    var list: [6]gemv.BatchProjection = undefined;
    for (items, list[0..items.len]) |item, *to| to.* = .{ .outs = item.out.mut[0..n], .tensor = item.tensor, .xs = item.in.view[0..n] };
    return gemv.projectBlocks(exec, list[0..items.len], rows.batch);
}

const Project = struct { tensor: Tensor, out: Table, in: Table };

fn bf16Round(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((bits >> 16) | 0x40);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

/// Eight or sixteen values of a key or a value row, as f32.
inline fn loadVec(comptime T: type, p: [*]const T) Vec {
    if (T == f32) return @as(*align(1) const Vec, @ptrCast(p)).*;
    const narrow = @as(*align(1) const @Vector(lanes, u16), @ptrCast(p)).*;
    const wide: @Vector(lanes, u32) = narrow;
    return @bitCast(wide << @as(@Vector(lanes, u32), @splat(16)));
}

inline fn loadOne(comptime T: type, p: [*]const T) f32 {
    if (T == f32) return p[0];
    return @bitCast(@as(u32, p[0]) << 16);
}

fn dotKey(comptime T: type, q: []const f32, k: [*]const T) f32 {
    var sum: Vec = @splat(0);
    var i: usize = 0;
    while (i + lanes <= q.len) : (i += lanes) {
        const a: Vec = q[i..][0..lanes].*;
        sum = @mulAdd(Vec, a, loadVec(T, k + i), sum);
    }
    var total = @reduce(.Add, sum);
    while (i < q.len) : (i += 1) total += q[i] * loadOne(T, k + i);
    return total;
}

fn addValue(comptime T: type, acc: []f32, p: f32, v: [*]const T) void {
    const weight: Vec = @splat(p);
    var i: usize = 0;
    while (i + lanes <= acc.len) : (i += lanes) {
        const a: Vec = acc[i..][0..lanes].*;
        acc[i..][0..lanes].* = @mulAdd(Vec, weight, loadVec(T, v + i), a);
    }
    while (i < acc.len) : (i += 1) acc[i] += p * loadOne(T, v + i);
}

/// The attention of the `group` query heads that share one key head, for one row. The scores
/// go through a running softmax, a tile of keys at a time.
fn attend(
    comptime T: type,
    head_dim: usize,
    group: usize,
    q: []const f32,
    keys: [*]const T,
    values: [*]const T,
    len: usize,
    out: []f32,
) void {
    std.debug.assert(group <= config_mod.max_group and head_dim <= config_mod.max_head_dim);
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    var top: [config_mod.max_group]f32 = @splat(-std.math.inf(f32));
    var sum: [config_mod.max_group]f32 = @splat(0);
    var acc: [config_mod.max_group][config_mod.max_head_dim]f32 = undefined;
    for (0..group) |g| @memset(acc[g][0..head_dim], 0);
    var scores: [config_mod.max_group][key_block]f32 = undefined;

    var start: usize = 0;
    while (start < len) : (start += key_block) {
        const count = @min(key_block, len - start);
        for (0..count) |j| {
            const key = keys + (start + j) * head_dim;
            for (0..group) |g| scores[g][j] = dotKey(T, q[g * head_dim ..][0..head_dim], key) * scale;
        }
        for (0..group) |g| {
            var best = top[g];
            for (scores[g][0..count]) |s| best = @max(best, s);
            const fix = @exp(top[g] - best);
            top[g] = best;
            sum[g] *= fix;
            for (acc[g][0..head_dim]) |*a| a.* *= fix;
            for (0..count) |j| {
                const p = @exp(scores[g][j] - best);
                sum[g] += p;
                addValue(T, acc[g][0..head_dim], p, values + (start + j) * head_dim);
            }
        }
    }
    for (0..group) |g| {
        const inv = 1.0 / sum[g];
        for (out[g * head_dim ..][0..head_dim], acc[g][0..head_dim]) |*o, a| o.* = a * inv;
    }
}

const Attention = struct {
    rows: []const Row,
    scratch: *Rows,
    config: *const Config,
    layer: usize,

    fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Attention = @ptrCast(@alignCast(ctx));
        const c = self.config;
        const hd: usize = c.head_dim;
        const group: usize = c.group();
        for (first..last) |item| {
            const r = item / c.kv_heads;
            const head = item % c.kv_heads;
            const row = self.rows[r];
            const state = row.state;
            const base = ((self.layer * c.kv_heads + head) * state.window) * hd;
            const q = self.scratch.q.view[r][head * group * hd ..][0 .. group * hd];
            const out = self.scratch.att.mut[r][head * group * hd ..][0 .. group * hd];
            const len = row.pos + 1;
            switch (state.format) {
                .f32 => attend(f32, hd, group, q, state.keys[base..].ptr, state.values[base..].ptr, len, out),
                .bf16 => attend(u16, hd, group, q, state.keys16[base..].ptr, state.values16[base..].ptr, len, out),
            }
        }
    }
};

/// Stores the key and the value of each row in the cache of its chat.
fn store(rows: []const Row, scratch: *Rows, config: *const Config, layer: usize) void {
    const hd: usize = config.head_dim;
    for (rows, 0..) |row, r| {
        const state = row.state;
        for (0..config.kv_heads) |head| {
            const at = (((layer * config.kv_heads + head) * state.window) + row.pos) * hd;
            const k = scratch.k.view[r][head * hd ..][0..hd];
            const v = scratch.v.view[r][head * hd ..][0..hd];
            switch (state.format) {
                .f32 => {
                    @memcpy(state.keys[at..][0..hd], k);
                    @memcpy(state.values[at..][0..hd], v);
                },
                .bf16 => {
                    for (state.keys16[at..][0..hd], k) |*d, s| d.* = bf16Round(s);
                    for (state.values16[at..][0..hd], v) |*d, s| d.* = bf16Round(s);
                },
            }
        }
    }
}

const Activation = struct {
    gate: Table,
    up: Table,

    fn run(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Activation = @ptrCast(@alignCast(ctx));
        for (first..last) |r| {
            const g = self.gate.mut[r];
            const u = self.up.view[r];
            var i: usize = 0;
            while (i + lanes <= g.len) : (i += lanes) {
                const a: Vec = g[i..][0..lanes].*;
                const b: Vec = u[i..][0..lanes].*;
                g[i..][0..lanes].* = vector.silu(a) * b;
            }
            while (i < g.len) : (i += 1) g[i] = vector.silu(@as(Vec, @splat(g[i])))[0] * u[i];
        }
    }
};

/// Runs the rows through every layer. The keys and values of each row go into its state, and
/// the rows that ask for it get the scores of the next token in `state.logits`. The caller moves
/// `state.len` afterwards. A probe sees the residual stream after the embedding and after each
/// half of each layer.
pub fn run(exec: *const Context, weights: *const Weights, config: *const Config, rows: []const Row, probe: ?Probe) Error!void {
    const n = rows.len;
    if (n == 0) return;
    const scratch = &rows[0].state.rows;
    if (n > scratch.max) return error.Malformed;
    for (rows) |row| if (row.pos >= row.state.window) return error.Full;

    const hd: usize = config.head_dim;
    const half = hd / 2;
    const t_embed = exec.mark();
    for (rows, 0..) |row, r| {
        try weights.embedRow(row.token, scratch.x.mut[r]);
        Rope.angles(scratch.cos[r * half ..][0..half], scratch.sin[r * half ..][0..half], scratch.freqs, row.pos);
    }
    exec.add(.embed, t_embed);
    if (probe) |p| p.call(p.ctx, .embedded, 0, rows, scratch.x.view[0..n]);

    for (weights.layers, 0..) |layer, li| {
        const t_norm = exec.mark();
        for (0..n) |r| rms(scratch.h.mut[r], scratch.x.view[r], layer.attn_norm, config.norm_eps);
        exec.add(.attn_norm, t_norm);

        const t_attn = exec.mark();
        const t_gemv = exec.mark();
        try project(exec, scratch, n, &.{
            .{ .tensor = layer.wq, .out = scratch.q, .in = scratch.h },
            .{ .tensor = layer.wk, .out = scratch.k, .in = scratch.h },
            .{ .tensor = layer.wv, .out = scratch.v, .in = scratch.h },
        });
        exec.add(.attn_gemv, t_gemv);
        if (layer.bq) |b| addBias(scratch.q, n, b);
        if (layer.bk) |b| addBias(scratch.k, n, b);
        if (layer.bv) |b| addBias(scratch.v, n, b);
        for (0..n) |r| {
            if (layer.q_norm) |w| for (0..config.heads) |h| {
                const head = scratch.q.mut[r][h * hd ..][0..hd];
                rms(head, head, w, config.norm_eps);
            };
            if (layer.k_norm) |w| for (0..config.kv_heads) |h| {
                const head = scratch.k.mut[r][h * hd ..][0..hd];
                rms(head, head, w, config.norm_eps);
            };
            const cos = scratch.cos[r * half ..][0..half];
            const sin = scratch.sin[r * half ..][0..half];
            for (0..config.heads) |h| Rope.rotate(config.rope.pairing, scratch.q.mut[r][h * hd ..][0..hd], cos, sin);
            for (0..config.kv_heads) |h| Rope.rotate(config.rope.pairing, scratch.k.mut[r][h * hd ..][0..hd], cos, sin);
        }
        store(rows, scratch, config, li);
        var job: Attention = .{ .rows = rows, .scratch = scratch, .config = config, .layer = li };
        exec.run(n * config.kv_heads, n * config.kv_heads, &job, Attention.run);
        const t_out = exec.mark();
        try project(exec, scratch, n, &.{.{ .tensor = layer.wo, .out = scratch.o, .in = scratch.att }});
        exec.add(.attn_gemv, t_out);
        if (layer.bo) |b| addBias(scratch.o, n, b);
        addInto(scratch.x, scratch.o, n);
        exec.add(.attention, t_attn);
        if (probe) |p| p.call(p.ctx, .attention, li, rows, scratch.x.view[0..n]);

        const t_ffn = exec.mark();
        for (0..n) |r| rms(scratch.h.mut[r], scratch.x.view[r], layer.ffn_norm, config.norm_eps);
        const t_fgemv = exec.mark();
        try project(exec, scratch, n, &.{
            .{ .tensor = layer.gate, .out = scratch.gate, .in = scratch.h },
            .{ .tensor = layer.up, .out = scratch.up, .in = scratch.h },
        });
        exec.add(.ffn_gemv, t_fgemv);
        var act: Activation = .{ .gate = scratch.gate, .up = scratch.up };
        exec.run(n, n, &act, Activation.run);
        const t_down = exec.mark();
        try project(exec, scratch, n, &.{.{ .tensor = layer.down, .out = scratch.o, .in = scratch.gate }});
        exec.add(.ffn_gemv, t_down);
        addInto(scratch.x, scratch.o, n);
        exec.add(.ffn, t_ffn);
        if (probe) |p| p.call(p.ctx, .block, li, rows, scratch.x.view[0..n]);
    }

    const t_head = exec.mark();
    var wanted: usize = 0;
    for (rows, 0..) |row, r| {
        if (!row.logits) continue;
        rms(scratch.h.mut[r], scratch.x.view[r], weights.output_norm, config.norm_eps);
        scratch.head_in[wanted] = scratch.h.view[r];
        scratch.head_out[wanted] = row.state.logits;
        wanted += 1;
    }
    // Only rows that request logits go through the final norm.
    if (probe) |p| {
        for (rows, 0..) |row, i| {
            if (row.logits) p.call(p.ctx, .normalized, config.layers, rows[i..][0..1], scratch.h.view[i..][0..1]);
        }
    }
    if (wanted == 1) {
        var one: [1]gemv.Projection = .{.{ .out = scratch.head_out[0], .tensor = weights.head, .x = scratch.head_in[0] }};
        try gemv.projectMany(exec, &one, scratch.scratch);
    } else if (wanted > 1) {
        var one: [1]gemv.BatchProjection = .{.{ .outs = scratch.head_out[0..wanted], .tensor = weights.head, .xs = scratch.head_in[0..wanted] }};
        try gemv.projectBlocks(exec, &one, scratch.batch);
    }
    exec.add(.head, t_head);
}
