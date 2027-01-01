//! The expert block of Qwen3.8-Flash-Next. A router picks a few experts for each token. Each
//! expert has a gate and an up half in one matrix and a down matrix. A shared expert runs for
//! every token and has a scalar gate.

const std = @import("std");
const augur_weights = @import("augur-weights");
const gemv = @import("../gemv.zig");
const Context = @import("../Context.zig").Context;
const ops = @import("../ops.zig");
const config_mod = @import("Config.zig");
const loader = @import("loader.zig");
const kernel = @import("kernel.zig");
const vector = @import("../vector.zig");
const tensix = @import("../tensix.zig");
const card_hyper = @import("card_hyper.zig");
const profile = @import("../profile.zig");

const Vec = kernel.Vec;
const lanes = kernel.lanes;

pub const Error = augur_weights.Error;

/// Most rows that a projection takes in one call.
pub const max_rows = 32;

/// Most rows in one call of `stepRows`.
pub const max_slab = 256;

/// Most experts that one token may choose.
pub const max_per_token = 16;

/// Output rows of one expert matrix that one pool range handles.
const row_block = 32;

/// Elements of one row that the final sum handles in one range.
const sum_block = 256;

pub const Shape = struct {
    hidden: u32,
    experts: config_mod.Experts,

    pub fn fromConfig(c: config_mod.Config) Shape {
        return .{ .hidden = c.hidden, .experts = c.experts };
    }

    fn valid(self: Shape) bool {
        const e = self.experts;
        return self.hidden != 0 and e.count != 0 and e.per_token != 0 and e.per_token <= e.count and
            e.per_token <= max_per_token and e.hidden != 0 and e.shared_hidden != 0;
    }

    /// Columns of the widest matrix that a layer projects, for the scratch of the products.
    pub fn scratchCols(self: Shape) usize {
        return @max(@as(usize, self.hidden), self.experts.shared_hidden);
    }
};

/// What each call of `stepRows` had to do, for a program that counts. One entry for each call.
pub const Census = struct {
    pub const Entry = struct {
        rows: u32,
        /// The routed experts that at least one row chose.
        groups: u32,
        /// Jobs of at most 32 rows, with the shared expert as well.
        jobs: u32,
        /// The most rows of one routed expert.
        largest: u32,
    };

    entries: [256]Entry = undefined,
    count: usize = 0,

    fn add(self: *Census, plan: *const Plan, rows: usize) void {
        if (self.count == self.entries.len) return;
        var entry: Entry = .{ .rows = @intCast(rows), .groups = @intCast(plan.group_count), .jobs = @intCast((rows + 31) / 32), .largest = 0 };
        for (plan.groups[0..plan.group_count]) |g| {
            entry.jobs += (g.count + 31) / 32;
            entry.largest = @max(entry.largest, g.count);
        }
        self.entries[self.count] = entry;
        self.count += 1;
    }

    /// The last group is the shared expert.
    fn addGroups(self: *Census, groups: []const tensix.Group, rows: usize) void {
        if (self.count == self.entries.len) return;
        var entry: Entry = .{ .rows = @intCast(rows), .groups = @intCast(groups.len - 1), .jobs = 0, .largest = 0 };
        for (groups, 1..) |g, number| {
            entry.jobs += @intCast((g.members.len + 31) / 32);
            if (number != groups.len) entry.largest = @max(entry.largest, @as(u32, @intCast(g.members.len)));
        }
        self.entries[self.count] = entry;
        self.count += 1;
    }
};

/// Room for the rows of one call.
pub const Batch = struct {
    shape: Shape,
    width: usize,
    logits: [][]f32,
    shared_gate: [][]f32,
    shared_up: [][]f32,
    /// The input of the shared down matrix.
    shared_mid: [][]f32,
    shared_out: [][]f32,
    /// `[row][slot][expert hidden]`.
    mid: [][]f32,
    /// `[row][slot][hidden]`. The slot after the choices is the shared expert when the cards run it.
    expert_out: [][]f32,
    choices: [][]ops.Choice,
    /// The sigmoid of the shared expert gate, for each row.
    shared_scale: []f32,
    /// When set, every call adds to it what it did.
    census: ?*Census = null,
    /// The rows that one call of the router and of the shared expert takes, 32 to `kernel.max_project`.
    project: usize = max_rows,
    outs: [3][kernel.max_project][]f32 = undefined,
    ins: [kernel.max_project][]const f32 = undefined,

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!Batch {
        if (width == 0 or width > max_slab or !shape.valid()) return error.Malformed;
        const e = shape.experts;
        var self: Batch = .{
            .shape = shape,
            .width = width,
            .logits = &.{},
            .shared_gate = &.{},
            .shared_up = &.{},
            .shared_mid = &.{},
            .shared_out = &.{},
            .mid = &.{},
            .expert_out = &.{},
            .choices = &.{},
            .shared_scale = &.{},
        };
        errdefer self.free(gpa);
        self.logits = try rows(f32, gpa, width, e.count);
        self.shared_gate = try rows(f32, gpa, width, e.shared_hidden);
        self.shared_up = try rows(f32, gpa, width, e.shared_hidden);
        self.shared_mid = try rows(f32, gpa, width, e.shared_hidden);
        self.shared_out = try rows(f32, gpa, width, shape.hidden);
        self.mid = try rows(f32, gpa, width, @as(usize, e.per_token) * e.hidden);
        self.expert_out = try rows(f32, gpa, width, (@as(usize, e.per_token) + 1) * shape.hidden);
        self.choices = try rows(ops.Choice, gpa, width, e.per_token);
        self.shared_scale = try gpa.alloc(f32, width);
        return self;
    }

    pub fn free(self: *Batch, gpa: std.mem.Allocator) void {
        if (self.shared_scale.len > 0) gpa.free(self.shared_scale);
        freeRows(ops.Choice, gpa, self.choices);
        inline for (.{ "expert_out", "mid", "shared_out", "shared_mid", "shared_up", "shared_gate", "logits" }) |name| freeRows(f32, gpa, @field(self, name));
        self.* = undefined;
    }

    fn rows(comptime T: type, gpa: std.mem.Allocator, count: usize, len: usize) Error![][]T {
        const out = try gpa.alloc([]T, count);
        errdefer gpa.free(out);
        var made: usize = 0;
        errdefer for (out[0..made]) |row| gpa.free(row);
        for (out) |*row| {
            row.* = try gpa.alloc(T, len);
            made += 1;
        }
        return out;
    }

    fn freeRows(comptime T: type, gpa: std.mem.Allocator, out: [][]T) void {
        if (out.len == 0) return;
        for (out) |row| gpa.free(row);
        gpa.free(out);
    }
};

const Rows = struct {
    shape: Shape,
    w: *const loader.ExpertsWeights,
    batch: *Batch,
    xs: []const []const f32,
    outs: []const []f32,
    /// Whether the cards run the experts, the shared one too.
    card: bool,
    /// Values of a row that one range of `combine` handles.
    span: usize = sum_block,

    /// Softmax of the router logits, the best experts, renormalised, and the shared expert input.
    fn route(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Rows = @ptrCast(@alignCast(ctx));
        const b = self.batch;
        for (first..last) |t| {
            const logits = b.logits[t];
            var peak: f32 = -std.math.inf(f32);
            for (logits) |l| peak = @max(peak, l);
            var total: f32 = 0;
            for (logits) |*l| {
                l.* = vector.exp(@splat(l.* - peak))[0];
                total += l.*;
            }
            const inv = 1.0 / total;
            for (logits) |*l| l.* *= inv;
            const picked = pick(b.choices[t], logits);
            var kept: f32 = 0;
            for (picked) |c| kept += c.weight;
            for (picked) |*c| c.weight /= kept;

            if (!self.card) {
                for (b.shared_mid[t], b.shared_gate[t], b.shared_up[t]) |*m, g, u| m.* = kernel.silu(g) * u;
            }
            b.shared_scale[t] = kernel.sigmoid(kernel.dot(self.w.shared_scale, self.xs[t]));
        }
    }

    fn combine(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Rows = @ptrCast(@alignCast(ctx));
        const b = self.batch;
        const hidden: usize = self.shape.hidden;
        const blocks = (hidden + self.span - 1) / self.span;
        for (first..last) |u| {
            const t = u / blocks;
            const from = (u % blocks) * self.span;
            const to = @min(from + self.span, hidden);
            const out = self.outs[t][from..to];
            const shared = if (self.card) b.expert_out[t][b.choices[t].len * hidden ..] else b.shared_out[t];
            // Each slot is read in order and the sum stays in `out`, which fits the first level cache.
            @memset(out, 0);
            for (b.choices[t], 0..) |c, k| {
                const weight: Vec = @splat(c.weight);
                const y = b.expert_out[t][k * hidden + from ..][0..out.len];
                var i: usize = 0;
                while (i + lanes <= out.len) : (i += lanes) {
                    const held: Vec = out[i..][0..lanes].*;
                    out[i..][0..lanes].* = held + weight * @as(Vec, y[i..][0..lanes].*);
                }
                while (i < out.len) : (i += 1) out[i] = out[i] + c.weight * y[i];
            }
            const gain: Vec = @splat(b.shared_scale[t]);
            var i: usize = 0;
            while (i + lanes <= out.len) : (i += lanes) {
                const held: Vec = out[i..][0..lanes].*;
                out[i..][0..lanes].* = held + @as(Vec, shared[from + i ..][0..lanes].*) * gain;
            }
            while (i < out.len) : (i += 1) out[i] = out[i] + shared[from + i] * b.shared_scale[t];
        }
    }
};

/// The `choices.len` best of `probs`, best first. A tie goes to the lower index.
fn pick(choices: []ops.Choice, probs: []const f32) []ops.Choice {
    var held: usize = 0;
    for (probs, 0..) |p, id| {
        if (held == choices.len and p <= choices[held - 1].weight) continue;
        var at = if (held < choices.len) held else held - 1;
        while (at > 0 and choices[at - 1].weight < p) : (at -= 1) choices[at] = choices[at - 1];
        choices[at] = .{ .id = @intCast(id), .weight = p };
        if (held < choices.len) held += 1;
    }
    return choices[0..held];
}

/// Where each chosen expert of each row runs: row `token`, choice number `slot`.
const Member = struct { token: u8, slot: u8 };

const Group = struct { expert: u32, first: u32, count: u32 };

/// The experts of a call, each with the rows that chose it, so that every expert is read once.
const Plan = struct {
    members: [max_slab * max_per_token]Member = undefined,
    groups: [max_slab * max_per_token]Group = undefined,
    group_count: usize = 0,

    fn build(choices: []const []const ops.Choice) Plan {
        var self: Plan = .{};
        var keys: [max_slab * max_per_token]u64 = undefined;
        var n: usize = 0;
        for (choices, 0..) |list, t| for (list, 0..) |c, k| {
            keys[n] = (@as(u64, c.id) << 16) | (@as(u64, t) << 8) | k;
            n += 1;
        };
        std.mem.sortUnstable(u64, keys[0..n], {}, std.sort.asc(u64));
        for (keys[0..n], 0..) |key, i| {
            self.members[i] = .{ .token = @intCast((key >> 8) & 0xff), .slot = @intCast(key & 0xff) };
            const id: u32 = @intCast(key >> 16);
            if (self.group_count == 0 or self.groups[self.group_count - 1].expert != id) {
                self.groups[self.group_count] = .{ .expert = id, .first = @intCast(i), .count = 0 };
                self.group_count += 1;
            }
            self.groups[self.group_count - 1].count += 1;
        }
        return self;
    }
};

/// The bytes of one expert: the gate and up rows, then the down rows.
const Matrices = struct {
    gate_up: []const u8,
    down: []const u8,
};

const Host = struct {
    shape: Shape,
    w: *const loader.ExpertsWeights,
    plan: *const Plan,
    xs: []const []const f32,
    mid: []const []f32,
    out: []const []f32,

    fn matrices(self: *const Host, expert: u32) Matrices {
        const view = self.w.expert(expert);
        return .{ .gate_up = view.gate_up.data, .down = view.down.data };
    }

    fn blocksOf(rows: usize) usize {
        return (rows + row_block - 1) / row_block;
    }

    /// Gate and up rows, and the activation, for a block of the hidden units of one expert.
    fn upRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Host = @ptrCast(@alignCast(ctx));
        const hidden: usize = self.shape.hidden;
        const inner: usize = self.shape.experts.hidden;
        const blocks = blocksOf(inner);
        const row_bytes = hidden * 2;
        for (first..last) |u| {
            const group = self.plan.groups[u / blocks];
            const m = self.matrices(group.expert);
            const members = self.plan.members[group.first..][0..group.count];
            const from = (u % blocks) * row_block;
            for (from..@min(from + row_block, inner)) |r| {
                const gate_row = m.gate_up[r * row_bytes ..][0..row_bytes];
                const up_row = m.gate_up[(inner + r) * row_bytes ..][0..row_bytes];
                for (members) |member| {
                    const x = self.xs[member.token];
                    const g = kernel.dotBf16(gate_row, x);
                    const v = kernel.dotBf16(up_row, x);
                    self.mid[member.token][@as(usize, member.slot) * inner + r] = kernel.silu(g) * v;
                }
            }
        }
    }

    fn downRange(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Host = @ptrCast(@alignCast(ctx));
        const hidden: usize = self.shape.hidden;
        const inner: usize = self.shape.experts.hidden;
        const blocks = blocksOf(hidden);
        const row_bytes = inner * 2;
        for (first..last) |u| {
            const group = self.plan.groups[u / blocks];
            const m = self.matrices(group.expert);
            const members = self.plan.members[group.first..][0..group.count];
            const from = (u % blocks) * row_block;
            for (from..@min(from + row_block, hidden)) |r| {
                const row = m.down[r * row_bytes ..][0..row_bytes];
                for (members) |member| {
                    const mid = self.mid[member.token][@as(usize, member.slot) * inner ..][0..inner];
                    self.out[member.token][@as(usize, member.slot) * hidden + r] = kernel.dotBf16(row, mid);
                }
            }
        }
    }
};

/// The routed experts of every row. This is the one place that a card version replaces. It
/// gets the inputs, the chosen experts of each row, and fills the output of each row and slot:
/// `outs[t][k * hidden ..]` is the down matrix output of the expert in slot `k` of row `t`, and
/// `mid[t]` is room for the activations. Each expert that several rows chose is read once.
fn routedExperts(
    exec: *const Context,
    shape: Shape,
    w: *const loader.ExpertsWeights,
    xs: []const []const f32,
    choices: []const []const ops.Choice,
    mid: []const []f32,
    outs: []const []f32,
) Error!void {
    const plan = Plan.build(choices);
    var host: Host = .{ .shape = shape, .w = w, .plan = &plan, .xs = xs, .mid = mid, .out = outs };
    const up_units = plan.group_count * Host.blocksOf(shape.experts.hidden);
    exec.run(up_units, up_units, &host, Host.upRange);
    const down_units = plan.group_count * Host.blocksOf(shape.hidden);
    exec.run(down_units, down_units, &host, Host.downRange);
}

/// `routedExperts` on the cards. The shared expert is one more expert after the others, and every
/// row takes it in the slot after its choices.
fn cardExperts(
    exec: *const Context,
    card: *tensix.Tensix,
    shape: Shape,
    layer: usize,
    xs: []const []const f32,
    choices: []const []const ops.Choice,
    outs: []const []f32,
) Error!void {
    const plan = Plan.build(choices);
    var members: [max_slab * (max_per_token + 1)]tensix.Member = undefined;
    var groups: [max_slab * max_per_token + 1]tensix.Group = undefined;
    var used: usize = 0;
    for (plan.groups[0..plan.group_count], groups[0..plan.group_count]) |group, *to| {
        const first = used;
        for (plan.members[group.first..][0..group.count]) |m| {
            members[used] = .{ .token = m.token, .slot = m.slot };
            used += 1;
        }
        to.* = .{ .expert = group.expert, .members = members[first..used] };
    }
    const first = used;
    for (choices, 0..) |list, t| {
        members[used] = .{ .token = @intCast(t), .slot = @intCast(list.len) };
        used += 1;
    }
    groups[plan.group_count] = .{ .expert = shape.experts.count, .members = members[first..used] };
    card.experts(exec, layer, xs, groups[0 .. plan.group_count + 1], outs) catch |err| {
        std.log.err("Tenstorrent card: {t}", .{err});
        return error.Malformed;
    };
}

/// The parts of `stepCards`, in order.
pub const SlabPart = enum { route, choose, plan, sum };

/// The rows of each routed expert in the call of `stepCards` with the number `call`.
pub const Counts = struct { call: usize, experts: u32 = 0, rows: [512]u16 = @splat(0) };

/// What `stepCards` needs beside the scores and the choices of `Batch`, which the other calls also use.
pub const SlabBatch = struct {
    /// `[row][slot]`. The slot after the choices is the shared expert.
    weights: [][]f32,
    members: []tensix.Member,
    groups: []tensix.Group,
    /// Where the members of each expert start.
    starts: []u32,
    spent: [@typeInfo(SlabPart).@"enum".field_names.len]u64 = @splat(0),
    calls: usize = 0,
    /// The calls with these numbers leave their counts here.
    counts: []Counts = &.{},

    pub fn alloc(gpa: std.mem.Allocator, shape: Shape, width: usize) Error!SlabBatch {
        if (width == 0 or width > max_slab or !shape.valid()) return error.Malformed;
        const slots = @as(usize, shape.experts.per_token) + 1;
        const weights = try Batch.rows(f32, gpa, width, slots);
        errdefer Batch.freeRows(f32, gpa, weights);
        const members = try gpa.alloc(tensix.Member, width * slots);
        errdefer gpa.free(members);
        const groups = try gpa.alloc(tensix.Group, @as(usize, shape.experts.count) + 1);
        errdefer gpa.free(groups);
        return .{ .weights = weights, .members = members, .groups = groups, .starts = try gpa.alloc(u32, groups.len) };
    }

    pub fn free(self: *SlabBatch, gpa: std.mem.Allocator) void {
        gpa.free(self.starts);
        gpa.free(self.groups);
        gpa.free(self.members);
        Batch.freeRows(f32, gpa, self.weights);
        self.* = undefined;
    }

    /// The experts that at least one row chose, by number, each with its rows in order, and then the
    /// shared expert with all rows.
    fn plan(self: *SlabBatch, choices: []const []const ops.Choice) []const tensix.Group {
        const experts = self.groups.len - 1;
        const starts = self.starts;
        @memset(starts, 0);
        for (choices) |list| for (list) |c| {
            starts[c.id + 1] += 1;
        };
        var used: usize = 0;
        for (0..experts) |e| {
            const count = starts[e + 1];
            starts[e + 1] += starts[e];
            if (count == 0) continue;
            self.groups[used] = .{ .expert = e, .members = self.members[starts[e]..][0..count] };
            used += 1;
        }
        const shared = self.members[starts[experts]..][0..choices.len];
        for (choices, shared, 0..) |list, *last, t| {
            for (list, 0..) |c, k| {
                self.members[starts[c.id]] = .{ .token = @intCast(t), .slot = @intCast(k) };
                starts[c.id] += 1;
            }
            last.* = .{ .token = @intCast(t), .slot = @intCast(list.len) };
        }
        self.groups[used] = .{ .expert = experts, .members = shared };
        return self.groups[0 .. used + 1];
    }

    fn note(self: *SlabBatch, routed: []const tensix.Group) void {
        for (self.counts) |*c| if (c.call == self.calls and self.groups.len - 1 <= c.rows.len) {
            c.experts = @intCast(self.groups.len - 1);
            for (routed) |g| c.rows[g.expert] = @intCast(g.members.len);
        };
        self.calls += 1;
    }

    fn lap(self: *SlabBatch, part: SlabPart, at: *u64) void {
        const now = profile.now();
        self.spent[@backingInt(part)] += now - at.*;
        at.* = now;
    }
};

/// The choice of each row from its router scores, and the factor of each slot.
const Choosing = struct {
    w: *const loader.ExpertsWeights,
    batch: *Batch,
    weights: []const []f32,
    cards: card_hyper.CardHyper,

    /// The same choice and the same weights as `Rows.route` makes. The softmax does not change the
    /// order of the scores, and its sum falls out of the weights, so only the chosen ones need it.
    fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
        const self: *const Choosing = @ptrCast(@alignCast(ctx));
        const b = self.batch;
        for (first..last) |t| {
            const picked = pick(b.choices[t], b.logits[t]);
            const peak = picked[0].weight;
            var kept: f32 = 0;
            for (picked) |*c| {
                c.weight = vector.exp(@splat(c.weight - peak))[0];
                kept += c.weight;
            }
            const weights = self.weights[t];
            for (picked, weights[0..picked.len]) |*c, *to| {
                c.weight /= kept;
                to.* = c.weight;
            }
            weights[picked.len] = kernel.sigmoid(self.cards.vtable.experts.?.dot(self.cards.ctx, t, self.w.shared_scale));
        }
    }
};

/// `stepRows` for a slab whose block inputs are on the cards, where the last step left them. The host
/// chooses the experts and adds their results while the cards work.
pub fn stepCards(exec: *const Context, batch: *Batch, slab: *SlabBatch, cards: card_hyper.CardHyper, w: *const loader.ExpertsWeights, outs: []const []f32) Error!void {
    const n = outs.len;
    const table = cards.vtable.experts orelse return error.Malformed;
    if (n == 0 or n > batch.width or n > slab.weights.len) return error.Malformed;
    for (outs) |o| if (o.len != batch.shape.hidden) return error.Malformed;
    var at = profile.now();
    try table.route(cards.ctx, exec, w, batch.logits[0..n]);
    slab.lap(.route, &at);
    var work: Choosing = .{ .w = w, .batch = batch, .weights = slab.weights, .cards = cards };
    exec.run(n, n, &work, Choosing.range);
    slab.lap(.choose, &at);
    const groups = slab.plan(batch.choices[0..n]);
    if (batch.census) |census| census.addGroups(groups, n);
    slab.note(groups[0 .. groups.len - 1]);
    slab.lap(.plan, &at);
    try table.sum(cards.ctx, exec, .{ .w = w, .groups = groups, .weights = slab.weights[0..n], .outs = outs });
    slab.lap(.sum, &at);
}

/// One token in each row. Every row is independent. Two calls of `projectBatchMany`: the router
/// with the gate and up matrices of the shared expert, and the down matrix of the shared expert.
/// When the cards hold the experts there is one call for the router and one for all experts.
/// `xs[t]` is the block input and `outs[t]` receives the block output.
pub fn stepRows(
    exec: *const Context,
    scratch: gemv.BatchScratch,
    batch: *Batch,
    w: *const loader.ExpertsWeights,
    xs: []const []const f32,
    outs: []const []f32,
) Error!void {
    const n = xs.len;
    const shape = batch.shape;
    if (n == 0 or n > batch.width or outs.len != n) return error.Malformed;
    for (xs, outs) |x, o| if (x.len != shape.hidden or o.len != shape.hidden) return error.Malformed;

    const projections = [_]struct { tensor: augur_weights.Tensor, rows: [][]f32 }{
        .{ .tensor = w.router, .rows = batch.logits },
        .{ .tensor = w.shared_gate, .rows = batch.shared_gate },
        .{ .tensor = w.shared_up, .rows = batch.shared_up },
    };
    const card = if (exec.tensix) |t| (if (t.hasLayer(w.cardKey())) t else null) else null;
    // The matrices take up to `batch.project` rows in one call.
    var at: usize = 0;
    while (at < n) : (at += batch.project) {
        const m = @min(batch.project, n - at);
        var items: [3]gemv.BatchProjection = undefined;
        for (&items, projections, &batch.outs) |*item, p, *column| {
            for (column[0..m], p.rows[at..][0..m]) |*view, row| view.* = row;
            item.* = .{ .outs = column[0..m], .tensor = p.tensor, .xs = xs[at..][0..m] };
        }
        try gemv.projectBatchMany(exec, items[0..if (card == null) items.len else 1], scratch);
    }

    var work: Rows = .{ .shape = shape, .w = w, .batch = batch, .xs = xs, .outs = outs, .card = card != null };
    exec.run(n, n, &work, Rows.route);

    var choices: [max_slab][]const ops.Choice = undefined;
    var mid: [max_slab][]f32 = undefined;
    var expert_out: [max_slab][]f32 = undefined;
    for (0..n) |t| {
        choices[t] = batch.choices[t];
        mid[t] = batch.mid[t];
        expert_out[t] = batch.expert_out[t];
    }
    if (batch.census) |census| census.add(&Plan.build(choices[0..n]), n);
    if (card) |c| {
        try cardExperts(exec, c, shape, w.cardKey(), xs, choices[0..n], expert_out[0..n]);
    } else {
        try routedExperts(exec, shape, w, xs, choices[0..n], mid[0..n], expert_out[0..n]);
        at = 0;
        while (at < n) : (at += batch.project) {
            const m = @min(batch.project, n - at);
            for (batch.ins[0..m], batch.shared_mid[at..][0..m]) |*view, row| view.* = row;
            try gemv.projectBatchMany(exec, &.{.{ .outs = batch.shared_out[at..][0..m], .tensor = w.shared_down, .xs = batch.ins[0..m] }}, scratch);
        }
    }

    // With many rows each unit is a whole row, so a thread reads each slot of its rows in order.
    work.span = if (n >= 2 * exec.workers()) shape.hidden else sum_block;
    const blocks = (shape.hidden + work.span - 1) / work.span;
    exec.run(n * blocks, n * blocks, &work, Rows.combine);
}
