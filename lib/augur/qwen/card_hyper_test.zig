//! Passes with the residual, and with the delta nets, on the cards. `Fake` stands in for the cards: it
//! keeps the residual, the gains and the states of one text, does the math of the host, and refuses
//! what Anvil refuses.

const std = @import("std");
const forward = @import("forward.zig");
const loader = @import("loader.zig");
const hyper = @import("hyper.zig");
const delta_net = @import("delta_net.zig");
const gemv = @import("../gemv.zig");
const card_hyper = @import("card_hyper.zig");
const engine_test = @import("engine_test.zig");
const experts_test = @import("experts_test.zig");
const kernel = @import("kernel.zig");
const same = @import("forward_test.zig");
const synthetic = @import("synthetic_test.zig");
const Context = @import("../Context.zig").Context;
const Config = @import("Config.zig").Config;

const testing = std.testing;
const gpa = testing.allocator;
const max_slab = forward.max_slab;

pub const Fake = struct {
    model: *const loader.Model,
    shape: hyper.Shape,
    batch: hyper.Batch,
    scratch: gemv.BatchScratch,
    residual: [max_slab][]f32,
    gains: [max_slab][]f32,
    rows: usize = 0,
    loaded: bool = false,
    has_gains: bool = false,
    slabs: usize = 0,
    /// The steps and the delta rounds.
    steps: usize = 0,
    /// The block inputs of the last read, and the outputs of the last delta round.
    xs: [max_slab][]f32,
    ys: [max_slab][]f32,
    has_x: bool = false,
    has_delta: bool = false,
    /// The states of the delta nets on the cards, the first copies and then the second ones, and whether
    /// a round left one there.
    nets: []delta_net.State,
    live: []bool,
    net_batch: delta_net.Batch,
    net_scratch: gemv.BatchScratch,
    delta_rounds: usize = 0,
    /// The rounds of `runRows`, and how many of them moved a state from the host or back.
    row_rounds: usize = 0,
    moves: usize = 0,
    expert_rounds: usize = 0,
    /// This step fails.
    fail_at: ?usize = null,
    /// The parts of the steps of the last slab: load, write, write of a delta net, store and the number
    /// of a read, with `x` when the host gets the block inputs. A delta round is `d` with its number, `<` for a load and `>` for a store.
    trace: std.ArrayList(u8) = .empty,
    /// Keeps the trace of all slabs, with a line for each.
    whole_trace: bool = false,

    pub fn init(self: *Fake, exec: *const Context, model: *const loader.Model, config: Config) !void {
        const shape: hyper.Shape = .fromConfig(config);
        self.* = .{ .model = model, .shape = shape, .batch = try .alloc(gpa, shape, 32), .scratch = try .alloc(gpa, exec, 32, shape.scratchCols()), .residual = undefined, .gains = undefined, .xs = undefined, .ys = undefined, .nets = undefined, .live = undefined, .net_batch = undefined, .net_scratch = undefined };
        for (&self.residual, &self.gains, &self.xs, &self.ys) |*r, *g, *x, *y| {
            r.* = try gpa.alloc(f32, shape.flat());
            g.* = try gpa.alloc(f32, shape.streams);
            x.* = try gpa.alloc(f32, config.hidden);
            y.* = try gpa.alloc(f32, config.hidden);
        }
        const net: delta_net.Shape = .fromConfig(config);
        self.nets = try gpa.alloc(delta_net.State, 2 * config.count(.delta_net));
        for (self.nets) |*s| {
            s.* = try .alloc(gpa, net);
            @memset(s.s, std.math.nan(f32));
            @memset(s.conv, std.math.nan(f32));
        }
        self.live = try gpa.alloc(bool, self.nets.len);
        @memset(self.live, false);
        self.net_batch = try .alloc(gpa, net, 32);
        self.net_scratch = try .alloc(gpa, exec, 32, net.scratchCols());
    }

    pub fn deinit(self: *Fake) void {
        for (self.residual, self.gains, self.xs, self.ys) |r, g, x, y| {
            for ([_][]f32{ r, g, x, y }) |row| gpa.free(row);
        }
        for (self.nets) |s| s.free(gpa);
        gpa.free(self.nets);
        gpa.free(self.live);
        self.net_batch.free(gpa);
        self.net_scratch.free(gpa);
        self.trace.deinit(gpa);
        self.batch.free(gpa);
        self.scratch.free(gpa);
    }

    fn handle(self: *Fake) card_hyper.CardHyper {
        return .{ .ctx = self, .vtable = &.{ .open = open, .step = step, .close = close }, .most_rows = max_slab };
    }

    /// `handleDeltas`, and the cards also take few rows.
    pub fn handleRows(self: *Fake) card_hyper.CardHyper {
        return .{ .ctx = self, .vtable = &.{ .open = open, .step = step, .close = close, .delta = delta, .rows = rowsOf }, .most_rows = max_slab };
    }

    fn rowsOf(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Rows) card_hyper.Error!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.steps += 1;
        self.row_rounds += 1;
        if (self.fail_at) |at| if (self.steps == at) return error.Malformed;
        return self.runRows(exec, todo) catch error.Malformed;
    }

    fn runRows(self: *Fake, exec: *const Context, todo: card_hyper.Rows) !void {
        const count = self.nets.len / 2;
        const n = todo.xs.len;
        if (self.rows != 0 or todo.index >= count or n > 32 or todo.outs.len > n) return error.Malformed;
        const from = @as(usize, todo.from) * count + todo.index;
        const to = @as(usize, todo.to) * count + todo.index;
        const net = &self.nets[to];
        if (todo.load) |s| {
            if (s.pending != 0) return error.Malformed;
            net.copyFrom(s);
        } else {
            if (!self.live[from]) return error.Malformed;
            if (to != from) net.copyFrom(&self.nets[from]);
        }
        self.moves += @intFromBool(todo.load != null or todo.store != null);
        if (n != 0) {
            const states: [32]*delta_net.State = @splat(net);
            try delta_net.stepRows(exec, self.net_scratch, states[0..n], &self.net_batch, self.weightsOf(todo.index), todo.xs, self.ys[0..n]);
            for (todo.outs, self.ys[n - todo.outs.len .. n]) |out, y| @memcpy(out, y);
        }
        if (todo.store) |s| try give(net, s);
        self.live[to] = true;
    }

    fn give(net: *delta_net.State, to: *delta_net.State) !void {
        if (to.pending != 0) return error.Malformed;
        net.settle();
        @memcpy(to.s, net.s);
        @memcpy(to.conv, net.conv);
    }

    fn weightsOf(self: *const Fake, index: usize) loader.DeltaWeights {
        var seen: usize = 0;
        for (self.model.layers) |*layer| switch (layer.token_mixer) {
            .delta_net => |w| {
                if (seen == index) return w;
                seen += 1;
            },
            .attention => {},
        };
        unreachable;
    }

    /// `handle` with the delta nets.
    fn handleDeltas(self: *Fake) card_hyper.CardHyper {
        return .{ .ctx = self, .vtable = &.{ .open = open, .step = step, .close = close, .delta = delta }, .most_rows = max_slab };
    }

    const functions: card_hyper.Experts = .{ .route = route, .dot = dot, .sum = sum };

    /// `handle` with the delta nets and the experts.
    fn handleAll(self: *Fake) card_hyper.CardHyper {
        return .{ .ctx = self, .vtable = &.{ .open = open, .step = step, .close = close, .delta = delta, .experts = &functions }, .most_rows = max_slab };
    }

    fn inputs(self: *Fake, buffer: *[max_slab][]const f32) []const []const f32 {
        for (buffer[0..self.rows], self.xs[0..self.rows]) |*to, x| to.* = x;
        return buffer[0..self.rows];
    }

    fn route(ctx: *anyopaque, _: *const Context, w: *const loader.ExpertsWeights, scores: []const []f32) card_hyper.Error!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        if (!self.has_x) return error.Malformed;
        var buffer: [max_slab][]const f32 = undefined;
        return experts_test.routeOnHost(w, self.inputs(&buffer), scores);
    }

    fn dot(ctx: *anyopaque, row: usize, with: []const f32) f32 {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        return kernel.dot(with, self.xs[row]);
    }

    fn sum(ctx: *anyopaque, _: *const Context, todo: card_hyper.Sums) card_hyper.Error!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.steps += 1;
        self.expert_rounds += 1;
        if (!self.has_x) return error.Malformed;
        if (self.fail_at) |at| if (self.steps == at) return error.Malformed;
        var buffer: [max_slab][]const f32 = undefined;
        try experts_test.sumOnHost(todo.w, self.inputs(&buffer), todo);
        self.trace.appendSlice(gpa, "e ") catch return error.Malformed;
    }

    fn open(ctx: *anyopaque, rows: usize) card_hyper.Error!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        if (self.rows != 0 or rows == 0 or rows > max_slab) return error.Malformed;
        self.rows = rows;
        self.loaded = false;
        self.has_gains = false;
        self.has_x = false;
        self.has_delta = false;
        self.slabs += 1;
        if (!self.whole_trace) self.trace.clearRetainingCapacity() else if (self.trace.items.len != 0) self.trace.append(gpa, '\n') catch return error.Malformed;
    }

    fn close(ctx: *anyopaque) void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        std.debug.assert(self.rows != 0);
        self.rows = 0;
    }

    fn step(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Step) card_hyper.Error!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.steps += 1;
        if (self.fail_at) |at| if (self.steps == at) return error.Malformed;
        return self.run(exec, todo) catch error.Malformed;
    }

    fn run(self: *Fake, exec: *const Context, todo: card_hyper.Step) !void {
        const n = self.rows;
        const writes = todo.write != null or todo.write_delta;
        if (n == 0 or (todo.load != null and writes)) return error.Malformed;
        if (todo.write_delta and (todo.write != null or !self.has_delta)) return error.Malformed;
        if (todo.load == null and !self.loaded) return error.Malformed;
        if (writes and !self.has_gains) return error.Malformed;
        if (todo.load) |rows| {
            if (rows.len != n) return error.Malformed;
            for (self.residual[0..n], rows) |to, from| {
                @memcpy(to, from);
                // The host has no residual from here on, so a pass that uses it fails its test.
                @memset(@constCast(from), std.math.nan(f32));
            }
            self.loaded = true;
            try self.trace.append(gpa, 'l');
        }
        if (todo.write) |ys| {
            if (ys.len != n) return error.Malformed;
            for (0..n) |t| try hyper.write(exec, self.shape, self.residual[t..][0..1], ys[t..][0..1], &.{self.gains[t]});
            self.has_gains = false;
            try self.trace.append(gpa, 'w');
        }
        if (todo.write_delta) {
            for (0..n) |t| try hyper.write(exec, self.shape, self.residual[t..][0..1], &.{self.ys[t]}, &.{self.gains[t]});
            self.has_gains = false;
            try self.trace.append(gpa, 'D');
        }
        self.has_delta = false;
        self.has_x = todo.read != null;
        if (todo.store) |rows| {
            if (rows.len != n) return error.Malformed;
            for (rows, self.residual[0..n]) |to, from| @memcpy(to, from);
            try self.trace.append(gpa, 's');
        }
        if (todo.read) |r| {
            if ((r.xs.len != n and r.xs.len != 0) or r.index >= 2 * self.model.layers.len) return error.Malformed;
            const layer = &self.model.layers[r.index / 2];
            const w = if (r.index % 2 == 0) layer.attn_hyper else layer.mlp_hyper;
            var at: usize = 0;
            while (at < n) : (at += 32) {
                const m = @min(32, n - at);
                var views: [32][]const f32 = undefined;
                for (views[0..m], self.residual[at..][0..m]) |*v, row| v.* = row;
                try hyper.read(exec, self.scratch, &self.batch, w, views[0..m], self.xs[at..][0..m], self.gains[at..][0..m]);
            }
            for (r.xs, self.xs[0..r.xs.len]) |to, from| @memcpy(to, from);
            self.has_gains = true;
            try self.trace.append(gpa, '0' + @as(u8, @intCast(r.index)));
            // Only a test with the experts on the cards looks at the inputs of the host.
            if (self.expert_rounds != 0 and r.xs.len != 0) try self.trace.append(gpa, 'x');
        }
        try self.trace.append(gpa, ' ');
    }

    fn delta(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Delta) card_hyper.Error!void {
        const self: *Fake = @ptrCast(@alignCast(ctx));
        self.steps += 1;
        self.delta_rounds += 1;
        if (self.fail_at) |at| if (self.steps == at) return error.Malformed;
        return self.runDelta(exec, todo) catch error.Malformed;
    }

    fn runDelta(self: *Fake, exec: *const Context, todo: card_hyper.Delta) !void {
        const n = self.rows;
        const count = self.nets.len / 2;
        if (!self.has_x or self.has_delta or todo.index >= count) return error.Malformed;
        const place = @as(usize, todo.copy) * count + todo.index;
        if (todo.load == null and !self.live[place]) return error.Malformed;
        const net = &self.nets[place];
        if (todo.load) |s| {
            if (s.pending != 0) return error.Malformed;
            net.copyFrom(s);
        }
        const w = self.weightsOf(todo.index);
        const states: [32]*delta_net.State = @splat(net);
        var at: usize = 0;
        while (at < n) : (at += 32) {
            const m = @min(32, n - at);
            var views: [32][]const f32 = undefined;
            for (views[0..m], self.xs[at..][0..m]) |*v, row| v.* = row;
            try delta_net.stepRows(exec, self.net_scratch, states[0..m], &self.net_batch, w, views[0..m], self.ys[at..][0..m]);
        }
        if (todo.store) |s| try give(net, s);
        self.live[place] = true;
        self.has_delta = true;
        try self.trace.print(gpa, "d{d}{s}{s} ", .{ todo.index, if (todo.load != null) "<" else "", if (todo.store != null) ">" else "" });
    }
};

pub fn textOf(tokens: []u32) void {
    for (tokens, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5 + 3) % 40);
}

pub const window = 640;

/// The small model, a batch on the host and one with the fake cards.
pub const Pair = struct {
    small: engine_test.Small,
    threads: synthetic.Rig,
    host: forward.Batch,
    cards: forward.Batch,
    fake: Fake,

    pub fn init(self: *Pair, project: usize) !void {
        try self.small.init();
        self.threads = try .init(gpa, 3);
        const exec = &self.threads.exec;
        self.host = try .allocProject(gpa, exec, &self.small.model, self.small.config, max_slab, window, project);
        self.cards = try .allocProject(gpa, exec, &self.small.model, self.small.config, max_slab, window, project);
        try self.fake.init(exec, &self.small.model, self.small.config);
        self.cards.cards = self.fake.handle();
    }

    pub fn deinit(self: *Pair) void {
        self.fake.deinit();
        self.cards.free();
        self.host.free();
        self.threads.deinit(gpa);
        self.small.deinit();
    }

    pub fn state(self: *Pair) !forward.State {
        return .alloc(gpa, &self.small.model, self.small.config, window);
    }
};

test "slabs on the cards leave the chat, the scores and the residual of the host" {
    var tokens: [600]u32 = undefined;
    textOf(&tokens);
    for ([_]usize{ 32, 128 }) |project| {
        var pair: Pair = undefined;
        try pair.init(project);
        defer pair.deinit();
        const exec = &pair.threads.exec;
        const model = &pair.small.model;
        var want = try pair.state();
        defer want.free();
        var got = try pair.state();
        defer got.free();
        const cases = [_]struct { usize, usize }{ .{ 1, 0 }, .{ 32, 0 }, .{ 33, 1 }, .{ 64, 1 }, .{ 100, 1 }, .{ 255, 1 }, .{ 256, 1 }, .{ 257, 1 }, .{ 300, 2 }, .{ 600, 3 } };
        for (cases) |case| for ([_]usize{ 32, 256 }) |experts_rows| {
            const len, const slabs = case;
            want.reset();
            got.reset();
            pair.fake.slabs = 0;
            pair.cards.experts_rows = experts_rows;
            try forward.prefill(exec, &pair.host, &want, model, tokens[0..len]);
            try forward.prefill(exec, &pair.cards, &got, model, tokens[0..len]);
            try testing.expectEqual(slabs, pair.fake.slabs);
            try same.sameChat(&want, &got);
            const last = (len - 1) % max_slab + 1;
            for (pair.host.residual[0..last], pair.cards.residual[0..last]) |a, b| try same.sameBits(a, b);
            // The next token is a pass of the host in both.
            try forward.forwardRows(exec, &pair.host, &.{&want}, null, model, &.{9}, &.{true});
            try forward.forwardRows(exec, &pair.cards, &.{&got}, null, model, &.{9}, &.{true});
            try same.sameChat(&want, &got);
            try testing.expectEqual(slabs, pair.fake.slabs);
        };
    }
}

test "a slab has one step between two blocks and takes the residual to the host for the table" {
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    var tokens: [40]u32 = undefined;
    textOf(&tokens);
    var chat = try pair.state();
    defer chat.free();
    try testing.expectEqual(@as(usize, 1), pair.cards.table_layer);
    try forward.prefill(&pair.threads.exec, &pair.cards, &chat, &pair.small.model, &tokens);
    try testing.expectEqualStrings("l0 w1 ws l2 w3 w4 w5 w6 w7 ws ", pair.fake.trace.items);
    // With the table before the first layer the embeddings get its rows before the load.
    pair.cards.table_layer = 0;
    chat.reset();
    try forward.prefill(&pair.threads.exec, &pair.cards, &chat, &pair.small.model, &tokens);
    try testing.expectEqualStrings("l0 w1 w2 w3 w4 w5 w6 w7 ws ", pair.fake.trace.items);
}

test "an error in any step closes the slab, and the next chat is right" {
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    const exec = &pair.threads.exec;
    const model = &pair.small.model;
    var tokens: [200]u32 = undefined;
    textOf(&tokens);
    var want = try pair.state();
    defer want.free();
    var got = try pair.state();
    defer got.free();
    try forward.prefill(exec, &pair.host, &want, model, &tokens);
    // A slab of the small model has 10 steps.
    for (1..11) |at| {
        got.reset();
        pair.fake.steps = 0;
        pair.fake.fail_at = at;
        try testing.expectError(error.Malformed, forward.prefill(exec, &pair.cards, &got, model, &tokens));
        try testing.expectEqual(at, pair.fake.steps);
        try testing.expectEqual(@as(usize, 0), pair.fake.rows);
        pair.fake.fail_at = null;
        got.reset();
        try forward.prefill(exec, &pair.cards, &got, model, &tokens);
        try same.sameChat(&want, &got);
    }
    // The cache of the attention is full in the middle of a slab.
    var short: forward.State = try .alloc(gpa, model, pair.small.config, 100);
    defer short.free();
    if (forward.prefill(exec, &pair.cards, &short, model, &tokens)) |_| return error.TestUnexpectedResult else |_| {}
    try testing.expectEqual(@as(usize, 0), pair.fake.rows);
    got.reset();
    try forward.prefill(exec, &pair.cards, &got, model, &tokens);
    try same.sameChat(&want, &got);
}

test "a slab with more rows than the cards take stays on the host" {
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards.?.most_rows = 128;
    var tokens: [129]u32 = undefined;
    textOf(&tokens);
    var chat = try pair.state();
    defer chat.free();
    try forward.prefill(&pair.threads.exec, &pair.cards, &chat, &pair.small.model, &tokens);
    try testing.expectEqual(@as(usize, 0), pair.fake.slabs);
    chat.reset();
    try forward.prefill(&pair.threads.exec, &pair.cards, &chat, &pair.small.model, tokens[0..128]);
    try testing.expectEqual(@as(usize, 1), pair.fake.slabs);
}

test "chats that write between the slabs of another prompt, with drafts, get the text of the host" {
    try writeBetween(false);
}

test "chats that write between the slabs of another prompt get the text of the host with delta nets on the cards" {
    try writeBetween(true);
}

fn writeBetween(deltas: bool) !void {
    var tokens: [520]u32 = undefined;
    textOf(&tokens);
    var rigs: [2]engine_test.Rig = undefined;
    var fake: Fake = undefined;
    var states: [2][2]*@import("../engine.zig").State = undefined;
    for (&rigs, &states, 0..) |*rig, *pair, i| {
        try rig.initSized(2, 2, null, 3, max_slab, window, 128);
        errdefer rig.deinit();
        if (i == 1) {
            try fake.init(&rig.threads.exec, &rig.small.model, rig.small.config);
            rig.rows.cards = if (deltas) fake.handleDeltas() else fake.handle();
        }
        for (pair) |*s| s.* = try rig.qwen.interface().create(gpa, window);
    }
    defer {
        for (&rigs, states) |*rig, pair| {
            for (pair) |s| rig.qwen.interface().destroy(gpa, s);
            rig.deinit();
        }
        fake.deinit();
    }
    var outs: [2][64]u32 = undefined;
    var counts: [2]usize = @splat(0);
    for (&rigs, states, &outs, &counts) |*rig, pair, *out, *count| {
        const e = rig.qwen.interface();
        const reader, const writer = pair;
        try e.prefill(writer, tokens[0..50]);
        // The other chat drafts and writes after each job of the reader.
        for ([_][2]usize{ .{ 0, 256 }, .{ 256, 512 }, .{ 512, 520 } }) |job| {
            try e.prefill(reader, tokens[job[0]..job[1]]);
            const token: u32 = @intCast(@import("../ops.zig").argmax(e.logits(writer)));
            out[count.*] = token;
            count.* += 1;
            count.* += try e.stepMany(writer, token, 3, out[count.*..]);
        }
    }
    try testing.expectEqualSlices(u32, outs[0][0..counts[0]], outs[1][0..counts[1]]);
    const api = @TypeOf(rigs[0].qwen);
    for (states[0], states[1]) |a, b| {
        if (deltas) try nearChat(api.concrete(a), api.concrete(b)) else try same.sameChat(api.concrete(a), api.concrete(b));
        const x = api.draftOf(a).?;
        const y = api.draftOf(b).?;
        try testing.expectEqual(x.passes, y.passes);
        try testing.expectEqual(x.accepted, y.accepted);
    }
    // One slab for the writer and two for the reader. The last job and the drafts have few rows.
    try testing.expectEqual(@as(usize, 3), fake.slabs);
    try testing.expectEqual(@as(usize, if (deltas) 9 else 0), fake.delta_rounds);
}

/// Compares the two chats after they take their pending updates in. The cards leave none, so the last
/// bits of a sum can differ.
pub fn nearChat(want: *forward.State, got: *forward.State) !void {
    try testing.expectEqual(want.pos, got.pos);
    try testing.expect(!got.behind);
    try near(want.logits, got.logits);
    for (want.mixers, got.mixers) |*x, *y| switch (x.*) {
        .delta_net => |*a| {
            const b = &y.delta_net;
            a.settle();
            b.settle();
            try near(a.s, b.s);
            try near(a.conv, b.conv);
        },
        .attention => |*a| try testing.expectEqual(a.len, y.attention.len),
    };
}

fn near(want: []const f32, got: []const f32) !void {
    var peak: f32 = 0;
    var worst: f32 = 0;
    for (want, got) |w, g| {
        peak = @max(peak, @abs(w));
        worst = if (w == w and g == g) @max(worst, @abs(w - g)) else std.math.inf(f32);
    }
    if (worst <= 1e-4 * peak) return;
    std.debug.print("largest difference {e} against the largest value {e}\n", .{ worst, peak });
    return error.TestUnexpectedResult;
}

test "slabs with the delta nets on the cards leave the states and the scores of the host" {
    var tokens: [600]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards = pair.fake.handleDeltas();
    const exec = &pair.threads.exec;
    const model = &pair.small.model;
    var want = try pair.state();
    defer want.free();
    var got = try pair.state();
    defer got.free();
    for ([_]struct { usize, usize }{ .{ 32, 0 }, .{ 33, 1 }, .{ 100, 1 }, .{ 256, 1 }, .{ 257, 1 }, .{ 288, 1 }, .{ 289, 2 }, .{ 600, 3 } }) |case| {
        const len, const slabs = case;
        want.reset();
        got.reset();
        pair.fake.delta_rounds = 0;
        try forward.prefill(exec, &pair.host, &want, model, tokens[0..len]);
        try forward.prefill(exec, &pair.cards, &got, model, tokens[0..len]);
        // The small model has three delta nets.
        try testing.expectEqual(3 * slabs, pair.fake.delta_rounds);
        try nearChat(&want, &got);
        // The next tokens are passes of the host in both.
        for ([_]u32{ 9, 4, 17 }) |token| {
            try forward.forwardRows(exec, &pair.host, &.{&want}, null, model, &.{token}, &.{true});
            try forward.forwardRows(exec, &pair.cards, &.{&got}, null, model, &.{token}, &.{true});
        }
        try nearChat(&want, &got);
        try testing.expectEqual(3 * slabs, pair.fake.delta_rounds);
    }
}

test "the states go to the cards with the first slab of a text and come back with the last one there" {
    var tokens: [600]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards = pair.fake.handleDeltas();
    pair.fake.whole_trace = true;
    var chat = try pair.state();
    defer chat.free();
    const one = "l0 d0<> D1 ws l2 d1<> D3 w4 d2<> D5 w6 w7 ws ";
    const first = "l0 d0< D1 ws l2 d1< D3 w4 d2< D5 w6 w7 ws ";
    const middle = "l0 d0 D1 ws l2 d1 D3 w4 d2 D5 w6 w7 ws ";
    const last = "l0 d0> D1 ws l2 d1> D3 w4 d2> D5 w6 w7 ws ";
    const cases = [_]struct { usize, []const u8 }{
        .{ 40, one },
        // The last ten tokens are a pass of the host, which needs the states.
        .{ 266, one },
        .{ 300, first ++ "\n" ++ last },
        .{ 600, first ++ "\n" ++ middle ++ "\n" ++ last },
    };
    for (cases) |case| {
        chat.reset();
        pair.fake.trace.clearRetainingCapacity();
        try forward.prefill(&pair.threads.exec, &pair.cards, &chat, &pair.small.model, tokens[0..case[0]]);
        try testing.expectEqualStrings(case[1], pair.fake.trace.items);
    }
}

test "texts that are read in turn and go on after answers keep their own states" {
    var tokens: [600]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards = pair.fake.handleDeltas();
    const exec = &pair.threads.exec;
    const model = &pair.small.model;
    var chats: [2][2]forward.State = undefined;
    for (&chats) |*both| for (both) |*s| {
        s.* = try pair.state();
    };
    defer for (&chats) |*both| for (both) |*s| s.free();
    for ([_]*forward.Batch{ &pair.host, &pair.cards }, &chats) |batch, *both| {
        const a, const b = .{ &both[0], &both[1] };
        try forward.prefill(exec, batch, a, model, tokens[0..300]);
        // Five tokens of an answer stay pending in the states of the first chat.
        for (tokens[300..305]) |token| try forward.forwardRows(exec, batch, &.{a}, null, model, &.{token}, &.{true});
        try forward.prefill(exec, batch, b, model, tokens[100..350]);
        try forward.prefill(exec, batch, a, model, tokens[305..400]);
        try forward.prefill(exec, batch, b, model, tokens[0..40]);
    }
    try testing.expectEqual(@as(usize, 3 * 5), pair.fake.delta_rounds);
    for (&chats[0], &chats[1]) |*want, *got| try nearChat(want, got);
}

test "a slab with rows of two texts keeps its delta nets on the host" {
    var tokens: [100]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards = pair.fake.handleDeltas();
    const exec = &pair.threads.exec;
    const model = &pair.small.model;
    var chats: [2][2]forward.State = undefined;
    for (&chats) |*both| for (both) |*s| {
        s.* = try pair.state();
    };
    defer for (&chats) |*both| for (both) |*s| s.free();
    for ([_]*forward.Batch{ &pair.host, &pair.cards }, &chats) |batch, *both| {
        var states: [100]*forward.State = @splat(&both[0]);
        for (states[60..]) |*s| s.* = &both[1];
        var wanted: [100]bool = @splat(false);
        wanted[59] = true;
        wanted[99] = true;
        try forward.forwardRows(exec, batch, &states, null, model, &tokens, &wanted);
    }
    try testing.expectEqual(@as(usize, 1), pair.fake.slabs);
    try testing.expectEqual(@as(usize, 0), pair.fake.delta_rounds);
    for (&chats[0], &chats[1]) |*want, *got| try same.sameChat(want, got);
}

test "a read that fails with the states on the cards leaves a chat that takes no pass until it starts over" {
    var tokens: [600]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards = pair.fake.handleDeltas();
    const exec = &pair.threads.exec;
    const model = &pair.small.model;
    var want = try pair.state();
    defer want.free();
    var got = try pair.state();
    defer got.free();
    var copy = try pair.state();
    defer copy.free();
    try forward.prefill(exec, &pair.host, &want, model, &tokens);
    // A slab has 10 steps and 3 delta rounds. The steps from 14 on are in the second slab.
    for (1..28) |at| {
        got.reset();
        pair.fake.steps = 0;
        pair.fake.fail_at = at;
        try testing.expectError(error.Malformed, forward.prefill(exec, &pair.cards, &got, model, &tokens));
        try testing.expectEqual(at, pair.fake.steps);
        pair.fake.fail_at = null;
        try testing.expect(got.behind);
        copy.copyFrom(&got);
        for ([_]*forward.State{ &got, &copy }) |state| {
            try testing.expectError(error.Malformed, forward.forwardRows(exec, &pair.cards, &.{state}, null, model, &.{9}, &.{true}));
            try testing.expectError(error.Malformed, forward.prefill(exec, &pair.cards, state, model, tokens[0..100]));
        }
        try testing.expectEqual(at, pair.fake.steps);
    }
    got.reset();
    try forward.prefill(exec, &pair.cards, &got, model, &tokens);
    try nearChat(&want, &got);
    copy.copyFrom(&got);
    try testing.expect(!copy.behind);
}

test "without the delta nets on the cards a slab never asks for them" {
    var tokens: [300]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    try testing.expect(!pair.fake.handle().hasDeltas());
    try testing.expectError(error.Malformed, pair.fake.handle().delta(&pair.threads.exec, .{ .index = 0 }));
    var chat = try pair.state();
    defer chat.free();
    try forward.prefill(&pair.threads.exec, &pair.cards, &chat, &pair.small.model, &tokens);
    try testing.expectEqual(@as(usize, 2), pair.fake.slabs);
    try testing.expectEqual(@as(usize, 0), pair.fake.delta_rounds);
    try testing.expect(std.mem.indexOfAny(u8, pair.fake.trace.items, "dD") == null);
}

test "slabs with the experts on the cards leave the chat of the host and the block inputs of the experts there" {
    var tokens: [600]u32 = undefined;
    textOf(&tokens);
    var pair: Pair = undefined;
    try pair.init(128);
    defer pair.deinit();
    pair.cards.cards = pair.fake.handleAll();
    pair.cards.experts_rows = max_slab;
    const exec = &pair.threads.exec;
    const model = &pair.small.model;
    var want = try pair.state();
    defer want.free();
    var got = try pair.state();
    defer got.free();
    for ([_]struct { usize, usize }{ .{ 32, 0 }, .{ 33, 1 }, .{ 100, 1 }, .{ 256, 1 }, .{ 289, 2 }, .{ 600, 3 } }) |case| {
        const len, const slabs = case;
        want.reset();
        got.reset();
        pair.fake.expert_rounds = 0;
        try forward.prefill(exec, &pair.host, &want, model, tokens[0..len]);
        try forward.prefill(exec, &pair.cards, &got, model, tokens[0..len]);
        // The small model has four layers.
        try testing.expectEqual(4 * slabs, pair.fake.expert_rounds);
        try nearChat(&want, &got);
        for ([_]u32{ 9, 4 }) |token| {
            try forward.forwardRows(exec, &pair.host, &.{&want}, null, model, &.{token}, &.{true});
            try forward.forwardRows(exec, &pair.cards, &.{&got}, null, model, &.{token}, &.{true});
        }
        try nearChat(&want, &got);
        try testing.expectEqual(4 * slabs, pair.fake.expert_rounds);
    }
    // Only the attention of layer 3 reads its block inputs on the host.
    got.reset();
    try forward.prefill(exec, &pair.cards, &got, model, tokens[0..40]);
    try testing.expectEqualStrings("l0 d0<> D1 e ws l2 d1<> D3 e w4 d2<> D5 e w6x w7 e ws ", pair.fake.trace.items);

    // An expert round that fails closes the slab, and the next chat is right.
    want.reset();
    try forward.prefill(exec, &pair.host, &want, model, tokens[0..200]);
    got.reset();
    pair.fake.steps = 0;
    pair.fake.fail_at = 4;
    try testing.expectError(error.Malformed, forward.prefill(exec, &pair.cards, &got, model, tokens[0..200]));
    try testing.expectEqual(@as(usize, 4), pair.fake.steps);
    try testing.expectEqual(@as(usize, 0), pair.fake.rows);
    pair.fake.fail_at = null;
    got.reset();
    try forward.prefill(exec, &pair.cards, &got, model, tokens[0..200]);
    try nearChat(&want, &got);

    // Calls of 32 rows take the experts from the host.
    pair.cards.experts_rows = 32;
    pair.fake.expert_rounds = 0;
    got.reset();
    try forward.prefill(exec, &pair.cards, &got, model, tokens[0..200]);
    try nearChat(&want, &got);
    try testing.expectEqual(@as(usize, 0), pair.fake.expert_rounds);
}
