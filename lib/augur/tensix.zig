//! Nemo's matrices and experts on Tenstorrent cards through Anvil. A matrix is found by the address
//! of its data and the experts by their layer, so the code that multiplies does not change.
const std = @import("std");
const anvil = @import("anvil");
const augur_weights = @import("augur-weights");
const Context = @import("Context.zig").Context;
const kernel = @import("qwen/kernel.zig");
const card_hyper = @import("qwen/card_hyper.zig");
const loader = @import("qwen/loader.zig");
const delta_net = @import("qwen/delta_net.zig");

const Tensor = augur_weights.Tensor;
const engine = anvil.tenstorrent;
const Engine = engine.Engine;

pub const Projection = struct { outs: []const []f32, tensor: Tensor, xs: []const []const f32 };
pub const Member = engine.Member;
pub const Group = engine.Group;
pub const Stats = engine.Stats;
pub const GatedWeights = engine.GatedWeights;
pub const Shape = engine.Shape;
pub const HyperShape = engine.HyperShape;
pub const HyperSource = engine.HyperSource;
pub const DeltaSource = engine.DeltaSource;
pub const DeltaStats = engine.DeltaStats;
pub const SlabExpertStats = engine.SlabExpertStats;

/// The rows of a slab of hyper connections that one card takes.
pub const hyper_card_rows = 64;

/// The most rows in one pass of a model that reads a text.
pub const block_rows = 256;

/// The cards that make a whole delta net. Each has a quarter of the heads.
pub const delta_cards = 4;

pub const Options = struct {
    /// The parts of each matrix and of the experts go on these cards in turn.
    cards: []const u8,
    tiles: usize = 119,
    /// The form and the sizes of the experts.
    shape: Shape = .{},
    /// The most rows in one call of the experts and of a matrix with copies.
    rows: usize = 32,
    /// Let a call of `project` with more than 32 rows give each card rows of its own. A matrix needs
    /// `addMatrixAs` with `.both` for it.
    copies: bool = true,
    /// The tile clock of the cards. See `ClockMode`.
    clock: ClockMode = .auto,
    /// Load programs that also run hyper connections, for `addHyper`. It needs 119 tiles.
    hyper: ?HyperShape = null,
    /// The programs also run delta nets, for `addDelta`. It needs `hyper` and `delta_cards` cards.
    delta: bool = false,
};

/// When the cards run at the full tile clock, 1,350 MHz in place of 800. A card at full clock
/// draws about 65 W in place of 36.
pub const ClockMode = enum {
    /// Full while the program works. A server gives the clock back after `Clock.quiet_ns` without work.
    auto,
    full,
    low,
};

/// Keeps the clock of the cards in step with the work. The calls must come from one thread at a
/// time. A server calls them from the dispatch thread: `raise` before each pass and `settle` between
/// passes, so the two cannot overlap.
pub const Clock = struct {
    mode: ClockMode,
    /// Time without a pass after which `settle` gives the clock back, in nanoseconds.
    quiet_ns: u64 = 5 * std.time.ns_per_s,
    ctx: *anyopaque,
    set: *const fn (ctx: *anyopaque, level: Level) anyerror!void,
    /// Whether the cards have the full clock.
    high: bool = false,
    /// The time that the last pass ended.
    last: u64 = 0,
    warned: bool = false,

    pub const Level = Engine.Clock;

    /// Gives the cards the full clock unless the mode is `low`. An error of the driver is a warning
    /// and the work goes on at the low clock.
    pub fn raise(self: *Clock) void {
        if (self.mode == .low or self.high) return;
        self.apply(.full);
    }

    /// Notes that a pass ended at `at`.
    pub fn touch(self: *Clock, at: u64) void {
        self.last = at;
    }

    /// For the idle time of a server. In `auto` it gives the low clock back after `quiet_ns` without
    /// a pass. Returns true while it still waits for that time.
    pub fn settle(self: *Clock, at: u64) bool {
        if (self.mode != .auto or !self.high) return false;
        if (at -| self.last < self.quiet_ns) return true;
        self.apply(.low);
        return false;
    }

    fn apply(self: *Clock, level: Level) void {
        self.set(self.ctx, level) catch |err| {
            if (!self.warned) std.log.warn("the cards did not take the {t} clock: {t}", .{ level, err });
            self.warned = true;
            return;
        };
        self.high = level == .full;
    }

    fn setCards(ctx: *anyopaque, level: Level) anyerror!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        try self.engine.setClock(level);
    }
};

/// The most matrices in one call of `project`.
const max_items = 6;

/// The rows that one call of a matrix product takes in one engine call: 32 on the split layout, and
/// 32 for each card with copies on every card.
pub fn callRows(copies: bool, cards: usize, rows: usize) usize {
    if (!copies) return engine_rows;
    return @max(engine_rows, @min(engine_rows * cards, rows, kernel.max_project));
}

const engine_rows = 32;

/// A matrix on the cards. `both` has a split layout, for few rows, and a full copy on every card.
pub const Layout = enum { split, both };

const Placed = struct { matrix: engine.Matrix, layout: Layout };

pub const Tensix = struct {
    gpa: std.mem.Allocator,
    engine: *Engine,
    /// The cards, and the rows of `Options`.
    cards: usize,
    rows: usize,
    copies: bool,
    clock: Clock,
    /// Calls of the engine that `project` made, and the rows of the largest one.
    calls: u64 = 0,
    most_rows: usize = 0,
    matrices: std.AutoHashMapUnmanaged(usize, Placed) = .empty,
    layers: std.AutoHashMapUnmanaged(usize, engine.Experts) = .empty,
    connections: ?engine.Connections = null,
    deltas: ?engine.Deltas = null,
    slab: ?Engine.Slab = null,
    /// The slabs of hyper connections that were opened.
    slabs: u64 = 0,
    /// Let the experts of a slab take the block inputs from where the cards put them. Each router needs
    /// the layout `both`. Set it before `cardHyper`.
    slab_experts: bool = false,
    /// The tiles that share an expert job of 32 rows then, 1, 2, 5 or 10.
    expert_parts: u32 = 1,
    slab_table: card_hyper.CardHyper.VTable = undefined,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, options: Options) !*Tensix {
        const self = try gpa.create(Tensix);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .engine = try .open(gpa, io, .{ .cards = options.cards, .tiles = options.tiles, .shape = options.shape, .rows = options.rows, .copies = options.copies, .hyper = options.hyper, .delta = options.delta }),
            .cards = options.cards.len,
            .rows = options.rows,
            .copies = options.copies,
            .clock = .{ .mode = options.clock, .ctx = self, .set = Clock.setCards },
        };
        self.clock.raise();
        return self;
    }

    pub fn close(self: *Tensix) void {
        self.engine.close();
        self.matrices.deinit(self.gpa);
        self.layers.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    /// Puts a BF16 matrix on the cards, split over them. `projectable` finds it from then on.
    pub fn addMatrix(self: *Tensix, t: Tensor) !void {
        return self.addMatrixAs(t, .split);
    }

    /// `addMatrix` with the layout. With `.both` a call of `project` can take more than 32 rows.
    pub fn addMatrixAs(self: *Tensix, t: Tensor, layout: Layout) !void {
        if (t.quant != .bf16 or t.rank() != 2) return error.Malformed;
        const matrix = try self.engine.loadMatrix(.{
            .layout = switch (layout) {
                .split => .split,
                .both => .both,
            },
            .data = t.data,
            .outputs = @intCast(t.dims[0]),
            .inputs = @intCast(t.dims[1]),
        });
        try self.matrices.put(self.gpa, @intFromPtr(t.data.ptr), .{ .matrix = matrix, .layout = layout });
    }

    /// The layout of a matrix on the cards, or null when it is not there.
    pub fn layoutOf(self: *const Tensix, t: Tensor) ?Layout {
        return (self.matrices.get(@intFromPtr(t.data.ptr)) orelse return null).layout;
    }

    /// Puts all experts of a layer on the cards. `source` is the `Experts` of the layer.
    pub fn addLayer(self: *Tensix, layer: usize, count: usize, source: anytype) !void {
        const weights = try self.gpa.alloc(engine.ExpertWeights, count);
        defer self.gpa.free(weights);
        for (weights, 0..) |*w, e| {
            const one = try source.view.?(source.ctx, e, .w1);
            const two = try source.view.?(source.ctx, e, .w2);
            w.* = .{ .w1 = one.w.data, .w1_scales = one.scale.data, .w2 = two.w.data, .w2_scales = two.scale.data };
        }
        try self.layers.put(self.gpa, layer, try self.engine.loadExperts(weights));
    }

    /// Puts experts with a gate and an up half on the cards. `layer` is any number that no other
    /// layer has. `threads` pack them.
    pub fn addGated(self: *Tensix, layer: usize, weights: []const GatedWeights, threads: usize) !void {
        try self.layers.put(self.gpa, layer, try self.engine.loadGated(weights, .{ .threads = threads }));
    }

    /// Puts all hyper connections of a model on every card, in the order of `card_hyper.indexOf`.
    /// After `error.CardFull` the card memory is as it was.
    pub fn addHyper(self: *Tensix, sources: []const HyperSource, threads: usize) !void {
        // A thread needs about 80 MB of host memory while it packs a connection.
        self.connections = try self.engine.loadHyper(sources, .{ .threads = @min(threads, 32) });
    }

    /// Puts all delta nets of a model on the cards, in the order of the layers. After `error.CardFull`
    /// the card memory is as it was.
    pub fn addDelta(self: *Tensix, sources: []const DeltaSource, threads: usize) !void {
        self.deltas = try self.engine.loadDelta(sources, .{ .threads = threads });
    }

    /// The hyper connections of `addHyper`, or null without them. It has the delta nets of `addDelta`,
    /// and the experts with `slab_experts`.
    pub fn cardHyper(self: *Tensix) ?card_hyper.CardHyper {
        if (self.connections == null) return null;
        self.slab_table = .{
            .open = openSlab,
            .step = stepSlab,
            .close = closeSlab,
            .delta = if (self.deltas != null) deltaSlab else null,
            .rows = if (self.deltas != null) deltaRows else null,
            .experts = if (self.slab_experts) &slab_functions else null,
        };
        return .{ .ctx = self, .vtable = &self.slab_table, .most_rows = hyper_card_rows * self.cards };
    }

    const slab_functions: card_hyper.Experts = .{ .route = routeSlab, .dot = dotSlab, .sum = sumSlab };

    fn openSlab(ctx: *anyopaque, rows: usize) card_hyper.Error!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        self.slab = self.engine.openSlab(rows) catch |err| {
            std.log.err("Tenstorrent card, a slab of {d} rows: {t}", .{ rows, err });
            return error.Malformed;
        };
        self.slabs += 1;
    }

    fn stepSlab(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Step) card_hyper.Error!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        const slab = if (self.slab) |*s| s else return error.Malformed;
        slab.step(call(exec), slabStep(self.connections.?, todo)) catch |err| {
            std.log.err("Tenstorrent card, hyper connections: {t}", .{err});
            return error.Malformed;
        };
    }

    fn deltaSlab(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Delta) card_hyper.Error!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        const slab = if (self.slab) |*s| s else return error.Malformed;
        slab.delta(call(exec), deltaStep(self.deltas.?, todo)) catch |err| {
            std.log.err("Tenstorrent card, delta net {d}: {t}", .{ todo.index, err });
            return error.Malformed;
        };
    }

    fn deltaRows(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Rows) card_hyper.Error!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        self.engine.deltaRows(call(exec), rowsStep(self.deltas.?, todo)) catch |err| {
            std.log.err("Tenstorrent card, delta net {d} with {d} rows: {t}", .{ todo.index, todo.xs.len, err });
            return error.Malformed;
        };
    }

    fn routeSlab(ctx: *anyopaque, exec: *const Context, w: *const loader.ExpertsWeights, scores: []const []f32) card_hyper.Error!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        const slab = if (self.slab) |*s| s else return error.Malformed;
        const router = self.matrices.get(@intFromPtr(w.router.data.ptr)) orelse return error.Malformed;
        slab.route(call(exec), router.matrix, scores) catch |err| {
            std.log.err("Tenstorrent card, the router of a slab: {t}", .{err});
            return error.Malformed;
        };
    }

    fn dotSlab(ctx: *anyopaque, row: usize, with: []const f32) f32 {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        return kernel.dotBf16(self.slab.?.xRow(row).?, with);
    }

    fn sumSlab(ctx: *anyopaque, exec: *const Context, todo: card_hyper.Sums) card_hyper.Error!void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        const slab = if (self.slab) |*s| s else return error.Malformed;
        const set = self.layers.get(todo.w.cardKey()) orelse return error.Malformed;
        slab.experts(call(exec), .{ .set = set, .groups = todo.groups, .weights = todo.weights, .outs = todo.outs, .parts = self.expert_parts }) catch |err| {
            std.log.err("Tenstorrent card, the experts of a slab: {t}", .{err});
            return error.Malformed;
        };
    }

    fn closeSlab(ctx: *anyopaque) void {
        const self: *Tensix = @ptrCast(@alignCast(ctx));
        if (self.slab) |*s| s.close();
        self.slab = null;
    }

    pub fn hasLayer(self: *const Tensix, layer: usize) bool {
        return self.layers.contains(layer);
    }

    pub fn projectable(self: *const Tensix, t: Tensor) bool {
        return self.matrices.contains(@intFromPtr(t.data.ptr));
    }

    pub fn project(self: *Tensix, exec: *const Context, items: []const Projection) !void {
        if (items.len > max_items or items.len == 0) return error.Malformed;
        var list: [max_items]engine.Projection = undefined;
        var both = true;
        for (items, list[0..items.len]) |item, *to| {
            const placed = self.matrices.get(@intFromPtr(item.tensor.data.ptr)) orelse return error.Malformed;
            both = both and placed.layout == .both;
            to.* = .{ .outs = item.outs, .xs = item.xs, .matrix = placed.matrix };
        }
        // A call with a matrix on the split layout only takes 32 rows, and the rest follow in more calls.
        const n = items[0].xs.len;
        if (n == 0) return error.Malformed;
        const step = callRows(self.copies and both, self.cards, self.rows);
        var at: usize = 0;
        while (at < n) {
            const m = @min(step, n - at);
            var part: [max_items]engine.Projection = undefined;
            for (list[0..items.len], part[0..items.len]) |whole, *to| {
                to.* = .{ .outs = whole.outs[at..][0..m], .xs = whole.xs[at..][0..m], .matrix = whole.matrix };
            }
            try self.engine.project(call(exec), part[0..items.len]);
            self.calls += 1;
            self.most_rows = @max(self.most_rows, m);
            at += m;
        }
    }

    /// `outs[t]` gets the outputs of the experts of token `t`, in the order of its slots.
    pub fn experts(self: *Tensix, exec: *const Context, layer: usize, latents: []const []const f32, groups: []const Group, outs: []const []f32) !void {
        try self.engine.experts(call(exec), self.layers.get(layer) orelse return error.Malformed, latents, groups, outs);
    }

    fn call(exec: *const Context) engine.Call {
        return .{ .lane = if (exec.lane == 0) .first else .second, .workers = .{ .ctx = @constCast(exec), .run = runRange } };
    }

    fn runRange(ctx: *anyopaque, count: usize, task: *anyopaque, range: engine.RangeFn) void {
        const exec: *const Context = @ptrCast(@alignCast(ctx));
        const Part = struct {
            task: *anyopaque,
            range: engine.RangeFn,

            fn run(p: *anyopaque, first: usize, last: usize, _: usize) void {
                const part: *const @This() = @ptrCast(@alignCast(p));
                part.range(part.task, first, last);
            }
        };
        var part: Part = .{ .task = task, .range = range };
        exec.run(count, count, &part, Part.run);
    }
};

/// The step of the engine for `todo`.
pub fn slabStep(set: engine.Connections, todo: card_hyper.Step) engine.SlabStep {
    return .{
        .load = todo.load,
        .write = todo.write,
        .write_delta = todo.write_delta,
        .store = todo.store,
        .read = if (todo.read) |r| .{ .set = set, .index = r.index, .xs = r.xs } else null,
    };
}

/// The round of the engine for `todo`.
pub fn deltaStep(set: engine.Deltas, todo: card_hyper.Delta) engine.DeltaStep {
    return .{
        .set = set,
        .index = todo.index,
        .load = if (todo.load) |s| deltaState(s) else null,
        .store = if (todo.store) |s| deltaState(s) else null,
        .copy = todo.copy,
    };
}

/// The round of the engine for `todo`, outside of a slab.
pub fn rowsStep(set: engine.Deltas, todo: card_hyper.Rows) engine.DeltaRows {
    return .{
        .set = set,
        .index = todo.index,
        .from = todo.from,
        .to = todo.to,
        .xs = todo.xs,
        .outs = todo.outs,
        .load = if (todo.load) |s| deltaState(s) else null,
        .store = if (todo.store) |s| deltaState(s) else null,
    };
}

/// The matrices and the history of a state in the form of the engine, which has the same layout.
fn deltaState(s: *const delta_net.State) engine.DeltaState {
    std.debug.assert(s.pending == 0);
    return .{ .matrices = s.s, .tile = s.tile(), .history = s.conv };
}

pub const max_cards = engine.max_cards;

/// A card that opens, and its memory when the driver says.
pub const Found = struct { ordinal: u8, bytes: ?u64 };

/// Reads card numbers such as `0,1,2,3`. A number may not repeat.
pub fn parseCards(text: []const u8, out: *[max_cards]u8) error{BadCards}![]const u8 {
    var count: usize = 0;
    var parts = std.mem.splitScalar(u8, text, ',');
    while (parts.next()) |part| {
        const ordinal = std.fmt.parseInt(u8, std.mem.trim(u8, part, " "), 10) catch return error.BadCards;
        if (count == out.len or std.mem.indexOfScalar(u8, out[0..count], ordinal) != null) return error.BadCards;
        out[count] = ordinal;
        count += 1;
    }
    return out[0..count];
}

/// The cards that open, with the memory of each. It tries the numbers 0 to `max_cards - 1`.
pub fn probe(gpa: std.mem.Allocator, out: *[max_cards]Found) []const Found {
    var count: usize = 0;
    for (0..max_cards) |ordinal| {
        var device = engine.createDevice(gpa, @intCast(ordinal)) catch continue;
        defer device.deinit();
        out[count] = .{ .ordinal = @intCast(ordinal), .bytes = device.info().total_memory_bytes };
        count += 1;
    }
    return out[0..count];
}

/// The memory of `cards` together, or zero when a card does not say. On a card that does not
/// open it fails and `bad` holds the number of that card.
pub fn memory(gpa: std.mem.Allocator, cards: []const u8, bad: *u8) error{CardUnavailable}!u64 {
    var sum: u64 = 0;
    var known = true;
    for (cards) |ordinal| {
        var device = engine.createDevice(gpa, ordinal) catch {
            bad.* = ordinal;
            return error.CardUnavailable;
        };
        defer device.deinit();
        if (device.info().total_memory_bytes) |bytes| sum += bytes else known = false;
    }
    return if (known) sum else 0;
}

test "card lists have unique numbers" {
    var buffer: [max_cards]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 0, 1, 2, 3 }, try parseCards("0,1,2,3", &buffer));
    try std.testing.expectEqualSlices(u8, &.{ 2, 0 }, try parseCards("2, 0", &buffer));
    for ([_][]const u8{ "", "0,", "0,0", "a", "-1", "256", "0,1,2,3,4,5,6,7,8" }) |bad| {
        try std.testing.expectError(error.BadCards, parseCards(bad, &buffer));
    }
}

test "a machine without cards lists none" {
    var found: [max_cards]Found = undefined;
    if (engine.isAvailable()) return error.SkipZigTest;
    try std.testing.expectEqual(0, probe(std.testing.allocator, &found).len);
    var bad: u8 = 99;
    try std.testing.expectError(error.CardUnavailable, memory(std.testing.allocator, &.{ 1, 2 }, &bad));
    try std.testing.expectEqual(1, bad);
}

test "a matrix with a copy on every card takes 32 rows for each card in one call" {
    // 128 rows of four cards are one call, and without copies they are four.
    try std.testing.expectEqual(128, callRows(true, 4, 256));
    try std.testing.expectEqual(32, callRows(false, 4, 256));
    try std.testing.expectEqual(64, callRows(true, 2, 256));
    try std.testing.expectEqual(32, callRows(true, 1, 256));
    // The engine does not take more rows than it was opened for.
    try std.testing.expectEqual(32, callRows(true, 4, 32));
    try std.testing.expectEqual(128, callRows(true, 8, 256));
    var calls: usize = 0;
    var at: usize = 0;
    while (at < 129) : (at += @min(callRows(true, 4, 256), 129 - at)) calls += 1;
    try std.testing.expectEqual(2, calls);
}

test "the cards have delta nets only after they were put there" {
    var t: Tensix = undefined;
    t.cards = 4;
    t.connections = null;
    t.deltas = null;
    t.slab_experts = false;
    try std.testing.expect(t.cardHyper() == null);
    t.connections = @fromBackingInt(0);
    try std.testing.expect(!t.cardHyper().?.hasDeltas() and !t.cardHyper().?.hasRows());
    try std.testing.expect(t.cardHyper().?.vtable.experts == null);
    t.slab_experts = true;
    try std.testing.expect(t.cardHyper().?.vtable.experts != null);
    t.deltas = @fromBackingInt(0);
    try std.testing.expect(t.cardHyper().?.hasDeltas() and t.cardHyper().?.hasRows());
    try std.testing.expectEqual(256, t.cardHyper().?.most_rows);
}

/// Stands in for the cards: counts what `Clock` asks and can refuse.
const FakeCards = struct {
    level: Engine.Clock = .low,
    calls: usize = 0,
    refuse: bool = false,

    fn set(ctx: *anyopaque, level: Engine.Clock) anyerror!void {
        const self: *FakeCards = @ptrCast(@alignCast(ctx));
        self.calls += 1;
        if (self.refuse) return error.NotPowered;
        self.level = level;
    }

    fn clock(self: *FakeCards, mode: ClockMode) Clock {
        return .{ .mode = mode, .quiet_ns = 1000, .ctx = self, .set = set };
    }
};

test "auto raises before the pass and lowers after the quiet time" {
    var cards: FakeCards = .{};
    var clock = cards.clock(.auto);
    try std.testing.expectEqual(.low, cards.level);
    clock.raise();
    try std.testing.expectEqual(.full, cards.level);
    // The next passes ask for nothing more.
    clock.raise();
    clock.touch(5000);
    clock.raise();
    try std.testing.expectEqual(1, cards.calls);
    try std.testing.expect(clock.settle(5999));
    try std.testing.expectEqual(.full, cards.level);
    try std.testing.expect(!clock.settle(6000));
    try std.testing.expectEqual(.low, cards.level);
    try std.testing.expect(!clock.settle(9000));
    try std.testing.expectEqual(2, cards.calls);
    // A new request raises again, and the quiet time counts from its last pass.
    clock.raise();
    try std.testing.expectEqual(.full, cards.level);
    clock.touch(10000);
    try std.testing.expect(clock.settle(10500));
}

test "full stays full and low stays low" {
    var cards: FakeCards = .{};
    var full = cards.clock(.full);
    full.raise();
    try std.testing.expectEqual(.full, cards.level);
    try std.testing.expect(!full.settle(1 << 40));
    try std.testing.expectEqual(.full, cards.level);
    var other: FakeCards = .{};
    var low = other.clock(.low);
    low.raise();
    try std.testing.expect(!low.settle(1 << 40));
    try std.testing.expectEqual(0, other.calls);
}

test "a card that refuses the clock is a warning and the work goes on" {
    var cards: FakeCards = .{ .refuse = true };
    var clock = cards.clock(.auto);
    clock.raise();
    clock.raise();
    try std.testing.expect(!clock.high);
    try std.testing.expect(!clock.settle(1 << 40));
    cards.refuse = false;
    clock.raise();
    try std.testing.expect(clock.high);
    cards.refuse = true;
    try std.testing.expect(!clock.settle(1 << 40));
    try std.testing.expect(clock.high);
}
