//! Opens a Qwen3.8-Flash-Next checkpoint directory and gives it to the engine interface.
//!
//!     var workers = try Workers.init(gpa, io, .{});
//!     defer workers.deinit() catch {};
//!     var report: model.Report = .{};
//!     const opened = try model.Model.open(gpa, io, "qwen-flash-next", &workers, .{}, &report);
//!     defer opened.close();
//!     const state = try opened.engine().create(gpa, 4096);
//!     defer opened.engine().destroy(gpa, state);

const std = @import("std");
const builtin = @import("builtin");
const huge = @import("../huge.zig");
const augur_weights = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const api = @import("../engine.zig");
const tensix = @import("../tensix.zig");
const Context = @import("../Context.zig").Context;
const Workers = @import("../Workers.zig").Workers;
const Prefetch = @import("prefetch.zig").Prefetch;
const Config = @import("Config.zig").Config;
const engine_qwen = @import("engine.zig");
const forward = @import("forward.zig");
const draft = @import("draft.zig");
const loader = @import("loader.zig");
const attention = @import("attention.zig");
const card_hyper = @import("card_hyper.zig");
const CardChat = @import("card_chat.zig").CardChat;
const kernel = @import("kernel.zig");

const Allocator = std.mem.Allocator;
const Store = augur_weights.Store;
const Tensor = augur_weights.Tensor;

/// Positions that a server or a chat keeps per conversation unless told otherwise.
pub const serve_window: u32 = 16384;

/// The most conversations that step together.
pub const max_slots: u32 = forward.max_rows;

pub const Device = union(enum) {
    /// Everything runs on the host.
    none,
    /// The experts, the large matrices of the layers, the mixer, the n-gram projections and the head
    /// go on Tenstorrent cards. The experts have 4 bits for each value there.
    cards: struct {
        /// Card numbers. Empty takes every card that opens.
        cards: []const u8 = &.{},
        tiles: usize = 119,
        clock: tensix.ClockMode = .auto,
    },
};

pub const Options = struct {
    /// When false, `text` returns null.
    tokenizer: bool = true,
    device: Device = .none,
    /// The longest window of a state. The rows of a pass are made for it.
    window: u32 = serve_window,
    /// The conversations that `stepBatch` takes together, 1 to `max_slots`.
    slots: u32 = 1,
    /// Drafts per pass, 0 to `draft.max_depth`. Above zero the drafting layer is loaded.
    drafts: u32 = 0,
    /// Format of the keys and values of the attention caches. Applies to the host.
    kv_cache: attention.KvFormat = .f32,
    /// The rows of a pass that reads a prompt, 32 to `forward.max_slab`. Null takes 256 with cards,
    /// which read a whole slab in one call of the experts, and 32 without.
    slab: ?u32 = null,
    /// With cards and a slab over 32 rows, the matrices that reading uses get a full copy on every
    /// card, so that a call takes 32 rows for each card. They need more card memory. When that does
    /// not fit, or with one card, the matrices stay split and a call takes 32 rows.
    copies: bool = true,
    /// With cards, passes that read a slab run the hyper connections on them. They need 9 MiB for each
    /// connection on every card. When it is not possible the host runs them, see `Report.hyper`.
    hyper: bool = false,
    /// With `hyper`, passes that read a slab of one text run the delta nets on the cards too. They need
    /// 28 MiB for each layer on every card, and leave the copies of their matrices out, which are larger.
    /// When it is not possible the host runs them, see `Report.delta`.
    delta: bool = false,
    /// With the delta nets on the cards, a chat that writes alone keeps its states there and its passes
    /// of few rows run them there too.
    delta_write: bool = false,
    /// With `hyper` and `copies`, the router and the experts of a slab take the block inputs from where
    /// the cards put them, see `Report.experts`.
    slab_experts: bool = false,
    /// Threads that read the pages of the n-gram table ahead of the passes. Zero turns it off.
    table_helpers: u32 = 4,
    watch: ?Watch = null,
};

/// What `open` does, in this order. A step that the options leave out is not reported.
pub const Step = enum { config, tokenizer, files, workers, layers, cards_open, cards, rows };

/// Called on the opening thread after each step, for a program that shows progress.
pub const Watch = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, report: *const Report, step: Step) void,
};

/// What `open` did. The fields of a step hold their values once that step is reported.
pub const Report = struct {
    /// The step in progress. After an error this is the one that failed.
    step: Step = .config,
    threads: usize = 0,
    layers: usize = 0,
    vocab: u32 = 0,
    /// The cards in use, the bytes that the weights take on them and the time that loading took.
    card_count: usize = 0,
    card_list: [tensix.max_cards]u8 = undefined,
    card_bytes: u64 = 0,
    card_ns: u64 = 0,
    /// After `error.CardsTooSmall`: the card memory that the weights need at least, and the
    /// memory of the cards. After `error.CardUnavailable`: the card that did not open.
    card_need: u64 = 0,
    card_have: u64 = 0,
    bad_card: u8 = 0,
    /// Matrices on the cards and on the host, as `plan` decides. After a failed load of the cards,
    /// `card_matrices` is how many went on before it.
    card_matrices: usize = 0,
    host_matrices: usize = 0,
    /// The matrices with a copy on every card, the card memory that the copies take beyond the split
    /// layout, and whether they were left out because that did not fit.
    copied_matrices: usize = 0,
    copies_need: u64 = 0,
    copies_dropped: bool = false,
    /// Where passes that read a slab run the hyper connections, and the card memory that the cards
    /// need for them.
    hyper: HyperPlace = .off,
    hyper_need: u64 = 0,
    /// The same for the delta nets.
    delta: DeltaPlace = .off,
    delta_need: u64 = 0,
    /// Passes that write run the delta nets on the cards too.
    delta_write: bool = false,
    /// Where the experts of a slab take the block inputs from.
    experts: ExpertsPlace = .off,
    /// The rows of one call of a matrix product.
    project_rows: usize = 32,
    fault_buffer: [160]u8 = undefined,
    fault_len: usize = 0,

    /// The numbers of the cards in use.
    pub fn cards(self: *const Report) []const u8 {
        return self.card_list[0..self.card_count];
    }

    /// The tensor that a load failed on.
    pub fn fault(self: *const Report) []const u8 {
        return self.fault_buffer[0..self.fault_len];
    }

    pub fn setFault(self: *Report, name: []const u8) void {
        self.fault_len = @min(name.len, self.fault_buffer.len);
        @memcpy(self.fault_buffer[0..self.fault_len], name[0..self.fault_len]);
    }
};

/// Whether the text of a `config.json` is one of this model.
pub fn isConfig(gpa: Allocator, json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    if (typeOf(parsed.value.object)) |kind| if (std.mem.startsWith(u8, kind, "qwen4_exp")) return true;
    const inner = parsed.value.object.get("text_config") orelse return false;
    if (inner != .object) return false;
    const kind = typeOf(inner.object) orelse return false;
    return std.mem.startsWith(u8, kind, "qwen4_exp");
}

fn typeOf(object: std.json.ObjectMap) ?[]const u8 {
    const value = object.get("model_type") orelse return null;
    return if (value == .string) value.string else null;
}

/// Returns the contents of `config.json` when `path` is a checkpoint directory of this model.
pub fn readConfig(gpa: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    const file = std.fs.path.join(gpa, &.{ path, "config.json" }) catch return null;
    defer gpa.free(file);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .limited(1 << 20)) catch return null;
    if (isConfig(gpa, bytes)) return bytes;
    gpa.free(bytes);
    return null;
}

/// The path of a shard of the checkpoint, from the index file. `Store.open` finds the others.
pub fn firstShard(gpa: Allocator, io: std.Io, path: []const u8) ![]u8 {
    const index_path = try std.fs.path.join(gpa, &.{ path, "model.safetensors.index.json" });
    defer gpa.free(index_path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(64 << 20)) catch |err| switch (err) {
        error.FileNotFound => return std.fs.path.join(gpa, &.{ path, "model.safetensors" }),
        else => return err,
    };
    defer gpa.free(bytes);
    const Index = struct { weight_map: std.json.ArrayHashMap([]const u8) = .{} };
    var parsed = std.json.parseFromSlice(Index, gpa, bytes, .{ .ignore_unknown_fields = true }) catch return error.Malformed;
    defer parsed.deinit();
    var first: ?[]const u8 = null;
    for (parsed.value.weight_map.map.values()) |name| {
        if (first == null or std.mem.lessThan(u8, name, first.?)) first = name;
    }
    return std.fs.path.join(gpa, &.{ path, first orelse return error.MissingShard });
}

/// The matrices that one call of `projectBatchMany` reads. A call goes to the cards only when all
/// of them are there.
pub const Group = struct {
    tensors: [4]?*Tensor = @splat(null),
    /// Whether reading a slab uses the group, so that it gets a copy on every card.
    reads: bool = false,
    /// Whether the group is of a delta net that reading a slab uses.
    delta: bool = false,

    fn of(list: []const *Tensor) Group {
        var self: Group = .{};
        for (list, 0..) |t, i| self.tensors[i] = t;
        return self;
    }

    fn reading(self: Group, on: bool) Group {
        var out = self;
        out.reads = on;
        return out;
    }

    fn ofDelta(list: []const *Tensor, reads: bool) Group {
        var self = Group.of(list).reading(reads);
        self.delta = reads;
        return self;
    }

    pub fn slice(self: *const Group) []const ?*Tensor {
        var n: usize = 0;
        while (n < self.tensors.len and self.tensors[n] != null) n += 1;
        return self.tensors[0..n];
    }

    /// Values of the weights, in the group.
    pub fn values(self: *const Group) u64 {
        var sum: u64 = 0;
        for (self.slice()) |t| sum += t.?.dims[0] * t.?.dims[1];
        return sum;
    }

    /// Whether Anvil takes every matrix of the group and the group is worth the trip. A matrix needs
    /// bf16 values, two dims and a number of inputs that 32 divides.
    pub fn fitsCards(self: *const Group) bool {
        for (self.slice()) |t| {
            if (t.?.quant != .bf16 or t.?.rank() != 2 or t.?.dims[0] == 0 or t.?.dims[1] % 32 != 0) return false;
        }
        return self.values() >= card_floor;
    }

    fn storedValues(self: *const Group) u64 {
        var sum: u64 = 0;
        for (self.slice()) |t| sum += t.?.data.len / 2;
        return sum;
    }
};

/// A group with fewer values stays on the host.
pub const card_floor: u64 = 1 << 16;

/// The groups of the drafting layer.
pub fn draftGroups(gpa: Allocator, weights: *loader.Draft, list: *std.ArrayList(Group)) !void {
    try list.append(gpa, .of(&.{&weights.fc_embedding}));
    try list.append(gpa, .of(&.{&weights.fc_hidden}));
    try hyperGroups(gpa, list, &weights.mixer.down, &weights.mixer.up, null);
    try layerGroups(gpa, list, &weights.layer, false);
}

/// The groups of a model, in the order of the layers.
pub fn groups(gpa: Allocator, weights: *loader.Model, list: *std.ArrayList(Group)) !void {
    try hyperGroups(gpa, list, &weights.mixer.down, &weights.mixer.up, null);
    try list.append(gpa, .of(&.{&weights.lm_head}));
    const t = &weights.ngram;
    try list.append(gpa, .of(&.{ &t.key_proj, &t.value_proj }));
    for (weights.layers) |*layer| try layerGroups(gpa, list, layer, true);
}

/// `reads` marks the groups that a pass over a slab uses.
fn layerGroups(gpa: Allocator, list: *std.ArrayList(Group), layer: *loader.Layer, reads: bool) !void {
    try hyperGroups(gpa, list, &layer.attn_hyper.down, &layer.attn_hyper.up, &layer.attn_hyper.inject);
    try hyperGroups(gpa, list, &layer.mlp_hyper.down, &layer.mlp_hyper.up, &layer.mlp_hyper.inject);
    switch (layer.token_mixer) {
        .delta_net => |*w| {
            try list.append(gpa, .ofDelta(&.{ &w.in_proj_qkv, &w.in_proj_z, &w.in_proj_a, &w.in_proj_b }, reads));
            try list.append(gpa, .ofDelta(&.{&w.out_proj}, reads));
        },
        .attention => |*w| {
            try list.append(gpa, Group.of(&.{ &w.q_proj, &w.k_proj, &w.v_proj, &w.index.qk_proj }).reading(reads));
            try list.append(gpa, Group.of(&.{&w.o_proj}).reading(reads));
        },
    }
    try list.append(gpa, Group.of(&.{&layer.experts.router}).reading(reads));
}

/// Puts the experts of a layer on the cards, with the shared expert as the last one.
pub fn addExperts(gpa: Allocator, card: *tensix.Tensix, w: *const loader.ExpertsWeights, threads: usize) !void {
    const count: usize = @intCast(w.gate_up.dims[0]);
    const list = try gpa.alloc(tensix.GatedWeights, count + 1);
    defer gpa.free(list);
    for (list[0..count], 0..) |*to, e| {
        const view = w.expert(e);
        to.* = .{ .gate = view.gate.data, .up = view.up.data, .down = view.down.data };
    }
    list[count] = .{ .gate = w.shared_gate.data, .up = w.shared_up.data, .down = w.shared_down.data };
    try card.addGated(w.cardKey(), list, threads);
}

/// The rows of a pass that reads a prompt: the slab of the options, else 256 with cards and 32 without.
pub fn slabFor(options: Options) u32 {
    return options.slab orelse switch (options.device) {
        .none => forward.max_rows,
        .cards => forward.max_slab,
    };
}

/// Where the hyper connections of a slab run. All but `cards` is the host, with the reason.
pub const HyperPlace = enum {
    off,
    cards,
    /// The slab has 32 rows or less, or more than `tensix.hyper_card_rows` for each card.
    slab,
    /// The programs of the cards are for another size of model or for all tiles.
    shape,
    memory,
};

/// The bytes of one connection on one card, a little above the 8.7 MB that Anvil takes.
const connection_bytes: u64 = 9 << 20;

/// The card memory of the hyper connections of the layers, on all cards.
pub fn hyperBytes(config: Config, cards: usize) u64 {
    return connection_bytes * 2 * config.n_layers * cards;
}

pub fn hyperShape(config: Config) tensix.HyperShape {
    return .{ .columns = config.hidden / 32, .low = config.hyper_rank / 32 };
}

/// Decides where `Options.hyper` runs. `used` is the card memory of everything else, and `have` is
/// zero when the cards do not say.
pub fn hyperPlace(config: Config, cards: usize, tiles: usize, slab: usize, used: u64, have: u64) HyperPlace {
    if (slab < forward.card_hyper_rows or slab > tensix.hyper_card_rows * cards) return .slab;
    const shape = hyperShape(config);
    const whole = config.hidden % 32 == 0 and config.hyper_rank % 32 == 0;
    if (!whole or !shape.valid() or tiles != 119 or config.streams != 4 or config.norm_eps != 1e-6) return .shape;
    // Five percent stays free, as for the copies.
    if (have != 0 and (used + hyperBytes(config, cards)) / 20 * 21 > have) return .memory;
    return .cards;
}

/// Puts the hyper connections of the layers on the cards. The mixer stays on the host.
pub fn addHyper(gpa: Allocator, card: *tensix.Tensix, weights: *const loader.Model, threads: usize) !void {
    const list = try hyperSources(gpa, weights);
    defer gpa.free(list);
    try card.addHyper(list, threads);
}

pub fn hyperSources(gpa: Allocator, weights: *const loader.Model) ![]tensix.HyperSource {
    const list = try gpa.alloc(tensix.HyperSource, 2 * weights.layers.len);
    for (weights.layers, 0..) |*layer, l| {
        list[card_hyper.indexOf(l, .mixer)] = hyperSource(layer.attn_hyper);
        list[card_hyper.indexOf(l, .experts)] = hyperSource(layer.mlp_hyper);
    }
    return list;
}

fn hyperSource(w: loader.HyperWeights) tensix.HyperSource {
    return .{ .norm = w.norm, .down = w.down.data, .inject = w.inject.data, .up = w.up.data };
}

/// Where the delta nets of a slab run. All but `cards` is the host, with the reason.
pub const DeltaPlace = enum {
    off,
    cards,
    /// The hyper connections are on the host.
    hyper,
    /// A whole net needs `tensix.delta_cards` cards.
    count,
    /// The programs of the cards are for another size of model.
    shape,
    memory,
};

/// The bytes of a delta net on one card, a little above what Anvil takes.
const delta_bytes: u64 = 28 << 20;

/// The card memory of the delta nets of the layers, on all cards.
pub fn deltaBytes(config: Config, cards: usize) u64 {
    return delta_bytes * config.count(.delta_net) * cards;
}

/// Decides where `Options.delta` runs, with the hyper connections at `hyper`. `used` and `have` are
/// those of `hyperPlace`, with the hyper connections in `used`.
pub fn deltaPlace(config: Config, cards: usize, hyper: HyperPlace, used: u64, have: u64) DeltaPlace {
    if (hyper != .cards) return .hyper;
    if (cards != tensix.delta_cards) return .count;
    const real: @TypeOf(config.delta) = .{ .n_qk_heads = 16, .n_v_heads = 48, .k_dim = 128, .v_dim = 128, .conv_kernel = 4 };
    if (config.hidden != 2560 or !std.meta.eql(config.delta, real) or config.norm_eps != 1e-6) return .shape;
    if (have != 0 and (used + deltaBytes(config, cards)) / 20 * 21 > have) return .memory;
    return .cards;
}

/// Where the router and the experts of a slab take their inputs from. All but `cards` is the host,
/// with the reason.
pub const ExpertsPlace = enum {
    off,
    cards,
    /// The hyper connections are on the host.
    hyper,
    /// The router has no copy on every card.
    copies,
};

/// The parts of reading a slab that go on the cards.
pub const Reading = struct {
    copies: bool,
    copies_dropped: bool = false,
    hyper: HyperPlace = .off,
    delta: DeltaPlace = .off,
    experts: ExpertsPlace = .off,
};

/// Decides what goes on the cards beside the matrices of `held`. When the delta nets go there, their
/// matrices need no copies, and `held` loses them.
pub fn readingOn(held: *Plan, config: Config, cards: usize, tiles: usize, options: Options, have: u64) Reading {
    const without = readingWith(held, config, cards, tiles, options, have, false);
    if (!options.delta) return without;
    held.setDeltaCopies(false);
    const with = readingWith(held, config, cards, tiles, options, have, true);
    if (with.delta == .cards) return with;
    held.setDeltaCopies(true);
    var out = without;
    out.delta = with.delta;
    return out;
}

fn readingWith(held: *const Plan, config: Config, cards: usize, tiles: usize, options: Options, have: u64, delta: bool) Reading {
    const slab = slabFor(options);
    // A copy of the reading matrices on every card needs `cards` times their memory beyond the split
    // layout. Five percent of the memory stays free for what the estimate misses.
    var out: Reading = .{ .copies = options.copies and slab > forward.max_rows and cards > 1 and tensix.callRows(true, cards, slab) >= 2 * forward.max_rows };
    const copies_need = held.reading_need * cards;
    if (out.copies and have != 0 and (held.need + copies_need) / 20 * 21 > have) {
        out.copies = false;
        out.copies_dropped = true;
    }
    const used = held.need + if (out.copies) copies_need else 0;
    if (options.hyper) out.hyper = hyperPlace(config, cards, tiles, slab, used, have);
    if (delta) out.delta = deltaPlace(config, cards, out.hyper, used + hyperBytes(config, cards), have);
    if (options.slab_experts) out.experts = if (out.hyper != .cards) .hyper else if (!out.copies) .copies else .cards;
    return out;
}

/// Puts the delta nets of the layers on the cards.
pub fn addDelta(gpa: Allocator, card: *tensix.Tensix, weights: *const loader.Model, threads: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    try card.addDelta(try deltaSources(arena.allocator(), weights), threads);
}

/// The delta nets in the order of the layers.
pub fn deltaSources(arena: Allocator, weights: *const loader.Model) ![]tensix.DeltaSource {
    var list: std.ArrayList(tensix.DeltaSource) = .empty;
    for (weights.layers) |layer| switch (layer.token_mixer) {
        .delta_net => |w| try list.append(arena, try deltaSource(arena, w)),
        .attention => {},
    };
    return list.items;
}

pub fn deltaSource(arena: Allocator, w: loader.DeltaWeights) !tensix.DeltaSource {
    const conv = try arena.alloc(u8, 2 * w.conv.len);
    for (w.conv, 0..) |v, i| std.mem.writeInt(u16, conv[2 * i ..][0..2], kernel.toBf16(v), .little);
    return .{
        .in_qkv = w.in_proj_qkv.data,
        .in_z = w.in_proj_z.data,
        .in_a = w.in_proj_a.data,
        .in_b = w.in_proj_b.data,
        .conv = conv,
        .out = w.out_proj.data,
        .a_log = w.a_log,
        .dt_bias = w.dt_bias,
        .norm = w.norm,
    };
}

/// The options of the cards for passes of `slab` rows.
pub fn cardOptions(cards: []const u8, tiles: usize, shape: tensix.Shape, slab: usize) tensix.Options {
    return .{ .cards = cards, .tiles = tiles, .shape = shape, .rows = slab };
}

/// The form of the experts on the cards.
pub fn cardShape(config: Config) tensix.Shape {
    return .{ .form = .gated, .latent = config.hidden, .hidden = config.experts.hidden };
}

/// The card memory of the experts of a layer: 4 bits for each value and the exponents.
fn expertBytes(w: *const loader.ExpertsWeights) u64 {
    const count = w.gate_up.dims[0];
    const values = (w.gate_up.data.len + w.down.data.len) / 2 / count * (count + 1);
    return values / 1024 * 576;
}

fn hyperGroups(gpa: Allocator, list: *std.ArrayList(Group), down: *Tensor, up: *Tensor, inject: ?*Tensor) !void {
    try list.append(gpa, if (inject) |m| .of(&.{ down, m }) else .of(&.{down}));
    try list.append(gpa, .of(&.{up}));
}

/// What `plan` found: the groups that go on the cards and the matrices that stay.
pub const Plan = struct {
    groups: std.ArrayList(Group) = .empty,
    /// Matrices of the groups that go on the cards.
    cards: usize = 0,
    /// Matrices of the other groups.
    host: usize = 0,
    /// The card memory that the weights take. A card keeps each value in 8 bits, and each tile of
    /// 1,024 values has 64 bytes of exponents.
    need: u64 = 0,
    /// The card memory of one copy of the matrices that reading a slab uses.
    reading_need: u64 = 0,

    pub fn deinit(self: *Plan, gpa: Allocator) void {
        self.groups.deinit(gpa);
    }

    /// Whether the matrices of the delta nets are among those with a copy on every card.
    pub fn setDeltaCopies(self: *Plan, on: bool) void {
        for (self.groups.items) |*group| {
            if (group.delta) group.reads = on;
        }
        self.countReading();
    }

    fn countReading(self: *Plan) void {
        var sum: u64 = 0;
        for (self.groups.items) |*group| {
            if (group.reads) sum += group.storedValues();
        }
        self.reading_need = sum / 1024 * 1088;
    }
};

pub fn plan(gpa: Allocator, weights: *loader.Model) !Plan {
    return planWith(gpa, weights, null);
}

/// `plan` with the drafting layer.
pub fn planWith(gpa: Allocator, weights: *loader.Model, drafting: ?*loader.Draft) !Plan {
    var all: std.ArrayList(Group) = .empty;
    defer all.deinit(gpa);
    try groups(gpa, weights, &all);
    if (drafting) |d| try draftGroups(gpa, d, &all);
    var result: Plan = .{};
    errdefer result.deinit(gpa);
    var bytes: u64 = 0;
    for (all.items) |group| {
        const count = group.slice().len;
        if (!group.fitsCards()) {
            result.host += count;
            continue;
        }
        result.cards += count;
        bytes += group.storedValues();
        try result.groups.append(gpa, group);
    }
    result.need = bytes / 1024 * 1088;
    result.countReading();
    for (weights.layers) |*layer| result.need += expertBytes(&layer.experts);
    if (drafting) |d| result.need += expertBytes(&d.layer.experts);
    return result;
}

pub const Model = struct {
    gpa: Allocator,
    config: Config,
    tokenizer_json: ?[]u8,
    bpe: ?tokenizer.HfBpe,
    store: Store,
    workers: *Workers,
    weights: loader.Model,
    draft: ?loader.Draft,
    drafter: ?draft.Drafter,
    /// The hyper connections in host memory, for passes with few rows. Only with cards.
    host_hyper: ?forward.HostHyper,
    draft_hyper: ?forward.HostHyper,
    card_chat: ?CardChat,
    /// The cards of `Device.cards`.
    tensix: ?*tensix.Tensix,
    cards: [tensix.max_cards]u8,
    card_count: usize,
    /// The rows of one call of a matrix product with the layout that the cards got, 32 or more.
    project_rows: usize,
    rows: forward.Batch,
    /// Reads table pages ahead. Null when it is off or the system has no support.
    prefetch: ?*Prefetch,
    status: api.Status,
    window: u32,
    qwen: engine_qwen.Engine,
    qwen_text: engine_qwen.Text,

    /// Opens the checkpoint directory `path`. `workers` must outlive the model. On an error
    /// everything is released, and `report` names the step that failed.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        workers: *Workers,
        options: Options,
        report: *Report,
    ) !*Model {
        report.* = .{ .threads = workers.threads };
        if (options.slots == 0 or options.slots > max_slots or options.window == 0) return error.Malformed;
        const slab = slabFor(options);
        if (slab < forward.max_rows or slab > forward.max_slab) return error.Malformed;
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.gpa = gpa;
        self.workers = workers;
        self.status = .{};
        self.tensix = null;
        self.draft = null;
        self.drafter = null;
        self.host_hyper = null;
        self.draft_hyper = null;
        self.card_chat = null;
        self.prefetch = null;
        errdefer if (self.host_hyper) |*h| h.free();
        errdefer if (self.draft_hyper) |*h| h.free();
        errdefer if (self.card_chat) |*c| c.free();
        self.card_count = 0;
        self.project_rows = forward.max_rows;
        self.window = options.window;

        {
            const json = readConfig(gpa, io, path) orelse return error.NotACheckpoint;
            defer gpa.free(json);
            self.config = try Config.fromJson(gpa, json);
        }
        errdefer self.config.deinit();
        report.layers = self.config.n_layers;
        report.vocab = self.config.vocab;
        reached(options, report, .config);

        report.step = .tokenizer;
        self.tokenizer_json = null;
        self.bpe = null;
        errdefer if (self.tokenizer_json) |json| gpa.free(json);
        if (options.tokenizer) {
            const file = try std.fs.path.join(gpa, &.{ path, "tokenizer.json" });
            defer gpa.free(file);
            self.tokenizer_json = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .unlimited);
            self.bpe = try tokenizer.HfBpe.init(gpa, self.tokenizer_json.?);
            reached(options, report, .tokenizer);
        }
        errdefer if (self.bpe) |*b| b.deinit();

        report.step = .files;
        {
            const shard = try firstShard(gpa, io, path);
            defer gpa.free(shard);
            self.store = try Store.open(gpa, io, shard, .{});
        }
        errdefer self.store.deinit();
        reached(options, report, .files);

        report.step = .workers;
        try workers.start(null);
        // Loading starts threads of its own, which need every core.
        workers.loosen();
        reached(options, report, .workers);
        var exec: Context = .{ .pool = workers.pool, .ways = workers.threads };

        report.step = .layers;
        var failed: loader.Failed = .{};
        self.weights = loader.Model.loadNamed(gpa, &self.store, self.config, &failed) catch |err| {
            report.setFault(failed.name());
            return err;
        };
        errdefer self.weights.deinit();
        if (options.drafts != 0) {
            if (options.drafts > draft.max_depth) return error.Malformed;
            self.draft = loader.Draft.loadNamed(gpa, &self.store, self.config, &failed) catch |err| {
                report.setFault(failed.name());
                return err;
            };
        }
        errdefer if (self.draft) |*d| d.deinit();
        reached(options, report, .layers);

        errdefer if (self.tensix) |card| card.close();
        switch (options.device) {
            .none => {},
            .cards => |wanted| try self.openCards(io, wanted, &exec, report, options),
        }

        report.step = .rows;
        const tables = if (builtin.is_test) gpa else huge.allocator;
        // Each pass of a slab takes the rows of one call of the matrices together.
        self.rows = try .allocProject(tables, &exec, &self.weights, self.config, slab, options.window, @min(self.project_rows, slab) / forward.max_rows * forward.max_rows);
        errdefer self.rows.free();
        self.prefetch = try Prefetch.start(gpa, io, &self.weights.ngram, workers, options.table_helpers);
        errdefer if (self.prefetch) |p| p.deinit();
        self.rows.prefetch = self.prefetch;
        if (self.tensix != null) self.rows.experts_rows = slab;
        if (self.tensix != null) {
            self.host_hyper = try .alloc(tables, &exec, self.config, self.weights.layers, self.weights.mixer);
            self.rows.host_hyper = &self.host_hyper.?;
            self.rows.cards = self.tensix.?.cardHyper();
            if (report.delta_write) {
                self.card_chat = try .alloc(tables, self.rows.cards.?, self.config);
                self.rows.card_chat = &self.card_chat.?;
            }
        }
        self.qwen = .init(exec, &self.weights, self.config, &self.rows, options.window, options.slots);
        self.qwen.kv_format = options.kv_cache;
        if (self.draft) |*d| {
            self.drafter = try .alloc(tables, d, &self.weights, self.config, forward.max_rows);
            if (self.tensix != null) {
                self.draft_hyper = try .alloc(tables, &exec, self.config, (&d.layer)[0..1], d.mixer);
                self.drafter.?.host_hyper = &self.draft_hyper.?;
                self.drafter.?.row_cost = draft.card_row_cost;
            }
            try self.qwen.enableDrafts(&self.drafter.?, options.drafts);
        }
        errdefer if (self.drafter) |*d| d.free();
        if (self.bpe) |*b| self.qwen_text = .init(b);
        reached(options, report, .rows);
        workers.fasten();
        return self;
    }

    /// Opens the cards and puts the matrices of `plan` on them. On an error the cards are closed
    /// and `report` says what went wrong.
    fn openCards(self: *Model, io: std.Io, wanted: anytype, exec: *Context, report: *Report, options: Options) !void {
        const gpa = self.gpa;
        report.step = .cards_open;
        var found: [tensix.max_cards]tensix.Found = undefined;
        if (wanted.cards.len == 0) {
            const list = tensix.probe(gpa, &found);
            for (list, self.cards[0..list.len]) |card, *to| to.* = card.ordinal;
            self.card_count = list.len;
        } else {
            if (wanted.cards.len > tensix.max_cards) return error.UnsupportedDeviceOptions;
            @memcpy(self.cards[0..wanted.cards.len], wanted.cards);
            self.card_count = wanted.cards.len;
        }
        report.card_count = self.card_count;
        report.card_list = self.cards;
        if (self.card_count == 0) return error.NoCards;
        const cards = self.cards[0..self.card_count];

        var held = try planWith(gpa, &self.weights, if (self.draft) |*d| d else null);
        defer held.deinit(gpa);
        report.card_matrices = 0;
        report.host_matrices = held.host;
        report.card_need = held.need;
        report.card_have = tensix.memory(gpa, cards, &report.bad_card) catch return error.CardUnavailable;
        if (report.card_have != 0 and report.card_need > report.card_have) return error.CardsTooSmall;
        const slab = slabFor(options);
        const reading = readingOn(&held, self.config, self.card_count, wanted.tiles, options, report.card_have);
        const copies = reading.copies;
        report.copies_dropped = reading.copies_dropped;
        report.copies_need = held.reading_need * self.card_count;
        report.hyper = reading.hyper;
        report.delta = reading.delta;
        report.experts = reading.experts;
        if (options.hyper) report.hyper_need = hyperBytes(self.config, self.card_count);
        if (options.delta) report.delta_need = deltaBytes(self.config, self.card_count);
        const rows_per_call = if (copies) tensix.callRows(true, self.card_count, slab) / forward.max_rows * forward.max_rows else forward.max_rows;
        report.project_rows = rows_per_call;
        self.project_rows = rows_per_call;

        const start = now(io);
        var card_options = cardOptions(cards, wanted.tiles, cardShape(self.config), slab);
        card_options.copies = copies;
        card_options.clock = wanted.clock;
        if (report.hyper == .cards) card_options.hyper = hyperShape(self.config);
        card_options.delta = report.delta == .cards;
        const card = try tensix.Tensix.open(gpa, io, card_options);
        errdefer card.close();
        reached(options, report, .cards_open);

        report.step = .cards;
        for (held.groups.items) |group| {
            for (group.slice()) |t| {
                card.addMatrixAs(t.?.*, if (copies and group.reads) .both else .split) catch |err| {
                    report.setFault(t.?.name);
                    return err;
                };
                report.card_matrices += 1;
                if (copies and group.reads) report.copied_matrices += 1;
            }
        }
        for (self.weights.layers) |*layer| {
            report.setFault(layer.experts.gate_up.name);
            try addExperts(gpa, card, &layer.experts, report.threads);
        }
        if (self.draft) |*d| try addExperts(gpa, card, &d.layer.experts, report.threads);
        if (report.hyper == .cards) {
            report.setFault("the hyper connections");
            addHyper(gpa, card, &self.weights, report.threads) catch |err| switch (err) {
                error.CardFull => {
                    report.hyper = .memory;
                    if (report.delta == .cards) report.delta = .hyper;
                    if (report.experts == .cards) report.experts = .hyper;
                },
                else => return err,
            };
        }
        if (report.delta == .cards) {
            report.setFault("the delta nets");
            addDelta(gpa, card, &self.weights, report.threads) catch |err| switch (err) {
                error.CardFull => report.delta = .memory,
                else => return err,
            };
        }
        report.delta_write = options.delta_write and report.delta == .cards;
        card.slab_experts = report.experts == .cards;
        report.fault_len = 0;
        report.card_bytes = card.engine.bytesUsed();
        report.card_ns = since(io, start);
        exec.tensix = card;
        self.tensix = card;
        self.status.bytes.store(report.card_bytes, .monotonic);
        self.status.set(.gpu, cards[0]);
        reached(options, report, .cards);
    }

    /// The numbers of the Tenstorrent cards that the model runs on, or none.
    pub fn cardList(self: *const Model) []const u8 {
        return self.cards[0..self.card_count];
    }

    /// Destroy every state and mark of the engine first. The rows and the cards go before the
    /// weights.
    pub fn close(self: *Model) void {
        const gpa = self.gpa;
        if (self.prefetch) |p| p.deinit();
        if (self.drafter) |*d| d.free();
        self.rows.free();
        if (self.host_hyper) |*h| h.free();
        if (self.draft_hyper) |*h| h.free();
        if (self.card_chat) |*c| c.free();
        if (self.tensix) |card| card.close();
        if (self.draft) |*d| d.deinit();
        self.weights.deinit();
        self.store.deinit();
        if (self.bpe) |*b| b.deinit();
        if (self.tokenizer_json) |json| gpa.free(json);
        self.config.deinit();
        gpa.destroy(self);
    }

    pub fn engine(self: *Model) api.Engine {
        return self.qwen.interface();
    }

    /// The most prompt tokens that one call of `prefill` reads in one pass.
    pub fn promptRows(self: *const Model) u32 {
        return @intCast(self.rows.width);
    }

    /// Null when the model was opened without its tokenizer.
    pub fn text(self: *Model) ?api.Text {
        return if (self.bpe != null) self.qwen_text.text() else null;
    }

    /// Positions a server or a chat keeps per conversation when the caller does not say.
    pub fn serveWindow(self: *const Model) u32 {
        return self.window;
    }

    pub fn placement(self: *const Model) api.Placement {
        return self.status.placement();
    }

    pub fn deviceBytes(self: *const Model) u64 {
        return self.status.bytes.load(.monotonic);
    }
};

fn reached(options: Options, report: *const Report, step: Step) void {
    if (options.watch) |watch| watch.call(watch.ctx, report, step);
}

fn now(io: std.Io) std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.now(io, .awake);
}

fn since(io: std.Io, start: std.Io.Clock.Timestamp) u64 {
    return @intCast(@max(0, start.durationTo(now(io)).raw.nanoseconds));
}
