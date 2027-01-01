//! Opens a Mistral 5 Nano checkpoint directory and gives it to the engine interface.
//!
//!     var workers = try Workers.init(gpa, io, .{});
//!     defer workers.deinit() catch {};
//!     var report: nemo_model.Report = .{};
//!     const model = try nemo_model.Model.open(gpa, io, "mistral-5-nano", &workers, .{}, &report);
//!     defer model.close();
//!     const state = try model.engine().create(gpa, 4096);
//!     defer model.engine().destroy(gpa, state);

const std = @import("std");
const weights_mod = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const engine_mod = @import("engine.zig");
const engine_nemo = @import("engine_nemo.zig");
const jit = @import("jit.zig");
const loader = @import("nemo_loader.zig");
const near_experts = @import("near_experts.zig");
const huge = @import("huge.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const tensix = @import("tensix.zig");
const latent_moe = @import("latent_moe.zig");
const mxfp4_int = @import("mxfp4_int.zig");
const Context = @import("Context.zig").Context;
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Workers = @import("Workers.zig").Workers;

const expert_list = @import("expert_list.zig");
const Allocator = std.mem.Allocator;
const Store = weights_mod.Store;
const resident = engine_nemo.resident;

const first_shard = "consolidated-00001-of-00004.safetensors";
/// Device memory kept free of weights, for the kernels and their buffers.
const device_reserve = 2 << 30;

/// Positions that a server or a chat keeps per conversation unless told otherwise.
const serve_window = 16384;

/// The longest window and the most conversations with `Device.full`.
pub const full_window = resident.capacity;
pub const full_slots = resident.max_slots;
/// The most conversations with `Device.tenstorrent`.
pub const card_slots = engine_nemo.max_rows;
pub const block_bytes = resident.block_bytes;
pub const max_block = nemo_batch.max_block;
/// How `Device.full` divides the layers over several devices.
pub const share = resident.share;

pub const DenseQuant = loader.DenseQuant;

/// How the host multiplies the routed experts.
pub const ExpertMath = enum { exact, integer };

/// Where the routed experts are. Without `vram` they all stay on the host.
pub const ExpertLoad = enum {
    /// Mapped from the files, so an expert is read when a token first needs it.
    demand,
    /// The whole checkpoint is read into memory at the start. When the experts are copied to
    /// the work groups, that copy takes its place.
    ram,
    /// The first experts of `Options.expert_lists` go to the device, as many as fit. The others
    /// are as in `demand`.
    vram,
    /// As `vram`, with the others as in `ram`.
    vram_ram,

    pub fn onDevice(self: ExpertLoad) bool {
        return self == .vram or self == .vram_ram;
    }
    fn inMemory(self: ExpertLoad) bool {
        return self == .ram or self == .vram_ram;
    }
};

/// Device memory that stays free of listed experts when nothing else sets a budget.
const expert_spare = 512 << 20;

pub const Device = union(enum) {
    /// Everything runs on the host.
    none,
    /// The dense matrices go to the NVIDIA device as far as they fit. The experts stay on the
    /// host.
    dense: struct {
        ordinal: u32 = 0,
        /// Bytes of weights that may go up. Null takes the memory of the device less a reserve.
        budget: ?usize = null,
    },
    /// The state, the dense layers and the drafting head stay on the device. It needs
    /// a `dense_quant` other than `none`, integer experts and a draft depth of one. A model that
    /// does not fit runs on the host, and the report says so. Block prefill reads the experts
    /// from the shards of the checkpoint, so it stays off when an overlay replaces any of them.
    full: struct {
        ordinal: u32 = 0,
        slots: usize = 1,
        block_prefill: bool = true,
        /// Devices that run the layers in turn, in place of `ordinal`. With more than one there
        /// is no block prefill, and the experts stay on the host.
        cuts: []const share.Cut = &.{},
    },
    /// The dense matrices and all routed experts go on Tenstorrent cards, split over the cards in
    /// turn. The matrices must be bf16, so `dense_quant` stays `none`. There is no expert list. A batch of 32 rows steps `slots`
    /// states together, and a prompt is read in rows. A drafting head goes on the cards too and takes one slot. The experts come through the views of the
    /// model, so an overlay applies to them.
    tenstorrent: struct {
        /// Card numbers. Empty takes every card that opens.
        cards: []const u8 = &.{},
        tiles: usize = 119,
        clock: tensix.ClockMode = .auto,
        slots: usize = 1,
        /// The most prompt tokens that one pass reads, 32 to `max_block`. With more than 32 the matrices
        /// of reading also get a copy on every card, when they fit, so that each card takes rows of its
        /// own.
        block: usize = max_block,
    },
};

pub const Options = struct {
    /// Directories whose index lists tensors that replace those of the model. Later ones win.
    overlays: []const []const u8 = &.{},
    /// When false, `text` returns null.
    tokenizer: bool = true,
    dense_quant: DenseQuant = .none,
    /// With `integer` and workers that are grouped `by_node`, each work group gets a copy of its
    /// rows of every routed expert.
    expert_math: ExpertMath = .exact,
    /// Copies the matrices that every token reads into memory spread over the memory nodes.
    resident: bool = false,
    expert_load: ExpertLoad = .demand,
    /// Files that `expert_list.parse` reads. The first one has priority. For `vram` with `Device.full`
    /// or a later `Model.place` in the full mode.
    expert_lists: []const []const u8 = &.{},
    device: Device = .none,
    /// Tokens the drafting head proposes per pass. Null leaves the head out.
    draft_depth: ?usize = null,
    watch: ?Watch = null,
};

/// What `open` does, in this order. A step that the options leave out is not reported.
pub const Step = enum { config, expert_lists, tokenizer, files, overlay, workers, layers, near_experts, dense_quant, resident, device, head, head_quant, head_device, device_model, cards_open, cards };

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
    /// Overlays applied so far. After an error in `overlay` this is the index of the bad one.
    overlays: usize = 0,
    quant: loader.QuantStats = .{},
    quant_ns: u64 = 0,
    /// The copies of the routed experts for the work groups.
    near_bytes: usize = 0,
    near_ns: u64 = 0,
    /// Experts in the lists, and how many of them the device took.
    listed_experts: usize = 0,
    fixed_experts: usize = 0,
    resident_bytes: usize = 0,
    resident_ns: u64 = 0,
    device_bytes: usize = 0,
    device_ns: u64 = 0,
    head_device_bytes: usize = 0,
    /// Set by `device_model`: whether block prefill is off because of an overlay.
    block_refused: bool = false,
    /// The Tenstorrent cards in use, the bytes of card memory that the weights take and the time
    /// that loading them took.
    card_count: usize = 0,
    card_list: [tensix.max_cards]u8 = undefined,
    card_bytes: u64 = 0,
    card_ns: u64 = 0,
    /// After `error.CardsTooSmall`: the card memory that the weights need at least, and the
    /// memory of the cards. After `error.CardUnavailable`: the card that did not open.
    card_need: u64 = 0,
    card_have: u64 = 0,
    bad_card: u8 = 0,
    /// After a failed load of the cards: the matrices and expert layers that went on before it.
    card_matrices: usize = 0,
    card_layers: usize = 0,
    card_layers_all: usize = 0,
    /// The matrices with a copy on every card, and the card memory that the copies need. They are left
    /// out when the cards have no room for them.
    card_copies: usize = 0,
    card_copies_need: u64 = 0,
    card_copies_dropped: bool = false,

    fault_buffer: [256]u8 = undefined,
    fault_len: usize = 0,

    /// The numbers of the cards in use.
    pub fn cards(self: *const Report) []const u8 {
        return self.card_list[0..self.card_count];
    }

    /// The tensor that an overlay failed on.
    pub fn fault(self: *const Report) []const u8 {
        return self.fault_buffer[0..self.fault_len];
    }

    fn setFault(self: *Report, name: []const u8) void {
        self.fault_len = @min(name.len, self.fault_buffer.len);
        @memcpy(self.fault_buffer[0..self.fault_len], name[0..self.fault_len]);
    }
};

/// Returns the contents of `params.json` when `path` is a checkpoint directory of this model.
pub fn readParams(gpa: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    const file = std.fs.path.join(gpa, &.{ path, "params.json" }) catch return null;
    defer gpa.free(file);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .unlimited) catch return null;
    if (NemoConfig.isParams(bytes)) return bytes;
    gpa.free(bytes);
    return null;
}

/// Device memory for `Device.full` with this many conversations.
pub fn fullNeed(slots: usize, block_prefill: bool, dense: DenseQuant) jit.Need {
    var need = resident.deviceNeed(slots, block_prefill, if (dense.withHead()) .q8 else .bf16, if (dense.fourBit()) .q4 else .q8);
    need.whole = true;
    return need;
}

fn expertView(ctx: *const anyopaque, layer: usize, e: usize, part: near_experts.Part) loader.Error!weights_mod.Mxfp4.ExpertView {
    const weights: *const loader.NemoModel = @ptrCast(@alignCast(ctx));
    return weights.expert(layer, e, part);
}

/// The experts that `options` wants on the device, in order.
pub fn readPicks(gpa: Allocator, io: std.Io, options: Options) ![]expert_list.Pick {
    if (!options.expert_load.onDevice()) return &.{};
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const texts = try arena.allocator().alloc([]const u8, options.expert_lists.len);
    for (texts, options.expert_lists) |*text, path| text.* = try std.Io.Dir.cwd().readFileAlloc(io, path, arena.allocator(), .limited(16 << 20));
    const picks = try expert_list.parse(gpa, texts, resident.fixed.layers, resident.fixed.ids);
    if (picks.len == 0) {
        gpa.free(picks);
        return error.BadExpertList;
    }
    return picks;
}

/// Device memory that the model at `path` takes with these options, read from the headers of
/// the checkpoint.
pub fn deviceNeed(gpa: Allocator, io: std.Io, path: []const u8, options: Options) !jit.Need {
    switch (options.device) {
        .none, .tenstorrent => return .{},
        .full => |wanted| {
            var need = fullNeed(wanted.slots, wanted.block_prefill, options.dense_quant);
            const picks = try readPicks(gpa, io, options);
            defer gpa.free(picks);
            need.other += resident.fixed.need(picks.len);
            return need;
        },
        .dense => {},
    }
    const params = readParams(gpa, io, path) orelse return error.NotACheckpoint;
    defer gpa.free(params);
    var config = try NemoConfig.fromParams(gpa, params);
    defer config.deinit();
    const shard = try std.fs.path.join(gpa, &.{ path, first_shard });
    defer gpa.free(shard);
    var store = try Store.open(gpa, io, shard, .{});
    defer store.deinit();
    var weights = try loader.load(gpa, &store, config);
    defer weights.deinit();
    var head: ?loader.MtpWeights = if (options.draft_depth != null) try loader.loadMtp(gpa, &store, config) else null;
    defer if (head) |*w| w.deinit();
    return loader.deviceNeed(gpa, &weights, if (head) |*w| w else null, options.dense_quant);
}

/// Applies the overlays to the headers alone. On an error `report` names the overlay and the
/// tensor, as `Model.open` does.
pub fn checkOverlays(gpa: Allocator, io: std.Io, path: []const u8, overlays: []const []const u8, report: *Report) !void {
    report.* = .{ .step = .overlay };
    const shard = try std.fs.path.join(gpa, &.{ path, first_shard });
    defer gpa.free(shard);
    var store = try Store.open(gpa, io, shard, .{});
    defer store.deinit();
    for (overlays) |dir| {
        store.addOverlay(io, dir) catch |err| {
            report.setFault(store.fault());
            return err;
        };
        report.overlays += 1;
    }
}

/// What an error of the overlay step means.
pub fn overlayReason(err: anyerror) []const u8 {
    return switch (err) {
        error.OverlayMismatch => "the tensor differs from the base in dtype or shape",
        error.OverlayUnknownTensor => "the base has no tensor of that name",
        error.MissingShard => "no index or shard file found",
        else => @errorName(err),
    };
}

/// Where `Model.place` puts an open model.
pub const Place = struct {
    block_prefill: bool = true,
    /// The ordinal of the NVIDIA device.
    device: u32 = 0,
    /// Device memory for everything, of which `deviceNeed` tells the parts.
    budget: usize,
    mode: union(enum) {
        /// As `Device.dense`. What does not fit stays on the host.
        dense,
        /// As `Device.full`, with this many conversations.
        full: usize,
    } = .dense,
};

pub const Model = struct {
    gpa: Allocator,
    config: NemoConfig,
    tekken_json: ?[]u8,
    tekken: ?tokenizer.Tekken,
    store: Store,
    workers: *Workers,
    kernels: ?mxfp4_int.Kernels,
    near: ?near_experts.Near,
    weights: loader.NemoModel,
    head: ?loader.MtpWeights,
    device: ?jit.Compute,
    /// `device`, for the context of every state. Null while the matrices are on the host.
    live: ?*jit.Compute,
    device_model: ?resident.Model,
    /// The cards of `Device.tenstorrent`, and the rows that step the states on them.
    tensix: ?*tensix.Tensix,
    rows: ?nemo_batch.Batch,
    cards: [tensix.max_cards]u8,
    card_count: usize,
    status: engine_mod.Status,
    prompt_span: std.atomic.Value(usize),
    /// The thread that opened the model, which is the one that can use a device.
    owner: std.Thread.Id,
    dense_quant: DenseQuant,
    /// Whether an overlay replaces routed experts.
    new_experts: bool,
    picks: []expert_list.Pick,
    nemo: engine_nemo.Nemo,
    nemo_text: engine_nemo.NemoText,

    /// Opens the checkpoint directory `path`. The thread that calls this is the one that can
    /// run the device. `workers` must outlive the model. On an error everything is released, and
    /// `report` names the step that failed.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        workers: *Workers,
        options: Options,
        report: *Report,
    ) !*Model {
        report.* = .{ .threads = workers.threads };
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.gpa = gpa;
        self.workers = workers;
        self.owner = std.Thread.getCurrentId();
        self.dense_quant = options.dense_quant;
        self.status = .{};
        self.prompt_span = .init(0);
        self.live = null;
        self.tensix = null;
        self.rows = null;
        self.card_count = 0;

        const full = options.device == .full;
        const cards = options.device == .tenstorrent;
        const near = workers.by_node and options.expert_math == .integer and !cards;
        if (cards and !cardOptionsFit(options)) return error.UnsupportedDeviceOptions;
        if (full and (options.dense_quant == .none or options.expert_math != .integer or (options.draft_depth orelse 1) != 1)) return error.UnsupportedDeviceOptions;
        if (full and options.device.full.cuts.len > 1 and options.expert_load.onDevice()) return error.UnsupportedDeviceOptions;
        {
            const params = readParams(gpa, io, path) orelse return error.NotACheckpoint;
            defer gpa.free(params);
            self.config = try NemoConfig.fromParams(gpa, params);
        }
        errdefer self.config.deinit();
        if (full and !resident.supports(self.config)) return error.UnsupportedDeviceShape;
        const all = [_]share.Cut{.{ .ordinal = if (full) options.device.full.ordinal else 0, .sublayers = self.config.kinds.len }};
        const cuts = if (full and options.device.full.cuts.len != 0) options.device.full.cuts else &all;
        if (full) {
            var held: [share.max_parts]share.Share = undefined;
            _ = try share.split(self.config.kinds, cuts, &held);
        }
        reached(options, report, .config);

        report.step = .expert_lists;
        self.picks = try readPicks(gpa, io, options);
        errdefer gpa.free(self.picks);
        report.listed_experts = self.picks.len;

        report.step = .tokenizer;
        self.tekken_json = null;
        self.tekken = null;
        errdefer if (self.tekken_json) |json| gpa.free(json);
        if (options.tokenizer) {
            const file = try std.fs.path.join(gpa, &.{ path, "tekken.json" });
            defer gpa.free(file);
            self.tekken_json = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .unlimited);
            self.tekken = try tokenizer.Tekken.init(gpa, self.tekken_json.?);
            reached(options, report, .tokenizer);
        }
        errdefer if (self.tekken) |*t| t.deinit();

        report.step = .files;
        {
            const shard = try std.fs.path.join(gpa, &.{ path, first_shard });
            defer gpa.free(shard);
            self.store = try Store.open(gpa, io, shard, .{ .residency = if (options.expert_load.inMemory() and !near) .resident else .mapped });
        }
        errdefer self.store.deinit();
        reached(options, report, .files);

        report.step = .overlay;
        for (options.overlays) |dir| {
            self.store.addOverlay(io, dir) catch |err| {
                report.setFault(self.store.fault());
                return err;
            };
            report.overlays += 1;
            reached(options, report, .overlay);
        }

        self.new_experts = self.store.replaces(weights_mod.Mxfp4.isExpert);

        report.step = .workers;
        try workers.start(null);
        reached(options, report, .workers);
        var context: Context = .{ .live = &self.live, .pool = workers.pool, .ways = workers.threads };

        report.step = .layers;
        self.weights = try loader.load(gpa, &self.store, self.config);
        errdefer self.weights.deinit();
        self.kernels = null;
        if (options.expert_math == .integer) self.kernels = try mxfp4_int.Kernels.init(gpa);
        errdefer if (self.kernels) |*k| k.deinit();
        reached(options, report, .layers);

        report.step = .near_experts;
        self.near = null;
        errdefer if (self.near) |*n| n.deinit();
        if (near) {
            const start = now(io);
            self.near = try .init(gpa, io, &context, workers.cluster.?.groups, .{
                .ctx = &self.weights,
                .layers = self.weights.moe.len,
                .experts = self.weights.num_experts,
                .latent = self.config.moe.expert_latent_dim,
                .hidden = self.config.moe.expert_hidden_dim,
                .view = expertView,
            });
            self.weights.near = &self.near.?;
            report.near_bytes = self.near.?.total;
            report.near_ns = since(io, start);
            reached(options, report, .near_experts);
        }

        report.step = .dense_quant;
        if (options.dense_quant != .none) {
            const start = now(io);
            report.quant = try loader.quantizeDense(gpa, &context, io, &self.weights, options.dense_quant, loader.device_floor);
            report.quant_ns = since(io, start);
            reached(options, report, .dense_quant);
        }

        report.step = .resident;
        if (options.resident) {
            const start = now(io);
            report.resident_bytes = try loader.placeResident(gpa, io, &self.weights);
            report.resident_ns = since(io, start);
            reached(options, report, .resident);
        }

        report.step = .device;
        var room: usize = 0;
        self.device = null;
        errdefer if (self.device) |*engine_device| engine_device.deinit();
        if (options.device == .dense) {
            self.device = try jit.Compute.initNamed(gpa, "nvidia", options.device.dense.ordinal);
            const compute = &self.device.?;
            compute.meter = &self.status.bytes;
            self.live = compute;
            const total: usize = @intCast(compute.device.info().total_memory_bytes orelse 12 << 30);
            const budget = options.device.dense.budget orelse total -| device_reserve;
            const start = now(io);
            report.device_bytes = try loader.placeDevice(gpa, &self.weights, compute, budget);
            room = budget -| report.device_bytes;
            report.device_ns = since(io, start);
            reached(options, report, .device);
        }

        report.step = .head;
        self.head = null;
        errdefer if (self.head) |*w| w.deinit();
        if (options.draft_depth != null) {
            self.head = try loader.loadMtp(gpa, &self.store, self.config);
            reached(options, report, .head);
            report.step = .head_quant;
            if (options.dense_quant != .none) {
                _ = try loader.quantizeMtp(&context, io, &self.head.?, options.dense_quant, loader.device_floor);
                reached(options, report, .head_quant);
            }
            report.step = .head_device;
            if (self.device) |*compute| {
                report.head_device_bytes = try loader.placeMtpDevice(&self.head.?, compute, room);
                reached(options, report, .head_device);
            }
        }

        report.step = .cards_open;
        errdefer if (self.rows) |*batch| batch.free();
        errdefer if (self.tensix) |card| card.close();
        if (options.device == .tenstorrent) try self.openCards(io, options, &context, report);

        report.step = .device_model;
        self.device_model = null;
        switch (options.device) {
            .full => |wanted| {
                const block_prefill = wanted.block_prefill and cuts.len == 1;
                self.device_model = try resident.Model.init(gpa, self.config.kinds, cuts, &self.weights, if (self.head) |*w| w else null, wanted.slots, block_prefill and !self.new_experts);
                report.block_refused = block_prefill and self.new_experts;
            },
            else => {},
        }

        if (self.device_model) |*m| {
            report.fixed_experts = m.fixExperts(&self.weights, self.picks, self.picks.len, expert_spare) catch |err| {
                try m.deinit();
                return err;
            };
            m.prove() catch |err| {
                try m.deinit();
                return err;
            };
            m.meter = &self.status.bytes;
            m.prompt_span = &self.prompt_span;
            report.device_bytes = m.deviceBytes();
            self.status.bytes.store(report.device_bytes, .monotonic);
            self.status.set(.gpu, m.ordinal());
        } else if (self.device) |*compute| {
            const wanted = try loader.deviceWanted(gpa, &self.weights, if (self.head) |*w| w else null);
            self.status.set(if (report.device_bytes + report.head_device_bytes < wanted) .partial else .gpu, compute.device.info().id.ordinal);
        }
        if (full) reached(options, report, .device_model);
        self.nemo = .init(context, &self.weights, self.config, if (self.head) |*w| w else null, options.draft_depth orelse 1, 0);
        self.nemo.adaptive = true;
        if (self.device_model) |*m| self.nemo.device_model = m;
        if (self.rows) |*batch| self.nemo.useRows(batch, @intCast(options.device.tenstorrent.slots));
        if (self.kernels) |*k| self.nemo.kernels = k;
        if (self.tekken) |*t| self.nemo_text = .init(t);
        return self;
    }

    /// Opens the cards, puts the matrices and all experts on them and makes the rows. On an error
    /// the cards are closed and `report` says what went wrong.
    fn openCards(self: *Model, io: std.Io, options: Options, context: *Context, report: *Report) !void {
        const gpa = self.gpa;
        const wanted = options.device.tenstorrent;
        var found: [tensix.max_cards]tensix.Found = undefined;
        const list = if (wanted.cards.len == 0) tensix.probe(gpa, &found) else found[0..0];
        if (wanted.cards.len == 0) {
            for (list, self.cards[0..list.len]) |card, *to| to.* = card.ordinal;
            self.card_count = list.len;
        } else {
            @memcpy(self.cards[0..wanted.cards.len], wanted.cards);
            self.card_count = wanted.cards.len;
        }
        report.card_count = self.card_count;
        report.card_list = self.cards;
        const head: ?*loader.MtpWeights = if (self.head) |*w| w else null;
        report.card_layers_all = self.weights.moe.len + @intFromBool(head != null);
        if (self.card_count == 0) return error.NoCards;
        const cards = self.cards[0..self.card_count];

        report.card_have = tensix.memory(gpa, cards, &report.bad_card) catch return error.CardUnavailable;
        report.card_need = try cardNeed(gpa, &self.weights, head);
        if (report.card_have != 0 and report.card_need > report.card_have) return error.CardsTooSmall;
        report.card_copies_need = try copiesNeed(gpa, &self.weights, head, cards.len);
        const copies = copiesFit(wanted.block, cards.len, report.card_need, report.card_copies_need, report.card_have);
        report.card_copies_dropped = !copies and wanted.block > engine_nemo.max_rows and cards.len > 1;

        const start = now(io);
        const card = try tensix.Tensix.open(gpa, io, .{ .cards = cards, .tiles = wanted.tiles, .clock = wanted.clock, .rows = wanted.block, .copies = copies });
        errdefer card.close();
        reached(options, report, .cards_open);

        report.step = .cards;
        try loadCards(gpa, card, &self.weights, head, copies, report);
        report.card_bytes = card.engine.bytesUsed();
        report.card_ns = since(io, start);

        context.tensix = card;
        var shape_state = try nemo.State.alloc(gpa, context, &self.weights, self.config, 2);
        defer shape_state.free();
        var batch = try nemo_batch.Batch.alloc(huge.allocator, &shape_state, self.config, wanted.block);
        errdefer batch.free();
        if (self.kernels != null) try batch.moe.useInteger(batch.gpa, shape_state.moe.shape);

        self.tensix = card;
        self.rows = batch;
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
        if (self.device_model) |*m| m.deinit() catch |err| {
            std.log.err("Nemo device did not settle on close: {t}", .{err});
            return;
        };
        if (self.rows) |*batch| batch.free();
        if (self.tensix) |card| card.close();
        if (self.device) |*compute| compute.deinit();
        if (self.head) |*w| w.deinit();
        if (self.kernels) |*k| k.deinit();
        if (self.near) |*n| n.deinit();
        self.weights.deinit();
        self.store.deinit();
        if (self.tekken) |*t| t.deinit();
        if (self.tekken_json) |json| gpa.free(json);
        gpa.free(self.picks);
        self.config.deinit();
        gpa.destroy(self);
    }

    pub fn engine(self: *Model) engine_mod.Engine {
        return self.nemo.interface();
    }

    /// Positions a server or a chat keeps per conversation when the caller does not say.
    pub fn serveWindow(self: *const Model) u32 {
        return if (self.device_model != null) resident.capacity else serve_window;
    }

    /// Writes what the passes on the cards did since the model opened, and where their time went.
    pub fn printPasses(self: *const Model, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const batch = if (self.rows) |*batch| batch else return;
        try batch.reading.print(w, "reading");
        try batch.writing.print(w, "writing");
        const drafts = batch.spent[@backingInt(nemo_batch.Part.draft)];
        if (drafts != 0) try w.print("the drafting head took {d:.0} ms in total\n", .{@as(f64, @floatFromInt(drafts)) / 1e6});
    }

    /// The rows of the widest pass that reads a prompt, or zero when the model has no such pass.
    pub fn promptRows(self: *const Model) usize {
        return if (self.rows) |*batch| batch.width else 0;
    }

    /// The experts run on the host in every mode. With a device, the other matrices run there.
    pub fn placement(self: *const Model) engine_mod.Placement {
        return self.status.placement();
    }

    /// The NVIDIA device the model runs on, when it has one.
    pub fn deviceOrdinal(self: *const Model) ?u32 {
        return self.status.device();
    }

    /// Device memory in the buffers now. Any thread may ask.
    pub fn deviceBytes(self: *const Model) u64 {
        return self.status.bytes.load(.monotonic);
    }

    /// Moves an open model to an NVIDIA device, with the same thread that opened it. On an error
    /// it goes on where it was, and `deviceBytes` is not zero if the device kept
    /// memory. In the dense mode its states stay valid. The full mode keeps the states on the
    /// device, so there must be none, and fails with `StatesOpen` otherwise.
    pub fn place(self: *Model, where: Place) !void {
        try self.checkPlace(where);
        const slots = switch (where.mode) {
            .dense => return self.placeOn(try jit.Compute.initNamed(self.gpa, "nvidia", where.device), where.budget),
            .full => |slots| slots,
        };
        if (self.nemo.open != 0) return error.StatesOpen;
        if (self.dense_quant == .none or self.kernels == null or self.nemo.depth != 1) return error.UnsupportedDeviceOptions;
        if (!resident.supports(self.config)) return error.UnsupportedDeviceShape;
        if (slots == 0 or slots > resident.max_slots) return error.ResidentCapacity;
        const block_prefill = where.block_prefill and !self.new_experts;
        if (where.budget < fullNeed(slots, block_prefill, self.dense_quant).total()) return error.BudgetTooSmall;
        const all = [_]share.Cut{.{ .ordinal = where.device, .sublayers = self.config.kinds.len }};
        self.device_model = resident.Model.init(self.gpa, self.config.kinds, &all, &self.weights, if (self.head) |*w| w else null, slots, block_prefill) catch |err| switch (err) {
            error.ResidentCapacity => return error.BudgetTooSmall,
            else => return err,
        };
        const m = &self.device_model.?;
        const spare = where.budget - jit.Need.session -| m.deviceBytes() -| resident.fixed.need(1);
        const room = if (where.budget - jit.Need.session < m.deviceBytes() + resident.fixed.need(1)) 0 else 1 + spare / resident.fixed.expert_bytes;
        _ = m.fixExperts(&self.weights, self.picks, room, 0) catch |err| {
            try self.remove();
            return err;
        };
        m.meter = &self.status.bytes;
        m.prompt_span = &self.prompt_span;
        self.status.bytes.store(m.deviceBytes(), .monotonic);
        self.status.set(.cpu, where.device);
        if (m.deviceBytes() > where.budget - jit.Need.session) {
            try self.remove();
            return error.BudgetTooSmall;
        }
        m.prove() catch |err| {
            try self.remove();
            return err;
        };
        self.nemo.device_model = m;
        self.startWarmup();
        self.status.set(.gpu, where.device);
    }

    /// Begins to prepare block prefill in the background, when the model has it.
    pub fn startWarmup(self: *Model) void {
        const m = if (self.device_model) |*m| m else return;
        // It wants a store of the shards with the experts, and overlay shards have none here.
        var store = self.store;
        store.shards = store.shards[0..store.base_shards];
        var view = self.weights;
        view.store = &store;
        m.startWarmup(&view);
    }

    fn checkPlace(self: *const Model, where: Place) !void {
        if (self.device != null or self.device_model != null or self.tensix != null) return error.AlreadyPlaced;
        if (self.owner != std.Thread.getCurrentId()) return error.WrongThread;
        if (where.budget < jit.Need.session + jit.scratch_room) return error.BudgetTooSmall;
    }

    /// The dense mode of `place` with a device that is open already. Takes it over, also on an
    /// error.
    pub fn placeOn(self: *Model, compute: jit.Compute, budget: usize) !void {
        var next = compute;
        const ordinal = next.device.info().id.ordinal;
        self.checkPlace(.{ .budget = budget }) catch |err| {
            next.deinit();
            return err;
        };
        errdefer {
            next.deinit();
            self.status.setLost(ordinal);
        }
        next.meter = &self.status.bytes;
        next.limit = budget - jit.Need.session;
        self.status.bytes.store(0, .monotonic);

        const head = if (self.head) |*w| w else null;
        var placed = try loader.placeDevice(self.gpa, &self.weights, &next, std.math.maxInt(usize));
        if (head) |w| placed += try loader.placeMtpDevice(w, &next, std.math.maxInt(usize) - placed);
        const wanted = try loader.deviceWanted(self.gpa, &self.weights, head);
        try loader.proveDevice(self.gpa, &self.weights, head, &next);

        self.device = next;
        self.live = &self.device.?;
        self.status.set(if (placed < wanted) .partial else .gpu, ordinal);
    }

    /// Moves the model back to the host, with the thread that placed it. In the dense mode its
    /// states stay valid. The full mode fails with `StatesOpen` while there are any. Otherwise
    /// the model leaves the device also on an error, but `deviceBytes` then counts what the
    /// device did not give back.
    pub fn remove(self: *Model) !void {
        if (self.device == null and self.device_model == null) return error.NotPlaced;
        if (self.owner != std.Thread.getCurrentId()) return error.WrongThread;
        const ordinal = self.status.device();
        if (self.device_model) |*m| {
            if (self.nemo.open != 0) return error.StatesOpen;
            self.nemo.device_model = null;
            self.status.set(.cpu, ordinal);
            try m.deinit();
            self.device_model = null;
            self.status.bytes.store(0, .monotonic);
        } else {
            var old = self.device.?;
            self.live = null;
            self.device = null;
            self.status.set(.cpu, ordinal);
            try old.release();
        }
        self.status.set(.cpu, null);
    }

    /// Null when the model was opened without its tokenizer.
    pub fn text(self: *Model) ?engine_mod.Text {
        return if (self.tekken != null) self.nemo_text.text() else null;
    }
};

/// Whether the options of the model fit `Device.tenstorrent`.
fn cardOptionsFit(options: Options) bool {
    const wanted = options.device.tenstorrent;
    return options.dense_quant == .none and (options.draft_depth == null or wanted.slots == 1) and !options.expert_load.onDevice() and
        wanted.slots >= 1 and wanted.slots <= engine_nemo.max_rows and wanted.cards.len <= tensix.max_cards and
        wanted.block >= engine_nemo.max_rows and wanted.block <= max_block;
}

/// The least card memory that the weights take. The cards keep each value in 8 bits and each tile of
/// 1,024 values has 64 bytes of exponents. Blocks that are not full take more.
fn cardNeed(gpa: Allocator, weights: *loader.NemoModel, head: ?*loader.MtpWeights) !u64 {
    var list: std.ArrayList(*weights_mod.Tensor) = .empty;
    defer list.deinit(gpa);
    try loader.tokenMatrices(weights, &list, gpa);
    if (head) |w| try list.appendSlice(gpa, &loader.mtpMatrices(w));
    var sum: u64 = 0;
    for (list.items) |t| sum += t.data.len / 2;
    for (0..weights.moe.len) |layer| {
        for (0..weights.num_experts) |e| {
            for ([_]weights_mod.Mxfp4.Which{ .w1, .w2 }) |which| {
                const view = try weights.expert(layer, e, which);
                sum += 2 * view.w.data.len;
            }
        }
    }
    if (head) |w| for (0..weights.num_experts) |e| {
        for ([_]weights_mod.Mxfp4.Which{ .w1, .w2 }) |which| sum += 2 * (try w.expert(e, which)).w.data.len;
    };
    return sum / 1024 * 1088;
}

/// The matrices that every token of a prompt needs. The output head is for the last one only, and the
/// drafting head needs what its cache holds.
fn readingMatrices(gpa: Allocator, weights: *loader.NemoModel, head: ?*loader.MtpWeights) ![]*weights_mod.Tensor {
    var list: std.ArrayList(*weights_mod.Tensor) = .empty;
    errdefer list.deinit(gpa);
    try loader.tokenMatrices(weights, &list, gpa);
    var kept: usize = 0;
    for (list.items) |t| if (t != &weights.output) {
        list.items[kept] = t;
        kept += 1;
    };
    list.shrinkRetainingCapacity(kept);
    if (head) |w| try list.appendSlice(gpa, &.{ &w.linear, &w.sparse.wk, &w.sparse.wv, &w.sparse.indexer.wk });
    return list.toOwnedSlice(gpa);
}

/// The card memory that a copy of the matrices of reading on each of `cards` cards takes. A block has
/// 128 outputs also when the matrix ends before.
fn copiesNeed(gpa: Allocator, weights: *loader.NemoModel, head: ?*loader.MtpWeights, cards: usize) !u64 {
    const list = try readingMatrices(gpa, weights, head);
    defer gpa.free(list);
    var sum: u64 = 0;
    for (list) |t| sum += std.mem.alignForward(u64, t.dims[0], 128) * t.dims[1];
    return sum / 1024 * 1088 * cards;
}

/// Whether the copies go on the cards. Five percent of the memory stays free for what the estimate
/// misses.
fn copiesFit(block: usize, cards: usize, need: u64, copies: u64, have: u64) bool {
    if (tensix.callRows(true, cards, block) < 2 * engine_nemo.max_rows) return false;
    return have == 0 or (need + copies) / 20 * 21 <= have;
}

/// Puts every dense matrix and the experts of every layer on the cards. With `copies` the matrices of
/// reading also go on every card. A matrix that is not bf16 fails with `error.NotBf16`, and `report.fault` names it.
fn loadCards(gpa: Allocator, card: *tensix.Tensix, weights: *loader.NemoModel, head: ?*loader.MtpWeights, copies: bool, report: *Report) !void {
    const reading = if (copies) try readingMatrices(gpa, weights, head) else &.{};
    defer gpa.free(reading);
    var list: std.ArrayList(*weights_mod.Tensor) = .empty;
    defer list.deinit(gpa);
    try loader.tokenMatrices(weights, &list, gpa);
    if (head) |w| try list.appendSlice(gpa, &loader.mtpMatrices(w));
    for (list.items) |t| {
        if (t.quant != .bf16) {
            report.setFault(t.name);
            return error.NotBf16;
        }
        const both = std.mem.indexOfScalar(*weights_mod.Tensor, reading, t) != null;
        try card.addMatrixAs(t.*, if (both) .both else .split);
        report.card_copies += @intFromBool(both);
        report.card_matrices += 1;
    }
    for (0..weights.moe.len) |layer| {
        const own: latent_moe.ModelExperts = .{ .model = weights, .moe_slot = layer };
        try card.addLayer(layer, weights.num_experts, own.experts());
        report.card_layers += 1;
    }
    if (head) |w| {
        const own: latent_moe.MtpExperts = .{ .weights = w };
        try card.addLayer(latent_moe.head_layer, weights.num_experts, own.experts());
        report.card_layers += 1;
    }
}

fn reached(options: Options, report: *const Report, step: Step) void {
    if (options.watch) |watch| watch.call(watch.ctx, report, step);
}

fn now(io: std.Io) std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.now(io, .awake);
}

fn since(io: std.Io, start: std.Io.Clock.Timestamp) u64 {
    return @intCast(@max(0, start.durationTo(now(io)).raw.nanoseconds));
}

test "the copies need room, cards to share the rows and a wide block" {
    const gib = 1 << 30;
    try std.testing.expect(copiesFit(256, 4, 97 * gib, 14 * gib, 127 * gib));
    try std.testing.expect(!copiesFit(256, 4, 97 * gib, 25 * gib, 127 * gib));
    // A driver that does not say how much there is gets a try.
    try std.testing.expect(copiesFit(256, 4, 97 * gib, 25 * gib, 0));
    try std.testing.expect(!copiesFit(32, 4, 97 * gib, 14 * gib, 127 * gib));
    try std.testing.expect(!copiesFit(256, 1, 1, 1, 127 * gib));
}

test "a block of the cards has 32 to 256 rows" {
    for ([_]usize{ 31, 32, 256, 257 }, [_]bool{ false, true, true, false }) |block, fits| {
        try std.testing.expectEqual(fits, cardOptionsFit(.{ .device = .{ .tenstorrent = .{ .block = block } } }));
    }
}

test "drafts on the cards take one slot" {
    const with = Options{ .device = .{ .tenstorrent = .{ .slots = 1 } }, .draft_depth = 2 };
    try std.testing.expect(cardOptionsFit(with));
    const more = Options{ .device = .{ .tenstorrent = .{ .slots = 2 } }, .draft_depth = 2 };
    try std.testing.expect(!cardOptionsFit(more));
    const plain = Options{ .device = .{ .tenstorrent = .{ .slots = 2 } } };
    try std.testing.expect(cardOptionsFit(plain));
}
