//! Opens a GLM-5.3 Flash checkpoint from a GGUF file and gives it to the engine interface.
//!
//!     var workers = try Workers.init(gpa, io, .{});
//!     defer workers.deinit() catch {};
//!     var report: glm_model.Report = .{};
//!     const model = try glm_model.Model.open(gpa, io, "model-00001-of-00005.gguf", &workers, .{}, &report);
//!     defer model.close();
//!     const state = try model.engine().create(gpa, 4096);
//!     defer model.engine().destroy(gpa, state);

const std = @import("std");
const weights_mod = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const engine_mod = @import("engine.zig");
const engine_glm = @import("engine_glm.zig");
const jit = @import("jit.zig");
const loader = @import("loader.zig");
const pool_mod = @import("pool.zig");
const Config = @import("Config.zig").Config;
const Context = @import("Context.zig").Context;
const Workers = @import("Workers.zig").Workers;

const Allocator = std.mem.Allocator;
const Store = weights_mod.Store;
const gguf = weights_mod.gguf;
const Nodes = weights_mod.numa.Nodes;

pub const Residency = @FieldType(Store, "residency");

pub const Options = struct {
    /// `auto`, `cpu` or `nvidia`.
    compute: []const u8 = "auto",
    /// The ordinal of the device, for a backend that is named.
    device: u32 = 0,
    /// A directory that keeps the compiled kernels between runs.
    kernel_cache: ?[]const u8 = null,
    /// Runs the large Q8_0 projections as NVFP4 on NVIDIA. It loses precision.
    nvfp4: bool = false,
    /// Learns on which side of a routed stage the shared expert overlaps. NVIDIA only.
    adaptive_moe: bool = false,
    /// Rows of every routed Q6_K down matrix that NVIDIA computes.
    expert_rows: usize = 0,

    /// Spreads the pages of the weights over the memory nodes.
    interleave: bool = true,
    /// Reading the shards in costs about twenty seconds and saves a quarter of every token.
    residency: Residency = .automatic,
    /// Touches every page of the weights before the threads start.
    prefault: bool = false,

    /// Packs the routed gate and up matrices for the host kernels.
    pack_experts: bool = false,
    /// Places packed experts on the nodes that the calling thread may run on. With workers
    /// that are grouped by node, each group gets the rows it computes.
    pack_local: bool = false,
    /// Fails when a node has no room for its rows. Needs `pack_local`.
    bind_rows: bool = false,
    /// Copies the routed down matrices of a mapped checkpoint into memory.
    resident_down: bool = false,
    /// Unpacks the Q6_K rows in that copy, for the paired pass of speculation.
    expand_down: bool = false,
    /// Copies the other matrices of a mapped checkpoint into memory.
    resident_active: bool = false,
    /// Whether the drafting head is used, so that `resident_active` copies it too.
    drafting: bool = false,

    /// Tokens that one prefill pass takes. Zero leaves out the room for it, and every prefill
    /// then feeds one token at a time.
    chunk: u32 = 64,
    /// When false, `open` stops with the files, the tokenizer, the device and the workers
    /// ready. `loaded` is then null, and there is no engine and no text.
    load_layers: bool = true,

    watch: ?Watch = null,
};

/// What `open` has finished, in this order. A stage that the options leave out is not reported.
pub const Stage = enum { device, files, prefault, workers, packed_experts, down, active, layers };

/// Called on the opening thread after each stage, for a program that shows progress.
pub const Watch = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, report: *const Report, stage: Stage) void,
};

pub const CacheCounts = struct { hits: usize, misses: usize, writes: usize };

/// What `open` did. The fields of a stage hold their values once that stage is reported.
pub const Report = struct {
    backend: []const u8 = "",
    device: u32 = 0,
    /// The memory node the device sits on, when it has one.
    device_node: ?u32 = null,
    /// Memory nodes this process may use. Null when the system does not say.
    memory_nodes: ?Nodes = null,
    threads: usize = 0,

    residency: Residency = .mapped,
    /// Lives as long as the model.
    architecture: []const u8 = "",
    shards: usize = 0,
    tensors: usize = 0,

    prefault_ns: u64 = 0,

    /// Memory nodes that `pack_local` chose, else null.
    placement_nodes: ?usize = null,
    packed_bytes: usize = 0,
    packed_ns: u64 = 0,
    down_bytes: usize = 0,
    down_nodes: usize = 0,
    active_bytes: usize = 0,
    active_ns: u64 = 0,

    layers: usize = 0,
    drafting_head: bool = false,
    hidden: usize = 0,
    vocab: usize = 0,
    streams: usize = 0,

    /// The kernel cache of an `open` that failed. A model that is open has `cacheCounts`.
    cache: ?CacheCounts = null,
};

/// Positions that a server or a chat keeps per conversation unless told otherwise. Each one
/// costs about 50 KiB across the latent caches.
const serve_window: u64 = 32768;

/// Device memory that the model at `path` takes with these options, read from the headers of
/// the checkpoint. The projections go up when a pass first reads them, so the count follows
/// their sizes. The carried state stays on the host.
pub fn deviceNeed(gpa: Allocator, io: std.Io, path: []const u8, options: Options) !jit.Need {
    var store = try Store.open(gpa, io, path, .{});
    defer store.deinit();
    var config = try Config.fromStore(gpa, &store);
    defer config.deinit();
    var loaded = try loader.load(gpa, &store, config);
    defer loaded.deinit();
    const groups = try loaded.deviceGroups(gpa, options.drafting);
    defer gpa.free(groups);
    var plan: jit.SlabPlan = .{};
    for (groups) |*group| plan.add(jit.Compute.deviceBytes(group.view(), options.nvfp4));
    var experts: usize = 0;
    if (options.expert_rows != 0) {
        const downs = try loaded.expertDowns(gpa);
        defer gpa.free(downs);
        for (downs) |down| experts += jit.Compute.expertBytes(down, options.expert_rows);
    }
    return .{ .weights = plan.total + experts + jit.scratch_room, .other = jit.Need.session };
}

/// Where `Model.place` puts an open model.
pub const Place = struct {
    /// The ordinal of the NVIDIA device.
    device: u32 = 0,
    /// Device memory for everything, of which `deviceNeed` tells the parts. What does not fit
    /// stays on the host.
    budget: usize,
    nvfp4: bool = false,
    expert_rows: usize = 0,
};

pub const Model = struct {
    gpa: Allocator,
    options: Options,
    workers: *Workers,
    cache: ?jit.ArtifactCache,
    device: jit.Compute,
    metadata: []u8,
    file: gguf.File,
    vocab: tokenizer.Vocab,
    encoder: tokenizer.Encoder,
    store: Store,
    config: Config,
    /// The nodes that `pack_local` chose.
    packing: ?Nodes,
    loaded: ?loader.Model,
    glm_text: ?engine_glm.GlmText,
    glm: ?engine_glm.Glm,
    status: engine_mod.Status,

    /// Opens the checkpoint whose first shard is at `path`. The thread that calls this is the
    /// one that can run the device. `workers` must outlive the model. On an error everything is
    /// released and `report` keeps what the finished stages wrote.
    pub fn open(
        gpa: Allocator,
        io: std.Io,
        path: []const u8,
        workers: *Workers,
        options: Options,
        report: *Report,
    ) !*Model {
        report.* = .{};
        errdefer report.architecture = "";
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.gpa = gpa;
        self.options = options;
        self.workers = workers;
        self.status = .{};

        self.cache = if (options.kernel_cache) |dir| try jit.ArtifactCache.open(io, dir) else null;
        errdefer if (self.cache) |*cache| {
            report.cache = self.cacheCounts();
            cache.close();
        };
        self.device = try jit.Compute.initNamedCached(gpa, options.compute, options.device, if (self.cache) |*cache| cache else null);
        errdefer self.device.deinit();
        if (options.adaptive_moe) {
            if (!self.device.isNvidia()) return error.AdaptiveMoeRequiresNvidia;
            self.device.moe_schedule = .{};
        }
        if (options.expert_rows != 0) {
            if (!self.device.isNvidia()) return error.ExpertRowsRequireNvidia;
            self.device.expert_rows = options.expert_rows;
        }
        if (options.nvfp4) {
            if (!self.device.isNvidia()) return error.Nvfp4RequiresNvidia;
            self.device.nvfp4 = true;
        }
        const info = self.device.device.info();
        if (self.device.isNvidia()) {
            self.device.meter = &self.status.bytes;
            self.status.set(.gpu, info.id.ordinal);
        }
        report.backend = @tagName(info.id.backend);
        report.device = info.id.ordinal;
        report.device_node = info.numa_node;
        report.memory_nodes = Nodes.allowed();
        report.threads = workers.threads;
        reached(options, report, .device);

        // The tokenizer lives in the metadata shard, so that one file is read whole rather
        // than going through the split reader.
        self.metadata = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        errdefer gpa.free(self.metadata);
        self.file = try gguf.File.parse(gpa, self.metadata);
        errdefer self.file.deinit();
        self.vocab = try tokenizer.Vocab.fromGguf(gpa, &self.file);
        errdefer self.vocab.deinit();
        self.encoder = try tokenizer.Encoder.init(gpa, &self.vocab, &self.file);
        errdefer self.encoder.deinit();
        self.store = try Store.open(gpa, io, path, .{ .interleave = options.interleave, .residency = options.residency });
        errdefer self.store.deinit();
        self.config = try Config.fromStore(gpa, &self.store);
        errdefer self.config.deinit();
        report.residency = self.store.placement();
        report.architecture = self.config.architecture;
        report.shards = self.store.shardCount();
        report.tensors = self.store.tensorCount();
        reached(options, report, .files);

        if (options.prefault) {
            const start = now(io);
            try prefault(&self.store);
            report.prefault_ns = since(io, start);
            reached(options, report, .prefault);
        }

        // Read before the workers start, because they may pin the calling thread to one node.
        self.packing = if (options.pack_local) (Nodes.allowed() orelse return error.PlacementFailed).forAffinity() else null;
        if (options.bind_rows) (if (self.packing) |*nodes| nodes else return error.PlacementFailed).bind_rows = true;
        try workers.start(info.numa_node);
        self.device.packing_pool = workers.pool;
        reached(options, report, .workers);

        self.loaded = null;
        self.glm_text = null;
        self.glm = null;
        if (!options.load_layers) return self;

        self.loaded = try loader.load(gpa, &self.store, self.config);
        errdefer self.loaded.?.deinit();
        try self.placeHost(io, report);

        const loaded = &self.loaded.?;
        report.layers = loaded.weights.layers.len;
        report.drafting_head = loaded.mtp_present;
        report.hidden = loaded.shape.hidden;
        report.vocab = loaded.shape.vocab;
        report.streams = loaded.shape.streams;
        reached(options, report, .layers);

        if (options.expert_rows != 0) try self.prepareExperts();
        self.glm_text = try engine_glm.GlmText.init(gpa, &self.vocab, &self.encoder);
        return self;
    }

    /// Destroy every state of the engine first.
    pub fn close(self: *Model) void {
        const gpa = self.gpa;
        if (self.glm) |*glm| glm.deinit();
        if (self.glm_text) |*glm_text| glm_text.deinit(gpa);
        self.device.deinit();
        if (self.loaded) |*loaded| loaded.deinit();
        self.config.deinit();
        self.store.deinit();
        self.encoder.deinit();
        self.vocab.deinit();
        self.file.deinit();
        gpa.free(self.metadata);
        if (self.cache) |*cache| cache.close();
        gpa.destroy(self);
    }

    pub fn exec(self: *Model) Context {
        return .{ .compute = &self.device, .pool = self.workers.pool, .ways = self.workers.threads };
    }

    /// The first call copies the shape and the layers out of `loaded`, so a program that changes
    /// those does it before.
    pub fn engine(self: *Model) engine_mod.Engine {
        if (self.glm == null) {
            const loaded = &self.loaded.?;
            self.glm = engine_glm.Glm.init(self.gpa, self.exec(), loaded.shape, loaded.weights, self.config.context_length, self.options.chunk);
        }
        return self.glm.?.interface();
    }

    pub fn text(self: *Model) engine_mod.Text {
        return self.glm_text.?.text();
    }

    /// Positions a server or a chat keeps per conversation when the caller does not say.
    pub fn serveWindow(self: *const Model) u32 {
        const context = self.config.context_length;
        return @intCast(if (context == 0) serve_window else @min(serve_window, context));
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

    /// Moves the matrices of an open model to an NVIDIA device, with the same thread that opened
    /// it. Its states stay valid. On an error the model goes on where it was, and `deviceBytes`
    /// is not zero if the device kept memory.
    pub fn place(self: *Model, where: Place) !void {
        try self.checkPlace(where);
        return self.placeOn(try jit.Compute.initNamedCached(self.gpa, "nvidia", where.device, if (self.cache) |*cache| cache else null), where);
    }

    fn checkPlace(self: *const Model, where: Place) !void {
        if (self.device.isNvidia()) return error.AlreadyPlaced;
        if (!self.device.canRun()) return error.WrongThread;
        if (self.loaded == null) return error.NoLayers;
        if (where.budget < jit.Need.session + jit.scratch_room) return error.BudgetTooSmall;
    }

    /// `place` with a device that is open already. Takes it over, also on an error.
    pub fn placeOn(self: *Model, compute: jit.Compute, where: Place) !void {
        const gpa = self.gpa;
        var next = compute;
        const ordinal = next.device.info().id.ordinal;
        self.checkPlace(where) catch |err| {
            next.deinit();
            return err;
        };
        errdefer {
            next.deinit();
            self.status.setLost(ordinal);
        }
        next.meter = &self.status.bytes;
        next.limit = where.budget - jit.Need.session;
        next.packing_pool = self.workers.pool;
        next.nvfp4 = where.nvfp4;
        next.expert_rows = where.expert_rows;
        if (self.options.adaptive_moe) next.moe_schedule = .{};
        // The threads that read a metric see the bytes grow while the model still runs here.
        self.status.bytes.store(0, .monotonic);

        const groups = try self.loaded.?.deviceGroups(gpa, self.options.drafting);
        defer gpa.free(groups);
        const taken = try gpa.alloc(bool, groups.len);
        defer gpa.free(taken);
        var all = true;
        for (groups, taken) |*group, *took| {
            took.* = try next.prepare(group.view());
            all = all and took.*;
        }
        if (where.expert_rows != 0) {
            const downs = try self.loaded.?.expertDowns(gpa);
            defer gpa.free(downs);
            for (downs) |down| {
                if (next.hasRoom(jit.Compute.expertBytes(down, where.expert_rows))) try next.prepareExpertDown(down) else all = false;
            }
        }
        for (groups, taken) |*group, took| if (took) try next.prove(gpa, group.view());
        try next.session.synchronize();

        self.device.deinit();
        self.device = next;
        self.status.set(if (all) .gpu else .partial, ordinal);
    }

    /// Moves the model back to the host, with the thread that placed it. Its states stay valid.
    /// It leaves the device also on an error, but `deviceBytes` then counts what the device did
    /// not give back.
    pub fn remove(self: *Model) !void {
        if (!self.device.isNvidia()) return error.NotPlaced;
        if (!self.device.canRun()) return error.WrongThread;
        var host = try jit.Compute.initNamedCached(self.gpa, "cpu", 0, if (self.cache) |*cache| cache else null);
        host.packing_pool = self.workers.pool;
        var old = self.device;
        const ordinal = old.device.info().id.ordinal;
        self.device = host;
        self.status.set(.cpu, ordinal);
        try old.release();
        self.status.set(.cpu, null);
    }

    /// The worker groups that the packed experts follow, when `pack_local` is set.
    pub fn topology(self: *const Model) ?*const pool_mod.Cluster {
        if (!self.options.pack_local) return null;
        return if (self.workers.cluster) |*cluster| cluster else null;
    }

    pub fn cacheCounts(self: *const Model) ?CacheCounts {
        const cache = self.cache orelse return null;
        return .{ .hits = cache.hits, .misses = cache.misses, .writes = cache.writes };
    }

    fn placeHost(self: *Model, io: std.Io, report: *Report) !void {
        const options = self.options;
        const loaded = &self.loaded.?;
        const context = self.exec();
        if (self.packing) |nodes| report.placement_nodes = nodes.count();
        if (options.pack_experts) {
            const start = now(io);
            report.packed_bytes = try loaded.packFor(&context, self.packing, self.topology());
            report.packed_ns = since(io, start);
            reached(options, report, .packed_experts);
        }
        if (self.store.placement() == .resident) return;
        if (options.resident_down) {
            const nodes = self.packing orelse Nodes.allowed() orelse return error.PlacementFailed;
            report.down_bytes = try loaded.placeDownLayout(&context, nodes, self.topology(), options.expand_down);
            report.down_nodes = nodes.count();
            reached(options, report, .down);
        }
        if (options.resident_active) {
            const start = now(io);
            const nodes = self.packing orelse Nodes.allowed() orelse return error.PlacementFailed;
            report.active_bytes = try loaded.placeActive(&context, nodes, options.drafting);
            report.active_ns = since(io, start);
            reached(options, report, .active);
        }
    }

    fn prepareExperts(self: *Model) !void {
        const downs = try self.loaded.?.expertDowns(self.gpa);
        defer self.gpa.free(downs);
        for (downs) |down| try self.device.prepareExpertDown(down);
    }
};

fn reached(options: Options, report: *const Report, stage: Stage) void {
    if (options.watch) |watch| watch.call(watch.ctx, report, stage);
}

/// Every token pulls a different eight of the 288 experts per layer, so demand paging spreads
/// minor faults across the whole decode. Those faults take the address space lock, which many
/// worker threads then serialise on, so this moves the cost to startup where it happens once.
fn prefault(store: *const Store) !void {
    const page = std.heap.pageSize();
    var touched: usize = 0;
    for (0..store.tensorCount()) |i| {
        const t = try store.tensorAt(i);
        store.advise(t, .willneed) catch {};
        var at: usize = 0;
        while (at < t.data.len) : (at += page) touched +%= t.data[at];
    }
    std.mem.doNotOptimizeAway(touched);
}

fn now(io: std.Io) std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.now(io, .awake);
}

fn since(io: std.Io, start: std.Io.Clock.Timestamp) u64 {
    return @intCast(@max(0, start.durationTo(now(io)).raw.nanoseconds));
}
