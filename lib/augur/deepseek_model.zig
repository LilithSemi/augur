//! Opens a DeepSeek V4.1 Flash checkpoint from its GGUF files and gives it to the engine
//! interface. It runs on the CPU.

const std = @import("std");
const augur_weights = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const engine_mod = @import("engine.zig");
const engine_deepseek = @import("engine_deepseek.zig");
const jit = @import("jit.zig");
const loader = @import("deepseek_loader.zig");
const DeepseekConfig = @import("DeepseekConfig.zig").DeepseekConfig;
const Workers = @import("Workers.zig").Workers;
const experts = @import("deepseek_experts.zig");

const Allocator = std.mem.Allocator;
const Store = augur_weights.Store;

/// Positions that a server or a chat keeps per conversation unless told otherwise. Each one
/// costs about 6 KiB.
const serve_window = 32768;

/// Whether the file at `path` is a shard of such a checkpoint.
pub fn matches(gpa: Allocator, io: std.Io, path: []const u8) bool {
    var store = Store.open(gpa, io, path, .{}) catch return false;
    defer store.deinit();
    return DeepseekConfig.matches(&store);
}

pub const Options = struct {
    /// Unpacks most experts into memory. It takes about 140 GiB beside the files and makes them
    /// four times as fast.
    pack_experts: bool = false,
    /// Prompt tokens in one pass.
    batch_size: ?u32 = null,
};

pub const Model = struct {
    gpa: Allocator,
    device: jit.Compute,
    store: Store,
    config: DeepseekConfig,
    vocab: tokenizer.Vocab,
    encoder: tokenizer.Encoder,
    weights: loader.Model,
    kernels: ?experts.Kernels,
    packed_bytes: usize,
    deepseek: engine_deepseek.Deepseek,
    deepseek_text: engine_deepseek.DeepseekText,

    /// `path` is the first shard, which holds the settings and the tokenizer. The weights stay
    /// mapped from the files. `workers` must outlive the model.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8, workers: *Workers, options: Options) !*Model {
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.gpa = gpa;
        self.device = try jit.Compute.initNamed(gpa, "cpu", 0);
        errdefer self.device.deinit();
        self.store = try Store.open(gpa, io, path, .{});
        errdefer self.store.deinit();
        self.config = try DeepseekConfig.fromStore(gpa, &self.store);
        errdefer self.config.deinit();

        const first = &self.store.shards[0].file.gguf;
        self.vocab = try tokenizer.Vocab.fromGguf(gpa, first);
        errdefer self.vocab.deinit();
        self.encoder = try tokenizer.Encoder.init(gpa, &self.vocab, first);
        errdefer self.encoder.deinit();
        self.weights = try loader.load(gpa, &self.store, &self.config);
        errdefer self.weights.deinit();
        self.deepseek_text = try .init(gpa, &self.vocab, &self.encoder);
        errdefer self.deepseek_text.deinit(gpa);

        self.kernels = try experts.Kernels.init(gpa, null);
        errdefer if (self.kernels) |*k| k.deinit();
        try workers.start(null);
        self.deepseek = .{
            .gpa = gpa,
            .width = std.math.clamp(options.batch_size orelse engine_deepseek.default_width, 1, engine_deepseek.max_width),
            .exec = .{ .compute = &self.device, .pool = workers.pool, .ways = workers.threads },
            .config = &self.config,
            .model = &self.weights,
            .kernels = if (self.kernels) |*k| k else null,
        };
        self.packed_bytes = if (options.pack_experts) try self.weights.unpack(&self.deepseek.exec) else 0;
        return self;
    }

    /// Destroy every state of the engine first.
    pub fn close(self: *Model) void {
        const gpa = self.gpa;
        self.deepseek.deinit();
        self.deepseek_text.deinit(gpa);
        if (self.kernels) |*k| k.deinit();
        self.weights.deinit();
        self.encoder.deinit();
        self.vocab.deinit();
        self.config.deinit();
        self.store.deinit();
        self.device.deinit();
        gpa.destroy(self);
    }

    pub fn engine(self: *Model) engine_mod.Engine {
        return self.deepseek.interface();
    }

    pub fn text(self: *Model) engine_mod.Text {
        return self.deepseek_text.text();
    }

    /// Positions a server or a chat keeps per conversation when the caller does not say.
    pub fn serveWindow(self: *const Model) u32 {
        return @intCast(@min(serve_window, self.config.context));
    }

    pub fn placement(_: *const Model) engine_mod.Placement {
        return .cpu;
    }

    pub fn deviceOrdinal(_: *const Model) ?u32 {
        return null;
    }

    pub fn deviceBytes(_: *const Model) u64 {
        return 0;
    }

    pub fn remove(_: *Model) error{NotPlaced}!void {
        return error.NotPlaced;
    }
};
