//! Opens a dense decoder from a checkpoint directory of Hugging Face (safetensors) or from a GGUF
//! file, and gives it to the engine interface.
//!
//!     var workers = try Workers.init(gpa, io, .{});
//!     defer workers.deinit() catch {};
//!     var report: model.Report = .{};
//!     const opened = try model.Model.open(gpa, io, "llama-3.1-8b-instruct", &workers, .{}, &report);
//!     defer opened.close();
//!     const state = try opened.engine().create(gpa, 4096);
//!     defer opened.engine().destroy(gpa, state);

const std = @import("std");
const augur_weights = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const api = @import("../engine.zig");
const profile_mod = @import("../profile.zig");
const Context = @import("../Context.zig").Context;
const Workers = @import("../Workers.zig").Workers;
const config_mod = @import("Config.zig");
const engine_mod = @import("engine.zig");
const forward = @import("forward.zig");
const text_mod = @import("text.zig");
const Weights = @import("Weights.zig").Weights;

const Allocator = std.mem.Allocator;
const Store = augur_weights.Store;
const Config = config_mod.Config;

/// Positions that a server or a chat keeps per conversation unless told otherwise.
pub const serve_window: u32 = 16384;

pub const Options = struct {
    /// When false, `text` returns null.
    tokenizer: bool = true,
    /// Format of the keys and values of the caches.
    kv_cache: forward.KvFormat = .f32,
    /// Rows of one pass: the width of a block of a prompt and the most chats that step together.
    rows: u32 = forward.default_rows,
    /// Null leaves the parts of a pass untimed.
    profile: ?*profile_mod.Profile = null,
};

/// What `open` does, in this order.
pub const Step = enum { config, tokenizer, files, workers, weights };

pub const Report = struct {
    /// The step in progress. After an error this is the one that failed.
    step: Step = .config,
    /// The field or the tensor behind an error.
    fault: config_mod.Diagnostic = .{},
};

pub const Error = config_mod.Error || augur_weights.Error || @import("Weights.zig").Error || tokenizer.HfBpe.Error ||
    tokenizer.Error || std.Io.Dir.ReadFileAllocError || error{ NotACheckpoint, MissingShard, InvalidThreadCount, RowsTooWide } ||
    @typeInfo(@typeInfo(@TypeOf(Workers.start)).@"fn".return_type.?).error_union.error_set;

/// The text of `config.json` when `path` is a directory that holds one, null otherwise.
fn readConfig(gpa: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    const file = std.fs.path.join(gpa, &.{ path, "config.json" }) catch return null;
    defer gpa.free(file);
    return std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .limited(1 << 20)) catch null;
}

/// Whether `path` holds a model that this code builds.
pub fn matches(gpa: Allocator, io: std.Io, path: []const u8) bool {
    if (readConfig(gpa, io, path)) |json| {
        defer gpa.free(json);
        return config_mod.isFamily(gpa, json);
    }
    var store = Store.open(gpa, io, path, .{}) catch return false;
    defer store.deinit();
    return config_mod.matches(&store);
}

/// The path of a shard of the checkpoint, from the index file. `Store.open` finds the others.
fn firstShard(gpa: Allocator, io: std.Io, path: []const u8) Error![]u8 {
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

pub const Model = struct {
    gpa: Allocator,
    store: Store,
    config: Config,
    weights: Weights,
    exec: Context,
    llama: engine_mod.Engine,
    hf: ?tokenizer.HfBpe,
    vocab: ?tokenizer.Vocab,
    encoder: ?tokenizer.Encoder,
    tokens: ?text_mod.Text,

    /// `path` is a checkpoint directory or a GGUF file. The weights stay mapped from the files.
    /// `workers` must outlive the model.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8, workers: *Workers, options: Options, report: *Report) Error!*Model {
        if (options.rows == 0 or options.rows > engine_mod.max_rows) return error.RowsTooWide;
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);

        report.step = .config;
        const json = readConfig(gpa, io, path);
        defer if (json) |bytes| gpa.free(bytes);
        self.hf = null;
        self.vocab = null;
        self.encoder = null;
        self.tokens = null;

        report.step = .files;
        if (json != null) {
            const shard = try firstShard(gpa, io, path);
            defer gpa.free(shard);
            self.store = try Store.open(gpa, io, shard, .{});
        } else {
            self.store = try Store.open(gpa, io, path, .{});
        }
        errdefer self.store.deinit();

        report.step = .config;
        if (json) |config_json| {
            const generation = generationOf(gpa, io, path);
            defer if (generation) |g| gpa.free(g);
            self.config = try config_mod.fromJson(gpa, config_json, generation, &report.fault);
        } else {
            self.config = try config_mod.fromStore(&self.store, &report.fault);
        }

        report.step = .tokenizer;
        if (options.tokenizer) {
            if (json != null) {
                const file = try std.fs.path.join(gpa, &.{ path, "tokenizer.json" });
                defer gpa.free(file);
                const bytes = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .unlimited);
                defer gpa.free(bytes);
                self.hf = try tokenizer.HfBpe.init(gpa, bytes);
            } else {
                const first = &self.store.shards[0].file.gguf;
                self.vocab = try tokenizer.Vocab.fromGguf(gpa, first);
                errdefer self.vocab.?.deinit();
                self.encoder = try tokenizer.Encoder.init(gpa, &self.vocab.?, first);
            }
        }
        errdefer if (self.hf) |*b| b.deinit();
        errdefer if (self.encoder) |*e| e.deinit();
        errdefer if (self.vocab) |*v| v.deinit();

        report.step = .weights;
        self.weights = try Weights.load(gpa, &self.store, &self.config, &report.fault);
        errdefer self.weights.deinit();

        report.step = .workers;
        try workers.start(null);
        self.gpa = gpa;
        self.exec = .{ .pool = workers.pool, .ways = workers.threads, .profile = options.profile };
        self.llama = .{ .exec = &self.exec, .config = &self.config, .weights = &self.weights, .format = options.kv_cache, .rows = options.rows };
        if (options.tokenizer) {
            const source: text_mod.Source = if (self.hf) |*b| .{ .hugging_face = b } else .{ .gguf = .{ .vocab = &self.vocab.?, .encoder = &self.encoder.? } };
            self.tokens = text_mod.Text.init(source, self.config.bos, self.config.stopIds());
        }
        return self;
    }

    /// Destroy every state of the engine first.
    pub fn close(self: *Model) void {
        const gpa = self.gpa;
        self.weights.deinit();
        if (self.encoder) |*e| e.deinit();
        if (self.vocab) |*v| v.deinit();
        if (self.hf) |*b| b.deinit();
        self.store.deinit();
        gpa.destroy(self);
    }

    pub fn engine(self: *Model) api.Engine {
        return self.llama.interface();
    }

    pub fn text(self: *Model) ?api.Text {
        return if (self.tokens) |*t| t.text() else null;
    }

    /// Positions a server or a chat keeps per conversation when the caller does not say.
    pub fn serveWindow(self: *const Model) u32 {
        return @min(serve_window, self.config.context);
    }

    /// The rows of one pass, which is the width of a block of a prompt.
    pub fn promptRows(self: *const Model) u32 {
        return self.llama.rows;
    }
};

fn generationOf(gpa: Allocator, io: std.Io, path: []const u8) ?[]u8 {
    const file = std.fs.path.join(gpa, &.{ path, "generation_config.json" }) catch return null;
    defer gpa.free(file);
    return std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .limited(1 << 20)) catch null;
}
