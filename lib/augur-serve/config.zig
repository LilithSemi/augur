//! The configuration of a server with several models, read from a ZON file.

const std = @import("std");

pub const Diagnostics = std.zon.parse.Diagnostics;

pub const Config = struct {
    listen: []const u8 = "127.0.0.1:8080",
    /// Worker threads that all models share. Null picks the number from the machine.
    threads: ?usize = null,
    /// Connections served at once.
    workers: usize = 8,
    /// Answers a request that names no model. Null means the first model.
    default_model: ?[]const u8 = null,
    /// How long the running replies may go on after a signal to stop.
    stop_timeout_s: u32 = 10,
    gpus: []const Gpu = &.{},
    models: []const Model,

    pub const Address = struct { host: []const u8, port: u16 };

    /// The host and the port of `listen`, or null when it does not hold both.
    pub fn address(self: *const Config) ?Address {
        const colon = std.mem.lastIndexOfScalar(u8, self.listen, ':') orelse return null;
        const port = std.fmt.parseInt(u16, self.listen[colon + 1 ..], 10) catch return null;
        return if (colon == 0) null else .{ .host = self.listen[0..colon], .port = port };
    }

    pub fn defaultModel(self: *const Config) []const u8 {
        return self.default_model orelse self.models[0].name;
    }
};

pub const Gpu = struct {
    device: u32 = 0,
    /// The memory of the device. Null asks the driver, which does not always say.
    memory_gib: ?f32 = null,
    /// Memory left free for other programs.
    reserve_gib: f32 = 1,
    /// How long a model keeps the device before another one can take it.
    min_hold_s: u32 = 30,
};

pub const Model = struct {
    max_thinking_tokens: ?u32 = null,
    name: []const u8,
    path: []const u8,
    /// Conversations held open at once.
    slots: usize = 2,
    /// Positions for one conversation. Null takes the default of the model.
    context: ?u32 = null,
    /// While several models have work, each gets engine time in proportion to its weight.
    weight: f32 = 1,
    load: enum { startup, on_demand } = .startup,
    /// Frees the weights after this time without a request.
    unload_after_s: ?u32 = null,
    /// Null keeps the model on the CPU.
    gpu: ?Placement = null,
    when_full: WhenFull = .{ .queue = .{} },
    options: Options = .{},
};

pub const Placement = struct {
    device: u32 = 0,
    share: Share = .auto,
    /// A soft limit lets the model borrow memory that no other model uses.
    limit: enum { hard, soft } = .hard,
    too_small: enum { partial, refuse } = .partial,
};

pub const Share = union(enum) {
    /// Of the device memory after the reserve.
    percent: f32,
    gib: f32,
    /// An equal part of what the other shares leave.
    auto,
};

/// What a request does when another model holds the device.
pub const WhenFull = union(enum) {
    queue: struct { max_wait_s: u32 = 120 },
    /// Starts on the CPU and moves to the device when the trigger fires.
    roll_in: struct { trigger: Trigger = .{ .demand = .{} } },
    reject,
};

pub const Trigger = union(enum) {
    /// The model handled this many tokens in the window, and more than the holder.
    demand: struct { tokens: u32 = 2000, window_s: u32 = 60 },
    /// The holder had no request for this time.
    idle: struct { after_s: u32 = 30 },
};

/// The model switches of the command line, under the same names. A switch that the model does
/// not have is refused.
pub const Options = struct {
    /// Reads the weights into memory instead of mapping them. Null lets the model decide.
    resident: ?bool = null,

    // Mistral 5 Nano
    /// Directories whose tensors replace those of the checkpoint. Later ones win.
    overlays: []const []const u8 = &.{},
    /// Format of the keys and values of the attention cache on the host. Qwen only.
    kv_cache: enum { f32, bf16 } = .f32,
    /// Rows of a pass that reads a prompt, 32 to 256. Null takes 256 on Tenstorrent cards and 32 elsewhere. Qwen only.
    slab: ?u32 = null,
    expert_math: enum { exact, integer } = .exact,
    dense_quant: enum { none, q8, q8_head, q4, q4_head } = .none,
    nemo_resident: bool = false,
    /// Runs the model on Tenstorrent cards, with the matrices and all experts on them. It needs
    /// `dense_quant = .none`, and it goes with no gpu and no nemo_resident. It goes with mtp for one slot. The slots of
    /// the model step together, up to 32.
    tenstorrent: bool = false,
    /// The card numbers for `tenstorrent`, such as `.{ 0, 1, 2, 3 }`. Empty takes every card that opens.
    cards: []const u8 = &.{},
    /// The tile clock of the cards of `tenstorrent`: `auto` is full while a request is read or answered
    /// and low after some seconds without work, `full` and `low` keep one clock.
    card_clock: enum { auto, full, low } = .auto,
    /// Runs the hyper connections on the cards while a prompt is read. Qwen only.
    card_hyper: bool = false,
    /// With `card_hyper`, runs the delta nets there too. Qwen only.
    card_delta: bool = false,
    /// With `card_hyper`, the experts take their inputs from the cards there. Qwen only.
    card_experts: bool = false,
    nemo_block_prefill: bool = true,
    /// `vram` modes need `nemo_resident` and `expert_lists`.
    expert_load: enum { demand, ram, vram, vram_ram } = .demand,
    /// Files with the experts for the gpu, the most used first. The first file has priority.
    expert_lists: []const []const u8 = &.{},
    mtp: bool = false,
    mtp_depth: usize = 1,

    /// Prompt tokens per pass for GLM-5.3 and DeepSeek. Null takes the default of the model.
    batch_size: ?u32 = null,

    // GLM-5.3
    pack_experts: bool = false,
    resident_down: bool = false,
    /// Implies the two above.
    resident_active: bool = false,
    gpu_expert_rows: u32 = 0,
    nvfp4: bool = false,
};

/// Reads the text of a config file. The result lives in `arena`.
pub fn parse(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    source: [:0]const u8,
    diagnostics: *Diagnostics,
) error{ OutOfMemory, ParseZon }!Config {
    return std.zon.parse.fromSlice(Config, .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .diagnostics = diagnostics,
    });
}

/// Describes the first setting that cannot work, or returns null when all of them can.
pub fn problem(arena: std.mem.Allocator, config: *const Config) error{OutOfMemory}!?[]const u8 {
    if (config.models.len == 0) return "the config has no models";
    if (config.workers == 0) return "workers must be at least 1";
    if (config.threads == 0) return "threads must be at least 1";
    if (config.address() == null) return "listen needs a host and a port, such as 127.0.0.1:8080";

    for (config.gpus, 0..) |gpu, i| {
        if (!(gpu.reserve_gib >= 0)) return try arena.print("gpu {d}: reserve_gib must not be negative", .{gpu.device});
        if (gpu.memory_gib) |x| if (!(x > 0)) return try arena.print("gpu {d}: memory_gib must be above 0", .{gpu.device});
        for (config.gpus[0..i]) |other| {
            if (other.device == gpu.device) return try arena.print("gpu {d} is listed twice", .{gpu.device});
        }
    }

    for (config.models, 0..) |*model, i| {
        if (model.name.len == 0) return try arena.print("model {d} has no name", .{i});
        for (config.models[0..i]) |other| {
            if (std.mem.eql(u8, other.name, model.name)) return try arena.print("two models have the name {s}", .{model.name});
        }
        if (model.slots == 0) return try arena.print("{s}: slots must be at least 1", .{model.name});
        if (!(model.weight > 0 and std.math.isFinite(model.weight))) return try arena.print("{s}: weight must be above 0", .{model.name});
        if (model.context) |context| {
            if (context < 2) return try arena.print("{s}: context must be at least 2", .{model.name});
        }
        const gpu = model.gpu orelse {
            if (model.options.nemo_resident) return try arena.print("{s}: nemo_resident needs a gpu", .{model.name});
            continue;
        };
        for (config.gpus) |known| {
            if (known.device == gpu.device) break;
        } else return try arena.print("{s}: gpu {d} is not in the gpus list", .{ model.name, gpu.device });
        switch (gpu.share) {
            .percent => |x| if (!(x > 0 and x <= 100)) return try arena.print("{s}: a share in percent must be above 0 and at most 100", .{model.name}),
            .gib => |x| if (!(x > 0)) return try arena.print("{s}: a share in GiB must be above 0", .{model.name}),
            .auto => {},
        }
    }

    if (config.default_model) |name| {
        for (config.models) |model| {
            if (std.mem.eql(u8, model.name, name)) break;
        } else return try arena.print("default_model {s} is not in the models list", .{name});
    }
    return null;
}
