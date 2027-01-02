//! Turns a config into models to open, or into the reason why it cannot work. It reads the
//! headers of the checkpoints and leaves the weights alone.
//!
//! A setting that this version would ignore is refused, so a config does not promise what the
//! server will not do.

const std = @import("std");
const augur = @import("augur");
const config_mod = @import("augur-serve").config;

const gpu_mod = @import("GpuManager.zig");
const Place = @import("Fleet.zig").Place;

const Config = config_mod.Config;
const glm_model = augur.glm_model;
const nemo_model = augur.nemo_model;

/// What to open one model with.
pub const Spec = struct {
    max_thinking_tokens: ?u32 = null,
    name: []const u8,
    path: []const u8,
    slots: usize = 1,
    /// Positions per conversation. Null takes the default of the model.
    window: ?u32 = null,
    weight: f32 = 1,
    /// Opens the model on the host.
    loader: Loader,
    /// How it uses the device that it gets.
    place: Place = .{},

    pub const Loader = union(enum) { glm: glm_model.Options, nemo: nemo_model.Options, deepseek: augur.deepseek_model.Options };
};

/// The devices that a plan may use.
pub const Machine = struct {
    gpus: u32 = 0,
    /// Their memory by ordinal, null when the driver does not say.
    memory: [16]?u64 = @splat(null),

    pub fn detect(gpa: std.mem.Allocator) Machine {
        var machine: Machine = .{ .gpus = augur.compute.nvidiaDevices() };
        for (machine.memory[0..@min(machine.gpus, machine.memory.len)], 0..) |*memory, i| {
            memory.* = augur.compute.nvidiaMemory(gpa, @intCast(i)) catch null;
        }
        return machine;
    }
};

pub const Plan = union(enum) {
    /// Says what is wrong with the config, for the person who wrote it.
    problem: []const u8,
    ready: Ready,

    pub const Ready = struct {
        /// In the order of the config, as `wants`.
        specs: []const Spec,
        /// For `Fleet.manage`, which is not needed without any.
        gpus: []const gpu_mod.Gpu = &.{},
        ordinals: []const u32 = &.{},
        wants: []const gpu_mod.Model = &.{},
    };
};

/// The result lives in `arena`.
pub fn resolve(gpa: std.mem.Allocator, arena: std.mem.Allocator, io: std.Io, config: *const Config, machine: Machine) error{OutOfMemory}!Plan {
    if (try config_mod.problem(arena, config)) |text| return .{ .problem = text };
    if (try later(arena, config)) |text| return .{ .problem = text };

    const specs = try arena.alloc(Spec, config.models.len);
    for (specs, config.models) |*spec, *model| {
        const nemo = if (nemo_model.readParams(gpa, io, model.path)) |params| blk: {
            gpa.free(params);
            break :blk true;
        } else false;
        const deepseek = !nemo and augur.deepseek_model.matches(gpa, io, model.path);
        if (try if (deepseek) deepseekMismatch(arena, model) else mismatch(arena, model, nemo)) |text| return .{ .problem = text };
        spec.* = .{
            .name = model.name,
            .max_thinking_tokens = model.max_thinking_tokens,
            .path = model.path,
            .slots = model.slots,
            // The window has to fit wherever the model runs.
            .window = model.context orelse if (nemo and model.options.nemo_resident) nemo_model.full_window else null,
            .weight = model.weight,
            .loader = if (deepseek) .{ .deepseek = .{ .pack_experts = model.options.pack_experts, .batch_size = model.options.batch_size } } else if (nemo) .{ .nemo = nemoOptions(model) } else .{ .glm = glmOptions(model) },
            .place = .{
                .states = nemo and model.options.nemo_resident,
                .slots = model.slots,
                .block_prefill = model.options.nemo_block_prefill,
                .glm = .{ .nvfp4 = model.options.nvfp4, .expert_rows = model.options.gpu_expert_rows },
            },
        };
    }

    const wants = try arena.alloc(gpu_mod.Model, config.models.len);
    var placed = false;
    for (wants, specs, config.models) |*want, *spec, *model| {
        want.* = .{};
        if (model.gpu) |gpu| {
            if (gpu.device >= machine.gpus) return .{ .problem = try arena.print("{s}: gpu {d} does not exist, this machine has {d}", .{ model.name, gpu.device, machine.gpus }) };
        }
        // Opening the headers finds a wrong path before the first model spends its time.
        const need = needOf(gpa, io, model, spec) catch |err| return unreadable(arena, spec, err);
        if (model.options.overlays.len != 0) {
            var report: nemo_model.Report = undefined;
            nemo_model.checkOverlays(gpa, io, model.path, model.options.overlays, &report) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                return .{ .problem = try arena.print("{s}: overlay {s}: {s}: '{s}'", .{ model.name, model.options.overlays[report.overlays], nemo_model.overlayReason(err), report.fault() }) };
            };
        }
        const gpu = model.gpu orelse continue;
        placed = true;
        want.* = .{
            .device = for (config.gpus, 0..) |known, i| {
                if (known.device == gpu.device) break @intCast(i);
            } else unreachable,
            .share = switch (gpu.share) {
                .percent => |x| .{ .percent = x },
                .gib => |x| .{ .bytes = bytes(x) },
                .auto => .auto,
            },
            .need = need.total(),
            .least = need.least(),
            .too_small = if (gpu.too_small == .refuse) .refuse else .partial,
            .when_full = switch (model.when_full) {
                .queue => |queue| .{ .queue = .{ .max_wait_ns = @as(u64, queue.max_wait_s) * std.time.ns_per_s } },
                .reject => .reject,
                .roll_in => unreachable,
            },
        };
        if (spec.place.states) {
            // Block prefill takes what is left and never keeps the model off the device.
            want.least = nemo_model.fullNeed(spec.place.slots, false, spec.loader.nemo.dense_quant).total();
            want.too_small = .partial;
        }
    }
    if (!placed) return .{ .ready = .{ .specs = specs } };

    const gpus = try arena.alloc(gpu_mod.Gpu, config.gpus.len);
    const ordinals = try arena.alloc(u32, config.gpus.len);
    for (gpus, ordinals, config.gpus) |*gpu, *ordinal, *known| {
        ordinal.* = known.device;
        gpu.* = .{
            .memory = memoryOf(config, machine, known) orelse return .{ .problem = try arena.print("gpu {d}: the driver does not say how much memory it has, set memory_gib in the gpus list", .{known.device}) },
            .reserve = bytes(known.reserve_gib),
            .min_hold_ns = @as(u64, known.min_hold_s) * std.time.ns_per_s,
        };
    }
    if (try tooSmall(arena, specs, gpus, ordinals, wants)) |text| return .{ .problem = text };
    return .{ .ready = .{ .specs = specs, .gpus = gpus, .ordinals = ordinals, .wants = wants } };
}

fn needOf(gpa: std.mem.Allocator, io: std.Io, model: *const config_mod.Model, spec: *const Spec) !augur.compute.Need {
    switch (spec.loader) {
        .glm => |options| {
            var wanted = options;
            wanted.nvfp4 = spec.place.glm.nvfp4;
            wanted.expert_rows = spec.place.glm.expert_rows;
            return glm_model.deviceNeed(gpa, io, spec.path, wanted);
        },
        .nemo => |options| {
            var wanted = options;
            // The dense mode reads the headers, which a model for the CPU needs checked as well.
            wanted.device = if (spec.place.states) .{ .full = .{ .slots = spec.place.slots, .block_prefill = model.options.nemo_block_prefill } } else .{ .dense = .{} };
            return nemo_model.deviceNeed(gpa, io, spec.path, wanted);
        },
        .deepseek => return .{},
    }
}

/// The memory of a device, or null when somebody has to say it. One model alone gets the device,
/// and what does not fit shows when it is placed.
fn memoryOf(config: *const Config, machine: Machine, gpu: *const config_mod.Gpu) ?u64 {
    if (gpu.memory_gib) |x| return bytes(x);
    if (gpu.device < machine.memory.len) if (machine.memory[gpu.device]) |x| return x;
    var users: usize = 0;
    for (config.models) |*model| {
        const wanted = model.gpu orelse continue;
        if (wanted.device != gpu.device) continue;
        users += 1;
        if (wanted.share == .percent) return null;
    }
    return if (users > 1) null else 1 << 50;
}

/// Names the first model whose share cannot work.
fn tooSmall(arena: std.mem.Allocator, specs: []const Spec, gpus: []const gpu_mod.Gpu, ordinals: []const u32, wants: []const gpu_mod.Model) error{OutOfMemory}!?[]const u8 {
    const sizes = try arena.alloc(gpu_mod.Size, wants.len);
    gpu_mod.sizes(gpus, wants, sizes);
    for (specs, wants, sizes) |*spec, *want, size| {
        const device = want.device orelse continue;
        const whole = spec.place.states;
        if (size == .bytes or (size == .cpu and !whole)) continue;
        return try arena.print("{s}: it needs {d:.1} GiB of gpu {d}, and its share is smaller. {s}", .{
            spec.name,
            gib(if (whole) want.least else want.need),
            ordinals[device],
            if (whole) "nemo_resident cannot run in a part of that. Give it a larger share, or leave out nemo_resident" else "Give it a larger share, or set too_small = .partial",
        });
    }
    return null;
}

fn unreadable(arena: std.mem.Allocator, spec: *const Spec, err: anyerror) error{OutOfMemory}!Plan {
    if (err == error.OutOfMemory) return error.OutOfMemory;
    return .{ .problem = try arena.print("{s}: cannot open {s}: {t}", .{ spec.name, spec.path, err }) };
}

/// Names the first setting that this version would ignore.
pub fn later(arena: std.mem.Allocator, config: *const Config) error{OutOfMemory}!?[]const u8 {
    for (config.models) |*model| {
        if (model.load == .on_demand) return try notYet(arena, model.name, "load = .on_demand", "every model loads at startup");
        if (model.unload_after_s != null) return try notYet(arena, model.name, "unload_after_s", "a model stays in memory");
        if (model.gpu) |gpu| {
            if (gpu.limit == .soft) return try notYet(arena, model.name, "limit = .soft", "a model cannot borrow memory");
        }
        if (model.when_full == .roll_in) return try notYet(arena, model.name, "when_full = .roll_in", "a request does not move from the CPU to a gpu");
    }
    return null;
}

fn notYet(arena: std.mem.Allocator, who: []const u8, setting: []const u8, why: []const u8) error{OutOfMemory}![]const u8 {
    return arena.print("{s}: {s} is not supported yet, {s}", .{ who, setting, why });
}

const nemo_only = [_][]const u8{ "expert_math", "dense_quant", "nemo_resident", "tenstorrent", "nemo_block_prefill", "expert_load", "mtp", "mtp_depth" };
const glm_only = [_][]const u8{ "batch_size", "pack_experts", "resident_down", "resident_active", "gpu_expert_rows", "nvfp4" };

/// Names the first option that the model at this path does not have or cannot combine.
fn mismatch(arena: std.mem.Allocator, model: *const config_mod.Model, nemo: bool) error{OutOfMemory}!?[]const u8 {
    const o = &model.options;
    const defaults: config_mod.Options = .{};
    if (nemo) {
        if (o.kv_cache != defaults.kv_cache) return try arena.print("{s}: kv_cache is an option of Qwen models", .{model.name});
        if (o.slab != defaults.slab) return try arena.print("{s}: slab is an option of Qwen models", .{model.name});
        if (o.card_hyper != defaults.card_hyper) return try arena.print("{s}: card_hyper is an option of Qwen models", .{model.name});
        if (o.card_delta != defaults.card_delta) return try arena.print("{s}: card_delta is an option of Qwen models", .{model.name});
        if (o.card_experts != defaults.card_experts) return try arena.print("{s}: card_experts is an option of Qwen models", .{model.name});
        inline for (glm_only) |field| {
            if (@field(o, field) != @field(defaults, field)) return try arena.print("{s}: {s} is an option of GLM models", .{ model.name, field });
        }
        if (o.mtp_depth != defaults.mtp_depth and !o.mtp) return try arena.print("{s}: mtp_depth needs mtp", .{model.name});
        if (o.mtp_depth == 0 or o.mtp_depth > augur.nemo_spec.max_depth) return try arena.print("{s}: mtp_depth must be 1 to {d}", .{ model.name, augur.nemo_spec.max_depth });
        const on_device = o.expert_load == .vram or o.expert_load == .vram_ram;
        if (on_device and !o.nemo_resident) return try arena.print("{s}: expert_load = .{t} needs nemo_resident", .{ model.name, o.expert_load });
        if (on_device != (o.expert_lists.len != 0)) return try arena.print("{s}: expert_lists and expert_load = .vram or .vram_ram need each other", .{model.name});
        if (o.cards.len != 0 and !o.tenstorrent) return try arena.print("{s}: cards needs tenstorrent", .{model.name});
        if (o.card_clock != defaults.card_clock and !o.tenstorrent) return try arena.print("{s}: card_clock needs tenstorrent", .{model.name});
        if (o.tenstorrent) {
            if (o.nemo_resident or o.dense_quant != .none or o.mtp or model.gpu != null) return try arena.print("{s}: tenstorrent needs dense_quant = .none and goes with no nemo_resident, mtp or gpu", .{model.name});
            if (o.expert_load == .vram or o.expert_load == .vram_ram) return try arena.print("{s}: tenstorrent keeps all experts on the cards, leave out expert_load = .vram", .{model.name});
            if (model.slots > nemo_model.card_slots) return try arena.print("{s}: tenstorrent has room for {d} slots", .{ model.name, nemo_model.card_slots });
            if (o.cards.len > augur.tensix.max_cards) return try arena.print("{s}: cards holds at most {d} cards", .{ model.name, augur.tensix.max_cards });
            return null;
        }
        if (!o.nemo_resident) return null;
        if (o.dense_quant == .none or o.expert_math != .integer or o.mtp_depth != 1) return try arena.print("{s}: nemo_resident needs a dense_quant other than .none, expert_math = .integer and an mtp_depth of 1", .{model.name});
        if (model.slots > nemo_model.full_slots) return try arena.print("{s}: nemo_resident has room for {d} slots", .{ model.name, nemo_model.full_slots });
        if ((model.context orelse 0) > nemo_model.full_window) return try arena.print("{s}: nemo_resident has room for a context of {d}", .{ model.name, nemo_model.full_window });
        return null;
    }
    if (o.kv_cache != defaults.kv_cache) return try arena.print("{s}: kv_cache is an option of Qwen models", .{model.name});
    if (o.slab != defaults.slab) return try arena.print("{s}: slab is an option of Qwen models", .{model.name});
    if (o.card_hyper != defaults.card_hyper) return try arena.print("{s}: card_hyper is an option of Qwen models", .{model.name});
    if (o.card_delta != defaults.card_delta) return try arena.print("{s}: card_delta is an option of Qwen models", .{model.name});
    if (o.card_experts != defaults.card_experts) return try arena.print("{s}: card_experts is an option of Qwen models", .{model.name});
    if (o.cards.len != 0) return try arena.print("{s}: cards is an option of Mistral 5 Nano", .{model.name});
    if (o.card_clock != defaults.card_clock) return try arena.print("{s}: card_clock is an option of Mistral 5 Nano", .{model.name});
    if (o.expert_lists.len != 0) return try arena.print("{s}: expert_lists is an option of Mistral 5 Nano", .{model.name});
    if (o.overlays.len != 0) return try arena.print("{s}: overlays is an option of Mistral 5 Nano, and {s} is not a directory of that model", .{ model.name, model.path });
    inline for (nemo_only) |field| {
        if (@field(o, field) != @field(defaults, field)) return try arena.print("{s}: {s} is an option of Mistral 5 Nano, and {s} is not a directory of that model", .{ model.name, field, model.path });
    }
    if (o.gpu_expert_rows != 0) {
        if (model.gpu == null) return try arena.print("{s}: gpu_expert_rows needs a gpu", .{model.name});
        if (!std.math.isPowerOfTwo(o.gpu_expert_rows) or o.gpu_expert_rows > 2048) return try arena.print("{s}: gpu_expert_rows must be a power of two up to 2048", .{model.name});
    }
    if (o.nvfp4 and model.gpu == null) return try arena.print("{s}: nvfp4 needs a gpu", .{model.name});
    return null;
}

/// DeepSeek has two options, and no device mode.
fn deepseekMismatch(arena: std.mem.Allocator, model: *const config_mod.Model) error{OutOfMemory}!?[]const u8 {
    if (model.gpu != null) return try arena.print("{s}: DeepSeek runs on the CPU only for now, leave out gpu", .{model.name});
    const o = &model.options;
    const defaults: config_mod.Options = .{};
    if (o.overlays.len != 0) return try arena.print("{s}: overlays is an option of Mistral 5 Nano", .{model.name});
    if (o.cards.len != 0) return try arena.print("{s}: cards is an option of Mistral 5 Nano", .{model.name});
    if (o.card_clock != defaults.card_clock) return try arena.print("{s}: card_clock is an option of Mistral 5 Nano", .{model.name});
    if (o.expert_lists.len != 0) return try arena.print("{s}: expert_lists is an option of Mistral 5 Nano", .{model.name});
    if (o.kv_cache != defaults.kv_cache) return try arena.print("{s}: kv_cache is an option of Qwen models", .{model.name});
    if (o.slab != defaults.slab) return try arena.print("{s}: slab is an option of Qwen models", .{model.name});
    if (o.card_hyper != defaults.card_hyper) return try arena.print("{s}: card_hyper is an option of Qwen models", .{model.name});
    if (o.card_delta != defaults.card_delta) return try arena.print("{s}: card_delta is an option of Qwen models", .{model.name});
    if (o.card_experts != defaults.card_experts) return try arena.print("{s}: card_experts is an option of Qwen models", .{model.name});
    if (o.resident != defaults.resident) return try arena.print("{s}: DeepSeek does not have the option resident yet", .{model.name});
    inline for (nemo_only ++ glm_only) |field| {
        if (comptime std.mem.eql(u8, field, "pack_experts") or std.mem.eql(u8, field, "batch_size")) continue;
        if (@field(o, field) != @field(defaults, field)) return try arena.print("{s}: DeepSeek does not have the option {s}", .{ model.name, field });
    }
    return null;
}

fn nemoOptions(model: *const config_mod.Model) nemo_model.Options {
    const o = &model.options;
    return .{
        .overlays = o.overlays,
        .dense_quant = switch (o.dense_quant) {
            inline else => |mode| @field(nemo_model.DenseQuant, @tagName(mode)),
        },
        .expert_math = switch (o.expert_math) {
            .exact => .exact,
            .integer => .integer,
        },
        .resident = o.resident orelse false,
        .expert_load = switch (o.expert_load) {
            inline else => |load| @field(nemo_model.ExpertLoad, @tagName(load)),
        },
        .expert_lists = o.expert_lists,
        .draft_depth = if (o.mtp) o.mtp_depth else null,
        .device = if (o.tenstorrent) .{ .tenstorrent = .{ .cards = o.cards, .slots = model.slots, .clock = switch (o.card_clock) {
            inline else => |mode| @field(augur.tensix.ClockMode, @tagName(mode)),
        } } } else .none,
    };
}

fn glmOptions(model: *const config_mod.Model) glm_model.Options {
    const o = &model.options;
    return .{
        .compute = "cpu",
        .residency = if (o.resident) |want| (if (want) .resident else .mapped) else if (o.resident_active) .mapped else .automatic,
        .pack_experts = o.pack_experts or o.resident_active,
        .resident_down = o.resident_down or o.resident_active,
        .resident_active = o.resident_active,
        .chunk = o.batch_size orelse 64,
    };
}

fn bytes(x: f32) usize {
    return @intFromFloat(@as(f64, x) * (1 << 30));
}

fn gib(x: usize) f64 {
    return @as(f64, @floatFromInt(x)) / (1 << 30);
}

const testing = std.testing;

fn parsed(arena: std.mem.Allocator, source: [:0]const u8) !Config {
    var diagnostics: config_mod.Diagnostics = undefined;
    return config_mod.parse(testing.allocator, arena, source, &diagnostics);
}

test "settings that this version would ignore are refused by name" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const arena = state.allocator();
    const cases = [_]struct { [:0]const u8, []const u8 }{
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .load = .on_demand }} }", "a: load = .on_demand" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .unload_after_s = 9 }} }", "a: unload_after_s" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .when_full = .{ .roll_in = .{} } }} }", "a: when_full = .roll_in" },
        .{ ".{ .gpus = .{.{}}, .models = .{.{ .name = \"a\", .path = \"b\", .gpu = .{ .limit = .soft } }} }", "a: limit = .soft" },
    };
    for (cases) |case| {
        const config = try parsed(arena, case[0]);
        const plan = try resolve(testing.allocator, arena, testing.io, &config, .{});
        try testing.expectStringStartsWith(plan.problem, case[1]);
        try testing.expect(std.mem.indexOf(u8, plan.problem, "not supported yet") != null);
    }
}

test "options of the other model and a missing file are named" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const arena = state.allocator();
    const cases = [_]struct { [:0]const u8, []const u8 }{
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\", .options = .{ .mtp = true } }} }", "a: mtp is an option of Mistral 5 Nano" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\", .options = .{ .nvfp4 = true } }} }", "a: nvfp4 needs a gpu" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\", .options = .{ .slab = 256 } }} }", "a: slab is an option of Qwen models" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\", .options = .{ .card_hyper = true } }} }", "a: card_hyper is an option of Qwen models" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\", .options = .{ .card_delta = true } }} }", "a: card_delta is an option of Qwen models" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\", .options = .{ .card_experts = true } }} }", "a: card_experts is an option of Qwen models" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"no.gguf\" }} }", "a: cannot open no.gguf" },
        .{ ".{ .gpus = .{.{ .device = 2 }}, .models = .{.{ .name = \"a\", .path = \"no.gguf\", .gpu = .{ .device = 2 } }} }", "a: gpu 2 does not exist, this machine has 1" },
        .{ ".{ .listen = \"localhost:http\", .models = .{.{ .name = \"a\", .path = \"b\" }} }", "listen needs" },
    };
    for (cases) |case| {
        const config = try parsed(arena, case[0]);
        const plan = try resolve(testing.allocator, arena, testing.io, &config, .{ .gpus = 1 });
        try testing.expectStringStartsWith(plan.problem, case[1]);
    }
}

test "an overlay that does not fit the checkpoint is named before any weights load" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const arena = state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try augur.test_support.nemo_dir.write(&tmp, null);
    defer testing.allocator.free(path);
    try augur.test_support.nemo_dir.writeTekken(&tmp);
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "{\"weight_map\":{}}", "" },
        .{ "{\"weight_map\":{\"layers.9.gate.weight\":\"x.safetensors\"}}", "the base has no tensor of that name: 'layers.9.gate.weight'" },
        .{ "{\"weight_map\":{\"norm.weight\":\"x.safetensors\"}}", "no index or shard file found: 'norm.weight'" },
    };
    for (cases) |case| {
        const file = try tmp.dir.createFile(testing.io, "model.safetensors.index.json", .{});
        defer file.close(testing.io);
        try file.writePositionalAll(testing.io, case[0], 0);
        const config: Config = .{ .models = &.{.{ .name = "a", .path = path, .options = .{ .overlays = &.{path} } }} };
        const plan = try resolve(testing.allocator, arena, testing.io, &config, .{});
        if (case[1].len == 0) {
            try testing.expectEqualStrings(path, plan.ready.specs[0].loader.nemo.overlays[0]);
        } else try testing.expect(std.mem.endsWith(u8, plan.problem, case[1]));
    }
}

test "a Nemo model on Tenstorrent cards is checked before any weights load" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const arena = state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try augur.test_support.nemo_dir.write(&tmp, null);
    defer testing.allocator.free(path);
    const gpu: config_mod.Placement = .{ .device = 0 };
    const cases = [_]struct { config_mod.Model, []const u8 }{
        .{ .{ .name = "a", .path = path, .options = .{ .cards = &.{0} } }, "a: cards needs tenstorrent" },
        .{ .{ .name = "a", .path = path, .options = .{ .tenstorrent = true, .dense_quant = .q8 } }, "a: tenstorrent needs dense_quant = .none" },
        .{ .{ .name = "a", .path = path, .options = .{ .tenstorrent = true, .mtp = true } }, "a: tenstorrent needs dense_quant = .none" },
        .{ .{ .name = "a", .path = path, .options = .{ .tenstorrent = true }, .gpu = gpu }, "a: tenstorrent needs dense_quant = .none" },
        .{ .{ .name = "a", .path = path, .options = .{ .tenstorrent = true }, .slots = 33 }, "a: tenstorrent has room for 32 slots" },
        .{ .{ .name = "a", .path = path, .options = .{ .tenstorrent = true, .cards = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8 } } }, "a: cards holds at most 8 cards" },
        .{ .{ .name = "a", .path = path, .options = .{ .card_clock = .low } }, "a: card_clock needs tenstorrent" },
    };
    for (cases) |case| {
        const config: Config = .{ .gpus = &.{.{ .device = 0 }}, .models = &.{case[0]} };
        const plan = try resolve(testing.allocator, arena, testing.io, &config, .{ .gpus = 1 });
        try testing.expectStringStartsWith(plan.problem, case[1]);
    }
    const config: Config = .{ .models = &.{.{ .name = "a", .path = path, .slots = 4, .options = .{ .tenstorrent = true, .cards = &.{ 2, 3 } } }} };
    const spec = (try resolve(testing.allocator, arena, testing.io, &config, .{})).ready.specs[0];
    const wanted = spec.loader.nemo.device.tenstorrent;
    try testing.expectEqualSlices(u8, &.{ 2, 3 }, wanted.cards);
    try testing.expectEqual(4, wanted.slots);
    try testing.expectEqual(augur.tensix.ClockMode.auto, wanted.clock);
    const lowered: Config = .{ .models = &.{.{ .name = "a", .path = path, .options = .{ .tenstorrent = true, .card_clock = .low } }} };
    try testing.expectEqual(augur.tensix.ClockMode.low, (try resolve(testing.allocator, arena, testing.io, &lowered, .{})).ready.specs[0].loader.nemo.device.tenstorrent.clock);
    const other: Config = .{ .models = &.{.{ .name = "a", .path = "no.gguf", .options = .{ .tenstorrent = true } }} };
    try testing.expectStringStartsWith((try resolve(testing.allocator, arena, testing.io, &other, .{})).problem, "a: tenstorrent is an option of Mistral 5 Nano");
    const named: Config = .{ .models = &.{.{ .name = "a", .path = "no.gguf", .options = .{ .cards = &.{1} } }} };
    try testing.expectStringStartsWith((try resolve(testing.allocator, arena, testing.io, &named, .{})).problem, "a: cards is an option of Mistral 5 Nano");
    const clocked: Config = .{ .models = &.{.{ .name = "a", .path = "no.gguf", .options = .{ .card_clock = .full } }} };
    try testing.expectStringStartsWith((try resolve(testing.allocator, arena, testing.io, &clocked, .{})).problem, "a: card_clock is an option of Mistral 5 Nano");
}

test "shares, memory and policies reach the manager" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const arena = state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try augur.test_support.nemo_dir.write(&tmp, null);
    defer testing.allocator.free(path);
    const share = struct {
        fn of(share: config_mod.Share, too_small: @FieldType(config_mod.Placement, "too_small")) ?config_mod.Placement {
            return .{ .device = 1, .share = share, .too_small = too_small };
        }
    }.of;
    var models = [_]config_mod.Model{
        .{ .name = "a", .path = path, .gpu = share(.{ .percent = 50 }, .refuse), .when_full = .reject },
        .{ .name = "b", .path = path, .gpu = share(.auto, .partial), .when_full = .{ .queue = .{ .max_wait_s = 7 } } },
        .{ .name = "c", .path = path },
    };
    var gpus = [_]config_mod.Gpu{ .{ .device = 0 }, .{ .device = 1, .memory_gib = 9, .reserve_gib = 1, .min_hold_s = 5 } };
    var config: Config = .{ .models = &models, .gpus = &gpus };
    const machine: Machine = .{ .gpus = 2 };

    const ready = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, ready.ordinals);
    try testing.expectEqual(9 << 30, ready.gpus[1].memory);
    try testing.expectEqual(5 * std.time.ns_per_s, ready.gpus[1].min_hold_ns);
    try testing.expectEqual(1, ready.wants[0].device);
    try testing.expectEqual(.reject, std.meta.activeTag(ready.wants[0].when_full));
    try testing.expectEqual(7 * std.time.ns_per_s, ready.wants[1].when_full.queue.max_wait_ns);
    try testing.expectEqual(null, ready.wants[2].device);
    var sizes: [3]gpu_mod.Size = undefined;
    gpu_mod.sizes(ready.gpus, ready.wants, &sizes);
    try testing.expectEqual(4 << 30, sizes[0].bytes);

    // The tiny model needs little more than the room for a session.
    models[0].gpu = share(.{ .gib = 0.25 }, .refuse);
    const refused = (try resolve(testing.allocator, arena, testing.io, &config, machine)).problem;
    try testing.expectStringStartsWith(refused, "a: it needs 0.5 GiB of gpu 1, and its share is smaller");
    models[0].gpu = share(.{ .gib = 0.25 }, .partial);
    _ = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;

    // A resident model takes all it needs or nothing, whatever `too_small` says.
    models[0].max_thinking_tokens = 0;
    models[0].options = .{ .nemo_resident = true, .dense_quant = .q8, .expert_math = .integer };
    models[0].gpu = share(.{ .gib = 3 }, .partial);
    const whole = (try resolve(testing.allocator, arena, testing.io, &config, machine)).problem;
    try testing.expect(std.mem.indexOf(u8, whole, "nemo_resident cannot run in a part") != null);
    models[0].gpu = share(.auto, .partial);
    const resident = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;
    try testing.expect(resident.specs[0].place.states);
    try testing.expectEqual(0, resident.specs[0].max_thinking_tokens.?);
    try testing.expectEqual(nemo_model.full_window, resident.specs[0].window.?);
    const least = resident.wants[0].least;
    models[0].options.dense_quant = .q8_head;
    const smaller = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;
    try testing.expectEqual(704_643_072, least - smaller.wants[0].least);
    models[0].options.dense_quant = .q4;
    const four = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;
    try testing.expect(four.wants[0].least < smaller.wants[0].least);
    models[0].options.dense_quant = .q8_head;

    // The listed experts raise what the model asks for, and it still starts without room for them.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "list.json", .data = "{\"experts\":[[0,1],[27,511]]}" });
    const list = try std.fs.path.join(arena, &.{ path, "list.json" });
    models[0].options.expert_load = .vram;
    const alone = (try resolve(testing.allocator, arena, testing.io, &config, machine)).problem;
    try testing.expect(std.mem.indexOf(u8, alone, "need each other") != null);
    models[0].options.expert_lists = &.{list};
    const listed = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;
    try testing.expectEqual(smaller.wants[0].least, listed.wants[0].least);
    try testing.expectEqual(augur.engine_nemo.resident.fixed.need(2), listed.wants[0].need - smaller.wants[0].need);
    models[0].options.expert_lists = &.{"no-such-list.json"};
    const missing = (try resolve(testing.allocator, arena, testing.io, &config, machine)).problem;
    try testing.expect(std.mem.indexOf(u8, missing, "FileNotFound") != null);
    models[0].options.expert_load = .demand;
    models[0].options.expert_lists = &.{};

    // Two models on one device have to know its memory, and one does not.
    gpus[1].memory_gib = null;
    const unknown = (try resolve(testing.allocator, arena, testing.io, &config, machine)).problem;
    try testing.expect(std.mem.indexOf(u8, unknown, "memory_gib") != null);
    models[1].gpu = null;
    _ = (try resolve(testing.allocator, arena, testing.io, &config, machine)).ready;
}

test "the example config works" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const arena = state.allocator();
    const source = try std.Io.Dir.cwd().readFileAllocOptions(testing.io, "examples/fleet.zon", arena, .unlimited, .of(u8), 0);
    const config = try parsed(arena, source);
    try testing.expectEqual(null, try config_mod.problem(arena, &config));
    try testing.expectEqual(null, try later(arena, &config));
    try testing.expectEqual(null, try mismatch(arena, &config.models[0], true));
    try testing.expectEqual(null, try mismatch(arena, &config.models[1], false));
}
