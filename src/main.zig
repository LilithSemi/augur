//! Augur command line driver. Loads a GGUF checkpoint, encodes a prompt and samples one
//! token at a time, printing each as it is produced.

const std = @import("std");
const augur = @import("augur");

const File = std.Io.File;

const cli = @import("cli.zig");
const console = @import("console.zig");
const fleet_run = @import("fleet_run.zig");
const glm_run = @import("glm_run.zig");
const deepseek_run = @import("deepseek_run.zig");
const nemo_run = @import("nemo_run.zig");
const llama_run = @import("llama_run.zig");
const qwen_run = @import("qwen_run.zig");

const say = console.say;
const sayf = console.sayf;

/// Replace this process before opening the model or creating Anvil workers.
/// Only remove the option the parser consumed. A prompt may literally be "--scope".
fn enterScope(init: std.process.Init, option: [*]const u8) !noreturn {
    const arena = init.arena.allocator();
    var cmd: std.ArrayList([]const u8) = .empty;
    try cmd.appendSlice(arena, &.{ "systemd-run", "--user", "--scope", "--quiet", "--collect", "--expand-environment=no", "--" });
    try cmd.append(arena, try std.process.executablePathAlloc(init.io, arena));
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.next();
    while (args.next()) |arg| {
        if (arg.ptr != option) try cmd.append(arena, arg);
    }
    return std.process.replace(init.io, .{ .argv = cmd.items });
}

fn listDevices(io: std.Io, gpa: std.mem.Allocator) !void {
    try say(io, "available devices:\n");
    var ordinal: u32 = 0;
    while (ordinal < 16) : (ordinal += 1) {
        var compute = augur.compute.Compute.initNamed(gpa, "nvidia", ordinal) catch break;
        defer compute.deinit();
        const info = compute.device.info();
        if (info.total_memory_bytes) |bytes| {
            try sayf(io, gpa, "  nvidia:{d}  {s}, {d} MiB\n", .{ ordinal, info.name, bytes >> 20 });
        } else {
            try sayf(io, gpa, "  nvidia:{d}  {s}\n", .{ ordinal, info.name });
        }
    }
    if (augur.compute.Compute.initNamed(gpa, "cpu", 0)) |found| {
        var compute = found;
        defer compute.deinit();
        try sayf(io, gpa, "  cpu:0     {s}\n", .{compute.device.info().name});
    } else |_| {}
    var found: [augur.tensix.max_cards]augur.tensix.Found = undefined;
    for (augur.tensix.probe(gpa, &found)) |card| {
        if (card.bytes) |bytes| {
            try sayf(io, gpa, "  tenstorrent:{d}  Blackhole, {d} MiB\n", .{ card.ordinal, bytes >> 20 });
        } else {
            try sayf(io, gpa, "  tenstorrent:{d}  Blackhole\n", .{card.ordinal});
        }
    }
    try say(io, "choose one with --compute <cpu|nvidia|tenstorrent>, -dev <n> for nvidia and --cards <list> for tenstorrent\n");
}

fn failUsage(io: std.Io, diag: cli.Diagnostic, err: cli.Error) noreturn {
    var buffer: [512]u8 = undefined;
    var w = File.stderr().writerStreaming(io, &buffer);
    diag.write(err, &w.interface) catch {};
    w.interface.flush() catch {};
    std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
    return start(init) catch |err| switch (err) {
        // The models are closed, but replies were cut off, so this is no clean end.
        error.StoppedAtOnce => std.process.exit(130),
        else => err,
    };
}

fn start(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var argv: std.ArrayList([]const u8) = .empty;
    {
        var it = std.process.Args.Iterator.init(init.minimal.args);
        _ = it.next();
        while (it.next()) |arg| try argv.append(init.arena.allocator(), arg);
    }
    var diag: cli.Diagnostic = .{};
    const args = cli.parse(argv.items, &diag) catch |err| failUsage(io, diag, err);

    switch (args.action) {
        .run => {},
        .help, .help_all => {
            var buffer: [4096]u8 = undefined;
            var w = File.stdout().writerStreaming(io, &buffer);
            try cli.writeHelp(&w.interface, args.action == .help_all);
            try w.interface.flush();
            return;
        },
        .version => return sayf(io, gpa, "augur {s} (zig {s})\n", .{ cli.version, @import("builtin").zig_version_string }),
        .list_devices => return listDevices(io, gpa),
    }

    if (args.scope_arg) |option| try enterScope(init, option);
    const stdin_tty = File.stdin().isTty(io) catch false;
    const sampling: augur.sample.Override = .{ .temperature = args.temp, .top_p = args.top_p, .top_k = args.top_k, .min_p = args.min_p };
    const cards = std.mem.eql(u8, args.compute, "tenstorrent");
    if (args.config != null and args.slab != null) {
        try sayf(io, gpa, "error: --slab does not go with --config, set slab in the options of the model\n", .{});
        std.process.exit(2);
    }
    if (args.config != null and args.card_hyper != null) {
        try sayf(io, gpa, "error: --card-hyper does not go with --config, set card_hyper in the options of the model\n", .{});
        std.process.exit(2);
    }
    if (args.config != null and args.card_delta != null) {
        try sayf(io, gpa, "error: --card-delta does not go with --config, set card_delta in the options of the model\n", .{});
        std.process.exit(2);
    }
    if (args.config != null and args.card_delta_write != null) {
        try sayf(io, gpa, "error: --card-delta-write does not go with --config\n", .{});
        std.process.exit(2);
    }
    if (args.config != null and args.card_experts != null) {
        try sayf(io, gpa, "error: --card-experts does not go with --config, set card_experts in the options of the model\n", .{});
        std.process.exit(2);
    }
    if (args.config != null and args.kv_cache_cpu != null) {
        try sayf(io, gpa, "error: --kv-cache does not go with --config, set kv_cache in the options of the model\n", .{});
        std.process.exit(2);
    }
    if (args.config != null and (cards or args.cards != null or args.card_clock != null)) {
        try sayf(io, gpa, "error: --compute tenstorrent, --cards and --card-clock do not go with --config, set tenstorrent, cards and card_clock in the options of the model\n", .{});
        std.process.exit(2);
    }
    if (args.config) |path| return fleet_run.launch(gpa, io, args, sampling, path);
    const model_path = args.model.?;
    const run_mode = cli.mode(args, stdin_tty) catch |err| failUsage(io, diag, err);
    const prompt_text = if (args.prompt_file) |path|
        try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited)
    else
        args.prompt orelse "";
    defer if (args.prompt_file != null) gpa.free(prompt_text);

    if (augur.qwen.model.readConfig(gpa, io, model_path)) |config| {
        gpa.free(config);
        return qwen_run.launch(gpa, io, args, model_path, run_mode, prompt_text, sampling, stdin_tty);
    }
    if (augur.llama.model.matches(gpa, io, model_path)) {
        return llama_run.launch(gpa, io, args, model_path, run_mode, prompt_text, sampling, stdin_tty);
    }
    if (args.slab != null) {
        try sayf(io, gpa, "error: --slab needs a Qwen or Llama checkpoint\n", .{});
        std.process.exit(2);
    }
    if (args.card_hyper != null) {
        try sayf(io, gpa, "error: --card-hyper needs a Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (args.card_delta != null) {
        try sayf(io, gpa, "error: --card-delta needs a Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (args.card_delta_write != null) {
        try sayf(io, gpa, "error: --card-delta-write needs a Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (args.card_experts != null) {
        try sayf(io, gpa, "error: --card-experts needs a Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (args.kv_cache_cpu != null) {
        try sayf(io, gpa, "error: --kv-cache needs a Qwen or Llama checkpoint, other models keep one cache format\n", .{});
        std.process.exit(2);
    }
    if (args.thinking_off) {
        try sayf(io, gpa, "error: --effort none needs a Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (augur.nemo_model.readParams(gpa, io, model_path)) |params| {
        defer gpa.free(params);
        return nemo_run.launch(gpa, io, args, model_path, params, run_mode, prompt_text, sampling, stdin_tty);
    }
    if (cards or args.cards != null or args.card_clock != null) {
        try sayf(io, gpa, "error: --compute tenstorrent, --cards and --card-clock need a Mistral 5 Nano or Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (augur.deepseek_model.matches(gpa, io, model_path)) return deepseek_run.launch(gpa, io, args, model_path, run_mode, prompt_text, sampling, stdin_tty);
    if (run_mode == .oneshot and args.serve == null) {
        if (args.overlay_count > 0 or args.prompt_ids != null or args.requests != null) {
            try sayf(io, gpa, "error: --overlay, --prompt-ids and --requests need a Mistral 5 Nano checkpoint directory\n", .{});
            std.process.exit(2);
        }
    }

    if (args.nemo_resident) {
        try sayf(io, gpa, "error: --nemo-resident needs a Mistral 5 Nano checkpoint directory\n", .{});
        return error.Unsupported;
    }
    if (args.expert_load != .demand or args.expert_list != null) {
        try sayf(io, gpa, "error: --expert-load and --expert-list need a Mistral 5 Nano checkpoint directory\n", .{});
        std.process.exit(2);
    }
    if (args.expert_math != .exact) {
        try sayf(io, gpa, "error: --expert-math needs a Mistral 5 Nano checkpoint directory and a single run\n", .{});
        std.process.exit(2);
    }

    if (args.dense_quant != .none) {
        try sayf(io, gpa, "error: --dense-quant needs a Mistral 5 Nano checkpoint directory and a single run\n", .{});
        std.process.exit(2);
    }

    if (args.mtp) {
        try sayf(io, gpa, "error: --mtp needs a Mistral 5 Nano or Qwen checkpoint directory\n", .{});
        std.process.exit(2);
    }

    return glm_run.launch(gpa, io, args, model_path, run_mode, prompt_text, sampling, stdin_tty);
}

test {
    _ = nemo_run;
    _ = qwen_run;
    _ = llama_run;
}
