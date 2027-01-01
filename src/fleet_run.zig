//! Serves the models of a config file.

const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const fleet_mod = @import("augur-fleet");
const cli = @import("cli.zig");
const console = @import("console.zig");
const frontend = @import("frontend.zig");
const glm_run = @import("glm_run.zig");
const nemo_run = @import("nemo_run.zig");

const File = std.Io.File;
const Watch = fleet_mod.Watch;
const sayf = console.sayf;

/// Loads every model and answers requests until the server is stopped. A config that cannot
/// work ends the program before any weights are read.
pub fn launch(gpa: std.mem.Allocator, io: std.Io, args: cli.Args, sampling: augur.sample.Override, path: []const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const source = std.Io.Dir.cwd().readFileAllocOptions(io, path, arena, .limited(1 << 20), .of(u8), 0) catch |err| refuse(io, "error: {s}: {t}\n", .{ path, err });
    var diagnostics: serve.config.Diagnostics = undefined;
    const config = serve.config.parse(gpa, arena, source, &diagnostics) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ParseZon => refuse(io, "{f}\n", .{diagnostics.fmt(path)}),
    };
    const machine: fleet_mod.plan.Machine = for (config.models) |model| {
        if (model.gpu != null) break .detect(gpa);
    } else .{};
    const ready = switch (try fleet_mod.plan.resolve(gpa, arena, io, &config, machine)) {
        .problem => |text| refuse(io, "error: {s}: {s}\n", .{ path, text }),
        .ready => |ready| ready,
    };

    var workers: augur.Workers = try .init(gpa, io, .{ .threads = config.threads });
    defer workers.deinit() catch {};
    var lines: frontend.Lines = undefined;
    lines.init(io);
    var fleet: fleet_mod.Fleet = .init(gpa, io, lines.log());
    defer fleet.deinit();

    var progress: Progress = .{ .gpa = gpa, .io = io, .workers = &workers };
    const defaults = frontend.defaultsOf(io, args, sampling);
    for (ready.specs) |*spec| {
        _ = try fleet.open(&workers, spec, defaults, .{ .ctx = &progress, .call = Progress.call });
        if (progress.failure) |err| return err;
    }
    try fleet.setDefault(config.defaultModel());
    if (ready.gpus.len > 0) try fleet.manage(ready.gpus, ready.ordinals, ready.wants);
    const address = config.address().?;
    return frontend.answer(&fleet, .{ .host = address.host, .port = address.port, .workers = config.workers }, &lines, config.stop_timeout_s, null);
}

const Progress = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    workers: *const augur.Workers,
    failure: ?anyerror = null,

    fn call(ctx: *anyopaque, spec: *const fleet_mod.Spec, event: Watch.Event) void {
        const self: *Progress = @ptrCast(@alignCast(ctx));
        if (self.failure != null) return;
        self.print(spec, event) catch |err| {
            self.failure = err;
        };
    }

    fn print(self: *Progress, spec: *const fleet_mod.Spec, event: Watch.Event) !void {
        const gpa = self.gpa;
        const io = self.io;
        switch (event) {
            .opening => try sayf(io, gpa, "loading    {s} from {s}\n", .{ spec.name, spec.path }),
            .glm => |on| {
                var lines: glm_run.Progress = .{ .io = io, .gpa = gpa, .options = &spec.loader.glm, .workers = self.workers };
                try lines.print(on.report, on.stage);
            },
            .nemo => |on| {
                var buffer: [512]u8 = undefined;
                var out = File.stdout().writerStreaming(io, &buffer);
                var lines: nemo_run.Progress = .{ .overlays = spec.loader.nemo.overlays, .out = &out.interface };
                try lines.print(on.report, on.step);
                try out.interface.flush();
            },
            .failed => |failed| {
                var buffer: [512]u8 = undefined;
                var err = File.stderr().writerStreaming(io, &buffer);
                try err.interface.print("error: {s}: ", .{spec.name});
                if (failed.step) |step| try err.interface.print("{t}: ", .{step});
                try err.interface.print("{t}\n", .{failed.err});
                try err.interface.flush();
            },
            .ready => |member| {
                try frontend.sayWarmup(io, gpa, member);
                try sayf(io, gpa, "ready      {s}\n", .{spec.name});
            },
        }
    }
};

/// Ends the program with a message about the command line or the config.
fn refuse(io: std.Io, comptime fmt: []const u8, args: anytype) noreturn {
    var buffer: [1024]u8 = undefined;
    var err = File.stderr().writerStreaming(io, &buffer);
    err.interface.print(fmt, args) catch {};
    err.interface.flush() catch {};
    std.process.exit(2);
}
