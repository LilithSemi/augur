//! Times Mistral 5 Nano on Tenstorrent cards: one text is read and answered, and each part prints its
//! time. See nemo_check.zig for the options.

const std = @import("std");
const augur = @import("augur");

const nemo_batch = augur.nemo_batch;
const Model = augur.nemo_model.Model;

pub const Options = struct {
    dir: []const u8,
    cards: []const u8,
    /// A file with the text. It repeats until the prompt is long enough.
    text: []const u8,
    read: usize = 900,
    write: usize = 64,
    drafts: usize = 2,
    threads: usize = 16,
    pin: bool = false,
    repeat: usize = 1,
    /// Prompt tokens in one pass.
    block: usize = augur.nemo_batch.max_block,
    /// The positions that the chat can hold, as the server takes them. Zero takes what the run needs.
    window: usize = 0,
};

pub fn run(gpa: std.mem.Allocator, io: std.Io, options: Options) !void {
    var list: [augur.tensix.max_cards]u8 = undefined;
    const cards = try augur.tensix.parseCards(options.cards, &list);
    var workers = try augur.Workers.init(gpa, io, .{ .threads = options.threads, .by_node = options.pin });
    defer workers.deinit() catch |err| std.log.warn("could not restore affinity ({t})", .{err});
    var report: augur.nemo_model.Report = .{};
    const model = Model.open(gpa, io, options.dir, &workers, .{
        .device = .{ .tenstorrent = .{ .cards = cards, .clock = .full, .block = options.block } },
        .draft_depth = if (options.drafts == 0) null else options.drafts,
    }, &report) catch |err| {
        std.debug.print("open failed in the step {t}: {t}\n", .{ report.step, err });
        return err;
    };
    defer model.close();
    std.debug.print("{d} matrices and {d} expert layers on {d} cards, {d:.1} GiB, {d} matrices have a copy on every card\n", .{ report.card_matrices, report.card_layers, report.card_count, @as(f64, @floatFromInt(report.card_bytes)) / (1 << 30), report.card_copies });

    const source = try std.Io.Dir.cwd().readFileAlloc(io, options.text, gpa, .unlimited);
    defer gpa.free(source);
    const words = try model.tekken.?.encode(gpa, source, .{ .bos = true });
    defer gpa.free(words);
    if (words.len < 2 or options.read == 0) return error.EmptyPrompt;
    const ids = try gpa.alloc(u32, options.read);
    defer gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = if (i < words.len) words[i] else words[1 + (i - 1) % (words.len - 1)];

    const api = model.engine();
    const needed = options.read + options.write + 8;
    if (options.window != 0 and options.window < needed) return error.WindowTooSmall;
    const state = try api.create(gpa, @intCast(@max(options.window, needed)));
    defer api.destroy(gpa, state);
    for (0..options.repeat) |_| {
        api.reset(state);
        try answer(io, model, api, state, ids, options);
    }
}

fn answer(io: std.Io, model: *Model, api: augur.engine.Engine, state: *augur.engine.State, ids: []const u32, options: Options) !void {
    var meter: Meter = .start(io, model);
    try api.prefill(state, ids);
    const read_ns = meter.print("reading", @floatFromInt(ids.len), "token");
    std.debug.print("read {d} tokens in {d:.0} ms, {d:.0} tokens per second\n", .{ ids.len, read_ns / 1e6, @as(f64, @floatFromInt(ids.len)) * 1e9 / read_ns });

    var token = augur.sample.argmaxWide(api.logits(state));
    std.debug.print("answer: {d}", .{token});
    meter = .start(io, model);
    var made: usize = 0;
    var passes: usize = 0;
    while (made < options.write) : (passes += 1) {
        var drafts: [augur.nemo_spec.max_depth]u32 = undefined;
        var count: usize = 0;
        if (options.drafts == 0) try api.step(state, token) else count = try api.stepMany(state, token, options.drafts, &drafts);
        token = augur.sample.argmaxWide(api.logits(state));
        for (drafts[0..count]) |d| std.debug.print(" {d}", .{d});
        std.debug.print(" {d}", .{token});
        made += count + 1;
    }
    std.debug.print("\n", .{});
    if (passes == 0) return;
    const write_ns = meter.print("writing", @floatFromInt(passes), "pass");
    std.debug.print("wrote {d} tokens in {d} passes, {d:.2} ms for each pass, {d:.1} tokens per second\n", .{ made, passes, write_ns / 1e6 / @as(f64, @floatFromInt(passes)), @as(f64, @floatFromInt(made)) * 1e9 / write_ns });
}

/// The counters at one moment. `print` shows what they gained since.
const Meter = struct {
    io: std.Io,
    model: *Model,
    from: std.Io.Clock.Timestamp,
    parts: [@typeInfo(nemo_batch.Part).@"enum".field_names.len]u64,
    stages: [@typeInfo(augur.latent_moe.Stage).@"enum".field_names.len]u64,
    mix_ns: u64,
    attend_ns: u64,
    cards: augur.tensix.Stats,

    fn start(io: std.Io, model: *Model) Meter {
        const batch = &model.rows.?;
        return .{
            .io = io,
            .model = model,
            .from = .now(io, .awake),
            .parts = batch.spent,
            .stages = batch.moe.spent,
            .mix_ns = batch.gdp.mix_ns,
            .attend_ns = batch.sparse.attend_ns,
            .cards = model.tensix.?.engine.stats(.first),
        };
    }

    /// Returns the time since `start`, in nanoseconds.
    fn print(m: *const Meter, name: []const u8, units: f64, unit: []const u8) f64 {
        const total: f64 = @floatFromInt(m.from.durationTo(.now(m.io, .awake)).raw.nanoseconds);
        const now = start(m.io, m.model);
        std.debug.print("{s}, ms for each {s}: total {d:.3}\n", .{ name, unit, total / 1e6 / units });
        for (std.enums.values(nemo_batch.Part), now.parts, m.parts) |part, a, b| {
            std.debug.print("  {t} {d:.3}", .{ part, ms(a - b, units) });
            switch (part) {
                .gdp => std.debug.print(" (recurrence {d:.3})", .{ms(now.mix_ns - m.mix_ns, units)}),
                .sparse => std.debug.print(" (attention {d:.3})", .{ms(now.attend_ns - m.attend_ns, units)}),
                .moe => {
                    std.debug.print(" (", .{});
                    for (std.enums.values(augur.latent_moe.Stage), now.stages, m.stages) |stage, c, d| std.debug.print(" {t} {d:.3}", .{ stage, ms(c - d, units) });
                    std.debug.print(" )", .{});
                },
                else => {},
            }
            std.debug.print("\n", .{});
        }
        std.debug.print("  cards:", .{});
        inline for (@typeInfo(augur.tensix.Stats).@"struct".field_names) |field| {
            const gained = @field(now.cards, field) - @field(m.cards, field);
            if (gained != 0) {
                if (comptime std.mem.endsWith(u8, field, "_ns")) {
                    std.debug.print(" {s} {d:.3}", .{ field[0 .. field.len - 3], ms(gained, units) });
                } else std.debug.print(" {s} {d:.2}", .{ field, @as(f64, @floatFromInt(gained)) / units });
            }
        }
        std.debug.print("\n", .{});
        return total;
    }

    fn ms(ns: u64, units: f64) f64 {
        return @as(f64, @floatFromInt(ns)) / 1e6 / units;
    }
};
