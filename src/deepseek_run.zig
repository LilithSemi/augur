//! Runs a DeepSeek V4.1 Flash checkpoint: one prompt, a chat on the terminal or the HTTP server.

const std = @import("std");
const augur = @import("augur");
const chat = @import("augur-chat");
const cli = @import("cli.zig");
const frontend = @import("frontend.zig");

pub fn launch(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    path: []const u8,
    mode: cli.Mode,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
    interactive: bool,
) !void {
    var workers = try augur.Workers.init(gpa, io, .{ .threads = args.threads });
    defer workers.deinit() catch |err| std.log.warn("could not restore affinity ({t})", .{err});
    const model = try augur.deepseek_model.Model.open(gpa, io, path, &workers, .{ .pack_experts = args.pack_experts, .batch_size = args.chunk });
    defer model.close();
    const reserved = args.seq orelse model.serveWindow();
    switch (mode) {
        .oneshot => return oneshot(gpa, io, args, model, prompt_text, sampling),
        .serve => return frontend.listen(gpa, io, args.serve.?, args, sampling, .{ .deepseek = model }, null, model.engine(), model.text(), reserved, &workers),
        .chat => {
            const first: ?[]const u8 = if (prompt_text.len > 0) prompt_text else null;
            return frontend.converse(gpa, io, args, sampling, first, .{ .deepseek = model }, model.engine(), model.text(), reserved, interactive, &workers);
        },
    }
}

/// `--prompt-ids` takes token ids in place of text, and `--sums` prints the streams of every
/// layer after the prompt.
fn oneshot(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    model: *augur.deepseek_model.Model,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
) !void {
    const api = model.engine();
    const text = model.text();
    const ids = if (args.prompt_ids) |file| blk: {
        const source = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .unlimited);
        defer gpa.free(source);
        break :blk try augur.nemo_ids.parseIds(gpa, source, api.info.vocab);
    } else try text.prompt(gpa, .{
        .text = prompt_text,
        .system = args.system,
        .prefill = args.prefill,
        .effort = if (args.effort) |level| std.meta.stringToEnum(chat.Effort, @tagName(level)).? else null,
        .mode = if (args.raw) .completion else .chat,
    });
    defer gpa.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;

    const budget: usize = args.tokens orelse 256;
    const window = args.seq orelse std.math.cast(u32, ids.len + budget) orelse return error.WindowTooSmall;
    if (ids.len >= window) return error.WindowTooSmall;
    const pass = try model.deepseek.reserve(window);
    var state = try augur.deepseek.State.alloc(gpa, &model.config, window);
    defer state.free();
    const size = pass.residual.len / pass.width;
    const snapshot: []f32 = if (args.sums) try gpa.alloc(f32, model.config.layers * size) else &.{};
    defer gpa.free(snapshot);
    if (args.sums) pass.snapshot = snapshot;
    var timing: augur.deepseek.Timing = .{};
    if (args.profile) pass.timing = &timing;

    const entropy: std.Random.IoSource = .{ .io = io };
    var prng = std.Random.DefaultPrng.init(args.seed orelse entropy.interface().int(u64));
    var sampler = try augur.sample.Sampler.init(gpa, sampling.over(api.info.sampling), api.info.vocab, prng.random());
    defer sampler.deinit(gpa);

    var buffer: [4096]u8 = undefined;
    var file = std.Io.File.stdout().writerStreaming(io, &buffer);
    const out = &file.interface;
    const clock = std.Io.Clock.Timestamp.now;
    const start = clock(io, .awake);
    var logits = try augur.deepseek.prefill(pass, &state, &model.weights, ids);
    const read = start.durationTo(clock(io, .awake)).raw.toMilliseconds();
    if (args.sums) try printSums(out, snapshot, size);
    const reading = timing;
    timing = .{};
    var piece: std.ArrayList(u8) = .empty;
    defer piece.deinit(gpa);
    const from = clock(io, .awake);
    var made: usize = 0;
    while (made < budget) {
        const token = sampler.pick(logits);
        made += 1;
        if (args.prompt_ids != null) try out.print("{d} ({d:.3}) ", .{ token, logits[token] });
        if (text.isStop(token)) break;
        if (args.prompt_ids == null) {
            piece.clearRetainingCapacity();
            try text.decodeToken(token, false, &piece, gpa);
            try out.writeAll(piece.items);
        }
        try out.flush();
        if (made == budget or state.pos == window) break;
        logits = try augur.deepseek.forward(pass, &state, &model.weights, token);
    }
    const spent = from.durationTo(clock(io, .awake)).raw.toMilliseconds();
    try out.print("\n\nprompt {d} tokens in {d} ms, then {d} ms per token\n", .{ ids.len, read, @divTrunc(spent, @as(i64, @intCast(@max(made, 2) - 1))) });
    if (args.profile) {
        for (std.enums.values(augur.deepseek.Timing.Phase)) |phase| try out.print("{t:<8} {d:.2} ms per token of the prompt, {d:.2} ms per token written\n", .{ phase, perToken(reading, phase, ids.len), perToken(timing, phase, made - 1) });
    }
    try out.flush();
}

fn perToken(timing: augur.deepseek.Timing, phase: augur.deepseek.Timing.Phase, tokens: usize) f64 {
    return @as(f64, @floatFromInt(timing.ns.get(phase))) / 1e6 / @as(f64, @floatFromInt(@max(tokens, 1)));
}

fn printSums(out: *std.Io.Writer, snapshot: []const f32, size: usize) !void {
    for (0..snapshot.len / size) |i| {
        const h = snapshot[i * size ..][0..size];
        var squares: f64 = 0;
        for (h) |v| squares += @as(f64, v) * v;
        try out.print("layer {d}: {d:.5} {d:.5} {d:.5} {d:.5}, rms {d:.6}\n", .{ i, h[0], h[1], h[size / 4], h[size - 1], @sqrt(squares / @as(f64, @floatFromInt(size))) });
    }
}
