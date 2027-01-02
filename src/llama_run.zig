//! Runs a dense decoder checkpoint, a Hugging Face directory or a GGUF file: one prompt, a chat
//! on the terminal, the HTTP server or a file of requests.

const std = @import("std");
const augur = @import("augur");
const chat = @import("augur-chat");
const cli = @import("cli.zig");
const frontend = @import("frontend.zig");
const output = @import("output.zig");

const llama_model = augur.llama.model;
const Workers = augur.Workers;

/// Names the first option that this model does not have, or null when all are there.
pub fn problem(args: cli.Args) ?[]const u8 {
    if (std.mem.eql(u8, args.compute, "nvidia") or std.mem.eql(u8, args.compute, "tenstorrent")) return "--compute nvidia and --compute tenstorrent are not available for this model yet, use cpu";
    if (args.nemo_resident) return "--nemo-resident belongs to Nemo";
    if (args.nemo_parts != null) return "--nemo-parts belongs to Nemo";
    if (args.dense_quant != .none) return "--dense-quant is not available for this model";
    if (args.mtp) return "--mtp is not available for this model";
    if (args.expert_load != .demand or args.expert_list != null) return "--expert-load and --expert-list belong to Nemo";
    if (args.expert_math != .exact) return "--expert-math belongs to Nemo";
    if (args.overlay_count > 0) return "--overlay is not available for this model";
    if (args.prompt_ids != null) return "--prompt-ids is not available for this model, use --requests";
    if (args.score_ids) return "--score-ids is not available for this model";
    if (args.logprobs or args.emit_ids or args.ids_out != null) return "--logprobs, --emit-ids and --ids-out are not available for this model";
    if (args.cards != null or args.card_clock != null) return "--cards and --card-clock need --compute tenstorrent";
    if (args.max_thinking_tokens != null) return "--max-thinking-tokens is not available for this model, it has no thinking";
    if (args.effort != null or args.thinking_off) return "--effort is not available for this model";
    if (args.card_hyper != null) return "--card-hyper belongs to Qwen";
    if (args.card_delta != null) return "--card-delta belongs to Qwen";
    if (args.card_delta_write != null) return "--card-delta-write belongs to Qwen";
    if (args.card_experts != null) return "--card-experts belongs to Qwen";
    if (args.chunk) |n| if (n == 0 or n > augur.llama.engine.max_rows) return "--batch-size takes 1 to 512";
    if (args.slab) |n| if (n == 0 or n > augur.llama.engine.max_rows) return "--slab takes 1 to 512";
    return null;
}

fn complain(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buffer: [768]u8 = undefined;
    var w = std.Io.File.stderr().writerStreaming(io, &buffer);
    w.interface.print(fmt, args) catch {};
    w.interface.flush() catch {};
}

/// Writes what an error of `open` means. Returns false when there is nothing to add.
fn explain(w: *std.Io.Writer, report: *const llama_model.Report, err: anyerror) std.Io.Writer.Error!bool {
    switch (err) {
        error.UnsupportedField => try w.print("error: the config has '{s}', which this code does not build\n", .{report.fault.field()}),
        error.UnknownField => try w.print("error: the config has '{s}', which this code does not know, and it could change the math\n", .{report.fault.field()}),
        error.UnsupportedArchitecture => try w.print("error: the architecture '{s}' is not a dense decoder that this code builds\n", .{report.fault.field()}),
        error.MissingTensor => try w.print("error: the checkpoint has no tensor '{s}'\n", .{report.fault.field()}),
        error.WrongShape => try w.print("error: tensor '{s}' has a shape or type that the config does not give\n", .{report.fault.field()}),
        else => return false,
    }
    return true;
}

fn open(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    path: []const u8,
    workers: *Workers,
    profile: ?*augur.profile.Profile,
) !*llama_model.Model {
    var report: llama_model.Report = .{};
    return llama_model.Model.open(gpa, io, path, workers, .{
        .kv_cache = if (args.kv_cache_cpu) |format| switch (format) {
            .f32 => .f32,
            .bf16 => .bf16,
        } else .f32,
        .rows = args.slab orelse args.chunk orelse augur.llama.forward.default_rows,
        .profile = profile,
    }, &report) catch |err| {
        var buffer: [768]u8 = undefined;
        var w = std.Io.File.stderr().writerStreaming(io, &buffer);
        const said = explain(&w.interface, &report, err) catch false;
        w.interface.flush() catch {};
        return if (said) error.Unsupported else err;
    };
}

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
    if (problem(args)) |text| {
        complain(io, "error: {s}\n", .{text});
        return error.Unsupported;
    }
    var workers = try Workers.init(gpa, io, .{ .threads = args.threads, .by_node = args.cluster });
    defer workers.deinit() catch {};

    var phases: augur.profile.Profile = .{};
    const model = try open(gpa, io, args, path, &workers, if (args.profile) &phases else null);
    defer model.close();
    const window = args.seq orelse if (args.requests != null) request_window else model.serveWindow();
    const text = model.text() orelse return error.Unsupported;
    switch (mode) {
        .serve => return frontend.listen(gpa, io, args.serve.?, args, sampling, .bare, null, model.engine(), text, window, &workers),
        .chat => {
            const first: ?[]const u8 = if (prompt_text.len > 0) prompt_text else null;
            return frontend.converse(gpa, io, args, sampling, first, .bare, model.engine(), text, window, interactive, &workers);
        },
        .oneshot => {
            if (args.requests) |file| return serveRequests(gpa, io, args, model, file, window);
            return oneshot(gpa, io, args, model, prompt_text, sampling, window, &phases);
        },
    }
}

const request_window: u32 = 4096;

fn millis(from: std.Io.Clock.Timestamp, to: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).raw.nanoseconds)) / 1.0e6;
}

fn reportPhases(out: *std.Io.Writer, name: []const u8, span: augur.profile.Span, each: usize, unit: []const u8) !void {
    const whole = span.sum();
    if (whole == 0) return;
    try out.print("\n{s} phase      total s     share   per {s} ms\n", .{ name, unit });
    inline for (@typeInfo(augur.profile.Phase).@"enum".field_values) |field_value| {
        const phase: augur.profile.Phase = @fromBackingInt(@intCast(field_value));
        const took = span.total(phase);
        if (took != 0) try out.print("{s:<16} {d:>8.2} {d:>9.1}% {d:>12.3}\n", .{
            phase.label(),
            @as(f64, @floatFromInt(took)) / 1.0e9,
            100.0 * @as(f64, @floatFromInt(took)) / @as(f64, @floatFromInt(whole)),
            @as(f64, @floatFromInt(took)) / 1.0e6 / @as(f64, @floatFromInt(@max(each, 1))),
        });
    }
}

fn oneshot(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    model: *llama_model.Model,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
    limit: u32,
    phases: *augur.profile.Profile,
) !void {
    const api = model.engine();
    const text = model.text().?;
    const ids = try text.prompt(gpa, .{
        .text = prompt_text,
        .system = args.system,
        .prefill = args.prefill,
        .mode = if (args.raw) .raw else .chat,
    });
    defer gpa.free(ids);
    if (ids.len == 0) return error.EmptyPrompt;

    const budget: usize = args.tokens orelse 256;
    if (ids.len >= limit) {
        complain(io, "error: the prompt has {d} tokens and the window holds {d}, give more with --seq\n", .{ ids.len, limit });
        return error.WindowTooSmall;
    }
    const window: u32 = @intCast(@min(limit, ids.len + budget));
    const state = try api.create(gpa, window);
    defer api.destroy(gpa, state);

    const entropy: std.Random.IoSource = .{ .io = io };
    var prng = std.Random.DefaultPrng.init(args.seed orelse entropy.interface().int(u64));
    var sampler = try augur.sample.Sampler.init(gpa, sampling.over(api.info.sampling), api.info.vocab, prng.random());
    defer sampler.deinit(gpa);
    var chooser: augur.Answer.Chooser = .{ .draw = .{ .sampler = &sampler }, .thought = try (augur.Thinking.Options{}).begin(ids, null), .text = text };
    var answer: augur.Answer = .{ .engine = api, .state = state, .chooser = &chooser, .budget = window - ids.len, .drafting = false };

    const terminal = std.Io.File.stdout().isTty(io) catch false;
    var buffer: [output.block_size]u8 = undefined;
    var file = std.Io.File.stdout().writerStreaming(io, buffer[0..output.bufferLen(args.stream, terminal)]);
    const out = &file.interface;
    defer out.flush() catch {};

    const clock = std.Io.Clock.Timestamp.now;
    const t_prefill = clock(io, .awake);
    try api.prefill(state, ids);
    const prefill_ms = millis(t_prefill, clock(io, .awake));
    const read = phases.take();

    var piece: std.ArrayList(u8) = .empty;
    defer piece.deinit(gpa);
    const t_decode = clock(io, .awake);
    while (try answer.next()) |token| {
        if (answer.stopped) break;
        piece.clearRetainingCapacity();
        try text.decodeToken(token, false, &piece, gpa);
        try out.writeAll(piece.items);
    }
    const made = answer.made - @intFromBool(answer.stopped);
    try out.writeByte('\n');
    const decode_ms = millis(t_decode, clock(io, .awake));
    // Each choice after the first needs a pass, including a final stop token.
    const passes = answer.made -| 1;
    const per_token = if (passes > 0) decode_ms / @as(f64, @floatFromInt(passes)) else 0;
    try out.print("prompt tokens {d}, generated tokens {d}, prefill {d:.0} ms ({d:.1} tokens per second), decode {d:.1} ms per token, {d:.2} tokens per second\n", .{
        ids.len,   made,                                         prefill_ms, @as(f64, @floatFromInt(ids.len)) * 1000.0 / @max(prefill_ms, 1e-3),
        per_token, if (per_token > 0) 1000.0 / per_token else 0,
    });
    if (args.profile) {
        try reportPhases(out, "prefill", read, ids.len, "token");
        try reportPhases(out, "decode", phases.take(), passes, "token");
    }
}

/// Answers every line of a request file with one model load. A request that repeats the prompt
/// of the one before it copies the state after the prompt.
fn serveRequests(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    model: *llama_model.Model,
    path: []const u8,
    window: u32,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const api = model.engine();

    const text = if (std.mem.eql(u8, path, "-")) blk: {
        var buffer: [4096]u8 = undefined;
        var reader = std.Io.File.stdin().readerStreaming(io, &buffer);
        break :blk try reader.interface.allocRemaining(arena, .unlimited);
    } else try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited);

    var requests: std.ArrayList(augur.nemo_ids.Request) = .empty;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var line_no: usize = 0;
    while (lines.next()) |raw| {
        line_no += 1;
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        var request = augur.nemo_ids.parseRequest(arena, line, api.info.vocab) catch |err| {
            complain(io, "error: {s} line {d}: {s}\n", .{ path, line_no, @errorName(err) });
            return err;
        };
        request.seed = augur.nemo_ids.rowSeed(request.seed, args.seed, requests.items.len) orelse {
            complain(io, "error: {s} line {d}: the request has no seed, give one in the row or pass --seed\n", .{ path, line_no });
            return error.MissingSeed;
        };
        if (request.prompt_token_ids.len == 0 or request.prompt_token_ids.len >= window) {
            complain(io, "error: {s} line {d}: the prompt needs between 1 and {d} ids\n", .{ path, line_no, window - 1 });
            return error.InvalidRequest;
        }
        try requests.append(arena, request);
    }

    var sink_file: ?std.Io.File = null;
    defer if (sink_file) |f| f.close(io);
    var sink_buffer: [output.block_size]u8 = undefined;
    var sink = if (args.responses) |out_path| blk: {
        sink_file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
        break :blk sink_file.?.writerStreaming(io, &sink_buffer);
    } else std.Io.File.stdout().writerStreaming(io, &sink_buffer);
    defer sink.interface.flush() catch {};

    const work = try api.create(gpa, window);
    defer api.destroy(gpa, work);
    const saved = try api.create(gpa, window);
    defer api.destroy(gpa, saved);
    var saved_prompt: []const u32 = &.{};
    const text_api = model.text().?;

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var logprobs: std.ArrayList(f32) = .empty;
    defer logprobs.deinit(gpa);
    const clock = std.Io.Clock.Timestamp.now;
    for (requests.items, 0..) |request, at| {
        const prompt = request.prompt_token_ids;
        const t_row = clock(io, .awake);
        if (!std.mem.eql(u32, prompt, saved_prompt)) {
            api.reset(work);
            try api.prefill(work, prompt);
            saved_prompt = &.{};
            if (at + 1 < requests.items.len and std.mem.eql(u32, prompt, requests.items[at + 1].prompt_token_ids)) {
                try api.copy(saved, work);
                saved_prompt = prompt;
            }
        } else try api.copy(work, saved);
        const t_decode = clock(io, .awake);

        ids.clearRetainingCapacity();
        logprobs.clearRetainingCapacity();
        const budget = @min(request.max_tokens orelse args.tokens orelse 256, window - prompt.len);
        var prng = std.Random.DefaultPrng.init(request.seed.?);
        const temperature = request.temperature orelse args.temp orelse 1.0;
        const min_p = request.min_p orelse args.min_p orelse 0;
        try ids.ensureTotalCapacity(gpa, budget);
        try logprobs.ensureTotalCapacity(gpa, budget);
        var chooser: augur.Answer.Chooser = .{
            .draw = .{ .cut = .{ .temperature = temperature, .min_p = min_p, .random = prng.random() } },
            .thought = try (augur.Thinking.Options{}).begin(prompt, null),
            .text = text_api,
            .logprobs = &logprobs,
        };
        var answer: augur.Answer = .{ .engine = api, .state = work, .chooser = &chooser, .budget = budget, .drafting = false };
        while (try answer.next()) |token| ids.appendAssumeCapacity(token);
        try augur.nemo_ids.writeResponse(&sink.interface, request.id, ids.items, logprobs.items, null, chooser.thought.forced_index);
        try sink.interface.flush();
        const decode_ms = millis(t_decode, clock(io, .awake));
        complain(io, "request {d}: prefill {d:.0} ms, decode {d:.1} ms per token, {d} tokens\n", .{
            at, millis(t_row, t_decode), if (answer.made > 1) decode_ms / @as(f64, @floatFromInt(answer.made - 1)) else 0, ids.items.len,
        });
    }
}

test "the options that this model lacks are named" {
    var args: cli.Args = .{};
    try std.testing.expectEqual(null, problem(args));
    args = .{ .temp = 0.6, .requests = "r.jsonl", .kv_cache_cpu = .bf16 };
    try std.testing.expectEqual(null, problem(args));
    const refused = [_]struct { args: cli.Args, text: []const u8 }{
        .{ .args = .{ .compute = "nvidia" }, .text = "--compute nvidia" },
        .{ .args = .{ .mtp = true }, .text = "--mtp" },
        .{ .args = .{ .dense_quant = .q8 }, .text = "--dense-quant" },
        .{ .args = .{ .prompt_ids = "ids.txt" }, .text = "--prompt-ids" },
        .{ .args = .{ .logprobs = true }, .text = "--logprobs" },
        .{ .args = .{ .cards = "0" }, .text = "--cards" },
        .{ .args = .{ .card_delta = true }, .text = "--card-delta" },
        .{ .args = .{ .slab = 0 }, .text = "--slab" },
        .{ .args = .{ .slab = 513 }, .text = "--slab" },
        .{ .args = .{ .chunk = 0 }, .text = "--batch-size" },
        .{ .args = .{ .chunk = 513 }, .text = "--batch-size" },
    };
    for (refused) |case| try std.testing.expect(std.mem.indexOf(u8, problem(case.args).?, case.text) != null);
}
