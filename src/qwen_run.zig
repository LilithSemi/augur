//! Runs a Qwen3.8-Flash-Next checkpoint directory: one prompt, a chat on the terminal, the HTTP
//! server or a file of requests.

const std = @import("std");
const augur = @import("augur");
const chat = @import("augur-chat");
const cli = @import("cli.zig");
const frontend = @import("frontend.zig");
const output = @import("output.zig");

const qwen_model = augur.qwen.model;
const Workers = augur.Workers;

/// Names the first option that this model does not have, or null when all are there.
pub fn problem(args: cli.Args) ?[]const u8 {
    if (std.mem.eql(u8, args.compute, "nvidia")) return "--compute nvidia is not available for Qwen, use cpu or tenstorrent";
    if (args.nemo_resident) return "--nemo-resident belongs to Nemo";
    if (args.nemo_parts != null) return "--nemo-parts belongs to Nemo";
    if (args.dense_quant != .none) return "--dense-quant is not available for Qwen, the matrices stay bf16";
    if (args.mtp and args.requests != null) return "--mtp needs greedy decoding, and --requests samples";
    if (args.mtp and args.mtp_depth > augur.qwen.draft.max_depth) return "--mtp-depth is too large";
    if (args.expert_load != .demand or args.expert_list != null) return "--expert-load and --expert-list belong to Nemo";
    if (args.expert_math != .exact) return "--expert-math belongs to Nemo";
    if (args.overlay_count > 0) return "--overlay is not available for Qwen";
    if (args.prompt_ids != null) return "--prompt-ids is not available for Qwen, use --requests";
    if (args.score_ids) return "--score-ids is not available for Qwen";
    if (args.logprobs or args.emit_ids or args.ids_out != null) return "--logprobs, --emit-ids and --ids-out are not available for Qwen";
    if (args.cards != null and !std.mem.eql(u8, args.compute, "tenstorrent")) return "--cards needs --compute tenstorrent";
    if (args.card_clock != null and !std.mem.eql(u8, args.compute, "tenstorrent")) return "--card-clock needs --compute tenstorrent";
    if (args.card_hyper != null and !std.mem.eql(u8, args.compute, "tenstorrent")) return "--card-hyper needs --compute tenstorrent";
    if (args.card_delta != null and !std.mem.eql(u8, args.compute, "tenstorrent")) return "--card-delta needs --compute tenstorrent";
    if ((args.card_delta orelse false) and !(args.card_hyper orelse true)) return "--card-delta on needs --card-hyper on";
    if (args.card_delta_write != null and !std.mem.eql(u8, args.compute, "tenstorrent")) return "--card-delta-write needs --compute tenstorrent";
    if ((args.card_delta_write orelse false) and !(args.card_delta orelse args.card_hyper orelse true)) return "--card-delta-write on needs --card-delta on";
    if (args.card_experts != null and !std.mem.eql(u8, args.compute, "tenstorrent")) return "--card-experts needs --compute tenstorrent";
    if ((args.card_experts orelse false) and !(args.card_hyper orelse true)) return "--card-experts on needs --card-hyper on";
    if (args.slots == 0 or args.slots > qwen_model.max_slots) return "--slots takes 1 to 32";
    if (args.slab) |rows| if (rows < augur.qwen.forward.max_rows or rows > augur.qwen.forward.max_slab) return "--slab takes 32 to 256";
    return null;
}

fn complain(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buffer: [768]u8 = undefined;
    var w = std.Io.File.stderr().writerStreaming(io, &buffer);
    w.interface.print(fmt, args) catch {};
    w.interface.flush() catch {};
}

/// The card numbers with commas between them.
fn cardText(buffer: []u8, cards: []const u8) []const u8 {
    var w: std.Io.Writer = .fixed(buffer);
    for (cards, 0..) |card, i| w.print("{s}{d}", .{ if (i == 0) "" else ",", card }) catch break;
    return w.buffered();
}

/// Prints the setup lines while the library opens the model.
const Progress = struct {
    out: *std.Io.Writer,
    failure: ?anyerror = null,

    fn call(ctx: *anyopaque, report: *const qwen_model.Report, step: qwen_model.Step) void {
        const self: *Progress = @ptrCast(@alignCast(ctx));
        if (self.failure != null) return;
        self.print(report, step) catch |err| {
            self.failure = err;
        };
    }

    fn print(self: *Progress, r: *const qwen_model.Report, step: qwen_model.Step) !void {
        var cards_text: [4 * augur.tensix.max_cards]u8 = undefined;
        switch (step) {
            .cards_open => try self.out.print("Tenstorrent cards {s} open, {d:.1} GiB of card memory\n", .{ cardText(&cards_text, r.cards()), @as(f64, @floatFromInt(r.card_have)) / (1 << 30) }),
            .cards => try self.out.print("Qwen on Tenstorrent cards {s}, {d} matrices on the cards and {d} on the host, {d} card bytes in {d:.0} ms\n", .{
                cardText(&cards_text, r.cards()), r.card_matrices, r.host_matrices, r.card_bytes, @as(f64, @floatFromInt(r.card_ns)) / 1.0e6,
            }),
            else => return,
        }
        if (step == .cards) {
            if (r.copied_matrices != 0) {
                try self.out.print("{d} matrices have a copy on every card, {d:.1} GiB more card memory, {d} rows in one matrix call\n", .{ r.copied_matrices, @as(f64, @floatFromInt(r.copies_need)) / (1 << 30), r.project_rows });
            } else if (r.copies_dropped) {
                try self.out.print("no copies of the matrices on every card, they need {d:.1} GiB more and the cards have {d:.1} GiB left, matrix calls take 32 rows\n", .{
                    @as(f64, @floatFromInt(r.copies_need)) / (1 << 30), @as(f64, @floatFromInt(r.card_have -| r.card_need)) / (1 << 30),
                });
            }
            const gib = @as(f64, @floatFromInt(r.hyper_need)) / (1 << 30);
            switch (r.hyper) {
                .off => {},
                .cards => try self.out.print("the hyper connections run on the cards while a prompt is read, {d:.1} GiB more card memory\n", .{gib}),
                .slab => try self.out.print("the hyper connections stay on the host, the cards take slabs of {d} to {d} rows, see --slab and --cards\n", .{ augur.qwen.forward.card_hyper_rows, augur.tensix.hyper_card_rows * r.card_count }),
                .shape => try self.out.writeAll("the hyper connections stay on the host, the cards have no program for this size of model\n"),
                .memory => try self.out.print("the hyper connections stay on the host, they need {d:.1} GiB more card memory and that does not fit\n", .{gib}),
            }
            const delta_gib = @as(f64, @floatFromInt(r.delta_need)) / (1 << 30);
            switch (r.delta) {
                .off => {},
                .cards => try self.out.print("the delta nets run on the cards while a prompt is read{s}, {d:.1} GiB of card memory\n", .{ if (r.delta_write) " and while one chat writes" else "", delta_gib }),
                .hyper => try self.out.writeAll("the delta nets stay on the host, on the cards they need the hyper connections there\n"),
                .count => try self.out.print("the delta nets stay on the host, on the cards they need {d} cards and there are {d}, see --cards\n", .{ augur.tensix.delta_cards, r.card_count }),
                .shape => try self.out.writeAll("the delta nets stay on the host, the cards have no program for this size of model\n"),
                .memory => try self.out.print("the delta nets stay on the host, they need {d:.1} GiB more card memory and that does not fit\n", .{delta_gib}),
            }
            switch (r.experts) {
                .off => {},
                .cards => try self.out.writeAll("the experts take their inputs from the cards while a prompt is read\n"),
                .hyper => try self.out.writeAll("the experts take their inputs from the host, because the hyper connections are there\n"),
                .copies => try self.out.writeAll("the experts take their inputs from the host, because the router has no copy on every card\n"),
            }
        }
        try self.out.flush();
    }
};

/// Writes what an error of the cards means. Returns false for an error that is not about them.
fn explainCards(w: *std.Io.Writer, report: *const qwen_model.Report, err: anyerror) std.Io.Writer.Error!bool {
    const gib: f64 = 1.0 / 1073741824.0;
    switch (report.step) {
        .cards_open => switch (err) {
            error.NoCards => try w.writeAll("error: --compute tenstorrent: no Tenstorrent card opens, check the driver and that no other program uses the cards\n"),
            error.CardUnavailable => try w.print("error: --compute tenstorrent: card {d} does not open, check --cards and that no other program uses it\n", .{report.bad_card}),
            error.CardsTooSmall => try w.print("error: --compute tenstorrent: the matrices need at least {d:.1} GiB of card memory and the {d} cards have {d:.1} GiB, give more with --cards\n", .{
                @as(f64, @floatFromInt(report.card_need)) * gib, report.card_count, @as(f64, @floatFromInt(report.card_have)) * gib,
            }),
            else => try w.print("error: --compute tenstorrent: the cards did not open: {t}, another program may use one of them\n", .{err}),
        },
        .cards => switch (err) {
            error.CardFull => try w.print("error: --compute tenstorrent: the {d} cards are full after {d} matrices, the matrices need at least {d:.1} GiB, give more cards with --cards\n", .{
                report.card_count, report.card_matrices, @as(f64, @floatFromInt(report.card_need)) * gib,
            }),
            else => try w.print("error: --compute tenstorrent: loading '{s}' onto the cards failed: {t}, the card may need a reset\n", .{ report.fault(), err }),
        },
        else => return false,
    }
    return true;
}

/// Writes what an error of any other step means. Returns false when there is nothing to add.
fn explainOpen(w: *std.Io.Writer, report: *const qwen_model.Report, err: anyerror) std.Io.Writer.Error!bool {
    switch (report.step) {
        .layers => switch (err) {
            error.MissingTensor => try w.print("error: the checkpoint has no tensor '{s}'\n", .{report.fault()}),
            error.WrongShape => try w.print("error: tensor '{s}' has a shape or type that the config does not give\n", .{report.fault()}),
            else => return false,
        },
        .config => switch (err) {
            error.NotACheckpoint => try w.writeAll("error: no config.json of a qwen4_exp model in this directory\n"),
            else => try w.print("error: config.json: {t}\n", .{err}),
        },
        .tokenizer => try w.print("error: tokenizer.json: {t}\n", .{err}),
        .workers => if (err == error.InsufficientCores) try w.writeAll("error: --cluster puts one thread on each physical core, give at most that number with --threads\n") else return false,
        .files => try w.print("error: the safetensors files did not open: {t}\n", .{err}),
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
    info: *std.Io.Writer,
    window: u32,
    slots: u32,
) !*qwen_model.Model {
    const cards = std.mem.eql(u8, args.compute, "tenstorrent");
    var card_buffer: [augur.tensix.max_cards]u8 = undefined;
    const card_list: []const u8 = if (!cards) &.{} else if (args.cards) |text| augur.tensix.parseCards(text, &card_buffer) catch {
        complain(io, "error: --cards wants card numbers with commas between them, such as 0,1,2,3, at most {d} and none twice\n", .{augur.tensix.max_cards});
        return error.Unsupported;
    } else &.{};
    var progress: Progress = .{ .out = info };
    var report: qwen_model.Report = .{};
    return qwen_model.Model.open(gpa, io, path, workers, .{
        .window = window,
        .slots = slots,
        .drafts = if (args.mtp) args.mtp_depth else 0,
        .slab = args.slab,
        .hyper = args.card_hyper orelse cards,
        .delta = args.card_delta orelse args.card_hyper orelse cards,
        .delta_write = args.card_delta_write orelse args.card_delta orelse args.card_hyper orelse cards,
        .slab_experts = args.card_experts orelse args.card_delta orelse args.card_hyper orelse cards,
        .kv_cache = if (args.kv_cache_cpu) |format| switch (format) {
            .f32 => .f32,
            .bf16 => .bf16,
        } else .f32,
        .device = if (cards) .{ .cards = .{ .cards = card_list, .clock = frontend.clockOf(args) } } else .none,
        .watch = .{ .ctx = &progress, .call = Progress.call },
    }, &report) catch |err| {
        var buffer: [768]u8 = undefined;
        var w = std.Io.File.stderr().writerStreaming(io, &buffer);
        const said = (explainCards(&w.interface, &report, err) catch false) or (explainOpen(&w.interface, &report, err) catch false);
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

    const target: std.Io.File = if (mode == .serve) .stdout() else .stderr();
    var info_buffer: [1024]u8 = undefined;
    var info_file = target.writerStreaming(io, &info_buffer);
    const info = &info_file.interface;
    defer info.flush() catch {};

    const window = args.seq orelse if (args.requests != null) request_window else qwen_model.serve_window;
    const slots: u32 = if (mode == .serve or args.requests != null) args.slots else 1;
    const model = try open(gpa, io, args, path, &workers, info, window, slots);
    defer model.close();
    try info.flush();
    // The server reads prompts in jobs as wide as one pass.
    var served = args;
    served.slab = model.promptRows();
    switch (mode) {
        .serve => return frontend.listen(gpa, io, args.serve.?, served, sampling, .bare, if (model.tensix) |card| &card.clock else null, model.engine(), model.text().?, window, &workers),
        .chat => {
            const first: ?[]const u8 = if (prompt_text.len > 0) prompt_text else null;
            return frontend.converse(gpa, io, served, sampling, first, .bare, model.engine(), model.text().?, window, interactive, &workers);
        },
        .oneshot => {
            if (args.requests) |file| return serveRequests(gpa, io, args, model, file, window);
            return oneshot(gpa, io, args, model, prompt_text, sampling, window);
        },
    }
}

const request_window: u32 = 4096;

fn millis(from: std.Io.Clock.Timestamp, to: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).raw.nanoseconds)) / 1.0e6;
}

fn effortOf(args: cli.Args) ?chat.Effort {
    return if (args.effort) |level| std.meta.stringToEnum(chat.Effort, @tagName(level)).? else null;
}

/// The thinking limit of a request against the marks of the vocabulary.
fn thinkingOptions(model: *qwen_model.Model, limit: ?u32) !augur.Thinking.Options {
    const marks = model.qwen_text.marks() orelse return error.MissingThinkingMarks;
    return .{ .limit = limit, .marks = .{ .start = marks.start, .end = marks.end } };
}

fn oneshot(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    model: *qwen_model.Model,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
    limit: u32,
) !void {
    const api = model.engine();
    const text = model.text().?;
    const ids = try text.prompt(gpa, .{
        .text = prompt_text,
        .system = args.system,
        .prefill = args.prefill,
        .effort = effortOf(args),
        .thinking = !args.thinking_off,
        .mode = if (args.raw) .completion else .chat,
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
    const settings: augur.Thinking.Options = if (args.max_thinking_tokens) |n| try thinkingOptions(model, n) else .{};
    var thought = try settings.begin(ids, null);

    const terminal = std.Io.File.stdout().isTty(io) catch false;
    var buffer: [output.block_size]u8 = undefined;
    var file = std.Io.File.stdout().writerStreaming(io, buffer[0..output.bufferLen(args.stream, terminal)]);
    const out = &file.interface;
    defer out.flush() catch {};

    const clock = std.Io.Clock.Timestamp.now;
    const t_prefill = clock(io, .awake);
    try api.prefill(state, ids);
    const prefill_ms = millis(t_prefill, clock(io, .awake));

    var piece: std.ArrayList(u8) = .empty;
    defer piece.deinit(gpa);
    const config = sampling.over(api.info.sampling);
    const drafting = args.mtp and config.temperature <= 0;
    if (args.mtp and !drafting) complain(io, "note: --mtp drafts only at temperature 0, this run decodes without drafts\n", .{});
    const t_decode = clock(io, .awake);
    var made: usize = 0;
    if (drafting) made = try draftedLoop(gpa, text, api, state, budget, window, ids.len, &thought, &piece, out);
    while (!drafting and made < budget) {
        const logits = api.logits(state);
        const token = thought.force(made) orelse sampler.pick(logits);
        thought.observe(token);
        if (text.isStop(token)) break;
        made += 1;
        piece.clearRetainingCapacity();
        try text.decodeToken(token, false, &piece, gpa);
        try out.writeAll(piece.items);
        if (made == budget or ids.len + made >= window) break;
        try api.step(state, token);
    }
    try out.writeByte('\n');
    const decode_ms = millis(t_decode, clock(io, .awake));
    const per_token = if (made > 1) decode_ms / @as(f64, @floatFromInt(made - 1)) else 0;
    try out.print("prompt tokens {d}, generated tokens {d}, prefill {d:.0} ms, decode {d:.1} ms per token, {d:.2} tokens per second\n", .{
        ids.len, made, prefill_ms, per_token, if (per_token > 0) 1000.0 / per_token else 0,
    });
    if (drafting) if (augur.qwen.engine.Engine.draftOf(state)) |d| {
        const per_pass: f64 = if (d.passes == 0) 0 else @as(f64, @floatFromInt(d.passes + d.accepted)) / @as(f64, @floatFromInt(d.passes));
        try out.print("mtp depth {d}, passes {d}, drafts {d}, accepted {d}, {d:.2} tokens per pass\n", .{ args.mtp_depth, d.passes, d.drafts, d.accepted, per_pass });
    };
}

/// Greedy decoding with the drafting layer. It gives the ids that one token at a time gives.
/// Returns how many tokens it wrote.
fn draftedLoop(
    gpa: std.mem.Allocator,
    text: augur.engine.Text,
    api: augur.engine.Engine,
    state: *augur.engine.State,
    budget: usize,
    window: usize,
    prompt_len: usize,
    thought: *augur.Thinking,
    piece: *std.ArrayList(u8),
    out: *std.Io.Writer,
) !usize {
    var made: usize = 0;
    var drafts: [augur.qwen.draft.max_depth]u32 = undefined;
    var token = thought.force(0) orelse augur.sample.argmaxWide(api.logits(state));
    while (made < budget) {
        thought.observe(token);
        if (text.isStop(token)) break;
        made += 1;
        piece.clearRetainingCapacity();
        try text.decodeToken(token, false, piece, gpa);
        try out.writeAll(piece.items);
        if (made == budget or prompt_len + made >= window) break;
        const room = thought.room(@min(budget - made, api.info.max_drafts));
        const accepted = try api.stepMany(state, token, room, &drafts);
        for (drafts[0..accepted]) |draft| {
            thought.observe(draft);
            if (text.isStop(draft)) return made;
            made += 1;
            piece.clearRetainingCapacity();
            try text.decodeToken(draft, false, piece, gpa);
            try out.writeAll(piece.items);
        }
        if (made == budget or prompt_len + made >= window) break;
        token = thought.force(made) orelse augur.sample.argmaxWide(api.logits(state));
    }
    return made;
}

/// Answers every line of a request file with one model load. A request that repeats the prompt
/// of the one before it copies the state after the prompt.
fn serveRequests(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    model: *qwen_model.Model,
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
        const limit = request.max_thinking_tokens orelse args.max_thinking_tokens;
        const settings: augur.Thinking.Options = if (limit != null) try thinkingOptions(model, args.max_thinking_tokens) else .{};
        var thought = try settings.begin(prompt, request.max_thinking_tokens);
        var prng = std.Random.DefaultPrng.init(request.seed.?);
        const temperature = request.temperature orelse args.temp orelse 1.0;
        const min_p = request.min_p orelse args.min_p orelse 0;
        while (ids.items.len < budget) {
            const drawn = thought.draw(ids.items.len, api.logits(work), temperature, min_p, prng.random());
            thought.observe(drawn.token);
            try logprobs.append(gpa, drawn.logprob);
            try ids.append(gpa, drawn.token);
            if (text_api.isStop(drawn.token) or ids.items.len == budget) break;
            try api.step(work, drawn.token);
        }
        try augur.nemo_ids.writeResponse(&sink.interface, request.id, ids.items, logprobs.items, null, thought.forced_index);
        try sink.interface.flush();
        const decode_ms = millis(t_decode, clock(io, .awake));
        complain(io, "request {d}: prefill {d:.0} ms, decode {d:.1} ms per token, {d} tokens\n", .{
            at, millis(t_row, t_decode), decode_ms / @as(f64, @floatFromInt(@max(ids.items.len, 1))), ids.items.len,
        });
    }
}

test "the options that Qwen lacks are named" {
    var args: cli.Args = .{};
    try std.testing.expectEqual(null, problem(args));
    args = .{ .compute = "tenstorrent", .cards = "0,1,2,3", .slots = 32 };
    try std.testing.expectEqual(null, problem(args));
    args = .{ .mtp = true, .mtp_depth = 4 };
    try std.testing.expectEqual(null, problem(args));
    const refused = [_]struct { args: cli.Args, text: []const u8 }{
        .{ .args = .{ .compute = "nvidia" }, .text = "--compute nvidia" },
        .{ .args = .{ .nemo_resident = true }, .text = "--nemo-resident" },
        .{ .args = .{ .dense_quant = .q8 }, .text = "--dense-quant" },
        .{ .args = .{ .mtp = true, .requests = "r.jsonl" }, .text = "--mtp needs greedy" },
        .{ .args = .{ .expert_load = .ram }, .text = "--expert-load" },
        .{ .args = .{ .expert_list = "list.json" }, .text = "--expert-list" },
        .{ .args = .{ .expert_math = .integer }, .text = "--expert-math" },
        .{ .args = .{ .overlay_count = 1 }, .text = "--overlay" },
        .{ .args = .{ .prompt_ids = "ids.txt" }, .text = "--prompt-ids" },
        .{ .args = .{ .logprobs = true }, .text = "--logprobs" },
        .{ .args = .{ .cards = "0" }, .text = "--cards needs" },
        .{ .args = .{ .card_delta = false }, .text = "--card-delta needs --compute" },
        .{ .args = .{ .compute = "tenstorrent", .card_hyper = false, .card_delta = true }, .text = "--card-delta on needs --card-hyper on" },
        .{ .args = .{ .card_delta_write = false }, .text = "--card-delta-write needs --compute" },
        .{ .args = .{ .compute = "tenstorrent", .card_hyper = false, .card_delta_write = true }, .text = "--card-delta-write on needs --card-delta on" },
        .{ .args = .{ .compute = "tenstorrent", .card_delta = false, .card_delta_write = true }, .text = "--card-delta-write on needs --card-delta on" },
        .{ .args = .{ .card_experts = true }, .text = "--card-experts needs --compute" },
        .{ .args = .{ .compute = "tenstorrent", .card_hyper = false, .card_experts = true }, .text = "--card-experts on needs --card-hyper on" },
        .{ .args = .{ .slots = 33 }, .text = "--slots" },
        .{ .args = .{ .slots = 0 }, .text = "--slots" },
    };
    for (refused) |case| try std.testing.expect(std.mem.indexOf(u8, problem(case.args).?, case.text) != null);
}

test "an error of the cards says what to do" {
    var report: qwen_model.Report = .{ .step = .cards_open, .card_count = 2, .card_need = 100 << 30, .card_have = 64 << 30, .bad_card = 3 };
    var buffer: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try std.testing.expect(try explainCards(&w, &report, error.CardsTooSmall));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "need at least 100.0 GiB") != null);
    _ = w.consumeAll();
    try std.testing.expect(try explainCards(&w, &report, error.CardUnavailable));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "card 3 does not open") != null);
    _ = w.consumeAll();
    report.step = .layers;
    try std.testing.expect(!try explainCards(&w, &report, error.OutOfMemory));
    report.setFault("model.language_model.layers.3.mlp.gate.weight");
    try std.testing.expect(try explainOpen(&w, &report, error.MissingTensor));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "layers.3.mlp.gate.weight") != null);
}

test "card numbers print with commas" {
    var buffer: [16]u8 = undefined;
    try std.testing.expectEqualStrings("0,1,2,3", cardText(&buffer, &.{ 0, 1, 2, 3 }));
}
