//! Runs a Mistral 5 Nano checkpoint directory: one prompt, prompts given as token ids, a chat
//! on the terminal or the HTTP server.

const std = @import("std");
const augur = @import("augur");
const tokenizer = @import("augur-tokenizer");
const cli = @import("cli.zig");
const frontend = @import("frontend.zig");
const output = @import("output.zig");

const nemo_model = augur.nemo_model;
const Nemo = augur.engine_nemo.Nemo;
const Workers = augur.Workers;

/// Prints the setup lines while the library opens the model. It flushes after the slow steps.
pub const Progress = struct {
    overlays: []const []const u8 = &.{},
    four_bit: bool = false,
    out: *std.Io.Writer,
    failure: ?anyerror = null,

    fn call(ctx: *anyopaque, report: *const nemo_model.Report, step: nemo_model.Step) void {
        const self: *Progress = @ptrCast(@alignCast(ctx));
        if (self.failure != null) return;
        self.print(report, step) catch |err| {
            self.failure = err;
        };
    }

    pub fn print(self: *Progress, r: *const nemo_model.Report, step: nemo_model.Step) !void {
        const out = self.out;
        var cards_text: [4 * augur.tensix.max_cards]u8 = undefined;
        switch (step) {
            .overlay => return say(out, "overlay {s}\n", .{self.overlays[r.overlays - 1]}),
            .dense_quant => try say(out, "dense quant {d} matrices, {d} bf16 bytes to {d} q8_0 bytes in {d:.0} ms\n", .{ r.quant.tensors, r.quant.source_bytes, r.quant.bytes, millisOf(r.quant_ns) }),
            .near_experts => try say(out, "expert copies for the work groups {d} bytes in {d:.0} ms\n", .{ r.near_bytes, millisOf(r.near_ns) }),
            .resident => try say(out, "resident placed {d} bytes in {d:.0} ms\n", .{ r.resident_bytes, millisOf(r.resident_ns) }),
            .cards_open => try say(out, "Tenstorrent cards {s} open, {d:.1} GiB of card memory\n", .{ cardText(&cards_text, r.cards()), @as(f64, @floatFromInt(r.card_have)) / (1 << 30) }),
            .cards => try say(out, "Nemo on Tenstorrent cards {s}, {d} matrices and {d} expert layers, {d} card bytes in {d:.0} ms\n", .{ cardText(&cards_text, r.cards()), r.card_matrices, r.card_layers, r.card_bytes, millisOf(r.card_ns) }),
            .device => try say(out, "device placed {d} bytes in {d:.0} ms\n", .{ r.device_bytes, millisOf(r.device_ns) }),
            .head_device => try say(out, "device placed {d} head bytes\n", .{r.head_device_bytes}),
            .device_model => {
                if (r.block_refused) try say(out, "block prefill is off, because an overlay replaces routed experts\n", .{});
                if (r.listed_experts != 0) try say(out, "fixed experts {d} of the {d} in the list are on the device\n", .{ r.fixed_experts, r.listed_experts });
                try say(out, "Nemo resident NVIDIA, {s}, integer experts, {d} device bytes\n", .{ if (self.four_bit) "q4" else "q8", r.device_bytes });
            },
            else => return,
        }
        try out.flush();
    }
};

/// Names the first option that cannot go with `--compute tenstorrent`, or null when all can.
fn cardsProblem(args: cli.Args) ?[]const u8 {
    if (args.nemo_resident) return "does not go with --nemo-resident, which uses NVIDIA";
    if (args.dense_quant != .none) return "needs bf16 matrices, leave out --dense-quant";
    if (args.mtp and args.serve != null and args.slots != 1) return "takes one chat with --mtp, pass --slots 1";
    if (args.expert_load == .vram or args.expert_load == .vram_ram or args.expert_list != null) return "keeps all experts on the cards, leave out --expert-load vram and --expert-list";
    if (args.nemo_parts != null) return "does not go with --nemo-parts, use --cards";
    if (args.slots == 0 or args.slots > nemo_model.card_slots) return "takes 1 to 32 slots";
    return null;
}

/// Writes what an error of the cards means. Returns false for an error that is not about them.
fn explainCards(w: *std.Io.Writer, report: *const nemo_model.Report, err: anyerror) std.Io.Writer.Error!bool {
    const gib: f64 = 1.0 / 1073741824.0;
    switch (report.step) {
        .cards_open => switch (err) {
            error.NoCards => try w.writeAll("error: --compute tenstorrent: no Tenstorrent card opens, check the driver and that no other program uses the cards\n"),
            error.CardUnavailable => try w.print("error: --compute tenstorrent: card {d} does not open, check --cards and that no other program uses it\n", .{report.bad_card}),
            error.CardsTooSmall => try w.print("error: --compute tenstorrent: the weights need at least {d:.1} GiB of card memory and the {d} cards have {d:.1} GiB, all of Nemo is about 100 GB so it takes four cards, give more with --cards\n", .{
                @as(f64, @floatFromInt(report.card_need)) * gib, report.card_count, @as(f64, @floatFromInt(report.card_have)) * gib,
            }),
            error.UnsupportedDeviceOptions => try w.writeAll("error: --compute tenstorrent: these options do not go with the cards\n"),
            else => try w.print("error: --compute tenstorrent: the cards did not open: {t}, another program may use one of them\n", .{err}),
        },
        .cards => switch (err) {
            error.CardFull => try w.print("error: --compute tenstorrent: the {d} cards are full after {d} matrices and {d} of {d} expert layers, the weights need at least {d:.1} GiB and all of Nemo is about 100 GB, give more cards with --cards\n", .{
                report.card_count, report.card_matrices, report.card_layers, report.card_layers_all, @as(f64, @floatFromInt(report.card_need)) * gib,
            }),
            error.NotBf16 => try w.print("error: --compute tenstorrent: matrix '{s}' is not bf16\n", .{report.fault()}),
            else => try w.print("error: --compute tenstorrent: loading the weights onto the cards failed: {t}, the card may need a reset\n", .{err}),
        },
        else => return false,
    }
    return true;
}

/// Opens the model with the options of the command line. `slots` is the number of states that
/// stay on the device with `--nemo-resident`.
fn open(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    path: []const u8,
    workers: *Workers,
    info: *std.Io.Writer,
    want_text: bool,
    dispatched: bool,
) !*nemo_model.Model {
    const nvidia = std.mem.eql(u8, args.compute, "nvidia");
    const cards = std.mem.eql(u8, args.compute, "tenstorrent");
    if (args.card_clock != null and !cards) {
        complain(io, "error: --card-clock needs --compute tenstorrent\n", .{});
        return error.Unsupported;
    }
    if (args.cards != null and !cards) {
        complain(io, "error: --cards needs --compute tenstorrent\n", .{});
        return error.Unsupported;
    }
    var card_buffer: [augur.tensix.max_cards]u8 = undefined;
    const card_list: []const u8 = if (!cards) &.{} else if (cardsProblem(args)) |problem| {
        complain(io, "error: --compute tenstorrent {s}\n", .{problem});
        return error.Unsupported;
    } else if (args.cards) |text| augur.tensix.parseCards(text, &card_buffer) catch {
        complain(io, "error: --cards wants card numbers with commas between them, such as 0,1,2,3, at most {d} and none twice\n", .{augur.tensix.max_cards});
        return error.Unsupported;
    } else &.{};
    if (args.nemo_resident and (!nvidia or args.dense_quant == .none or args.expert_math != .integer or (args.mtp and args.mtp_depth != 1) or (args.seq orelse 8192) > 8192)) {
        complain(io, "error: --nemo-resident requires --compute nvidia --dense-quant q8, q8+head, q4 or q4+head --expert-math integer, window <=8192 and optional --mtp depth 1\n", .{});
        return error.Unsupported;
    }
    const slots: usize = if (args.serve != null) @max(1, args.slots) else if (cards and args.requests != null and !args.score_ids) @max(1, args.slots) else if (args.requests != null and args.nemo_resident and !args.score_ids and args.slots >= augur.engine_nemo.resident.batch_min) args.slots else if (args.requests != null) 2 else 1;
    if (args.nemo_resident and slots > nemo_model.full_slots) {
        complain(io, "error: --nemo-resident supports at most {d} slots\n", .{nemo_model.full_slots});
        return error.Unsupported;
    }
    const fixed = args.expert_load == .vram or args.expert_load == .vram_ram;
    if (fixed and !args.nemo_resident) {
        complain(io, "error: --expert-load with vram requires --nemo-resident\n", .{});
        return error.Unsupported;
    }
    if (fixed != (args.expert_list != null)) {
        complain(io, "error: --expert-list and --expert-load vram or vram+ram require each other\n", .{});
        return error.Unsupported;
    }
    var cut_buffer: [nemo_model.share.max_parts]nemo_model.share.Cut = undefined;
    const cuts = if (args.nemo_parts) |text| nemo_model.share.parse(text, &cut_buffer) catch {
        complain(io, "error: --nemo-parts wants CARD:SUBLAYERS for at most {d} cards, for example 0:36,1:36\n", .{nemo_model.share.max_parts});
        return error.Unsupported;
    } else &.{};
    if (cuts.len != 0 and (!args.nemo_resident or fixed)) {
        complain(io, "error: --nemo-parts requires --nemo-resident and experts in host memory\n", .{});
        return error.Unsupported;
    }
    var lists: std.ArrayList([]const u8) = .empty;
    defer lists.deinit(gpa);
    if (args.expert_list) |files| {
        var parts = std.mem.splitScalar(u8, files, ',');
        while (parts.next()) |file| try lists.append(gpa, file);
    }
    var progress: Progress = .{ .overlays = args.overlays[0..args.overlay_count], .four_bit = args.dense_quant == .q4 or args.dense_quant == .q4_head, .out = info };
    var report: nemo_model.Report = .{};
    const model = nemo_model.Model.open(gpa, io, path, workers, .{
        .overlays = args.overlays[0..args.overlay_count],
        .tokenizer = want_text,
        .dense_quant = switch (args.dense_quant) {
            inline else => |mode| @field(nemo_model.DenseQuant, @tagName(mode)),
        },
        .expert_math = switch (args.expert_math) {
            .exact => .exact,
            .integer => .integer,
        },
        .resident = args.resident orelse false,
        .expert_load = switch (args.expert_load) {
            inline else => |load| @field(nemo_model.ExpertLoad, @tagName(load)),
        },
        .expert_lists = lists.items,
        .device = if (cards)
            .{ .tenstorrent = .{ .cards = card_list, .slots = slots, .clock = frontend.clockOf(args) } }
        else if (args.nemo_resident)
            .{ .full = .{ .ordinal = args.device, .slots = slots, .block_prefill = dispatched and args.nemo_block_prefill, .cuts = cuts } }
        else if (nvidia)
            .{ .dense = .{ .ordinal = args.device } }
        else
            .none,
        .draft_depth = if (args.mtp) args.mtp_depth else null,
        .watch = .{ .ctx = &progress, .call = Progress.call },
    }, &report) catch |err| {
        switch (report.step) {
            .config => if (err == error.UnsupportedDeviceShape) {
                complain(io, "error: unsupported --nemo-resident model shape\n", .{});
                return error.Unsupported;
            } else if (err == error.BadSplit) {
                complain(io, "error: --nemo-parts: the parts take 72 sublayers in total, each has a GDP layer, and no cut separates a mixer from the MoE or dense layer after it\n", .{});
                return error.Unsupported;
            },
            .overlay => complain(io, "error: overlay '{s}': {s}: '{s}'\n", .{ args.overlays[report.overlays], nemo_model.overlayReason(err), report.fault() }),
            .expert_lists => complain(io, "error: --expert-list {s}: {s}\n", .{ args.expert_list orelse "", @errorName(err) }),
            .dense_quant => complain(io, "error: --dense-quant: {s}\n", .{@errorName(err)}),
            .near_experts => if (err == error.NotEnoughMemory) {
                complain(io, "error: --cluster: not enough free memory for the expert copies, close other programs or leave out --cluster\n", .{});
                return error.Unsupported;
            },
            .head => complain(io, "error: --mtp: {s}\n", .{@errorName(err)}),
            .head_quant => complain(io, "error: --mtp --dense-quant: {s}\n", .{@errorName(err)}),
            .cards_open, .cards => {
                var buffer: [768]u8 = undefined;
                var w = std.Io.File.stderr().writerStreaming(io, &buffer);
                if (explainCards(&w.interface, &report, err) catch false) {
                    w.interface.flush() catch {};
                    return error.Unsupported;
                }
            },
            .device_model => if (err == error.ResidentCapacity) {
                complain(io, "error: --nemo-resident: the model does not fit in the free memory of the device, close other programs that use it or leave out --nemo-resident\n", .{});
                return error.Unsupported;
            },
            else => {},
        }
        return err;
    };
    errdefer model.close();
    if (progress.failure) |err| return err;
    return model;
}

/// Runs the mode the command line asks for. `params` is the text of `params.json`.
pub fn launch(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    path: []const u8,
    params: []const u8,
    mode: cli.Mode,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
    interactive: bool,
) !void {
    var workers = try Workers.init(gpa, io, .{ .threads = args.threads, .by_node = args.cluster });
    defer workers.deinit() catch {};
    if (mode == .oneshot) return run(gpa, io, args, path, params, &workers, prompt_text);

    var info_buffer: [1024]u8 = undefined;
    const target: std.Io.File = if (mode == .serve) .stdout() else .stderr();
    var info_file = target.writerStreaming(io, &info_buffer);
    const info = &info_file.interface;
    defer info.flush() catch {};
    const model = try open(gpa, io, args, path, &workers, info, true, true);
    defer model.close();
    try info.flush();
    const reserved: u32 = args.seq orelse if (args.nemo_resident) 8192 else serve_window;
    if (mode == .serve) return frontend.listen(gpa, io, args.serve.?, args, sampling, .{ .nemo = model }, if (model.tensix) |card| &card.clock else null, model.engine(), model.text().?, reserved, &workers);
    const first: ?[]const u8 = if (prompt_text.len > 0) prompt_text else null;
    return frontend.converse(gpa, io, args, sampling, first, .{ .nemo = model }, model.engine(), model.text().?, reserved, interactive, &workers);
}

/// Positions a server or chat keeps per conversation.
const serve_window: u32 = 16384;

/// The card numbers with commas between them.
fn cardText(buffer: []u8, cards: []const u8) []const u8 {
    var w: std.Io.Writer = .fixed(buffer);
    for (cards, 0..) |card, i| w.print("{s}{d}", .{ if (i == 0) "" else ",", card }) catch break;
    return w.buffered();
}

fn say(out: *std.Io.Writer, comptime fmt: []const u8, args: anytype) !void {
    try out.print(fmt, args);
}

fn millisOf(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1.0e6;
}

fn millis(from: std.Io.Clock.Timestamp, to: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).raw.nanoseconds)) / 1.0e6;
}

fn marks(t: *const tokenizer.Tekken) !augur.Thinking.Marks {
    var start: ?u32 = null;
    var end: ?u32 = null;
    for (0..t.specialCount()) |i| {
        const id: u32 = @intCast(i);
        const name = t.specialText(id);
        if (std.mem.eql(u8, name, "[THINK]")) start = id;
        if (std.mem.eql(u8, name, "[/THINK]")) end = id;
    }
    return .{ .start = start orelse return error.MissingThinkingMarks, .end = end orelse return error.MissingThinkingMarks };
}

fn run(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    path: []const u8,
    params: []const u8,
    workers: *Workers,
    prompt_text: []const u8,
) !void {
    const ids_mode = args.prompt_ids != null or args.requests != null;
    if (args.mtp) {
        const temp = if (ids_mode) args.temp orelse 1.0 else args.temp orelse 0;
        const reason: ?[]const u8 = if (args.requests != null) "does not serve request files" else if (temp > 0) "needs greedy decoding, pass --temp 0" else if (args.logprobs or args.score_ids) "does not give log probabilities" else null;
        if (reason) |text| {
            complain(io, "error: --mtp {s}\n", .{text});
            return error.InvalidMtp;
        }
    }
    const terminal = std.Io.File.stdout().isTty(io) catch false;
    var out_buffer: [output.block_size]u8 = undefined;
    var out_file = std.Io.File.stdout().writerStreaming(io, out_buffer[0..output.bufferLen(args.stream, terminal)]);
    // Batch mode sends its answers to stdout, so the progress lines go to stderr.
    var info_buffer: [1024]u8 = undefined;
    var info_file = std.Io.File.stderr().writerStreaming(io, &info_buffer);
    const stdout = if (args.requests != null and args.responses == null) &info_file.interface else &out_file.interface;
    defer stdout.flush() catch {};

    var config = try augur.NemoConfig.fromParams(gpa, params);
    defer config.deinit();

    var ids: []const u32 = &.{};
    defer gpa.free(ids);
    const want_tekken = args.prompt_ids == null and args.requests == null;
    if (args.prompt_ids) |ids_path| {
        const file_text = try std.Io.Dir.cwd().readFileAlloc(io, ids_path, gpa, .unlimited);
        defer gpa.free(file_text);
        ids = augur.nemo_ids.parseIds(gpa, file_text, config.vocab_size) catch |err| {
            complain(io, "error: {s}: {s}\n", .{ ids_path, @errorName(err) });
            return err;
        };
        if (ids.len == 0 or ids.len >= max_context) {
            complain(io, "error: {s}: the prompt needs between 1 and {d} ids\n", .{ ids_path, max_context - 1 });
            return error.EmptyPrompt;
        }
    }

    const model = try open(gpa, io, args, path, workers, stdout, want_tekken or (args.max_thinking_tokens != null and args.requests == null), false);
    defer model.close();
    const api = model.engine();
    const text = if (want_tekken) model.text() else null;
    if (text) |t| {
        ids = try t.prompt(gpa, .{
            .text = prompt_text,
            .system = if (args.chat) args.system else null,
            .effort = if (args.effort) |e| switch (e) {
                .low => .low,
                .high => .high,
                .max => .max,
            } else null,
            .mode = if (args.chat) .chat else .raw,
        });
        if (ids.len == 0) return error.EmptyPrompt;
    }

    const clock = std.Io.Clock.Timestamp.now;
    if (args.requests) |file| {
        try serveRequests(gpa, io, args, model.config, api, file, path);
        return;
    }

    const wanted: usize = args.tokens orelse 256;
    const budget: usize = if (ids_mode) @min(wanted, max_context - ids.len) else wanted;
    if (args.nemo_resident and ids.len +| budget > augur.engine_nemo.resident.capacity) {
        complain(io, "error: --nemo-resident needs prompt plus generation <= 8192 tokens\n", .{});
        return error.Unsupported;
    }
    const handle = try api.create(gpa, @intCast(ids.len + budget));
    defer api.destroy(gpa, handle);

    const t_prefill = clock(io, .awake);
    try api.prefill(handle, ids);
    const prefill_ms = millis(t_prefill, clock(io, .awake));

    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(gpa);
    var logprobs: std.ArrayList(f32) = .empty;
    defer logprobs.deinit(gpa);
    const t_decode = clock(io, .awake);
    const options: Generation = .{
        .temperature = if (ids_mode) args.temp orelse 1.0 else if (args.nemo_resident) args.temp orelse 0 else 0,
        .seed = args.seed orelse 0,
        .keep_eos = ids_mode,
        .logprobs = args.logprobs,
        .min_p = args.min_p orelse 0,
    };
    const settings = augur.Thinking.Options{ .limit = args.max_thinking_tokens, .marks = if (args.max_thinking_tokens != null) try marks(&model.tekken.?) else null };
    var thought = try settings.begin(ids, null);
    if (args.mtp) {
        try generateMtp(gpa, api, handle, budget, options.keep_eos, &out, &thought);
    } else {
        try generate(gpa, api, handle, budget, options, &out, &logprobs, &thought);
    }
    const decode_ms = millis(t_decode, clock(io, .awake));

    if (text) |t| {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(gpa);
        for (out.items) |id| try t.decodeToken(id, true, &bytes, gpa);
        try say(stdout, "{s}\n", .{bytes.items});
    }

    const steps: f64 = @floatFromInt(@max(out.items.len, 1) - 1);
    const per_token = if (steps > 0) decode_ms / steps else 0;
    const rate = if (per_token > 0) 1000.0 / per_token else 0;
    if (model.device) |*engine| try say(stdout, "device launches {d}, {d:.1} per token, syncs {d}, {d:.1} per token\n", .{ engine.launches, @as(f64, @floatFromInt(engine.launches)) / @as(f64, @floatFromInt(ids.len + out.items.len - 1)), engine.syncs, @as(f64, @floatFromInt(engine.syncs)) / @as(f64, @floatFromInt(ids.len + out.items.len - 1)) });
    if (Nemo.speculator(handle)) |s| {
        const stats = s.stats;
        const per_pass = if (stats.passes > 0) @as(f64, @floatFromInt(stats.tokens)) / @as(f64, @floatFromInt(stats.passes)) else 0;
        try say(stdout, "mtp depth {d}, passes {d}, drafts {d}, accepted {d}, {d:.2} tokens per pass\n", .{ args.mtp_depth, stats.passes, stats.drafts, stats.accepted, per_pass });
        if (stats.passes > 0) {
            const passes: f64 = @floatFromInt(stats.passes);
            try say(stdout, "mtp per pass draft {d:.1} ms, verify {d:.1} ms, rest {d:.1} ms, fallbacks {d}\n", .{
                @as(f64, @floatFromInt(stats.draft_ns)) / 1e6 / passes,
                @as(f64, @floatFromInt(stats.verify_ns)) / 1e6 / passes,
                @as(f64, @floatFromInt(stats.rest_ns)) / 1e6 / passes,
                stats.fallbacks,
            });
        }
    }
    try say(stdout, "prompt tokens {d}, generated tokens {d}, prefill {d:.0} ms, decode {d:.1} ms per token, {d:.2} tokens per second\n", .{
        ids.len, out.items.len, prefill_ms, per_token, rate,
    });
    if (args.emit_ids or args.ids_out != null or args.prompt_ids != null) {
        try emitSingle(gpa, io, args, stdout, out.items, logprobs.items);
    }
}

const max_context = 4096;

const Generation = struct {
    /// Zero picks the best token every time.
    temperature: f32,
    seed: u64,
    /// Whether an EOS token the model picks stays in the list.
    keep_eos: bool,
    logprobs: bool,
    min_p: f32 = 0,
    /// Takes the log probabilities after the `min_p` cutoff, one for each of `logprobs`.
    sampled: ?*std.ArrayList(f32) = null,
};

/// Picks tokens until `budget` tokens are made or the model emits EOS. The state holds the
/// prompt. With a temperature above zero the pick comes from the full softmax of
/// `logits / temperature`, less what `min_p` leaves out. There is no top k, no top p and no
/// penalty. The xoshiro generator starts from the seed, so a seed gives the same answer on
/// every run.
fn generate(
    gpa: std.mem.Allocator,
    api: augur.engine.Engine,
    state: *augur.engine.State,
    budget: usize,
    options: Generation,
    ids: *std.ArrayList(u32),
    logprobs: *std.ArrayList(f32),
    thought: *augur.Thinking,
) !void {
    var prng = std.Random.DefaultPrng.init(options.seed);

    while (ids.items.len < budget) {
        const logits = api.logits(state);
        const greedy = options.temperature <= 0 and !options.logprobs;
        const drawn = if (greedy) augur.sample.Drawn{ .token = thought.force(ids.items.len) orelse augur.sample.argmaxWide(logits), .logprob = 0 } else thought.draw(ids.items.len, logits, options.temperature, options.min_p, prng.random());
        const next = drawn.token;
        thought.observe(next);
        if (options.logprobs) try logprobs.append(gpa, drawn.logprob);
        if (options.sampled) |list| try list.append(gpa, drawn.cut_logprob);
        if (next == tokenizer.Tekken.eos_id) {
            if (options.keep_eos) try ids.append(gpa, next) else if (options.logprobs) _ = logprobs.pop();
            break;
        }
        try ids.append(gpa, next);
        if (ids.items.len == budget) break;
        try api.step(state, next);
    }
}

/// Greedy decoding with the multi token prediction head. It gives the ids that `generate`
/// gives at temperature zero.
fn generateMtp(
    gpa: std.mem.Allocator,
    api: augur.engine.Engine,
    state: *augur.engine.State,
    budget: usize,
    keep_eos: bool,
    ids: *std.ArrayList(u32),
    thought: *augur.Thinking,
) !void {
    var owed = thought.force(0) orelse augur.sample.argmaxWide(api.logits(state));
    var drafts: [augur.nemo_spec.max_depth]u32 = undefined;
    while (ids.items.len < budget) {
        if (owed == tokenizer.Tekken.eos_id) {
            if (keep_eos) try ids.append(gpa, owed);
            return;
        }
        try ids.append(gpa, owed);
        thought.observe(owed);
        if (ids.items.len == budget) return;
        const room = thought.room(@min(budget - ids.items.len - 1, api.info.max_drafts));
        const accepted = try api.stepMany(state, owed, room, &drafts);
        for (drafts[0..accepted]) |draft| {
            if (draft == tokenizer.Tekken.eos_id) {
                if (keep_eos) try ids.append(gpa, draft);
                return;
            }
            try ids.append(gpa, draft);
            thought.observe(draft);
            if (ids.items.len == budget) return;
        }
        owed = thought.force(ids.items.len) orelse augur.sample.argmaxWide(api.logits(state));
    }
}

/// Appends the natural log probability of every id under the full softmax, each one given the
/// ids before it. `state` holds the prompt, and its logits predict the first id.
fn score(
    gpa: std.mem.Allocator,
    api: augur.engine.Engine,
    state: *augur.engine.State,
    response: []const u32,
    logprobs: *std.ArrayList(f32),
) !void {
    for (response, 0..) |token, i| {
        try logprobs.append(gpa, augur.sample.logProb(api.logits(state), token, 1.0));
        if (i + 1 < response.len) try api.step(state, token);
    }
}

fn complain(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buffer: [512]u8 = undefined;
    var w = std.Io.File.stderr().writerStreaming(io, &buffer);
    w.interface.print(fmt, args) catch {};
    w.interface.flush() catch {};
}

fn writeFileText(io: std.Io, path: []const u8, parts: []const []const u8) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var w = file.writerStreaming(io, &buffer);
    for (parts) |part| try w.interface.writeAll(part);
    try w.interface.flush();
}

fn emitSingle(gpa: std.mem.Allocator, io: std.Io, args: cli.Args, stdout: *std.Io.Writer, ids: []const u32, logprobs: []const f32) !void {
    if (args.ids_out) |path| {
        var text: std.Io.Writer.Allocating = .init(gpa);
        defer text.deinit();
        try augur.nemo_ids.writeIds(&text.writer, ids);
        try text.writer.writeByte('\n');
        if (args.logprobs) {
            try augur.nemo_ids.writeLogprobs(&text.writer, logprobs);
            try text.writer.writeByte('\n');
        }
        try writeFileText(io, path, &.{text.written()});
        return;
    }
    if (args.logprobs) {
        try stdout.writeAll("logprobs: ");
        try augur.nemo_ids.writeLogprobs(stdout, logprobs);
        try stdout.writeByte('\n');
    }
    try augur.nemo_ids.writeIds(stdout, ids);
    try stdout.writeByte('\n');
}

/// Answers every line of a request file with one model load. Requests that share a prompt
/// share its prefill, because the state after the prompt is copied rather than computed again.
fn serveRequests(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: cli.Args,
    config: augur.NemoConfig,
    api: augur.engine.Engine,
    path: []const u8,
    model_path: []const u8,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    const window: u32 = if (args.nemo_resident) args.seq orelse 8192 else max_context;
    defer arena_state.deinit();
    const arena = arena_state.allocator();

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
        var request = augur.nemo_ids.parseRequest(arena, line, config.vocab_size) catch |err| {
            complain(io, "error: {s} line {d}: {s}\n", .{ path, line_no, @errorName(err) });
            return err;
        };
        if (args.score_ids and (request.response_token_ids.len == 0 or request.prompt_token_ids.len + request.response_token_ids.len > window)) {
            complain(io, "error: {s} line {d}: a scored row needs response_token_ids and room for them after the prompt\n", .{ path, line_no });
            return error.InvalidRequest;
        }
        request.seed = augur.nemo_ids.rowSeed(request.seed, args.seed, requests.items.len) orelse if (args.score_ids) 0 else {
            var id_text: std.Io.Writer.Allocating = .init(gpa);
            defer id_text.deinit();
            try std.json.Stringify.value(request.id, .{}, &id_text.writer);
            complain(io, "error: {s} line {d}: request id {s} has no seed, give one in the row or pass --seed\n", .{ path, line_no, id_text.written() });
            return error.MissingSeed;
        };
        if (request.prompt_token_ids.len == 0 or request.prompt_token_ids.len >= window) {
            complain(io, "error: {s} line {d}: the prompt needs between 1 and {d} ids\n", .{ path, line_no, window - 1 });
            return error.InvalidRequest;
        }
        const wanted = request.max_tokens orelse args.tokens orelse 256;
        const available = window - request.prompt_token_ids.len;
        if (!args.score_ids and wanted > available) {
            var label: std.Io.Writer.Allocating = .init(gpa);
            defer label.deinit();
            try std.json.Stringify.value(request.id, .{}, &label.writer);
            complain(io, "warning: {s} line {d}, request {s}: {d} prompt tokens + {d} max_tokens exceed context {d}, limiting the answer to {d} tokens\n", .{ path, line_no, label.written(), request.prompt_token_ids.len, wanted, window, available });
        }
        try requests.append(arena, request);
    }

    var thinking = augur.Thinking.Options{ .limit = args.max_thinking_tokens };
    if (!args.score_ids) for (requests.items) |r| {
        if (r.max_thinking_tokens == null and thinking.limit == null) continue;
        const file = try std.fs.path.join(arena, &.{ model_path, "tekken.json" });
        const json = try std.Io.Dir.cwd().readFileAlloc(io, file, gpa, .unlimited);
        defer gpa.free(json);
        var t = try tokenizer.Tekken.init(gpa, json);
        defer t.deinit();
        thinking.marks = try marks(&t);
        break;
    };
    var sink_file: ?std.Io.File = null;
    defer if (sink_file) |f| f.close(io);
    var sink_buffer: [output.block_size]u8 = undefined;
    var sink = if (args.responses) |out_path| blk: {
        sink_file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
        break :blk sink_file.?.writerStreaming(io, &sink_buffer);
    } else std.Io.File.stdout().writerStreaming(io, &sink_buffer);
    defer sink.interface.flush() catch {};
    if (args.slots >= (if (std.mem.eql(u8, args.compute, "tenstorrent")) @as(u32, 2) else augur.engine_nemo.resident.batch_min) and api.info.capabilities.batch and !args.score_ids) return augur.engine_nemo.requests.run(gpa, api, requests.items, &sink.interface, window, args.tokens orelse 256, args.temp orelse 1.0, args.min_p orelse 0, thinking);
    const work = try api.create(gpa, window);
    defer api.destroy(gpa, work);
    const saved = try api.create(gpa, window);
    defer api.destroy(gpa, saved);
    var saved_prompt: []const u32 = &.{};

    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(gpa);
    var logprobs: std.ArrayList(f32) = .empty;
    defer logprobs.deinit(gpa);

    var sampled: std.ArrayList(f32) = .empty;
    defer sampled.deinit(gpa);

    const clock = std.Io.Clock.Timestamp.now;
    for (requests.items, 0..) |request, at| {
        const prompt = request.prompt_token_ids;
        const seed = request.seed.?;
        const t_row = clock(io, .awake);
        var shared_prefill = false;
        const wanted: usize = request.max_tokens orelse args.tokens orelse 256;
        const budget = @min(wanted, window - prompt.len);

        if (!std.mem.eql(u32, prompt, saved_prompt)) {
            api.reset(work);
            try api.prefill(work, prompt);
            saved_prompt = &.{};
            const shared = at + 1 < requests.items.len and
                std.mem.eql(u32, prompt, requests.items[at + 1].prompt_token_ids);
            if (shared) {
                try api.copy(saved, work);
                saved_prompt = prompt;
            }
        } else {
            try api.copy(work, saved);
            shared_prefill = true;
        }
        const t_decode = clock(io, .awake);
        const prefill_ms = millis(t_row, t_decode);

        ids.clearRetainingCapacity();
        logprobs.clearRetainingCapacity();
        sampled.clearRetainingCapacity();
        if (args.score_ids) {
            try score(gpa, api, work, request.response_token_ids, &logprobs);
            try augur.nemo_ids.writeResponse(&sink.interface, request.id, request.response_token_ids, logprobs.items, null, null);
            try sink.interface.flush();
            complain(io, "scored {d} tokens after {d} prompt tokens in {d:.0} ms\n", .{ request.response_token_ids.len, prompt.len, millis(t_decode, clock(io, .awake)) });
            continue;
        }
        var thought = try thinking.begin(prompt, request.max_thinking_tokens);
        const min_p = request.min_p orelse args.min_p orelse 0;
        try generate(gpa, api, work, budget, .{
            .temperature = request.temperature orelse args.temp orelse 1.0,
            .seed = seed,
            .keep_eos = true,
            .logprobs = true,
            .min_p = min_p,
            .sampled = &sampled,
        }, &ids, &logprobs, &thought);
        try augur.nemo_ids.writeResponse(&sink.interface, request.id, ids.items, logprobs.items, if (min_p > 0) sampled.items else null, thought.forced_index);
        try sink.interface.flush();
        const decode_ms = millis(t_decode, clock(io, .awake));
        var id_line: std.Io.Writer.Allocating = .init(gpa);
        defer id_line.deinit();
        try std.json.Stringify.value(request.id, .{}, &id_line.writer);
        complain(io, "request {s}: prefill {d:.0} ms, decode {d:.1} ms per token, {d} tokens, shared prefill {s}\n", .{
            id_line.written(), prefill_ms, decode_ms / @as(f64, @floatFromInt(@max(ids.items.len, 1))), ids.items.len, if (shared_prefill) "yes" else "no",
        });
    }
    try sink.interface.flush();
}

test "thinking limit matches the cut prompt on a tiny model" {
    const a = std.testing.allocator;
    const tiny = try augur.test_support.NemoTiny.create(a, 0x5eed);
    defer tiny.destroy(a);
    var model = Nemo.init(.{}, &tiny.model, tiny.config, null, 0, 16);
    model.experts = tiny.float_experts.provider();
    const api = model.interface();
    const state = try api.create(a, 16);
    defer api.destroy(a, state);
    const options = Generation{ .seed = 42, .temperature = 0, .keep_eos = true, .logprobs = true };
    const prompt = &[_]u32{ 3, 7, 1 };
    var plain: std.ArrayList(u32) = .empty;
    defer plain.deinit(a);
    var cut: std.ArrayList(u32) = .empty;
    defer cut.deinit(a);
    var suffix: std.ArrayList(u32) = .empty;
    defer suffix.deinit(a);
    var scores: std.ArrayList(f32) = .empty;
    defer scores.deinit(a);
    var none = augur.Thinking{};
    api.reset(state);
    try api.prefill(state, prompt);
    try generate(a, api, state, 7, options, &plain, &scores, &none);
    try std.testing.expect(plain.items.len >= 3);
    var end: u32 = 4;
    while (std.mem.indexOfScalar(u32, plain.items[0..3], end) != null) end += 1;
    const setting = augur.Thinking.Options{ .marks = .{ .start = 3, .end = end }, .limit = 2 };
    var thought = try setting.begin(prompt, null);
    api.reset(state);
    try api.prefill(state, prompt);
    scores.clearRetainingCapacity();
    try generate(a, api, state, 7, options, &cut, &scores, &thought);
    try std.testing.expectEqual(2, thought.forced_index.?);
    try std.testing.expectEqualSlices(u32, plain.items[0..2], cut.items[0..2]);
    try std.testing.expectEqual(end, cut.items[2]);
    api.reset(state);
    try api.prefill(state, prompt);
    try api.prefill(state, cut.items[0..2]);
    try std.testing.expectEqual(augur.sample.logProb(api.logits(state), end, 1), scores.items[2]);
    try api.step(state, end);
    var after = try setting.begin(cut.items[0..3], null);
    scores.clearRetainingCapacity();
    try generate(a, api, state, 4, options, &suffix, &scores, &after);
    try std.testing.expectEqualSlices(u32, suffix.items, cut.items[3..]);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const weights = try augur.test_support.tinyHead(a, arena.allocator(), 0x4ead);
    var host = try augur.test_support.Scope.init(a);
    defer host.deinit();
    for (1..augur.nemo_spec.max_depth + 1) |depth| {
        var drafted = Nemo.init(.{ .compute = &host.engine }, &tiny.model, tiny.config, &weights, depth, 16);
        drafted.experts = tiny.float_experts.provider();
        drafted.head_experts = .{ .ctx = &tiny.float_experts, .run = augur.test_support.floatExpert };
        const engine = drafted.interface();
        const handle = try engine.create(a, 16);
        defer engine.destroy(a, handle);
        engine.reset(handle);
        try engine.prefill(handle, prompt);
        var result: std.ArrayList(u32) = .empty;
        defer result.deinit(a);
        var bounded = try setting.begin(prompt, null);
        try generateMtp(a, engine, handle, 7, true, &result, &bounded);
        try std.testing.expectEqualSlices(u32, cut.items, result.items);
        try std.testing.expectEqual(2, bounded.forced_index.?);
    }
}

test "the options that do not go with the cards are named" {
    var args: cli.Args = .{ .compute = "tenstorrent" };
    try std.testing.expectEqual(null, cardsProblem(args));
    args.slots = 32;
    try std.testing.expectEqual(null, cardsProblem(args));
    args.slots = 33;
    try std.testing.expect(std.mem.indexOf(u8, cardsProblem(args).?, "1 to 32 slots") != null);
    args.slots = 0;
    try std.testing.expect(cardsProblem(args) != null);
    args = .{ .compute = "tenstorrent", .mtp = true };
    try std.testing.expectEqual(null, cardsProblem(args));
    args.serve = "127.0.0.1:1";
    args.slots = 1;
    try std.testing.expectEqual(null, cardsProblem(args));
    const refused = [_]struct { args: cli.Args, text: []const u8 }{
        .{ .args = .{ .nemo_resident = true }, .text = "--nemo-resident" },
        .{ .args = .{ .dense_quant = .q8 }, .text = "--dense-quant" },
        .{ .args = .{ .mtp = true, .serve = "127.0.0.1:1", .slots = 2 }, .text = "--mtp" },
        .{ .args = .{ .expert_load = .vram }, .text = "--expert-load" },
        .{ .args = .{ .expert_list = "list.json" }, .text = "--expert-list" },
        .{ .args = .{ .nemo_parts = "0:72" }, .text = "--nemo-parts" },
    };
    for (refused) |case| try std.testing.expect(std.mem.indexOf(u8, cardsProblem(case.args).?, case.text) != null);
}

test "an error of the cards says what to do" {
    var report: nemo_model.Report = .{ .step = .cards_open, .card_count = 2, .card_need = 100 << 30, .card_have = 64 << 30, .bad_card = 3 };
    var buffer: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try std.testing.expect(try explainCards(&w, &report, error.CardsTooSmall));
    try std.testing.expectEqualStrings("error: --compute tenstorrent: the weights need at least 100.0 GiB of card memory and the 2 cards have 64.0 GiB, all of Nemo is about 100 GB so it takes four cards, give more with --cards\n", w.buffered());
    _ = w.consumeAll();
    try std.testing.expect(try explainCards(&w, &report, error.CardUnavailable));
    try std.testing.expectEqualStrings("error: --compute tenstorrent: card 3 does not open, check --cards and that no other program uses it\n", w.buffered());
    _ = w.consumeAll();
    try std.testing.expect(try explainCards(&w, &report, error.NoCards));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "no Tenstorrent card opens") != null);
    _ = w.consumeAll();
    report.step = .cards;
    report.card_matrices = 120;
    report.card_layers = 7;
    report.card_layers_all = 40;
    try std.testing.expect(try explainCards(&w, &report, error.CardFull));
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "full after 120 matrices and 7 of 40 expert layers") != null);
    _ = w.consumeAll();
    try std.testing.expect(try explainCards(&w, &report, error.NotBf16));
    report.step = .layers;
    try std.testing.expect(!try explainCards(&w, &report, error.OutOfMemory));
}

test "card numbers print with commas" {
    var buffer: [16]u8 = undefined;
    try std.testing.expectEqualStrings("0,1,2,3", cardText(&buffer, &.{ 0, 1, 2, 3 }));
    try std.testing.expectEqualStrings("", cardText(&buffer, &.{}));
}
