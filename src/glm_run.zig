//! Runs a GLM-5.3 Flash checkpoint: one prompt, a chat on the terminal or the HTTP server.

const std = @import("std");
const augur = @import("augur");
const weights_mod = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const chat_lib = @import("augur-chat");
const cli = @import("cli.zig");
const console = @import("console.zig");
const frontend = @import("frontend.zig");
const output = @import("output.zig");
const repl = @import("repl.zig");
const tools = @import("glm_tools.zig");

const File = std.Io.File;
const Args = cli.Args;
const glm_model = augur.glm_model;
const Workers = augur.Workers;

const say = console.say;
const sayf = console.sayf;
const elapsed = console.elapsed;
const seconds = console.seconds;
const gib = console.gib;
const isStop = augur.engine_glm.isStop;

/// Prints the setup lines while the library opens the model.
pub const Progress = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    options: *const glm_model.Options,
    workers: *const Workers,
    failure: ?anyerror = null,

    fn call(ctx: *anyopaque, report: *const glm_model.Report, stage: glm_model.Stage) void {
        const self: *Progress = @ptrCast(@alignCast(ctx));
        if (self.failure != null) return;
        self.print(report, stage) catch |err| {
            self.failure = err;
        };
    }

    pub fn print(self: *Progress, r: *const glm_model.Report, stage: glm_model.Stage) !void {
        const io = self.io;
        const gpa = self.gpa;
        const options = self.options;
        switch (stage) {
            .device => {
                if (options.expert_rows != 0) try sayf(io, gpa, "experts    {d} Q6_K down rows per expert on NVIDIA\n", .{options.expert_rows});
                if (options.nvfp4) try say(io, "precision  experimental NVFP4 for supported Q8_0 projections (lossy)\n");
                if (r.device_node) |node| {
                    if (r.memory_nodes) |nodes| {
                        try sayf(io, gpa, "numa       {d} memory nodes, device {d} on node {d}, uploads {s}\n", .{ nodes.count(), r.device, node, if (nodes.contains(node)) "prefer local memory" else "use default policy" });
                    }
                }
                try sayf(io, gpa, "compute    anvil {s}\n", .{r.backend});
                try sayf(io, gpa, "threads    {d}\n", .{r.threads});
            },
            .files => {
                try sayf(io, gpa, "weights    {s}\n", .{switch (r.residency) {
                    .resident => "read into memory",
                    .mapped => "mapped from the file",
                    .automatic => "unresolved",
                }});
                try sayf(io, gpa, "model      {s}, {d} shards, {d} tensors\n", .{ r.architecture, r.shards, r.tensors });
            },
            .prefault => try sayf(io, gpa, "prefault   {d} tensors in {d:.1} s\n", .{ r.tensors, seconds(r.prefault_ns) }),
            .workers => if (self.workers.cluster) |c| {
                for (c.groups) |group| {
                    if (group.count == 0) continue;
                    try sayf(io, gpa, "group      node {d}, {d} workers, first CPU {d}{s}\n", .{ group.node, group.count, c.workers[group.first].cpu, if (group.first == 0) ", dispatch" else "" });
                }
            },
            .packed_experts => {
                if (r.placement_nodes) |count| try sayf(io, gpa, "placement  {d} memory nodes in CPU affinity mask\n", .{count});
                try sayf(io, gpa, "packed     {d:.2} GiB in {d:.2} s\n", .{ gib(r.packed_bytes), seconds(r.packed_ns) });
            },
            .down => try sayf(io, gpa, "down       {d:.2} GiB across {d} memory nodes\n", .{ gib(r.down_bytes), r.down_nodes }),
            .active => try sayf(io, gpa, "active     {d:.2} GiB of remaining matrices in {d:.2} s\n", .{ gib(r.active_bytes), seconds(r.active_ns) }),
            .layers => try sayf(io, gpa, "layers     {d}{s}\nhidden     {d}, vocab {d}, streams {d}\n", .{
                r.layers,
                if (!r.drafting_head) "" else if (options.drafting) " plus an MTP head" else " plus an MTP head, skipped",
                r.hidden,
                r.vocab,
                r.streams,
            }),
        }
    }
};

fn sayCache(io: std.Io, gpa: std.mem.Allocator, counts: ?glm_model.CacheCounts) void {
    const cache = counts orelse return;
    sayf(io, gpa, "kernels    {d} hits, {d} misses, {d} saved\n", .{ cache.hits, cache.misses, cache.writes }) catch {};
}

/// Opens the model, applies the diagnostic switches and hands over to the mode.
/// Prompt tokens per pass.
fn chunkOf(args: Args) u32 {
    return args.chunk orelse 64;
}

pub fn launch(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: Args,
    path: []const u8,
    mode: cli.Mode,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
    interactive: bool,
) !void {
    var workers = try Workers.init(gpa, io, .{ .threads = args.threads, .by_node = args.cluster });
    defer workers.deinit() catch |err| std.log.warn("could not restore affinity ({s})", .{@errorName(err)});
    var options: glm_model.Options = .{
        .compute = args.compute,
        .device = args.device,
        .kernel_cache = args.kernel_cache,
        .nvfp4 = args.nvfp4,
        .adaptive_moe = args.adaptive_moe,
        .expert_rows = args.expert_rows,
        .interleave = !args.no_interleave,
        // Serving produces without end and always wants the weights in memory. A one shot
        // generation usually does not. Either flag overrides the guess.
        .residency = if (args.resident) |want|
            (if (want) .resident else .mapped)
        else if (mode != .oneshot and !args.resident_active)
            .automatic
        else
            .mapped,
        .prefault = args.prefault,
        .pack_experts = args.pack_experts,
        .pack_local = args.pack_local,
        .bind_rows = args.bind_experts,
        .resident_down = args.resident_down,
        .expand_down = args.speculate and !args.q6_integer and args.expert_rows == 0,
        .resident_active = args.resident_active,
        .drafting = args.speculate or args.draft,
        // Speculation prefills through its own chunk, so the engine makes none for it.
        .chunk = if (mode == .oneshot and (args.speculate or chunkOf(args) <= 1)) 0 else chunkOf(args),
        .load_layers = !args.kernels and !args.bench,
    };
    var progress: Progress = .{ .io = io, .gpa = gpa, .options = &options, .workers = &workers };
    options.watch = .{ .ctx = &progress, .call = Progress.call };
    var report: glm_model.Report = .{};
    const model = glm_model.Model.open(gpa, io, path, &workers, options, &report) catch |err| {
        sayCache(io, gpa, report.cache);
        return err;
    };
    defer model.close();
    defer sayCache(io, gpa, model.cacheCounts());
    if (progress.failure) |err| return err;
    if (args.perf_map) if (model.device.host) |*host| try augur.perf_map.write(io, gpa, host);

    if (args.kernels) return tools.kernels(io, gpa, &model.device, &model.store, workers.pool.?, workers.threads);
    if (args.bench) return tools.bench(io, gpa, &model.store, workers.pool.?, workers.threads);

    const loaded = &model.loaded.?;
    if (args.layers) |n| {
        // Truncating the stack turns perplexity into a function of depth, so a layer range
        // that corrupts the residual shows up as the point where the curve falls apart.
        if (n == 0 or n > loaded.weights.layers.len) return error.BadLayerCount;
        loaded.weights.layers = loaded.weights.layers[0..n];
        try sayf(io, gpa, "depth      truncated to {d} layers\n", .{n});
    }

    if (args.shared_only) {
        // Zeroing the routed weight leaves only the shared expert contributing. The shared
        // expert is q8_0 while the routed ones are iq3_s and iq4_xs, so this isolates whether
        // the aggressively quantized experts are carrying signal or noise.
        for (@constCast(loaded.weights.layers)) |*layer| {
            switch (layer.mlp) {
                .sparse => |*s| s.params.router.scale = 0.0,
                .dense => {},
            }
        }
        try say(io, "routed     experts disabled, shared expert only\n");
    }

    const context_length = model.config.context_length;
    switch (mode) {
        .oneshot => return oneshot(gpa, io, args, model, prompt_text, sampling),
        .serve => {
            const reserved = args.seq orelse model.serveWindow();
            return frontend.listen(gpa, io, args.serve.?, args, sampling, .{ .glm = model }, null, model.engine(), model.text(), reserved, &workers);
        },
        .chat => {
            if (!std.mem.eql(u8, model.config.architecture, "glm5next")) return error.ChatUnsupported;
            const first: ?[]const u8 = if (prompt_text.len > 0) prompt_text else null;
            const reserved = args.seq orelse capped(default_window, context_length);
            return frontend.converse(gpa, io, args, sampling, first, .{ .glm = model }, model.engine(), model.text(), reserved, interactive, &workers);
        },
    }
}

fn capped(wanted: u64, context_length: u64) u32 {
    const limit = if (context_length == 0) wanted else @min(wanted, context_length);
    return @intCast(@min(limit, std.math.maxInt(u32)));
}

/// Positions reserved when serving. The window is reserved once and reused for every request,
/// and a harness sends a whole conversation and grows it a turn at a time. Each position costs
/// about 50 KiB across the latent caches, which is nothing beside the weights.
const serve_window: u64 = 32768;

fn oneshot(
    gpa: std.mem.Allocator,
    io: std.Io,
    args: Args,
    opened: *glm_model.Model,
    prompt_text: []const u8,
    sampling: augur.sample.Override,
) !void {
    const loaded = opened.loaded.?;
    const vocab = &opened.vocab;
    const compute = &opened.device;
    const worker_pool = opened.workers.pool.?;
    const topology = opened.topology();
    const architecture = opened.config.architecture;

    // `--raw` encodes the text with no prefix at all, which is what llama-cli does with a
    // bare `-p`, so traces from the two can be compared token for token.
    // GLM5 checkpoints are trained on their chat template.  Treat that as the
    // default for this architecture; `--raw` remains the explicit escape hatch
    // for continuation/debugging experiments.
    const use_chat = args.chat or (!args.raw and std.mem.eql(u8, architecture, "glm5next"));
    if (args.system != null and !use_chat) return error.SystemPromptNeedsChat;
    const text = opened.text();
    const prompt = try text.prompt(gpa, .{
        .text = prompt_text,
        .system = if (args.raw) null else args.system,
        .prefill = args.prefill,
        .effort = if (args.effort) |e| std.meta.stringToEnum(chat_lib.Effort, @tagName(e)).? else null,
        .mode = if (args.raw) .raw else if (use_chat) .chat else .completion,
    });
    defer gpa.free(prompt);
    if (prompt.len == 0) return error.EmptyPrompt;

    var thinking = augur.Thinking.Options{ .limit = args.max_thinking_tokens };
    if (thinking.limit != null) {
        var open: ?u32 = null;
        var close: ?u32 = null;
        for (vocab.texts, 0..) |name, i| {
            if (std.mem.eql(u8, name, "<think>")) open = @intCast(i);
            if (std.mem.eql(u8, name, "</think>")) close = @intCast(i);
        }
        thinking.marks = .{ .start = open orelse return error.MissingThinkingMarks, .end = close orelse return error.MissingThinkingMarks };
    }
    const budget: ?u32 = if (args.tokens) |n| (if (n == 0) null else n) else null;
    const seq = args.seq orelse window(prompt.len, budget, opened.config.context_length);
    if (seq < prompt.len + 1) return error.SeqTooSmall;

    const model = opened.engine();
    const handle = try model.create(gpa, seq);
    defer model.destroy(gpa, handle);
    const state = augur.engine_glm.Glm.concrete(handle);
    state.setOptions(gemvOptions(args));
    if (args.speculate and args.bind_experts) if (topology) |c| placeRecurrent(state, null, opened.packing.?, c);
    state.reset();

    const costs = if (args.warmup orelse false)
        try warmup(io, gpa, state, loaded, prompt[0], seq, args.speculate)
    else
        null;

    try sayf(io, gpa, "prompt     {d} tokens, window {d}\n\n", .{ prompt.len, seq });
    try say(io, prompt_text);

    if (args.score) {
        try tools.score(io, gpa, state, vocab, prompt, loaded.shape, loaded.weights);
        return;
    }

    if (args.sums) {
        try tools.layerSums(io, gpa, state, prompt, loaded);
        return;
    }

    if (args.trace) {
        try say(io, "\ntokens     ");
        for (prompt) |t| try sayf(io, gpa, "{d} ", .{t});
        try say(io, "\n\n");
        try augur.hybrid.prefill(state, prompt, loaded.shape, loaded.weights);
        try tools.trace(io, gpa, state, loaded);
        try tools.topK(io, gpa, state, vocab, 10);
        return;
    }

    if (args.lookup > 0) {
        return tools.lookupRate(io, gpa, state, vocab, prompt, loaded, args.tokens orelse 64, args.lookup);
    }

    if (args.draft) {
        return tools.draftRate(io, gpa, state, vocab, prompt, loaded, args.tokens orelse 64);
    }

    var phases: augur.profile.Profile = .{};
    if (args.profile) state.exec.profile = &phases;
    defer state.exec.profile = null;

    const entropy: std.Random.IoSource = .{ .io = io };
    const seed = args.seed orelse entropy.interface().int(u64);
    const terminal = File.stdout().isTty(io) catch false;
    var out_buffer: [output.block_size]u8 = undefined;
    var out_file = File.stdout().writerStreaming(io, out_buffer[0..output.bufferLen(args.stream, terminal)]);
    const stdout = &out_file.interface;
    defer stdout.flush() catch {};
    const clock: std.Io.Clock = .awake;
    for (0..args.repeat) |iteration| {
        if (iteration != 0) {
            state.reset();
            try sayf(io, gpa, "prompt     {d} tokens, window {d}\n\n", .{ prompt.len, seq });
            try say(io, prompt_text);
        }
        var drafting = if (args.speculate) try augur.speculate.Speculator.init(gpa, state, loaded.shape, loaded.weights, loaded.mtp orelse return error.NoDraftingHead, seq) else null;
        defer if (drafting) |*spec| spec.deinit();
        if (args.bind_experts) if (topology) |c| {
            if (drafting) |*spec| placeRecurrent(state, &spec.snapshot, opened.packing.?, c);
        };
        const prefill_start = std.Io.Clock.Timestamp.now(io, clock);
        if (drafting) |*spec| {
            var batch = if (chunkOf(args) > 1) try augur.hybrid.Chunk.alloc(gpa, &state.exec, loaded.shape, loaded.weights, chunkOf(args)) else null;
            defer if (batch) |*chunk| chunk.free(gpa);
            try augur.speculate.prefill(&spec.head, state, prompt, loaded.shape, loaded.weights, loaded.mtp.?, if (batch) |*chunk| chunk else null);
        } else {
            try model.prefill(handle, prompt);
        }
        const prefill_ns = elapsed(prefill_start, std.Io.Clock.Timestamp.now(io, clock));
        // Taken here so the decode's own phases are not averaged in with a prefill that carries
        // many positions per pass over the weights.
        const prefill_span = phases.take();
        if (args.profile and args.speculate) compute.route_stats = .{};
        const layers = if (args.layer_times) try gpa.alloc(augur.profile.LayerTiming, loaded.weights.layers.len) else null;
        defer if (layers) |data| gpa.free(data);
        if (layers) |data| {
            @memset(data, .{});
            drafting.?.chunk.layer_timings = data;
            drafting.?.head.draft_head_ns = 0;
        }

        var prng = std.Random.DefaultPrng.init(seed);
        var sampler = try augur.sample.Sampler.init(
            gpa,
            sampling.over(.{}),
            model.logits(handle).len,
            prng.random(),
        );
        defer sampler.deinit(gpa);

        var before: std.os.linux.rusage = undefined;
        const monitor = args.profile and std.os.linux.getrusage(std.os.linux.rusage.SELF, &before) == 0;
        const nice_start = if (monitor) currentNice() else null;
        var thought = try thinking.begin(prompt, null);
        var produced: u32 = 0;
        var decode_ns: u64 = 0;
        var delivery_start = std.Io.Clock.Timestamp.now(io, clock);
        var last_step = delivery_start;
        var longest_ns: u64 = 0;
        var over_budget: usize = 0;
        var stop: Stop = .budget;
        var shown: std.ArrayList(u8) = .empty;
        defer shown.deinit(gpa);
        if (drafting) |*spec| {
            const head = loaded.mtp.?;
            if (args.region_ab) {
                const mode = iteration % 4;
                spec.chunk.fuse_regions = mode == 2;
                worker_pool.steal.store(iteration == 0 or mode != 0, .monotonic);
            }
            defer if (args.region_ab) worker_pool.steal.store(true, .monotonic);
            spec.min_margin = args.draft_margin;
            spec.adaptive = args.adaptive_draft;
            if (spec.adaptive) {
                if (costs) |timing| spec.calibrate(timing);
            }
            const limit = @min(seq - @as(u32, @intCast(prompt.len)), budget orelse seq);
            const audit = if (layers != null) try gpa.alloc(AttemptTiming, limit) else null;
            defer if (audit) |rows| gpa.free(rows);
            const start = std.Io.Clock.Timestamp.now(io, clock);
            delivery_start = start;
            last_step = start;
            if (limit < (budget orelse seq)) stop = .window;
            var previous: AttemptTiming = .{};
            var sample_at = if (layers != null) augur.profile.now() else 0;
            var owed = thought.force(0) orelse sampler.pick(state.logits);
            var sampling_ns = if (layers != null) augur.profile.now() - sample_at else 0;
            while (produced < limit) {
                if (isStop(vocab, owed)) {
                    stop = .{ .token = owed };
                    break;
                }
                try emit(stdout, gpa, vocab, owed);
                thought.observe(owed);
                produced += 1;
                if (args.profile) recordInterval(io, &last_step, &longest_ns, &over_budget);
                if (produced == limit) break;
                // Record after any second sample or early stop. Printing in
                // the loop would perturb both timing and generated text.
                const taken: augur.speculate.Step = if (thought.force(produced)) |mark| blk: {
                    const at = augur.profile.now();
                    try augur.mtp.remember(&spec.head, state.pre_norm, owed, head, loaded.weights.embed);
                    try augur.hybrid.forward(state, owed, loaded.shape, loaded.weights);
                    spec.skipped += 1;
                    spec.single_ns += augur.profile.now() - at;
                    break :blk .{ .tokens = .{ owed, mark }, .count = 1, .accepted = false };
                } else try spec.step(state, owed, loaded.shape, loaded.weights, head, &sampler);
                defer if (audit) |rows| {
                    const current = AttemptTiming.capture(spec, sampling_ns, elapsed(start, std.Io.Clock.Timestamp.now(io, clock)));
                    rows[spec.offered + spec.skipped - 1] = current.delta(previous);
                    previous = current;
                };
                owed = taken.tokens[1];
                if (taken.accepted) {
                    if (isStop(vocab, owed)) {
                        stop = .{ .token = owed };
                        break;
                    }
                    try emit(stdout, gpa, vocab, owed);
                    thought.observe(owed);
                    produced += 1;
                    if (args.profile) recordInterval(io, &last_step, &longest_ns, &over_budget);
                    if (produced == limit) break;
                    if (layers != null) sample_at = augur.profile.now();
                    owed = thought.force(produced) orelse sampler.pick(state.logits);
                    if (layers != null) sampling_ns += augur.profile.now() - sample_at;
                }
            }
            last_step = std.Io.Clock.Timestamp.now(io, clock);
            decode_ns = elapsed(start, last_step);
            try stdout.print("\n\nprefill    {d} tokens in {d:.2} s\n", .{ prompt.len, seconds(prefill_ns) });
            try stdout.flush();
            const steps: f64 = @floatFromInt(@max(spec.offered, 1));
            const attempts: f64 = @floatFromInt(@max(spec.offered + spec.skipped, 1));
            if (spec.skipped > 0) try sayf(io, gpa, "single     {d} unpaired, {d:.1} ms each\n", .{ spec.skipped, seconds(spec.single_ns) * 1000.0 / @as(f64, @floatFromInt(spec.skipped)) });
            try sayf(io, gpa, "drafts     {d} offered, {d} agreed, {d:.1}%\n", .{
                spec.offered,
                spec.accepted,
                100.0 * spec.rate(),
            });
            try sayf(io, gpa, "step ms    draft {d:.1}, verify {d:.1}, heads {d:.1}, restore {d:.1}\n", .{
                seconds(spec.draft_ns) * 1000.0 / attempts,
                seconds(spec.verify_ns) * 1000.0 / steps,
                seconds(spec.head_ns) * 1000.0 / steps,
                seconds(spec.restore_ns) * 1000.0 / steps,
            });
            if (audit) |rows| {
                const count = spec.offered + spec.skipped;
                // A final unpaired emission or stop check belongs to the last attempt.
                if (count > 0) rows[count - 1].wall += decode_ns - previous.wall;
                try say(io, "attempt id draft_ns draft_head_ns verify_ns head_ns sample_ns restore_ns single_ns skipped accepted rate wall_ns\n");
                for (rows[0 .. spec.offered + spec.skipped], 1..) |row, id| {
                    try sayf(io, gpa, "attempt {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} {d:.6} {d}\n", .{
                        id, row.draft, row.draft_head, row.verify, row.head, row.sample, row.restore, row.single, row.skipped, row.accepted, row.rate, row.wall,
                    });
                }
            }
            if (layers) |data| {
                var total: augur.profile.LayerTiming = .{};
                for (data) |*t| {
                    inline for (.{ "pre", "attention", "transition", "ffn", "post", "route", "gate", "down", "recurrent", "project", "finish_split", "select", "post_batch" }) |field| @field(total, field) += @field(t, field);
                    inline for (@typeInfo(@TypeOf(t.regions.total)).@"struct".field_names) |field| @field(total.regions.total, field) += @field(t.regions.total, field);
                    total.reuse.hits += t.reuse.hits;
                    total.reuse.selections += t.reuse.selections;
                    total.reuse.transitions += t.reuse.transitions;
                    total.gpu.submit_ns += t.gpu.submit_ns;
                    total.gpu.sync_ns += t.gpu.sync_ns;
                    total.gpu.download_ns += t.gpu.download_ns;
                }
                if (spec.offered != 0) {
                    const detail = .{ .hc_pre = total.pre, .hc_post = total.transition + total.post, .route = total.route, .transition = total.transition, .pair_project = total.project, .finish_split = total.finish_split, .index_select = total.select, .post_batch = total.post_batch, .pool_setup = total.regions.total.setup, .pool_wake = total.regions.total.wake, .pool_join = total.regions.total.join, .pool_wall = total.regions.total.wall };
                    try say(io, "detail ms ");
                    inline for (@typeInfo(@TypeOf(detail)).@"struct".field_names) |field| try sayf(io, gpa, " " ++ field ++ "={d:.4}", .{seconds(@field(detail, field)) * 1000 / steps});
                    try sayf(io, gpa, " regions={d:.2} worker_starts={d:.2} repeats={d}/{d} transitions={d}\n", .{ @as(f64, @floatFromInt(total.regions.total.calls)) / steps, @as(f64, @floatFromInt(total.regions.total.wakes)) / steps, total.reuse.hits, total.reuse.selections, total.reuse.transitions });
                }
                const gpu = total.gpu.submit_ns + total.gpu.sync_ns;
                const known = spec.draft_ns + spec.single_ns + spec.verify_ns + spec.head_ns + spec.restore_ns + sampling_ns;
                try say(io, "round ms   mean per attempt including skipped drafts. Single includes its sample. Delivery includes output and loop overhead.\n");
                const parts = .{
                    .draft = spec.draft_ns,
                    .single = spec.single_ns,
                    .pre_norm = total.pre,
                    .gpu = gpu,
                    .download = total.gpu.download_ns,
                    .kda_workers = total.recurrent,
                    .attention_other = total.attention -| (gpu + total.gpu.download_ns + total.recurrent),
                    .transition = total.transition,
                    .route = total.route,
                    .gate_up = total.gate,
                    .down = total.down,
                    .ffn_other = total.ffn -| (total.route + total.gate + total.down),
                    .post = total.post,
                    .verify_other = spec.verify_ns -| (total.pre + total.attention + total.transition + total.ffn + total.post),
                    .head = spec.head_ns - spec.sample_ns,
                    .sample = sampling_ns + spec.sample_ns,
                    .restore = spec.restore_ns,
                    .delivery = decode_ns -| known,
                    .total = decode_ns,
                };
                try say(io, "round ms  ");
                inline for (@typeInfo(@TypeOf(parts)).@"struct".field_names) |field| try sayf(io, gpa, " " ++ field ++ "={d:.3}", .{seconds(@field(parts, field)) * 1000 / attempts});
                try say(io, "\n");
            }
        } else {
            while (budget == null or produced < budget.?) : (produced += 1) {
                const next = thought.force(produced) orelse sampler.pick(model.logits(handle));
                thought.observe(next);
                if (text.isStop(next)) {
                    stop = .{ .token = next };
                    break;
                }

                shown.clearRetainingCapacity();
                try text.decodeToken(next, false, &shown, gpa);
                try stdout.writeAll(shown.items);

                if (prompt.len + produced + 1 >= seq) {
                    stop = .window;
                    break;
                }

                const step_start = std.Io.Clock.Timestamp.now(io, clock);
                try model.step(handle, next);
                const step_end = std.Io.Clock.Timestamp.now(io, clock);
                decode_ns += elapsed(step_start, step_end);
                if (args.profile) {
                    const interval = elapsed(last_step, step_end);
                    longest_ns = @max(longest_ns, interval);
                    over_budget += @intFromBool(interval > 50 * std.time.ns_per_ms);
                    last_step = step_end;
                }
            }

            try stdout.print("\n\nprefill    {d} tokens in {d:.2} s\n", .{ prompt.len, seconds(prefill_ns) });
            try stdout.flush();
        }
        const per_token = if (produced == 0) 0 else decode_ns / produced;
        try stdout.print("decode     {d} tokens, {d:.3} s each, {d:.2} t/s\nseed       {d}\nstop       ", .{
            produced,                                                                          seconds(per_token),
            if (decode_ns == 0) 0 else @as(f64, @floatFromInt(produced)) / seconds(decode_ns), seed,
        });
        switch (stop) {
            .budget => try stdout.writeAll("token budget\n"),
            .window => try stdout.writeAll("attention window\n"),
            .token => |id| {
                const piece = try vocab.decode(gpa, &.{@intCast(id)}, true);
                defer gpa.free(piece);
                try stdout.print("{s}, id {d}\n", .{ piece, id });
            },
        }
        try stdout.flush();

        if (args.perf) {
            var buffer: [256]u8 = undefined;
            var w = File.stderr().writerStreaming(io, &buffer);
            const perf: repl.Perf = .{ .prompt_tokens = prompt.len, .prompt_ns = prefill_ns, .generated = produced, .decode_ns = decode_ns };
            try perf.write(&w.interface);
            try w.interface.flush();
        }

        if (args.profile) {
            const wall_ns = elapsed(delivery_start, last_step);
            if (wall_ns != 0) try sayf(io, gpa, "delivery   {d:.2} t/s, {d:.2} ms worst step, {d}/{d} over 50 ms\n", .{
                @as(f64, @floatFromInt(produced)) / seconds(wall_ns), seconds(longest_ns) * 1000, over_budget, produced,
            });
            var after: std.os.linux.rusage = undefined;
            if (monitor and std.os.linux.getrusage(std.os.linux.rusage.SELF, &after) == 0) {
                if (wall_ns != 0) {
                    const cpu_us = cpuMicros(after) - cpuMicros(before);
                    const cores = @as(f64, @floatFromInt(cpu_us)) * 1000 / @as(f64, @floatFromInt(wall_ns));
                    try sayf(io, gpa, "scheduler  {d:.2} CPUs used on average, caller nice {?d} to {?d}\n", .{ cores, nice_start, currentNice() });
                }
                try sayf(io, gpa, "decode     {d} major faults, {d} involuntary context switches, {d} voluntary context switches\n", .{ after.majflt - before.majflt, after.nivcsw - before.nivcsw, after.nvcsw - before.nvcsw });
            }
            try reportPhases(io, gpa, "prefill", prefill_span, prompt.len, "token");
            if (compute.route_stats) |stats| {
                if (stats.pairs != 0) {
                    const pairs: f64 = @floatFromInt(stats.pairs);
                    try sayf(io, gpa, "moe        {d} layer pairs, {d:.3} distinct, {d:.3} shared, {d:.3}x single routed bytes, {d} separate down pairs\n", .{
                        stats.pairs,
                        @as(f64, @floatFromInt(stats.distinct)) / pairs,
                        @as(f64, @floatFromInt(stats.selections - stats.distinct)) / pairs,
                        2.0 * @as(f64, @floatFromInt(stats.paired_bytes)) / @as(f64, @floatFromInt(stats.separate_bytes)),
                        stats.split_down,
                    });
                }
            }
            if (compute.moe_schedule) |*plan| {
                for (&plan.singles, 1..) |*cost, k| {
                    try reportSchedule(io, gpa, cost, k, k);
                    for (&plan.pairs[k - 1], 0..) |*pair, extra| try reportSchedule(io, gpa, pair, 2 * k, k + extra);
                }
            }
            try reportPhases(io, gpa, "decode", phases.take(), produced, "step");
            if (layers) |data| {
                try say(io, "paired verification, mean host microseconds per layer pair. GPU submit includes inline upload and completion. Shared overlaps routed work.\n");
                try say(io, "layer kind pairs launches/pair attention submit sync download rule post-attn route gate/up down shared pre+norm ffn post\n");
                for (data, loaded.weights.layers, 0..) |t, layer, index| {
                    if (t.pairs == 0) continue;
                    const pairs: f64 = @floatFromInt(t.pairs);
                    try sayf(io, gpa, "layer {d} {s} {d} {d:.2}", .{ index, @tagName(layer.attn), t.pairs, @as(f64, @floatFromInt(t.gpu.launches)) / pairs });
                    for ([_]u64{ t.attention, t.gpu.submit_ns, t.gpu.sync_ns, t.gpu.download_ns, t.recurrent, t.transition, t.route, t.gate, t.down, t.shared, t.pre, t.ffn, t.post }) |ns| {
                        try sayf(io, gpa, " {d:.2}", .{@as(f64, @floatFromInt(ns)) / (1000 * pairs)});
                    }
                    try say(io, "\n");
                }
                try say(io, "region layer ordinal calls worker_starts setup_us wake_us join_us wall_us\n");
                try say(io, "detail layer regions/pair project_us finish_split_us select_us post_batch_us repeats selections transitions\n");
                for (data, 0..) |*t, i| {
                    if (t.pairs == 0) continue;
                    const pairs: f64 = @floatFromInt(t.pairs);
                    try sayf(io, gpa, "detail {d} {d:.2}", .{ i, @as(f64, @floatFromInt(t.regions.total.calls)) / pairs });
                    for ([_]u64{ t.project, t.finish_split, t.select, t.post_batch }) |ns| try sayf(io, gpa, " {d:.3}", .{@as(f64, @floatFromInt(ns)) / (1000 * pairs)});
                    try sayf(io, gpa, " {d} {d} {d}\n", .{ t.reuse.hits, t.reuse.selections, t.reuse.transitions });
                    for (&t.regions.regions, 0..) |*r, j| {
                        if (r.calls == 0) break;
                        try sayf(io, gpa, "region {d} {d} {d} {d}", .{ i, j, r.calls, r.wakes });
                        for ([_]u64{ r.setup, r.wake, r.join, r.wall }, 0..) |ns, k| {
                            const n: f64 = @floatFromInt(if (k == 1) @max(r.wakes, 1) else r.calls);
                            try sayf(io, gpa, " {d:.3}", .{@as(f64, @floatFromInt(ns)) / (1000 * n)});
                        }
                        try say(io, "\n");
                    }
                }
                try say(io, "quant layer kind gate up down paired_experts verified_pairs\n");
                for (data, loaded.weights.layers, 0..) |*t, layer, i| {
                    const quants = switch (layer.mlp) {
                        .dense => |d| .{ d.weights.gate.quant, d.weights.up.quant, d.weights.down.quant },
                        .sparse => |m| .{ m.weights.gate_exps.quant, m.weights.up_exps.quant, m.weights.down_exps.quant },
                    };
                    try sayf(io, gpa, "quant {d} {s} {s} {s} {s} {d} {d}\n", .{ i, @tagName(layer.mlp), @tagName(quants[0]), @tagName(quants[1]), @tagName(quants[2]), t.paired_experts, t.pairs });
                }
                try say(io, "projection layer slot format rows cols calls packed-MB mean-us effective-GB/s (host submit through completion, excludes download)\n");
                for (data, 0..) |*t, index| {
                    for (&t.gpu.projections, 0..) |*p, slot| {
                        if (p.calls == 0 or p.elapsed_ns == 0) continue;
                        const bytes: f64 = @floatFromInt(p.bytes);
                        const calls: f64 = @floatFromInt(p.calls);
                        const ns: f64 = @floatFromInt(p.elapsed_ns);
                        try sayf(io, gpa, "projection {d} {d} {s} {d} {d} {d} {d:.3} {d:.2} {d:.2}\n", .{ index, slot, @tagName(p.format), p.rows, p.cols, p.calls, bytes / calls / 1e6, ns / calls / 1000, bytes / ns });
                    }
                }
            }
        }
    }
}

const AttemptTiming = struct {
    draft: u64 = 0,
    draft_head: u64 = 0,
    verify: u64 = 0,
    head: u64 = 0,
    sample: u64 = 0,
    restore: u64 = 0,
    single: u64 = 0,
    skipped: usize = 0,
    accepted: usize = 0,
    rate: f64 = 0,
    wall: u64 = 0,

    fn capture(spec: *const augur.speculate.Speculator, outer_sample: u64, wall: u64) AttemptTiming {
        return .{
            .draft = spec.draft_ns,
            .draft_head = spec.head.draft_head_ns.?,
            .verify = spec.verify_ns,
            .head = spec.head_ns - spec.sample_ns,
            .sample = outer_sample + spec.sample_ns + spec.single_sample_ns,
            .restore = spec.restore_ns,
            .single = spec.single_ns - spec.single_sample_ns,
            .skipped = spec.skipped,
            .accepted = spec.accepted,
            .rate = spec.rate(),
            .wall = wall,
        };
    }

    fn delta(self: AttemptTiming, prior: AttemptTiming) AttemptTiming {
        var result = self;
        inline for (@typeInfo(AttemptTiming).@"struct".field_names) |field| {
            if (comptime !std.mem.eql(u8, field, "rate")) @field(result, field) -= @field(prior, field);
        }
        return result;
    }
};

fn reportSchedule(io: std.Io, gpa: std.mem.Allocator, cost: *const augur.compute.MoeSchedule.Cost, load: usize, distinct: usize) !void {
    if (cost.samples[0] == 0) return;
    try sayf(io, gpa, "moe        {d} routes, {d} distinct, overlap gate/up {d:.0} us ({d}), down {d:.0} us ({d}), prefer {s}\n", .{
        load, distinct, cost.ns[0] / 1000, cost.samples[0], cost.ns[1] / 1000, cost.samples[1], if (cost.down) "down" else "gate/up",
    });
}

/// Prints where the time went. The share is of the phases themselves, so a total well under
/// the wall clock says the time is going somewhere none of them covers.
/// Prints where the time went in one stretch of work.
///
/// `each` is what the per unit column divides by: positions for a prefill, steps for a
/// decode. The share is of the phases themselves, so a total well under the wall clock says
/// the time is going somewhere no phase covers.
fn reportPhases(
    io: std.Io,
    gpa: std.mem.Allocator,
    name: []const u8,
    span: augur.profile.Span,
    each: usize,
    unit: []const u8,
) !void {
    const whole = span.sum();
    if (whole == 0) return;

    try sayf(io, gpa, "\n{s} phase      total s     share   per {s} ms\n", .{ name, unit });
    inline for (@typeInfo(augur.profile.Phase).@"enum".field_values) |field_value| {
        const phase: augur.profile.Phase = @fromBackingInt(@intCast(field_value));
        const took = span.total(phase);
        try sayf(io, gpa, "{s:<12} {d:>8.2} {d:>9.1}% {d:>12.3}\n", .{
            phase.label(),
            seconds(took),
            100.0 * @as(f64, @floatFromInt(took)) / @as(f64, @floatFromInt(whole)),
            seconds(took) * 1000.0 / @as(f64, @floatFromInt(@max(each, 1))),
        });
    }
    try sayf(io, gpa, "{s:<12} {d:>8.2}\n", .{ "measured", seconds(whole) });
}

/// How many positions to reserve when the caller does not say.
///
/// With a token budget the window only has to hold the prompt and that many more. Without one
/// the model runs until it stops itself, so the window becomes the real limit and gets a
/// generous default instead of the declared context length, which is a million positions here
/// and costs about 50 KiB each.
fn window(prompt_len: usize, budget: ?u32, context_length: u64) u32 {
    const want: u64 = if (budget) |n| prompt_len + n + 1 else @max(prompt_len + 1, default_window);
    const limit = if (context_length == 0) want else @min(want, context_length);
    return @intCast(@min(limit, std.math.maxInt(u32)));
}

const default_window: u64 = 8192;

/// Why decoding ended. Worth reporting: a turn that ends on its own and a turn cut off by the
/// budget look the same in the text.
const Stop = union(enum) {
    budget,
    window,
    token: u32,
};

fn currentNice() ?i32 {
    // Linux returns 20 minus the nice value from the raw syscall.
    const linux = std.os.linux;
    const raw = linux.syscall2(.getpriority, 0, 0);
    if (raw < 1 or raw > 40) return null;
    return 20 - @as(i32, @intCast(raw));
}

fn cpuMicros(stats: std.os.linux.rusage) i64 {
    return (@as(i64, stats.utime.sec) + stats.stime.sec) * 1_000_000 + stats.utime.usec + stats.stime.usec;
}

fn gemvOptions(args: Args) augur.gemv.Options {
    return .{ .host_batch = !args.no_host_batch, .q6_integer = args.q6_integer };
}

/// Use private sampler and draft state. Keep the device cache and measured
/// costs, but discard all positions before processing the real prompt.
fn warmup(io: std.Io, gpa: std.mem.Allocator, state: *augur.hybrid.State, loaded: augur.loader.Model, first: u32, seq: u32, speculate: bool) !?augur.speculate.Calibration {
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    defer state.reset();
    try augur.hybrid.forward(state, first, loaded.shape, loaded.weights);
    if (!speculate or seq < 4) {
        try augur.hybrid.forward(state, augur.sample.argmax(state.logits), loaded.shape, loaded.weights);
        try sayf(io, gpa, "warmup     two positions in {d:.2} s\n", .{seconds(elapsed(start, std.Io.Clock.Timestamp.now(io, .awake)))});
        return null;
    }

    const head = loaded.mtp orelse return error.NoDraftingHead;
    var rng = std.Random.DefaultPrng.init(0);
    var sampler = try augur.sample.Sampler.init(gpa, .{ .temperature = 0 }, state.logits.len, rng.random());
    defer sampler.deinit(gpa);
    // Replay the same position through both paths in alternating order.
    // Drop cold launches and take independent medians to reject stalls.
    var trials: [3][3]u64 = undefined;
    for (0..4) |round| {
        var draft: u64 = 0;
        for (0..2) |i| {
            if (round != 0 or i != 0) {
                state.reset();
                try augur.hybrid.forward(state, first, loaded.shape, loaded.weights);
            }
            const path = i ^ (round % 2);
            var spec = try augur.speculate.Speculator.init(gpa, state, loaded.shape, loaded.weights, head, 4);
            defer spec.deinit();
            spec.min_margin = if (path == 0) std.math.inf(f32) else 0;
            _ = try spec.step(state, augur.sample.argmax(state.logits), loaded.shape, loaded.weights, head, &sampler);
            draft += spec.draft_ns;
            if (round > 0) trials[path][round - 1] = if (path == 0) spec.single_ns else spec.verify_ns + spec.head_ns + spec.restore_ns;
        }
        if (round > 0) trials[2][round - 1] = draft / 2;
    }
    for (&trials) |*samples| std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    const costs = augur.speculate.Calibration{ .single_ns = trials[0][1], .pair_ns = trials[1][1], .draft_ns = trials[2][1] };
    try sayf(io, gpa, "warmup     {d:.2} s, single {d:.1} ms, pair {d:.1} ms, draft {d:.1} ms\n", .{
        seconds(elapsed(start, std.Io.Clock.Timestamp.now(io, .awake))), seconds(costs.single_ns) * 1000, seconds(costs.pair_ns) * 1000, seconds(costs.draft_ns) * 1000,
    });
    return costs;
}

/// Track individual emission gaps, including the delay while verifying a pair.
fn recordInterval(io: std.Io, last: *std.Io.Clock.Timestamp, longest: *u64, over: *usize) void {
    const end = std.Io.Clock.Timestamp.now(io, .awake);
    const interval = elapsed(last.*, end);
    longest.* = @max(longest.*, interval);
    over.* += @intFromBool(interval > 50 * std.time.ns_per_ms);
    last.* = end;
}

fn emit(out: *std.Io.Writer, gpa: std.mem.Allocator, vocab: *const tokenizer.Vocab, token: u32) !void {
    const piece = try vocab.decode(gpa, &.{@intCast(token)}, false);
    defer gpa.free(piece);
    try out.writeAll(piece);
}

/// Each recurrent head is owned by one worker at dispatch. Apply the same
/// page policy to both buffers before first use since rejection swaps them.
/// Never change the policy of a page shared with another allocation.
fn placeRecurrent(state: *const augur.hybrid.State, snapshot: ?*const augur.hybrid.Snapshot, nodes: weights_mod.numa.Nodes, cluster: *const augur.pool.Cluster) void {
    if (cluster.groups.len < 2 or cluster.workers.len == 0) return;
    const page = std.heap.pageSize();
    for (state.layers, 0..) |layer, i| {
        if (layer.attn != .kda) continue;
        const delta = layer.attn.kda.delta;
        const heads: usize = delta.n_heads;
        if (heads < cluster.workers.len) continue;
        const matrix = if (snapshot) |s| s.delta[i] else delta.s;
        const bytes = std.mem.sliceAsBytes(matrix);
        const stride = bytes.len / heads;
        if (@intFromPtr(bytes.ptr) % page != 0 or stride % page != 0) continue;
        for (cluster.groups) |group| {
            if (group.count == 0) continue;
            const first = heads * group.first / cluster.workers.len;
            const end = heads * (group.first + group.count) / cluster.workers.len;
            if (!nodes.placeRows(@alignCast(bytes[first * stride .. end * stride]), group.node)) return;
        }
    }
}
