//! Diagnostics for an opened GLM model: per layer traces, scoring, draft rates and the speed of
//! the kernels and the memory.

const std = @import("std");
const augur = @import("augur");
const weights_mod = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const console = @import("console.zig");

const Store = weights_mod.Store;

const say = console.say;
const sayf = console.sayf;
const elapsed = console.elapsed;
const seconds = console.seconds;
const isStop = augur.engine_glm.isStop;

/// What a second token in the same pass costs, as a fraction of the first. A 288 expert
/// mixture drags 8 more experts per extra token, which is why this is not near zero.
const mixture_cost = 0.46;

/// After a draft is refused, how many steps to wait before looking again.
const probe_every = 4;

fn rms(v: []const f32) f32 {
    if (v.len == 0) return 0.0;
    var acc: f64 = 0.0;
    for (v) |x| acc += @as(f64, x) * @as(f64, x);
    return @floatCast(@sqrt(acc / @as(f64, @floatFromInt(v.len))));
}

fn peak(v: []const f32) f32 {
    var m: f32 = 0.0;
    for (v) |x| m = @max(m, @abs(x));
    return m;
}

/// Dumps the scale of each layer's hyper-connection input after a single forward. A layer
/// where the numbers explode or collapse is where to look first.
pub fn trace(io: std.Io, gpa: std.mem.Allocator, state: *augur.hybrid.State, loaded: augur.loader.Model) !void {
    try say(io, "layer  kind    hc_input rms      peak   st/meanarg  cache\n");
    for (loaded.weights.layers, 0..) |layer, i| {
        const li = state.layers[i].mhc.layer_input_debug;
        var finite = true;
        for (li) |x| {
            if (!std.math.isFinite(x)) finite = false;
        }
        var state_rms: f32 = 0.0;
        var cache_len: usize = 0;
        switch (state.layers[i].attn) {
            .kda => |s| state_rms = rms(s.delta.s),
            .mla => |s| {
                // The sharpest attention row: at 1/len it is uniform and carries nothing.
                // Where the heads look on average: if every head lands on position 0 they are
                // all just hitting the attention sink and carrying nothing.
                var centre: f32 = 0.0;
                var heads_seen: f32 = 0.0;
                for (0..s.mla.probs_debug.len / s.mla.capacity) |h| {
                    const row = s.mla.probs_debug[h * s.mla.capacity ..][0..s.mla.len];
                    var arg: usize = 0;
                    for (row, 0..) |p, j| {
                        if (p > row[arg]) arg = j;
                    }
                    centre += @floatFromInt(arg);
                    heads_seen += 1.0;
                }
                state_rms = centre / heads_seen;
                cache_len = s.mla.len;
            },
        }
        try sayf(io, gpa, "{d:>5}  {s:<6}  {d:>12.5}  {d:>8.3}  {d:>9.4}  {d:>5}{s}\n", .{
            i,
            switch (layer.attn) {
                .kda => "kda",
                .mla => "mla",
            },
            rms(li),
            peak(li),
            state_rms,
            cache_len,
            if (finite) "" else "  NONFINITE",
        });
    }

    try sayf(io, gpa, "\nfinal hidden rms {d:.5} peak {d:.3}\n", .{ rms(state.x), peak(state.x) });
    try sayf(io, gpa, "logits       rms {d:.5} peak {d:.3}\n", .{ rms(state.logits), peak(state.logits) });

    var best: usize = 0;
    for (state.logits, 0..) |v, j| {
        if (v > state.logits[best]) best = j;
    }
    try sayf(io, gpa, "argmax       {d} at {d:.4}\n", .{ best, state.logits[best] });
}

/// Sums each layer's intermediates over every prompt position.
///
/// ggml prints one sum per graph node, so the same quantity from another implementation lines
/// up against these. Where a run of matching layers is followed by a jump, that layer and that
/// column hold the fault. The columns are the layer's input to its feed forward branch, then
/// for a KDA layer the short convolution, the recurrent scan and the gated output.
pub fn layerSums(
    io: std.Io,
    gpa: std.mem.Allocator,
    state: *augur.hybrid.State,
    prompt: []const tokenizer.TokenId,
    loaded: augur.loader.Model,
) !void {
    const Row = struct { input: f64 = 0, conv: f64 = 0, scan: f64 = 0, gated: f64 = 0 };
    const rows = try gpa.alloc(Row, loaded.weights.layers.len);
    defer gpa.free(rows);
    @memset(rows, .{});

    for (prompt) |token| {
        try augur.hybrid.advance(state, token, loaded.shape, loaded.weights);
        for (rows, state.layers) |*row, layer_state| {
            row.input += sumOf(layer_state.mhc.layer_input_debug);
            switch (layer_state.attn) {
                .kda => |s| {
                    row.conv += sumOf(s.conv_out_debug);
                    row.scan += sumOf(s.core_debug);
                    row.gated += sumOf(s.o_debug);
                },
                .mla => {},
            }
        }
    }

    try sayf(io, gpa, "\n{d} tokens\n\nlayer  kind         ffn input           conv           scan          gated\n", .{prompt.len});
    for (rows, loaded.weights.layers, 0..) |row, layer, i| {
        try sayf(io, gpa, "{d:>5}  {s:<4}  {d:>15.4} {d:>14.4} {d:>14.4} {d:>14.4}\n", .{
            i,
            switch (layer.attn) {
                .kda => "kda",
                .mla => "mla",
            },
            row.input,
            row.conv,
            row.scan,
            row.gated,
        });
    }
}

fn sumOf(values: []const f32) f64 {
    var out: f64 = 0;
    for (values) |v| out += v;
    return out;
}

/// Prints the highest scoring tokens with their text. If the intended answer is near the
/// top but not first, the wiring is close; if the list is unrelated, something is badly off.
pub fn topK(
    io: std.Io,
    gpa: std.mem.Allocator,
    state: *augur.hybrid.State,
    vocab: *const tokenizer.Vocab,
    k: usize,
) !void {
    const Scored = struct { id: u32, score: f32 };
    const scored = try gpa.alloc(Scored, state.logits.len);
    defer gpa.free(scored);
    for (state.logits, 0..) |v, i| scored[i] = .{ .id = @intCast(i), .score = v };

    std.mem.sort(Scored, scored, {}, struct {
        fn gt(_: void, a: Scored, b: Scored) bool {
            return a.score > b.score;
        }
    }.gt);

    try say(io, "\ntop candidates\n");
    for (scored[0..@min(k, scored.len)]) |s| {
        const text = try vocab.decode(gpa, &.{@intCast(s.id)}, false);
        defer gpa.free(text);
        try sayf(io, gpa, "  {d:>8.4}  {d:>7}  <{s}>\n", .{ s.score, s.id, text });
    }
}

/// Scores the prompt against itself: at each position the model predicts the next token, so
/// the log probability it assigns to the token that actually follows measures how well it
/// works. Coherent English should sit around 2 to 4 nats. Per position output shows whether
/// quality decays along the sequence, which would point at the recurrent state.
pub fn score(
    io: std.Io,
    gpa: std.mem.Allocator,
    state: *augur.hybrid.State,
    vocab: *const tokenizer.Vocab,
    prompt: []const tokenizer.TokenId,
    shape: augur.hybrid.Shape,
    weights: augur.hybrid.Weights,
) !void {
    try say(io, "\n pos      nll   rank  next token\n");

    var total: f64 = 0.0;
    var counted: usize = 0;

    for (prompt[0 .. prompt.len - 1], 0..) |token, i| {
        try augur.hybrid.forward(state, token, shape, weights);

        const want: usize = @intCast(prompt[i + 1]);

        var max: f32 = -std.math.inf(f32);
        for (state.logits) |v| max = @max(max, v);
        var sum: f64 = 0.0;
        for (state.logits) |v| sum += @exp(@as(f64, v - max));
        const nll = @log(sum) - @as(f64, state.logits[want] - max);

        var rank: usize = 1;
        for (state.logits) |v| {
            if (v > state.logits[want]) rank += 1;
        }

        const text = try vocab.decode(gpa, &.{@intCast(want)}, false);
        defer gpa.free(text);
        try sayf(io, gpa, "{d:>4}  {d:>7.3}  {d:>5}  <{s}>\n", .{ i, nll, rank, text });

        total += nll;
        counted += 1;
    }

    const mean = total / @as(f64, @floatFromInt(counted));
    try sayf(io, gpa, "\nmean nll {d:.4}  perplexity {d:.2}\n", .{ mean, @exp(mean) });
}

const BenchCtx = struct {
    tensors: []const weights_mod.Tensor,
    sink: std.atomic.Value(usize),

    fn range(ctx: *anyopaque, first: usize, last: usize, slot: usize) void {
        _ = slot;
        const self: *BenchCtx = @ptrCast(@alignCast(ctx));
        var sum: usize = 0;
        for (first..last) |i| {
            const bytes = self.tensors[i].data;
            const words = std.mem.bytesAsSlice(u64, bytes[0 .. bytes.len / 8 * 8]);
            for (words) |wv| sum +%= wv;
        }
        _ = self.sink.fetchAdd(sum, .monotonic);
    }
};

/// Streams every tensor once and reports the rate. This is the ceiling the matrix kernels
/// can possibly reach, so it separates "the arithmetic is slow" from "the memory is slow".
/// Single thread gemv throughput by quant type, beside each type's share of a token.
///
/// A token's cost is its multiply accumulates over the rate of the kernel that does them, so
/// the type worth working on is the one with the largest product of share and slowness. Share
/// by BYTES is what sent me after the wrong one once, see the active set note: an expert
/// tensor is only touched 8 times in 288.
pub fn kernels(
    io: std.Io,
    gpa: std.mem.Allocator,
    compute: *augur.compute.Compute,
    store: *Store,
    p: *augur.pool.Pool,
    ways: usize,
) !void {
    const Row = struct {
        /// The biggest two dimensional slab of this type, for timing.
        rows: usize = 0,
        cols: usize = 0,
        bytes: usize = 0,
        /// Multiply accumulates a token spends on this type, experts counted as used.
        active: f64 = 0,
        /// On one core, and across the pool at the same shape. The ratio is the whole
        /// question for a kernel that is already fast enough on one.
        rate: f64 = 0,
        pooled: f64 = 0,
        /// Pooled, but walking a different slab every pass so the bytes are never already in
        /// cache. This is the rate a real token sees; the one above is what the kernel can
        /// do once the bytes have arrived.
        cold: f64 = 0,
        slabs: usize = 1,
    };
    var seen: std.AutoHashMapUnmanaged(weights_mod.quant.QuantType, Row) = .empty;
    defer seen.deinit(gpa);

    for (0..store.tensorCount()) |i| {
        const tensor = try store.tensorAt(i);
        if (tensor.dims.len == 0 or tensor.dims.len > 3) continue;

        // A three dimensional tensor is one slab per expert. Only the last two dimensions
        // are the matrix; the first counts how many of them there are.
        const slabs: usize = if (tensor.dims.len == 3) @intCast(tensor.dims[0]) else 1;
        const d = tensor.dims[tensor.dims.len - 2 ..];
        if (d.len != 2) continue;
        const rows = std.math.cast(usize, d[0]) orelse continue;
        const cols = std.math.cast(usize, d[1]) orelse continue;
        if (rows == 0 or cols == 0 or slabs == 0) continue;

        const name = tensor.name;
        const routed = std.mem.indexOf(u8, name, "exps") != null and
            std.mem.indexOf(u8, name, "shexp") == null;
        const used: f64 = if (routed) 8.0 / 288.0 else 1.0;

        const row = try seen.getOrPut(gpa, tensor.quant);
        if (!row.found_existing) row.value_ptr.* = .{};
        const macs = @as(f64, @floatFromInt(rows * cols));
        row.value_ptr.active += macs * @as(f64, @floatFromInt(slabs)) * used;

        if (rows * cols > row.value_ptr.rows * row.value_ptr.cols) {
            row.value_ptr.rows = rows;
            row.value_ptr.cols = cols;
            row.value_ptr.bytes = tensor.data.len / slabs;
            row.value_ptr.slabs = slabs;
        }
    }

    // Timed on the first slab of the chosen tensor, found again by shape so the slab's own
    // bytes are what the kernel reads.
    const serial: augur.Context = .{ .compute = compute };
    const pooled: augur.Context = .{ .compute = compute, .pool = p, .ways = ways };
    var it = seen.iterator();
    while (it.next()) |entry| {
        const row = entry.value_ptr;
        if (row.rows == 0) continue;

        const x = try gpa.alloc(f32, row.cols);
        defer gpa.free(x);
        for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 17)) * 0.01 - 0.08;

        const out = try gpa.alloc(f32, row.rows);
        defer gpa.free(out);
        // A one way scratch silently drops the call to a single thread.
        const scratch = try gpa.alloc(f32, augur.gemv.scratchLen(&pooled, row.cols));
        defer gpa.free(scratch);

        var whole: weights_mod.Tensor = undefined;
        const slab: weights_mod.Tensor = blk: {
            for (0..store.tensorCount()) |i| {
                const tensor = try store.tensorAt(i);
                if (tensor.quant != entry.key_ptr.*) continue;
                const d = tensor.dims[tensor.dims.len -| 2..];
                if (d.len != 2 or d[0] != row.rows or d[1] != row.cols) continue;
                whole = tensor;
                break :blk .{
                    .name = tensor.name,
                    .dims = d,
                    .quant = tensor.quant,
                    .data = tensor.data[0..row.bytes],
                };
            }
            continue;
        };

        const macs = @as(f64, @floatFromInt(row.rows * row.cols));
        const rounds: usize = @max(1, @as(usize, @intFromFloat(2.0e8 / macs)));

        for ([_]bool{ false, true }) |shared| {
            const exec = if (shared) &pooled else &serial;

            // A warm pass first, so the page faults are not in the timing.
            try augur.gemv.gemvTensor(exec, out, slab, x, scratch);

            const began = std.Io.Clock.Timestamp.now(io, .awake);
            for (0..rounds) |_| try augur.gemv.gemvTensor(exec, out, slab, x, scratch);
            const took = seconds(elapsed(began, std.Io.Clock.Timestamp.now(io, .awake)));

            std.mem.doNotOptimizeAway(out[0]);
            const rate = macs * @as(f64, @floatFromInt(rounds)) / took / 1.0e9;
            if (shared) row.pooled = rate else row.rate = rate;
        }

        // The same shape again, but a different slab each pass. An expert tensor carries
        // hundreds of them, so the bytes are cold every time, which is what a token meets.
        if (row.slabs > 1) {
            const walk = @min(row.slabs, 64);
            var at: usize = 0;
            for (0..walk) |i| {
                var probe = slab;
                probe.data = whole.data[i * row.bytes ..][0..row.bytes];
                try augur.gemv.gemvTensor(&pooled, out, probe, x, scratch);
                at += 1;
            }
            std.mem.doNotOptimizeAway(out[0]);

            const began = std.Io.Clock.Timestamp.now(io, .awake);
            for (0..walk) |i| {
                var probe = slab;
                probe.data = whole.data[i * row.bytes ..][0..row.bytes];
                try augur.gemv.gemvTensor(&pooled, out, probe, x, scratch);
            }
            const took = seconds(elapsed(began, std.Io.Clock.Timestamp.now(io, .awake)));
            std.mem.doNotOptimizeAway(out[0]);
            row.cold = macs * @as(f64, @floatFromInt(walk)) / took / 1.0e9;
        } else {
            row.cold = row.pooled;
        }
    }

    var macs_total: f64 = 0;
    var time_total: f64 = 0;
    var totals = seen.iterator();
    while (totals.next()) |entry| {
        const row = entry.value_ptr;
        if (row.cold <= 0) continue;
        macs_total += row.active;
        time_total += row.active / (@max(row.cold, 0.0001) * 1.0e9);
    }

    // The time share is ONE CORE. It is not the share of a real decode, because the phases
    // do not all scale alike: the head is one wide gemv and parallelises, the mixer does not.
    try sayf(io, gpa, "\ntype        rows  cols    MB  one core  {d} warm  {d} cold   cold GB/s   GMAC a token\n", .{ ways, ways });
    var out_it = seen.iterator();
    while (out_it.next()) |entry| {
        const row = entry.value_ptr;
        if (row.rate <= 0) continue;
        // Bytes a second at the pooled rate. For a tensor too big to sit in cache this is
        // the memory the machine can actually deliver, which is the number that decides
        // whether fewer bits would buy anything.
        const per_mac = @as(f64, @floatFromInt(row.bytes)) /
            @as(f64, @floatFromInt(row.rows * row.cols));
        try sayf(io, gpa, "{s:<10} {d:>5} {d:>5} {d:>5.0} {d:>9.2} {d:>8.1} {d:>8.1} {d:>11.1} {d:>14.2}\n", .{
            @tagName(entry.key_ptr.*),
            row.rows,
            row.cols,
            @as(f64, @floatFromInt(row.bytes)) / 1.0e6,
            row.rate,
            row.pooled,
            row.cold,
            row.cold * per_mac,
            row.active / 1.0e9,
        });
    }
    try sayf(io, gpa, "\ntotal      {d:.2} GMAC a token, {d:.0} ms at the cold pooled rates\n", .{
        macs_total / 1.0e9,
        time_total * 1000.0,
    });
}

pub fn bench(io: std.Io, gpa: std.mem.Allocator, store: *Store, p: *augur.pool.Pool, ways: usize) !void {
    const tensors = try gpa.alloc(weights_mod.Tensor, store.tensorCount());
    defer gpa.free(tensors);

    var total: usize = 0;
    for (tensors, 0..) |*t, i| {
        t.* = try store.tensorAt(i);
        total += t.data.len;
    }

    var ctx = BenchCtx{ .tensors = tensors, .sink = .init(0) };
    const start = std.Io.Clock.Timestamp.now(io, .awake);
    p.run(tensors.len, ways, &ctx, BenchCtx.range);
    const took = seconds(elapsed(start, std.Io.Clock.Timestamp.now(io, .awake)));

    std.mem.doNotOptimizeAway(ctx.sink.load(.monotonic));
    try sayf(io, gpa, "bench      {d:.1} GiB in {d:.2} s, {d:.1} GB/s across {d} ways\n", .{
        @as(f64, @floatFromInt(total)) / (1024.0 * 1024.0 * 1024.0),
        took,
        @as(f64, @floatFromInt(total)) / took / 1.0e9,
        ways,
    });
}

/// Measures how often the drafting head agrees with the main stack.
///
/// This is the whole case for speculative decoding and also the only check on whether the
/// head is wired correctly. The head is trained to predict the token after next, so a correct
/// wiring agrees most of the time and a wrong one agrees almost never. There is no outside
/// implementation to compare against: llama.cpp loads this checkpoint and ignores the block.
/// What a prompt lookup draft would win, before any of the verifying is built.
///
/// Generates greedily, then replays the lookup at every position of what came out. Greedy
/// output does not depend on the drafts, so scoring afterwards is the same as scoring as it
/// goes and is far easier to read. A draft is worth the pass it costs only as far as its
/// first mistake, so agreement is counted from the front and nothing after one counts.
pub fn lookupRate(
    io: std.Io,
    gpa: std.mem.Allocator,
    state: *augur.hybrid.State,
    vocab: *const tokenizer.Vocab,
    prompt: []const tokenizer.TokenId,
    loaded: augur.loader.Model,
    budget: u32,
    width: u32,
) !void {
    var all: std.ArrayList(u32) = .empty;
    defer all.deinit(gpa);
    try all.ensureTotalCapacity(gpa, prompt.len + budget);
    for (prompt) |id| all.appendAssumeCapacity(@intCast(id));

    try augur.hybrid.prefill(state, prompt, loaded.shape, loaded.weights);

    try say(io, "\n");
    while (all.items.len < prompt.len + budget) {
        const next: u32 = @intCast(augur.sample.argmax(state.logits));
        if (isStop(vocab, next)) break;

        const piece = try vocab.decode(gpa, &.{@intCast(next)}, false);
        defer gpa.free(piece);
        try say(io, piece);

        all.appendAssumeCapacity(next);
        try augur.hybrid.forward(state, next, loaded.shape, loaded.weights);
    }

    const guesses = try gpa.alloc(u32, width);
    defer gpa.free(guesses);
    // One bucket per possible agreement, so the shape of the win shows rather than a mean a
    // few long runs could invent.
    const buckets = try gpa.alloc(usize, width + 1);
    defer gpa.free(buckets);
    @memset(buckets, 0);

    var steps: usize = 0;
    var offered: usize = 0;
    var tokens: usize = 0;
    var gated_passes: f64 = 0;
    var always_passes: f64 = 0;
    var real_passes: f64 = 0;
    // The gate a running engine could actually have: trust the draft while the last one was
    // taken whole, and after a miss look again only now and then, so a verbatim stretch
    // starting up again is still found.
    var trusting = true;
    var since: usize = 0;
    var search_ns: u64 = 0;
    const clock: std.Io.Clock = .awake;

    var at = prompt.len;
    while (at < all.items.len) : (at += 1) {
        steps += 1;
        const began = std.Io.Clock.Timestamp.now(io, clock);
        const drafted = augur.lookup.draft(all.items[0..at], augur.lookup.default_order, guesses);
        search_ns += elapsed(began, std.Io.Clock.Timestamp.now(io, clock));

        const agreed = augur.lookup.agreement(drafted, all.items[at..]);
        buckets[agreed] += 1;
        if (drafted.len > 0) offered += 1;
        tokens += agreed;

        // A pass carrying w tokens costs about 1 + mixture_cost * (w - 1), see the
        // speculation measurement. Drafting d tokens carries 1 + d and advances 1 + agreed.
        const cost = 1.0 + mixture_cost * @as(f64, @floatFromInt(drafted.len));
        const reach: f64 = @floatFromInt(1 + agreed);
        always_passes += cost / reach;
        // Taking the draft is a choice, so a step only pays for one where it helps. This is
        // the ceiling and no gate reaches it: it needs the agreement before deciding.
        gated_passes += @min(1.0, cost / reach);

        const probe = !trusting and since >= probe_every;
        if (drafted.len == 0 or !(trusting or probe)) {
            real_passes += 1.0;
            since += 1;
        } else {
            real_passes += cost / reach;
            trusting = agreed == drafted.len;
            since = 0;
        }
    }

    const total: f64 = @floatFromInt(@max(steps, 1));
    try sayf(io, gpa, "\n\nlookup     order {d}, {d} tokens drafted at a time\n", .{
        augur.lookup.default_order,
        width,
    });
    try sayf(io, gpa, "steps      {d}, {d} offered a draft ({d:.0}%), {d} tokens agreed\n", .{
        steps,
        offered,
        100.0 * @as(f64, @floatFromInt(offered)) / total,
        tokens,
    });
    for (buckets, 0..) |count, agreed| {
        if (count == 0) continue;
        try sayf(io, gpa, "  {d} agreed  {d} steps ({d:.0}%)\n", .{
            agreed,
            count,
            100.0 * @as(f64, @floatFromInt(count)) / total,
        });
    }
    try sayf(io, gpa, "speedup    {d:.2}x every draft, {d:.2}x with a real gate, {d:.2}x at the ceiling\n", .{
        total / @max(always_passes, 0.0001),
        total / @max(real_passes, 0.0001),
        total / @max(gated_passes, 0.0001),
    });
    try sayf(io, gpa, "search     {d:.1} us a step, against {d} ms for a pass\n", .{
        @as(f64, @floatFromInt(search_ns)) / total / 1000.0,
        260,
    });
}

pub fn draftRate(
    io: std.Io,
    gpa: std.mem.Allocator,
    state: *augur.hybrid.State,
    vocab: *const tokenizer.Vocab,
    prompt: []const tokenizer.TokenId,
    loaded: augur.loader.Model,
    budget: u32,
) !void {
    const weights = loaded.mtp orelse {
        try say(io, "\nno drafting head in this checkpoint\n");
        return;
    };

    var head = try augur.mtp.State.alloc(gpa, &state.exec, weights.shape, weights, @intCast(prompt.len + budget + 2));
    defer head.free(gpa);

    const logits = try gpa.alloc(f32, loaded.shape.vocab);
    defer gpa.free(logits);
    const head_scratch = try gpa.alloc(f32, augur.gemv.scratchLen(&state.exec, loaded.shape.hidden));
    defer gpa.free(head_scratch);

    // Greedy, so agreement is a property of the two heads and not of a sampler's luck.
    try augur.speculate.prefill(&head, state, prompt, loaded.shape, loaded.weights, weights, null);

    var drafted: ?u32 = null;
    var offered: usize = 0;
    var agreed: usize = 0;
    var draft_ns: u64 = 0;
    var stack_ns: u64 = 0;
    const clock: std.Io.Clock = .awake;
    // A head that is one position out agrees with the token already emitted instead.
    var behind: usize = 0;
    var previous: u32 = 0;

    try say(io, "\n");
    var produced: u32 = 0;
    while (produced < budget) : (produced += 1) {
        const next: u32 = @intCast(augur.sample.argmax(state.logits));
        if (drafted) |guess| {
            offered += 1;
            if (guess == next) agreed += 1;
            if (guess == previous) behind += 1;
            if (offered <= 6) try showDraft(io, gpa, vocab, offered, next, guess);
        }
        previous = next;
        if (isStop(vocab, next)) break;

        const piece = try vocab.decode(gpa, &.{@intCast(next)}, false);
        defer gpa.free(piece);
        try say(io, piece);

        // The head reads the residual of the position that predicted `next`, which is where
        // the main stack has just left it.
        var at = std.Io.Clock.Timestamp.now(io, clock);
        try augur.mtp.draft(
            logits,
            &head,
            state.pre_norm,
            next,
            weights.shape,
            weights,
            loaded.weights.embed,
            loaded.weights.lm_head,
            head_scratch,
        );
        drafted = @intCast(augur.sample.argmax(logits));
        draft_ns += elapsed(at, std.Io.Clock.Timestamp.now(io, clock));

        at = std.Io.Clock.Timestamp.now(io, clock);
        try augur.hybrid.forward(state, next, loaded.shape, loaded.weights);
        stack_ns += elapsed(at, std.Io.Clock.Timestamp.now(io, clock));
    }

    const rate = if (offered == 0) 0.0 else 100.0 * @as(f64, @floatFromInt(agreed)) /
        @as(f64, @floatFromInt(offered));
    try sayf(
        io,
        gpa,
        "\n\ndrafts     {d} offered, {d} agreed, {d:.1}%, {d} matched the previous token\n",
        .{ offered, agreed, rate, behind },
    );
    const steps: f64 = @floatFromInt(@max(produced, 1));
    try sayf(io, gpa, "cost       draft {d:.1} ms, stack {d:.1} ms, draft is {d:.1}% of a step\n", .{
        seconds(draft_ns) * 1000.0 / steps,
        seconds(stack_ns) * 1000.0 / steps,
        100.0 * @as(f64, @floatFromInt(draft_ns)) / @as(f64, @floatFromInt(@max(stack_ns, 1))),
    });
}

/// Prints one draft beside what the stack actually chose. A head that is wired wrong shows
/// here as either an unrelated token or as the token already emitted.
fn showDraft(
    io: std.Io,
    gpa: std.mem.Allocator,
    vocab: *const tokenizer.Vocab,
    step: usize,
    want: u32,
    got: u32,
) !void {
    const want_text = try vocab.decode(gpa, &.{@intCast(want)}, true);
    defer gpa.free(want_text);
    const got_text = try vocab.decode(gpa, &.{@intCast(got)}, true);
    defer gpa.free(got_text);
    try sayf(io, gpa, "\n  step {d}: stack <{s}> {d}, draft <{s}> {d}", .{
        step, want_text, want, got_text, got,
    });
}
