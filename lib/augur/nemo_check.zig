//! Runs the Mistral 5 Nano checkpoint through Augur and compares against values from the numpy
//! reference. Usage: nemo_check DIR [--rms] [--snap FILE] [--threads N] [--expert-ways N] [--profile] [--resident]
//! With --cards LIST --text FILE it reads and answers a text on Tenstorrent cards and prints the time of
//! each part: [--read TOKENS] [--write TOKENS] [--drafts N] [--repeat N] [--block TOKENS] [--window TOKENS] [--pin].

const std = @import("std");
const augur = @import("augur");
const augur_weights = @import("augur-weights");
const card_check = @import("nemo_card_check.zig");
const Store = augur_weights.Store;
const nemo = augur.nemo;

const prompt = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460 };
const sublayers = 72;
const dim = 3072;
const first_shard = "consolidated-00001-of-00004.safetensors";

const expected_top5 = [5]u32{ 13125, 2142, 1327, 1263, 13177 };
const expected_top5_logits = [5]f32{ 18.288, 16.491, 15.076, 14.365, 14.107 };
const expected_greedy = [8]u32{ 13125, 1046, 3339, 1460, 1327, 24996, 11205, 1320 };
const logit_tolerance = 0.01;
const rms_tolerance = 0.03;

// Stream RMS of the numpy reference at the last prompt position, one row per sublayer.
pub const expected_rms = [72][3]f32{
    .{ 0.0171899, 0.0118309, 0.0445815 },
    .{ 0.0154725, 0.0106492, 0.878984 },
    .{ 0.013937, 0.0220656, 0.830502 },
    .{ 0.0167705, 0.0231174, 0.905852 },
    .{ 0.0314561, 0.0234601, 0.855712 },
    .{ 0.0280427, 0.0221028, 0.807565 },
    .{ 0.0252476, 0.0315235, 0.762371 },
    .{ 0.0238194, 0.0389948, 0.719292 },
    .{ 0.0239674, 0.0392689, 1.0452 },
    .{ 0.0215768, 0.0565614, 0.986037 },
    .{ 0.0214834, 0.0666027, 1.17759 },
    .{ 0.0475519, 0.0601911, 1.11446 },
    .{ 0.0428653, 0.0572805, 1.051 },
    .{ 0.0418149, 0.0744407, 0.991571 },
    .{ 0.0447241, 0.0883624, 0.934308 },
    .{ 0.0453551, 0.0963617, 0.970213 },
    .{ 0.0841794, 0.086825, 0.912524 },
    .{ 0.0852002, 0.121577, 1.11611 },
    .{ 0.0767064, 0.141239, 1.08321 },
    .{ 0.0968275, 0.181987, 1.02775 },
    .{ 0.21459, 0.164096, 0.975816 },
    .{ 0.18167, 0.154417, 0.914627 },
    .{ 0.181277, 0.225896, 0.86313 },
    .{ 0.215538, 0.227669, 0.810842 },
    .{ 0.257658, 0.277508, 0.890824 },
    .{ 0.326049, 0.308699, 0.848332 },
    .{ 0.428876, 0.401008, 0.829794 },
    .{ 0.41547, 0.473395, 0.809357 },
    .{ 0.418407, 0.68334, 0.762472 },
    .{ 0.461997, 0.997059, 0.720281 },
    .{ 0.40714, 0.854115, 0.674657 },
    .{ 0.387826, 0.917919, 0.632603 },
    .{ 0.358971, 0.971325, 0.592305 },
    .{ 0.338486, 1.36949, 0.555421 },
    .{ 0.305347, 1.60315, 0.519639 },
    .{ 0.341359, 1.80792, 0.486208 },
    .{ 0.365574, 1.91739, 0.454574 },
    .{ 0.414623, 3.13591, 0.427457 },
    .{ 0.878221, 2.86516, 0.39916 },
    .{ 0.829581, 2.61521, 0.372564 },
    .{ 0.803441, 2.36183, 0.347709 },
    .{ 1.05661, 2.13883, 0.324093 },
    .{ 1.13772, 2.52156, 0.302556 },
    .{ 1.22076, 2.54994, 0.297248 },
    .{ 2.22849, 2.39814, 0.274985 },
    .{ 2.19942, 2.55137, 0.290121 },
    .{ 2.00912, 11.804, 0.262549 },
    .{ 1.83492, 11.3652, 0.847013 },
    .{ 1.66868, 10.5588, 1.18591 },
    .{ 2.42856, 9.99308, 1.08748 },
    .{ 2.20758, 9.28214, 1.86893 },
    .{ 2.67204, 8.82867, 1.72745 },
    .{ 2.68322, 8.35081, 1.58745 },
    .{ 3.19994, 7.74508, 1.84475 },
    .{ 2.92013, 9.2013, 1.68687 },
    .{ 3.66734, 8.86361, 1.56388 },
    .{ 3.50909, 8.69804, 1.85781 },
    .{ 3.2858, 8.11425, 1.69021 },
    .{ 3.98788, 7.62801, 1.54133 },
    .{ 4.2038, 7.16164, 1.5197 },
    .{ 5.104, 6.6982, 1.38934 },
    .{ 5.76851, 6.25954, 1.81775 },
    .{ 5.92678, 6.03646, 1.68053 },
    .{ 6.00131, 5.75927, 1.80752 },
    .{ 5.84221, 5.31422, 2.04627 },
    .{ 5.65955, 4.91992, 2.36742 },
    .{ 5.85763, 4.46482, 4.20488 },
    .{ 5.60425, 5.31923, 4.3655 },
    .{ 5.60206, 5.24919, 5.46582 },
    .{ 5.23984, 14.7549, 5.00354 },
    .{ 5.02622, 14.692, 5.55677 },
    .{ 6.35212, 14.7932, 6.71446 },
};

const Verdict = struct {
    failures: usize = 0,

    fn check(self: *Verdict, io: std.Io, gpa: std.mem.Allocator, ok: bool, comptime fmt: []const u8, args: anytype) !void {
        if (!ok) self.failures += 1;
        const text = try gpa.print("{s} " ++ fmt ++ "\n", .{if (ok) "PASS" else "FAIL"} ++ args);
        defer gpa.free(text);
        try std.Io.File.writeStreamingAll(.stdout(), io, text);
    }
};

fn say(io: std.Io, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
    const text = try gpa.print(fmt, args);
    defer gpa.free(text);
    try std.Io.File.writeStreamingAll(.stdout(), io, text);
}

fn millis(from: std.Io.Clock.Timestamp, to: std.Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).raw.nanoseconds)) / 1.0e6;
}

fn rmsOf(v: []const f32) f32 {
    var acc: f64 = 0;
    for (v) |x| acc += @as(f64, x) * x;
    return @floatCast(@sqrt(acc / @as(f64, @floatFromInt(v.len))));
}

const Top = struct { id: u32, logit: f32 };

fn top5(logits: []const f32) [5]Top {
    var best: [5]Top = @splat(.{ .id = 0, .logit = -std.math.inf(f32) });
    for (logits, 0..) |l, i| {
        if (l <= best[4].logit) continue;
        var at: usize = 4;
        while (at > 0 and l > best[at - 1].logit) : (at -= 1) best[at] = best[at - 1];
        best[at] = .{ .id = @intCast(i), .logit = l };
    }
    return best;
}

/// The field of `options` that the number after `arg` sets.
fn numberOf(options: *card_check.Options, arg: []const u8) ?*usize {
    inline for (.{ "read", "write", "drafts", "repeat", "block", "window" }) |name| if (std.mem.eql(u8, arg, "--" ++ name)) return &@field(options, name);
    return null;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var dir: ?[]const u8 = null;
    var want_rms = false;
    var snap_path: ?[]const u8 = null;
    var threads: usize = 64;
    var want_profile = false;
    var want_resident = false;
    var expert_ways: usize = augur.latent_moe.default_expert_ways;
    var on_cards: card_check.Options = .{ .dir = "", .cards = "", .text = "" };
    var it = std.process.Args.Iterator.init(init.minimal.args);
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--rms")) {
            want_rms = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            want_profile = true;
        } else if (std.mem.eql(u8, arg, "--resident")) {
            want_resident = true;
        } else if (std.mem.eql(u8, arg, "--snap")) {
            snap_path = it.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--expert-ways")) {
            expert_ways = try std.fmt.parseInt(usize, it.next() orelse return error.MissingValue, 10);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try std.fmt.parseInt(usize, it.next() orelse return error.MissingValue, 10);
            on_cards.threads = threads;
        } else if (std.mem.eql(u8, arg, "--pin")) {
            on_cards.pin = true;
        } else if (std.mem.eql(u8, arg, "--cards")) {
            on_cards.cards = it.next() orelse return error.MissingValue;
        } else if (std.mem.eql(u8, arg, "--text")) {
            on_cards.text = it.next() orelse return error.MissingValue;
        } else if (numberOf(&on_cards, arg)) |to| {
            to.* = try std.fmt.parseInt(usize, it.next() orelse return error.MissingValue, 10);
        } else {
            dir = arg;
        }
    }
    const root = dir orelse return error.MissingModelDirectory;
    if (on_cards.cards.len != 0) {
        if (on_cards.text.len == 0) return error.MissingText;
        on_cards.dir = root;
        return card_check.run(gpa, io, on_cards);
    }

    const shard = try std.fs.path.join(gpa, &.{ root, first_shard });
    defer gpa.free(shard);
    const params_path = try std.fs.path.join(gpa, &.{ root, "params.json" });
    defer gpa.free(params_path);

    const params = try std.Io.Dir.cwd().readFileAlloc(io, params_path, gpa, .unlimited);
    defer gpa.free(params);
    var config = try augur.NemoConfig.fromParams(gpa, params);
    defer config.deinit();

    var store = try Store.open(gpa, io, shard, .{});
    defer store.deinit();

    const worker_pool = try augur.pool.Pool.init(gpa, threads - 1);
    defer worker_pool.deinit(gpa);
    const exec: augur.Context = .{ .pool = worker_pool, .ways = threads };

    var model = try augur.nemo_loader.load(gpa, &store, config);
    defer model.deinit();
    try say(io, gpa, "loaded {d} sublayers, {d} threads\n", .{ config.kinds.len, threads });
    if (want_resident) {
        const t_place = std.Io.Clock.Timestamp.now(io, .awake);
        const placed = try augur.nemo_loader.placeResident(gpa, io, &model);
        try say(io, gpa, "resident placed {d} bytes in {d:.0} ms\n", .{ placed, millis(t_place, std.Io.Clock.Timestamp.now(io, .awake)) });
    }

    var state = try nemo.State.alloc(gpa, &exec, &model, config, 64);
    defer state.free();
    const snapshot = try gpa.alloc(f32, sublayers * 3 * dim);
    defer gpa.free(snapshot);
    state.snapshot = snapshot;
    state.moe.expert_ways = expert_ways;

    var verdict: Verdict = .{};
    const clock = std.Io.Clock.Timestamp.now;

    const t_prefill = clock(io, .awake);
    const first = try nemo.prefill(&state, &model, &prompt);
    const prefill_ms = millis(t_prefill, clock(io, .awake));
    const first_top = top5(first);
    try say(io, gpa, "prefill {d} tokens {d:.0} ms, {d:.0} ms per token\n", .{ prompt.len, prefill_ms, prefill_ms / prompt.len });

    var rms: [sublayers][3]f32 = undefined;
    for (&rms, 0..) |*row, p| {
        for (row, 0..) |*r, s| r.* = rmsOf(snapshot[(p * 3 + s) * dim ..][0..dim]);
    }
    if (snap_path) |path| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = std.mem.sliceAsBytes(snapshot) });
    }

    try say(io, gpa, "first argmax {d}, top 5:", .{first_top[0].id});
    for (first_top) |t| try say(io, gpa, " {d}={d:.3}", .{ t.id, t.logit });
    try say(io, gpa, "\n", .{});

    try verdict.check(io, gpa, first_top[0].id == 13125, "first argmax is 13125", .{});
    var ids_ok = true;
    var logits_ok = true;
    for (first_top, expected_top5, expected_top5_logits) |t, id, logit| {
        if (t.id != id) ids_ok = false;
        if (@abs(t.logit - logit) > logit_tolerance * logit) logits_ok = false;
    }
    try verdict.check(io, gpa, ids_ok, "top 5 ids are 13125 2142 1327 1263 13177", .{});
    try verdict.check(io, gpa, logits_ok, "top 5 logits within {d} percent of 18.288 16.491 15.076 14.365 14.107", .{logit_tolerance * 100});

    var worst: f32 = 0;
    var worst_at: usize = 0;
    var first_bad: ?usize = null;
    for (rms, expected_rms, 0..) |row, want, p| {
        for (row, want) |got, w| {
            const rel = @abs(got - w) / w;
            if (rel > worst) {
                worst = rel;
                worst_at = p;
            }
            if (rel > rms_tolerance and first_bad == null) first_bad = p;
        }
    }
    try verdict.check(io, gpa, first_bad == null, "stream RMS of all 72 sublayers within 3 percent, worst {d:.4} at sublayer {d}", .{ worst, worst_at });
    if (first_bad) |p| try say(io, gpa, "first sublayer over tolerance: {d}\n", .{p});
    if (want_rms) {
        for (rms, expected_rms, 0..) |row, want, p| {
            try say(io, gpa, "rms {d:>2} got {d:.5} {d:.5} {d:.5} want {d:.5} {d:.5} {d:.5}\n", .{ p, row[0], row[1], row[2], want[0], want[1], want[2] });
        }
    }

    var greedy: [8]u32 = undefined;
    greedy[0] = first_top[0].id;
    const t_decode = clock(io, .awake);
    for (1..greedy.len) |i| {
        const logits = try nemo.forward(&state, &model, greedy[i - 1]);
        greedy[i] = @intCast(augur.ops.argmax(logits));
    }
    const decode_ms = millis(t_decode, clock(io, .awake));
    try say(io, gpa, "greedy ids:", .{});
    for (greedy) |g| try say(io, gpa, " {d}", .{g});
    try say(io, gpa, "\n", .{});
    try verdict.check(io, gpa, std.mem.eql(u32, &greedy, &expected_greedy), "greedy ids are 13125 1046 3339 1460 1327 24996 11205 1320", .{});
    try say(io, gpa, "decode {d:.0} ms per token over {d} tokens\n", .{ decode_ms / (greedy.len - 1), greedy.len - 1 });

    if (want_profile) try profileDecode(io, gpa, &state, &model);

    if (verdict.failures != 0) return error.CheckFailed;
}

const profile_tokens = 16;

/// Decodes `profile_tokens` more tokens with the phase timers on and prints one `PROF` line per
/// phase. A rest line is a phase minus the weight reads that `Timing.replay` times alone.
fn profileDecode(io: std.Io, gpa: std.mem.Allocator, state: *nemo.State, model: *const augur.nemo_loader.NemoModel) !void {
    var timing: nemo.Timing = .{};
    state.snapshot = null;
    state.timing = &timing;
    defer state.timing = null;

    const clock = std.Io.Clock.Timestamp.now;
    var wall_ms: f64 = 0;
    var token: u32 = expected_greedy[expected_greedy.len - 1];
    for (0..profile_tokens) |_| {
        const t0 = clock(io, .awake);
        const logits = try nemo.forward(state, model, token);
        wall_ms += millis(t0, clock(io, .awake));
        token = @intCast(augur.ops.argmax(logits));
        try timing.replay(state, model);
    }

    const n: f64 = profile_tokens;
    const phase = struct {
        fn ms(t: nemo.Timing, p: nemo.Phase) f64 {
            return @as(f64, @floatFromInt(t.ns[@backingInt(p)])) / 1.0e6;
        }
    };
    const part = struct {
        fn ms(t: nemo.Timing, p: nemo.Part) f64 {
            return @as(f64, @floatFromInt(t.part_ns[@backingInt(p)])) / 1.0e6;
        }
        fn mb(t: nemo.Timing, p: nemo.Part) f64 {
            return @as(f64, @floatFromInt(t.part_bytes[@backingInt(p)])) / 1.0e6;
        }
    };
    const embed_mb = @as(f64, @floatFromInt(model.tok_embeddings.data.len)) / @as(f64, @floatFromInt(state.vocab)) * n / 1.0e6;
    const head_mb = @as(f64, @floatFromInt(model.output.data.len)) * n / 1.0e6;

    const gdp_rest = phase.ms(timing, .gdp) - part.ms(timing, .gdp_gemv);
    const sparse_rest = phase.ms(timing, .sparse) - part.ms(timing, .sparse_gemv);
    const moe_parts = part.ms(timing, .moe_router_down) + part.ms(timing, .moe_experts) + part.ms(timing, .moe_shared) + part.ms(timing, .moe_up);
    const moe_rest = phase.ms(timing, .moe) - moe_parts;
    const dense_rest = phase.ms(timing, .dense) - part.ms(timing, .dense_gemv);

    try say(io, gpa, "profile over {d} tokens, forward wall {d:.1} ms per token\n", .{ profile_tokens, wall_ms / n });
    const rows = [_]struct { []const u8, f64, f64 }{
        .{ "embed", phase.ms(timing, .embed), embed_mb },
        .{ "glue", phase.ms(timing, .glue), 0 },
        .{ "gdp_gemv", part.ms(timing, .gdp_gemv), part.mb(timing, .gdp_gemv) },
        .{ "gdp_rest", gdp_rest, 0 },
        .{ "sparse_gemv", part.ms(timing, .sparse_gemv), part.mb(timing, .sparse_gemv) },
        .{ "sparse_rest", sparse_rest, 0 },
        .{ "moe_router_down", part.ms(timing, .moe_router_down), part.mb(timing, .moe_router_down) },
        .{ "moe_experts", part.ms(timing, .moe_experts), part.mb(timing, .moe_experts) },
        .{ "moe_shared", part.ms(timing, .moe_shared), part.mb(timing, .moe_shared) },
        .{ "moe_up", part.ms(timing, .moe_up), part.mb(timing, .moe_up) },
        .{ "moe_rest", moe_rest, 0 },
        .{ "dense_gemv", part.ms(timing, .dense_gemv), part.mb(timing, .dense_gemv) },
        .{ "dense_rest", dense_rest, 0 },
        .{ "readout", phase.ms(timing, .readout), 0 },
        .{ "lm_head", phase.ms(timing, .lm_head), head_mb },
    };
    for (rows) |row| {
        const ms = row[1] / n;
        const mb = row[2] / n;
        const gbs = if (mb > 0 and ms > 0) mb / ms else 0;
        try say(io, gpa, "PROF {s} {d:.3} {d:.1} {d:.1}\n", .{ row[0], ms, mb, gbs });
    }
}
