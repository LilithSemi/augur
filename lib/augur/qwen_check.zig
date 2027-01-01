//! Runs Qwen3.8-Flash-Next through Augur and compares it with recorded greedy answers.
//! Usage: qwen-check FIRST_SHARD CONFIG RECORD.json [--steps N] [--threads N] [--slab N] [--counts] [--drafts N] [--cards LIST] [--pin] [--bf16] [--stages] [--host-hyper] [--no-copies] [--card-hyper on|off] [--card-delta on|off] [--card-delta-write on|off] [--card-experts on|off] [--expert-parts N]
//! With --drafts the record is decoded with that many drafts a pass. With --cards the large matrices
//! go on those Tenstorrent cards, such as 0,1,2,3. --slab sets the rows of a pass that reads the prompt
//! (32 to 256, 32 is one block). Reading prints the time of each part for each token. --counts also
//! prints the groups, jobs and the largest group of the experts of a few layers of the first slab.
//! With --cards and a slab over 32 rows, the matrices of reading also get a copy on every card, which
//! --no-copies leaves out. The run prints the layout and the rows of the largest matrix call.
//! --card-hyper on, with --cards, runs the hyper connections of passes over 32 rows on the cards, and
//! the run prints their slabs, rounds and times. --card-delta puts the delta nets of these passes there
//! too, with four cards. It is on with --card-hyper unless it says off. --card-delta-write runs
//! the delta nets there also while the record is decoded, and prints the rounds and times of that part. It
//! is as --card-delta unless it is given. --card-experts lets the router and the experts of these passes
//! take their inputs from the cards, and the run prints their times. It is as --card-delta too. --expert-parts gives each expert job of 32 rows to N tiles then
//! (1, 2, 5 or 10), and --counts also prints the rows of each expert for the program that times a round.
//! A record has the keys `prompt_token_ids` and `generated_token_ids`.

const std = @import("std");
const augur = @import("augur");
const augur_weights = @import("augur-weights");
const qwen = augur.qwen;
const forward = qwen.forward;

fn since(from: std.Io.Clock.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(from.durationTo(.now(io, .awake)).raw.nanoseconds)) / 1e6;
}

fn isOn(mode: ?[]const u8) error{ MissingValue, BadMode }!bool {
    const text = mode orelse return error.MissingValue;
    if (std.mem.eql(u8, text, "on")) return true;
    return if (std.mem.eql(u8, text, "off")) false else error.BadMode;
}

fn idsOf(gpa: std.mem.Allocator, value: std.json.Value) ![]u32 {
    if (value != .array) return error.NotAList;
    const out = try gpa.alloc(u32, value.array.items.len);
    for (out, value.array.items) |*id, item| id.* = @intCast(item.integer);
    return out;
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var paths: [3][]const u8 = undefined;
    var held: usize = 0;
    var steps: usize = 32;
    var threads: usize = 16;
    var width: usize = forward.max_rows;
    var drafts: usize = 0;
    var cards: ?[]const u8 = null;
    var pin = false;
    var counts = false;
    var stages = false;
    var packed_hyper = false;
    var no_copies = false;
    var card_hyper = false;
    var card_delta: ?bool = null;
    var delta_write: ?bool = null;
    var card_experts: ?bool = null;
    var expert_parts: usize = 1;
    var project: usize = forward.max_rows;
    var kv: qwen.attention.KvFormat = .f32;
    var it = std.process.Args.Iterator.init(init.minimal.args);
    _ = it.next();
    while (it.next()) |arg| {
        const number: ?*usize = if (std.mem.eql(u8, arg, "--steps")) &steps else if (std.mem.eql(u8, arg, "--threads")) &threads else if (std.mem.eql(u8, arg, "--slab") or std.mem.eql(u8, arg, "--rows")) &width else if (std.mem.eql(u8, arg, "--drafts")) &drafts else if (std.mem.eql(u8, arg, "--expert-parts")) &expert_parts else null;
        if (std.mem.eql(u8, arg, "--pin")) {
            pin = true;
        } else if (std.mem.eql(u8, arg, "--counts")) {
            counts = true;
        } else if (std.mem.eql(u8, arg, "--bf16")) {
            kv = .bf16;
        } else if (std.mem.eql(u8, arg, "--stages")) {
            stages = true;
        } else if (std.mem.eql(u8, arg, "--no-copies")) {
            no_copies = true;
        } else if (std.mem.eql(u8, arg, "--card-hyper")) {
            card_hyper = try isOn(it.next());
        } else if (std.mem.eql(u8, arg, "--card-delta")) {
            card_delta = try isOn(it.next());
        } else if (std.mem.eql(u8, arg, "--card-delta-write")) {
            delta_write = try isOn(it.next());
        } else if (std.mem.eql(u8, arg, "--card-experts")) {
            card_experts = try isOn(it.next());
        } else if (std.mem.eql(u8, arg, "--host-hyper")) {
            packed_hyper = true;
        } else if (std.mem.eql(u8, arg, "--cards")) {
            cards = it.next() orelse return error.MissingValue;
        } else if (number) |to| {
            to.* = try std.fmt.parseInt(usize, it.next() orelse return error.MissingValue, 10);
        } else {
            if (held == paths.len) return error.TooManyPaths;
            paths[held] = arg;
            held += 1;
        }
    }
    if (held != paths.len) return error.MissingPath;
    if (card_delta orelse false and !card_hyper) {
        std.debug.print("--card-delta on needs --card-hyper on\n", .{});
        return error.UnsupportedDeviceOptions;
    }
    const wants_experts = card_experts orelse card_delta orelse card_hyper;
    if (card_experts orelse false and (!card_hyper or no_copies)) {
        std.debug.print("--card-experts on needs --card-hyper on and the copies\n", .{});
        return error.UnsupportedDeviceOptions;
    }

    if (delta_write orelse false and !(card_delta orelse card_hyper)) {
        std.debug.print("--card-delta-write on needs --card-delta on\n", .{});
        return error.UnsupportedDeviceOptions;
    }

    const config_text = try std.Io.Dir.cwd().readFileAlloc(io, paths[1], gpa, .unlimited);
    defer gpa.free(config_text);
    var config = try qwen.Config.fromJson(gpa, config_text);
    defer config.deinit();
    const record_text = try std.Io.Dir.cwd().readFileAlloc(io, paths[2], gpa, .unlimited);
    defer gpa.free(record_text);
    const record = try std.json.parseFromSlice(std.json.Value, gpa, record_text, .{});
    defer record.deinit();
    const prompt = try idsOf(gpa, record.value.object.get("prompt_token_ids") orelse return error.NoPrompt);
    defer gpa.free(prompt);
    const answer = try idsOf(gpa, record.value.object.get("generated_token_ids") orelse return error.NoAnswer);
    defer gpa.free(answer);

    var store = try augur_weights.Store.open(gpa, io, paths[0], .{});
    defer store.deinit();
    var model = try qwen.loader.Model.load(gpa, &store, config);
    defer model.deinit();
    if (drafts > qwen.draft.max_depth) return error.TooManyDrafts;
    var draft_weights: ?qwen.loader.Draft = if (drafts != 0) try qwen.loader.Draft.load(gpa, &store, config) else null;
    defer if (draft_weights) |*d| d.deinit();
    var workers = try augur.Workers.init(gpa, io, .{ .threads = threads, .by_node = pin });
    defer workers.deinit() catch |err| std.log.warn("could not restore affinity ({t})", .{err});
    var exec: augur.Context = .{ .ways = threads };
    var card: ?*augur.tensix.Tensix = null;
    defer if (card) |c| c.close();
    if (cards) |text| {
        var list: [augur.tensix.max_cards]u8 = undefined;
        const numbers = try augur.tensix.parseCards(text, &list);
        var placed = try qwen.model.planWith(gpa, &model, if (draft_weights) |*d| d else null);
        defer placed.deinit(gpa);
        // The matrices of reading get a copy on every card when a call can take more than 32 rows.
        const copies = !no_copies and numbers.len > 1 and augur.tensix.callRows(true, numbers.len, width) > forward.max_rows;
        var card_options = qwen.model.cardOptions(numbers, 119, qwen.model.cardShape(config), width);
        card_options.copies = copies;
        const wants_delta = card_delta orelse card_hyper;
        if (card_hyper) {
            var bad: u8 = 0;
            const have = try augur.tensix.memory(gpa, numbers, &bad);
            if (wants_delta) placed.setDeltaCopies(false);
            const used = placed.need + if (copies) placed.reading_need * numbers.len else 0;
            const place = qwen.model.hyperPlace(config, numbers.len, 119, width, used, have);
            if (place != .cards) {
                std.debug.print("the hyper connections do not go on the cards: {t}\n", .{place});
                return error.UnsupportedDeviceOptions;
            }
            card_options.hyper = qwen.model.hyperShape(config);
            if (wants_delta) {
                const delta = qwen.model.deltaPlace(config, numbers.len, place, used + qwen.model.hyperBytes(config, numbers.len), have);
                card_options.delta = delta == .cards;
                if (delta != .cards) {
                    std.debug.print("the delta nets do not go on the cards: {t}\n", .{delta});
                    if (card_delta != null) return error.UnsupportedDeviceOptions;
                    placed.setDeltaCopies(true);
                }
            }
        }
        const opened = try augur.tensix.Tensix.open(gpa, io, card_options);
        if (copies) project = @min(width, augur.tensix.callRows(true, numbers.len, width)) / forward.max_rows * forward.max_rows;
        card = opened;
        var copied: usize = 0;
        for (placed.groups.items) |group| for (group.slice()) |t| {
            try opened.addMatrixAs(t.?.*, if (copies and group.reads) .both else .split);
            if (copies and group.reads) copied += 1;
        };
        for (model.layers) |*layer| try qwen.model.addExperts(gpa, opened, &layer.experts, threads);
        if (draft_weights) |*d| try qwen.model.addExperts(gpa, opened, &d.layer.experts, threads);
        if (card_hyper) {
            const from = std.Io.Clock.Timestamp.now(io, .awake);
            const before = opened.engine.bytesUsed();
            try qwen.model.addHyper(gpa, opened, &model, threads);
            std.debug.print("hyper connections on the cards: {d} bytes in {d:.0} ms\n", .{ opened.engine.bytesUsed() - before, since(from, io) });
        }
        if (card_options.delta) {
            const from = std.Io.Clock.Timestamp.now(io, .awake);
            const before = opened.engine.bytesUsed();
            try qwen.model.addDelta(gpa, opened, &model, threads);
            std.debug.print("delta nets on the cards: {d} bytes in {d:.0} ms\n", .{ opened.engine.bytesUsed() - before, since(from, io) });
        }
        opened.slab_experts = wants_experts and copies;
        opened.expert_parts = @intCast(expert_parts);
        exec.tensix = opened;
        std.debug.print("{d} matrices on cards {s}, {d} on the host\n", .{ placed.cards, text, placed.host });
        std.debug.print("matrix layout: {d} of {d} with a copy on every card, {d} rows in one call, the rest split with 32 rows\n", .{ copied, placed.cards, project });
    }

    // The threads that pack the weights have the affinity of this one, so it is pinned after them.
    try workers.start(null);
    exec.pool = workers.pool.?;

    const window = prompt.len + steps + 8;
    var state = try forward.State.allocWith(augur.huge.allocator, &model, config, window, kv);
    defer state.free();
    var batch = try forward.Batch.allocProject(augur.huge.allocator, &exec, &model, config, width, window, @min(project, width));
    defer batch.free();
    var host_hyper: ?forward.HostHyper = if (card != null or packed_hyper) try .alloc(augur.huge.allocator, &exec, config, model.layers, model.mixer) else null;
    defer if (host_hyper) |*h| h.free();
    if (host_hyper) |*h| batch.host_hyper = h;
    if (card) |c| batch.cards = c.cardHyper();
    var chat: ?qwen.card_chat.CardChat = null;
    defer if (chat) |*c| {
        batch.card_chat = null;
        c.free();
    };
    if (delta_write orelse true) {
        const there = if (batch.cards) |c| c.hasRows() else false;
        if (there) {
            chat = try .alloc(augur.huge.allocator, batch.cards.?, config);
            batch.card_chat = &chat.?;
        } else if (delta_write != null) return error.UnsupportedDeviceOptions;
    }
    batch.experts_rows = width;
    const watched = watchedLayers(model.layers.len);
    var detailed: [3]qwen.experts.Counts = undefined;
    for (&detailed, watched) |*d, l| d.* = .{ .call = l };
    var census: qwen.experts.Census = .{};
    if (counts) {
        batch.experts.census = &census;
        batch.slab_experts.counts = &detailed;
    }

    if (record.value.object.get("texts")) |texts| return scoreTexts(gpa, io, &exec, &batch, &model, config, kv, texts, steps);

    const read_from = std.Io.Clock.Timestamp.now(io, .awake);
    try forward.prefill(&exec, &batch, &state, &model, prompt);
    const read_ms = since(read_from, io);
    if (card) |c| std.debug.print("matrix calls: {d}, the largest took {d} rows\n", .{ c.calls, c.most_rows });
    std.debug.print("read {d} tokens in {d:.0} ms, {d:.1} ms each, passes of {d} rows, experts in calls of {d} rows\n", .{ prompt.len, read_ms, read_ms / @as(f64, @floatFromInt(prompt.len)), width, batch.experts_rows });
    std.debug.print("reading, each part in ms for each token:\n", .{});
    if (counts) printCensus(&census, &detailed, model.layers.len);
    printTime(&batch, &exec, .{}, @floatFromInt(prompt.len));
    if (card) |c| printSlabs(c, @floatFromInt(prompt.len));
    if (card) |c| printExperts(c, &batch, @floatFromInt(prompt.len));
    batch.spent = @splat(0);
    var prof: qwen.hyper.Prof = .{};
    if (stages) batch.hyper.prof = &prof;

    var same: usize = 0;
    const count = @min(steps, answer.len);
    if (drafts != 0) return decodeDrafts(gpa, io, &exec, &model, &draft_weights.?, config, &batch, prompt, answer[0..count], drafts, window);
    // A pass takes the token of the record, so one early difference does not end the check.
    var first: ?usize = null;
    var worst: f32 = 0;
    const before = if (exec.tensix) |c| c.engine.stats(.first) else augur.tensix.Stats{};
    const deltas_before = if (exec.tensix) |c| c.engine.deltaStats() else augur.tensix.DeltaStats{};
    const write_from = std.Io.Clock.Timestamp.now(io, .awake);
    for (answer[0..count], 0..) |want, step| {
        const id: u32 = @intCast(augur.ops.argmax(state.logits));
        if (step == 0) std.debug.print("first {d} with score {d:.3}\n", .{ id, state.logits[id] });
        if (id == want) {
            same += 1;
        } else {
            const gap = state.logits[id] - state.logits[want];
            worst = @max(worst, gap);
            if (first == null) std.debug.print("step {d}: {d}, the record has {d}, {d:.3} less\n", .{ step, id, want, gap });
            first = first orelse step;
        }
        const states = [_]*forward.State{&state};
        try forward.forwardRows(&exec, &batch, &states, null, &model, &.{want}, &.{true});
    }
    const passes: f64 = @floatFromInt(@max(1, count));
    std.debug.print("{d} of {d} choices are those of the record, largest gap {d:.3}, {d:.1} ms for each token\n", .{ same, count, worst, since(write_from, io) / passes });
    printTime(&batch, &exec, before, passes);
    printDeltas(&batch, &exec, deltas_before, passes);
    if (first != null and exec.tensix == null) return error.CheckFailed;
}

/// Reads each text with the hyper connections and the delta nets on the host and then on the cards, and scores the last
/// `tail` tokens. A score is the negative log of the probability of the token that the text has.
fn scoreTexts(gpa: std.mem.Allocator, io: std.Io, exec: *augur.Context, batch: *forward.Batch, model: *const qwen.loader.Model, config: qwen.Config, kv: qwen.attention.KvFormat, texts: std.json.Value, tail: usize) !void {
    const cards = batch.cards orelse return error.NoCards;
    const scores = try gpa.alloc([2]f64, tail);
    defer gpa.free(scores);
    const picks = try gpa.alloc([2]u32, tail);
    defer gpa.free(picks);
    var count: f64 = 0;
    var sum: f64 = 0;
    var squares: f64 = 0;
    var hits: [2]usize = .{ 0, 0 };
    for (texts.array.items, 0..) |value, number| {
        const ids = try idsOf(gpa, value);
        defer gpa.free(ids);
        if (ids.len <= tail) return error.TextTooShort;
        const head = ids.len - tail;
        var mean: [2]f64 = .{ 0, 0 };
        var read_ms: [2]f64 = undefined;
        for (0..2) |way| {
            batch.cards = if (way == 1) cards else null;
            var state = try forward.State.allocWith(augur.huge.allocator, model, config, ids.len + 8, kv);
            defer state.free();
            const from = std.Io.Clock.Timestamp.now(io, .awake);
            try forward.prefill(exec, batch, &state, model, ids[0..head]);
            read_ms[way] = since(from, io);
            for (ids[head..], scores, picks) |want, *score, *pick| {
                score[way] = surprise(state.logits, want);
                pick[way] = @intCast(augur.ops.argmax(state.logits));
                hits[way] += @intFromBool(pick[way] == want);
                mean[way] += score[way] / @as(f64, @floatFromInt(tail));
                const states = [_]*forward.State{&state};
                try forward.forwardRows(exec, batch, &states, null, model, &.{want}, &.{true});
            }
        }
        var same: usize = 0;
        for (scores, picks) |score, pick| {
            const more = score[1] - score[0];
            sum += more;
            squares += more * more;
            count += 1;
            same += @intFromBool(pick[0] == pick[1]);
        }
        std.debug.print("text {d}: {d} tokens read in {d:.0} and {d:.0} ms, score host {d:.4}, cards {d:.4}, {d} of {d} choices the same\n", .{ number, head, read_ms[0], read_ms[1], mean[0], mean[1], same, tail });
    }
    const mean = sum / count;
    const wide = 1.96 * @sqrt(@max(0, squares / count - mean * mean) / count);
    std.debug.print("ALL: cards minus host {d:.5} plus or minus {d:.5} for each token, choices like the text: host {d}, cards {d} of {d:.0}\n", .{ mean, wide, hits[0], hits[1], count });
}

fn surprise(logits: []const f32, want: u32) f64 {
    const top: f64 = logits[augur.ops.argmax(logits)];
    var sum: f64 = 0;
    for (logits) |x| sum += @exp(@as(f64, x) - top);
    return @log(sum) + top - logits[want];
}

test "the surprise of a token is the negative log of its probability" {
    try std.testing.expectApproxEqAbs(@as(f64, @log(4.0)), surprise(&.{ 2, 2, 2, 2 }, 1), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, @log(1.0 + @exp(3.0))), surprise(&.{ 5, 2 }, 1), 1e-6);
}

fn watchedLayers(layers: usize) [3]usize {
    return .{ 1, layers / 2, layers -| 2 };
}

/// The groups, jobs and largest group of an early, a middle and a late layer of the first pass.
fn printCensus(census: *const qwen.experts.Census, counts: []const qwen.experts.Counts, layers: usize) void {
    if (census.count < layers or layers < 4) return;
    for (watchedLayers(layers)) |l| {
        const e = census.entries[l];
        std.debug.print("layer {d}: {d} rows, {d} groups, {d} jobs of at most 32 rows, largest group {d} rows\n", .{ l, e.rows, e.groups, e.jobs, e.largest });
    }
    for (counts) |*d| {
        if (d.experts == 0) continue;
        std.debug.print("counts {d}:", .{d.call});
        for (d.rows[0..d.experts]) |n| std.debug.print(" {d}", .{n});
        std.debug.print("\n", .{});
    }
}

/// The time of each part of the experts that take their inputs from the cards. The parts of the engine
/// are inside route and sum. What they leave out of sum is the start of the threads and the checks.
fn printExperts(card: *const augur.tensix.Tensix, batch: *const forward.Batch, tokens: f64) void {
    const s = card.engine.slabExpertStats();
    if (s.calls == 0) return;
    const scale = 1e-6 / tokens;
    std.debug.print("experts of slabs: {d} calls, {d} rounds, {d} jobs, {d} whole blocks\n  ms for each token: ", .{ s.calls, s.rounds, s.jobs, s.whole });
    inline for (comptime std.meta.fieldNames(qwen.experts.SlabPart), batch.slab_experts.spent) |name, ns| {
        std.debug.print("{s} {d:.4}  ", .{ name, @as(f64, @floatFromInt(ns)) * scale });
    }
    std.debug.print("\n  inside sum: ", .{});
    inline for (.{ "plan", "pack", "table", "round", "idle" }) |name| {
        std.debug.print("{s} {d:.4}  ", .{ name, @as(f64, @floatFromInt(@field(s, name ++ "_ns"))) * scale });
    }
    std.debug.print("\n", .{});
}

/// The mean and the longest time of a thread in each stage of the hyper connections.
fn printStages(batch: *const forward.Batch, threads: usize, passes: f64) void {
    const prof = batch.hyper.prof orelse return;
    for (std.enums.values(qwen.hyper.Stage)) |stage| {
        var longest: u64 = 0;
        var sum: u64 = 0;
        for (prof.ns[0..threads]) |row| {
            longest = @max(longest, row[@backingInt(stage)]);
            sum += row[@backingInt(stage)];
        }
        const scale = 1e-6 / passes;
        std.debug.print("{t} {d:.2} {d:.2}  ", .{ stage, @as(f64, @floatFromInt(sum)) * scale / @as(f64, @floatFromInt(threads)), @as(f64, @floatFromInt(longest)) * scale });
    }
    std.debug.print("ms, mean and longest\n", .{});
}

/// The slabs and rounds of the hyper connections and of the delta nets on the cards, and their times.
fn printSlabs(card: *const augur.tensix.Tensix, tokens: f64) void {
    if (card.slabs == 0) return;
    const s = card.engine.stats(.first);
    const pack = @as(f64, @floatFromInt(s.hyper_pack_ns)) / 1e6;
    const wait = @as(f64, @floatFromInt(s.hyper_wait_ns)) / 1e6;
    const rounds: f64 = @floatFromInt(@max(1, s.hyper_rounds));
    std.debug.print("hyper on the cards: {d} slabs, {d} rounds, pack {d:.4} wait {d:.4} ms for each token, pack {d:.1} wait {d:.1} us for each round\n", .{
        card.slabs, s.hyper_rounds, pack / tokens, wait / tokens, pack * 1e3 / rounds, wait * 1e3 / rounds,
    });
    const d = card.engine.deltaStats();
    if (d.rounds == 0) return;
    const states = @as(f64, @floatFromInt(d.state_ns)) / 1e6;
    const run = @as(f64, @floatFromInt(d.wait_ns)) / 1e6;
    const count: f64 = @floatFromInt(d.rounds);
    std.debug.print("delta nets on the cards: {d} rounds, states {d:.4} wait {d:.4} ms for each token, states {d:.1} wait {d:.1} us for each round\n", .{
        d.rounds, states / tokens, run / tokens, states * 1e3 / count, run * 1e3 / count,
    });
}

/// The time of each part of a pass, and what the cards say about their rounds since `before`.
fn printTime(batch: *const forward.Batch, exec: *const augur.Context, before: augur.tensix.Stats, passes: f64) void {
    printStages(batch, exec.ways, passes);
    inline for (comptime std.meta.fieldNames(forward.Part), 0..) |name, i| {
        std.debug.print("{s} {d:.2}  ", .{ name, @as(f64, @floatFromInt(batch.spent[i])) / 1e6 / passes });
    }
    std.debug.print("ms\n", .{});
    if (exec.tensix) |c| {
        const after = c.engine.stats(.first);
        inline for (comptime std.meta.fieldNames(augur.tensix.Stats)) |name| {
            const value = @as(f64, @floatFromInt(@field(after, name) - @field(before, name))) / passes;
            std.debug.print("{s} {d:.2}  ", .{ name, if (comptime std.mem.endsWith(u8, name, "_ns")) value / 1e6 else value });
        }
        std.debug.print("\n", .{});
    }
}

/// The delta rounds of passes that write since `before`, and how the states moved.
fn printDeltas(batch: *const forward.Batch, exec: *const augur.Context, before: augur.tensix.DeltaStats, passes: f64) void {
    const chat = batch.card_chat orelse return;
    const after = exec.tensix.?.engine.deltaStats();
    const rounds: f64 = @floatFromInt(after.rounds - before.rounds);
    var us: [3]f64 = undefined;
    for (&us, [_]u64{ after.rows_ns - before.rows_ns, after.wait_ns - before.wait_ns, after.state_ns - before.state_ns }) |*to, ns| to.* = @as(f64, @floatFromInt(ns)) / 1e3;
    std.debug.print("delta nets on the cards while writing: {d} passes, {d:.1} rounds a pass, rows {d:.2} wait {d:.2} states {d:.2} ms a pass, rows {d:.1} wait {d:.1} us for each round, states to the cards {d} times and back {d} times\n", .{
        chat.passes, rounds / passes, us[0] / 1e3 / passes, us[1] / 1e3 / passes, us[2] / 1e3 / passes, us[0] / @max(1, rounds), us[1] / @max(1, rounds), chat.takes, chat.brings,
    });
}

/// Decodes the record with drafts and prints how many tokens each pass settled.
fn decodeDrafts(
    gpa: std.mem.Allocator,
    io: std.Io,
    exec: *const augur.Context,
    model: *const qwen.loader.Model,
    weights: *const qwen.loader.Draft,
    config: qwen.Config,
    batch: *forward.Batch,
    prompt: []const u32,
    answer: []const u32,
    drafts: usize,
    window: usize,
) !void {
    var drafter: qwen.draft.Drafter = try .alloc(augur.huge.allocator, weights, model, config, batch.block);
    defer drafter.free();
    var draft_hyper: ?forward.HostHyper = if (batch.host_hyper != null) try .alloc(augur.huge.allocator, exec, config, (&weights.layer)[0..1], weights.mixer) else null;
    defer if (draft_hyper) |*h| h.free();
    if (draft_hyper) |*h| {
        drafter.host_hyper = h;
        drafter.row_cost = qwen.draft.card_row_cost;
    }
    var engine: qwen.engine.Engine = .init(exec.*, model, config, batch, @intCast(window), 1);
    try engine.enableDrafts(&drafter, @intCast(drafts));
    const api = engine.interface();
    const state = try api.create(gpa, @intCast(window));
    defer api.destroy(gpa, state);
    const read_from = std.Io.Clock.Timestamp.now(io, .awake);
    try api.prefill(state, prompt);
    std.debug.print("read {d} tokens with the drafting layer in {d:.0} ms\n", .{ prompt.len, since(read_from, io) });

    var made: usize = 0;
    var passes: usize = 0;
    batch.spent = @splat(0);
    if (batch.hyper.prof) |prof| prof.* = .{};
    const before = if (exec.tensix) |c| c.engine.stats(.first) else augur.tensix.Stats{};
    const deltas_before = if (exec.tensix) |c| c.engine.deltaStats() else augur.tensix.DeltaStats{};
    var buffer: [qwen.draft.max_depth]u32 = undefined;
    const write_from = std.Io.Clock.Timestamp.now(io, .awake);
    while (made < answer.len) {
        const id = augur.sample.argmaxWide(api.logits(state));
        if (id != answer[made]) {
            std.debug.print("step {d}: {d}, the record has {d}\n", .{ made, id, answer[made] });
            break;
        }
        made += 1;
        if (made == answer.len) break;
        const got = try api.stepMany(state, id, @min(drafts, answer.len - made), &buffer);
        passes += 1;
        for (buffer[0..got]) |draft| {
            if (draft != answer[made]) {
                std.debug.print("step {d}: draft {d}, the record has {d}\n", .{ made, draft, answer[made] });
                return error.CheckFailed;
            }
            made += 1;
        }
    }
    const ms = since(write_from, io);
    std.debug.print("{d} of {d} ids are those of the record, {d} passes, {d:.2} tokens per pass, {d:.1} ms per pass\n", .{
        made, answer.len, passes, @as(f64, @floatFromInt(made)) / @as(f64, @floatFromInt(@max(1, passes))), ms / @as(f64, @floatFromInt(@max(1, passes))),
    });
    printTime(batch, exec, before, @floatFromInt(@max(1, passes)));
    printDeltas(batch, exec, deltas_before, @floatFromInt(@max(1, passes)));
    var line: [96]u8 = undefined;
    std.debug.print("{s}\n", .{api.report(state, &line)});
    if (made != answer.len) return error.CheckFailed;
}
