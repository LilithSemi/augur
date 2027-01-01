const std = @import("std");
const api = @import("engine.zig");
const drafts = @import("drafts.zig");
const sample = @import("sample.zig");
const Answer = @import("Answer.zig");
const Thinking = @import("Thinking.zig");
const base = @import("nemo_test.zig");
const mtp_test = @import("nemo_mtp_test.zig");
const nemo_batch = @import("nemo_batch.zig");
const engine_nemo = @import("engine_nemo.zig");
const qwen = @import("qwen/engine.zig");
const qwen_test = @import("qwen/engine_test.zig");

const testing = std.testing;
const gpa = testing.allocator;

/// What a request asks for.
const Wish = struct {
    config: sample.Config = .{ .temperature = 1, .top_p = 1, .top_k = 0, .min_p = 0 },
    /// Draws as request files do, with log probabilities.
    cut: bool = false,
    seed: u64 = 1,
    budget: usize = 20,
    stop: ?u32 = null,
    thinking: Thinking.Options = .{},
};

const Result = struct {
    ids: std.ArrayList(u32) = .empty,
    logprobs: std.ArrayList(f32) = .empty,
    cut_logprobs: std.ArrayList(f32) = .empty,
    forced_index: ?usize = null,
    /// The next number of the generator, which says how many the answer took.
    random: u64 = 0,
    stopped: bool = false,

    fn deinit(self: *Result) void {
        self.ids.deinit(gpa);
        self.logprobs.deinit(gpa);
        self.cut_logprobs.deinit(gpa);
    }

    fn expectEqual(want: *const Result, got: *const Result) !void {
        try testing.expectEqualSlices(u32, want.ids.items, got.ids.items);
        try testing.expectEqualSlices(f32, want.logprobs.items, got.logprobs.items);
        try testing.expectEqualSlices(f32, want.cut_logprobs.items, got.cut_logprobs.items);
        try testing.expectEqual(want.forced_index, got.forced_index);
        try testing.expectEqual(want.random, got.random);
        try testing.expectEqual(want.stopped, got.stopped);
    }
};

/// Writes one answer after the prompt that `state` holds.
fn answer(e: api.Engine, state: *api.State, prompt: []const u32, wish: Wish, drafting: bool, out: *Result) !void {
    out.ids.clearRetainingCapacity();
    out.logprobs.clearRetainingCapacity();
    out.cut_logprobs.clearRetainingCapacity();
    try out.logprobs.ensureTotalCapacity(gpa, wish.budget);
    try out.cut_logprobs.ensureTotalCapacity(gpa, wish.budget);
    var prng = std.Random.DefaultPrng.init(wish.seed);
    var sampler = try sample.Sampler.init(gpa, wish.config, e.info.vocab, prng.random());
    defer sampler.deinit(gpa);
    var chooser: Answer.Chooser = .{
        .draw = if (wish.cut) .{ .cut = .{ .temperature = wish.config.temperature, .min_p = wish.config.min_p, .random = prng.random() } } else .{ .sampler = &sampler },
        .thought = try wish.thinking.begin(prompt, null),
        .stop = wish.stop,
        .logprobs = if (wish.cut) &out.logprobs else null,
        .cut_logprobs = if (wish.cut) &out.cut_logprobs else null,
    };
    var it: Answer = .{ .engine = e, .state = state, .chooser = &chooser, .budget = wish.budget, .drafting = drafting };
    while (try it.next()) |id| try out.ids.append(gpa, id);
    out.forced_index = chooser.thought.forced_index;
    out.random = prng.random().int(u64);
    out.stopped = it.stopped;
}

const configs = [_]sample.Config{
    .{ .temperature = 0, .top_p = 0.95, .top_k = 2, .min_p = 0 },
    .{ .temperature = 0.6, .top_p = 0.95, .top_k = 3, .min_p = 0 },
    .{ .temperature = 1, .top_p = 1, .top_k = 0, .min_p = 0 },
    .{ .temperature = 1.5, .top_p = 1, .top_k = 0, .min_p = 0.3 },
};

const start_ids = [_]u32{ 1, 3, 0, 2, 2, 1, 3, 0 };

/// Compares answers with and without drafts for every config, both ways to draw and a few seeds.
fn compare(e: api.Engine, plain: *api.State, drafted: *api.State, adaptive: bool, accepted: *const fn (*api.State) usize) !void {
    var want: Result = .{};
    defer want.deinit();
    var got: Result = .{};
    defer got.deinit();
    for (configs) |config| {
        var hits: usize = 0;
        for ([_]bool{ false, true }) |cut| for (0..6) |seed| {
            const wish: Wish = .{ .config = config, .cut = cut, .seed = seed };
            e.reset(plain);
            try e.prefill(plain, &start_ids);
            try answer(e, plain, &start_ids, wish, false, &want);
            e.reset(drafted);
            try e.prefill(drafted, &start_ids);
            const before = accepted(drafted);
            try answer(e, drafted, &start_ids, wish, true, &got);
            try want.expectEqual(&got);
            try testing.expectEqual(wish.budget, got.ids.items.len);
            try testing.expectEqual(if (cut) wish.budget else 0, got.logprobs.items.len);
            hits += accepted(drafted) - before;
        };
        // The times of a small model can say that drafts do not pay.
        try testing.expect(adaptive or hits > 0);
    }
}

fn qwenAccepted(state: *api.State) usize {
    return qwen.Engine.draftOf(state).?.accepted;
}

test "a Qwen answer with drafts is the answer without them for every sampler and depth" {
    for ([_]u32{ 1, 2, 4 }) |depth| for ([_]bool{ false, true }) |adaptive| {
        var rig: qwen_test.Rig = undefined;
        try rig.initWith(2, 1, 4, depth);
        defer rig.deinit();
        rig.drafter.?.adaptive = adaptive;
        const e = rig.qwen.interface();
        const a = try e.create(gpa, qwen_test.limit);
        defer e.destroy(gpa, a);
        const b = try e.create(gpa, qwen_test.limit);
        defer e.destroy(gpa, b);
        try compare(e, a, b, adaptive, qwenAccepted);
        // The cache of the layer holds each position but the last.
        for ([_]*api.State{ a, b }) |state| {
            try testing.expectEqual(qwen.Engine.concrete(state).pos - 1, qwen.Engine.draftOf(state).?.attn.len);
        }
    };
}

fn nemoAccepted(state: *api.State) usize {
    return engine_nemo.Nemo.speculator(state).?.stats.accepted;
}

test "a Nemo answer with drafts is the answer without them for every sampler and depth" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try mtp_test.tinyHead(gpa, arena.allocator(), 0x4ead);
    var shape = try tiny.alloc(gpa, &tp.exec);
    defer shape.free();
    var rows = try nemo_batch.Batch.alloc(gpa, &shape, tiny.config, 32);
    defer rows.free();
    for ([_]usize{ 1, 2, 4 }) |depth| for ([_]bool{ false, true }) |shared| {
        var model = engine_nemo.Nemo.init(tp.exec, &tiny.model, tiny.config, &weights, depth, 96);
        model.experts = tiny.float_experts.provider();
        model.head_experts = .{ .ctx = &tiny.float_experts, .run = base.FloatExperts.run };
        model.adaptive = shared;
        if (shared) model.useRows(&rows, 1);
        const e = model.interface();
        const a = try e.create(gpa, 64);
        defer e.destroy(gpa, a);
        const b = try e.create(gpa, 64);
        defer e.destroy(gpa, b);
        try compare(e, a, b, shared, nemoAccepted);
        for ([_]*api.State{ a, b }) |state| {
            const nemo = engine_nemo.Nemo;
            try testing.expectEqual(nemo.concrete(state).pos - 1, nemo.speculator(state).?.head.len());
        }
    };
}

/// A small Qwen with drafts, a state after the prompt, and two to write with.
const Bench = struct {
    rig: qwen_test.Rig,
    start: *api.State,
    plain: *api.State,
    drafted: *api.State,
    want: Result = .{},
    got: Result = .{},

    fn init(self: *Bench) !void {
        self.* = .{ .rig = undefined, .start = undefined, .plain = undefined, .drafted = undefined };
        try self.rig.initWith(0, 2, 4, 4);
        errdefer self.rig.deinit();
        const e = self.rig.qwen.interface();
        self.start = try e.create(gpa, qwen_test.limit);
        errdefer e.destroy(gpa, self.start);
        try e.prefill(self.start, &start_ids);
        self.plain = try e.create(gpa, qwen_test.limit);
        errdefer e.destroy(gpa, self.plain);
        self.drafted = try e.create(gpa, qwen_test.limit);
    }

    fn deinit(self: *Bench) void {
        const e = self.rig.qwen.interface();
        for ([_]*api.State{ self.start, self.plain, self.drafted }) |state| e.destroy(gpa, state);
        self.rig.deinit();
        self.want.deinit();
        self.got.deinit();
    }

    /// Writes the answer with and without drafts and compares them, also how far the states went.
    fn both(self: *Bench, wish: Wish) !void {
        const e = self.rig.qwen.interface();
        try e.copy(self.plain, self.start);
        try answer(e, self.plain, &start_ids, wish, false, &self.want);
        try e.copy(self.drafted, self.start);
        try answer(e, self.drafted, &start_ids, wish, true, &self.got);
        try self.want.expectEqual(&self.got);
    }
};

test "a token that ends the answer inside the drafts leaves the state where it is without them" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    var inside: usize = 0;
    for (0..4) |stop| for (0..12) |seed| {
        try bench.both(.{ .seed = seed, .stop = @intCast(stop) });
        const ids = bench.got.ids.items;
        if (!bench.got.stopped) continue;
        try testing.expectEqual(stop, ids[ids.len - 1]);
        // Neither state takes the last token.
        const at = qwen.Engine.concrete(bench.drafted).pos;
        try testing.expectEqual(qwen.Engine.concrete(bench.plain).pos, at);
        try testing.expectEqual(start_ids.len + ids.len - 1, at);
        inside += @intFromBool(ids.len > 2);
    };
    try testing.expect(inside > 10);
}

test "a budget that ends inside the drafts gives the start of the long answer" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    for (0..4) |seed| {
        try bench.both(.{ .seed = seed, .budget = 16 });
        var long: [16]u32 = undefined;
        @memcpy(&long, bench.got.ids.items);
        for (0..16) |budget| {
            try bench.both(.{ .seed = seed, .budget = budget });
            try testing.expectEqualSlices(u32, long[0..budget], bench.got.ids.items);
            try testing.expect(qwen.Engine.concrete(bench.drafted).pos <= start_ids.len + budget);
        }
    }
}

test "a forced end of a thought takes no random number, with drafts as without" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    var forced: usize = 0;
    for (0..5) |limit| for (0..8) |seed| for ([_]bool{ false, true }) |cut| {
        const thinking: Thinking.Options = .{ .marks = .{ .start = 3, .end = 1 }, .limit = @intCast(limit) };
        try bench.both(.{ .seed = seed, .cut = cut, .thinking = thinking });
        // A generator that gives one number for each token that was not forced ends in the same place.
        var prng = std.Random.DefaultPrng.init(seed);
        var thought = try thinking.begin(&start_ids, null);
        for (bench.got.ids.items, 0..) |id, i| {
            if (thought.force(i) != null) {
                try testing.expectEqual(1, id);
            } else if (cut) {
                _ = prng.random().float(f64);
            } else {
                _ = prng.random().float(f32);
            }
            thought.observe(id);
        }
        try testing.expectEqual(prng.random().int(u64), bench.got.random);
        try testing.expectEqual(thought.forced_index, bench.got.forced_index);
        forced += @intFromBool(thought.forced_index != null);
    };
    try testing.expect(forced > 20);
}

test "chats with their own sampler and seed share drafting passes and write what each writes alone" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    const e = bench.rig.qwen.interface();
    const states = [2]*api.State{ bench.plain, bench.drafted };
    const wishes = [2]Wish{ .{ .config = configs[1], .seed = 5 }, .{ .config = configs[2], .seed = 9 } };
    var want: [2]Result = .{ .{}, .{} };
    defer for (&want) |*w| w.deinit();
    for (states, wishes, &want) |state, wish, *w| {
        try e.copy(state, bench.start);
        try answer(e, state, &start_ids, wish, false, w);
        try e.copy(state, bench.start);
    }

    var prngs: [2]std.Random.DefaultPrng = undefined;
    var samplers: [2]sample.Sampler = undefined;
    var choosers: [2]Answer.Chooser = undefined;
    var got: [2]std.ArrayList(u32) = .{ .empty, .empty };
    defer for (&got) |*g| g.deinit(gpa);
    var made: usize = 0;
    defer for (samplers[0..made]) |*s| s.deinit(gpa);
    for (&prngs, &samplers, &choosers, wishes) |*prng, *sampler, *chooser, wish| {
        prng.* = .init(wish.seed);
        sampler.* = try .init(gpa, wish.config, e.info.vocab, prng.random());
        made += 1;
        chooser.* = .{ .draw = .{ .sampler = sampler } };
    }
    var asks: [2]drafts.Ask = .{ .{ .room = 0, .out = &.{} }, .{ .room = 0, .out = &.{} } };
    var shared: usize = 0;
    while (got[0].items.len < 20 or got[1].items.len < 20) {
        var tokens: [2]u32 = undefined;
        var buffers: [2][drafts.max_depth]u32 = undefined;
        for (0..2) |i| {
            const choice = asks[i].next orelse choosers[i].choose(e.logits(states[i]));
            tokens[i] = choice.token;
            try got[i].append(gpa, choice.token);
            asks[i] = .{ .room = 3, .out = &buffers[i], .judge = choosers[i].judge() };
        }
        // A window that is full ends the test before both are done.
        try e.stepDraftsBatch(&states, &tokens, &asks);
        for (0..2) |i| try got[i].appendSlice(gpa, buffers[i][0..asks[i].accepted]);
        shared += asks[0].accepted + asks[1].accepted;
    }
    for (want, got) |w, g| try testing.expectEqualSlices(u32, w.ids.items, g.items[0..20]);
    try testing.expect(shared > 4);
}

test "answers with drafts have the distribution of answers without them" {
    var bench: Bench = undefined;
    try bench.init();
    defer bench.deinit();
    const e = bench.rig.qwen.interface();
    const answers = 4000;
    const cells = 4 * 4 * 4;
    for ([_]sample.Config{ configs[1], configs[2] }) |config| {
        var counts: [2][cells]f64 = @splat(@splat(0));
        for (&counts, [_]bool{ false, true }) |*count, drafting| for (0..answers) |i| {
            // The two sides take different seeds, or equal answers would hide a wrong distribution.
            const seed = i + @as(usize, if (drafting) 1_000_000 else 0);
            try e.copy(bench.drafted, bench.start);
            try answer(e, bench.drafted, &start_ids, .{ .config = config, .seed = seed, .budget = 4 }, drafting, &bench.got);
            const ids = bench.got.ids.items;
            count[ids[1] * 16 + ids[2] * 4 + ids[3]] += 1;
        };
        var sum: f64 = 0;
        var used: f64 = 0;
        for (counts[0], counts[1]) |a, b| {
            if (a + b == 0) continue;
            sum += (a - b) * (a - b) / (a + b);
            used += 1;
        }
        // The sum has a mean of `used - 1` and a deviation of `sqrt(2 * (used - 1))`.
        try testing.expect(used > 8);
        try testing.expect(sum < used - 1 + 5 * @sqrt(2 * (used - 1)));
    }
    try testing.expect(qwenAccepted(bench.drafted) > answers / 2);
}
