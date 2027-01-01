//! The parts of decoding with drafts that the models share.
//!
//! A drafting head proposes its most likely tokens, and one pass of the model scores all of them.
//! The judge of the answer then draws each token from the scores of the model, in order and with
//! one draw for each token, as it does without drafts. A draft stays when the judge draws the same
//! token. So the same scores and the same seed give the same answer with and without drafts.

const std = @import("std");
const Context = @import("Context.zig").Context;
const sample = @import("sample.zig");
const vector = @import("vector.zig");

/// The most drafts that one state takes in one pass.
pub const max_depth = 8;

/// The next token of an answer. With `ends` nothing follows it, so no state takes it.
pub const Choice = struct { token: u32, ends: bool = false };

/// Chooses the tokens of one answer. An engine calls it from any thread, but never twice at once.
pub const Judge = struct {
    ptr: *anyopaque,
    call: *const fn (ptr: *anyopaque, scores: []const f32) Choice,

    /// The most likely token each time.
    pub const greedy: Judge = .{ .ptr = undefined, .call = best };

    fn best(_: *anyopaque, scores: []const f32) Choice {
        return .{ .token = sample.argmaxWide(scores) };
    }

    pub fn choose(self: Judge, scores: []const f32) Choice {
        return self.call(self.ptr, scores);
    }
};

/// What one state asks of a pass with drafts, and what the pass gave it.
pub const Ask = struct {
    /// The most drafts to try.
    room: usize,
    /// Takes the drafts, so it needs `room` entries.
    out: []u32,
    judge: Judge = .greedy,
    /// The drafts `out[0..accepted]` are in the state, and the scores of the state follow them.
    accepted: usize = 0,
    /// What the judge chose in place of the first draft that it did not accept. Null when it
    /// accepted them all, and then it has not seen the scores of the state.
    next: ?Choice = null,

    /// Checks `out[0..count]`. Row `i` holds the scores that draft `i` has to agree with.
    pub fn settle(self: *Ask, count: usize, rows: []const []f32) void {
        self.accepted = 0;
        self.next = null;
        for (self.out[0..count], rows[0..count]) |draft, row| {
            const choice = self.judge.choose(row);
            if (choice.ends or choice.token != draft) {
                self.next = choice;
                return;
            }
            self.accepted += 1;
        }
    }
};

/// The softmax of the best score.
pub fn certainty(exec: *const Context, scores: []const f32, best: f32) f32 {
    const piece = 16384;
    const Vec = vector.Vec;
    const Sum = struct {
        scores: []const f32,
        best: f32,
        parts: [64]f32 = @splat(0),

        fn range(ctx: *anyopaque, first: usize, last: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            for (first..last) |p| {
                const part = self.scores[p * piece .. @min((p + 1) * piece, self.scores.len)];
                const top: Vec = @splat(self.best);
                var sum: Vec = @splat(0);
                var i: usize = 0;
                while (i + vector.lanes <= part.len) : (i += vector.lanes) sum += vector.exp(@as(Vec, part[i..][0..vector.lanes].*) - top);
                var total = @reduce(.Add, sum);
                while (i < part.len) : (i += 1) total += @exp(part[i] - self.best);
                self.parts[p] = total;
            }
        }
    };
    var work: Sum = .{ .scores = scores, .best = best };
    const count = std.math.divCeil(usize, scores.len, piece) catch unreachable;
    std.debug.assert(count <= work.parts.len);
    exec.run(count, count, &work, Sum.range);
    var total: f32 = 0;
    for (work.parts[0..count]) |p| total += p;
    return 1 / total;
}

/// The running times of the passes of one engine, where a newer pass counts more.
pub const Costs = struct {
    /// Sums for a straight line through the time of a pass over its rows.
    weight: f64 = 0,
    rows: f64 = 0,
    time: f64 = 0,
    rows_rows: f64 = 0,
    rows_time: f64 = 0,
    drafts: f64 = 0,
    draft_time: f64 = 0,
    tokens: f64 = 0,
    whole_time: f64 = 0,

    const keep = 0.95;
    /// The time of one more row as a share of a pass with one row, until the passes say more.
    const first_row = 0.2;

    pub const Pass = struct {
        rows: usize,
        /// Drafts that the head made, also those that did not go into the pass.
        drafts: usize,
        /// Tokens that the pass settled for all its states.
        tokens: usize,
        draft_ns: u64,
        /// The pass of the model and all work that is not drafting.
        pass_ns: u64,
    };

    pub const Prices = struct {
        /// The time of one more row in a pass, and of one more draft.
        row: f64,
        draft: f64,
        /// Tokens for each unit of time.
        rate: f64,
    };

    pub fn observe(self: *Costs, pass: Pass) void {
        const x: f64 = @floatFromInt(pass.rows);
        var y: f64 = @floatFromInt(@max(1, pass.pass_ns));
        // A page fault or a busy machine must not decide for many passes.
        if (self.weight > 0) y = std.math.clamp(y, self.time / self.weight / 3, self.time / self.weight * 3);
        inline for (comptime std.meta.fieldNames(Costs)) |name| @field(self, name) *= keep;
        self.weight += 1;
        self.rows += x;
        self.time += y;
        self.rows_rows += x * x;
        self.rows_time += x * y;
        self.tokens += @floatFromInt(pass.tokens);
        self.whole_time += y;
        if (pass.drafts == 0) return;
        var spent: f64 = @floatFromInt(pass.draft_ns);
        if (self.drafts > 0) spent = @min(spent, 3 * self.draft_time / self.drafts * @as(f64, @floatFromInt(pass.drafts)));
        self.drafts += @floatFromInt(pass.drafts);
        self.draft_time += spent;
        self.whole_time += spent;
    }

    pub fn prices(self: *const Costs) Prices {
        if (self.weight == 0) return .{ .row = first_row, .draft = first_row / 4.0, .rate = 1 };
        const x = self.rows / self.weight;
        const y = self.time / self.weight;
        // Passes that all have the same number of rows say nothing about one row, so the line
        // starts from a guess. More passes make the guess weigh less.
        const guess = first_row * y / (1 + first_row * (x - 1));
        const hold = 2 / self.weight;
        const spread = @max(0, self.rows_rows / self.weight - x * x);
        const both = self.rows_time / self.weight - x * y;
        const row = std.math.clamp((both + hold * guess) / (spread + hold), 0, y);
        return .{
            .row = row,
            // An engine that stops to draft gets no new times. Its price then goes back to a guess,
            // so one slow draft does not end all drafts.
            .draft = (self.draft_time + 0.1 * row / 4) / (self.drafts + 0.1),
            .rate = self.tokens / self.whole_time,
        };
    }
};

/// How often the drafts of one answer were right lately, and the drafts of its pass.
///
/// For each pass call `begin`, then `take` for each draft while `more` says so, then `finish`. A
/// null for the prices takes every draft that there is room for.
pub const Trust = struct {
    /// Drafts that the judge saw, and those it accepted, by the certainty of the head.
    seen: [bins]f64 = @splat(0),
    right: [bins]f64 = @splat(0),
    /// The chance that all drafts of this pass so far are right.
    sure: f64 = 1,
    made: usize = 0,
    /// Drafts that go into the pass. The certainty of each has its bin in `bin`.
    count: usize = 0,
    bin: [max_depth + 1]u8 = undefined,
    /// A draft that was too expensive to check. The next token says if it was right.
    missed: ?struct { token: u32, bin: u8 } = null,

    const bins = 6;
    const edges = [bins - 1]f32{ 0.3, 0.5, 0.7, 0.85, 0.95 };
    const middles = [bins]f64{ 0.15, 0.4, 0.6, 0.775, 0.9, 0.975 };
    const keep = 0.97;
    /// The certainty of the head counts as this many drafts.
    const prior = 4;
    /// Keeps a small chance for a sure draft, so an answer that stopped to draft tries it again.
    const hope = 0.5;

    fn binOf(certain: f32) u8 {
        for (edges, 0..) |edge, i| if (certain < edge) return @intCast(i);
        return bins - 1;
    }

    fn chance(self: *const Trust, bin: usize, certain: f64) f64 {
        return (self.right[bin] + prior * certain) / (self.seen[bin] + prior);
    }

    fn learn(self: *Trust, bin: u8, right: bool) void {
        self.seen[bin] += 1;
        if (right) self.right[bin] += 1;
    }

    /// Starts a pass that takes `token`.
    pub fn begin(self: *Trust, token: u32) void {
        for (&self.seen, &self.right) |*seen, *right| {
            seen.* *= keep;
            right.* *= keep;
        }
        if (self.missed) |m| self.learn(m.bin, m.token == token);
        self.missed = null;
        self.sure = 1;
        self.made = 0;
        self.count = 0;
    }

    /// Whether to make one more draft.
    pub fn more(self: *const Trust, prices: ?Costs.Prices, room: usize) bool {
        if (self.count >= @min(room, max_depth) or self.made > self.count) return false;
        const p = prices orelse return true;
        var gain = hope * @max(0, self.sure * middles[bins - 1] - p.row * p.rate);
        var all: f64 = hope;
        for (self.seen, middles, 0..) |seen, middle, bin| {
            gain += seen * @max(0, self.sure * self.chance(bin, middle) - p.row * p.rate);
            all += seen;
        }
        return gain > p.draft * p.rate * all;
    }

    /// Takes a draft that the head made. Returns whether the pass should check it.
    pub fn take(self: *Trust, prices: ?Costs.Prices, token: u32, certain: f32) bool {
        const bin = binOf(certain);
        self.made += 1;
        self.sure *= self.chance(bin, certain);
        if (prices) |p| if (self.sure < p.row * p.rate) {
            self.missed = .{ .token = token, .bin = bin };
            return false;
        };
        self.bin[self.count] = bin;
        self.count += 1;
        return true;
    }

    /// Ends the pass, of which the judge accepted the first `accepted` drafts.
    pub fn finish(self: *Trust, accepted: usize) void {
        for (self.bin[0..@min(accepted + 1, self.count)], 0..) |bin, i| self.learn(bin, i < accepted);
        // The next token follows a wrong draft, so it says nothing about the missed one.
        if (accepted < self.count) self.missed = null;
    }
};

const testing = std.testing;

const Script = struct {
    tokens: []const u32,
    stop: u32 = 99,
    at: usize = 0,

    fn call(ptr: *anyopaque, _: []const f32) Choice {
        const self: *Script = @ptrCast(@alignCast(ptr));
        defer self.at += 1;
        return .{ .token = self.tokens[self.at], .ends = self.tokens[self.at] == self.stop };
    }
};

test "a judge settles drafts in order and is asked once for each token" {
    const Case = struct { drawn: []const u32, accepted: usize, next: ?Choice, calls: usize };
    var out = [_]u32{ 4, 5, 6 };
    var row = [_]f32{0};
    const rows: [3][]f32 = @splat(&row);
    for ([_]Case{
        .{ .drawn = &.{ 4, 5, 6 }, .accepted = 3, .next = null, .calls = 3 },
        .{ .drawn = &.{ 4, 7 }, .accepted = 1, .next = .{ .token = 7 }, .calls = 2 },
        .{ .drawn = &.{1}, .accepted = 0, .next = .{ .token = 1 }, .calls = 1 },
        // The draft is right, but it ends the answer, so the state does not keep it.
        .{ .drawn = &.{ 4, 5 }, .accepted = 1, .next = .{ .token = 5, .ends = true }, .calls = 2 },
    }, 0..) |case, i| {
        var script: Script = .{ .tokens = case.drawn, .stop = if (i == 3) 5 else 99 };
        var ask: Ask = .{ .room = 3, .out = &out, .judge = .{ .ptr = &script, .call = Script.call } };
        ask.settle(3, &rows);
        try testing.expectEqual(case.accepted, ask.accepted);
        try testing.expectEqualDeep(case.next, ask.next);
        try testing.expectEqual(case.calls, script.at);
    }
}

test "the certainty of a row is the softmax of its best score, over pieces and partial vectors" {
    var prng = std.Random.DefaultPrng.init(5);
    const exec: Context = .{};
    for ([_]usize{ 1, 7, 16384, 40001 }) |len| {
        const scores = try testing.allocator.alloc(f32, len);
        defer testing.allocator.free(scores);
        var best: f32 = -100;
        for (scores) |*s| {
            s.* = prng.random().floatNorm(f32) * 4;
            best = @max(best, s.*);
        }
        var total: f64 = 0;
        for (scores) |s| total += @exp(@as(f64, s) - best);
        try testing.expectApproxEqRel(@as(f32, @floatCast(1 / total)), certainty(&exec, scores, best), 1e-4);
    }
}

fn passOf(rows: usize, drafts: usize, tokens: usize) Costs.Pass {
    // The times of four cards: 17 ms and 4 ms for each row, 1.2 ms for each draft.
    return .{ .rows = rows, .drafts = drafts, .tokens = tokens, .draft_ns = 1_200_000 * drafts, .pass_ns = 17_000_000 + 4_000_000 * rows };
}

test "the prices of a row and a draft come from the running times" {
    var costs: Costs = .{};
    try testing.expectEqual(1, costs.prices().rate);
    // Passes of one size leave the guess of a fifth.
    for (0..50) |_| costs.observe(passOf(1, 0, 1));
    try testing.expectApproxEqRel(0.2 * 21e6, costs.prices().row, 1e-6);
    for (0..60) |i| costs.observe(passOf(1 + i % 5, i % 5, 2));
    const p = costs.prices();
    try testing.expectApproxEqRel(4e6, p.row, 0.02);
    try testing.expectApproxEqRel(1.2e6, p.draft, 0.01);
    // One pass of a second moves the prices little.
    var slow = passOf(1, 0, 1);
    slow.pass_ns = 1_000_000_000;
    costs.observe(slow);
    try testing.expectApproxEqRel(costs.prices().rate, p.rate, 0.2);
}

/// Runs passes of a head that gives `certain` and is right with the chance `right`. Returns the
/// drafts and the tokens of each pass, over the last half of them.
fn play(depth: usize, certain: f32, right: f64, row_ns: u64) struct { drafts: f64, rate: f64 } {
    var prng = std.Random.DefaultPrng.init(17);
    var costs: Costs = .{};
    var trust: Trust = .{};
    var drafts: usize = 0;
    var tokens: usize = 0;
    var time: u64 = 0;
    var next: u32 = 0;
    const passes = 2000;
    for (0..passes) |i| {
        const prices = costs.prices();
        trust.begin(next);
        while (trust.more(prices, depth)) if (!trust.take(prices, 1, certain)) break;
        var accepted: usize = 0;
        while (accepted < trust.count and prng.random().float(f64) < right) accepted += 1;
        trust.finish(accepted);
        next = @intFromBool(prng.random().float(f64) < right);
        const pass: Costs.Pass = .{ .rows = trust.count + 1, .drafts = trust.made, .tokens = accepted + 1, .draft_ns = 1_200_000 * trust.made, .pass_ns = 17_000_000 + row_ns * (trust.count + 1) };
        costs.observe(pass);
        if (i < passes / 2) continue;
        drafts += trust.count;
        tokens += pass.tokens;
        time += pass.pass_ns + pass.draft_ns;
    }
    return .{ .drafts = @as(f64, @floatFromInt(drafts)) / (passes / 2), .rate = @as(f64, @floatFromInt(tokens)) / @as(f64, @floatFromInt(time)) * 1e9 };
}

test "an answer takes more drafts when they are right more often and when rows are cheap" {
    const good = play(4, 0.9, 0.9, 4_000_000);
    const fair = play(4, 0.9, 0.55, 4_000_000);
    const poor = play(4, 0.9, 0.1, 4_000_000);
    try testing.expect(good.drafts > 3.5);
    try testing.expect(fair.drafts < good.drafts - 1 and fair.drafts > poor.drafts + 0.5);
    // Poor drafts still come up now and then, or the answer could never find out that they improved.
    try testing.expect(poor.drafts < 1 and poor.drafts > 0);
    try testing.expect(play(4, 0.9, 0.55, 16_000_000).drafts < fair.drafts);
    try testing.expect(play(2, 0.9, 0.99, 4_000_000).drafts <= 2);
    // What the head says does not matter in the end, only how often it was right.
    try testing.expect(play(4, 0.4, 0.9, 4_000_000).drafts > 3);

    // No fixed number of drafts is much better than the rule.
    for ([_]f64{ 0.9, 0.55, 0.1 }, [_]f64{ good.rate, fair.rate, poor.rate }) |right, rate| {
        for (0..5) |k| {
            var tokens: f64 = 1;
            var reach: f64 = 1;
            for (0..k) |_| {
                reach *= right;
                tokens += reach;
            }
            const ms = 21 + 5.2 * @as(f64, @floatFromInt(k));
            try testing.expect(rate > 0.9 * tokens / ms * 1000);
        }
    }
}

test "one slow draft does not stop the drafts for good" {
    var costs: Costs = .{};
    var slow = passOf(2, 1, 2);
    slow.draft_ns = 2_000_000_000;
    costs.observe(slow);
    var trust: Trust = .{};
    try testing.expect(!trust.more(costs.prices(), 4));
    for (0..200) |_| costs.observe(passOf(1, 0, 1));
    try testing.expect(trust.more(costs.prices(), 4));
}

test "without prices an answer takes every draft that it has room for" {
    var trust: Trust = .{};
    trust.begin(0);
    while (trust.more(null, 3)) try testing.expect(trust.take(null, 1, 0.01));
    try testing.expectEqual(3, trust.count);
    trust.finish(1);
    // The judge saw two of the three.
    try testing.expectEqual(2, trust.seen[0]);
    try testing.expectEqual(1, trust.right[0]);
}

test "a draft that was not checked is compared with the next token" {
    const dear: Costs.Prices = .{ .row = 0.5, .draft = 0.01, .rate = 1 };
    for ([_]u32{ 7, 8 }, [_]f64{ 1, 0 }) |next, right| {
        var trust: Trust = .{};
        trust.begin(0);
        try testing.expect(trust.more(dear, 4));
        try testing.expect(!trust.take(dear, 7, 0.2));
        try testing.expect(!trust.more(dear, 4));
        trust.finish(0);
        trust.begin(next);
        try testing.expectEqual(1, trust.seen[0]);
        try testing.expectEqual(right, trust.right[0]);
    }
}
