//! Picking the next token from a row of logits.
//!
//! Greedy argmax is not enough for a reasoning model. On a GLM-5.3 chat turn the top two
//! candidates are `</think>` at 17.22 and `The` at 16.88, so argmax always skips the reasoning
//! block, and the answer that follows collapses into a heading or a repeated word.

const std = @import("std");

pub const Error = error{OutOfMemory};

/// Temperature zero means argmax, and then the cutoffs do nothing. A `top_k` of zero keeps the
/// whole row. `min_p` drops the tokens less likely than this share of the best one.
///
/// The nucleus and the cutoff come from the GLM model card. Its temperature of 1.0 rambles on
/// a four bit quantisation of the weights, so the default here is lower.
pub const Config = struct {
    temperature: f32 = 0.6,
    top_p: f32 = 0.95,
    top_k: usize = 40,
    min_p: f32 = 0,
};

/// The values somebody asked for. The others keep the default of the model.
pub const Override = struct {
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,

    pub fn over(self: Override, base: Config) Config {
        return .{
            .temperature = self.temperature orelse base.temperature,
            .top_p = self.top_p orelse base.top_p,
            .top_k = self.top_k orelse base.top_k,
            .min_p = self.min_p orelse base.min_p,
        };
    }
};

const Candidate = struct {
    id: u32,
    logit: f32,
};

pub const Sampler = struct {
    config: Config,
    random: std.Random,
    /// The `top_k` best candidates, or the whole row when `top_k` is zero.
    kept: []Candidate,
    probability: []f32,

    pub fn init(
        allocator: std.mem.Allocator,
        config: Config,
        vocab: usize,
        random: std.Random,
    ) Error!Sampler {
        const want = if (config.top_k == 0 or config.top_k > vocab) vocab else config.top_k;
        const kept = try allocator.alloc(Candidate, want);
        errdefer allocator.free(kept);
        return .{
            .config = config,
            .random = random,
            .kept = kept,
            .probability = try allocator.alloc(f32, want),
        };
    }

    pub fn deinit(self: *Sampler, allocator: std.mem.Allocator) void {
        allocator.free(self.probability);
        allocator.free(self.kept);
        self.* = undefined;
    }

    pub fn pick(self: *Sampler, logits: []const f32) u32 {
        if (self.config.temperature <= 0) return argmaxWide(logits);
        const whole = self.config.top_k == 0 and (self.config.top_p <= 0 or self.config.top_p >= 1);
        if (whole and self.config.min_p <= 0) {
            return drawFull(logits, self.config.temperature, self.random).token;
        }

        const kept = if (whole) self.likely(logits) else self.best(logits);
        std.mem.sortUnstable(Candidate, kept, {}, byLogitDescending);
        const nucleus = self.soften(kept);
        return self.draw(kept, nucleus);
    }

    /// Fills `kept` with the entries that `min_p` lets through, so that only those get sorted.
    fn likely(self: *Sampler, logits: []const f32) []Candidate {
        const least = logits[argmaxWide(logits)] + self.config.temperature * @log(@min(self.config.min_p, 1));
        var n: usize = 0;
        for (logits, 0..) |logit, id| {
            if (logit < least) continue;
            self.kept[n] = .{ .id = @intCast(id), .logit = logit };
            n += 1;
        }
        return self.kept[0..n];
    }

    /// Fills `kept` with the highest scoring entries of the row, in no order.
    ///
    /// Holds a worst-first heap of the size wanted, so the row is one pass and only an entry
    /// that beats the worst kept one costs anything.
    fn best(self: *Sampler, logits: []const f32) []Candidate {
        const want = @min(self.kept.len, logits.len);
        const out = self.kept[0..want];
        for (out, 0..) |*slot, i| slot.* = .{ .id = @intCast(i), .logit = logits[i] };

        const heap: Heap = .{ .items = out };
        heap.build();
        for (logits[want..], want..) |logit, id| {
            if (logit <= out[0].logit) continue;
            out[0] = .{ .id = @intCast(id), .logit = logit };
            heap.sink(0);
        }
        return out;
    }

    /// Softens the kept logits into probabilities and returns the ones inside the nucleus,
    /// which are the leading entries of a descending row. They sum to `top_p` or a little
    /// over, not to one.
    fn soften(self: *Sampler, kept: []const Candidate) []f32 {
        const out = self.probability[0..kept.len];
        const top = kept[0].logit;

        var total: f32 = 0;
        for (out, kept) |*value, candidate| {
            value.* = @exp((candidate.logit - top) / self.config.temperature);
            total += value.*;
        }

        const least = @min(self.config.min_p, 1) / total;
        var running: f32 = 0;
        for (out, 0..) |*value, i| {
            value.* /= total;
            if (i > 0 and value.* < least) return out[0..i];
            running += value.*;
            if (self.config.top_p > 0 and running >= self.config.top_p) return out[0 .. i + 1];
        }
        return out;
    }

    fn draw(self: *Sampler, kept: []const Candidate, nucleus: []const f32) u32 {
        var target = self.random.float(f32) * sum(nucleus);
        for (nucleus, 0..) |value, i| {
            target -= value;
            if (target <= 0) return kept[i].id;
        }
        return kept[nucleus.len - 1].id;
    }
};

fn sum(values: []const f32) f32 {
    var total: f32 = 0;
    for (values) |value| total += value;
    return total;
}

fn byLogitDescending(_: void, a: Candidate, b: Candidate) bool {
    return a.logit > b.logit;
}

pub fn argmax(logits: []const f32) u32 {
    var best: u32 = 0;
    for (logits, 0..) |logit, i| {
        if (logit > logits[best]) best = @intCast(i);
    }
    return best;
}

/// The same index as `argmax`, found with vector compares. The first of equal maxima wins.
pub fn argmaxWide(logits: []const f32) u32 {
    const Vec = @Vector(lanes, f32);
    var top: f32 = logits[0];
    var i: usize = 0;
    if (logits.len >= lanes) {
        var acc: Vec = logits[0..lanes].*;
        i = lanes;
        while (i + lanes <= logits.len) : (i += lanes) acc = @max(acc, @as(Vec, logits[i..][0..lanes].*));
        top = @reduce(.Max, acc);
    }
    while (i < logits.len) : (i += 1) top = @max(top, logits[i]);

    const want: Vec = @splat(top);
    i = 0;
    while (i + lanes <= logits.len) : (i += lanes) {
        const hit = @as(Vec, logits[i..][0..lanes].*) == want;
        if (@reduce(.Or, hit)) break;
    }
    while (i < logits.len and logits[i] != top) i += 1;
    return @intCast(@min(i, logits.len - 1));
}

/// A binary heap with the smallest logit on top, so the worst kept candidate is the one a new
/// one has to beat.
const Heap = struct {
    items: []Candidate,

    fn build(self: Heap) void {
        var i = self.items.len / 2;
        while (i > 0) {
            i -= 1;
            self.sink(i);
        }
    }

    fn sink(self: Heap, from: usize) void {
        var parent = from;
        while (true) {
            const left = parent * 2 + 1;
            if (left >= self.items.len) return;
            const right = left + 1;

            var smallest = left;
            if (right < self.items.len and self.items[right].logit < self.items[left].logit) {
                smallest = right;
            }
            if (self.items[parent].logit <= self.items[smallest].logit) return;

            std.mem.swap(Candidate, &self.items[parent], &self.items[smallest]);
            parent = smallest;
        }
    }
};

pub const Drawn = struct {
    token: u32,
    /// Natural log probability of `token` under the softmax of `logits / temperature`.
    logprob: f32,
    /// The same among the tokens that the cutoff left. Zero for a token that was not drawn.
    cut_logprob: f32 = 0,
};

/// Draws from the whole softmax of `logits / temperature` in index order, with no sort. A
/// zero temperature returns the argmax scored at temperature one. The same generator state
/// gives the same token.
pub fn drawFull(logits: []const f32, temperature: f32, random: std.Random) Drawn {
    return drawCut(logits, temperature, 0, random);
}

const lanes = 8;
const Wide = @Vector(lanes, f32);

/// `@exp` for values that are not above zero. The compiler has no vector form of it.
fn expWide(value: Wide) Wide {
    // Below this the result has no weight in a sum with one. The bound also replaces a NaN.
    const x = @max(value, @as(Wide, @splat(-80)));
    const n = @round(x * @as(Wide, @splat(std.math.log2e)));
    const high: Wide = @splat(-0.693145751953125);
    const low: Wide = @splat(-1.42860682030941723212e-6);
    const r = @mulAdd(Wide, n, low, @mulAdd(Wide, n, high, x));

    var y: Wide = @splat(taylor[taylor.len - 1]);
    var i = taylor.len - 1;
    while (i > 0) {
        i -= 1;
        y = @mulAdd(Wide, y, r, @splat(taylor[i]));
    }
    const exponent: @Vector(lanes, i32) = @intFromFloat(n);
    const power: Wide = @bitCast((exponent + @as(@Vector(lanes, i32), @splat(127))) << @splat(23));
    return y * power;
}

/// One over the factorial of the index.
const taylor = blk: {
    var out: [8]f32 = undefined;
    out[0] = 1;
    for (out[1..], 1..) |*c, i| c.* = out[i - 1] / @as(f32, @floatFromInt(i));
    break :blk out;
};

/// The softmax weights of a row, relative to the best entry and summed in blocks.
const Weights = struct {
    logits: []const f32,
    temperature: f64,
    scale: f32,
    best: u32,
    block: usize,
    sums: [max_blocks]f64 = undefined,
    total: f64 = 0,
    kept: f64 = 0,
    least: f32,

    const max_blocks = 256;

    fn init(logits: []const f32, temperature: f32, min_p: f32) Weights {
        const block = std.mem.alignForward(usize, @max(1024, std.math.divCeil(usize, logits.len, max_blocks) catch unreachable), lanes);
        var w: Weights = .{
            .logits = logits,
            .temperature = if (temperature > 0) temperature else 1.0,
            // An infinite scale would turn the best entry into a NaN.
            .scale = @floatCast(@min(1 / @as(f64, if (temperature > 0) temperature else 1.0), 1e30)),
            .best = argmaxWide(logits),
            .block = block,
            .least = @min(min_p, 1),
        };
        var at: usize = 0;
        while (at < logits.len) : (at += block) {
            var all: Wide = @splat(0);
            var some: Wide = @splat(0);
            var i = at;
            while (i < @min(at + block, logits.len)) : (i += lanes) {
                const weight = w.eight(i);
                all += weight;
                some += w.cut(weight);
            }
            w.total += @reduce(.Add, all);
            w.sums[at / block] = @reduce(.Add, some);
            w.kept += w.sums[at / block];
        }
        return w;
    }

    /// The weights from `at`. Lanes after the end of the row are zero.
    fn eight(w: *const Weights, at: usize) Wide {
        const left = w.logits.len - at;
        var values: Wide = undefined;
        if (left >= lanes) {
            values = w.logits[at..][0..lanes].*;
        } else {
            var tail: [lanes]f32 = @splat(0);
            @memcpy(tail[0..left], w.logits[at..]);
            values = tail;
        }
        const top: Wide = @splat(w.logits[w.best]);
        const weight = expWide((values - top) * @as(Wide, @splat(w.scale)));
        if (left >= lanes) return weight;
        const index: @Vector(lanes, usize) = std.simd.iota(usize, lanes);
        return @select(f32, index < @as(@Vector(lanes, usize), @splat(left)), weight, @as(Wide, @splat(0)));
    }

    fn cut(w: *const Weights, weight: Wide) Wide {
        return @select(f32, weight >= @as(Wide, @splat(w.least)), weight, @as(Wide, @splat(0)));
    }

    /// The entry where the running sum of the kept weights passes `share` of them.
    fn find(w: *const Weights, share: f64) u32 {
        var target = share * w.kept;
        var token = w.best;
        const blocks = std.math.divCeil(usize, w.logits.len, w.block) catch unreachable;
        for (w.sums[0..blocks], 0..) |sum_, b| {
            if (target >= sum_) {
                target -= sum_;
                continue;
            }
            var i = b * w.block;
            while (i < @min((b + 1) * w.block, w.logits.len)) : (i += lanes) {
                const weights: [lanes]f32 = w.cut(w.eight(i));
                for (weights, i..) |weight, id| {
                    if (weight == 0) continue;
                    token = @intCast(id);
                    target -= weight;
                    if (target < 0) return token;
                }
            }
            // Only rounding gets here, and the last entry of the block is the nearest one.
            return token;
        }
        return token;
    }

    fn score(w: *const Weights, token: u32, sum_: f64) f32 {
        const top: f64 = w.logits[w.best];
        return @floatCast((@as(f64, w.logits[token]) - top) / w.temperature - @log(sum_));
    }
};

/// Natural log probability of `token` under the softmax of `logits / temperature`. A zero
/// temperature scores under temperature one.
pub fn logProb(logits: []const f32, token: u32, temperature: f32) f32 {
    const w: Weights = .init(logits, temperature, 0);
    return w.score(token, w.total);
}

/// As `drawFull`, but only from the tokens that are at least `min_p` times as likely as the best
/// one. A `min_p` of zero takes them all and draws exactly what `drawFull` draws.
pub fn drawCut(logits: []const f32, temperature: f32, min_p: f32, random: std.Random) Drawn {
    const w: Weights = .init(logits, temperature, min_p);
    const token = if (temperature <= 0) w.best else w.find(random.float(f64));
    return .{ .token = token, .logprob = w.score(token, w.total), .cut_logprob = w.score(token, w.kept) };
}

test "full draw matches a four token distribution" {
    const logits = [_]f32{ 0, @log(2.0), @log(3.0), @log(4.0) };
    var prng = std.Random.DefaultPrng.init(7);
    var counts: [4]usize = @splat(0);
    for (0..20000) |_| counts[drawFull(&logits, 1.0, prng.random()).token] += 1;
    const want = [_]f64{ 0.1, 0.2, 0.3, 0.4 };
    for (counts, want) |got, p| {
        try std.testing.expectApproxEqAbs(p, @as(f64, @floatFromInt(got)) / 20000.0, 0.02);
    }
}

test "full draw logprob is the log of the softmax probability" {
    const logits = [_]f32{ 0, @log(2.0), @log(3.0), @log(4.0) };
    var prng = std.Random.DefaultPrng.init(1);
    for (0..50) |_| {
        const d = drawFull(&logits, 1.0, prng.random());
        const p = @exp(@as(f64, logits[d.token])) / 10.0;
        try std.testing.expectApproxEqAbs(@log(p), @as(f64, d.logprob), 1e-5);
    }
    const hot = drawFull(&logits, 0.5, prng.random());
    const scaled = @exp(@as(f64, logits[hot.token]) / 0.5) / (1.0 + 4.0 + 9.0 + 16.0);
    try std.testing.expectApproxEqAbs(@log(scaled), @as(f64, hot.logprob), 1e-5);
}

test "full draw repeats for a seed and is argmax at temperature zero" {
    const logits = [_]f32{ 1, 3, 2, 0 };
    var a = std.Random.DefaultPrng.init(42);
    var b = std.Random.DefaultPrng.init(42);
    for (0..100) |_| {
        try std.testing.expectEqual(drawFull(&logits, 1.0, a.random()).token, drawFull(&logits, 1.0, b.random()).token);
    }
    const greedy = drawFull(&logits, 0, a.random());
    try std.testing.expectEqual(@as(u32, 1), greedy.token);
    try std.testing.expect(greedy.logprob < 0);
}

test "wide argmax returns the index that drawFull picks at temperature zero" {
    var prng = std.Random.DefaultPrng.init(3);
    const random = prng.random();
    var logits: [29]f32 = undefined;
    for (&logits) |*l| l.* = random.float(f32);

    // A tie between two lanes of different vectors, the first one wins.
    logits[5] = 2;
    logits[20] = 2;
    try std.testing.expectEqual(drawFull(&logits, 0, random).token, argmaxWide(&logits));
    try std.testing.expectEqual(@as(u32, 5), argmaxWide(&logits));

    // The maximum sits in the last partial vector.
    logits[5] = 0.5;
    logits[20] = 0.5;
    logits[28] = 3;
    try std.testing.expectEqual(drawFull(&logits, 0, random).token, argmaxWide(&logits));
    try std.testing.expectEqual(@as(u32, 28), argmaxWide(&logits));

    // Fewer values than one vector.
    try std.testing.expectEqual(@as(u32, 1), argmaxWide(&.{ 1, 4, 4 }));
    for (0..logits.len) |n| {
        const len = n + 1;
        for (logits[0..len]) |*l| l.* = @floatFromInt(random.uintLessThan(u8, 4));
        try std.testing.expectEqual(argmax(logits[0..len]), argmaxWide(logits[0..len]));
    }
}

test "min p keeps the tokens near the best one, with and without the other cutoffs" {
    const logits = [_]f32{ @log(4.0), @log(100.0), @log(6.0), @log(50.0) };
    var prng = std.Random.DefaultPrng.init(5);
    for ([_]Config{
        .{ .temperature = 1, .top_p = 1, .top_k = 0, .min_p = 0.05 },
        .{ .temperature = 1, .top_p = 0.9999, .top_k = 0, .min_p = 0.05 },
        .{ .temperature = 1, .top_p = 1, .top_k = 4, .min_p = 0.05 },
    }) |config| {
        var sampler = try Sampler.init(std.testing.allocator, config, logits.len, prng.random());
        defer sampler.deinit(std.testing.allocator);
        var counts: [4]usize = @splat(0);
        for (0..20000) |_| counts[sampler.pick(&logits)] += 1;
        try std.testing.expectEqual(0, counts[0]);
        for ([_]f64{ 100, 6, 50 }, [_]usize{ 1, 2, 3 }) |weight, id| {
            try std.testing.expectApproxEqAbs(weight / 156, @as(f64, @floatFromInt(counts[id])) / 20000, 0.02);
        }
    }
}

test "an override changes only what it names" {
    const base: Config = .{ .temperature = 1, .top_p = 1, .top_k = 0, .min_p = 0.005 };
    try std.testing.expectEqualDeep(base, (Override{}).over(base));
    try std.testing.expectEqualDeep(
        Config{ .temperature = 0, .top_p = 1, .top_k = 0, .min_p = 0 },
        (Override{ .temperature = 0, .min_p = 0 }).over(base),
    );
}

test "a cut draw leaves out unlikely tokens and scores the rest among themselves" {
    const logits = [_]f32{ @log(1.0), @log(60.0), @log(9.0), @log(30.0) };
    var prng = std.Random.DefaultPrng.init(9);
    var counts: [4]usize = @splat(0);
    for (0..20000) |_| {
        const d = drawCut(&logits, 1, 0.1, prng.random());
        counts[d.token] += 1;
        const weight = @exp(@as(f64, logits[d.token]));
        try std.testing.expectApproxEqAbs(@log(weight / 100), @as(f64, d.logprob), 1e-5);
        try std.testing.expectApproxEqAbs(@log(weight / 99), @as(f64, d.cut_logprob), 1e-5);
    }
    try std.testing.expectEqual(0, counts[0]);
    for ([_]f64{ 60, 9, 30 }, counts[1..]) |weight, n| try std.testing.expectApproxEqAbs(weight / 99, @as(f64, @floatFromInt(n)) / 20000, 0.02);

    // Without a cutoff the token and both scores are those of the whole softmax.
    var other = prng;
    for (0..100) |_| {
        const d = drawCut(&logits, 0.7, 0, prng.random());
        try std.testing.expectEqualDeep(drawFull(&logits, 0.7, other.random()), d);
        try std.testing.expectEqual(d.logprob, d.cut_logprob);
    }
}

test "wide exp is the scalar one to seven digits" {
    var prng = std.Random.DefaultPrng.init(2);
    for (0..2000) |_| {
        var x: [lanes]f32 = undefined;
        for (&x) |*v| v.* = -prng.random().float(f32) * 60;
        const got: [lanes]f32 = expWide(x);
        for (x, got) |v, y| try std.testing.expectApproxEqRel(@exp(v), y, 3e-7);
    }
    const edge: [lanes]f32 = expWide(.{ 0, -0.0, -1e-30, -80, -1e9, -std.math.inf(f32), std.math.nan(f32), -1 });
    try std.testing.expectEqual(1, edge[0]);
    for (edge) |y| try std.testing.expect(y >= 0 and y <= 1);
}

test "a draw picks the token of a plain running sum, over blocks and partial vectors" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(11);
    const random = prng.random();
    for ([_]usize{ 1, 7, 8, 1023, 1024, 1029, 5000, 300_001 }) |len| {
        const logits = try allocator.alloc(f32, len);
        defer allocator.free(logits);
        for (logits) |*l| l.* = random.floatNorm(f32) * 3;
        for ([_]f32{ 0, 0.01 }) |min_p| for (0..4) |_| {
            var same = prng;
            const got = drawCut(logits, 0.8, min_p, random);

            const top: f64 = logits[argmax(logits)];
            var total: f64 = 0;
            var kept: f64 = 0;
            for (logits) |l| {
                const weight = @exp((@as(f64, l) - top) / @as(f64, @as(f32, 0.8)));
                total += weight;
                if (weight >= min_p) kept += weight;
            }
            var target = same.random().float(f64) * kept;
            const token = for (logits, 0..) |l, i| {
                const weight = @exp((@as(f64, l) - top) / @as(f64, @as(f32, 0.8)));
                if (weight < min_p) continue;
                target -= weight;
                if (target < 0) break i;
            } else unreachable;
            try std.testing.expectEqual(token, got.token);
            const score = (@as(f64, logits[token]) - top) / @as(f64, @as(f32, 0.8));
            try std.testing.expectApproxEqAbs(score - @log(total), @as(f64, got.logprob), 1e-5);
            try std.testing.expectApproxEqAbs(score - @log(kept), @as(f64, got.cut_logprob), 1e-5);
            try std.testing.expectEqual(got.logprob, logProb(logits, got.token, 0.8));
        };
    }
}

test "log probability matches a hand softmax" {
    try std.testing.expectApproxEqAbs(@log(0.25), logProb(&.{ 0, 0, 0, 0 }, 2, 1.0), 1e-6);
    const p = @exp(@as(f64, 1)) / (@exp(@as(f64, 1)) + 1);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast(@log(p))), logProb(&.{ 1, 0 }, 0, 1.0), 1e-6);
}

test "a tiny temperature draws the best token" {
    var prng = std.Random.DefaultPrng.init(4);
    for ([_]f32{ 1e-3, 1e-20, std.math.floatTrueMin(f32) }) |t| for (0..50) |_| {
        const d = drawFull(&.{ 1, 3, 2, 0 }, t, prng.random());
        try std.testing.expectEqual(1, d.token);
        try std.testing.expectEqual(0, d.logprob);
    };
}
