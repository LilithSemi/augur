const std = @import("std");
const augur_weights = @import("augur-weights");
const Tensor = augur_weights.Tensor;
const latent_moe = @import("latent_moe.zig");
const Context = @import("Context.zig").Context;
const mxfp4 = @import("mxfp4_gemv.zig");
const mxfp4_int = @import("mxfp4_int.zig");
const near_experts = @import("near_experts.zig");
const ops = @import("ops.zig");
const pool_mod = @import("pool.zig");

const testing = std.testing;
const lm = latent_moe;

const latent = 64;
const hidden = 128;
const expert_count = 5;
const top_k = 3;
const shape: lm.Shape = .{
    .dim = 16,
    .experts = expert_count,
    .top_k = top_k,
    .latent = latent,
    .expert_hidden = hidden,
    .shared_hidden = 8,
    .dense_hidden = 8,
    .eps = 1e-5,
    .routed_scale = 1,
};

/// Random packed experts: nibbles are random and scales stay near one.
const Fixture = struct {
    w1: [expert_count][hidden * latent / 2]u8,
    s1: [expert_count][hidden * latent / 32]u8,
    w2: [expert_count][latent * hidden / 2]u8,
    s2: [expert_count][latent * hidden / 32]u8,
    dims_w1: [2]u64 = .{ hidden, latent / 2 },
    dims_s1: [2]u64 = .{ hidden, latent / 32 },
    dims_w2: [2]u64 = .{ latent, hidden / 2 },
    dims_s2: [2]u64 = .{ latent, hidden / 32 },

    fn init(seed: u64) Fixture {
        var self: Fixture = undefined;
        self.dims_w1 = .{ hidden, latent / 2 };
        self.dims_s1 = .{ hidden, latent / 32 };
        self.dims_w2 = .{ latent, hidden / 2 };
        self.dims_s2 = .{ latent, hidden / 32 };
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (0..expert_count) |e| {
            r.bytes(&self.w1[e]);
            r.bytes(&self.w2[e]);
            for (&self.s1[e]) |*b| b.* = 122 + r.uintLessThan(u8, 5);
            for (&self.s2[e]) |*b| b.* = 122 + r.uintLessThan(u8, 5);
        }
        return self;
    }

    fn view(ctx: *const anyopaque, e: usize, part: lm.Part) lm.Error!mxfp4.ExpertView {
        const self: *const Fixture = @ptrCast(@alignCast(ctx));
        return switch (part) {
            .w1 => .{
                .w = .{ .name = "w1", .dims = &self.dims_w1, .quant = .fp4x2, .data = &self.w1[e] },
                .scale = .{ .name = "s1", .dims = &self.dims_s1, .quant = .f8_e8m0, .data = &self.s1[e] },
            },
            .w2 => .{
                .w = .{ .name = "w2", .dims = &self.dims_w2, .quant = .fp4x2, .data = &self.w2[e] },
                .scale = .{ .name = "s2", .dims = &self.dims_s2, .quant = .f8_e8m0, .data = &self.s2[e] },
            },
        };
    }

    fn rows(ctx: *const anyopaque, e: usize, part: lm.Part, first: usize, last: usize, x: []const f32, y: []f32) lm.Error!void {
        const v = try view(ctx, e, part);
        try mxfp4.gemvRows(y, v, v.cols(), x, first, last);
    }

    fn run(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, h: []f32) lm.Error!void {
        const w1 = try view(ctx, e, .w1);
        const w2 = try view(ctx, e, .w2);
        try mxfp4.expert(&.{}, y, w1, w2, x, h, &.{});
    }

    fn experts(self: *const Fixture) lm.Experts {
        return .{ .ctx = self, .run = run, .rows = rows, .view = view };
    }
};

fn fillInput(seed: u64, x: []f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (x) |*v| v.* = prng.random().float(f32) * 2 - 1;
}

fn pick(s: *lm.State, ids: [top_k]u32) void {
    for (s.choices, ids) |*c, id| c.* = .{ .id = id, .weight = 1 };
}

fn rms(a: []const f32, b: []const f32) f64 {
    var diff: f64 = 0;
    var ref: f64 = 0;
    for (a, b) |p, q| {
        diff += (@as(f64, p) - q) * (@as(f64, p) - q);
        ref += @as(f64, p) * p;
    }
    return @sqrt(diff / ref);
}

test "integer expert math stays within three percent of the exact math" {
    const a = testing.allocator;
    const fx = try a.create(Fixture);
    defer a.destroy(fx);
    fx.* = Fixture.init(1);
    var kernels = try mxfp4_int.Kernels.init(a);
    defer kernels.deinit();

    var exact = try lm.State.alloc(a, &.{}, shape);
    defer exact.free(a);
    var int = try lm.State.alloc(a, &.{}, shape);
    defer int.free(a);
    try int.useInteger(a, &kernels);
    for (0..4) |t| {
        fillInput(100 + t, exact.latent_in);
        @memcpy(int.latent_in, exact.latent_in);
        pick(&exact, .{ 0, 2, @intCast(t + 1) });
        pick(&int, .{ 0, 2, @intCast(t + 1) });
        try lm.runExperts(&.{}, &exact, fx.experts());
        try lm.runExperts(&.{}, &int, fx.experts());
        try testing.expect(rms(exact.expert_out, int.expert_out) < 0.03);
        try testing.expect(rms(exact.expert_out, int.expert_out) > 0);
    }
}

test "integer expert math does not change a bit with the split width" {
    const a = testing.allocator;
    const fx = try a.create(Fixture);
    defer a.destroy(fx);
    fx.* = Fixture.init(2);
    var kernels = try mxfp4_int.Kernels.init(a);
    defer kernels.deinit();
    const p = try pool_mod.Pool.init(a, 5);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    var s = try lm.State.alloc(a, &exec, shape);
    defer s.free(a);
    try s.useInteger(a, &kernels);
    fillInput(7, s.latent_in);
    pick(&s, .{ 1, 3, 4 });
    s.expert_ways = 1;
    try lm.runExperts(&exec, &s, fx.experts());
    const want = try a.dupe(f32, s.expert_out);
    defer a.free(want);
    for ([_]usize{ 2, 3, 4, 6, 32, 40 }) |ways| {
        s.expert_ways = ways;
        @memset(s.expert_out, 0);
        try lm.runExperts(&exec, &s, fx.experts());
        try testing.expectEqualSlices(f32, want, s.expert_out);
    }
}

test "integer expert math for a run of tokens equals each token alone, bit for bit" {
    const a = testing.allocator;
    const fx = try a.create(Fixture);
    defer a.destroy(fx);
    fx.* = Fixture.init(3);
    var kernels = try mxfp4_int.Kernels.init(a);
    defer kernels.deinit();
    const p = try pool_mod.Pool.init(a, 5);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    const picks = [_][top_k]u32{ .{ 0, 2, 4 }, .{ 2, 1, 0 }, .{ 0, 2, 3 }, .{ 4, 3, 2 } };
    var single = try lm.State.alloc(a, &exec, shape);
    defer single.free(a);
    try single.useInteger(a, &kernels);
    var inputs: [4][latent]f32 = undefined;
    var want: [4][top_k * latent]f32 = undefined;
    for (0..4) |t| {
        fillInput(20 + t, &inputs[t]);
        @memcpy(single.latent_in, &inputs[t]);
        pick(&single, picks[t]);
        try lm.runExperts(&exec, &single, fx.experts());
        @memcpy(&want[t], single.expert_out);
    }

    var batch = try lm.Batch.alloc(a, shape, 4);
    defer batch.free(a);
    try batch.useInteger(a, shape);
    var s = try lm.State.alloc(a, &exec, shape);
    defer s.free(a);
    try s.useInteger(a, &kernels);
    for (1..5) |n| {
        var latents: [4][]const f32 = undefined;
        var choices: [4][]const ops.Choice = undefined;
        for (0..n) |t| {
            latents[t] = &inputs[t];
            for (batch.choices[t], picks[t]) |*c, id| c.* = .{ .id = id, .weight = 1 };
            choices[t] = batch.choices[t];
            @memset(batch.expert_out[t], 0);
        }
        try lm.runIntegerExperts(&exec, &s, &batch.integer, fx.experts(), latents[0..n], choices[0..n], batch.expert_out[0..n], null);
        for (0..n) |t| try testing.expectEqualSlices(f32, &want[t], batch.expert_out[t]);
    }
}

test "integer expert math groups a long block and runs the caller task once" {
    const a = testing.allocator;
    const fx = try a.create(Fixture);
    defer a.destroy(fx);
    fx.* = Fixture.init(3);
    var kernels = try mxfp4_int.Kernels.init(a);
    defer kernels.deinit();
    const p = try pool_mod.Pool.init(a, 5);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    const n = 48;
    const picks = [_][top_k]u32{ .{ 0, 2, 4 }, .{ 2, 1, 0 }, .{ 0, 2, 3 }, .{ 4, 3, 2 }, .{ 1, 3, 4 } };
    var s = try lm.State.alloc(a, &exec, shape);
    defer s.free(a);
    try s.useInteger(a, &kernels);
    const inputs = try a.alloc([latent]f32, n);
    defer a.free(inputs);
    const want = try a.alloc([top_k * latent]f32, n);
    defer a.free(want);
    const got = try a.alloc([top_k * latent]f32, n);
    defer a.free(got);
    var kept: [n][top_k]ops.Choice = undefined;
    var latents: [n][]const f32 = undefined;
    var choices: [n][]const ops.Choice = undefined;
    var outs: [n][]f32 = undefined;
    for (0..n) |t| {
        fillInput(20 + t, &inputs[t]);
        @memcpy(s.latent_in, &inputs[t]);
        pick(&s, picks[t % picks.len]);
        try lm.runExperts(&exec, &s, fx.experts());
        @memcpy(&want[t], s.expert_out);
        for (&kept[t], picks[t % picks.len]) |*c, id| c.* = .{ .id = id, .weight = 1 };
        latents[t] = &inputs[t];
        choices[t] = &kept[t];
        outs[t] = &got[t];
    }
    const Count = struct {
        fn run(ctx: *anyopaque) void {
            const calls: *usize = @ptrCast(@alignCast(ctx));
            calls.* += 1;
        }
    };
    var calls: usize = 0;
    var scratch = try lm.IntegerScratch.alloc(a, shape, n);
    defer scratch.free(a);
    try lm.runIntegerExperts(&exec, &s, &scratch, fx.experts(), &latents, &choices, &outs, .{ .ctx = &calls, .run = Count.run });
    try testing.expectEqual(1, calls);
    for (want, got) |*x, *y| try testing.expectEqualSlices(f32, x, y);
}

test "copies of the experts for work groups of unequal size agree with the packed matrices" {
    const a = testing.allocator;
    const layers = try a.create([2]Fixture);
    defer a.destroy(layers);
    layers.* = .{ Fixture.init(5), Fixture.init(6) };
    const Source = struct {
        fn view(ctx: *const anyopaque, layer: usize, e: usize, part: lm.Part) lm.Error!mxfp4.ExpertView {
            const all: *const [2]Fixture = @ptrCast(@alignCast(ctx));
            return Fixture.view(&all[layer], e, part);
        }
    };
    var kernels = try mxfp4_int.Kernels.init(a);
    defer kernels.deinit();
    const p = try pool_mod.Pool.init(a, 5);
    defer p.deinit(a);
    const exec: Context = .{ .pool = p, .ways = p.slots() };
    var node: u32 = 0;
    if (augur_weights.numa.Nodes.allowed()) |nodes| while (!nodes.contains(node)) : (node += 1) {};

    var s = try lm.State.alloc(a, &exec, shape);
    defer s.free(a);
    try s.useInteger(a, &kernels);
    fillInput(9, s.latent_in);
    pick(&s, .{ 4, 0, 3 });
    // The copies give one result, whatever the groups are.
    var first_copy: [2][top_k * latent]f32 = undefined;
    const counts = [_][]const usize{ &.{6}, &.{ 3, 3 }, &.{ 1, 3, 2 }, &.{ 5, 0, 1 } };
    for (counts, 0..) |sizes, turn| {
        var groups: [3]pool_mod.WorkGroup = undefined;
        var first: usize = 0;
        for (groups[0..sizes.len], sizes) |*g, n| {
            g.* = .{ .node = node, .cores = @splat(0), .first = first, .count = n };
            first += n;
        }
        var near = try near_experts.Near.init(a, testing.io, &exec, groups[0..sizes.len], .{
            .ctx = layers,
            .layers = 2,
            .experts = expert_count,
            .latent = latent,
            .hidden = hidden,
            .view = Source.view,
        });
        defer near.deinit();
        for (layers, 0..) |*fx, layer| {
            try lm.runExperts(&exec, &s, fx.experts());
            const want = try a.dupe(f32, s.expert_out);
            defer a.free(want);
            @memset(s.expert_out, 0);
            var experts = fx.experts();
            experts.near = &near;
            experts.layer = layer;
            try lm.runExperts(&exec, &s, experts);
            try testing.expect(rms(want, s.expert_out) < 1e-6);
            if (turn == 0) @memcpy(&first_copy[layer], s.expert_out);
            try testing.expectEqualSlices(f32, &first_copy[layer], s.expert_out);

            // A run of tokens takes the kernels for two, three and four inputs.
            const n = 9;
            var scratch = try lm.IntegerScratch.alloc(a, shape, n);
            defer scratch.free(a);
            for ([_]usize{ 2, 3, 4, n }) |count| {
                var got: [n][top_k * latent]f32 = undefined;
                var outs: [n][]f32 = undefined;
                for (&outs, &got) |*o, *g| o.* = g;
                const latents: [n][]const f32 = @splat(s.latent_in);
                const choices: [n][]const ops.Choice = @splat(s.choices);
                try lm.runIntegerExperts(&exec, &s, &scratch, experts, latents[0..count], choices[0..count], outs[0..count], null);
                for (got[0..count]) |*g| try testing.expectEqualSlices(f32, &first_copy[layer], g);
            }
        }
    }
}

test "interleaved rows agree with the packed rows for the smallest and largest scales" {
    const a = testing.allocator;
    var kernels = try mxfp4_int.Kernels.init(a);
    defer kernels.deinit();
    const blocks = 3;
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    for ([_]u8{ 1, 2, 127, 128, 200 }) |low| {
        var w: [4 * blocks * 16]u8 = undefined;
        var e: [4 * blocks]u8 = undefined;
        var wi: [w.len]u8 = undefined;
        var ei: [e.len]u8 = undefined;
        r.bytes(&w);
        for (&e) |*b| b.* = low + r.uintLessThan(u8, 3);
        mxfp4_int.interleave(&wi, &ei, &w, &e, blocks);
        var q: [blocks * 32]i8 = undefined;
        for (&q) |*v| v.* = r.intRangeAtMost(i8, -127, 127);
        const d: [blocks]f32 = .{ 1, 0.5, 3 };
        var want: [4]f32 = undefined;
        var got: [4]f32 = undefined;
        kernels.dot.call(&w, &e, &q, &d, blocks, &mxfp4_int.table, &mxfp4_int.scales, &want);
        const act = mxfp4_int.Activations(1){ .q = .{&q}, .d = .{&d}, .out = .{&got}, .blocks = blocks };
        kernels.quad[0].call(&wi, &ei, &act, &mxfp4_int.table, &mxfp4_int.widen);
        const size = 1e5 * @exp2(@as(f32, @floatFromInt(low)) - 126);
        for (want, got) |x, y| try testing.expectApproxEqAbs(x, y, 1e-6 * size);

        @memset(&ei, 0);
        kernels.quad[0].call(&wi, &ei, &act, &mxfp4_int.table, &mxfp4_int.widen);
        for (got) |y| try testing.expectEqual(0, y);
    }
}
