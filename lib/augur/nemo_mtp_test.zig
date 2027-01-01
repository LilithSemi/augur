const std = @import("std");
const augur_weights = @import("augur-weights");
const Tensor = augur_weights.Tensor;
const Context = @import("Context.zig").Context;
const latent_moe = @import("latent_moe.zig");
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const nemo_mtp = @import("nemo_mtp.zig");
const nemo_spec = @import("nemo_spec.zig");
const drafts = @import("drafts.zig");
const sample = @import("sample.zig");
const base = @import("nemo_test.zig");
const quant_test = @import("nemo_quant_test.zig");

const testing = std.testing;

const prefix = [_]u32{ 3, 7, 1, 9, 4, 2 };
const window = [_]u32{ 5, 8, 0, 6 };
const probes = [_]u32{ 2, 10, 5 };

/// Runs a batch of `n` tokens and keeps `k` of them. The logits of every token, the readout
/// and the state that follows must equal what single token passes give, bit for bit.
fn expectBatchMatches(gpa: std.mem.Allocator, exec: *const Context, m: anytype, n: usize, k: usize) !void {
    var whole = try m.alloc(gpa, exec);
    defer whole.free();
    var kept = try m.alloc(gpa, exec);
    defer kept.free();
    var batched = try m.alloc(gpa, exec);
    defer batched.free();
    for (prefix) |token| {
        _ = try nemo.forward(&whole, &m.model, token);
        _ = try nemo.forward(&kept, &m.model, token);
        _ = try nemo.forward(&batched, &m.model, token);
    }

    var batch = try nemo_batch.Batch.alloc(gpa, &batched, m.config, n);
    defer batch.free();
    try nemo_batch.forward(&batch, &batched, &m.model, window[0..n]);

    for (window[0..n], 0..) |token, i| {
        const logits = try nemo.forward(&whole, &m.model, token);
        try testing.expectEqualSlices(f32, logits, batch.logits[i]);
        try testing.expectEqualSlices(f32, whole.normed, batch.hidden[i]);
        if (i < k) _ = try nemo.forward(&kept, &m.model, token);
    }

    nemo_batch.keep(&batch, &batched, k);
    try testing.expectEqual(kept.pos, batched.pos);
    try testing.expectEqualSlices(f32, kept.logits, batched.logits);
    for (probes) |token| {
        const want = try gpa.dupe(f32, try nemo.forward(&kept, &m.model, token));
        defer gpa.free(want);
        try testing.expectEqualSlices(f32, want, try nemo.forward(&batched, &m.model, token));
    }
}

test "nemo batch pass equals single passes bit for bit and keeps every prefix" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    for (2..5) |n| {
        for (1..n + 1) |k| try expectBatchMatches(gpa, &tp.exec, tiny, n, k);
    }
}

test "nemo batch pass equals single passes bit for bit with bf16 and q8 matrices" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const bf16 = try quant_test.Wide.create(gpa, 0x71);
    defer bf16.destroy(gpa);
    const q8 = try quant_test.Wide.create(gpa, 0x71);
    defer q8.destroy(gpa);
    _ = try loader.quantizeDense(gpa, &tp.exec, testing.io, &q8.model, .q8_head, 0);
    for ([_]usize{ 2, 4 }) |n| {
        for ([_]usize{ 1, n }) |k| {
            try expectBatchMatches(gpa, &tp.exec, bf16, n, k);
            try expectBatchMatches(gpa, &tp.exec, q8, n, k);
        }
    }
}

pub fn tinyHead(gpa: std.mem.Allocator, a: std.mem.Allocator, seed: u64) !loader.MtpWeights {
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const zero: loader.Connection = .{ .read = @splat(0), .write = @splat(0), .retention = @splat(0) };
    return .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .store = undefined,
        .linear = try base.mat(a, r, base.dim, 2 * base.dim),
        .norm_e = try base.vec(a, r, base.dim, 0.8, 1.2),
        .norm_h = try base.vec(a, r, base.dim, 0.8, 1.2),
        .norm = try base.vec(a, r, base.dim, 0.8, 1.2),
        .sparse = .{
            .attention_norm = try base.vec(a, r, base.dim, 0.8, 1.2),
            .wq = try base.mat(a, r, base.heads * base.head_dim, base.dim),
            .wk = try base.mat(a, r, base.head_dim, base.dim),
            .wv = try base.mat(a, r, base.head_dim, base.dim),
            .wo = try base.mat(a, r, base.dim, base.heads * base.head_dim),
            .indexer = .{
                .wq_b = try base.mat(a, r, base.index_heads * base.index_dim, base.dim),
                .wk = try base.mat(a, r, base.index_dim, base.dim),
                .weights_proj = try base.mat(a, r, base.index_heads, base.dim),
                .q_input_norm_weight = try base.vec(a, r, base.dim, 0.8, 1.2),
                .q_input_norm_bias = try base.vec(a, r, base.dim, -0.2, 0.2),
                .k_norm_weight = try base.vec(a, r, base.index_dim, 0.8, 1.2),
                .k_norm_bias = try base.vec(a, r, base.index_dim, -0.2, 0.2),
            },
            .connection = zero,
        },
        .moe = .{
            .checkpoint_layer = 0,
            .ffn_norm = try base.vec(a, r, base.dim, 0.8, 1.2),
            .connection = zero,
            .gate = try base.mat(a, r, base.experts, base.dim),
            .router_biases = try base.vec(a, r, base.experts, -0.3, 0.3),
            .down_proj = try base.mat(a, r, base.latent, base.dim),
            .up_proj = try base.mat(a, r, base.dim, base.latent),
            .routed_norm = try base.vec(a, r, base.latent, 0.8, 1.2),
            .shortcut_pre_norm = try base.vec(a, r, base.dim, 0.8, 1.2),
            .shortcut_reader = @splat(0),
            .shared_w1 = try base.mat(a, r, base.expert_hidden, base.dim),
            .shared_w2 = try base.mat(a, r, base.dim, base.expert_hidden),
        },
    };
}

fn floatExperts(tiny: *const base.Tiny) latent_moe.Experts {
    return .{ .ctx = &tiny.float_experts, .run = base.FloatExperts.run };
}

// ---- straight line f64 reference of the head, plain loops, no pool and no gemv kernels ----

const RefHead = struct {
    a: std.mem.Allocator,
    tiny: *const base.Tiny,
    w: *const loader.MtpWeights,
    ik: []f64,
    k: []f64,
    v: []f64,

    fn init(a: std.mem.Allocator, tiny: *const base.Tiny, w: *const loader.MtpWeights) !RefHead {
        return .{ .a = a, .tiny = tiny, .w = w, .ik = try a.alloc(f64, 0), .k = try a.alloc(f64, 0), .v = try a.alloc(f64, 0) };
    }

    fn widen(self: RefHead, x: []const f32) ![]f64 {
        const out = try self.a.alloc(f64, x.len);
        for (out, x) |*o, v| o.* = v;
        return out;
    }

    /// The logits that follow `token`, for the next position of the cache.
    fn position(self: *RefHead, token: u32, hidden: []const f32) ![]f64 {
        const a = self.a;
        const w = self.w;
        const dim = base.dim;
        const emb = try self.widen(base.view(self.tiny.model.tok_embeddings)[token * dim ..][0..dim]);
        const cat = try a.alloc(f64, 2 * dim);
        @memcpy(cat[0..dim], try base.rmsnorm(a, emb, w.norm_e));
        @memcpy(cat[dim..], try base.rmsnorm(a, try self.widen(hidden), w.norm_h));
        const x = try base.matvec(a, w.linear, cat);
        const attn = try self.attention(try base.rmsnorm(a, x, w.sparse.attention_norm));
        const resid = try a.alloc(f64, dim);
        for (resid, x, attn) |*r, xv, av| r.* = xv + av;
        const ffn_in = try base.rmsnorm(a, resid, w.moe.ffn_norm);
        const moe_out = try self.moe(try base.rmsnorm(a, x, w.moe.shortcut_pre_norm), ffn_in);
        const out = try a.alloc(f64, dim);
        for (out, moe_out, resid) |*o, m, r| o.* = m + r;
        return base.matvec(a, self.tiny.model.output, try base.rmsnorm(a, out, w.norm));
    }

    fn attention(self: *RefHead, x: []const f64) ![]f64 {
        const a = self.a;
        const sp = self.w.sparse;
        const ind = sp.indexer;
        const qin = try base.layerNorm(a, x, ind.q_input_norm_weight, ind.q_input_norm_bias);
        const iq = try base.matvec(a, ind.wq_b, qin);
        const iw = try base.matvec(a, ind.weights_proj, x);
        const q = try base.matvec(a, sp.wq, x);
        self.ik = try base.appendAll(a, self.ik, try base.layerNorm(a, try base.matvec(a, ind.wk, x), ind.k_norm_weight, ind.k_norm_bias));
        self.k = try base.appendAll(a, self.k, try base.matvec(a, sp.wk, x));
        self.v = try base.appendAll(a, self.v, try base.matvec(a, sp.wv, x));

        const n = self.ik.len / base.index_dim;
        const scores = try a.alloc(f64, n);
        const index_scale = 1.0 / @sqrt(@as(f64, base.index_dim * base.index_heads));
        for (scores, 0..) |*sc, s| {
            sc.* = 0;
            for (0..base.index_heads) |h| {
                var d: f64 = 0;
                for (0..base.index_dim) |c| d += iq[h * base.index_dim + c] * self.ik[s * base.index_dim + c];
                sc.* += iw[h] * index_scale * @max(d, 0);
            }
        }
        const picked = @min(base.topk, n);
        const chosen = try a.alloc(usize, picked);
        const taken = try a.alloc(bool, n);
        @memset(taken, false);
        for (chosen) |*c| {
            var best: usize = n;
            for (0..n) |s| {
                if (taken[s]) continue;
                if (best == n or scores[s] > scores[best]) best = s;
            }
            taken[best] = true;
            c.* = best;
        }

        const attn = try a.alloc(f64, base.heads * base.head_dim);
        for (0..base.heads) |h| {
            const logits = try a.alloc(f64, picked);
            var peak: f64 = -std.math.inf(f64);
            for (chosen, logits) |s, *l| {
                var d: f64 = 0;
                for (0..base.head_dim) |c| d += q[h * base.head_dim + c] * self.k[s * base.head_dim + c];
                l.* = d / @sqrt(@as(f64, base.head_dim));
                peak = @max(peak, l.*);
            }
            var total: f64 = 0;
            for (logits) |*l| {
                l.* = @exp(l.* - peak);
                total += l.*;
            }
            for (0..base.head_dim) |c| {
                var o: f64 = 0;
                for (chosen, logits) |s, l| o += l / total * self.v[s * base.head_dim + c];
                attn[h * base.head_dim + c] = o;
            }
        }
        return base.matvec(a, sp.wo, attn);
    }

    fn moe(self: *RefHead, sc: []const f64, ffn_in: []const f64) ![]f64 {
        const a = self.a;
        const w = self.w.moe;
        const logits = try base.matvec(a, w.gate, sc);
        const taken = try a.alloc(bool, base.experts);
        @memset(taken, false);
        const picked = try a.alloc(usize, base.top_k);
        for (picked) |*pk| {
            var best: usize = base.experts;
            for (0..base.experts) |e| {
                if (taken[e]) continue;
                const v = base.sigmoid(logits[e]) + w.router_biases[e];
                if (best == base.experts or v > base.sigmoid(logits[best]) + w.router_biases[best]) best = e;
            }
            taken[best] = true;
            pk.* = best;
        }
        var sum: f64 = 1e-20;
        for (picked) |e| sum += base.sigmoid(logits[e]);

        const down = try base.matvec(a, w.down_proj, sc);
        const lat = try a.alloc(f64, base.latent);
        @memset(lat, 0);
        const ex = self.tiny.float_experts;
        for (picked) |e| {
            const weight = base.sigmoid(logits[e]) / sum * base.routed_scale;
            const hidden = try a.alloc(f64, base.expert_hidden);
            for (hidden, 0..) |*h, r| {
                h.* = 0;
                for (0..base.latent) |c| h.* += ex.w1[(e * base.expert_hidden + r) * base.latent + c] * down[c];
            }
            base.relu2(hidden);
            for (lat, 0..) |*l, r| {
                var y: f64 = 0;
                for (0..base.expert_hidden) |c| y += ex.w2[(e * base.latent + r) * base.expert_hidden + c] * hidden[c];
                l.* += weight * y;
            }
        }
        const routed = try base.matvec(a, w.up_proj, try base.rmsnorm(a, lat, w.routed_norm));
        const shared_h = try base.matvec(a, w.shared_w1, ffn_in);
        base.relu2(shared_h);
        const shared = try base.matvec(a, w.shared_w2, shared_h);
        for (routed, shared) |*r, s| r.* += s;
        return routed;
    }
};

test "mtp head matches a straight line f64 reference at every position" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const weights = try tinyHead(gpa, a, 0x4ead);
    var state = try tiny.alloc(gpa, &tp.exec);
    defer state.free();
    var head = try nemo_mtp.Head.alloc(gpa, &tp.exec, &weights, tiny.config, 16);
    defer head.free();
    head.experts = floatExperts(tiny);
    var ref = try RefHead.init(a, tiny, &weights);

    // The token that follows position `t` is the next one of the list.
    const run = [_]u32{ 3, 7, 1, 9, 4, 2, 8, 6, 0, 5 };
    var short = try nemo_mtp.Head.alloc(gpa, &tp.exec, &weights, tiny.config, 16);
    defer short.free();
    short.experts = floatExperts(tiny);

    for (run[0 .. run.len - 1], run[1..], 0..) |token, next, t| {
        _ = try nemo.forward(&state, &tiny.model, token);
        const logits = try head.draft(&tiny.model, next, state.normed);
        const want = try ref.position(next, state.normed);
        try base.expectClose(want, logits, 1e-4);
        try testing.expectEqual(t + 1, head.len());

        // Storing an entry and running the block store the same entry.
        if (t + 2 < run.len) {
            try short.remember(&tiny.model, next, state.normed);
        } else {
            try testing.expectEqualSlices(f32, logits, try short.draft(&tiny.model, next, state.normed));
        }
    }
}

fn argmaxToken(logits: []const f32) u32 {
    return sample.argmaxWide(logits);
}

fn plainIds(gpa: std.mem.Allocator, exec: *const Context, tiny: *const base.Tiny, prompt: []const u32, count: usize) ![]u32 {
    var state = try nemo.State.alloc(gpa, exec, &tiny.model, tiny.config, 128);
    defer state.free();
    state.expert_provider = tiny.float_experts.provider();
    var logits = try nemo.prefill(&state, &tiny.model, prompt);
    const out = try gpa.alloc(u32, count);
    for (out, 0..) |*o, i| {
        o.* = argmaxToken(logits);
        if (i + 1 < count) logits = try nemo.forward(&state, &tiny.model, o.*);
    }
    return out;
}

fn speculativeIds(
    gpa: std.mem.Allocator,
    exec: *const Context,
    tiny: *const base.Tiny,
    weights: *const loader.MtpWeights,
    depth: usize,
    prompt: []const u32,
    count: usize,
    stats: *nemo_spec.Stats,
) ![]u32 {
    var state = try nemo.State.alloc(gpa, exec, &tiny.model, tiny.config, 128);
    defer state.free();
    state.expert_provider = tiny.float_experts.provider();
    var spec = try nemo_spec.Speculator.init(gpa, &state, weights, tiny.config, depth, null);
    defer spec.deinit();
    spec.head.experts = floatExperts(tiny);

    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var owed = argmaxToken(try spec.prefill(&state, &tiny.model, prompt));
    while (true) {
        try out.append(gpa, owed);
        if (out.items.len == count) break;
        var made: [nemo_spec.max_depth]u32 = undefined;
        var ask: drafts.Ask = .{ .room = count - out.items.len - 1, .out = &made };
        try spec.step(&state, &tiny.model, owed, &ask);
        try out.appendSlice(gpa, made[0..ask.accepted]);
        owed = if (ask.next) |next| next.token else argmaxToken(state.logits);
    }
    stats.* = spec.stats;
    return out.toOwnedSlice(gpa);
}

test "mtp greedy decoding gives the ids of plain greedy decoding" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try tinyHead(gpa, arena.allocator(), 0x4ead);

    const prompt = [_]u32{ 3, 7, 1 };
    const count = 48;
    const want = try plainIds(gpa, &tp.exec, tiny, &prompt, count);
    defer gpa.free(want);

    var saw_accept = false;
    var saw_reject = false;
    for (1..nemo_spec.max_depth + 1) |depth| {
        var stats: nemo_spec.Stats = .{};
        const got = try speculativeIds(gpa, &tp.exec, tiny, &weights, depth, &prompt, count, &stats);
        defer gpa.free(got);
        try testing.expectEqualSlices(u32, want, got);
        try testing.expect(stats.drafts > 0);
        if (stats.accepted > 0) saw_accept = true;
        if (stats.accepted < stats.drafts) saw_reject = true;
    }
    try testing.expect(saw_accept);
    try testing.expect(saw_reject);
}

fn expectSameCache(want: *const nemo_mtp.Head, got: *const nemo_mtp.Head) !void {
    try testing.expectEqual(want.len(), got.len());
    const n = want.len();
    const kv = want.sparse.kv;
    try testing.expectEqualSlices(f32, kv.k[0 .. n * kv.stride()], got.sparse.kv.k[0 .. n * kv.stride()]);
    try testing.expectEqualSlices(f32, kv.v[0 .. n * kv.stride()], got.sparse.kv.v[0 .. n * kv.stride()]);
    const index_dim = want.sparse.dims.index_dim;
    try testing.expectEqualSlices(f32, want.sparse.ik[0 .. n * index_dim], got.sparse.ik[0 .. n * index_dim]);
}

fn promptOf(out: []u32) void {
    for (out, 0..) |*id, i| id.* = @intCast((i * 5 + 3) % base.vocab);
}

test "remembering rows stores the cache of remembering one position at a time" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try tinyHead(gpa, arena.allocator(), 0x4ead);
    var state = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, 64);
    defer state.free();
    state.expert_provider = tiny.float_experts.provider();
    var batch = try nemo_batch.Batch.alloc(gpa, &state, tiny.config, 32);
    defer batch.free();
    var ids: [12]u32 = undefined;
    promptOf(&ids);
    try nemo_batch.forward(&batch, &state, &tiny.model, &ids);

    var one = try nemo_mtp.Head.alloc(gpa, &tp.exec, &weights, tiny.config, 64);
    defer one.free();
    var rows = try nemo_mtp.Head.alloc(gpa, &tp.exec, &weights, tiny.config, 64);
    defer rows.free();
    for (ids[1..], batch.hidden[0 .. ids.len - 1]) |token, hidden| try one.remember(&tiny.model, token, hidden);
    try rows.rememberRows(&tiny.model, &batch, ids[1..], batch.hidden_in[0 .. ids.len - 1]);
    try expectSameCache(&one, &rows);

    try rows.rememberRows(&tiny.model, &batch, &.{}, &.{});
    try testing.expectEqual(ids.len - 1, rows.len());
    try testing.expectError(error.Malformed, rows.rememberRows(&tiny.model, &batch, ids[1..3], batch.hidden_in[0..1]));
}

test "the experts of the head have a layer key that no sublayer uses" {
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try tinyHead(gpa, arena.allocator(), 0x4ead);
    const own: latent_moe.MtpExperts = .{ .weights = &weights };
    try testing.expectEqual(latent_moe.head_layer, own.experts().layer);
}

test "prefilling in rows gives the head cache and the state of prefilling one token at a time" {
    const gpa = testing.allocator;
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const weights = try tinyHead(gpa, arena.allocator(), 0x4ead);

    for ([_]usize{ 1, 2, 5, 6, 33, 70, 300 }) |count| {
        var ids: [300]u32 = undefined;
        promptOf(&ids);
        for ([_]bool{ false, true }) |shared| {
            var single = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, 320);
            defer single.free();
            single.expert_provider = tiny.float_experts.provider();
            var grouped = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, 320);
            defer grouped.free();
            grouped.expert_provider = tiny.float_experts.provider();
            var wide = try nemo_batch.Batch.alloc(gpa, &grouped, tiny.config, nemo_batch.max_block);
            defer wide.free();

            var want = try nemo_spec.Speculator.init(gpa, &single, &weights, tiny.config, 2, null);
            defer want.deinit();
            var got = try nemo_spec.Speculator.init(gpa, &grouped, &weights, tiny.config, 2, if (shared) &wide else null);
            defer got.deinit();
            _ = try want.prefill(&single, &tiny.model, ids[0..count]);
            _ = try got.prefillRows(&grouped, &tiny.model, ids[0..count]);

            try expectSameCache(&want.head, &got.head);
            try testing.expectEqual(count - 1, got.head.len());
            try testing.expectEqualSlices(f32, want.hidden, got.hidden);
            try testing.expectEqualSlices(f32, single.logits, grouped.logits);
            try testing.expectEqual(single.pos, grouped.pos);

            // A text that goes on starts with the entry of the last position.
            const more = ids[0..9];
            try want.head.remember(&tiny.model, more[0], want.hidden);
            _ = try want.prefill(&single, &tiny.model, more);
            _ = try got.prefillRows(&grouped, &tiny.model, more);
            try expectSameCache(&want.head, &got.head);
            try testing.expectEqual(count + 8, got.head.len());
            try testing.expectEqualSlices(f32, want.hidden, got.hidden);
            try testing.expectEqualSlices(f32, single.logits, grouped.logits);
            want.head.experts = floatExperts(tiny);
            got.head.experts = floatExperts(tiny);
            var room: [2][2]u32 = undefined;
            var asks: [2]drafts.Ask = .{ .{ .room = 2, .out = &room[0] }, .{ .room = 2, .out = &room[1] } };
            try want.step(&single, &tiny.model, 2, &asks[0]);
            try got.step(&grouped, &tiny.model, 2, &asks[1]);
            try testing.expectEqualSlices(u32, room[0][0..asks[0].accepted], room[1][0..asks[1].accepted]);
            try testing.expectEqual(asks[0].next, asks[1].next);
            try testing.expectEqualSlices(f32, single.logits, grouped.logits);
            try expectSameCache(&want.head, &got.head);
        }
    }
}
