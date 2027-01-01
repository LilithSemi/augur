const std = @import("std");
const augur_weights = @import("augur-weights");
const Tensor = augur_weights.Tensor;
const latent_moe = @import("latent_moe.zig");
const Context = @import("Context.zig").Context;
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const ops = @import("ops.zig");
const pool_mod = @import("pool.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Sublayer = @import("NemoConfig.zig").Sublayer;

const testing = std.testing;

const tolerance = 1e-4;
pub const tokens = [_]u32{ 3, 7, 1, 9, 4 };

pub const kinds = [_]Sublayer{ .gdp, .moe, .dense, .sparse_attn, .moe, .gdp };

pub const dim = 8;
pub const vocab = 11;
pub const eps: f32 = 1e-5;
pub const heads = 2;
pub const qk_dim = 4;
pub const v_dim = 4;
pub const steps = 2;
pub const kernel = 4;
pub const head_dim = 4;
pub const index_heads = 2;
pub const index_dim = 4;
pub const topk = 3;
pub const experts = 6;
pub const top_k = 2;
pub const latent = 4;
pub const expert_hidden = 5;
pub const dense_hidden = 7;
pub const routed_scale: f32 = 3.16;

pub fn uni(r: std.Random, lo: f32, hi: f32) f32 {
    return lo + (hi - lo) * r.float(f32);
}

pub fn mat(a: std.mem.Allocator, r: std.Random, rows: u64, cols: u64) !Tensor {
    const data = try a.alloc(f32, rows * cols);
    const s = 1.5 / @sqrt(@as(f32, @floatFromInt(cols)));
    for (data) |*d| d.* = uni(r, -s, s);
    const dims = try a.alloc(u64, 2);
    dims[0] = rows;
    dims[1] = cols;
    return .{ .name = "t", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
}

pub fn vec(a: std.mem.Allocator, r: std.Random, n: usize, lo: f32, hi: f32) ![]f32 {
    const out = try a.alloc(f32, n);
    for (out) |*o| o.* = uni(r, lo, hi);
    return out;
}

pub fn trip(r: std.Random) [3]f32 {
    return .{ uni(r, -1, 1), uni(r, -1, 1), uni(r, -1, 1) };
}

fn connection(r: std.Random) loader.Connection {
    return .{ .read = trip(r), .write = trip(r), .retention = trip(r) };
}

pub fn view(t: Tensor) []const f32 {
    return @alignCast(std.mem.bytesAsSlice(f32, t.data));
}

/// Experts held as float matrices, `w1` is `[experts][hidden][latent]`.
pub const FloatExperts = struct {
    w1: []const f32,
    w2: []const f32,

    pub fn provider(self: *const FloatExperts) nemo.ExpertProvider {
        return .{ .ctx = self, .get = get };
    }

    pub fn get(ctx: *const anyopaque, moe_slot: usize) latent_moe.Experts {
        _ = moe_slot;
        return .{ .ctx = ctx, .run = run };
    }

    pub fn run(ctx: *const anyopaque, e: usize, x: []const f32, y: []f32, hidden: []f32) latent_moe.Error!void {
        const self: *const FloatExperts = @ptrCast(@alignCast(ctx));
        const w1 = self.w1[e * expert_hidden * latent ..][0 .. expert_hidden * latent];
        const w2 = self.w2[e * expert_hidden * latent ..][0 .. expert_hidden * latent];
        for (hidden, 0..) |*h, r| h.* = dot(w1[r * latent ..][0..latent], x);
        ops.reluSquaredClamp(hidden, hidden);
        for (y, 0..) |*o, r| o.* = dot(w2[r * expert_hidden ..][0..expert_hidden], hidden);
    }

    pub fn dot(a: []const f32, b: []const f32) f32 {
        var sum: f32 = 0;
        for (a, b) |p, q| sum += p * q;
        return sum;
    }
};

pub const Tiny = struct {
    arena: std.heap.ArenaAllocator,
    config: NemoConfig,
    model: loader.NemoModel,
    float_experts: FloatExperts,

    pub fn create(gpa: std.mem.Allocator, seed: u64) !*Tiny {
        const self = try gpa.create(Tiny);
        errdefer gpa.destroy(self);
        self.arena = std.heap.ArenaAllocator.init(gpa);
        errdefer self.arena.deinit();
        try self.build(gpa, seed);
        return self;
    }

    pub fn destroy(self: *Tiny, gpa: std.mem.Allocator) void {
        self.model.deinit();
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn build(self: *Tiny, gpa: std.mem.Allocator, seed: u64) !void {
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();

        const kind_slice = try a.dupe(Sublayer, &kinds);
        const slot_of = try a.alloc(u32, kinds.len);
        var counts: [4]u32 = @splat(0);
        for (kinds, slot_of) |k, *s| {
            s.* = counts[@backingInt(k)];
            counts[@backingInt(k)] += 1;
        }
        self.config = .{
            .allocator = a,
            .n_layers = kinds.len,
            .dim = dim,
            .ffn_hidden_dim = dense_hidden,
            .n_heads = heads,
            .n_kv_heads = 1,
            .head_dim = head_dim,
            .vocab_size = vocab,
            .norm_eps = eps,
            .gdp = .{
                .n_qk_heads = heads,
                .n_v_heads = heads,
                .qk_head_dim = qk_dim,
                .v_head_dim = v_dim,
                .conv_kernel_size = kernel,
                .num_householder = steps,
            },
            .moe = .{
                .num_experts = experts,
                .num_experts_per_tok = top_k,
                .num_shared_experts = 1,
                .expert_hidden_dim = expert_hidden,
                .expert_latent_dim = latent,
                .routed_scale = routed_scale,
            },
            .dsa = .{ .topk = topk, .n_heads = index_heads, .head_dim = index_dim },
            .mtp = .{ .n_layers = 0, .depth = 0 },
            .kinds = kind_slice,
            .checkpoint_layer = try a.alloc(u32, 0),
            .by_kind = try a.alloc(u32, 0),
            .kind_offsets = @splat(0),
        };

        const gdp_w = try a.alloc(loader.GdpWeights, counts[@backingInt(Sublayer.gdp)]);
        for (gdp_w) |*w| w.* = .{
            .attention_norm = try vec(a, r, dim, 0.8, 1.2),
            .wq = try mat(a, r, heads * qk_dim, dim),
            .wk = try mat(a, r, heads * qk_dim * steps, dim),
            .wv = try mat(a, r, heads * v_dim * steps, dim),
            .wo = try mat(a, r, dim, heads * v_dim),
            .wo_gate = try mat(a, r, heads * v_dim, dim),
            .w_beta = try mat(a, r, heads * steps, dim),
            .w_decay = try mat(a, r, heads, dim),
            .a_log = try vec(a, r, heads, -1, 0.5),
            .dt_bias = try vec(a, r, heads, -0.5, 0.5),
            .q_conv = try vec(a, r, heads * qk_dim * kernel, -0.7, 0.7),
            .k_conv = try vec(a, r, heads * qk_dim * steps * kernel, -0.7, 0.7),
            .v_conv = try vec(a, r, heads * v_dim * steps * kernel, -0.7, 0.7),
            .o_norm = try vec(a, r, heads * v_dim, 0.8, 1.2),
            .connection = connection(r),
        };

        const sparse_w = try a.alloc(loader.SparseWeights, counts[@backingInt(Sublayer.sparse_attn)]);
        for (sparse_w) |*w| w.* = .{
            .attention_norm = try vec(a, r, dim, 0.8, 1.2),
            .wq = try mat(a, r, heads * head_dim, dim),
            .wk = try mat(a, r, head_dim, dim),
            .wv = try mat(a, r, head_dim, dim),
            .wo = try mat(a, r, dim, heads * head_dim),
            .indexer = .{
                .wq_b = try mat(a, r, index_heads * index_dim, dim),
                .wk = try mat(a, r, index_dim, dim),
                .weights_proj = try mat(a, r, index_heads, dim),
                .q_input_norm_weight = try vec(a, r, dim, 0.8, 1.2),
                .q_input_norm_bias = try vec(a, r, dim, -0.2, 0.2),
                .k_norm_weight = try vec(a, r, index_dim, 0.8, 1.2),
                .k_norm_bias = try vec(a, r, index_dim, -0.2, 0.2),
            },
            .connection = connection(r),
        };

        const moe_w = try a.alloc(loader.MoeWeights, counts[@backingInt(Sublayer.moe)]);
        for (moe_w) |*w| w.* = .{
            .checkpoint_layer = 0,
            .ffn_norm = try vec(a, r, dim, 0.8, 1.2),
            .connection = connection(r),
            .gate = try mat(a, r, experts, dim),
            .router_biases = try vec(a, r, experts, -0.3, 0.3),
            .down_proj = try mat(a, r, latent, dim),
            .up_proj = try mat(a, r, dim, latent),
            .routed_norm = try vec(a, r, latent, 0.8, 1.2),
            .shortcut_pre_norm = try vec(a, r, dim, 0.8, 1.2),
            .shortcut_reader = trip(r),
            .shared_w1 = try mat(a, r, expert_hidden, dim),
            .shared_w2 = try mat(a, r, dim, expert_hidden),
        };

        const dense_w = try a.alloc(loader.DenseWeights, counts[@backingInt(Sublayer.dense)]);
        for (dense_w) |*w| w.* = .{
            .ffn_norm = try vec(a, r, dim, 0.8, 1.2),
            .connection = connection(r),
            .w1 = try mat(a, r, dense_hidden, dim),
            .w2 = try mat(a, r, dim, dense_hidden),
        };

        const expert_w1 = try vec(a, r, experts * expert_hidden * latent, -0.8, 0.8);
        const expert_w2 = try vec(a, r, experts * expert_hidden * latent, -0.8, 0.8);
        self.float_experts = .{ .w1 = expert_w1, .w2 = expert_w2 };

        self.model = .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .store = undefined,
            .num_experts = experts,
            .tok_embeddings = try mat(a, r, vocab, dim),
            .norm = try vec(a, r, dim, 0.8, 1.2),
            .readout_logit = trip(r),
            .output = try mat(a, r, vocab, dim),
            .gdp = gdp_w,
            .sparse = sparse_w,
            .moe = moe_w,
            .dense = dense_w,
            .slot_of = slot_of,
            .claimed = &.{},
        };
    }

    pub fn alloc(self: *Tiny, gpa: std.mem.Allocator, exec: *const Context) !nemo.State {
        var state = try nemo.State.alloc(gpa, exec, &self.model, self.config, 16);
        state.expert_provider = self.float_experts.provider();
        return state;
    }
};

// ---- straight line f64 reference, plain loops, no pool and no gemv kernels ----

const Reference = struct {
    a: std.mem.Allocator,
    tiny: *const Tiny,
    resid: [3][]f64,
    gdp_state: [][]f64,
    gdp_hist: [][]f64,
    sp_ik: [][]f64,
    sp_k: [][]f64,
    sp_v: [][]f64,
    /// Feeds the shortcut from the streams after the mixer wrote. Used to prove the tolerance.
    shortcut_after_write: bool = false,

    fn init(a: std.mem.Allocator, tiny: *const Tiny) !Reference {
        const m = &tiny.model;
        var self: Reference = .{
            .a = a,
            .tiny = tiny,
            .resid = undefined,
            .gdp_state = try a.alloc([]f64, m.gdp.len),
            .gdp_hist = try a.alloc([]f64, m.gdp.len),
            .sp_ik = try a.alloc([]f64, m.sparse.len),
            .sp_k = try a.alloc([]f64, m.sparse.len),
            .sp_v = try a.alloc([]f64, m.sparse.len),
        };
        for (&self.resid) |*s| s.* = try a.alloc(f64, dim);
        const channels = heads * qk_dim + heads * qk_dim * steps + heads * v_dim * steps;
        for (self.gdp_state, self.gdp_hist) |*s, *h| {
            s.* = try a.alloc(f64, heads * v_dim * qk_dim);
            @memset(s.*, 0);
            h.* = try a.alloc(f64, (kernel - 1) * channels);
            @memset(h.*, 0);
        }
        for (self.sp_ik, self.sp_k, self.sp_v) |*i, *k, *v| {
            i.* = try a.alloc(f64, 0);
            k.* = try a.alloc(f64, 0);
            v.* = try a.alloc(f64, 0);
        }
        return self;
    }

    fn token(self: *Reference, tok: u32) ![]f64 {
        const a = self.a;
        const m = &self.tiny.model;
        const emb = view(m.tok_embeddings)[tok * dim ..][0..dim];
        for (self.resid) |s| for (s, emb) |*d, e| {
            d.* = e;
        };

        var before: [3][]f64 = undefined;
        for (&before) |*b| b.* = try a.alloc(f64, dim);

        for (kinds, 0..) |kind, p| {
            const slot = m.slot_of[p];
            switch (kind) {
                .gdp, .sparse_attn => {
                    const c = if (kind == .gdp) m.gdp[slot].connection else m.sparse[slot].connection;
                    const norm_w = if (kind == .gdp) m.gdp[slot].attention_norm else m.sparse[slot].attention_norm;
                    const x = try self.read(c.read, norm_w);
                    const y = if (kind == .gdp) try self.gdpMix(slot, x) else try self.sparseMix(slot, x);
                    for (before, self.resid) |b, s| @memcpy(b, s);
                    self.write(c, y);
                    if (self.shortcut_after_write) for (before, self.resid) |b, s| @memcpy(b, s);
                },
                .moe => {
                    const w = m.moe[slot];
                    const y = try self.moeMix(w, before);
                    self.write(w.connection, y);
                },
                .dense => {
                    const w = m.dense[slot];
                    const x = try self.read(w.connection.read, w.ffn_norm);
                    const h = try matvec(a, w.w1, x);
                    relu2(h);
                    self.write(w.connection, try matvec(a, w.w2, h));
                },
            }
        }
        const h = try self.read(m.readout_logit, m.norm);
        return matvec(a, m.output, h);
    }

    fn read(self: *Reference, logit: [3]f32, norm_w: []const f32) ![]f64 {
        const mixed = try self.a.alloc(f64, dim);
        for (mixed, 0..) |*o, i| {
            o.* = 0;
            for (self.resid, logit) |s, l| o.* += sigmoid(l) * s[i];
        }
        return rmsnorm(self.a, mixed, norm_w);
    }

    fn write(self: *Reference, c: loader.Connection, y: []const f64) void {
        for (self.resid, 0..) |s, i| {
            const keep = 1.0 - 0.1 * sigmoid(-c.retention[i]);
            const gain = 2.0 * sigmoid(c.write[i]);
            for (s, y) |*v, u| v.* = v.* * keep + u * gain;
        }
    }

    fn gdpMix(self: *Reference, slot: usize, x: []const f64) ![]f64 {
        const a = self.a;
        const w = self.tiny.model.gdp[slot];
        const q_len = heads * qk_dim;
        const k_len = q_len * steps;
        const v_len = heads * v_dim * steps;
        const channels = q_len + k_len + v_len;

        const cat = try a.alloc(f64, channels);
        @memcpy(cat[0..q_len], try matvec(a, w.wq, x));
        @memcpy(cat[q_len..][0..k_len], try matvec(a, w.wk, x));
        @memcpy(cat[q_len + k_len ..][0..v_len], try matvec(a, w.wv, x));
        const gate = try matvec(a, w.wo_gate, x);
        const decay_in = try matvec(a, w.w_decay, x);
        const beta_in = try matvec(a, w.w_beta, x);

        const hist = self.gdp_hist[slot];
        const conv = try a.alloc(f64, channels);
        for (conv, 0..) |*o, c| {
            const taps = if (c < q_len)
                w.q_conv[c * kernel ..][0..kernel]
            else if (c < q_len + k_len)
                w.k_conv[(c - q_len) * kernel ..][0..kernel]
            else
                w.v_conv[(c - q_len - k_len) * kernel ..][0..kernel];
            var sum: f64 = 0;
            for (0..kernel - 1) |j| sum += hist[j * channels + c] * taps[j];
            sum += cat[c] * taps[kernel - 1];
            for (0..kernel - 2) |j| hist[j * channels + c] = hist[(j + 1) * channels + c];
            hist[(kernel - 2) * channels + c] = cat[c];
            o.* = sum * sigmoid(sum);
        }

        const normed = try a.alloc(f64, heads * v_dim);
        const state = self.gdp_state[slot];
        for (0..heads) |h| {
            const s = state[h * v_dim * qk_dim ..][0 .. v_dim * qk_dim];
            const log_decay = -@exp(@as(f64, w.a_log[h])) * softplus(decay_in[h] + w.dt_bias[h]);
            for (s) |*e| e.* *= @exp(log_decay);

            const q = l2(a, conv[h * qk_dim ..][0..qk_dim], 1.0 / @sqrt(@as(f64, qk_dim)));
            for (0..steps) |u| {
                const key = l2(a, conv[q_len + (h * steps + u) * qk_dim ..][0..qk_dim], 1.0);
                const value = conv[q_len + k_len + (h * steps + u) * v_dim ..][0..v_dim];
                const beta = sigmoid(beta_in[h * steps + u]);
                for (0..v_dim) |r| {
                    var pred: f64 = 0;
                    for (0..qk_dim) |c| pred += s[r * qk_dim + c] * key[c];
                    for (0..qk_dim) |c| s[r * qk_dim + c] += beta * (value[r] - pred) * key[c];
                }
            }
            const gated = try a.alloc(f64, v_dim);
            for (0..v_dim) |r| {
                var core: f64 = 0;
                for (0..qk_dim) |c| core += s[r * qk_dim + c] * q[c];
                gated[r] = core * silu(gate[h * v_dim + r]);
            }
            const head_out = try rmsnorm(a, gated, w.o_norm[h * v_dim ..][0..v_dim]);
            @memcpy(normed[h * v_dim ..][0..v_dim], head_out);
        }
        return matvec(a, w.wo, normed);
    }

    fn sparseMix(self: *Reference, slot: usize, x: []const f64) ![]f64 {
        const a = self.a;
        const w = self.tiny.model.sparse[slot];
        const ind = w.indexer;

        const qin = try layerNorm(a, x, ind.q_input_norm_weight, ind.q_input_norm_bias);
        const iq = try matvec(a, ind.wq_b, qin);
        const iw = try matvec(a, ind.weights_proj, x);
        const ik = try layerNorm(a, try matvec(a, ind.wk, x), ind.k_norm_weight, ind.k_norm_bias);
        const q = try matvec(a, w.wq, x);
        self.sp_ik[slot] = try appendAll(a, self.sp_ik[slot], ik);
        self.sp_k[slot] = try appendAll(a, self.sp_k[slot], try matvec(a, w.wk, x));
        self.sp_v[slot] = try appendAll(a, self.sp_v[slot], try matvec(a, w.wv, x));

        const n = self.sp_ik[slot].len / index_dim;
        const scores = try a.alloc(f64, n);
        const index_scale = 1.0 / @sqrt(@as(f64, index_dim * index_heads));
        for (scores, 0..) |*sc, s| {
            sc.* = 0;
            for (0..index_heads) |h| {
                var d: f64 = 0;
                for (0..index_dim) |c| d += iq[h * index_dim + c] * self.sp_ik[slot][s * index_dim + c];
                sc.* += iw[h] * index_scale * @max(d, 0);
            }
        }
        const picked = @min(topk, n);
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

        const attn = try a.alloc(f64, heads * head_dim);
        for (0..heads) |h| {
            const logits = try a.alloc(f64, picked);
            var peak: f64 = -std.math.inf(f64);
            for (chosen, logits) |s, *l| {
                var d: f64 = 0;
                for (0..head_dim) |c| d += q[h * head_dim + c] * self.sp_k[slot][s * head_dim + c];
                l.* = d / @sqrt(@as(f64, head_dim));
                peak = @max(peak, l.*);
            }
            var total: f64 = 0;
            for (logits) |*l| {
                l.* = @exp(l.* - peak);
                total += l.*;
            }
            for (0..head_dim) |c| {
                var o: f64 = 0;
                for (chosen, logits) |s, l| o += l / total * self.sp_v[slot][s * head_dim + c];
                attn[h * head_dim + c] = o;
            }
        }
        return matvec(a, w.wo, attn);
    }

    fn moeMix(self: *Reference, w: loader.MoeWeights, before: [3][]f64) ![]f64 {
        const a = self.a;
        const mixed = try a.alloc(f64, dim);
        for (mixed, 0..) |*o, i| {
            o.* = 0;
            for (before, w.shortcut_reader) |s, l| o.* += sigmoid(l) * s[i];
        }
        const sc = try rmsnorm(a, mixed, w.shortcut_pre_norm);

        const logits = try matvec(a, w.gate, sc);
        const taken = try a.alloc(bool, experts);
        @memset(taken, false);
        const picked = try a.alloc(usize, top_k);
        for (picked) |*pk| {
            var best: usize = experts;
            for (0..experts) |e| {
                if (taken[e]) continue;
                const v = sigmoid(logits[e]) + w.router_biases[e];
                if (best == experts or v > sigmoid(logits[best]) + w.router_biases[best]) best = e;
            }
            taken[best] = true;
            pk.* = best;
        }
        var sum: f64 = 1e-20;
        for (picked) |e| sum += sigmoid(logits[e]);

        const down = try matvec(a, w.down_proj, sc);
        const lat = try a.alloc(f64, latent);
        @memset(lat, 0);
        const ex = self.tiny.float_experts;
        for (picked) |e| {
            const weight = sigmoid(logits[e]) / sum * routed_scale;
            const hidden = try a.alloc(f64, expert_hidden);
            for (hidden, 0..) |*h, r| {
                h.* = 0;
                for (0..latent) |c| h.* += ex.w1[(e * expert_hidden + r) * latent + c] * down[c];
            }
            relu2(hidden);
            for (lat, 0..) |*l, r| {
                var y: f64 = 0;
                for (0..expert_hidden) |c| y += ex.w2[(e * latent + r) * expert_hidden + c] * hidden[c];
                l.* += weight * y;
            }
        }
        const routed = try matvec(a, w.up_proj, try rmsnorm(a, lat, w.routed_norm));

        const ffn_in = try self.read(w.connection.read, w.ffn_norm);
        const hidden = try matvec(a, w.shared_w1, ffn_in);
        relu2(hidden);
        const shared = try matvec(a, w.shared_w2, hidden);
        for (routed, shared) |*r, s| r.* += s;
        return routed;
    }
};

pub fn sigmoid(v: anytype) f64 {
    return 1.0 / (1.0 + @exp(-@as(f64, v)));
}

fn silu(v: f64) f64 {
    return v * sigmoid(v);
}

fn softplus(v: f64) f64 {
    return @log(1.0 + @exp(v));
}

pub fn relu2(v: []f64) void {
    for (v) |*e| {
        const c = @max(16.0 * std.math.tanh(e.* / 16.0), 0.0);
        e.* = c * c;
    }
}

pub fn matvec(a: std.mem.Allocator, t: Tensor, x: []const f64) ![]f64 {
    const rows = t.dims[0];
    const cols = t.dims[1];
    std.debug.assert(x.len == cols);
    const out = try a.alloc(f64, rows);
    const w = view(t);
    for (out, 0..) |*o, r| {
        o.* = 0;
        for (0..cols) |c| o.* += @as(f64, w[r * cols + c]) * x[c];
    }
    return out;
}

pub fn rmsnorm(a: std.mem.Allocator, x: []const f64, w: []const f32) ![]f64 {
    var ms: f64 = 0;
    for (x) |v| ms += v * v;
    ms /= @floatFromInt(x.len);
    const inv = 1.0 / @sqrt(ms + eps);
    const out = try a.alloc(f64, x.len);
    for (out, x, w) |*o, v, g| o.* = v * inv * g;
    return out;
}

pub fn layerNorm(a: std.mem.Allocator, x: []const f64, w: []const f32, b: []const f32) ![]f64 {
    var mean: f64 = 0;
    for (x) |v| mean += v;
    mean /= @floatFromInt(x.len);
    var variance: f64 = 0;
    for (x) |v| variance += (v - mean) * (v - mean);
    variance /= @floatFromInt(x.len);
    const inv = 1.0 / @sqrt(variance + 1e-6);
    const out = try a.alloc(f64, x.len);
    for (out, x, w, b) |*o, v, g, bias| o.* = (v - mean) * inv * g + bias;
    return out;
}

fn l2(a: std.mem.Allocator, x: []const f64, scale: f64) []f64 {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const inv = scale / @sqrt(ss + 1e-6);
    const out = a.alloc(f64, x.len) catch unreachable;
    for (out, x) |*o, v| o.* = v * inv;
    return out;
}

pub fn appendAll(a: std.mem.Allocator, old: []const f64, extra: []const f64) ![]f64 {
    const out = try a.alloc(f64, old.len + extra.len);
    @memcpy(out[0..old.len], old);
    @memcpy(out[old.len..], extra);
    return out;
}

fn maxAbs(v: []const f64) f64 {
    var m: f64 = 0;
    for (v) |x| m = @max(m, @abs(x));
    return m;
}

/// Error against the largest magnitude of the expected vector, so a near zero element does
/// not turn a rounding difference into a large relative error.
pub fn expectClose(want: []const f64, got: []const f32, tol: f64) !void {
    try testing.expectEqual(want.len, got.len);
    const bound = tol * maxAbs(want);
    for (want, got, 0..) |w, g, i| {
        if (!(@abs(w - @as(f64, g)) <= bound)) {
            std.debug.print("element {d}: expected {d} got {d}, bound {d}\n", .{ i, w, g, bound });
            return error.TestExpectedApproxEqAbs;
        }
    }
}

pub const TestPool = struct {
    pool: *pool_mod.Pool,
    exec: Context,

    pub fn start() !TestPool {
        const pool = try pool_mod.Pool.init(testing.allocator, 3);
        return .{ .pool = pool, .exec = .{ .pool = pool, .ways = pool.slots() } };
    }

    pub fn stop(self: TestPool) void {
        self.pool.deinit(testing.allocator);
    }
};

test "nemo forward matches a straight line f64 reference over five tokens" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const tiny = try Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var state = try tiny.alloc(gpa, &tp.exec);
    defer state.free();

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var ref = try Reference.init(arena.allocator(), tiny);

    for (tokens) |tok| {
        const want = try ref.token(tok);
        const got = try nemo.forward(&state, &tiny.model, tok);
        try expectClose(want, got, tolerance);
    }
}

test "nemo tolerance rejects a shortcut read after the mixer write and swapped logits" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const tiny = try Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var state = try tiny.alloc(gpa, &tp.exec);
    defer state.free();

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var wrong = try Reference.init(arena.allocator(), tiny);
    wrong.shortcut_after_write = true;
    var right = try Reference.init(arena.allocator(), tiny);

    for (tokens) |tok| {
        const got = try nemo.forward(&state, &tiny.model, tok);
        const bad = try wrong.token(tok);
        try testing.expectError(error.TestExpectedApproxEqAbs, expectClose(bad, got, tolerance));

        const swapped = try right.token(tok);
        std.mem.swap(f64, &swapped[0], &swapped[1]);
        try testing.expectError(error.TestExpectedApproxEqAbs, expectClose(swapped, got, tolerance));
    }
}

test "nemo reset gives the first token result again" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const tiny = try Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var state = try tiny.alloc(gpa, &tp.exec);
    defer state.free();

    const first = try gpa.dupe(f32, try nemo.forward(&state, &tiny.model, tokens[0]));
    defer gpa.free(first);
    for (tokens[1..]) |tok| _ = try nemo.forward(&state, &tiny.model, tok);
    const later = try nemo.forward(&state, &tiny.model, tokens[0]);
    try testing.expect(!std.mem.eql(f32, first, later));

    state.reset();
    const again = try nemo.forward(&state, &tiny.model, tokens[0]);
    try testing.expectEqualSlices(f32, first, again);
}

test "nemo prefill equals repeated forward bit for bit" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const tiny = try Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var a = try tiny.alloc(gpa, &tp.exec);
    defer a.free();
    var b = try tiny.alloc(gpa, &tp.exec);
    defer b.free();

    var last: []const f32 = undefined;
    for (tokens) |tok| last = try nemo.forward(&a, &tiny.model, tok);
    const want = try gpa.dupe(f32, last);
    defer gpa.free(want);

    const got = try nemo.prefill(&b, &tiny.model, &tokens);
    try testing.expectEqualSlices(f32, want, got);

    const next_a = try gpa.dupe(f32, try nemo.forward(&a, &tiny.model, 2));
    defer gpa.free(next_a);
    try testing.expectEqualSlices(f32, next_a, try nemo.forward(&b, &tiny.model, 2));
}

test "nemo resident placement gives the same logits bit for bit" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const mapped = try Tiny.create(gpa, 0x5eed);
    defer mapped.destroy(gpa);
    const placed = try Tiny.create(gpa, 0x5eed);
    defer placed.destroy(gpa);
    var a = try mapped.alloc(gpa, &tp.exec);
    defer a.free();
    var b = try placed.alloc(gpa, &tp.exec);
    defer b.free();

    const before = placed.model.gdp[0].wq.data.ptr;
    const bytes = try loader.placeResident(gpa, testing.io, &placed.model);
    try testing.expect(bytes > 0);
    try testing.expect(placed.model.gdp[0].wq.data.ptr != before);
    try testing.expectEqualSlices(u8, mapped.model.gdp[0].wq.data, placed.model.gdp[0].wq.data);

    for (tokens) |tok| {
        const want = try gpa.dupe(f32, try nemo.forward(&a, &mapped.model, tok));
        defer gpa.free(want);
        try testing.expectEqualSlices(f32, want, try nemo.forward(&b, &placed.model, tok));
    }
}

test "nemo copied state continues like the original bit for bit" {
    const gpa = testing.allocator;
    const tp = try TestPool.start();
    defer tp.stop();
    const tiny = try Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var a = try tiny.alloc(gpa, &tp.exec);
    defer a.free();
    var b = try tiny.alloc(gpa, &tp.exec);
    defer b.free();
    var c = try tiny.alloc(gpa, &tp.exec);
    defer c.free();

    _ = try nemo.prefill(&a, &tiny.model, &tokens);
    b.copyFrom(&a);
    // A used state must give way to the copy completely.
    _ = try nemo.forward(&c, &tiny.model, 3);
    _ = try nemo.forward(&c, &tiny.model, 1);
    c.copyFrom(&a);

    for ([_]u32{ 2, 4, 1 }) |tok| {
        const want = try gpa.dupe(f32, try nemo.forward(&a, &tiny.model, tok));
        defer gpa.free(want);
        try testing.expectEqualSlices(f32, want, try nemo.forward(&b, &tiny.model, tok));
        try testing.expectEqualSlices(f32, want, try nemo.forward(&c, &tiny.model, tok));
    }
}
