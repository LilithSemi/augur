const std = @import("std");
const a = @import("anvil");
const g = @import("gdp_ir.zig");
const nemo = @import("../nemo.zig");
const L = g.Layout;
const R = @import("resident.zig");
const Block = @import("block.zig").Block;
pub const fixed = @import("fixed.zig");
pub const share = @import("share.zig");
const Pick = @import("../expert_list.zig").Pick;
const X = g.X;
const moe = @import("../latent_moe.zig");
const loader = @import("../nemo_loader.zig");
const drafts = @import("../drafts.zig");
const now = @import("../profile.zig").now;
const Context = @import("../Context.zig").Context;
const Engine = struct {
    pattern: []const @import("../NemoConfig.zig").Sublayer,
    /// One per device, in the order of the layers.
    plans: []R.Plan,
    model: *const loader.NemoModel,
    mtp: ?*const loader.MtpWeights,
    group: *Group,
    zero: []const f32,
    mtp_pos: usize = 0,
    hidden: [g.width][3072]f32 = undefined,
    inputs: [g.width * 9216]f32 = undefined,
    packets: [g.width * 788]f32 = undefined,
    sums: [g.width * 768]f32 = undefined,
    fn last(e: *const Engine) *R.Plan {
        return &e.plans[e.plans.len - 1];
    }
    fn reset(e: *Engine) !void {
        e.mtp_pos = 0;
        for (e.plans) |*p| {
            for (p.share.gdp.from..p.share.gdp.to) |i| {
                p.slots[i] = .{};
                try p.state.upload(p.session, p.bankAt(i, 0), e.zero);
            }
            p.sparse_len = @splat(0);
            p.pending = @splat(0);
        }
    }
    fn keep(e: *Engine, k: usize) !void {
        for (e.plans) |*p| {
            for (p.slots[p.share.gdp.from..p.share.gdp.to]) |*s| try s.keep(if (k > g.window_banks) 1 else k);
            for (p.share.sparse.from..p.share.sparse.to) |i| try p.keepSparse(i, k);
        }
    }
    /// Takes the live banks of another record of this conversation, with `pos` tokens in it.
    fn rewind(e: *Engine, banks: *const [32]Bank, pos: usize) void {
        for (e.plans) |*p| {
            p.slots = banks.*;
            p.sparse_len = @splat(pos);
            p.pending = @splat(0);
        }
    }
    /// Moves the streams of `n` positions from a device to the next one.
    fn hand(e: *Engine, from: *R.Plan, to: *R.Plan, n: usize) !void {
        const streams = e.inputs[0 .. n * 9216];
        try from.work.download(from.session, 0, streams);
        try to.work.upload(to.session, 0, streams);
    }
    fn forward(e: *Engine, tokens: []const u32, save: bool, head: bool) ![3]u32 {
        const n = tokens.len;
        const inputs = &e.inputs;
        for (tokens, 0..) |token, t| try nemo.embedStreams(inputs[t * 9216 ..][0..9216], e.model, token);
        const first = &e.plans[0];
        try first.work.upload(first.session, 0, inputs[0 .. n * 9216]);
        var ids: [3]u32 = @splat(0);
        for (e.plans, 0..) |*p, part| {
            if (part != 0) try e.hand(&e.plans[part - 1], p, n);
            try e.pass(p, n, save, if (head) ids[0..n] else null);
        }
        const p = e.last();
        if (save) try p.work.download(p.session, L.x, @as([*]f32, @ptrCast(&e.hidden))[0 .. n * 3072]);
        return ids;
    }
    /// Runs the layers of one device.
    fn pass(e: *Engine, p: *R.Plan, n: usize, save: bool, ids: ?[]u32) !void {
        const pattern = e.pattern;
        const end = p.share.steps.to;
        var routed = false;
        var i = p.share.steps.from;
        while (i < end) {
            const layer = e.model.slot_of[i];
            const slot = e.model.slot_of[i + 1];
            if (pattern[i + 1] == .dense) {
                try p.denseStep(n, layer, slot, save, if (i + 2 == pattern.len) ids else null);
                i += 2;
                continue;
            }
            if (pattern[i + 1] != .moe) {
                var b = R.Batch{ .n = n, .slot = 0, .layer = layer };
                b.mixer(try p.slots[layer].begin(n, layer));
                b.advance();
                try p.submit(&b, null);
                i += 1;
                continue;
            }
            const packet = e.packets[0 .. 788 * n];
            const out = e.sums[0 .. 768 * n];
            if (!routed) try p.route(n, slot, packet);
            const own = moe.ModelExperts{ .model = e.model, .moe_slot = slot };
            _ = e.group.setupBeside(own.experts(), packet, out, p.heldOf(slot));
            if (pattern[i] == .gdp) try p.overlap(n, layer, slot, e.group) else try p.sparseOverlap(n, layer, slot, e.group);
            if (e.group.err) |err| return err;
            const following: ?usize = if (i + 3 < end and pattern[i + 3] == .moe) e.model.slot_of[i + 3] else null;
            try p.finish(n, slot, out, e.group.on_device, following, packet);
            routed = following != null;
            i += 2;
        }
    }
    fn draft(e: *Engine, token: u32, hidden: []const f32, remember: bool) !u32 {
        const p = e.last();
        var seed: [6144]f32 = undefined;
        try nemo.embedRow(seed[0..3072], e.model, token);
        @memcpy(seed[3072..], hidden);
        try p.work.upload(p.session, L.activated, &seed);
        var b = R.Batch{ .n = 1, .layer = 0, .slot = 1, .head = p.head };
        b.draftBegin();
        if (remember) b.len -= 7;
        try p.mtpSubmit(&b, null);
        b.len = 0;
        try b.sparse(0, e.mtp_pos, R.mtpCache);
        e.mtp_pos += 1;
        if (remember) {
            b.len = 6;
            try p.mtpSubmit(&b, null);
            return 0;
        }
        b.shared();
        var packet: [788]f32 = undefined;
        var out: [768]f32 = undefined;
        try p.work.download(p.session, X.packet, &packet);
        const own = moe.MtpExperts{ .weights = e.mtp.? };
        try p.mtpSubmit(&b, e.group.setup(own.experts(), &packet, &out));
        if (e.group.err) |err| return err;
        try p.work.upload(p.session, X.sum, &out);
        b.len = 0;
        b.draftEnd();
        try p.mtpSubmit(&b, null);
        var id: [1]u32 = undefined;
        try p.work.download(p.session, X.ids, @ptrCast(id[0..]));
        return id[0];
    }
};

const Group = @import("group.zig").Group;
const Bank = @import("chain.zig").Slots;
const Config = @import("../NemoConfig.zig").NemoConfig;
const Sublayer = @import("../NemoConfig.zig").Sublayer;
const Kernels = @import("../mxfp4_int.zig").Kernels;
const Allocator = std.mem.Allocator;
pub const capacity = g.S.window;
const vocab = 262144;

pub fn supports(c: Config) bool {
    const pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    if (c.kinds.len != pattern.len) return false;
    for (c.kinds, pattern) |kind, ch| {
        const expected: u8 = switch (kind) {
            .gdp => 'M',
            .sparse_attn => '*',
            .dense => '-',
            .moe => 'E',
        };
        if (ch != expected) return false;
    }
    return c.dim == 3072 and c.ffn_hidden_dim == 12288 and c.vocab_size == vocab and c.norm_eps == 1e-5 and
        c.n_heads == 16 and c.n_kv_heads == 1 and c.head_dim == 256 and c.gdp.n_qk_heads == 24 and c.gdp.n_v_heads == 24 and
        c.gdp.qk_head_dim == 128 and c.gdp.v_head_dim == 64 and c.gdp.conv_kernel_size == 4 and c.gdp.num_householder == 3 and
        c.moe.num_experts == 512 and c.moe.num_experts_per_tok == 10 and c.moe.num_shared_experts == 1 and
        c.moe.expert_hidden_dim == 4096 and c.moe.expert_latent_dim == 768 and c.moe.routed_scale == 3.16 and
        c.dsa.topk == 2048 and c.dsa.n_heads == 4 and c.dsa.head_dim == 128;
}

const Need = @import("../jit.zig").Need;
pub const max_slots = g.lanes;
pub const Head = R.Head;
pub const Format = R.Format;
pub const batch_min = 8;
const state_words = R.stateWords(.whole);
pub const block_bytes = @import("block.zig").extra_bytes + R.scratch_bytes;

/// Device memory for `slots` conversations. The room for the drafting head is always taken.
pub fn deviceNeed(slots: usize, block_prefill: bool, head: Head, format: Format) Need {
    const bytes = R.planBytes(.whole, slots, head, format);
    return .{ .weights = bytes.weights, .other = bytes.other + Need.session + (if (block_prefill) block_bytes else if (slots >= batch_min) R.scratch_bytes else 0) };
}

/// What one device holds: its layers and the state of all conversations for them.
pub const Part = struct {
    device: a.Device,
    session: a.Session,
    plan: R.Plan,
    tiles: ?R.Products = null,

    fn init(alloc: Allocator, progs: *R.Programs, ordinal: u32, held: share.Share, model: *const loader.NemoModel, mtp: ?*const loader.MtpWeights, slots: usize, zero: []const f32) !Part {
        var gpu = try a.nvidia.createDevice(alloc, ordinal);
        errdefer gpu.deinit();
        var session = try gpu.createSession(alloc, try a.TenantId.init(1));
        errdefer session.deinit();
        const format: Format = if (model.four_bit) .q4 else .q8;
        var plan = try R.Plan.initSlots(session, progs, held, slots, try R.Head.of(model.output), format);
        errdefer plan.deinit();
        const gw = try alloc.alloc(u8, R.mixerBytes(format));
        defer alloc.free(gw);
        const gm = try alloc.alloc(f32, g.meta);
        defer alloc.free(gm);
        const ew = try alloc.alloc(u8, R.moeBytes(format));
        defer alloc.free(ew);
        const em = try alloc.alloc(f32, X.count);
        defer alloc.free(em);
        for (held.gdp.from..held.gdp.to) |i| {
            try R.packMixer(model.gdp[i], format, gw, gm);
            try plan.loadMixer(i, gw, gm, zero);
        }
        for (held.moe.from..held.moe.to) |i| {
            try R.packMoe(model.moe[i], format, ew, em);
            try plan.loadMoe(i, ew, em);
        }
        for (held.sparse.from..held.sparse.to) |i| try plan.loadSparse(i, model.sparse[i], alloc);
        try plan.loadTail(alloc, model);
        if (held.last) if (mtp) |w| try plan.mtpLoad(w, alloc);
        return .{ .device = gpu, .session = session, .plan = plan };
    }
    fn deviceBytes(part: *const Part) usize {
        const p = &part.plan;
        var bytes = p.gw.raw.count + p.ew.raw.count + 4 * (p.work.raw.count + p.gm.raw.count + p.em.raw.count);
        bytes += p.state.raw.byte_count;
        if (part.tiles) |tiles| bytes += tiles.gw.raw.byte_count + tiles.ew.raw.byte_count;
        return bytes;
    }
    fn deinit(part: *Part) void {
        if (part.tiles) |*tiles| tiles.deinit();
        part.plan.deinit();
        part.session.deinit();
        part.device.deinit();
    }
};

pub const Model = struct {
    block: ?*Block = null,
    meter: ?*std.atomic.Value(u64) = null,
    prompt_span: ?*std.atomic.Value(usize) = null,
    block_limit: usize = g.Long.maximum,
    block_tokens: usize = 0,
    failure: ?anyerror = null,
    parts: []Part,
    zero: []f32,
    gpa: Allocator,
    /// Allocated by itself, because every slot keeps its address.
    fixed: ?*fixed.Fixed = null,
    taken: [max_slots]bool = @splat(false),
    count: usize = 0,
    /// Each cut gets its layers, and the devices run them in turn. Block prefill needs all of the
    /// layers on one device.
    pub fn init(alloc: Allocator, pattern: []const Sublayer, cuts: []const share.Cut, model: *const loader.NemoModel, mtp: ?*const loader.MtpWeights, slots: usize, block_prefill: bool) !Model {
        if (slots == 0 or slots > max_slots) return error.ResidentCapacity;
        var held: [share.max_parts]share.Share = undefined;
        const shares = try share.split(pattern, cuts, &held);
        if (block_prefill and shares.len != 1) return error.BadSplit;
        var progs = try R.Programs.init(alloc);
        defer progs.deinit();
        const zero = try alloc.alloc(f32, g.version);
        errdefer alloc.free(zero);
        @memset(zero, 0);
        const parts = try alloc.alloc(Part, shares.len);
        errdefer alloc.free(parts);
        var made: usize = 0;
        errdefer for (parts[0..made]) |*part| part.deinit();
        for (parts, cuts, shares) |*part, cut, own| {
            part.* = try Part.init(alloc, &progs, cut.ordinal, own, model, mtp, slots, zero);
            made += 1;
        }
        var owner = Model{ .parts = parts, .zero = zero, .gpa = alloc, .count = slots };
        if (block_prefill) owner.block = Block.create(alloc, &parts[0].plan) catch |err| {
            owner.failure = err;
            owner.block_limit = 0;
            return owner;
        };
        if (owner.block == null and slots >= batch_min) for (parts) |*part| {
            part.tiles = try R.Products.init(&part.plan, alloc);
        };
        return owner;
    }
    /// The first device.
    pub fn ordinal(m: *const Model) u32 {
        return m.parts[0].device.info().id.ordinal;
    }
    /// Puts the first `limit` picks on the device, or fewer when it has no room for them and
    /// `spare` more bytes. Call it before the first slot opens. Returns how many it has. It works
    /// only when one device has all of the layers.
    pub fn fixExperts(m: *Model, model: *const loader.NemoModel, picks: []const Pick, limit: usize, spare: usize) !usize {
        std.debug.assert(m.fixed == null);
        if (picks.len == 0) return 0;
        if (m.parts.len != 1) return error.BadSplit;
        const part = &m.parts[0];
        var made = try fixed.Fixed.init(m.gpa, part.session, @min(picks.len, limit), spare) orelse return 0;
        errdefer made.deinit();
        const bytes = try m.gpa.alloc(u8, fixed.expert_bytes);
        defer m.gpa.free(bytes);
        for (picks[0..made.count], 0..) |pick, i| {
            try made.put(i, pick, try model.expert(pick.layer, pick.id, .w1), try model.expert(pick.layer, pick.id, .w2), bytes);
        }
        try made.publish();
        const own = try m.gpa.create(fixed.Fixed);
        own.* = made;
        m.fixed = own;
        part.plan.fixed = own;
        return own.count;
    }
    pub fn startWarmup(m: *Model, model: *const loader.NemoModel) void {
        const b = m.block orelse return;
        if (b.registered or b.warmer != null or m.failure != null) return;
        b.startWarmup(model) catch |err| m.disable(err);
    }
    fn disable(m: *Model, err: anyerror) void {
        m.failure = err;
        m.block_limit = 0;
        if (m.prompt_span) |span| span.store(0, .release);
        if (m.block) |b| {
            m.block = null;
            b.destroy(m.gpa);
            if (m.meter) |meter| meter.store(m.deviceBytes(), .monotonic);
        }
    }
    pub fn warming(m: *const Model) bool {
        const b = m.block orelse return false;
        return m.failure == null and b.warmer != null;
    }
    pub fn readyForIdle(m: *const Model) bool {
        const b = m.block orelse return false;
        return b.next < b.warmed.load(.acquire);
    }
    pub fn stopWarmup(m: *Model) void {
        if (m.warming()) m.block.?.cancelRegistration();
    }
    pub fn idle(m: *Model) bool {
        if (m.failure != null) return false;
        const b = m.block orelse return false;
        const pending = b.idle() catch |err| {
            m.disable(err);
            return false;
        };
        if (b.registered) if (m.prompt_span) |span| span.store(m.block_limit, .release);
        return pending;
    }
    pub fn deviceBytes(m: *const Model) usize {
        var bytes: usize = 0;
        for (m.parts) |*part| bytes += part.deviceBytes();
        if (m.fixed) |own| bytes += own.deviceBytes();
        if (m.block) |b| {
            bytes += 4 * b.work.raw.count + b.products.gw.raw.count + b.products.ew.raw.count;
            for (b.slabs) |slab| bytes += slab.raw.count;
        }
        return bytes;
    }

    pub fn prove(m: *Model) !void {
        for (m.parts) |*part| {
            try part.plan.prove();
            if (part.tiles) |*tiles| try tiles.prove(&part.plan);
        }
        if (m.block) |b| try b.prove(&m.parts[0].plan);
    }

    pub fn deinit(m: *Model) !void {
        if (m.prompt_span) |span| span.store(0, .release);
        if (m.block) |b| b.join();
        for (m.parts) |*part| try part.session.synchronize();
        if (m.block) |b| b.destroy(m.gpa);
        m.gpa.free(m.zero);
        if (m.fixed) |own| {
            own.deinit();
            m.gpa.destroy(own);
        }
        for (m.parts) |*part| part.deinit();
        m.gpa.free(m.parts);
    }
};

/// Most positions in the next prefill block. The device ranks the history past the selection size,
/// and long blocks then give uneven times on a busy host.
fn blockLimit(pos: usize) usize {
    return if (pos + g.width > 2048) g.unroll else g.width;
}

test "Nemo resident prefill uses short blocks once the history is ranked" {
    try std.testing.expectEqual(g.width, blockLimit(0));
    try std.testing.expectEqual(g.width, blockLimit(2048 - g.width));
    try std.testing.expectEqual(g.unroll, blockLimit(2049 - g.width));
    try std.testing.expectEqual(g.unroll, blockLimit(7000));
}

pub fn stepBatch(owner: *Model, slots: []const *Slot, tokens: []const u32) !void {
    const n = slots.len;
    if (n == 0 or n > owner.count or n != tokens.len) return error.Malformed;
    var seen: [max_slots]bool = @splat(false);
    for (slots, tokens) |s, token| {
        if (s.owner != owner or s.invalid or s.pos >= s.limit or token >= vocab or seen[s.index]) return error.Malformed;
        seen[s.index] = true;
    }
    errdefer for (slots) |s| {
        s.invalid = true;
    };
    const e = &slots[0].engine;
    var longest: usize = 0;
    for (slots, tokens, 0..) |s, token, row| {
        try s.materialize();
        if (s.pos == 0) try s.engine.reset();
        if (s.engine.mtp != null and s.pos != 0) _ = try s.engine.draft(token, &s.engine.hidden[0], true);
        longest = @max(longest, s.pos);
        try nemo.embedStreams(e.inputs[row * 9216 ..][0..9216], e.model, token);
    }
    const first = &owner.parts[0].plan;
    try first.work.upload(first.session, 0, e.inputs[0 .. n * 9216]);
    for (owner.parts, 0..) |*part, k| {
        if (k != 0) try e.hand(&owner.parts[k - 1].plan, &part.plan, n);
        const tiles: ?*R.Products = if (part.tiles) |*own| own else if (owner.block) |b| &b.products else null;
        try passBatch(&part.plan, tiles, slots, k, longest);
    }
    const p = &owner.parts[owner.parts.len - 1].plan;
    for (slots, tokens, 0..) |s, token, row| {
        try s.publish(row);
        if (s.engine.mtp != null) try p.work.download(p.session, L.x + row * g.dim, &s.engine.hidden[0]);
        for (s.engine.plans) |*own| {
            for (own.slots[own.share.gdp.from..own.share.gdp.to]) |*bank| try bank.keep(1);
            own.sparse_len = @splat(s.pos + 1);
        }
        s.history[s.pos] = token;
        s.pos += 1;
    }
}

/// Runs the layers of device `part` for one position of each slot. The streams are there already.
fn passBatch(p: *R.Plan, tiles: ?*R.Products, slots: []const *Slot, part: usize, longest: usize) !void {
    const n = slots.len;
    const e = &slots[0].engine;
    p.independent = true;
    defer p.independent = false;
    var records: [max_slots][g.record_words]u32 = undefined;
    for (slots, records[0..n]) |s, *record| {
        const own = &s.engine.plans[part];
        for (own.share.gdp.from..own.share.gdp.to) |l| {
            const pair = try own.slots[l].begin(1, l);
            record[2 * l] = own.bank_base +% pair[0];
            record[2 * l + 1] = own.bank_base +% pair[1];
        }
        record[64] = @intCast(s.pos);
        record[65] = own.cache_base;
    }
    try p.work.upload(p.session, g.records, @ptrCast(std.mem.asBytes(&records)[0 .. n * g.record_words * 4]));
    const packet = e.packets[0 .. 788 * n];
    const sums = e.sums[0 .. 768 * n];
    const end = p.share.steps.to;
    var routed = false;
    var i = p.share.steps.from;
    while (i < end) {
        const layer = e.model.slot_of[i];
        const slot = e.model.slot_of[i + 1];
        const dense = e.pattern[i + 1] == .dense;
        const experts = e.pattern[i + 1] == .moe;
        var b = R.Batch{ .independent = true, .n = n, .layer = layer, .slot = if (experts) slot else 0, .head = p.head };
        if (e.pattern[i] == .gdp) b.mixer(@splat(0)) else try b.sparse(layer, longest, R.cacheOffset(layer));
        if (!experts) {
            if (dense) b.dense(slot) else b.advance();
            if (tiles) |own| try own.prepare(p, e.pattern[i] == .gdp, layer, dense, false, slot);
            {
                p.wide = tiles;
                defer p.wide = null;
                try p.submit(&b, null);
            }
            if (dense and slot == 3) {
                // The tiles have no copy of the output head.
                var last = R.Batch{ .independent = true, .n = n, .layer = 0, .slot = 0, .head = p.head };
                last.scores();
                try p.submit(&last, null);
            }
            i += if (dense) @as(usize, 2) else 1;
            continue;
        }
        if (!routed) try p.route(n, slot, packet);
        const own = moe.ModelExperts{ .model = e.model, .moe_slot = slot };
        _ = e.group.setupBeside(own.experts(), packet, sums, p.heldOf(slot));
        b.shared();
        if (e.group.on_device) b.fixedExperts();
        b.tiles = tiles;
        b.is_gdp = e.pattern[i] == .gdp;
        try p.submitBeside(&b, e.group);
        if (e.group.err) |err| return err;
        const next: ?usize = if (i + 3 < end and e.pattern[i + 3] == .moe) e.model.slot_of[i + 3] else null;
        try p.finish(n, slot, sums, e.group.on_device, next, packet);
        routed = next != null;
        i += 2;
    }
}

pub const Slot = struct {
    arena: std.heap.ArenaAllocator,
    owner: *Model,
    index: usize,
    engine: Engine,
    group: Group,
    scores: []f32,
    pos: usize = 0,
    limit: usize,
    passes: usize = 0,
    drafts: usize = 0,
    accepted: usize = 0,
    /// Lets the running times and the last drafts say if a pass takes a draft.
    adaptive: bool = false,
    costs: drafts.Costs = .{},
    trust: drafts.Trust = .{},
    invalid: bool = false,
    history: [capacity]u32 = undefined,
    epoch: u64 = 0,
    replay: bool = false,
    fn feed(s: *Slot, ids: []const u32) !void {
        const owner = s.owner;
        const limit = @min(g.Long.maximum, owner.block_limit);
        if (limit < 512 or ids.len < 512) return s.small(ids);
        const b = owner.block orelse return s.small(ids);
        if (!b.registered) return s.small(ids);
        if (s.pos == 0) try s.engine.reset();
        var rest = ids;
        while (rest.len >= 512) {
            const n = @min(rest.len, limit);
            s.long(b, rest[0..n], n == rest.len) catch |err| {
                try s.engine.plans[0].session.synchronize();
                owner.disable(err);
                const keep = s.pos;
                s.reset();
                if (keep != 0) try s.small(s.history[0..keep]);
                return s.small(rest);
            };
            for (rest[0..n]) |token| {
                s.history[s.pos] = token;
                s.pos += 1;
            }
            owner.block_tokens += n;
            rest = rest[n..];
        }
        if (rest.len != 0) try s.small(rest);
    }

    fn long(s: *Slot, b: *Block, ids: []const u32, last: bool) !void {
        const e = &s.engine;
        const p = &e.plans[0];
        const step_size = g.Long.tile;
        p.wide = &b.products;
        defer p.wide = null;
        var i: usize = 0;
        while (i < e.pattern.len) {
            const layer = e.model.slot_of[i];
            const slot = e.model.slot_of[i + 1];
            const dense = e.pattern[i + 1] == .dense;
            const routed = e.pattern[i + 1] == .moe;
            const final = dense and slot == 3;
            if (ids.len >= step_size) try b.products.prepare(p, e.pattern[i] == .gdp, layer, dense, routed, slot);
            var t: usize = 0;
            while (t < ids.len) : (t += step_size) {
                const n: usize = @min(step_size, ids.len - t);
                if (i == 0) {
                    for (ids[t..][0..n], 0..) |token, j| try nemo.embedStreams(e.inputs[j * 9216 ..][0..9216], e.model, token);
                    try p.work.upload(p.session, 0, e.inputs[0 .. n * 9216]);
                } else try b.move(p, false, g.Long.residual + t * 9216, 0, n * 9216);
                if (dense) {
                    try p.denseStep(n, layer, slot, final, null);
                } else {
                    var batch = R.Batch{ .n = n, .layer = layer, .slot = if (routed) slot else 0 };
                    if (routed) batch.route();
                    if (e.pattern[i] == .gdp) {
                        batch.mixer(try p.slots[layer].begin(n, layer));
                    } else {
                        try batch.sparse(layer, p.sparse_len[layer], R.cacheOffset(layer));
                        p.sparse_len[layer] += n;
                    }
                    if (routed) batch.shared() else batch.advance();
                    try p.submit(&batch, null);
                }
                if (e.pattern[i] == .gdp) try p.slots[layer].keep(if (n > g.window_banks) 1 else n);
                if (routed) {
                    try p.work.download(p.session, X.packet, b.packet[t * 788 ..][0 .. n * 788]);
                    try b.move(p, true, g.Long.shared + t * 3072, X.shared, n * 3072);
                }
                if (!final) {
                    try b.move(p, true, g.Long.residual + t * 9216, if (routed) L.result else 0, n * 9216);
                    continue;
                }
                if (last and t + n == ids.len) {
                    try p.scoreLast(n);
                    try s.publish(0);
                }
                if (e.mtp != null) {
                    const previous = e.hidden[0];
                    try p.work.download(p.session, L.x, @as([*]f32, @ptrCast(&e.hidden))[0 .. n * 3072]);
                    if (s.pos + t != 0) _ = try e.draft(ids[t], &previous, true);
                    for (1..n) |j| _ = try e.draft(ids[t + j], &e.hidden[j - 1], true);
                    e.hidden[0] = e.hidden[n - 1];
                }
            }
            if (routed) {
                try b.experts(s.group.s.integer.?, slot, ids.len);
                t = 0;
                while (t < ids.len) : (t += step_size) {
                    const n: usize = @min(step_size, ids.len - t);
                    try b.move(p, false, g.Long.residual + t * 9216, L.result, n * 9216);
                    try b.move(p, false, g.Long.shared + t * 3072, X.shared, n * 3072);
                    try b.gather(p, t, n);
                    var batch = R.Batch{ .n = n, .slot = slot, .layer = 0 };
                    batch.combine();
                    try p.submit(&batch, null);
                    try b.move(p, true, g.Long.residual + t * 9216, 0, n * 9216);
                }
            }
            i += if (dense or routed) @as(usize, 2) else 1;
        }
    }

    pub fn save(s: *Slot, m: *Mark) void {
        s.epoch +%= 1;
        m.owner = s;
        m.epoch = s.epoch;
        m.pos = s.pos;
        @memcpy(m.history[0..s.pos], s.history[0..s.pos]);
        if (s.pos == 0) return;
        @memcpy(&m.scores, s.scores);
        m.fast = !s.replay and !s.invalid;
        if (!m.fast) return;
        if (s.engine.mtp != null) m.hidden = s.engine.hidden[0];
        for (s.engine.plans) |*p| for (p.share.gdp.from..p.share.gdp.to) |i| {
            p.slots[i].pin();
            m.banks[i] = p.slots[i];
        };
    }
    pub fn restore(s: *Slot, m: *const Mark) void {
        const fast = m.pos != 0 and m.fast and m.owner == s and m.epoch == s.epoch and !s.invalid;
        s.invalid = false;
        s.pos = m.pos;
        @memcpy(s.history[0..m.pos], m.history[0..m.pos]);
        if (m.pos != 0) @memcpy(s.scores, &m.scores);
        s.replay = m.pos != 0 and !fast;
        if (!fast) {
            s.epoch +%= 1;
            return;
        }
        s.engine.rewind(&m.banks, m.pos);
        if (s.engine.mtp != null) {
            s.engine.mtp_pos = m.pos - 1;
            s.engine.hidden[0] = m.hidden;
        }
    }
    fn materialize(s: *Slot) !void {
        if (!s.replay) return;
        const n = s.pos;
        s.replay = false;
        s.pos = 0;
        try s.feed(s.history[0..n]);
    }
    pub fn copyFrom(s: *Slot, src: *const Slot) !void {
        if (s == src) return;
        if (src.invalid or src.pos > s.limit or s.engine.model != src.engine.model) return error.Malformed;
        s.reset();
        if (src.pos == 0) return;
        errdefer s.invalid = true;
        if (src.replay) return s.prefill(src.history[0..src.pos]);
        for (s.engine.plans, src.engine.plans) |*to, *from| {
            const own = to.share;
            for (own.gdp.from..own.gdp.to) |i| try copyRange(to, from, to.bankAt(i, 0), from.bankAt(i, from.slots[i].ids[0]), g.version);
            for (own.sparse.from..own.sparse.to) |i| try copyRange(to, from, to.cacheAt(i), from.cacheAt(i), src.pos * 640);
            if (own.last and src.engine.mtp_pos != 0) try copyRange(to, from, to.cacheAt(8), from.cacheAt(8), src.engine.mtp_pos * 640);
        }
        s.engine.rewind(&@splat(.{}), src.pos);
        s.engine.mtp_pos = src.engine.mtp_pos;
        if (s.engine.mtp != null) s.engine.hidden[0] = src.engine.hidden[0];
        s.pos = src.pos;
        @memcpy(s.history[0..s.pos], src.history[0..s.pos]);
        @memcpy(s.scores, src.scores);
    }
    fn copyRange(to: *R.Plan, from: *const R.Plan, at: usize, source: usize, len: usize) !void {
        const fence = try to.session.enqueueTransfer(.{ .copy = .{
            .source = from.state.raw,
            .destination = to.state.raw,
            .source_offset = 4 * source,
            .destination_offset = 4 * at,
            .byte_count = 4 * len,
        } });
        try fence.wait(to.session);
    }
    pub fn create(alloc: Allocator, exec: *const Context, owner: *Model, model: *const loader.NemoModel, c: Config, mtp: ?*const loader.MtpWeights, kernels: *const Kernels, window: u32) !*Slot {
        if (window == 0 or window > capacity) return error.Unsupported;
        const s = try alloc.create(Slot);
        errdefer alloc.destroy(s);
        const index = std.mem.indexOfScalar(bool, owner.taken[0..owner.count], false) orelse return error.Unsupported;
        s.* = .{ .owner = owner, .index = index, .arena = .init(alloc), .engine = undefined, .group = undefined, .scores = undefined, .limit = window };
        errdefer s.arena.deinit();
        const allocator = s.arena.allocator();
        s.scores = try allocator.alloc(f32, vocab);
        const ms = try allocator.create(moe.State);
        ms.* = try moe.State.alloc(allocator, exec, moe.Shape.fromConfig(c));
        try ms.useInteger(allocator, kernels);
        ms.expert_ways = 32;
        s.group = .{ .exec = exec.*, .s = ms, .scratch = try moe.IntegerScratch.alloc(allocator, ms.shape, g.width) };
        const plans = try allocator.alloc(R.Plan, owner.parts.len);
        for (plans, owner.parts) |*p, *part| {
            // The dispatcher serializes work. Only the recurrent and KV buffers persist.
            p.* = part.plan;
            p.seat(index);
        }
        s.engine = .{ .pattern = c.kinds, .plans = plans, .model = model, .mtp = mtp, .group = &s.group, .zero = owner.zero };
        owner.taken[index] = true;
        return s;
    }
    pub fn destroy(s: *Slot, alloc: Allocator) void {
        s.owner.taken[s.index] = false;
        s.arena.deinit();
        alloc.destroy(s);
    }
    pub fn reset(s: *Slot) void {
        s.epoch +%= 1;
        s.replay = false;
        s.pos = 0;
        s.invalid = false;
        s.trust = .{};
    }
    fn publish(s: *Slot, row: usize) !void {
        const p = s.engine.last();
        try p.work.download(p.session, X.head + row * vocab, s.scores);
    }
    pub fn prefill(s: *Slot, ids: []const u32) !void {
        if (s.invalid or ids.len == 0 or ids.len > s.limit - s.pos) return error.Malformed;
        for (ids) |id| if (id >= vocab) return error.Malformed;
        // Block reads need every shard pinned, and a busy server has few pauses to pin them in.
        if (ids.len > 1 and s.owner.readyForIdle()) _ = s.owner.idle();
        errdefer s.invalid = true;
        try s.materialize();
        try s.feed(ids);
    }
    fn small(s: *Slot, ids: []const u32) !void {
        const e = &s.engine;
        if (s.pos == 0) try e.reset();
        var rest = ids;
        while (rest.len > 0) {
            const n = @min(rest.len, blockLimit(s.pos));
            const last = n == rest.len;
            if (e.mtp != null and s.pos != 0) _ = try e.draft(rest[0], &e.hidden[0], true);
            _ = try e.forward(rest[0..n], e.mtp != null or last, false);
            if (last) {
                // The draft head reuses the score workspace, so read the scores first.
                try e.last().scoreLast(n);
                try s.publish(0);
            }
            try e.keep(n);
            if (e.mtp != null and n > 1) {
                for (1..n) |i| _ = try e.draft(rest[i], &e.hidden[i - 1], true);
                e.hidden[0] = e.hidden[n - 1];
            }
            for (rest[0..n]) |id| {
                s.history[s.pos] = id;
                s.pos += 1;
            }
            rest = rest[n..];
        }
    }
    pub fn step(s: *Slot, token: u32, ask: *drafts.Ask) !void {
        if (s.invalid or token >= vocab or s.pos >= s.limit) return error.Malformed;
        const e = &s.engine;
        ask.accepted = 0;
        ask.next = null;
        const prices = if (s.adaptive) s.costs.prices() else null;
        const t0 = now();
        s.trust.begin(token);
        if (s.pos == 0 or e.mtp == null or s.limit - s.pos == 1 or !s.trust.more(prices, @min(ask.room, 1))) {
            try s.prefill(&.{token});
            if (e.mtp != null) s.costs.observe(.{ .rows = 1, .drafts = 0, .tokens = 1, .draft_ns = 0, .pass_ns = now() - t0 });
            return;
        }
        errdefer s.invalid = true;
        try s.materialize();
        const proposed = try e.draft(token, &e.hidden[0], false);
        // The card gives no certainty for its draft. It is made already, so the pass checks it.
        _ = s.trust.take(null, proposed, unknown);
        const t1 = now();
        _ = try e.forward(&.{ token, proposed }, true, true);
        ask.out[0] = proposed;
        // The next draft reuses the head workspace, so the scores come first.
        try s.publish(0);
        ask.settle(1, &.{s.scores});
        const take = ask.accepted;
        try e.keep(1 + take);
        if (take != 0) {
            try s.publish(1);
            _ = try e.draft(proposed, &e.hidden[0], true);
            e.hidden[0] = e.hidden[1];
        }
        s.trust.finish(take);
        s.costs.observe(.{ .rows = 2, .drafts = 1, .tokens = 1 + take, .draft_ns = t1 - t0, .pass_ns = now() - t1 });
        s.history[s.pos] = token;
        if (take != 0) s.history[s.pos + 1] = proposed;
        s.pos += 1 + take;
        s.passes += 1;
        s.drafts += 1;
        s.accepted += take;
    }
};

/// Stands in for the certainty of a draft when the head gives none.
const unknown = 0.6;

pub const Mark = struct {
    owner: *Slot,
    epoch: u64,
    fast: bool,
    pos: usize,
    banks: [32]Bank,
    scores: [vocab]f32,
    hidden: [3072]f32,
    history: [capacity]u32,
};

test "Nemo resident mark restores the live bank and invalidates a stale prefix" {
    const allocator = std.testing.allocator;
    const slot = try allocator.create(Slot);
    defer allocator.destroy(slot);
    const mark = try allocator.create(Mark);
    defer allocator.destroy(mark);
    slot.* = undefined;
    slot.epoch = 0;
    slot.invalid = false;
    slot.replay = false;
    slot.pos = 2;
    slot.history[0..2].* = .{ 1, 37 };
    slot.scores = try allocator.alloc(f32, vocab);
    defer allocator.free(slot.scores);
    @memset(slot.scores, 0);
    slot.scores[5] = 17;
    slot.engine.mtp = null;
    var plans: [1]R.Plan = undefined;
    plans[0].share = .whole;
    plans[0].slots = @splat(.{});
    slot.engine.plans = &plans;
    slot.save(mark);
    slot.scores[5] = 3;
    slot.pos = 5;
    slot.restore(mark);
    try std.testing.expect(!slot.replay);
    try std.testing.expectEqual(2, plans[0].sparse_len[7]);
    try std.testing.expectEqual(17, slot.scores[5]);
    slot.reset();
    slot.restore(mark);
    try std.testing.expect(slot.replay);
    try std.testing.expectEqualSlices(u32, &.{ 1, 37 }, slot.history[0..slot.pos]);
}

test {
    _ = share;
    _ = @import("block.zig");
    _ = @import("requests.zig");
}

test "Nemo resident block workspace enters the budget once across slots" {
    const small = deviceNeed(1, false, .bf16, .q8);
    try std.testing.expect(max_slots * state_words <= std.math.maxInt(u32));
    for (1..max_slots + 1) |n| {
        const extra: usize = if (n >= batch_min) R.scratch_bytes else 0;
        try std.testing.expectEqual(small.total() + (n - 1) * state_words * 4 + extra, deviceNeed(n, false, .bf16, .q8).total());
        try std.testing.expectEqual(small.total() + (n - 1) * state_words * 4 + block_bytes, deviceNeed(n, true, .bf16, .q8).total());
    }
    const one = deviceNeed(1, true, .bf16, .q8);
    try std.testing.expectEqual(block_bytes, one.total() - small.total());
    try std.testing.expectEqual(block_bytes, deviceNeed(max_slots, true, .bf16, .q8).total() - deviceNeed(max_slots, false, .bf16, .q8).total() + R.scratch_bytes);
    try std.testing.expectEqual(4 * (4 * 32 * g.version + 9 * g.S.cache_len), deviceNeed(2, true, .bf16, .q8).total() - one.total());
}

test "NVIDIA Nemo resident placement checks the programs and counts the workspace" {
    try @import("../card_test.zig").need();
    const alloc = std.testing.allocator;
    var gpu = try a.nvidia.createDevice(alloc, 0);
    defer gpu.deinit();
    var session = try gpu.createSession(alloc, try a.TenantId.init(1));
    defer session.deinit();
    // Anvil makes the staging area for programs with the first upload. Weights are that upload in
    // `Model.init`, and this plan has none.
    var first = try session.createBuffer(f32, 1, .device_local);
    defer first.deinit(session) catch unreachable;
    try first.upload(session, 0, &.{0});
    var progs = try R.Programs.init(alloc);
    defer progs.deinit();
    var plan = try R.Plan.init(session, &progs, .whole);
    defer plan.deinit();
    var parts = [_]Part{.{ .device = gpu, .session = session, .plan = plan }};
    var m = Model{ .parts = &parts, .zero = &.{}, .gpa = alloc, .count = 1 };
    try std.testing.expectEqual(deviceNeed(1, false, .bf16, .q8).total() - Need.session, m.deviceBytes());
    m.block = try Block.create(alloc, &parts[0].plan);
    defer m.block.?.destroy(alloc);
    try std.testing.expectEqual(deviceNeed(1, true, .bf16, .q8).total() - Need.session, m.deviceBytes());
    try m.prove();
}

/// Only the last prompt of a wave can have siblings waiting for a slot.
pub const Prefix = struct {
    history: []u32,
    data: []f32,
    pub fn save(a0: Allocator, s: *Slot) !Prefix {
        const history = try a0.dupe(u32, s.history[0..s.pos]);
        errdefer a0.free(history);
        const data = try a0.alloc(f32, 32 * g.version + 8 * s.pos * 640 + vocab);
        errdefer a0.free(data);
        for (s.engine.plans) |*p| {
            const own = p.share;
            for (own.gdp.from..own.gdp.to) |i| try p.state.download(p.session, p.bankAt(i, p.slots[i].ids[0]), data[i * g.version ..][0..g.version]);
            for (own.sparse.from..own.sparse.to) |i| try p.state.download(p.session, p.cacheAt(i), data[32 * g.version + i * s.pos * 640 ..][0 .. s.pos * 640]);
        }
        @memcpy(data[data.len - vocab ..], s.scores);
        return .{ .data = data, .history = history };
    }
    pub fn free(prefix: Prefix, a0: Allocator) void {
        a0.free(prefix.history);
        a0.free(prefix.data);
    }
    pub fn restore(prefix: Prefix, s: *Slot) !void {
        const n = prefix.history.len;
        if (n > s.limit) return error.Malformed;
        s.reset();
        errdefer s.invalid = true;
        for (s.engine.plans) |*p| {
            const own = p.share;
            for (own.gdp.from..own.gdp.to) |i| try p.state.upload(p.session, p.bankAt(i, 0), prefix.data[i * g.version ..][0..g.version]);
            for (own.sparse.from..own.sparse.to) |i| try p.state.upload(p.session, p.cacheAt(i), prefix.data[32 * g.version + i * n * 640 ..][0 .. n * 640]);
        }
        s.engine.rewind(&@splat(.{}), n);
        s.pos = n;
        @memcpy(s.history[0..n], prefix.history);
        @memcpy(s.scores, prefix.data[prefix.data.len - vocab ..]);
    }
};

test "NVIDIA fixed Nemo experts give the sums of the host" {
    const alloc = std.testing.allocator;
    try @import("../card_test.zig").need();
    const T = @import("augur-weights").Tensor;
    const Mx = @import("augur-weights").Mxfp4;
    const mxi = @import("../mxfp4_int.zig");
    var gpu = try a.nvidia.createDevice(alloc, 0);
    defer gpu.deinit();
    var session = try gpu.createSession(alloc, try a.TenantId.init(1));
    defer session.deinit();
    var progs = try R.Programs.init(alloc);
    defer progs.deinit();
    var plan = try R.Plan.init(session, &progs, .first(1, 1));
    defer plan.deinit();

    // Four experts with random weights, and one block of zero input.
    const Fake = struct {
        parts: [4][4][]u8,
        fn view(ctx: *const anyopaque, e: usize, part: moe.Part) moe.Error!Mx.ExpertView {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            const p = &self.parts[e % 4];
            const at: usize = if (part == .w1) 0 else 2;
            return .{
                .w = T{ .name = "w", .dims = if (part == .w1) &.{ 4096, 384 } else &.{ 768, 2048 }, .quant = .fp4x2, .data = p[at] },
                .scale = T{ .name = "s", .dims = if (part == .w1) &.{ 4096, 24 } else &.{ 768, 128 }, .quant = .f8_e8m0, .data = p[at + 1] },
            };
        }
        fn run(_: *const anyopaque, _: usize, _: []const f32, _: []f32, _: []f32) moe.Error!void {
            unreachable;
        }
    };
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const al = arena.allocator();
    var prng = std.Random.DefaultPrng.init(7);
    const random = prng.random();
    var fake: Fake = undefined;
    for (&fake.parts) |*p| for (p, 0..) |*bytes, i| {
        bytes.* = try al.alloc(u8, if (i % 2 == 0) 4096 * 768 / 2 else 4096 * 768 / 32);
        random.bytes(bytes.*);
        if (i % 2 == 1) for (bytes.*) |*v| {
            v.* = 119 + v.* % 4;
        };
    };

    const width = 3;
    const picks = [_]Pick{ .{ .layer = 0, .id = 5 }, .{ .layer = 0, .id = 6 }, .{ .layer = 0, .id = 511 }, .{ .layer = 3, .id = 9 } };
    var own = (try fixed.Fixed.init(alloc, session, picks.len, 0)).?;
    defer own.deinit();
    const area = try al.alloc(u8, fixed.expert_bytes);
    for (picks, 0..) |pick, i| try own.put(i, pick, try Fake.view(&fake, pick.id, .w1), try Fake.view(&fake, pick.id, .w2), area);
    try own.publish();
    plan.fixed = &own;

    // The second token has none of the experts of the device, the third has all of layer 0.
    var packet: [width * 788]f32 = undefined;
    const routes = [width][10]u16{ .{ 1, 5, 9, 20, 30, 40, 50, 60, 70, 80 }, .{ 0, 1, 2, 3, 4, 7, 8, 9, 10, 11 }, .{ 2, 5, 6, 100, 200, 300, 301, 302, 303, 511 } };
    for (0..width) |t| {
        const row = packet[t * 788 ..][0..788];
        for (row[0..768]) |*v| v.* = random.floatNorm(f32);
        if (t == 0) @memset(row[64..96], 0);
        for (row[768..778], row[778..], routes[t]) |*id, *weight, r| {
            id.* = @floatFromInt(r);
            weight.* = random.float(f32);
        }
    }
    var only: [width * 768]f32 = @splat(0);
    try plan.work.upload(session, X.packet, &packet);
    try plan.work.upload(session, X.sum, &only);
    var b = R.Batch{ .n = width, .layer = 0, .slot = 0 };
    b.fixedExperts();
    b.fixedOp(.gather);
    try plan.submit(&b, null);
    var got: [width * 768]f32 = undefined;
    try plan.work.download(session, X.sum, &got);

    var kernels = try mxi.Kernels.init(alloc);
    defer kernels.deinit();
    const exec: Context = .{};
    const shape: moe.Shape = .{ .dim = 3072, .experts = 512, .top_k = 10, .latent = 768, .expert_hidden = 4096, .shared_hidden = 4096, .dense_hidden = 12288, .eps = 1e-5, .routed_scale = 3.16 };
    var state = try moe.State.alloc(al, &exec, shape);
    try state.useInteger(al, &kernels);
    var group = Group{ .exec = exec, .s = &state, .scratch = try moe.IntegerScratch.alloc(al, shape, width) };
    const experts: moe.Experts = .{ .ctx = &fake, .run = Fake.run, .view = Fake.view };
    var all: [width * 768]f32 = undefined;
    var rest: [width * 768]f32 = undefined;
    _ = group.setup(experts, &packet, &all);
    try group.compute();
    _ = group.setupBeside(experts, &packet, &rest, plan.heldOf(0));
    try std.testing.expect(group.on_device);
    try group.compute();
    for (0..width) |t| {
        var peak: f32 = 0;
        var gap: f32 = 0;
        for (all[t * 768 ..][0..768], rest[t * 768 ..][0..768], got[t * 768 ..][0..768]) |whole, host, device| {
            peak = @max(peak, @abs(whole - host));
            gap = @max(gap, @abs(whole - host - device));
        }
        if (t == 1) try std.testing.expectEqual(0, peak) else try std.testing.expect(peak > 0);
        try std.testing.expect(gap <= 0.01 * peak);
    }
}
