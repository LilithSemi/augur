const std = @import("std");
const api = @import("../engine.zig");
const sample = @import("../sample.zig");
const attention = @import("attention.zig");
const draft = @import("draft.zig");
const shared = @import("../drafts.zig");
const rig_test = @import("engine_test.zig");
const synthetic = @import("synthetic_test.zig");
const engine_qwen = @import("engine.zig");

const testing = std.testing;
const gpa = testing.allocator;
const Rig = rig_test.Rig;

/// A small vocabulary makes a guess right now and then.
const vocab = 4;

const prompts = [_][]const u32{
    &.{ 1, 3, 0, 2, 2, 1, 3, 0 },
    &.{ 2, 0, 1 },
    &.{ 3, 3, 1, 0, 2, 1, 0, 0, 3, 2, 1 },
};

/// The tokens that taking the best each time gives.
fn plain(e: api.Engine, state: *api.State, prompt: []const u32, out: []u32) !void {
    try e.prefill(state, prompt);
    for (out, 0..) |*id, i| {
        id.* = sample.argmaxWide(e.logits(state));
        if (i + 1 < out.len) try e.step(state, id.*);
    }
}

/// The same tokens with drafts, and how often each count of accepted drafts came up.
fn drafted(e: api.Engine, state: *api.State, prompt: []const u32, out: []u32, room: usize, seen: *[draft.max_depth + 1]usize) !void {
    try e.prefill(state, prompt);
    var count: usize = 0;
    var buffer: [draft.max_depth]u32 = undefined;
    while (count < out.len) {
        const token = sample.argmaxWide(e.logits(state));
        out[count] = token;
        count += 1;
        if (count == out.len) break;
        const left = out.len - count;
        const a = try e.stepMany(state, token, @min(room, left), &buffer);
        seen[a] += 1;
        for (buffer[0..a]) |id| {
            out[count] = id;
            count += 1;
        }
        // The drafts are in the state, so the next token follows the last of them.
    }
}

/// A shared pass in which each chat takes its best tokens.
pub fn manyBatch(e: api.Engine, states: []const *api.State, tokens: []const u32, rooms: []const usize, outs: []const []u32, accepted: []usize) !void {
    var asks: [32]shared.Ask = undefined;
    for (asks[0..states.len], rooms, outs) |*ask, room, out| ask.* = .{ .room = room, .out = out };
    try e.stepDraftsBatch(states, tokens, asks[0..states.len]);
    for (asks[0..states.len], accepted) |ask, *to| to.* = ask.accepted;
}

test "drafts of every depth give the tokens of plain decoding" {
    var seen: [draft.max_depth + 1]usize = @splat(0);
    for ([_]usize{ 0, 2 }, [_]attention.KvFormat{ .f32, .bf16 }) |threads, format| {
        for (1..5) |depth| {
            var rig: Rig = undefined;
            try rig.initWith(threads, 1, vocab, @intCast(depth));
            defer rig.deinit();
            rig.qwen.kv_format = format;
            const e = rig.qwen.interface();
            try testing.expect(e.info.capabilities.speculate);
            try testing.expectEqual(@as(u32, @intCast(depth)), e.info.max_drafts);
            for (prompts) |prompt| {
                var want: [20]u32 = undefined;
                var got: [20]u32 = undefined;
                const a = try e.create(gpa, rig_test.limit);
                defer e.destroy(gpa, a);
                const b = try e.create(gpa, rig_test.limit);
                defer e.destroy(gpa, b);
                try plain(e, a, prompt, &want);
                try drafted(e, b, prompt, &got, depth, &seen);
                try testing.expectEqualSlices(u32, &want, &got);
            }
        }
    }
    // Wrong guesses and right ones came up, each at several places.
    try testing.expect(seen[0] > 0);
    try testing.expect(seen[1] > 0);
    try testing.expect(seen[2] > 0);
    try testing.expect(seen[3] > 0);
}

test "a chat drafts less when rows are dear, and the tokens stay the same" {
    var drafts: [3]u64 = @splat(0);
    // The share of a pass without drafts that one more row takes.
    for ([_]f64{ 0, 0.4, 3 }, &drafts) |share, *count| {
        var costs: shared.Costs = .{};
        for (0..100) |i| costs.observe(.{
            .rows = 1 + i % 2,
            .drafts = 1,
            .tokens = 1,
            .draft_ns = 1,
            .pass_ns = @intFromFloat(1e6 * (1 + share * @as(f64, @floatFromInt(i % 2)))),
        });
        var rig: Rig = undefined;
        try rig.initWith(2, 1, vocab, 4);
        defer rig.deinit();
        rig.drafter.?.adaptive = true;
        const e = rig.qwen.interface();
        for (prompts) |prompt| {
            const a = try e.create(gpa, rig_test.limit);
            defer e.destroy(gpa, a);
            const b = try e.create(gpa, rig_test.limit);
            defer e.destroy(gpa, b);
            try e.prefill(a, prompt);
            try e.prefill(b, prompt);
            for (0..10) |_| {
                // The passes of the test take other times.
                rig.drafter.?.costs = costs;
                const token = sample.argmaxWide(e.logits(b));
                var buffer: [draft.max_depth]u32 = undefined;
                const got = try e.stepMany(b, token, 4, &buffer);
                try e.step(a, token);
                for (buffer[0..got]) |id| {
                    try testing.expectEqual(sample.argmaxWide(e.logits(a)), id);
                    try e.step(a, id);
                }
                try testing.expectEqualSlices(f32, e.logits(a), e.logits(b));
                if (engine_qwen.Engine.concrete(b).pos + 5 > rig_test.limit) break;
            }
            count.* += engine_qwen.Engine.draftOf(b).?.drafts;
        }
    }
    try testing.expect(drafts[0] > drafts[1] and drafts[1] > drafts[2]);
}

test "several chats draft in one pass and each gives the tokens of plain decoding" {
    var seen: [draft.max_depth + 1]usize = @splat(0);
    var rig: Rig = undefined;
    try rig.initWith(2, 3, vocab, 3);
    defer rig.deinit();
    const e = rig.qwen.interface();
    try testing.expect(e.info.capabilities.speculate_batch);

    var want: [3][16]u32 = undefined;
    var got: [3][16]u32 = undefined;
    var together: [3]*api.State = undefined;
    for (&together, prompts, &want) |*state, prompt, *ids| {
        const alone = try e.create(gpa, rig_test.limit);
        defer e.destroy(gpa, alone);
        try plain(e, alone, prompt, ids);
        state.* = try e.create(gpa, rig_test.limit);
        try e.prefill(state.*, prompt);
    }
    defer for (together) |state| e.destroy(gpa, state);

    var counts: [3]usize = @splat(0);
    var buffers: [3][draft.max_depth]u32 = undefined;
    // The chats have different rooms, one of them none.
    const rooms = [3]usize{ 3, 0, 2 };
    while (counts[0] < 16 or counts[1] < 16 or counts[2] < 16) {
        var live: [3]*api.State = undefined;
        var tokens: [3]u32 = undefined;
        var asked: [3]usize = undefined;
        var outs: [3][]u32 = undefined;
        var index: [3]usize = undefined;
        var n: usize = 0;
        for (0..3) |i| {
            if (counts[i] >= 16) continue;
            const token = sample.argmaxWide(e.logits(together[i]));
            got[i][counts[i]] = token;
            counts[i] += 1;
            if (counts[i] == 16) continue;
            live[n] = together[i];
            tokens[n] = token;
            asked[n] = @min(rooms[i], 16 - counts[i]);
            outs[n] = &buffers[i];
            index[n] = i;
            n += 1;
        }
        if (n == 0) break;
        var accepted: [3]usize = undefined;
        try manyBatch(e, live[0..n], tokens[0..n], asked[0..n], outs[0..n], accepted[0..n]);
        for (0..n) |k| {
            const i = index[k];
            seen[accepted[k]] += 1;
            for (buffers[i][0..accepted[k]]) |id| {
                got[i][counts[i]] = id;
                counts[i] += 1;
            }
        }
    }
    for (want, got) |w, g| try testing.expectEqualSlices(u32, &w, &g);
    try testing.expect(seen[1] + seen[2] + seen[3] > 0);
}

test "a pass that has more chats than rows for drafts gives fewer drafts" {
    var rig: Rig = undefined;
    try rig.initWith(0, 8, vocab, 4);
    defer rig.deinit();
    const e = rig.qwen.interface();
    var states: [8]*api.State = undefined;
    for (&states) |*state| {
        state.* = try e.create(gpa, rig_test.limit);
        try e.prefill(state.*, prompts[0]);
    }
    defer for (states) |state| e.destroy(gpa, state);
    var tokens: [8]u32 = undefined;
    for (&tokens, states) |*token, state| token.* = sample.argmaxWide(e.logits(state));
    var buffers: [8][draft.max_depth]u32 = undefined;
    var outs: [8][]u32 = undefined;
    for (&outs, &buffers) |*out, *buffer| out.* = buffer;
    var rooms: [8]usize = @splat(4);
    var accepted: [8]usize = undefined;
    // The width of the rows is 8, so eight chats have no room for drafts.
    try manyBatch(e, &states, &tokens, &rooms, &outs, &accepted);
    for (accepted) |a| try testing.expectEqual(@as(usize, 0), a);
    for (states) |state| try testing.expectEqual(prompts[0].len + 1, engine_qwen.Engine.concrete(state).pos);
}

test "a window that fills ends the drafts and then the chat" {
    var rig: Rig = undefined;
    try rig.initWith(0, 1, vocab, 4);
    defer rig.deinit();
    const e = rig.qwen.interface();
    const window = 14;
    const a = try e.create(gpa, window);
    defer e.destroy(gpa, a);
    const b = try e.create(gpa, window);
    defer e.destroy(gpa, b);
    try e.prefill(a, prompts[0]);
    try e.prefill(b, prompts[0]);
    var buffer: [draft.max_depth]u32 = undefined;
    var fed: usize = prompts[0].len;
    while (fed < window) {
        const token = sample.argmaxWide(e.logits(a));
        try testing.expectEqual(token, sample.argmaxWide(e.logits(b)));
        const got = try e.stepMany(a, token, 4, &buffer);
        try e.step(b, token);
        for (buffer[0..got]) |id| {
            try testing.expectEqual(sample.argmaxWide(e.logits(b)), id);
            try e.step(b, id);
        }
        fed += 1 + got;
        try testing.expectEqual(fed, engine_qwen.Engine.concrete(a).pos);
        try testing.expectEqual(fed, engine_qwen.Engine.concrete(b).pos);
    }
    try testing.expectError(error.Full, e.stepMany(a, 0, 4, &buffer));
    try testing.expectError(error.Full, e.step(b, 0));
}

test "a mark and a copy keep the cache of the drafting layer" {
    for ([_]attention.KvFormat{ .f32, .bf16 }) |format| try markAndCopy(format);
}

fn markAndCopy(format: attention.KvFormat) !void {
    var rig: Rig = undefined;
    try rig.initWith(0, 2, vocab, 2);
    defer rig.deinit();
    rig.qwen.kv_format = format;
    const e = rig.qwen.interface();
    const a = try e.create(gpa, rig_test.limit);
    defer e.destroy(gpa, a);
    const b = try e.create(gpa, rig_test.limit);
    defer e.destroy(gpa, b);
    const reference = try e.create(gpa, rig_test.limit);
    defer e.destroy(gpa, reference);

    var seen: [draft.max_depth + 1]usize = @splat(0);
    var want: [18]u32 = undefined;
    try plain(e, reference, prompts[0], &want);

    try e.prefill(a, prompts[0]);
    const mark = try e.markCreate(gpa, a);
    defer e.markDestroy(gpa, mark);
    e.markSave(mark, a);
    var buffer: [draft.max_depth]u32 = undefined;
    for (0..3) |_| {
        const token = sample.argmaxWide(e.logits(a));
        _ = try e.stepMany(a, token, 2, &buffer);
    }
    e.markRestore(mark, a);
    try e.copy(b, a);
    for ([_]*api.State{ a, b }) |state| {
        var got: [18]u32 = undefined;
        // The state is where the prompt left it, and decoding goes on from there.
        var count: usize = 0;
        while (count < got.len) {
            const token = sample.argmaxWide(e.logits(state));
            got[count] = token;
            count += 1;
            if (count == got.len) break;
            const n = try e.stepMany(state, token, @min(2, got.len - count), &buffer);
            seen[n] += 1;
            for (buffer[0..n]) |id| {
                got[count] = id;
                count += 1;
            }
        }
        try testing.expectEqualSlices(u32, &want, &got);
        e.markRestore(mark, state);
    }
}

test "the report of a chat counts its passes, drafts and accepted drafts" {
    var rig: Rig = undefined;
    try rig.initWith(0, 1, vocab, 2);
    defer rig.deinit();
    const e = rig.qwen.interface();
    const a = try e.create(gpa, rig_test.limit);
    defer e.destroy(gpa, a);
    try e.prefill(a, prompts[1]);
    var buffer: [draft.max_depth]u32 = undefined;
    const got = try e.stepMany(a, sample.argmaxWide(e.logits(a)), 2, &buffer);
    var line: [96]u8 = undefined;
    const text = e.report(a, &line);
    var want: [96]u8 = undefined;
    const expected = try std.fmt.bufPrint(&want, "mtp passes 1, drafts 2, accepted {d}", .{got});
    try testing.expect(std.mem.startsWith(u8, text, expected));
}

test "the drafting layer gives what numpy gives on the small checkpoint" {
    // The values come from `qwen_np.py` run on the files that `Small` writes, with the text below.
    const text = [_]u32{ 3, 9, 1, 7, 22, 4, 4, 15, 30, 2, 9, 1 };
    var rig: Rig = undefined;
    try rig.initWith(2, 1, null, 2);
    defer rig.deinit();
    const e = rig.qwen.interface();
    const state = try e.create(gpa, rig_test.limit);
    defer e.destroy(gpa, state);
    try e.prefill(state, &text);

    const main = e.logits(state);
    try expectNear(&.{ -0.5490667, -0.11583252, 0.21996841, 0.00489958 }, main[0..4]);
    try testing.expectEqual(@as(u32, 25), sample.argmaxWide(main));

    const d = engine_qwen.Engine.draftOf(state).?;
    try testing.expectEqual(text.len - 1, d.attn.len);
    try testing.expect(d.pending);
    var sum: f32 = 0;
    for (d.root) |v| sum += v;
    try testing.expectApproxEqAbs(@as(f32, 3.563335418701172), sum, 2e-4);

    const drafter = &rig.drafter.?;
    const exec = &rig.threads.exec;
    try drafter.run(exec, &rig.rows, &.{.{ .state = &d.attn, .root = d.root, .token = 25 }}, true);
    const first = rig.rows.scores.?[0];
    try expectNear(&.{ 0.23395051, 0.2168807, 0.5298481, -0.13150778 }, first[0..4]);
    try testing.expectApproxEqAbs(@as(f32, 1.7995401620864868), total(first), 3e-4);
    try testing.expectEqual(@as(u32, 23), sample.argmaxWide(first));
    try testing.expectApproxEqAbs(@as(f32, -1.396193504333496), total(drafter.res[0]), 3e-4);

    try drafter.run(exec, &rig.rows, &.{.{ .state = &d.attn, .root = drafter.res[0], .token = 23 }}, true);
    const second = rig.rows.scores.?[0];
    try expectNear(&.{ -0.25778127, -0.42542037, -0.40639186, 0.04160546 }, second[0..4]);
    try testing.expectApproxEqAbs(@as(f32, -0.8472387194633484), total(second), 3e-4);
    try testing.expectEqual(@as(u32, 24), sample.argmaxWide(second));
}

fn total(values: []const f32) f32 {
    var sum: f32 = 0;
    for (values) |v| sum += v;
    return sum;
}

fn expectNear(want: []const f32, got: []const f32) !void {
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 2e-4);
}

const forward = @import("forward.zig");
const forward_test = @import("forward_test.zig");

/// Whether two drafting caches hold the same bits.
fn sameDraft(a: *const draft.State, b: *const draft.State) !void {
    try testing.expectEqual(a.attn.len, b.attn.len);
    try testing.expectEqual(a.pending, b.pending);
    try testing.expectEqual(a.passes, b.passes);
    try forward_test.sameBits(a.root, b.root);
    inline for (.{ "keys", "values", "raw", "pooled" }) |name| try forward_test.sameBits(@field(a.attn, name), @field(b.attn, name));
}

fn slabTokens(out: []u32) void {
    for (out, 0..) |*t, i| t.* = @intCast((i * 7 + i / 5 + 3) % vocab);
}

const Order = enum { right, reversed, first_residuals };

/// Reads `tokens` with one main pass, then gives the residuals to the drafting layer in blocks of
/// `block` rows. `order` names how the blocks and their residuals are paired.
fn readByHand(rig: *Rig, state: *api.State, tokens: []const u32, order: Order) !void {
    const d = engine_qwen.Engine.draftOf(state).?;
    const chat = engine_qwen.Engine.concrete(state);
    const one: [forward.max_slab]*forward.State = @splat(chat);
    const n = tokens.len;
    var wanted: [forward.max_slab]bool = @splat(false);
    wanted[n - 1] = true;
    try forward.forwardRows(&rig.threads.exec, &rig.rows, one[0..n], null, &rig.small.model, tokens, wanted[0..n]);
    const block = rig.rows.block;
    const pieces = (n + block - 1) / block;
    for (0..pieces) |k| {
        const piece = if (order == .reversed) pieces - 1 - k else k;
        const from = piece * block;
        const m = @min(block, n - from);
        const roots = if (order == .first_residuals) rig.rows.residual[0..m] else rig.rows.residual[from..][0..m];
        try rig.drafter.?.absorb(&rig.threads.exec, &rig.rows, &.{.{ .draft = d, .roots = roots, .tokens = tokens[from..][0..m], .count = m }});
    }
}

test "slabs of 256 rows with projections of 128 and drafts leave the same chat, cache and drafts as blocks of 32" {
    var blocks: Rig = undefined;
    try blocks.initSized(3, 1, vocab, 3, 32, 640, 32);
    defer blocks.deinit();
    var slabs: Rig = undefined;
    try slabs.initSized(3, 1, vocab, 3, 256, 640, 128);
    defer slabs.deinit();
    slabs.rows.experts_rows = 256;
    const eb = blocks.qwen.interface();
    const es = slabs.qwen.interface();
    const a = try eb.create(gpa, 640);
    defer eb.destroy(gpa, a);
    const b = try es.create(gpa, 640);
    defer es.destroy(gpa, b);
    var tokens: [600]u32 = undefined;
    slabTokens(&tokens);
    for ([_]usize{ 1, 31, 32, 33, 127, 128, 129, 256, 257, 600 }) |len| {
        eb.reset(a);
        es.reset(b);
        try eb.prefill(a, tokens[0..len]);
        try es.prefill(b, tokens[0..len]);
        try forward_test.sameChat(engine_qwen.Engine.concrete(a), engine_qwen.Engine.concrete(b));
        try sameDraft(engine_qwen.Engine.draftOf(a).?, engine_qwen.Engine.draftOf(b).?);

        // The next drafts and what the model accepts of them are equal, and so is the state after.
        const next = sample.argmaxWide(eb.logits(a));
        try testing.expectEqual(next, sample.argmaxWide(es.logits(b)));
        var out_a: [3]u32 = undefined;
        var out_b: [3]u32 = undefined;
        const got_a = try eb.stepMany(a, next, 3, &out_a);
        const got_b = try es.stepMany(b, next, 3, &out_b);
        try testing.expectEqual(got_a, got_b);
        try testing.expectEqualSlices(u32, out_a[0..got_a], out_b[0..got_b]);
        try forward_test.sameChat(engine_qwen.Engine.concrete(a), engine_qwen.Engine.concrete(b));
        try sameDraft(engine_qwen.Engine.draftOf(a).?, engine_qwen.Engine.draftOf(b).?);
    }
}

test "blocks of residuals in another order give another drafting cache" {
    var rig: Rig = undefined;
    try rig.initSized(2, 1, vocab, 2, 256, 300, 128);
    defer rig.deinit();
    rig.rows.experts_rows = 256;
    const e = rig.qwen.interface();
    var tokens: [100]u32 = undefined;
    slabTokens(&tokens);
    const want = try e.create(gpa, 300);
    defer e.destroy(gpa, want);
    try e.prefill(want, &tokens);
    const same = try e.create(gpa, 300);
    defer e.destroy(gpa, same);
    try readByHand(&rig, same, &tokens, .right);
    try sameDraft(engine_qwen.Engine.draftOf(want).?, engine_qwen.Engine.draftOf(same).?);
    for ([_]Order{ .reversed, .first_residuals }) |order| {
        const broken = try e.create(gpa, 300);
        defer e.destroy(gpa, broken);
        try readByHand(&rig, broken, &tokens, order);
        try testing.expectError(error.TestExpectedEqual, sameDraft(engine_qwen.Engine.draftOf(want).?, engine_qwen.Engine.draftOf(broken).?));
    }
}
