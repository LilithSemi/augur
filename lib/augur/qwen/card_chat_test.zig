//! Chats whose delta nets stay on the cards while they write, against the same chats on the host. `Fake`
//! of card_hyper_test.zig stands in for the cards.

const std = @import("std");
const api = @import("../engine.zig");
const ops = @import("../ops.zig");
const cards = @import("card_hyper_test.zig");
const engine_test = @import("engine_test.zig");
const engine_qwen = @import("engine.zig");
const forward = @import("forward.zig");
const same = @import("forward_test.zig");
const CardChat = @import("card_chat.zig").CardChat;

const testing = std.testing;
const gpa = testing.allocator;
const Engine = engine_qwen.Engine;

/// The delta nets of the small model.
const nets = 3;

/// `Pair` with the cards also for passes of few rows.
const Both = struct {
    pair: cards.Pair,
    chat: CardChat,
    tokens: [600]u32,

    fn init(self: *Both) !void {
        try self.pair.init(128);
        errdefer self.pair.deinit();
        self.pair.cards.cards = self.pair.fake.handleRows();
        self.chat = try .alloc(gpa, self.pair.fake.handleRows(), self.pair.small.config);
        self.pair.cards.card_chat = &self.chat;
        cards.textOf(&self.tokens);
    }

    fn deinit(self: *Both) void {
        self.chat.free();
        self.pair.deinit();
    }

    fn prefill(self: *Both, chat: *Twin, tokens: []const u32) !void {
        const exec = &self.pair.threads.exec;
        try forward.prefill(exec, &self.pair.host, &chat.want, &self.pair.small.model, tokens);
        try forward.prefill(exec, &self.pair.cards, &chat.got, &self.pair.small.model, tokens);
    }

    /// One pass over the next tokens, without a way back.
    fn write(self: *Both, chat: *Twin, tokens: []const u32) !void {
        try self.writeMany(&.{chat}, tokens);
    }

    /// One pass with `tokens` for each chat.
    fn writeMany(self: *Both, chats: []const *Twin, tokens: []const u32) !void {
        const n = tokens.len;
        var states: [2][32]*forward.State = undefined;
        var all: [32]u32 = undefined;
        var wanted: [32]bool = @splat(false);
        for (chats, 0..) |chat, i| {
            @memset(states[0][i * n ..][0..n], &chat.want);
            @memset(states[1][i * n ..][0..n], &chat.got);
            @memcpy(all[i * n ..][0..n], tokens);
            wanted[i * n + n - 1] = true;
        }
        const rows = chats.len * n;
        const exec = &self.pair.threads.exec;
        for ([_]*forward.Batch{ &self.pair.host, &self.pair.cards }, &states) |batch, *list| {
            try forward.forwardRows(exec, batch, list[0..rows], null, &self.pair.small.model, all[0..rows], wanted[0..rows]);
        }
        for (chats) |chat| try near(chat.want.logits, chat.got.logits);
    }

    /// One pass that keeps the first `k` tokens.
    fn verify(self: *Both, chat: *Twin, tokens: []const u32, k: usize) !void {
        const exec = &self.pair.threads.exec;
        for ([_]*forward.Batch{ &self.pair.host, &self.pair.cards }, [_]*forward.State{ &chat.want, &chat.got }, &chat.spares) |batch, state, *spare| {
            const states: [32]*forward.State = @splat(state);
            const spares: [32]*forward.Spare = @splat(spare);
            const wanted: [32]bool = @splat(true);
            try batch.allocScores(self.pair.small.config.vocab);
            try forward.forwardRowsScored(exec, batch, states[0..tokens.len], spares[0..tokens.len], &self.pair.small.model, tokens, wanted[0..tokens.len]);
            forward.keep(state, spare, k);
        }
        for (self.pair.host.scores.?[0..tokens.len], self.pair.cards.scores.?[0..tokens.len]) |a, b| try near(a, b);
    }

    fn check(self: *Both, chat: *Twin) !void {
        try chat.got.gather(&self.pair.threads.exec);
        try cards.nearChat(&chat.want, &chat.got);
    }
};

/// The same chat on the host and with the cards.
const Twin = struct {
    want: forward.State,
    got: forward.State,
    spares: [2]forward.Spare,

    fn init(both: *Both) !Twin {
        const small = &both.pair.small;
        var t: Twin = .{ .want = try both.pair.state(), .got = try both.pair.state(), .spares = undefined };
        for (&t.spares) |*s| s.* = try .alloc(gpa, &small.model, small.config, 32);
        return t;
    }

    fn free(t: *Twin) void {
        for (&t.spares) |*s| s.free();
        t.want.free();
        t.got.free();
    }
};

fn near(want: []const f32, got: []const f32) !void {
    var peak: f32 = 0;
    for (want) |w| peak = @max(peak, @abs(w));
    for (want, got) |w, g| if (!(@abs(w - g) <= 2e-4 * peak)) {
        std.debug.print("{e} in place of {e}, the largest is {e}\n", .{ g, w, peak });
        return error.TestUnexpectedResult;
    };
}

test "a chat that writes after a prompt keeps its states on the cards for every count of kept drafts" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    var chat: Twin = try .init(&both);
    defer chat.free();
    const fake = &both.pair.fake;
    try both.prefill(&chat, both.tokens[0..300]);
    try testing.expectEqual(@as(usize, 2 * nets), fake.delta_rounds);
    var at: usize = 300;
    for (1..6) |n| for (1..n + 1) |k| {
        try both.verify(&chat, both.tokens[at..][0..n], k);
        at += k;
        try testing.expectEqual(at, chat.got.pos);
    };
    // Neither the prompt nor the 15 passes moved a state to the host.
    try testing.expectEqual(@as(usize, 15 * nets), fake.row_rounds);
    try testing.expectEqual(@as(usize, 0), fake.moves);
    try both.check(&chat);
    try testing.expectEqual(@as(usize, nets), fake.moves);
    // The host and the cards have the states now, so another call moves nothing and the chat goes on.
    try both.check(&chat);
    try both.verify(&chat, both.tokens[at..][0..4], 2);
    try testing.expectEqual(@as(usize, nets), fake.moves);
    try both.check(&chat);
}

test "many passes that take back tokens and wait for a full one do not drift" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    var chat: Twin = try .init(&both);
    defer chat.free();
    try both.prefill(&chat, both.tokens[0..40]);
    var rng = std.Random.DefaultPrng.init(4);
    const r = rng.random();
    var at: usize = 40;
    var most: usize = 0;
    for (0..180) |_| {
        // Few passes keep all rows, so the rows that wait reach the size of a round.
        const n = r.intRangeAtMost(usize, 2, 5);
        const k = if (r.uintLessThan(usize, 12) == 0) n else r.intRangeAtMost(usize, 1, n - 1);
        try both.verify(&chat, both.tokens[at..][0..n], k);
        at += k;
        most = @max(most, both.chat.waiting);
    }
    try testing.expect(most > 27);
    try testing.expect(both.pair.fake.row_rounds > 180 * nets);
    try testing.expectEqual(@as(usize, 0), both.pair.fake.moves);
    try both.check(&chat);
}

test "a prompt after an answer, a short one too, goes on from the states on the cards" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    var chat: Twin = try .init(&both);
    defer chat.free();
    const t = &both.tokens;
    try both.prefill(&chat, t[0..50]);
    try both.verify(&chat, t[50..55], 2);
    // Two rows wait when the slab starts.
    try testing.expectEqual(@as(usize, 2), both.chat.waiting);
    try both.prefill(&chat, t[52..152]);
    try both.write(&chat, t[152..153]);
    try both.verify(&chat, t[153..157], 3);
    try both.prefill(&chat, t[156..188]);
    try both.prefill(&chat, t[188..193]);
    try both.verify(&chat, t[193..197], 1);
    try testing.expectEqual(@as(usize, 0), both.pair.fake.moves);
    try testing.expectEqual(@as(usize, 2), both.pair.fake.slabs);
    try both.check(&chat);
}

test "chats that share passes write on the host, and a chat alone comes back to the cards" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    var a: Twin = try .init(&both);
    defer a.free();
    var b: Twin = try .init(&both);
    defer b.free();
    const t = &both.tokens;
    const fake = &both.pair.fake;
    try both.prefill(&a, t[0..60]);
    try both.verify(&a, t[60..64], 2);
    // The prompt of the second chat sends the states of the first one to the host.
    try both.prefill(&b, t[100..200]);
    try testing.expectEqual(@as(usize, nets), fake.moves);
    try testing.expect(a.got.chat == null and b.got.chat != null);
    // The second chat leaves the cards too.
    for (0..5) |i| try both.writeMany(&.{ &a, &b }, t[200 + i ..][0..1]);
    try testing.expectEqual(@as(usize, 2 * nets), fake.moves);
    try testing.expect(a.got.chat == null and b.got.chat == null);
    const before = fake.row_rounds;
    for (0..2) |i| try both.write(&a, t[210 + i ..][0..1]);
    try testing.expectEqual(before, fake.row_rounds);
    // The third pass alone moves the states, then each pass has its rounds.
    for (0..3) |i| try both.write(&a, t[212 + i ..][0..1]);
    try testing.expectEqual(before + nets + 3 * nets, fake.row_rounds);
    try testing.expectEqual(@as(u64, 1), both.chat.takes);
    // A pass of the other chat now and then stays on the host and moves nothing.
    for (0..4) |i| {
        try both.write(&b, t[220 + i ..][0..1]);
        try both.verify(&a, t[230 + i ..][0..3], 1);
    }
    try testing.expectEqual(@as(usize, 3 * nets), fake.moves);
    try both.check(&a);
    try both.check(&b);
}

test "a copy, a new start and the end of a chat leave the cards free and the others right" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    const exec = &both.pair.threads.exec;
    var chat: Twin = try .init(&both);
    defer chat.free();
    const t = &both.tokens;
    try both.prefill(&chat, t[0..60]);
    try both.verify(&chat, t[60..65], 3);

    // Without `gather` a copy lacks what the cards have and says so.
    var copy: Twin = try .init(&both);
    defer copy.free();
    copy.want.copyFrom(&chat.want);
    copy.got.copyFrom(&chat.got);
    try testing.expect(copy.got.behind);
    try testing.expectError(error.Malformed, forward.forwardRows(exec, &both.pair.cards, &.{&copy.got}, null, &both.pair.small.model, &.{9}, &.{true}));
    // The host has the states after `gather`, so nothing moves for the copy.
    try chat.got.gather(exec);
    const before = both.pair.fake.moves;
    try copy.got.copyWith(exec, &chat.got);
    try testing.expectEqual(before, both.pair.fake.moves);
    try testing.expect(!copy.got.behind and copy.got.chat == null and chat.got.chat != null);
    try both.verify(&copy, t[63..67], 2);
    try both.verify(&chat, t[80..84], 2);
    try both.check(&copy);
    // With rows that wait, the states go straight to the copy and the chat stays on the cards.
    try testing.expectEqual(@as(usize, 2), both.chat.waiting);
    copy.want.copyFrom(&chat.want);
    const moves = both.pair.fake.moves;
    try copy.got.copyWith(exec, &chat.got);
    try testing.expectEqual(moves + nets, both.pair.fake.moves);
    try testing.expect(!copy.got.behind and !both.chat.on_host and chat.got.chat != null);
    try both.verify(&chat, t[84..88], 3);
    try both.verify(&copy, t[88..92], 1);
    try both.check(&copy);
    // The chat on the cards takes the state of the copy.
    chat.want.copyFrom(&copy.want);
    chat.got.copyFrom(&copy.got);
    try testing.expect(chat.got.chat == null and both.chat.state == null);
    try both.verify(&chat, t[90..94], 1);
    try both.check(&chat);

    try both.prefill(&chat, t[100..160]);
    chat.want.reset();
    chat.got.reset();
    try testing.expect(both.chat.state == null);
    try both.prefill(&chat, t[0..45]);
    try both.write(&chat, t[45..46]);
    try both.check(&chat);
    {
        var short: Twin = try .init(&both);
        defer short.free();
        try both.prefill(&short, t[0..45]);
    }
    try testing.expect(both.chat.state == null);
    try both.check(&chat);
}

test "a pass that fails with the states on the cards leaves a chat that takes no pass until it starts over" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    const exec = &both.pair.threads.exec;
    const fake = &both.pair.fake;
    var chat: Twin = try .init(&both);
    defer chat.free();
    const t = &both.tokens;
    // A token that is not in the vocabulary changes nothing.
    try both.prefill(&chat, t[0..50]);
    try testing.expectError(error.Malformed, forward.forwardRows(exec, &both.pair.cards, &.{&chat.got}, null, &both.pair.small.model, &.{4000}, &.{true}));
    try both.write(&chat, t[50..51]);
    try both.check(&chat);
    for (1..nets + 1) |at| {
        chat.want.reset();
        chat.got.reset();
        try both.prefill(&chat, t[0..50]);
        try both.verify(&chat, t[50..54], 2);
        fake.steps = 0;
        fake.fail_at = at;
        // Odd turns fail in a pass and even ones while the states go to the host.
        if (at % 2 == 1) {
            try testing.expectError(error.Malformed, forward.forwardRows(exec, &both.pair.cards, &.{&chat.got}, null, &both.pair.small.model, &.{9}, &.{true}));
        } else try testing.expectError(error.Malformed, chat.got.gather(exec));
        fake.fail_at = null;
        try testing.expect(chat.got.behind and chat.got.chat == null and both.chat.state == null);
        try testing.expectError(error.Malformed, forward.forwardRows(exec, &both.pair.cards, &.{&chat.got}, null, &both.pair.small.model, &.{9}, &.{true}));
    }
    chat.want.reset();
    chat.got.reset();
    try both.prefill(&chat, t[0..50]);
    try both.verify(&chat, t[50..54], 2);
    try both.check(&chat);
    try both.verify(&chat, t[54..58], 2);
    var copy: Twin = try .init(&both);
    defer copy.free();
    fake.fail_at = fake.steps + 2;
    try testing.expectError(error.Malformed, copy.got.copyWith(exec, &chat.got));
    fake.fail_at = null;
    try testing.expect(copy.got.behind and chat.got.behind and both.chat.state == null);
}

test "a batch without the cards refuses a chat whose states are there" {
    var both: Both = undefined;
    try both.init();
    defer both.deinit();
    var chat: Twin = try .init(&both);
    defer chat.free();
    try both.prefill(&chat, both.tokens[0..50]);
    const states = [_]*forward.State{&chat.got};
    try testing.expectError(error.Malformed, forward.forwardRows(&both.pair.threads.exec, &both.pair.host, &states, null, &both.pair.small.model, &.{9}, &.{true}));
    try both.write(&chat, both.tokens[50..51]);
}

test "the engine with the states on the cards gives the text of the host, with drafts, marks, copies and two chats" {
    var tokens: [520]u32 = undefined;
    cards.textOf(&tokens);
    var rigs: [2]engine_test.Rig = undefined;
    var fake: cards.Fake = undefined;
    var chat: CardChat = undefined;
    var texts: [2]std.ArrayList(u32) = .{ .empty, .empty };
    defer for (&texts) |*t| t.deinit(gpa);
    for (&rigs, &texts, 0..) |*rig, *out, i| {
        // Three tokens, so that guesses are right often enough.
        try rig.initSized(2, 2, 3, 3, forward.max_slab, cards.window, 128);
        defer rig.deinit();
        if (i == 1) {
            try fake.init(&rig.threads.exec, &rig.small.model, rig.small.config);
            rig.rows.cards = fake.handleRows();
            chat = try .alloc(gpa, fake.handleRows(), rig.small.config);
            rig.rows.card_chat = &chat;
        }
        defer if (i == 1) {
            chat.free();
            fake.deinit();
        };
        const e = rig.qwen.interface();
        const a = try e.create(gpa, cards.window);
        defer e.destroy(gpa, a);
        const b = try e.create(gpa, cards.window);
        defer e.destroy(gpa, b);
        var prompt: [520]u32 = undefined;
        for (&prompt, tokens) |*to, id| to.* = id % 3;
        try e.prefill(a, prompt[0..270]);
        try write(e, a, 12, out);
        const mark = try e.markCreate(gpa, a);
        defer e.markDestroy(gpa, mark);
        e.markSave(mark, a);
        try write(e, a, 6, out);
        e.markRestore(mark, a);
        try write(e, a, 6, out);
        // The second chat starts as a copy and then both write in the same passes.
        try e.copy(b, a);
        try write(e, a, 5, out);
        try e.prefill(b, prompt[300..340]);
        for (0..5) |_| {
            var outs: [2][4]u32 = undefined;
            var accepted: [2]usize = undefined;
            const next = [_]u32{ greedy(e, a), greedy(e, b) };
            try @import("draft_test.zig").manyBatch(e, &.{ a, b }, &next, &.{ 3, 3 }, &.{ &outs[0], &outs[1] }, &accepted);
            for (next, outs, accepted) |id, row, n| {
                try out.append(gpa, id);
                try out.appendSlice(gpa, row[0..n]);
            }
        }
        try write(e, b, 8, out);
        try e.prefill(a, prompt[340..420]);
        try write(e, a, 8, out);
        if (i == 1) {
            try testing.expect(chat.passes > 20);
            try testing.expect(chat.takes >= 1 and chat.brings >= 3);
            const d = Engine.draftOf(a).?;
            try testing.expect(d.accepted > 0 and d.accepted < d.drafts);
        }
    }
    try testing.expectEqualSlices(u32, texts[0].items, texts[1].items);
}

fn greedy(e: api.Engine, state: *api.State) u32 {
    return @intCast(ops.argmax(e.logits(state)));
}

fn write(e: api.Engine, state: *api.State, passes: usize, out: *std.ArrayList(u32)) !void {
    var buffer: [4]u32 = undefined;
    for (0..passes) |_| {
        const id = greedy(e, state);
        try out.append(gpa, id);
        const n = try e.stepMany(state, id, 3, &buffer);
        try out.appendSlice(gpa, buffer[0..n]);
    }
}
