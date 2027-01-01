//! The engine that steps its states through rows, on the tiny model and without a card. The rows
//! must give the bits that single tokens give, because the cards use the same path.
const std = @import("std");
const engine = @import("engine.zig");
const engine_nemo = @import("engine_nemo.zig");
const fixture = @import("nemo_model_test.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const nemo_ids = @import("nemo_ids.zig");
const nemo_model = @import("nemo_model.zig");
const base = @import("nemo_test.zig");
const tensix = @import("tensix.zig");
const Workers = @import("Workers.zig").Workers;

const testing = std.testing;
const gpa = testing.allocator;
const Nemo = engine_nemo.Nemo;

const window = 160;

fn tokens(out: []u32, salt: u64) void {
    var prng = std.Random.DefaultPrng.init(salt);
    for (out) |*t| t.* = prng.random().uintLessThan(u32, base.vocab);
}

fn alloc(tiny: *base.Tiny, tp: base.TestPool) !nemo.State {
    var state = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, window);
    state.expert_provider = tiny.float_experts.provider();
    return state;
}

fn same(want: *const nemo.State, got: *const nemo.State) !void {
    try testing.expectEqual(want.pos, got.pos);
    try testing.expectEqualSlices(f32, want.logits, got.logits);
}

test "rows of several chats, of one chat and of both give the bits of single tokens" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var rows: [4]nemo.State = undefined;
    var singles: [4]nemo.State = undefined;
    for (&rows, &singles) |*r, *s| {
        r.* = try alloc(tiny, tp);
        s.* = try alloc(tiny, tp);
    }
    defer for (&rows, &singles) |*r, *s| {
        r.free();
        s.free();
    };
    var batch = try nemo_batch.Batch.alloc(gpa, &rows[0], tiny.config, 32);
    defer batch.free();
    var pool: [64]u32 = undefined;
    tokens(&pool, 77);
    var at: usize = 0;

    // One token for each of four chats.
    for (0..3) |_| {
        const states = [_]*nemo.State{ &rows[0], &rows[1], &rows[2], &rows[3] };
        const next = pool[at..][0..4].*;
        at += 4;
        try nemo_batch.forwardChats(&batch, &states, &tiny.model, &next);
        for (&singles, next, &rows) |*s, t, *r| {
            _ = try nemo.forward(s, &tiny.model, t);
            try same(s, r);
        }
    }

    // Four tokens of one chat in a row, and only the last one gives scores.
    {
        const lead: [4]*nemo.State = @splat(&rows[2]);
        const next = pool[at..][0..4].*;
        at += 4;
        try nemo_batch.forwardRows(&batch, &lead, &tiny.model, &next, &.{ false, false, false, true });
        for (next) |t| _ = try nemo.forward(&singles[2], &tiny.model, t);
        try same(&singles[2], &rows[2]);
    }

    // Rows of three chats in one pass. Chat 0 has two rows and no scores after the second, chat 3
    // has one row, and chat 1 has three.
    {
        const lead = [_]*nemo.State{ &rows[0], &rows[0], &rows[3], &rows[1], &rows[1], &rows[1] };
        const next = pool[at..][0..6].*;
        at += 6;
        const before = try gpa.dupe(f32, rows[0].logits);
        defer gpa.free(before);
        try nemo_batch.forwardRows(&batch, &lead, &tiny.model, &next, &.{ false, false, true, false, false, true });
        _ = try nemo.forward(&singles[0], &tiny.model, next[0]);
        _ = try nemo.forward(&singles[0], &tiny.model, next[1]);
        _ = try nemo.forward(&singles[3], &tiny.model, next[2]);
        for (next[3..6]) |t| _ = try nemo.forward(&singles[1], &tiny.model, t);
        try testing.expectEqual(singles[0].pos, rows[0].pos);
        try testing.expectEqualSlices(f32, before, rows[0].logits);
        try same(&singles[3], &rows[3]);
        try same(&singles[1], &rows[1]);
    }

    // The chat that held back its scores goes on from the right state.
    {
        const states = [_]*nemo.State{ &rows[0], &rows[1] };
        const next = [_]u32{ pool[at], pool[at + 1] };
        try nemo_batch.forwardChats(&batch, &states, &tiny.model, &next);
        _ = try nemo.forward(&singles[0], &tiny.model, next[0]);
        _ = try nemo.forward(&singles[1], &tiny.model, next[1]);
        try same(&singles[0], &rows[0]);
        try same(&singles[1], &rows[1]);
    }
}

test "prompts of any length give the bits of single tokens" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var batch_state = try alloc(tiny, tp);
    defer batch_state.free();
    var batch = try nemo_batch.Batch.alloc(gpa, &batch_state, tiny.config, 32);
    defer batch.free();
    for ([_]usize{ 1, 31, 32, 33, 100 }) |n| {
        var prompt: [100]u32 = undefined;
        tokens(&prompt, n);
        var rows = try alloc(tiny, tp);
        defer rows.free();
        var single = try alloc(tiny, tp);
        defer single.free();
        try nemo_batch.prefill(&batch, &rows, &tiny.model, prompt[0..n]);
        _ = try nemo.prefill(&single, &tiny.model, prompt[0..n]);
        try same(&single, &rows);
        const states = [_]*nemo.State{&rows};
        try nemo_batch.forwardChats(&batch, &states, &tiny.model, &.{4});
        _ = try nemo.forward(&single, &tiny.model, 4);
        try same(&single, &rows);
    }
}

test "blocks of any length and from any position give the bits of single tokens" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    const long = 600;
    var ids: [long]u32 = undefined;
    tokens(&ids, 12);
    var single = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, long);
    defer single.free();
    single.expert_provider = tiny.float_experts.provider();
    var wide = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, long);
    defer wide.free();
    wide.expert_provider = tiny.float_experts.provider();
    var batch = try nemo_batch.Batch.alloc(gpa, &wide, tiny.config, nemo_batch.max_block);
    defer batch.free();

    // The cuts are where one call ends and the next one goes on.
    for ([_][]const usize{ &.{}, &.{1}, &.{ 33, 34 }, &.{ 255, 256 }, &.{257}, &.{ 7, 300, 340, 599 } }) |cuts| {
        single.reset();
        wide.reset();
        var at: usize = 0;
        for (0..cuts.len + 1) |i| {
            const end = if (i < cuts.len) cuts[i] else long;
            try nemo_batch.prefill(&batch, &wide, &tiny.model, ids[at..end]);
            _ = try nemo.prefill(&single, &tiny.model, ids[at..end]);
            try same(&single, &wide);
            at = end;
        }
    }

    // Drafts after the prompt, of which one stays.
    single.reset();
    wide.reset();
    try nemo_batch.prefill(&batch, &wide, &tiny.model, ids[0..300]);
    try nemo_batch.forward(&batch, &wide, &tiny.model, ids[300..304]);
    nemo_batch.keep(&batch, &wide, 2);
    try nemo_batch.prefill(&batch, &wide, &tiny.model, ids[302..500]);
    _ = try nemo.prefill(&single, &tiny.model, ids[0..500]);
    try same(&single, &wide);
    try testing.expectError(error.Malformed, nemo_batch.forward(&batch, &wide, &tiny.model, ids[0..33]));
}

test "passes that read and passes that write have their own times" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    var state = try alloc(tiny, tp);
    defer state.free();
    var batch = try nemo_batch.Batch.alloc(gpa, &state, tiny.config, 64);
    defer batch.free();
    var ids: [100]u32 = undefined;
    tokens(&ids, 4);
    try nemo_batch.prefill(&batch, &state, &tiny.model, ids[0..90]);
    const one = [_]*nemo.State{&state};
    for (ids[90..95]) |id| try nemo_batch.forwardChats(&batch, &one, &tiny.model, &.{id});
    try nemo_batch.forward(&batch, &state, &tiny.model, ids[95..98]);
    nemo_batch.keep(&batch, &state, 1);
    for ([_]nemo_batch.Tally{ batch.reading, batch.writing }, [_]u64{ 2, 6 }, [_]u64{ 90, 8 }) |tally, passes, rows| {
        try testing.expectEqual(passes, tally.passes);
        try testing.expectEqual(rows, tally.rows);
        var sum: u64 = 0;
        for (tally.times.parts) |ns| sum += ns;
        try testing.expect(sum > 0 and sum <= tally.ns);
    }
    for (batch.spent, batch.reading.times.parts, batch.writing.times.parts) |all, a, b| try testing.expectEqual(all, a + b);

    var buffer: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try batch.writing.print(&w, "writing");
    try testing.expect(std.mem.startsWith(u8, w.buffered(), "writing: 6 passes with 1.3 rows, "));
    try testing.expect(std.mem.indexOf(u8, w.buffered(), " (recurrence ") != null);
    _ = w.consumeAll();
    try (nemo_batch.Tally{}).print(&w, "nothing");
    try testing.expectEqual(0, w.buffered().len);
}

test "a text that grows takes no memory after its first pass" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    // The rows come from a state with a short window, as they do when a model opens.
    var shape = try nemo.State.alloc(gpa, &tp.exec, &tiny.model, tiny.config, 2);
    defer shape.free();
    var counted = testing.FailingAllocator.init(gpa, .{});
    var batch = try nemo_batch.Batch.alloc(counted.allocator(), &shape, tiny.config, nemo_batch.max_block);
    defer batch.free();
    var ids: [140]u32 = undefined;
    tokens(&ids, 8);
    for (0..2) |turn| {
        var state = try alloc(tiny, tp);
        defer state.free();
        try nemo_batch.prefill(&batch, &state, &tiny.model, ids[0..40]);
        if (turn == 0) try testing.expect(counted.allocations > 0);
        const before = counted.allocations;
        try nemo_batch.prefill(&batch, &state, &tiny.model, ids[40..100]);
        for (ids[100..110]) |id| {
            const one = [_]*nemo.State{&state};
            try nemo_batch.forwardChats(&batch, &one, &tiny.model, &.{id});
        }
        for (0..10) |i| {
            try nemo_batch.forward(&batch, &state, &tiny.model, ids[110 + i ..][0..3]);
            nemo_batch.keep(&batch, &state, 2);
        }
        try testing.expectEqual(before, counted.allocations);
    }
}

test "a block with the prompts of several chats gives the bits of single tokens" {
    const tp = try base.TestPool.start();
    defer tp.stop();
    const tiny = try base.Tiny.create(gpa, 0x5eed);
    defer tiny.destroy(gpa);
    const counts = [_]usize{ 90, 1, 120, 45 };
    var wide: [counts.len]nemo.State = undefined;
    var single: [counts.len]nemo.State = undefined;
    for (&wide, &single) |*a, *b| {
        a.* = try alloc(tiny, tp);
        b.* = try alloc(tiny, tp);
    }
    defer for (&wide, &single) |*a, *b| {
        a.free();
        b.free();
    };
    var batch = try nemo_batch.Batch.alloc(gpa, &wide[0], tiny.config, nemo_batch.max_block);
    defer batch.free();
    var ids: [256]u32 = undefined;
    tokens(&ids, 3);
    var states: [256]*nemo.State = undefined;
    var wanted: [256]bool = @splat(false);
    var n: usize = 0;
    for (counts, &wide) |count, *state| {
        @memset(states[n..][0..count], state);
        n += count;
        wanted[n - 1] = true;
    }
    try nemo_batch.forwardRows(&batch, &states, &tiny.model, &ids, &wanted);
    n = 0;
    for (counts, &wide, &single) |count, *a, *b| {
        _ = try nemo.prefill(b, &tiny.model, ids[n..][0..count]);
        try same(b, a);
        n += count;
    }
    // Each chat goes on alone.
    for (&wide, &single) |*a, *b| {
        const one = [_]*nemo.State{a};
        try nemo_batch.forwardChats(&batch, &one, &tiny.model, &.{6});
        _ = try nemo.forward(b, &tiny.model, 6);
        try same(b, a);
    }
}

/// A Nemo engine on the tiny model that steps through rows.
const Rig = struct {
    tp: base.TestPool,
    tiny: *base.Tiny,
    shape: nemo.State,
    batch: nemo_batch.Batch,
    model: Nemo,

    fn start(rig: *Rig, slots: u32) !void {
        rig.tp = try base.TestPool.start();
        errdefer rig.tp.stop();
        rig.tiny = try base.Tiny.create(gpa, 0x5eed);
        errdefer rig.tiny.destroy(gpa);
        rig.shape = try nemo.State.alloc(gpa, &rig.tp.exec, &rig.tiny.model, rig.tiny.config, 2);
        errdefer rig.shape.free();
        rig.batch = try nemo_batch.Batch.alloc(gpa, &rig.shape, rig.tiny.config, 32);
        errdefer rig.batch.free();
        rig.model = Nemo.init(rig.tp.exec, &rig.tiny.model, rig.tiny.config, null, 0, window);
        rig.model.experts = rig.tiny.float_experts.provider();
        rig.model.useRows(&rig.batch, slots);
    }

    fn stop(rig: *Rig) void {
        rig.batch.free();
        rig.shape.free();
        rig.tiny.destroy(gpa);
        rig.tp.stop();
    }
};

test "an engine on rows reports its width and steps like single tokens" {
    var rig: Rig = undefined;
    try rig.start(32);
    defer rig.stop();
    const api = rig.model.interface();
    try testing.expectEqual(32, api.info.chunk_width);
    try testing.expect(api.info.capabilities.batch and api.info.capabilities.copy and api.info.capabilities.rewind);
    try testing.expect(!api.info.capabilities.speculate and !api.info.capabilities.chunked);

    var handles: [32]*engine.State = undefined;
    var made: usize = 0;
    defer for (handles[0..made]) |h| api.destroy(gpa, h);
    var singles: [32]nemo.State = undefined;
    var done: usize = 0;
    defer for (singles[0..done]) |*s| s.free();
    while (made < handles.len) : (made += 1) {
        handles[made] = try api.create(gpa, 24);
        api.reset(handles[made]);
        singles[made] = try nemo.State.alloc(gpa, &rig.tp.exec, &rig.tiny.model, rig.tiny.config, 24);
        singles[made].expert_provider = rig.tiny.float_experts.provider();
        done += 1;
    }
    var prompt: [3]u32 = undefined;
    for (handles, &singles, 0..) |h, *s, i| {
        tokens(&prompt, i);
        try api.prefill(h, &prompt);
        try testing.expectEqualSlices(f32, try nemo.prefill(s, &rig.tiny.model, &prompt), api.logits(h));
    }
    var next: [32]u32 = undefined;
    for (0..3) |round| {
        tokens(&next, 900 + round);
        try api.stepBatch(&handles, &next);
        for (handles, &singles, next) |h, *s, t| try testing.expectEqualSlices(f32, try nemo.forward(s, &rig.tiny.model, t), api.logits(h));
    }
    // A step of one state goes through the rows too, and so does a batch of one.
    try api.step(handles[5], 7);
    try testing.expectEqualSlices(f32, try nemo.forward(&singles[5], &rig.tiny.model, 7), api.logits(handles[5]));
    try api.stepBatch(handles[6..7], &.{9});
    try testing.expectEqualSlices(f32, try nemo.forward(&singles[6], &rig.tiny.model, 9), api.logits(handles[6]));
    try testing.expectError(error.Malformed, api.vtable.step_batch(api.ptr, handles[0..0], &.{}));
    try testing.expectError(error.Malformed, api.prefill(handles[0], &.{}));
}

test "an engine with one slot leaves out the batch and still steps through rows" {
    var rig: Rig = undefined;
    try rig.start(1);
    defer rig.stop();
    const api = rig.model.interface();
    try testing.expectEqual(0, api.info.chunk_width);
    try testing.expect(!api.info.capabilities.batch);
    const handle = try api.create(gpa, 24);
    defer api.destroy(gpa, handle);
    api.reset(handle);
    var single = try nemo.State.alloc(gpa, &rig.tp.exec, &rig.tiny.model, rig.tiny.config, 24);
    defer single.free();
    single.expert_provider = rig.tiny.float_experts.provider();
    try api.prefill(handle, &base.tokens);
    try testing.expectEqualSlices(f32, try nemo.prefill(&single, &rig.tiny.model, &base.tokens), api.logits(handle));
    try api.step(handle, 5);
    try testing.expectEqualSlices(f32, try nemo.forward(&single, &rig.tiny.model, 5), api.logits(handle));
}

test "marks and copies of an engine on rows put a state back" {
    var rig: Rig = undefined;
    try rig.start(2);
    defer rig.stop();
    const api = rig.model.interface();
    const a = try api.create(gpa, 24);
    defer api.destroy(gpa, a);
    const b = try api.create(gpa, 24);
    defer api.destroy(gpa, b);
    api.reset(a);
    try api.prefill(a, base.tokens[0..3]);
    const mark = try api.markCreate(gpa, a);
    defer api.markDestroy(gpa, mark);
    api.markSave(mark, a);
    try api.step(a, 4);
    const after = try gpa.dupe(f32, api.logits(a));
    defer gpa.free(after);
    try api.copy(b, a);
    try testing.expectEqualSlices(f32, after, api.logits(b));
    api.markRestore(mark, a);
    try api.step(a, 4);
    try testing.expectEqualSlices(f32, after, api.logits(a));
    try api.step(b, 6);
    try api.step(a, 6);
    try testing.expectEqualSlices(f32, api.logits(b), api.logits(a));
}

/// Counts the saves of marks.
const Spy = struct {
    model: Nemo,
    saves: usize = 0,
    inner: *const fn (ptr: *anyopaque, mark: *engine.Mark, state: *engine.State) void = undefined,

    fn counted(ptr: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        const m: *Nemo = @ptrCast(@alignCast(ptr));
        const self: *Spy = @fieldParentPtr("model", m);
        self.saves += 1;
        self.inner(ptr, mark, state);
    }
};

fn answers(a: std.mem.Allocator, api: engine.Engine, rows: []const nemo_ids.Request, out: *std.Io.Writer.Allocating) !void {
    try engine_nemo.requests.run(a, api, rows, &out.writer, 120, 12, 1, 0, .{});
}

test "request files give the same answers alone and in rows, with a shared start kept" {
    var rig: Rig = undefined;
    try rig.start(3);
    defer rig.stop();
    var spy: Spy = .{ .model = rig.model };
    var api = spy.model.interface();
    var table = api.vtable.*;
    spy.inner = table.mark_save;
    table.mark_save = Spy.counted;
    api.vtable = &table;

    var long: [70]u32 = undefined;
    tokens(&long, 5);
    var other: [70]u32 = long;
    tokens(other[40..], 6);
    const short = [_]u32{ 3, 1, 4 };
    const requests = [_]nemo_ids.Request{
        .{ .prompt_token_ids = &long, .seed = 1, .max_tokens = 9, .id = .{ .integer = 1 } },
        .{ .prompt_token_ids = &other, .seed = 2, .max_tokens = 9, .id = .{ .integer = 2 } },
        .{ .prompt_token_ids = &long, .seed = 3, .temperature = 0.7, .max_tokens = 5, .id = .{ .integer = 3 } },
        .{ .prompt_token_ids = &short, .seed = 4, .max_tokens = 12, .min_p = 0.05, .id = .{ .integer = 4 } },
        .{ .prompt_token_ids = &long, .seed = 5, .max_tokens = 0, .id = .{ .integer = 5 } },
        .{ .prompt_token_ids = &other, .seed = 6, .max_tokens = 7, .id = .{ .integer = 6 } },
    };
    var together: std.Io.Writer.Allocating = .init(gpa);
    defer together.deinit();
    try answers(gpa, api, &requests, &together);
    try testing.expect(spy.saves > 0);
    try testing.expectEqual(requests.len, std.mem.countScalar(u8, together.written(), '\n'));
    for (&requests) |*row| {
        var one: std.Io.Writer.Allocating = .init(gpa);
        defer one.deinit();
        try answers(gpa, api, @as(*const [1]nemo_ids.Request, @ptrCast(row)), &one);
        try testing.expect(std.mem.indexOf(u8, together.written(), one.written()) != null);
    }
    // The same rows with two lanes give the same lines in some order.
    for ([_]u32{2}) |lanes| {
        spy.model.row_slots = lanes;
        var narrow: std.Io.Writer.Allocating = .init(gpa);
        defer narrow.deinit();
        api = spy.model.interface();
        api.vtable = &table;
        try answers(gpa, api, &requests, &narrow);
        var lines = std.mem.tokenizeScalar(u8, narrow.written(), '\n');
        while (lines.next()) |line| try testing.expect(std.mem.indexOf(u8, together.written(), line) != null);
    }
}

test "a Nemo directory with cards that cannot open leaves nothing behind" {
    var found: [tensix.max_cards]tensix.Found = undefined;
    if (tensix.probe(gpa, &found).len != 0) return error.SkipZigTest;
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch unreachable;
    var report: nemo_model.Report = .{};
    const cases = [_]struct { options: nemo_model.Options, step: nemo_model.Step, want: anyerror }{
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{} }, .dense_quant = .q8 }, .step = .config, .want = error.UnsupportedDeviceOptions },
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{ .slots = 2 } }, .draft_depth = 1 }, .step = .config, .want = error.UnsupportedDeviceOptions },
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{ .slots = 0 } } }, .step = .config, .want = error.UnsupportedDeviceOptions },
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{ .slots = 33 } } }, .step = .config, .want = error.UnsupportedDeviceOptions },
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{} }, .expert_load = .vram }, .step = .config, .want = error.UnsupportedDeviceOptions },
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{ .slots = 4 } } }, .step = .cards_open, .want = error.NoCards },
        .{ .options = .{ .tokenizer = false, .device = .{ .tenstorrent = .{ .cards = &.{5} } } }, .step = .cards_open, .want = error.CardUnavailable },
    };
    for (cases) |case| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try fixture.write(&tmp, null);
        defer gpa.free(path);
        if (nemo_model.Model.open(gpa, testing.io, path, &workers, case.options, &report)) |model| {
            model.close();
            return error.TestUnexpectedResult;
        } else |err| try testing.expectEqual(case.want, @as(anyerror, err));
        try testing.expectEqual(case.step, report.step);
    }
    try testing.expectEqual(5, report.bad_card);
}
