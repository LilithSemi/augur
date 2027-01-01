const std = @import("std");
const augur_weights = @import("augur-weights");
const tokenizer = @import("augur-tokenizer");
const api = @import("../engine.zig");
const engine_qwen = @import("engine.zig");
const draft = @import("draft.zig");
const forward = @import("forward.zig");
const loader = @import("loader.zig");
const files = @import("loader_test.zig");
const forward_test = @import("forward_test.zig");
const synthetic = @import("synthetic_test.zig");
const tiny = @import("tiny.zig");
const Config = @import("Config.zig").Config;

const testing = std.testing;
const gpa = testing.allocator;
pub const limit = 40;

/// The small model with random weights.
pub const Small = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    config: Config,
    store: augur_weights.Store,
    model: loader.Model,

    pub fn init(self: *Small) !void {
        return self.initVocab(null);
    }

    /// `vocab` replaces the 40 tokens of the small model, so a guess is right more often.
    pub fn initVocab(self: *Small, vocab: ?u32) !void {
        self.tmp = testing.tmpDir(.{});
        self.arena = .init(gpa);
        const arena = self.arena.allocator();
        if (vocab) |v| {
            const json = try std.mem.replaceOwned(u8, arena, tiny.json, "\"vocab_size\": 40", try std.fmt.allocPrint(arena, "\"vocab_size\": {d}", .{v}));
            self.config = try .fromJson(gpa, json);
        } else self.config = try tiny.config(gpa);
        var mtp: usize = 0;
        var vision: usize = 0;
        const entries = try files.checkpoint(arena, self.config, &mtp, &vision);
        for (entries, 0..) |*entry, i| {
            if (std.mem.eql(u8, entry.dtype, "BF16")) entry.bytes = (try synthetic.matrix(arena, 100 + i, entry.dims, 0.4)).data;
        }
        try files.writeFile(&self.tmp, entries);
        self.store = try files.openTiny(&self.tmp);
        self.model = try .load(gpa, &self.store, self.config);
    }

    pub fn deinit(self: *Small) void {
        self.model.deinit();
        self.store.deinit();
        self.config.deinit();
        self.arena.deinit();
        self.tmp.cleanup();
    }
};

/// An engine over the small model.
pub const Rig = struct {
    small: Small,
    threads: synthetic.Rig,
    rows: forward.Batch,
    qwen: engine_qwen.Engine,
    weights: ?loader.Draft = null,
    drafter: ?draft.Drafter = null,

    pub fn init(self: *Rig, threads: usize, slots: u32) !void {
        return self.initWith(threads, slots, null, 0);
    }

    /// With `drafts` above zero the engine drafts that many tokens. Windows go up to `limit`.
    pub fn initWith(self: *Rig, threads: usize, slots: u32, vocab: ?u32, drafts: u32) !void {
        return self.initSized(threads, slots, vocab, drafts, 8, limit, 8);
    }

    /// `initWith` with passes of `width` rows, matrix products of `project` rows and windows up to `window`.
    pub fn initSized(self: *Rig, threads: usize, slots: u32, vocab: ?u32, drafts: u32, width: usize, window: u32, project: usize) !void {
        try self.small.initVocab(vocab);
        errdefer self.small.deinit();
        self.threads = try .init(gpa, threads);
        errdefer self.threads.deinit(gpa);
        self.rows = try .allocProject(gpa, &self.threads.exec, &self.small.model, self.small.config, width, window, project);
        errdefer self.rows.free();
        self.qwen = .init(self.threads.exec, &self.small.model, self.small.config, &self.rows, window, slots);
        self.weights = null;
        self.drafter = null;
        if (drafts == 0) return;
        self.weights = try .load(gpa, &self.small.store, self.small.config);
        errdefer self.weights.?.deinit();
        self.drafter = try .alloc(gpa, &self.weights.?, &self.small.model, self.small.config, @min(width, forward.max_rows));
        errdefer self.drafter.?.free();
        try self.qwen.enableDrafts(&self.drafter.?, drafts);
    }

    pub fn deinit(self: *Rig) void {
        if (self.drafter) |*d| d.free();
        if (self.weights) |*w| w.deinit();
        self.rows.free();
        self.threads.deinit(gpa);
        self.small.deinit();
    }
};

const text = [_]u32{ 3, 9, 1, 7, 22, 4, 4, 15, 30, 2, 9, 1, 7, 5, 38, 11, 12, 13, 3, 9, 1, 0 };

test "one chat reads a prompt and steps like the rows do" {
    var rig: Rig = undefined;
    try rig.init(2, 1);
    defer rig.deinit();
    const e = rig.qwen.interface();
    try testing.expectEqual(rig.small.config.vocab, e.info.vocab);
    try testing.expect(e.info.capabilities.rewind and e.info.capabilities.copy and !e.info.capabilities.batch);

    const a = try e.create(gpa, limit);
    defer e.destroy(gpa, a);
    const b = try e.create(gpa, limit);
    defer e.destroy(gpa, b);
    try e.prefill(a, &text);
    for (text) |token| try e.step(b, token);
    try forward_test.expectNear(e.logits(a), e.logits(b));
    try testing.expectEqual(text.len, engine_qwen.Engine.concrete(a).pos);

    e.reset(a);
    try testing.expectEqual(@as(usize, 0), engine_qwen.Engine.concrete(a).pos);
    try e.prefill(a, &text);
    try forward_test.expectNear(e.logits(a), e.logits(b));
}

test "several chats in one pass give the logits of each chat alone" {
    var rig: Rig = undefined;
    try rig.init(3, 3);
    defer rig.deinit();
    const e = rig.qwen.interface();
    try testing.expectEqual(@as(u32, 3), e.info.chunk_width);
    try testing.expect(e.info.capabilities.batch);

    const cuts = [3]usize{ 5, 9, 14 };
    var together: [3]*api.State = undefined;
    var alone: [3]*api.State = undefined;
    for (&together, &alone, cuts) |*t, *s, cut| {
        t.* = try e.create(gpa, limit);
        s.* = try e.create(gpa, limit);
        try e.prefill(t.*, text[0..cut]);
        try e.prefill(s.*, text[0..cut]);
    }
    defer for (together, alone) |t, s| {
        e.destroy(gpa, t);
        e.destroy(gpa, s);
    };
    for (0..4) |round| {
        const tokens = [3]u32{ @intCast(3 + round), @intCast(20 + round), @intCast(7 + round) };
        try e.stepBatch(&together, &tokens);
        for (alone, tokens, together) |s, token, t| {
            try e.step(s, token);
            try synthetic.expectSame(e.logits(s), e.logits(t));
        }
    }
    // Two of the three chats take a pass.
    try e.stepBatch(together[1..], &.{ 5, 6 });
    try e.step(alone[1], 5);
    try e.step(alone[2], 6);
    try synthetic.expectSame(e.logits(alone[1]), e.logits(together[1]));
    try synthetic.expectSame(e.logits(alone[2]), e.logits(together[2]));
}

test "a mark and a copy bring a chat back" {
    var rig: Rig = undefined;
    try rig.init(0, 2);
    defer rig.deinit();
    const e = rig.qwen.interface();
    const a = try e.create(gpa, limit);
    defer e.destroy(gpa, a);
    const b = try e.create(gpa, limit);
    defer e.destroy(gpa, b);
    try e.prefill(a, text[0..10]);
    const mark = try e.markCreate(gpa, a);
    defer e.markDestroy(gpa, mark);
    e.markSave(mark, a);

    var first: [3][]f32 = undefined;
    defer for (first) |row| gpa.free(row);
    for (text[10..13], &first) |token, *row| {
        try e.step(a, token);
        row.* = try gpa.dupe(f32, e.logits(a));
    }
    e.markRestore(mark, a);
    try testing.expectEqual(@as(usize, 10), engine_qwen.Engine.concrete(a).pos);
    try e.copy(b, a);
    for (text[10..13], first) |token, row| {
        try e.step(a, token);
        try synthetic.expectSame(row, e.logits(a));
        try e.step(b, token);
        try synthetic.expectSame(row, e.logits(b));
    }
}

test "a full window and a call that does not fit are refused" {
    var rig: Rig = undefined;
    try rig.init(0, 1);
    defer rig.deinit();
    const e = rig.qwen.interface();
    try testing.expectError(error.Malformed, e.create(gpa, limit + 1));
    try testing.expectError(error.Malformed, e.create(gpa, 0));

    const small = try e.create(gpa, 12);
    defer e.destroy(gpa, small);
    try testing.expectError(error.Malformed, e.prefill(small, &.{}));
    try testing.expectError(error.Full, e.prefill(small, text[0..13]));
    try e.prefill(small, text[0..12]);
    try testing.expectError(error.Full, e.step(small, 3));
    const other = try e.create(gpa, 8);
    defer e.destroy(gpa, other);
    try testing.expectError(error.Full, e.copy(other, small));

    // The engine of one slot has no pass of several chats, and the calls it lacks say so.
    try testing.expectError(error.Unsupported, e.stepBatch(&.{small}, &.{3}));
    try testing.expectError(error.Unsupported, e.advance(small, &.{3}));
    try testing.expectError(error.Unsupported, e.finish(small));
    var out: [2]u32 = undefined;
    try testing.expectError(error.Unsupported, e.stepMany(small, 3, 1, &out));
}

test "a chat cannot take two tokens of one pass" {
    var rig: Rig = undefined;
    try rig.init(0, 2);
    defer rig.deinit();
    const e = rig.qwen.interface();
    const a = try e.create(gpa, limit);
    defer e.destroy(gpa, a);
    const b = try e.create(gpa, limit);
    defer e.destroy(gpa, b);
    try e.prefill(a, text[0..3]);
    try e.prefill(b, text[0..3]);
    try testing.expectError(error.Malformed, e.stepBatch(&.{ a, a }, &.{ 1, 2 }));
    try testing.expectError(error.Malformed, e.stepBatch(&.{}, &.{}));
}

/// A tokenizer with the 256 byte tokens and the control tokens of the model.
pub fn tinyTokenizer(arena: std.mem.Allocator) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[");
    const added = [_]struct { []const u8, bool }{
        .{ "<|endoftext|>", true }, .{ "<|im_start|>", true }, .{ "<|im_end|>", true }, .{ "<think>", false }, .{ "</think>", false },
    };
    for (added, 0..) |item, i| {
        if (i != 0) try w.writeByte(',');
        try w.print("{{\"id\":{d},\"content\":\"{s}\",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":{}}}", .{ 256 + i, item[0], item[1] });
    }
    try w.writeAll("],\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":");
    try w.writeAll("\"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{L}\\\\p{M}]+|\\\\p{N}| ?[^\\\\s\\\\p{L}\\\\p{M}\\\\p{N}]+[\\\\r\\\\n]*|\\\\s*[\\\\r\\\\n]+|\\\\s+(?!\\\\S)|\\\\s+\"");
    try w.writeAll("},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":true,\"use_regex\":false}]},");
    try w.writeAll("\"post_processor\":null,\"decoder\":{\"type\":\"ByteLevel\"},\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (tokenizer.gpt2_bytes.byte_to_code, 0..) |code, byte| {
        if (byte != 0) try w.writeByte(',');
        var utf8: [4]u8 = undefined;
        const len = try std.unicode.utf8Encode(code, &utf8);
        try std.json.Stringify.value(utf8[0..len], .{}, w);
        try w.print(":{d}", .{byte});
    }
    try w.writeAll("},\"merges\":[]}}");
    return out.toOwnedSlice();
}

test "the text of the model makes prompts, stops and marks" {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const json = try tinyTokenizer(arena);
    var bpe = try tokenizer.HfBpe.init(gpa, json);
    defer bpe.deinit();
    var qwen_text: engine_qwen.Text = .init(&bpe);
    const t = qwen_text.text();
    try testing.expect(t.reasoning_opens and t.thinking_switch and !t.features.tools);

    const cases = [_]struct { request: api.Prompt, want: []const u8 }{
        .{
            .request = .{ .text = "Hello", .effort = .high },
            .want = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n",
        },
        .{
            .request = .{ .text = "Hello", .system = "Be brief.", .effort = .high, .thinking = false },
            .want = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        },
        .{
            .request = .{ .text = "Hello", .effort = .high, .prefill = "Sure" },
            .want = "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\nSure",
        },
        .{ .request = .{ .text = "abc 12", .mode = .raw }, .want = "abc 12" },
    };
    for (cases) |case| {
        const ids = try t.prompt(gpa, case.request);
        defer gpa.free(ids);
        const back = try bpe.decode(gpa, ids);
        defer gpa.free(back);
        try testing.expectEqualStrings(case.want, back);
        const same = try bpe.encode(gpa, case.want);
        defer gpa.free(same);
        try testing.expectEqualSlices(u32, same, ids);
    }
    try testing.expectError(error.Unsupported, t.prompt(gpa, .{ .text = "x", .system = "s", .mode = .raw }));

    // The default effort puts its words in a system turn.
    const wordy = try t.prompt(gpa, .{ .text = "Hi" });
    defer gpa.free(wordy);
    const wordy_text = try bpe.decode(gpa, wordy);
    defer gpa.free(wordy_text);
    try testing.expect(std.mem.startsWith(u8, wordy_text, "<|im_start|>system\nReasoning effort is set to xhigh."));

    try testing.expect(t.isStop(258) and t.isStop(256));
    try testing.expect(!t.isStop(259) and !t.isStop(65));
    const marks = qwen_text.marks().?;
    try testing.expectEqual(@as(u32, 259), marks.start);
    try testing.expectEqual(@as(u32, 260), marks.end);

    var piece: std.ArrayList(u8) = .empty;
    defer piece.deinit(gpa);
    try t.decodeToken(258, false, &piece, gpa);
    try testing.expectEqual(@as(usize, 0), piece.items.len);
    try t.decodeToken(258, true, &piece, gpa);
    try testing.expectEqualStrings("<|im_end|>", piece.items);
    piece.clearRetainingCapacity();
    try t.decodeToken(259, false, &piece, gpa);
    try t.decodeToken('A', false, &piece, gpa);
    try testing.expectEqualStrings("<think>A", piece.items);

    const ids = try t.tokenize(gpa, "a<|im_end|>b");
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 'a', 258, 'b' }, ids);
}
