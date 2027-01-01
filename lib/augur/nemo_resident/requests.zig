const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const ids = @import("../nemo_ids.zig");
const sample = @import("../sample.zig");
const engine = @import("../engine.zig");
const resident = @import("runtime.zig");
const engine_nemo = @import("../engine_nemo.zig");
const Nemo = engine_nemo.Nemo;
const Allocator = std.mem.Allocator;
const State = engine.State;
const Writer = std.Io.Writer;

const Thinking = @import("../Thinking.zig");
const Lane = struct {
    thought: Thinking = .{},
    state: *State,
    request: ?*const ids.Request = null,
    random: std.Random.DefaultPrng = undefined,
    temperature: f32 = 1,
    min_p: f32 = 0,
    budget: usize = 0,
    output: std.ArrayList(u32) = .empty,
    scores: std.ArrayList(f32) = .empty,
    /// The scores after the cutoff, for a row that has one.
    sampled: std.ArrayList(f32) = .empty,
    drawn: sample.Drawn = undefined,

    fn finish(l: *Lane, w: *Writer, eos: bool) !void {
        try w.writeAll("{\"id\":");
        try std.json.Stringify.value(l.request.?.id, .{}, w);
        try w.writeAll(",\"response_token_ids\":");
        try ids.writeIds(w, l.output.items);
        try w.writeAll(",\"logprobs\":");
        try ids.writeLogprobs(w, l.scores.items);
        if (l.min_p > 0) {
            try w.writeAll(",\"sampled_logprobs\":");
            try ids.writeLogprobs(w, l.sampled.items);
        }
        try w.writeAll(",\"forced_index\":");
        try std.json.Stringify.value(l.thought.forced_index, .{}, w);
        try w.writeAll(if (eos) ",\"finish_reason\":\"stop\"}\n" else ",\"finish_reason\":\"length\"}\n");
        try w.flush();
        l.request = null;
    }
};

const Draw = struct {
    api: engine.Engine,
    lanes: []Lane,
    fn range(ptr: *anyopaque, first: usize, last: usize, _: usize) void {
        const d: *Draw = @ptrCast(@alignCast(ptr));
        for (d.lanes[first..last]) |*l| {
            if (l.request == null) continue;
            l.drawn = l.thought.draw(l.output.items.len, d.api.logits(l.state), l.temperature, l.min_p, l.random.random());
        }
    }
};

/// The rows in file order, but rows with an equal prompt follow the first of them.
fn arrange(a: Allocator, requests: []const ids.Request) ![]*const ids.Request {
    const Row = struct {
        request: *const ids.Request,
        first: usize,

        fn byPrompt(_: void, x: @This(), y: @This()) bool {
            return std.mem.order(u32, x.request.prompt_token_ids, y.request.prompt_token_ids) == .lt;
        }
        fn byFirst(_: void, x: @This(), y: @This()) bool {
            return x.first < y.first;
        }
    };
    const rows = try a.alloc(Row, requests.len);
    defer a.free(rows);
    for (requests, rows, 0..) |*request, *row, i| row.* = .{ .request = request, .first = i };
    // Both sorts are stable, so equal prompts keep the order of the file.
    std.mem.sort(Row, rows, {}, Row.byPrompt);
    for (rows[1..], rows[0 .. rows.len - 1]) |*row, before| {
        if (!Row.byPrompt({}, before, row.*)) row.first = before.first;
    }
    std.mem.sort(Row, rows, {}, Row.byFirst);
    const queue = try a.alloc(*const ids.Request, requests.len);
    for (rows, queue) |row, *q| q.* = row.request;
    return queue;
}

test "request rows keep the order of the file with equal prompts together" {
    const a = std.testing.allocator;
    const rows = [_]ids.Request{
        .{ .prompt_token_ids = &.{9} },
        .{ .prompt_token_ids = &.{ 2, 7 } },
        .{ .prompt_token_ids = &.{1} },
        .{ .prompt_token_ids = &.{9} },
        .{ .prompt_token_ids = &.{2} },
        .{ .prompt_token_ids = &.{9} },
    };
    const queue = try arrange(a, &rows);
    defer a.free(queue);
    for ([_]usize{ 0, 3, 5, 1, 2, 4 }, queue) |want, got| try std.testing.expectEqual(&rows[want], got);
}

/// A state that later rows start from. The NVIDIA engine keeps it as a `Prefix`, any other
/// engine as a mark.
const Kept = union(enum) {
    device: resident.Prefix,
    host: struct { history: []u32, mark: *engine.Mark },

    fn save(a: Allocator, api: engine.Engine, state: *State, start: []const u32, on_device: bool) !Kept {
        if (on_device) return .{ .device = try resident.Prefix.save(a, Nemo.residentSlot(state)) };
        const owned = try a.dupe(u32, start);
        errdefer a.free(owned);
        const mark = try api.markCreate(a, state);
        api.markSave(mark, state);
        return .{ .host = .{ .history = owned, .mark = mark } };
    }

    fn free(k: Kept, a: Allocator, api: engine.Engine) void {
        switch (k) {
            .device => |prefix| prefix.free(a),
            .host => |h| {
                api.markDestroy(a, h.mark);
                a.free(h.history);
            },
        }
    }

    fn history(k: Kept) []const u32 {
        return switch (k) {
            .device => |prefix| prefix.history,
            .host => |h| h.history,
        };
    }

    fn restore(k: Kept, api: engine.Engine, state: *State) !void {
        switch (k) {
            .device => |prefix| try prefix.restore(Nemo.residentSlot(state)),
            .host => |h| api.markRestore(h.mark, state),
        }
    }
};

/// Reads prompts, and reads a start that the next prompts share only once.
const Reader = struct {
    kept: ?Kept = null,
    on_device: bool = true,
    const step = @import("gdp_ir.zig").width;
    /// Rows to compare with, so that a long file stays cheap.
    const reach = 1024;

    /// How many tokens of `prompt` to keep for the rows `after` it. It is a multiple of `step`,
    /// so the rest is read in the same blocks as without a kept start.
    fn shared(prompt: []const u32, after: []const *const ids.Request) usize {
        return sharedBy(step, prompt, after);
    }

    /// As `shared`, with the size of a block. The host reads prompts in blocks of its rows.
    fn sharedBy(block: usize, prompt: []const u32, after: []const *const ids.Request) usize {
        var common = prompt.len - 1;
        var before = prompt;
        var prompts: usize = 0;
        var saved: usize = 0;
        var best: usize = 0;
        for (after[0..@min(after.len, reach)]) |r| {
            const other = r.prompt_token_ids;
            if (std.mem.eql(u32, other, before)) continue;
            before = other;
            common = @min(common, std.mem.findDiff(u32, prompt, other) orelse common);
            const start = common - common % block;
            if (start == 0) break;
            prompts += 1;
            if (start * prompts > saved) {
                saved = start * prompts;
                best = start;
            }
        }
        return best;
    }

    fn drop(r: *Reader, a: Allocator, api: engine.Engine) void {
        if (r.kept) |kept| kept.free(a, api);
        r.kept = null;
    }

    fn read(r: *Reader, a: Allocator, api: engine.Engine, state: *State, prompt: []const u32, after: []const *const ids.Request) !void {
        var done: usize = 0;
        if (r.kept) |kept| {
            const history = kept.history();
            if (prompt.len > history.len and std.mem.startsWith(u32, prompt, history)) done = history.len;
        }
        const start = sharedBy(if (r.on_device) step else engine_nemo.max_rows, prompt, after);
        if (done != 0) try r.kept.?.restore(api, state) else api.reset(state);
        // A start that is only a little longer is not worth another copy.
        if (start != 0 and start >= 2 * done) {
            try api.prefill(state, prompt[done..start]);
            r.drop(a, api);
            r.kept = try Kept.save(a, api, state, prompt[0..start], r.on_device);
            done = start;
        }
        try api.prefill(state, prompt[done..]);
    }
};

test "a start is kept when the next prompts share it" {
    const step = Reader.step;
    var long: [4][5 * step]u32 = undefined;
    for (&long, 0..) |*p, i| {
        for (p, 0..) |*token, at| token.* = @intCast(at);
        // The first two share more than all four do.
        if (i > 1) p[2 * step + 3] = 7;
        p[3 * step + 1] = @intCast(1000 + i);
    }
    var rows: [6]ids.Request = undefined;
    for (&rows, [_][]const u32{ &long[0], &long[0], &long[1], &long[2], &long[3], &.{9} }) |*r, p| r.* = .{ .prompt_token_ids = p };
    var queue: [rows.len]*const ids.Request = undefined;
    for (&rows, &queue) |*r, *q| q.* = r;
    try std.testing.expectEqual(2 * step, Reader.shared(&long[0], queue[1..]));
    try std.testing.expectEqual(3 * step, Reader.shared(&long[0], queue[1..3]));
    try std.testing.expectEqual(0, Reader.shared(&long[0], queue[1..2]));
    try std.testing.expectEqual(0, Reader.shared(&long[3], queue[5..]));
    try std.testing.expectEqual(0, Reader.shared(&.{9}, &.{}));
    // At least one token stays, because its scores choose the first answer token.
    const whole = ids.Request{ .prompt_token_ids = long[0][0 .. 2 * step] };
    try std.testing.expectEqual(step, Reader.shared(whole.prompt_token_ids, queue[0..1]));
}

/// The most rows in a pass, on the device or on the host.
const max_lanes = @max(resident.max_slots, engine_nemo.max_rows);

pub fn run(a: Allocator, api: engine.Engine, requests: []const ids.Request, w: *Writer, limit: u32, default_budget: usize, temperature: f32, min_p: f32, thinking: Thinking.Options) !void {
    if (requests.len == 0) return;
    const model: *Nemo = @ptrCast(@alignCast(api.ptr));
    const on_device = model.device_model != null;
    const count = @min(api.info.chunk_width, requests.len);
    if (!api.info.capabilities.batch or count == 0 or count > max_lanes) return error.Unsupported;
    const queue = try arrange(a, requests);
    defer a.free(queue);
    var lanes: [max_lanes]Lane = undefined;
    var made: usize = 0;
    defer for (lanes[0..made]) |*l| {
        api.destroy(a, l.state);
        l.output.deinit(a);
        l.scores.deinit(a);
        l.sampled.deinit(a);
    };
    while (made < count) : (made += 1) lanes[made] = .{ .state = try api.create(a, limit) };
    var next: usize = 0;
    var snapshot: ?Kept = null;
    defer if (snapshot) |kept| kept.free(a, api);
    var reader = Reader{ .on_device = on_device };
    defer reader.drop(a, api);
    var draw = Draw{ .api = api, .lanes = lanes[0..count] };
    while (true) {
        var source: ?*State = null;
        var remaining: usize = 0;
        for (draw.lanes) |l| if (l.request == null) {
            remaining += 1;
        };
        for (draw.lanes) |*l| {
            if (l.request != null) continue;
            while (next < queue.len) {
                const r = queue[next];
                next += 1;
                const prompt = r.prompt_token_ids;
                l.output.clearRetainingCapacity();
                l.scores.clearRetainingCapacity();
                l.sampled.clearRetainingCapacity();
                l.request = r;
                l.min_p = r.min_p orelse min_p;
                l.thought = try thinking.begin(prompt, r.max_thinking_tokens);
                l.budget = @min(r.max_tokens orelse default_budget, limit - prompt.len);
                if (l.budget == 0) {
                    try l.finish(w, false);
                    if (next == queue.len or !std.mem.eql(u32, prompt, queue[next].prompt_token_ids)) {
                        source = null;
                        if (snapshot) |kept| kept.free(a, api);
                        snapshot = null;
                    }
                    continue;
                }
                l.random = .init(r.seed.?);
                l.temperature = r.temperature orelse temperature;
                try l.output.ensureTotalCapacity(a, l.budget);
                try l.scores.ensureTotalCapacity(a, l.budget);
                try l.sampled.ensureTotalCapacity(a, l.budget);
                remaining -= 1;
                if (source) |src| {
                    try api.copy(l.state, src);
                } else if (snapshot) |kept| {
                    try kept.restore(api, l.state);
                } else {
                    try reader.read(a, api, l.state, prompt, queue[next..]);
                }
                const more = next < queue.len and std.mem.eql(u32, prompt, queue[next].prompt_token_ids);
                if (more) {
                    source = l.state;
                    if (remaining == 0 and snapshot == null) snapshot = try Kept.save(a, api, l.state, prompt, on_device);
                } else {
                    source = null;
                    if (snapshot) |kept| kept.free(a, api);
                    snapshot = null;
                }
                break;
            }
        }
        model.exec.run(count, count, &draw, Draw.range);
        var states: [max_lanes]*State = undefined;
        var tokens: [max_lanes]u32 = undefined;
        var n: usize = 0;
        for (draw.lanes) |*l| {
            if (l.request == null) continue;
            l.thought.observe(l.drawn.token);
            l.output.appendAssumeCapacity(l.drawn.token);
            l.scores.appendAssumeCapacity(l.drawn.logprob);
            l.sampled.appendAssumeCapacity(l.drawn.cut_logprob);
            const eos = l.drawn.token == tokenizer.Tekken.eos_id;
            if (eos or l.output.items.len == l.budget) {
                try l.finish(w, eos);
                continue;
            }
            states[n] = l.state;
            tokens[n] = l.drawn.token;
            n += 1;
        }
        if (n == 0 and next == queue.len) break;
        // Always the shared pass, so that a row does not depend on when its peers finish.
        if (n != 0) try api.stepBatch(states[0..n], tokens[0..n]);
    }
}

test "Nemo resident request seeds survive peer completion and slot reuse" {
    const Fake = struct {
        model: Nemo = undefined,
        prefills: usize = 0,
        copies: usize = 0,
        peak: usize = 0,
        singles: usize = 0,
        fn single(ptr: *anyopaque, _: *State, _: u32) engine.Error!void {
            get(ptr).singles += 1;
        }

        fn get(ptr: *anyopaque) *@This() {
            const m: *Nemo = @ptrCast(@alignCast(ptr));
            return @fieldParentPtr("model", m);
        }
        fn create(_: *anyopaque, a: Allocator, _: u32) engine.Error!*State {
            return @ptrCast(try a.create(u32));
        }
        fn destroy(_: *anyopaque, a: Allocator, s: *State) void {
            a.destroy(@as(*u32, @ptrCast(@alignCast(s))));
        }
        fn reset(_: *anyopaque, _: *State) void {}
        fn prefill(ptr: *anyopaque, _: *State, _: []const u32) engine.Error!void {
            get(ptr).prefills += 1;
        }
        fn copy(ptr: *anyopaque, _: *State, _: *const State) engine.Error!void {
            get(ptr).copies += 1;
        }
        fn logits(_: *anyopaque, _: *State) []const f32 {
            return &.{ 0, -1, -100, 0.25 };
        }
        fn step(ptr: *anyopaque, states: []const *State, _: []const u32) engine.Error!void {
            get(ptr).peak = @max(get(ptr).peak, states.len);
        }
    };
    var fake = Fake{};
    fake.model.exec = .{};
    fake.model.mtp = null;
    fake.model.device_model = null;
    fake.model.config.vocab_size = 4;
    fake.model.context = 32;
    var api = fake.model.interface();
    var table = api.vtable.*;
    table.create = Fake.create;
    table.destroy = Fake.destroy;
    table.reset = Fake.reset;
    table.prefill = Fake.prefill;
    table.copy = Fake.copy;
    table.logits = Fake.logits;
    table.step_batch = Fake.step;
    table.step = Fake.single;
    api.vtable = &table;
    api.info.chunk_width = 2;
    api.info.capabilities.batch = true;
    api.info.capabilities.copy = true;
    const rows = [_]ids.Request{
        .{ .prompt_token_ids = &.{ 4, 8 }, .seed = 1000, .temperature = 0.8, .max_tokens = 13, .id = .{ .integer = 1 } },
        .{ .prompt_token_ids = &.{5}, .seed = 1002, .max_tokens = 2, .id = .{ .integer = 2 } },
        .{ .prompt_token_ids = &.{ 4, 8 }, .seed = 1001, .max_tokens = 3, .id = .{ .integer = 3 } },
        .{ .prompt_token_ids = &.{6}, .seed = 1003, .max_tokens = 0, .id = .{ .integer = 4 } },
    };
    const a = std.testing.allocator;
    var multi = Writer.Allocating.init(a);
    defer multi.deinit();
    try run(a, api, &rows, &multi.writer, 32, 20, 1, 0, .{});
    try std.testing.expectEqual(2, fake.prefills);
    try std.testing.expectEqual(1, fake.copies);
    try std.testing.expectEqual(2, fake.peak);
    try std.testing.expectEqual(0, fake.singles);
    try std.testing.expectEqual(4, std.mem.countScalar(u8, multi.written(), '\n'));
    for (&rows) |*row| {
        var one = Writer.Allocating.init(a);
        defer one.deinit();
        try run(a, api, @as(*const [1]ids.Request, @ptrCast(row)), &one.writer, 32, 20, 1, 0, .{});
        try std.testing.expect(std.mem.indexOf(u8, multi.written(), one.written()) != null);
    }
    var limits = Writer.Allocating.init(a);
    defer limits.deinit();
    const limited = [_]ids.Request{
        .{ .prompt_token_ids = &.{3}, .seed = 1, .max_tokens = 4, .max_thinking_tokens = 0, .id = .{ .integer = 5 } },
        .{ .prompt_token_ids = &.{3}, .seed = 2, .max_tokens = 4, .id = .{ .integer = 6 } },
    };
    try run(a, api, &limited, &limits.writer, 32, 20, 0, 0, .{ .marks = .{ .start = 3, .end = 1 }, .limit = 2 });
    var lines = std.mem.tokenizeScalar(u8, limits.written(), '\n');
    var total: usize = 0;
    while (lines.next()) |line| {
        const parsed = try std.json.parseFromSlice(struct { id: u32, forced_index: usize, response_token_ids: []u32, logprobs: []f32 }, a, line, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const r = parsed.value;
        try std.testing.expectEqual(@as(usize, if (r.id == 5) 0 else 2), r.forced_index);
        try std.testing.expectEqual(1, r.response_token_ids[r.forced_index]);
        try std.testing.expectEqual(@import("../sample.zig").logProb(&.{ 0, -1, -100, 0.25 }, 1, 0), r.logprobs[r.forced_index]);
        total += 1;
    }
    try std.testing.expectEqual(2, total);
    var chosen = Writer.Allocating.init(a);
    defer chosen.deinit();
    // The best token is 0.25 and the next one 0, so a share of 0.9 leaves only the best.
    const cut_rows = [_]ids.Request{
        .{ .prompt_token_ids = &.{3}, .seed = 1, .max_tokens = 5, .min_p = 0.9 },
        .{ .prompt_token_ids = &.{3}, .seed = 1, .max_tokens = 5 },
    };
    try run(a, api, &cut_rows, &chosen.writer, 32, 20, 1, 0, .{});
    try std.testing.expect(std.mem.indexOf(u8, chosen.written(), "\"response_token_ids\":[3,3,3,3,3]") != null);
    try std.testing.expectEqual(1, std.mem.count(u8, chosen.written(), "\"sampled_logprobs\":[0,0,0,0,0]"));
    try std.testing.expectEqual(1, std.mem.count(u8, chosen.written(), "sampled_logprobs"));

    var tail = Writer.Allocating.init(a);
    defer tail.deinit();
    var staggered: [resident.batch_min]ids.Request = @splat(.{ .prompt_token_ids = &.{1}, .seed = 7, .temperature = 0, .max_tokens = 2 });
    staggered[0].max_tokens = 4;
    api.info.chunk_width = staggered.len;
    fake.singles = 0;
    try run(a, api, &staggered, &tail.writer, 32, 4, 0, 0, .{});
    try std.testing.expectEqual(staggered.len, fake.peak);
    try std.testing.expectEqual(0, fake.singles);
}
