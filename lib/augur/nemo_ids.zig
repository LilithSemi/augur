//! Token id lists for prompts and answers, and the one line JSON requests of batch mode.

const std = @import("std");

pub const ParseError = error{ BadToken, IdOutOfRange, BadBrackets, OutOfMemory };

/// Reads ids written as decimal numbers separated by white space or commas, or as a JSON
/// array. An empty text gives an empty list. An id at or above `vocab` is an error.
pub fn parseIds(gpa: std.mem.Allocator, text: []const u8, vocab: u32) ParseError![]u32 {
    var body = std.mem.trim(u8, text, " \t\r\n");
    if (body.len > 0 and body[0] == '[') {
        if (body[body.len - 1] != ']') return error.BadBrackets;
        body = body[1 .. body.len - 1];
    } else if (std.mem.indexOfAny(u8, body, "[]") != null) return error.BadBrackets;
    if (std.mem.indexOfAny(u8, body, "[]") != null) return error.BadBrackets;

    var list: std.ArrayList(u32) = .empty;
    errdefer list.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, body, " \t\r\n,");
    while (it.next()) |word| {
        const id = std.fmt.parseInt(u32, word, 10) catch |err| switch (err) {
            error.Overflow => return if (word[0] == '-') error.BadToken else error.IdOutOfRange,
            error.InvalidCharacter => return error.BadToken,
        };
        if (id >= vocab) return error.IdOutOfRange;
        try list.append(gpa, id);
    }
    return list.toOwnedSlice(gpa);
}

pub fn writeIds(w: *std.Io.Writer, ids: []const u32) std.Io.Writer.Error!void {
    try w.writeByte('[');
    for (ids, 0..) |id, i| {
        if (i != 0) try w.writeByte(',');
        try w.print("{d}", .{id});
    }
    try w.writeByte(']');
}

pub fn writeLogprobs(w: *std.Io.Writer, values: []const f32) std.Io.Writer.Error!void {
    try w.writeByte('[');
    for (values, 0..) |value, i| {
        if (i != 0) try w.writeByte(',');
        try w.print("{d}", .{value});
    }
    try w.writeByte(']');
}

/// One line of a request file. Missing fields take the command line values.
pub const Request = struct {
    id: std.json.Value = .null,
    prompt_token_ids: []const u32,
    /// Only `--score-ids` reads it.
    response_token_ids: []const u32 = &.{},
    max_tokens: ?u32 = null,
    max_thinking_tokens: ?u32 = null,
    seed: ?u64 = null,
    temperature: ?f32 = null,
    /// Leaves out the tokens less likely than this share of the best one.
    min_p: ?f32 = null,
};

/// The returned value borrows from `arena`.
pub fn parseRequest(arena: std.mem.Allocator, line: []const u8, vocab: u32) (ParseError || error{BadRequest})!Request {
    const request = std.json.parseFromSliceLeaky(Request, arena, line, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.BadRequest,
    };
    if (request.min_p) |share| if (!(share >= 0 and share <= 1)) return error.BadRequest;
    for (request.prompt_token_ids) |id| if (id >= vocab) return error.IdOutOfRange;
    for (request.response_token_ids) |id| if (id >= vocab) return error.IdOutOfRange;
    return request;
}

pub fn writeResponse(
    w: *std.Io.Writer,
    id: std.json.Value,
    ids: []const u32,
    logprobs: []const f32,
    /// Null leaves the field out.
    sampled: ?[]const f32,
    forced_index: ?usize,
) std.Io.Writer.Error!void {
    try w.writeAll("{\"id\":");
    try std.json.Stringify.value(id, .{}, w);
    try w.writeAll(",\"response_token_ids\":");
    try writeIds(w, ids);
    try w.writeAll(",\"logprobs\":");
    try writeLogprobs(w, logprobs);
    if (sampled) |values| {
        try w.writeAll(",\"sampled_logprobs\":");
        try writeLogprobs(w, values);
    }
    try w.writeAll(",\"forced_index\":");
    try std.json.Stringify.value(forced_index, .{}, w);
    try w.writeAll("}\n");
}

const testing = std.testing;

test "nemo ids parse white space, commas and a JSON array alike" {
    const want = [_]u32{ 1, 22, 333 };
    for ([_][]const u8{ "1 22 333", "1,22,333", "1, 22,\n333\n", "[1, 22, 333]", " [1,22,333] " }) |text| {
        const got = try parseIds(testing.allocator, text, 1000);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u32, &want, got);
    }
}

test "nemo ids parse an empty text as an empty list" {
    for ([_][]const u8{ "", "  \n", "[]", "[ ]" }) |text| {
        const got = try parseIds(testing.allocator, text, 10);
        defer testing.allocator.free(got);
        try testing.expectEqual(@as(usize, 0), got.len);
    }
}

test "nemo ids reject a bad token, an id past the vocabulary and bad brackets" {
    try testing.expectError(error.BadToken, parseIds(testing.allocator, "1 x 3", 10));
    try testing.expectError(error.BadToken, parseIds(testing.allocator, "1 -2 3", 10));
    try testing.expectError(error.BadToken, parseIds(testing.allocator, "1 2.5", 10));
    try testing.expectError(error.IdOutOfRange, parseIds(testing.allocator, "1 10", 10));
    try testing.expectError(error.IdOutOfRange, parseIds(testing.allocator, "99999999999", 10));
    try testing.expectError(error.BadBrackets, parseIds(testing.allocator, "[1, 2", 10));
    try testing.expectError(error.BadBrackets, parseIds(testing.allocator, "1, 2]", 10));
    try testing.expectError(error.BadBrackets, parseIds(testing.allocator, "[1, [2]]", 10));
}

test "nemo ids write a JSON array" {
    var buffer: [64]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try writeIds(&w, &.{ 1, 2, 3 });
    try testing.expectEqualStrings("[1,2,3]", w.buffered());
}

test "nemo request parses fields and keeps unknown ones out" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const r = try parseRequest(arena_state.allocator(),
        \\{"id":"a-1","prompt_token_ids":[1,5,7],"max_tokens":9,"max_thinking_tokens":0,"seed":4,"temperature":0.5,"min_p":0.005,"extra":true}
    , 100);
    try testing.expectEqualStrings("a-1", r.id.string);
    try testing.expectEqualSlices(u32, &.{ 1, 5, 7 }, r.prompt_token_ids);
    try testing.expectEqual(@as(?u32, 9), r.max_tokens);
    try testing.expectEqual(@as(?u32, 0), r.max_thinking_tokens);
    try testing.expectEqual(@as(?u64, 4), r.seed);
    try testing.expectEqual(@as(?f32, 0.5), r.temperature);
    try testing.expectEqual(@as(?f32, 0.005), r.min_p);
    for ([_][]const u8{ "-0.1", "1.5" }) |bad| {
        const line = try arena_state.allocator().print("{{\"prompt_token_ids\":[1],\"min_p\":{s}}}", .{bad});
        try testing.expectError(error.BadRequest, parseRequest(arena_state.allocator(), line, 100));
    }
    try testing.expectError(error.IdOutOfRange, parseRequest(arena_state.allocator(), "{\"prompt_token_ids\":[100]}", 100));
    try testing.expectError(error.BadRequest, parseRequest(arena_state.allocator(), "{\"id\":1}", 100));
}

test "nemo response line carries id, ids and log probabilities" {
    var buffer: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try writeResponse(&w, .{ .integer = 7 }, &.{ 4, 2 }, &.{ -0.5, -1.25 }, null, null);
    try testing.expectEqualStrings("{\"id\":7,\"response_token_ids\":[4,2],\"logprobs\":[-0.5,-1.25],\"forced_index\":null}\n", w.buffered());
    w.end = 0;
    try writeResponse(&w, .{ .integer = 7 }, &.{4}, &.{-0.5}, &.{-0.25}, 0);
    try testing.expectEqualStrings("{\"id\":7,\"response_token_ids\":[4],\"logprobs\":[-0.5],\"sampled_logprobs\":[-0.25],\"forced_index\":0}\n", w.buffered());
}

/// The seed of one request row. A row seed wins. Without one, a global seed gives the global
/// seed plus the row index, and with neither the row has no seed.
pub fn rowSeed(row: ?u64, global: ?u64, index: usize) ?u64 {
    if (row) |seed| return seed;
    if (global) |seed| return seed +% index;
    return null;
}

test "nemo row seed prefers the row, then the global seed plus the index" {
    try testing.expectEqual(@as(?u64, 5), rowSeed(5, 100, 3));
    try testing.expectEqual(@as(?u64, 103), rowSeed(null, 100, 3));
    try testing.expectEqual(@as(?u64, null), rowSeed(null, null, 3));
}

test "nemo request rows carry response ids that are range checked" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const row = try parseRequest(arena_state.allocator(), "{\"id\":\"a\",\"prompt_token_ids\":[1,2],\"response_token_ids\":[3,4,5]}", 100);
    try testing.expectEqualSlices(u32, &.{ 3, 4, 5 }, row.response_token_ids);
    const plain = try parseRequest(arena_state.allocator(), "{\"prompt_token_ids\":[1]}", 100);
    try testing.expectEqual(@as(usize, 0), plain.response_token_ids.len);
    try testing.expectError(error.IdOutOfRange, parseRequest(arena_state.allocator(), "{\"prompt_token_ids\":[1],\"response_token_ids\":[100]}", 100));
}
