const std = @import("std");
const wr = @import("wide_residual.zig");

const testing = std.testing;
const fixture_text = @embedFile("testdata/nemo_resid_ref.json");
const tolerance = 2e-6;

fn hexArray(allocator: std.mem.Allocator, section: std.json.ObjectMap, key: []const u8) ![]f32 {
    const items = section.get(key).?.array.items;
    const result = try allocator.alloc(f32, items.len);
    for (items, result) |item, *r| r.* = @floatCast(try std.fmt.parseFloat(f64, item.string));
    return result;
}

fn maxRelError(expected: []const f32, actual: []const f32) f32 {
    var worst: f32 = 0;
    for (expected, actual) |e, a| {
        worst = @max(worst, @abs(e - a) / @max(@abs(e), 1e-3));
    }
    return worst;
}

const Case = struct {
    dim: usize,
    streams: []f32,
    read_logit: [3]f32,
    norm_w: []f32,
    normed: []f32,
    update: []f32,
    write_logit: [3]f32,
    retention_logit: [3]f32,
    streams_out: []f32,
    readout_logit: [3]f32,
    readout: []f32,
};

fn loadCase(arena: std.mem.Allocator, root: std.json.ObjectMap, name: []const u8) !Case {
    const sec = root.get(name).?.object;
    const read_logit = try hexArray(arena, sec, "read_logit");
    const write_logit = try hexArray(arena, sec, "write_logit");
    const retention_logit = try hexArray(arena, sec, "retention_logit");
    const readout_logit = try hexArray(arena, sec, "readout_logit");
    return .{
        .dim = @intCast(sec.get("dim").?.integer),
        .streams = try hexArray(arena, sec, "streams"),
        .read_logit = read_logit[0..3].*,
        .norm_w = try hexArray(arena, sec, "norm_w"),
        .normed = try hexArray(arena, sec, "normed"),
        .update = try hexArray(arena, sec, "update"),
        .write_logit = write_logit[0..3].*,
        .retention_logit = retention_logit[0..3].*,
        .streams_out = try hexArray(arena, sec, "streams_out"),
        .readout_logit = readout_logit[0..3].*,
        .readout = try hexArray(arena, sec, "readout"),
    };
}

const Errors = struct { read: f32, write: f32, readout: f32 };

fn run(
    arena: std.mem.Allocator,
    c: Case,
    tokens: usize,
    forget: f32,
    read_logit: [3]f32,
    retention_sign: f32,
) !Errors {
    const dim = c.dim;
    const per = 3 * dim;
    var worst = Errors{ .read = 0, .write = 0, .readout = 0 };
    const out = try arena.alloc(f32, dim);
    const work = try arena.alloc(f32, per);
    var retention = c.retention_logit;
    for (&retention) |*r| r.* *= retention_sign;
    for (0..tokens) |t| {
        const streams = c.streams[t * per ..][0..per];

        wr.read(out, streams, &read_logit, c.norm_w, 1e-5);
        worst.read = @max(worst.read, maxRelError(c.normed[t * dim ..][0..dim], out));

        wr.read(out, streams, &c.readout_logit, c.norm_w, 1e-5);
        worst.readout = @max(worst.readout, maxRelError(c.readout[t * dim ..][0..dim], out));

        @memcpy(work, streams);
        wr.write(work, c.update[t * dim ..][0..dim], &c.write_logit, &retention, forget);
        worst.write = @max(worst.write, maxRelError(c.streams_out[t * per ..][0..per], work));
    }
    return worst;
}

fn checkSection(name: []const u8, distinct_read_logits: bool) !void {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena, fixture_text, .{});
    const root = parsed.object;
    const tokens: usize = @intCast(root.get("tokens").?.integer);
    try testing.expectEqual(@as(usize, 4), tokens);
    const c = try loadCase(arena, root, name);
    try testing.expectEqual(tokens * 3 * c.dim, c.streams.len);

    const good = try run(arena, c, tokens, wr.max_forget, c.read_logit, 1.0);
    try testing.expect(good.read < tolerance);
    try testing.expect(good.write < tolerance);
    try testing.expect(good.readout < tolerance);

    const wrong_forget = try run(arena, c, tokens, 0.2, c.read_logit, 1.0);
    try testing.expect(wrong_forget.write > 100 * tolerance);

    if (distinct_read_logits) {
        const swapped = [3]f32{ c.read_logit[2], c.read_logit[1], c.read_logit[0] };
        const wrong_order = try run(arena, c, tokens, wr.max_forget, swapped, 1.0);
        try testing.expect(wrong_order.read > 100 * tolerance);
    }

    const wrong_sign = try run(arena, c, tokens, wr.max_forget, c.read_logit, -1.0);
    try testing.expect(wrong_sign.write > 100 * tolerance);
}

test "wide residual read, write and readout match the fixture on synthetic logits" {
    try checkSection("syn", true);
}

test "wide residual read, write and readout match the fixture on real logits" {
    try checkSection("real_logits", false);
}
