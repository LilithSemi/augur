const std = @import("std");
const metrics = @import("metrics.zig");

test "a report with no slots still names the model and the window" {
    const text = try metrics.body(std.testing.allocator, &.{.{ .name = "glm", .window = 2048, .slots = &.{}, .report = .{
        .decoding = 0,
        .reading = 0,
        .open = 0,
        .tokens = 0,
        .decode_ns = 0,
    } }});
    defer std.testing.allocator.free(text);

    try std.testing.expect(std.mem.indexOf(u8, text, "\"model\":\"glm\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"window\":2048") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"slots\":[]") != null);
    // No time spent means no rate rather than a division by zero.
    try std.testing.expect(std.mem.indexOf(u8, text, "\"tokens_per_second\":0") != null);
}

test "a rate comes out of the tokens and the time they took" {
    const slots = [_]metrics.Slot{
        .{ .state = .decoding, .tokens = 40, .reused = 31, .marked = true },
        .{ .state = .idle, .tokens = 12, .reused = 0, .marked = false },
    };
    const text = try metrics.body(std.testing.allocator, &.{.{ .name = "glm", .window = 4096, .slots = &slots, .report = .{
        .decoding = 1,
        .reading = 0,
        .open = 2,
        .tokens = 8,
        .decode_ns = 2_000_000_000,
    } }});
    defer std.testing.allocator.free(text);

    try std.testing.expect(std.mem.indexOf(u8, text, "\"tokens_per_second\":4") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"state\":\"decoding\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"state\":\"idle\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"reused\":31") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"open\":2") != null);
}

test "the Prometheus text has every token count and cumulative buckets" {
    const gpa = std.testing.allocator;
    var totals: metrics.Totals = .{ .output = 7 };
    totals.prompt(30, 0, 0);
    totals.prompt(14, 33, 5);
    totals.outcomes.set(.stop, 2);
    totals.duration.observe(50 * std.time.ns_per_ms);
    totals.duration.observe(2 * std.time.ns_per_s);
    totals.duration.observe(1000 * std.time.ns_per_s);
    const slots = [_]metrics.Slot{
        .{ .state = .decoding, .tokens = 40, .reused = 31, .marked = true },
        .{ .state = .idle, .tokens = 12, .reused = 0, .marked = false },
    };
    const text = try metrics.prometheus(gpa, &.{.{ .name = "a\"b\\c", .window = 4096, .slots = &slots, .report = .{
        .decoding = 1,
        .reading = 0,
        .open = 2,
        .tokens = 8,
        .decode_ns = 1_500_000_000,
        .waiting = 3,
        .totals = totals,
    } }});
    defer gpa.free(text);

    for ([_][]const u8{
        "# TYPE augur_input_tokens_total counter\n",
        "augur_input_tokens_total{model=\"a\\\"b\\\\c\",source=\"computed\"} 44\n",
        "augur_input_tokens_total{model=\"a\\\"b\\\\c\",source=\"cached\"} 33\n",
        "augur_input_tokens_total{model=\"a\\\"b\\\\c\",source=\"reread\"} 5\n",
        "augur_model_swaps_total{model=\"a\\\"b\\\\c\"} 0\n",
        "augur_output_tokens_total{model=\"a\\\"b\\\\c\"} 7\n",
        ",result=\"hit\"} 1\n",
        ",result=\"miss\"} 1\n",
        ",outcome=\"stop\"} 2\n",
        ",outcome=\"cancelled\"} 0\n",
        "augur_request_duration_seconds_bucket{model=\"a\\\"b\\\\c\",le=\"0.1\"} 1\n",
        "le=\"2.5\"} 2\n",
        "le=\"600\"} 2\n",
        "le=\"+Inf\"} 3\n",
        "augur_request_duration_seconds_sum{model=\"a\\\"b\\\\c\"} 1002.05\n",
        "augur_request_duration_seconds_count{model=\"a\\\"b\\\\c\"} 3\n",
        "augur_decode_seconds_total{model=\"a\\\"b\\\\c\"} 1.5\n",
        "augur_requests_waiting{model=\"a\\\"b\\\\c\"} 3\n",
        ",state=\"decoding\"} 1\n",
        ",state=\"reading\"} 0\n",
    }) |line| {
        if (std.mem.indexOf(u8, text, line) == null) {
            std.debug.print("missing {s}in:\n{s}", .{ line, text });
            return error.TestExpectedEqual;
        }
    }
    try std.testing.expect(text[text.len - 1] == '\n');
}

const quiet: metrics.Report = .{ .decoding = 0, .reading = 0, .open = 0, .tokens = 0, .decode_ns = 0 };

test "two models share the head of every metric and have a line each" {
    const gpa = std.testing.allocator;
    var busy = quiet;
    busy.totals.output = 9;
    const models = [_]metrics.Model{
        .{ .name = "glm", .window = 32768, .slots = &.{}, .report = quiet },
        .{ .name = "nemo", .window = 8192, .slots = &.{}, .report = busy, .placement = .gpu, .device = 1, .device_bytes = 4096 },
    };
    const text = try metrics.prometheus(gpa, &models);
    defer gpa.free(text);

    for ([_][]const u8{
        "augur_output_tokens_total{model=\"glm\"} 0\naugur_output_tokens_total{model=\"nemo\"} 9\n",
        "augur_model_loaded{model=\"glm\",placement=\"gpu\"} 0\n",
        "augur_model_loaded{model=\"glm\",placement=\"cpu\"} 1\n",
        "augur_model_loaded{model=\"nemo\",placement=\"gpu\"} 1\n",
        "augur_model_loaded{model=\"nemo\",placement=\"unloaded\"} 0\n",
        "augur_gpu_memory_bytes{model=\"nemo\",device=\"1\"} 4096\n",
        "augur_context_window_tokens{model=\"glm\"} 32768\naugur_context_window_tokens{model=\"nemo\"} 8192\n",
    }) |line| try std.testing.expect(std.mem.indexOf(u8, text, line) != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "augur_gpu_memory_bytes{model=\"glm\"") == null);

    // A repeated head is an error to a scraper.
    var heads: std.StringHashMapUnmanaged(void) = .empty;
    defer heads.deinit(gpa);
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "# ")) try heads.putNoClobber(gpa, line, {});
    }
    try std.testing.expect(heads.count() > 0 and heads.count() % 2 == 0);
}

/// The value of a label on a line of the Prometheus text.
fn label(line: []const u8, comptime name: []const u8) ?[]const u8 {
    const start = (std.mem.indexOf(u8, line, name ++ "=\"") orelse return null) + name.len + 2;
    return line[start..std.mem.indexOfScalarPos(u8, line, start, '"').?];
}

test "the Prometheus text alone tells which models are loaded and where" {
    const gpa = std.testing.allocator;
    const models = [_]metrics.Model{
        .{ .name = "nemo", .window = 8, .slots = &.{}, .report = quiet, .placement = .gpu, .device = 1, .device_bytes = 4096 },
        .{ .name = "glm", .window = 8, .slots = &.{}, .report = quiet },
        .{ .name = "big", .window = 8, .slots = &.{}, .report = quiet, .placement = .partial, .device = 0, .device_bytes = 7 },
        .{ .name = "idle", .window = 8, .slots = &.{}, .report = quiet, .placement = .unloaded },
    };
    const text = try metrics.prometheus(gpa, &models);
    defer gpa.free(text);

    // What a reader finds, without a look at `models`.
    const Found = struct { placement: ?[]const u8 = null, device: ?[]const u8 = null, bytes: []const u8 = "" };
    var found: std.StringArrayHashMapUnmanaged(Found) = .empty;
    defer found.deinit(gpa);
    var lines = std.mem.tokenizeScalar(u8, text, '\n');
    while (lines.next()) |line| {
        if (line[0] == '#') continue;
        const entry = try found.getOrPutValue(gpa, label(line, "model") orelse return error.NoModelLabel, .{});
        const value = line[std.mem.lastIndexOfScalar(u8, line, ' ').? + 1 ..];
        if (std.mem.startsWith(u8, line, "augur_model_loaded{") and std.mem.eql(u8, value, "1")) {
            try std.testing.expectEqual(null, entry.value_ptr.placement);
            entry.value_ptr.placement = label(line, "placement").?;
        } else if (std.mem.startsWith(u8, line, "augur_gpu_memory_bytes{")) {
            entry.value_ptr.device = label(line, "device").?;
            entry.value_ptr.bytes = value;
        }
    }

    try std.testing.expectEqual(models.len, found.count());
    try std.testing.expectEqualDeep(Found{ .placement = "gpu", .device = "1", .bytes = "4096" }, found.get("nemo").?);
    try std.testing.expectEqualDeep(Found{ .placement = "cpu" }, found.get("glm").?);
    try std.testing.expectEqualDeep(Found{ .placement = "partial", .device = "0", .bytes = "7" }, found.get("big").?);
    try std.testing.expectEqualDeep(Found{ .placement = "unloaded" }, found.get("idle").?);
}

test "one model and several have the same shape" {
    const gpa = std.testing.allocator;
    const models = [_]metrics.Model{
        .{ .name = "a", .window = 8, .slots = &.{}, .report = quiet },
        .{ .name = "b", .window = 16, .slots = &.{}, .report = quiet, .placement = .partial, .device = 0, .device_bytes = 7 },
    };
    const both = try metrics.body(gpa, &models);
    defer gpa.free(both);
    const Shape = struct { model: []const u8, window: u32, placement: []const u8, device: ?u32, device_bytes: u64 };
    const Body = struct { models: []const Shape };
    const list = try std.json.parseFromSlice(Body, gpa, both, .{ .ignore_unknown_fields = true });
    defer list.deinit();
    try std.testing.expectEqual(2, list.value.models.len);
    try std.testing.expectEqualStrings("b", list.value.models[1].model);
    try std.testing.expectEqualStrings("partial", list.value.models[1].placement);
    try std.testing.expectEqual(7, list.value.models[1].device_bytes);

    const single = try metrics.body(gpa, models[0..1]);
    defer gpa.free(single);
    const one = try std.json.parseFromSlice(Body, gpa, single, .{ .ignore_unknown_fields = true });
    defer one.deinit();
    try std.testing.expectEqual(1, one.value.models.len);
    try std.testing.expectEqual(8, one.value.models[0].window);
    try std.testing.expectEqual(null, one.value.models[0].device);
}
