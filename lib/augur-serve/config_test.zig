const std = @import("std");
const config = @import("config.zig");

const testing = std.testing;

const two =
    \\.{
    \\    .listen = "0.0.0.0:9000",
    \\    .threads = 120,
    \\    .default_model = "nemo",
    \\    .gpus = .{.{ .device = 0, .reserve_gib = 1.5 }},
    \\    .models = .{
    \\        .{
    \\            .name = "nemo",
    \\            .path = "/models/nemo",
    \\            .context = 8192,
    \\            .gpu = .{ .share = .{ .percent = 50 }, .limit = .soft, .too_small = .refuse },
    \\            .when_full = .{ .queue = .{ .max_wait_s = 5 } },
    \\            .options = .{ .expert_math = .integer, .dense_quant = .q8, .nemo_resident = true },
    \\        },
    \\        .{
    \\            .name = "glm",
    \\            .path = "/models/glm.gguf",
    \\            .gpu = .{ .share = .{ .gib = 10 } },
    \\            .when_full = .{ .roll_in = .{ .trigger = .{ .idle = .{ .after_s = 9 } } } },
    \\        },
    \\        .{ .name = "tiny", .path = "/models/tiny", .when_full = .reject },
    \\    },
    \\}
;

fn read(arena: std.mem.Allocator, source: [:0]const u8) !config.Config {
    var diagnostics: config.Diagnostics = undefined;
    return config.parse(testing.allocator, arena, source, &diagnostics);
}

test "a config with every kind of share and policy parses" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const got = try read(state.allocator(), two);

    try testing.expectEqualStrings("0.0.0.0:9000", got.listen);
    try testing.expectEqualStrings("nemo", got.defaultModel());
    try testing.expectEqual(3, got.models.len);
    try testing.expectEqual(50, got.models[0].gpu.?.share.percent);
    try testing.expectEqual(.soft, got.models[0].gpu.?.limit);
    try testing.expectEqual(5, got.models[0].when_full.queue.max_wait_s);
    try testing.expect(got.models[0].options.nemo_resident);
    try testing.expectEqual(10, got.models[1].gpu.?.share.gib);
    try testing.expectEqual(9, got.models[1].when_full.roll_in.trigger.idle.after_s);
    try testing.expectEqual(.reject, std.meta.activeTag(got.models[2].when_full));
    try testing.expect(got.models[2].gpu == null);
    try testing.expectEqual(null, try config.problem(state.allocator(), &got));
}

test "the smallest config takes the defaults" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const got = try read(state.allocator(), ".{ .models = .{.{ .name = \"a\", .path = \"b\" }} }");
    try testing.expectEqualStrings("a", got.defaultModel());
    try testing.expectEqualStrings("127.0.0.1:8080", got.listen);
    try testing.expectEqual(120, got.models[0].when_full.queue.max_wait_s);
    try testing.expectEqual(null, try config.problem(state.allocator(), &got));
}

test "a field that does not exist is an error that names it" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    var diagnostics: config.Diagnostics = undefined;
    const source = ".{ .models = .{.{ .name = \"a\", .path = \"b\", .slotz = 3 }} }";
    try testing.expectError(error.ParseZon, config.parse(testing.allocator, state.allocator(), source, &diagnostics));
    const text = try state.allocator().print("{f}", .{diagnostics.fmt("models.zon")});
    try testing.expect(std.mem.indexOf(u8, text, "slotz") != null);
    try testing.expect(std.mem.indexOf(u8, text, "models.zon:1:") != null);
}

test "settings that cannot work are described" {
    const cases = [_]struct { [:0]const u8, []const u8 }{
        .{ ".{ .models = .{} }", "no models" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .weight = 0 }} }", "a: weight must be above 0" },
        .{ ".{ .models = .{ .{ .name = \"a\", .path = \"b\" }, .{ .name = \"a\", .path = \"c\" } } }", "two models have the name a" },
        .{ ".{ .default_model = \"z\", .models = .{.{ .name = \"a\", .path = \"b\" }} }", "default_model z" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .gpu = .{ .device = 3 } }} }", "gpu 3 is not in the gpus list" },
        .{ ".{ .gpus = .{ .{}, .{} }, .models = .{.{ .name = \"a\", .path = \"b\" }} }", "gpu 0 is listed twice" },
        .{ ".{ .gpus = .{.{}}, .models = .{.{ .name = \"a\", .path = \"b\", .gpu = .{ .share = .{ .percent = 101 } } }} }", "percent" },
        .{ ".{ .gpus = .{.{}}, .models = .{.{ .name = \"a\", .path = \"b\", .gpu = .{ .share = .{ .gib = 0 } } }} }", "GiB" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .slots = 0 }} }", "slots" },
        .{ ".{ .models = .{.{ .name = \"a\", .path = \"b\", .options = .{ .nemo_resident = true } }} }", "needs a gpu" },
        .{ ".{ .listen = \"localhost\", .models = .{.{ .name = \"a\", .path = \"b\" }} }", "host and a port" },
    };
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    for (cases) |case| {
        const got = try read(state.allocator(), case[0]);
        const text = try config.problem(state.allocator(), &got) orelse return error.TestExpectedError;
        try testing.expect(std.mem.indexOf(u8, text, case[1]) != null);
    }
}
