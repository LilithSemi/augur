const std = @import("std");
const glm_model = @import("glm_model.zig");
const fixture = @import("loader_test.zig");
const Workers = @import("Workers.zig").Workers;

const testing = std.testing;
const gpa = testing.allocator;

/// One token per id of the miniature model. No byte needs an escape in the GPT-2 alphabet.
const tokens = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k" };

/// Writes the miniature model with a tokenizer and returns the path of the file.
pub fn write(tmp: *const testing.TmpDir, skip: ?[]const u8, with_tokenizer: bool) ![]u8 {
    var w = fixture.Writer{ .allocator = gpa, .skip = skip };
    defer w.deinit();
    try fixture.buildMiniModel(&w);
    if (with_tokenizer) {
        const types: [tokens.len]i32 = @splat(1);
        try w.metaStr("tokenizer.ggml.model", "gpt2");
        try w.metaStr("tokenizer.ggml.pre", "glm4");
        try w.metaStrArray("tokenizer.ggml.tokens", &tokens);
        try w.metaI32Array("tokenizer.ggml.token_type", &types);
        try w.metaStrArray("tokenizer.ggml.merges", &.{});
    }
    const bytes = try w.finish();
    defer gpa.free(bytes);
    try fixture.writeShard(tmp, "mini.gguf", bytes);
    return fixture.tmpPath(tmp, "mini.gguf");
}

const Seen = struct {
    stages: std.ArrayList(glm_model.Stage) = .empty,

    fn call(ctx: *anyopaque, _: *const glm_model.Report, stage: glm_model.Stage) void {
        const self: *Seen = @ptrCast(@alignCast(ctx));
        self.stages.append(gpa, stage) catch unreachable;
    }
};

test "a GLM file opens, makes a state and closes through the public API" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try write(&tmp, null, true);
    defer gpa.free(path);

    var workers = try Workers.init(gpa, testing.io, .{ .threads = 3 });
    defer workers.deinit() catch unreachable;
    var seen: Seen = .{};
    defer seen.stages.deinit(gpa);
    var report: glm_model.Report = .{};
    const model = glm_model.Model.open(gpa, testing.io, path, &workers, .{
        .compute = "cpu",
        .residency = .mapped,
        .watch = .{ .ctx = &seen, .call = Seen.call },
    }, &report) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => return err,
    };
    defer model.close();
    if (model.device.host == null) return error.SkipZigTest;

    try testing.expectEqualSlices(glm_model.Stage, &.{ .device, .files, .workers, .layers }, seen.stages.items);
    try testing.expectEqualStrings("native", report.backend);
    try testing.expectEqualStrings("glm5next", report.architecture);
    try testing.expectEqual(@as(usize, 3), report.threads);
    try testing.expectEqual(@as(usize, 1), report.shards);
    try testing.expectEqual(@as(usize, fixture.mini.main_layers), report.layers);
    try testing.expect(report.drafting_head and report.residency == .mapped);

    const text = model.text();
    const ids = try text.prompt(gpa, .{ .text = "bad", .mode = .raw });
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 3 }, ids);

    // Every size of the miniature model differs from the others, and a forward pass needs some
    // of them to match, so this stops at a state.
    const api = model.engine();
    const state = try api.create(gpa, 8);
    defer api.destroy(gpa, state);
    api.reset(state);
    try testing.expectEqual(@as(usize, fixture.mini.vocab), api.logits(state).len);
}

test "two GLM models share one set of workers" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try write(&tmp, null, true);
    defer gpa.free(path);

    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch unreachable;
    var report: glm_model.Report = .{};
    const options: glm_model.Options = .{ .compute = "cpu", .residency = .mapped };
    const first = glm_model.Model.open(gpa, testing.io, path, &workers, options, &report) catch return error.SkipZigTest;
    defer first.close();
    const second = try glm_model.Model.open(gpa, testing.io, path, &workers, options, &report);
    defer second.close();
    try testing.expectEqual(first.exec().pool.?, second.exec().pool.?);
    try testing.expect(first.exec().compute.? != second.exec().compute.?);
}

test "a GLM file that does not open leaves nothing behind" {
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch unreachable;
    var report: glm_model.Report = .{};
    const cases = [_]struct { skip: ?[]const u8 = null, tokenizer: bool = true, options: glm_model.Options = .{}, want: anyerror }{
        .{ .tokenizer = false, .want = error.MissingTokenizer },
        .{ .skip = "output.weight", .want = error.MissingTensor },
        .{ .options = .{ .nvfp4 = true }, .want = error.Nvfp4RequiresNvidia },
        .{ .options = .{ .bind_rows = true }, .want = error.PlacementFailed },
    };
    for (cases) |case| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try write(&tmp, case.skip, case.tokenizer);
        defer gpa.free(path);
        var options = case.options;
        options.compute = "cpu";
        options.residency = .mapped;
        if (glm_model.Model.open(gpa, testing.io, path, &workers, options, &report)) |model| {
            model.close();
            return error.TestUnexpectedResult;
        } else |err| {
            if (err == error.DeviceUnavailable or err == error.CompilationFailed) return error.SkipZigTest;
            try testing.expectEqual(case.want, @as(anyerror, err));
        }
        try testing.expectEqualStrings("", report.architecture);
    }
    try testing.expectError(error.FileNotFound, glm_model.Model.open(gpa, testing.io, "no-such.gguf", &workers, .{ .compute = "cpu" }, &report));
}
