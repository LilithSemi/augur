const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const fixture = @import("nemo_loader_test.zig");
const latent_moe = @import("latent_moe.zig");
const nemo_model = @import("nemo_model.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;
const Workers = @import("Workers.zig").Workers;

const testing = std.testing;
const gpa = testing.allocator;

/// Three single byte tokens under two control tokens.
pub fn writeTekken(tmp: *const testing.TmpDir) !void {
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try out.writer.writeAll("{\"config\":{\"pattern\":");
    try std.json.Stringify.value(@as([]const u8, tokenizer.Tekken.pattern), .{}, &out.writer);
    try out.writer.writeAll(
        \\,"default_num_special_tokens":2},
        \\"vocab":[{"rank":0,"token_bytes":"YQ=="},{"rank":1,"token_bytes":"Yg=="},{"rank":2,"token_bytes":"Yw=="}],
        \\"special_tokens":[{"rank":0,"token_str":"<a>"},{"rank":1,"token_str":"<b>"}]}
    );
    try writeText(tmp, "tekken.json", out.written());
}

fn writeText(tmp: *const testing.TmpDir, name: []const u8, text: []const u8) !void {
    const file = try tmp.dir.createFile(testing.io, name, .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, text, 0);
}

/// Writes a checkpoint directory of four shards, the last three with one unused tensor each,
/// and returns its path.
pub fn write(tmp: *const testing.TmpDir, without: ?[]const u8) ![]u8 {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var config = try NemoConfig.fromParams(gpa, fixture.tiny_params);
    defer config.deinit();
    const table = try fixture.expectedTable(arena, config);
    var kept: std.ArrayList(fixture.Entry) = .empty;
    for (table.items) |entry| {
        if (without == null or !std.mem.eql(u8, entry.name, without.?)) try kept.append(arena, entry);
    }
    try fixture.writeShard(tmp, "consolidated-00001-of-00004.safetensors", kept.items);
    for (2..5) |n| {
        const name = try arena.print("consolidated-0000{d}-of-00004.safetensors", .{n});
        try fixture.writeShard(tmp, name, &.{.{ .name = try arena.print("unused.{d}", .{n}), .dims = &.{4} }});
    }
    try writeText(tmp, "params.json", fixture.tiny_params);
    return gpa.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
}

/// The tiny checkpoint has no expert matrices, so every expert gives zeros.
const NoExperts = struct {
    fn get(ctx: *const anyopaque, _: usize) latent_moe.Experts {
        return .{ .ctx = ctx, .run = run };
    }
    fn run(_: *const anyopaque, _: usize, _: []const f32, y: []f32, _: []f32) latent_moe.Error!void {
        @memset(y, 0);
    }
};

const Seen = struct {
    steps: std.ArrayList(nemo_model.Step) = .empty,

    fn call(ctx: *anyopaque, _: *const nemo_model.Report, step: nemo_model.Step) void {
        const self: *Seen = @ptrCast(@alignCast(ctx));
        self.steps.append(gpa, step) catch unreachable;
    }
};

test "a Nemo directory opens, answers and closes through the public API" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try write(&tmp, null);
    try writeTekken(&tmp);
    defer gpa.free(path);
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 3 });
    defer workers.deinit() catch unreachable;
    var seen: Seen = .{};
    defer seen.steps.deinit(gpa);
    var report: nemo_model.Report = .{};
    const model = try nemo_model.Model.open(gpa, testing.io, path, &workers, .{
        .resident = true,
        .dense_quant = .q8,
        .watch = .{ .ctx = &seen, .call = Seen.call },
    }, &report);
    defer model.close();
    try testing.expectEqualSlices(nemo_model.Step, &.{ .config, .tokenizer, .files, .workers, .layers, .dense_quant, .resident }, seen.steps.items);
    try testing.expect(report.resident_bytes > 0 and report.overlays == 0 and report.threads == 3);
    const ids = try model.text().?.prompt(gpa, .{ .text = "cab", .mode = .raw });
    defer gpa.free(ids);
    try testing.expectEqualSlices(u32, &.{ 1, 4, 2, 3 }, ids);

    model.nemo.experts = .{ .ctx = model, .get = NoExperts.get };
    const api = model.engine();
    const state = try api.create(gpa, 8);
    defer api.destroy(gpa, state);
    api.reset(state);
    try api.prefill(state, ids);
    try api.step(state, 4);
    try testing.expectEqual(@as(usize, 6), api.logits(state).len);
}

test "a Nemo directory that does not open leaves nothing behind and names the step" {
    var workers = try Workers.init(gpa, testing.io, .{ .threads = 2 });
    defer workers.deinit() catch unreachable;
    var report: nemo_model.Report = .{};
    const plain: nemo_model.Options = .{ .tokenizer = false };
    const cases = [_]struct { without: ?[]const u8 = null, options: nemo_model.Options = plain, step: nemo_model.Step, want: anyerror }{
        .{ .options = .{}, .step = .tokenizer, .want = error.FileNotFound },
        .{ .options = .{ .tokenizer = false, .overlays = &.{"no-such-overlay"} }, .step = .overlay, .want = error.MissingShard },
        .{ .without = "output.weight", .step = .layers, .want = error.MissingTensor },
        // The head is the last thing that opens, so everything before it is released here.
        .{ .options = .{ .tokenizer = false, .expert_math = .integer, .dense_quant = .q8, .resident = true, .draft_depth = 1 }, .step = .head, .want = error.MissingTensor },
        .{ .options = .{ .tokenizer = false, .device = .{ .full = .{} } }, .step = .config, .want = error.UnsupportedDeviceOptions },
    };
    for (cases) |case| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const path = try write(&tmp, case.without);
        defer gpa.free(path);
        if (nemo_model.Model.open(gpa, testing.io, path, &workers, case.options, &report)) |model| {
            model.close();
            return error.TestUnexpectedResult;
        } else |err| try testing.expectEqual(case.want, @as(anyerror, err));
        try testing.expectEqual(case.step, report.step);
    }
    try testing.expectError(error.NotACheckpoint, nemo_model.Model.open(gpa, testing.io, ".zig-cache", &workers, plain, &report));
}
