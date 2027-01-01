const std = @import("std");
const Store = @import("Store.zig").Store;
const quant = @import("quant.zig");

const testing = std.testing;

const Entry = struct {
    name: []const u8,
    dtype: []const u8,
    dims: []const u64,
    bytes: []const u8,
};

fn safetensorsBytes(gpa: std.mem.Allocator, entries: []const Entry) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(gpa);
    var data: std.ArrayList(u8) = .empty;
    defer data.deinit(gpa);
    try header.append(gpa, '{');
    for (entries, 0..) |entry, i| {
        const start = data.items.len;
        try data.appendSlice(gpa, entry.bytes);
        if (i != 0) try header.append(gpa, ',');
        try header.print(gpa, "\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ entry.name, entry.dtype });
        for (entry.dims, 0..) |d, k| {
            if (k != 0) try header.append(gpa, ',');
            try header.print(gpa, "{d}", .{d});
        }
        try header.print(gpa, "],\"data_offsets\":[{d},{d}]}}", .{ start, data.items.len });
    }
    try header.append(gpa, '}');
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try out.appendSlice(gpa, &len);
    try out.appendSlice(gpa, header.items);
    try out.appendSlice(gpa, data.items);
    return out.toOwnedSlice(gpa);
}

fn writeFile(tmp: *const testing.TmpDir, name: []const u8, bytes: []const u8) !void {
    const file = try tmp.dir.createFile(testing.io, name, .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, bytes, 0);
}

fn writeShard(tmp: *const testing.TmpDir, name: []const u8, entries: []const Entry) !void {
    const bytes = try safetensorsBytes(testing.allocator, entries);
    defer testing.allocator.free(bytes);
    try writeFile(tmp, name, bytes);
}

fn path(tmp: *const testing.TmpDir, name: []const u8) ![]u8 {
    return testing.allocator.print(".zig-cache/tmp/{s}/{s}", .{ tmp.sub_path, name });
}

const pad_bytes: [12]u8 = @splat(0);

const base_entries = [_]Entry{
    .{ .name = "a.weight", .dtype = "BF16", .dims = &.{ 2, 2 }, .bytes = &.{ 1, 1, 1, 1, 1, 1, 1, 1 } },
    .{ .name = "a.qscale_weight", .dtype = "F32", .dims = &.{2}, .bytes = &.{ 2, 2, 2, 2, 2, 2, 2, 2 } },
    .{ .name = "b.weight", .dtype = "BF16", .dims = &.{2}, .bytes = &.{ 3, 3, 3, 3 } },
};

fn openBase(tmp: *const testing.TmpDir) !Store {
    try writeShard(tmp, "base.safetensors", &base_entries);
    const base_path = try path(tmp, "base.safetensors");
    defer testing.allocator.free(base_path);
    return Store.open(testing.allocator, testing.io, base_path, .{});
}

fn makeOverlay(tmp: *const testing.TmpDir, dir: []const u8, index: []const u8) !void {
    try tmp.dir.createDir(testing.io, dir, .default_dir);
    const index_name = try std.fmt.allocPrint(testing.allocator, "{s}/consolidated.safetensors.index.json", .{dir});
    defer testing.allocator.free(index_name);
    try writeFile(tmp, index_name, index);
}

fn writeIn(tmp: *const testing.TmpDir, dir: []const u8, name: []const u8, entries: []const Entry) !void {
    const full = try std.fmt.allocPrint(testing.allocator, "{s}/{s}", .{ dir, name });
    defer testing.allocator.free(full);
    try writeShard(tmp, full, entries);
}

test "overlay over two shards wins for listed names and base wins for the rest" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try openBase(&tmp);
    defer store.deinit();

    try makeOverlay(&tmp, "ov",
        \\{"metadata":{"total_size":1,"base":"x"},"weight_map":{
        \\"a.weight":"s-00001-of-00002.safetensors",
        \\"b.weight":"s-00002-of-00002.safetensors",
        \\"a.qscale_weight":"s-00002-of-00002.safetensors"}}
    );
    try writeIn(&tmp, "ov", "s-00001-of-00002.safetensors", &.{
        .{ .name = "a.weight", .dtype = "BF16", .dims = &.{ 2, 2 }, .bytes = &.{ 9, 9, 9, 9, 9, 9, 9, 9 } },
    });
    try writeIn(&tmp, "ov", "s-00002-of-00002.safetensors", &.{
        .{ .name = "pad", .dtype = "F32", .dims = &.{3}, .bytes = &pad_bytes },
        .{ .name = "a.qscale_weight", .dtype = "F32", .dims = &.{2}, .bytes = &.{ 7, 7, 7, 7, 7, 7, 7, 7 } },
        .{ .name = "b.weight", .dtype = "BF16", .dims = &.{2}, .bytes = &.{ 8, 8, 8, 8 } },
    });
    const dir = try path(&tmp, "ov");
    defer testing.allocator.free(dir);
    try store.addOverlay(testing.io, dir);

    try testing.expectEqual(@as(u8, 9), (try store.tensorByName("a.weight")).data[0]);
    try testing.expectEqual(@as(u8, 7), (try store.tensorByName("a.qscale_weight")).data[7]);
    try testing.expectEqual(@as(u8, 8), (try store.tensorByName("b.weight")).data[3]);
    try testing.expectError(error.TensorNotFound, store.tensorByName("pad"));
}

test "overlay leaves unlisted names on the base" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try openBase(&tmp);
    defer store.deinit();
    try makeOverlay(&tmp, "ov", "{\"weight_map\":{\"b.weight\":\"o.safetensors\"}}");
    try writeIn(&tmp, "ov", "o.safetensors", &.{
        .{ .name = "b.weight", .dtype = "BF16", .dims = &.{2}, .bytes = &.{ 5, 5, 5, 5 } },
        .{ .name = "a.weight", .dtype = "BF16", .dims = &.{ 2, 2 }, .bytes = &.{ 5, 5, 5, 5, 5, 5, 5, 5 } },
    });
    const dir = try path(&tmp, "ov");
    defer testing.allocator.free(dir);
    try store.addOverlay(testing.io, dir);
    try testing.expectEqual(@as(u8, 5), (try store.tensorByName("b.weight")).data[0]);
    try testing.expectEqual(@as(u8, 1), (try store.tensorByName("a.weight")).data[0]);
}

test "an empty overlay loads as the base" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try openBase(&tmp);
    defer store.deinit();
    try makeOverlay(&tmp, "ov", "{\"metadata\":{\"total_size\":0},\"weight_map\":{}}");
    const dir = try path(&tmp, "ov");
    defer testing.allocator.free(dir);
    try store.addOverlay(testing.io, dir);
    try testing.expectEqual(@as(usize, 3), store.tensorCount());
    try testing.expectEqual(@as(u8, 1), (try store.tensorByName("a.weight")).data[0]);
}

test "a later overlay wins over an earlier one" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try openBase(&tmp);
    defer store.deinit();
    for ([_][]const u8{ "one", "two" }, [_]u8{ 4, 6 }) |name, value| {
        try makeOverlay(&tmp, name, "{\"weight_map\":{\"b.weight\":\"o.safetensors\"}}");
        try writeIn(&tmp, name, "o.safetensors", &.{
            .{ .name = "b.weight", .dtype = "BF16", .dims = &.{2}, .bytes = &.{ value, value, value, value } },
        });
        const dir = try path(&tmp, name);
        defer testing.allocator.free(dir);
        try store.addOverlay(testing.io, dir);
    }
    try testing.expectEqual(@as(u8, 6), (try store.tensorByName("b.weight")).data[0]);
}

test "an overlay with another shape or dtype or an unknown name fails and names the tensor" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var store = try openBase(&tmp);
    defer store.deinit();

    const Case = struct { entry: Entry, err: anyerror };
    const cases = [_]Case{
        .{ .err = error.OverlayMismatch, .entry = .{ .name = "b.weight", .dtype = "BF16", .dims = &.{ 1, 2 }, .bytes = &.{ 5, 5, 5, 5 } } },
        .{ .err = error.OverlayMismatch, .entry = .{ .name = "b.weight", .dtype = "F16", .dims = &.{2}, .bytes = &.{ 5, 5, 5, 5 } } },
        .{ .err = error.OverlayUnknownTensor, .entry = .{ .name = "c.weight", .dtype = "BF16", .dims = &.{2}, .bytes = &.{ 5, 5, 5, 5 } } },
    };
    for (cases, 0..) |case, i| {
        const dir_name = try std.fmt.allocPrint(testing.allocator, "bad{d}", .{i});
        defer testing.allocator.free(dir_name);
        const index = try std.fmt.allocPrint(testing.allocator, "{{\"weight_map\":{{\"{s}\":\"o.safetensors\"}}}}", .{case.entry.name});
        defer testing.allocator.free(index);
        try makeOverlay(&tmp, dir_name, index);
        try writeIn(&tmp, dir_name, "o.safetensors", &.{case.entry});
        const dir = try path(&tmp, dir_name);
        defer testing.allocator.free(dir);
        try testing.expectError(case.err, store.addOverlay(testing.io, dir));
        try testing.expectEqualStrings(case.entry.name, store.fault());
    }
    try testing.expectEqual(@as(u8, 3), (try store.tensorByName("b.weight")).data[0]);
}
