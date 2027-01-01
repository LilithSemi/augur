const std = @import("std");
const quant = @import("quant.zig");
const Tensor = @import("Tensor.zig").Tensor;
const Value = @import("gguf/Value.zig").Value;

pub const Error = quant.Error;

const TensorInfo = struct {
    name: []const u8,
    dims: []const u64,
    quant: quant.QuantType,
    data_offset: usize,
    data_size: usize,
};

pub const File = struct {
    allocator: std.mem.Allocator,
    data_offset: usize,

    bytes: []const u8,
    tensors: []const TensorInfo,
    tensor_name_index: std.StringHashMapUnmanaged(usize),
    metadata_map: std.StringHashMapUnmanaged([]const u8),
    dims_backing: []u64,

    pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) Error!File {
        if (bytes.len < 8) return error.NotAContainer;

        const header_len = std.mem.readInt(u64, bytes[0..8], .little);
        const header_len_usize = std.math.cast(usize, header_len) orelse return error.NotAContainer;

        if (header_len == 0) return error.NotAContainer;
        if (std.math.add(usize, 8, header_len_usize)) |needed| {
            if (needed > bytes.len) return error.NotAContainer;
        } else |_| {
            return error.NotAContainer;
        }

        const data_offset = 8 + header_len_usize;
        const header_bytes = bytes[8 .. 8 + header_len_usize];

        var scanner = std.json.Scanner.initCompleteInput(allocator, header_bytes);
        defer scanner.deinit();

        var token = scanner.next() catch return error.Malformed;
        if (token != .object_begin) return error.Malformed;

        var tensor_count: usize = 0;
        var metadata_count: usize = 0;
        var dims_total: usize = 0;

        var tensor_infos: std.ArrayList(TensorInfo) = .empty;
        errdefer {
            for (tensor_infos.items) |info| {
                allocator.free(info.dims);
            }
            tensor_infos.deinit(allocator);
        }

        var metadata_entries: std.ArrayList(@Tuple(&.{ []const u8, []const u8 })) = .empty;
        defer metadata_entries.deinit(allocator);

        while (true) {
            token = scanner.next() catch return error.Malformed;

            if (token == .object_end) break;

            if (token != .string) return error.Malformed;
            const key = token.string;

            token = scanner.next() catch return error.Malformed;
            if (token != .object_begin) return error.Malformed;

            if (std.mem.eql(u8, key, "__metadata__")) {
                while (true) {
                    token = scanner.next() catch return error.Malformed;
                    if (token == .object_end) break;

                    if (token != .string) return error.Malformed;
                    const meta_key = token.string;

                    token = scanner.next() catch return error.Malformed;
                    if (token != .string) return error.Malformed;
                    const meta_value = token.string;

                    try metadata_entries.append(allocator, .{ meta_key, meta_value });
                    metadata_count += 1;
                }
            } else {
                var dtype_str: ?[]const u8 = null;
                var shape: std.ArrayList(u64) = .empty;
                defer shape.deinit(allocator);
                var data_begin: ?u64 = null;
                var data_end: ?u64 = null;

                while (true) {
                    token = scanner.next() catch return error.Malformed;
                    if (token == .object_end) break;

                    if (token != .string) return error.Malformed;
                    const field_key = token.string;

                    if (std.mem.eql(u8, field_key, "dtype")) {
                        token = scanner.next() catch return error.Malformed;
                        if (token != .string) return error.Malformed;
                        dtype_str = token.string;
                    } else if (std.mem.eql(u8, field_key, "shape")) {
                        token = scanner.next() catch return error.Malformed;
                        if (token != .array_begin) return error.Malformed;

                        while (true) {
                            token = scanner.next() catch return error.Malformed;
                            if (token == .array_end) break;

                            if (token != .number) return error.Malformed;
                            const dim_str = token.number;
                            const dim = std.fmt.parseInt(u64, dim_str, 10) catch return error.Malformed;
                            try shape.append(allocator, dim);
                        }
                    } else if (std.mem.eql(u8, field_key, "data_offsets")) {
                        token = scanner.next() catch return error.Malformed;
                        if (token != .array_begin) return error.Malformed;

                        token = scanner.next() catch return error.Malformed;
                        if (token != .number) return error.Malformed;
                        data_begin = std.fmt.parseInt(u64, token.number, 10) catch return error.Malformed;

                        token = scanner.next() catch return error.Malformed;
                        if (token != .number) return error.Malformed;
                        data_end = std.fmt.parseInt(u64, token.number, 10) catch return error.Malformed;

                        token = scanner.next() catch return error.Malformed;
                        if (token != .array_end) return error.Malformed;
                    } else {
                        token = scanner.next() catch return error.Malformed;
                        while (token != .object_end) {
                            if (token == .array_begin or token == .object_begin) {
                                var depth: usize = 1;
                                while (depth > 0) {
                                    token = scanner.next() catch return error.Malformed;
                                    if (token == .array_begin or token == .object_begin) depth += 1;
                                    if (token == .array_end or token == .object_end) depth -= 1;
                                }
                            }
                            token = scanner.next() catch return error.Malformed;
                        }
                        break;
                    }
                }

                const dtype = dtype_str orelse return error.Malformed;
                const begin = data_begin orelse return error.Malformed;
                const end = data_end orelse return error.Malformed;

                const quant_type = stringToQuantType(dtype) orelse return error.UnsupportedQuant;

                if (begin > end) return error.Malformed;

                const begin_usize = std.math.cast(usize, begin) orelse return error.Malformed;
                const end_usize = std.math.cast(usize, end) orelse return error.Malformed;

                if (end_usize > bytes.len - data_offset) return error.Malformed;

                var elem_count: u64 = 1;
                for (shape.items) |dim| {
                    if (dim == 0) return error.Malformed;
                    elem_count = std.math.mul(u64, elem_count, dim) catch return error.Malformed;
                }

                const elem_count_usize = std.math.cast(usize, elem_count) orelse return error.Malformed;
                const layout = quant.layout(quant_type);
                const data_size = std.math.mul(usize, elem_count_usize, layout.block_bytes) catch return error.Malformed;

                const expected_size = std.math.sub(usize, end_usize, begin_usize) catch return error.Malformed;
                if (expected_size != data_size) return error.Malformed;

                const shape_copy = try allocator.dupe(u64, shape.items);
                errdefer allocator.free(shape_copy);
                dims_total += shape_copy.len;

                try tensor_infos.append(allocator, .{
                    .name = key,
                    .dims = shape_copy,
                    .quant = quant_type,
                    .data_offset = begin_usize,
                    .data_size = data_size,
                });
                tensor_count += 1;
            }
        }

        var tensor_name_index = std.StringHashMapUnmanaged(usize){};
        errdefer tensor_name_index.deinit(allocator);

        for (tensor_infos.items, 0..) |info, idx| {
            const gop = try tensor_name_index.getOrPut(allocator, info.name);
            if (gop.found_existing) {
                return error.Malformed;
            }
            gop.value_ptr.* = idx;
        }

        var metadata_map = std.StringHashMapUnmanaged([]const u8){};
        errdefer metadata_map.deinit(allocator);

        for (metadata_entries.items) |entry| {
            try metadata_map.put(allocator, entry[0], entry[1]);
        }

        const tensors_array = try allocator.dupe(TensorInfo, tensor_infos.items);
        tensor_infos.deinit(allocator);

        return File{
            .allocator = allocator,
            .data_offset = data_offset,
            .bytes = bytes,
            .tensors = tensors_array,
            .tensor_name_index = tensor_name_index,
            .metadata_map = metadata_map,
            .dims_backing = &[_]u64{},
        };
    }

    pub fn deinit(self: *File) void {
        self.tensor_name_index.deinit(self.allocator);
        self.metadata_map.deinit(self.allocator);

        for (self.tensors) |info| {
            self.allocator.free(info.dims);
        }
        self.allocator.free(self.tensors);
    }

    pub fn tensorCount(self: File) usize {
        return self.tensors.len;
    }

    pub fn tensorAt(self: File, index: usize) Error!Tensor {
        if (index >= self.tensors.len) return error.Malformed;
        const info = self.tensors[index];

        const start = std.math.add(usize, self.data_offset, info.data_offset) catch return error.Malformed;
        const end = std.math.add(usize, start, info.data_size) catch return error.Malformed;
        if (end > self.bytes.len) return error.Malformed;

        return Tensor{
            .name = info.name,
            .dims = info.dims,
            .quant = info.quant,
            .data = self.bytes[start..end],
        };
    }

    pub fn tensorByName(self: File, name: []const u8) Error!Tensor {
        if (self.tensor_name_index.get(name)) |idx| {
            return self.tensorAt(idx);
        }
        return error.TensorNotFound;
    }

    pub fn metadata(self: File, key: []const u8) ?Value {
        if (self.metadata_map.get(key)) |value| {
            return Value{ .string = value };
        }
        return null;
    }

    pub fn metadataCount(self: File) usize {
        return self.metadata_map.count();
    }

    pub fn container(self: *File) @import("container.zig").Container {
        const Container = @import("container.zig").Container;

        const vtable = struct {
            const Self = File;

            fn tensorCount(ptr: *anyopaque) usize {
                const f: *Self = @ptrCast(@alignCast(ptr));
                return f.*.tensorCount();
            }

            fn tensorAt(ptr: *anyopaque, index: usize) Error!Tensor {
                const f: *Self = @ptrCast(@alignCast(ptr));
                return f.*.tensorAt(index);
            }

            fn tensorByName(ptr: *anyopaque, name: []const u8) Error!Tensor {
                const f: *Self = @ptrCast(@alignCast(ptr));
                return f.*.tensorByName(name);
            }

            fn metadata(ptr: *anyopaque, key: []const u8) ?Value {
                const f: *Self = @ptrCast(@alignCast(ptr));
                return f.*.metadata(key);
            }

            fn advise(ptr: *anyopaque, _: Tensor, _: @import("container.zig").Advice) Error!void {
                _ = ptr;
                return;
            }

            fn deinit(_: *anyopaque) void {}
        };

        return .{
            .ptr = self,
            .vtable = &Container.VTable{
                .tensorCount = vtable.tensorCount,
                .tensorAt = vtable.tensorAt,
                .tensorByName = vtable.tensorByName,
                .metadata = vtable.metadata,
                .advise = vtable.advise,
                .deinit = vtable.deinit,
            },
        };
    }
};

fn stringToQuantType(dtype: []const u8) ?quant.QuantType {
    if (std.mem.eql(u8, dtype, "F64")) return .f64;
    if (std.mem.eql(u8, dtype, "F32")) return .f32;
    if (std.mem.eql(u8, dtype, "F16")) return .f16;
    if (std.mem.eql(u8, dtype, "BF16")) return .bf16;
    if (std.mem.eql(u8, dtype, "I64")) return .i64;
    if (std.mem.eql(u8, dtype, "I32")) return .i32;
    if (std.mem.eql(u8, dtype, "I16")) return .i16;
    if (std.mem.eql(u8, dtype, "I8")) return .i8;
    if (std.mem.eql(u8, dtype, "U8")) return .i8;
    if (std.mem.eql(u8, dtype, "F8_E4M3")) return .f8_e4m3;
    if (std.mem.eql(u8, dtype, "F8_E5M2")) return .f8_e5m2;
    if (std.mem.eql(u8, dtype, "F8_E8M0")) return .f8_e8m0;
    if (std.mem.eql(u8, dtype, "BOOL")) return .i8;
    return null;
}

const Builder = struct {
    allocator: std.mem.Allocator,
    entries: std.StringArrayHashMapUnmanaged(struct {
        dtype: []const u8,
        dims: []const u64,
    }),
    metadata: std.StringArrayHashMapUnmanaged([]const u8),
    dims_backings: std.ArrayList([]u64),

    fn init(allocator: std.mem.Allocator) Builder {
        return .{
            .allocator = allocator,
            .entries = .{},
            .metadata = .{},
            .dims_backings = .empty,
        };
    }

    fn deinit(self: *Builder) void {
        for (self.dims_backings.items) |dims| {
            self.allocator.free(dims);
        }
        self.dims_backings.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
    }

    fn addTensor(self: *Builder, name: []const u8, dtype: []const u8, dims: []const u64) !void {
        const dims_copy = try self.allocator.dupe(u64, dims);
        errdefer self.allocator.free(dims_copy);
        try self.dims_backings.append(self.allocator, dims_copy);
        try self.entries.put(self.allocator, name, .{
            .dtype = dtype,
            .dims = dims_copy,
        });
    }

    fn addMetadata(self: *Builder, key: []const u8, value: []const u8) !void {
        try self.metadata.put(self.allocator, key, value);
    }

    fn build(self: *Builder) ![]u8 {
        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.allocator);

        try json_buf.appendSlice(self.allocator, "{");

        if (self.metadata.count() > 0) {
            try json_buf.appendSlice(self.allocator, "\"__metadata__\":{");
            var first = true;
            for (self.metadata.keys(), self.metadata.values()) |key, value| {
                if (!first) try json_buf.appendSlice(self.allocator, ",");
                first = false;
                try json_buf.appendSlice(self.allocator, "\"");
                try json_buf.appendSlice(self.allocator, key);
                try json_buf.appendSlice(self.allocator, "\":\"");
                try json_buf.appendSlice(self.allocator, value);
                try json_buf.appendSlice(self.allocator, "\"");
            }
            try json_buf.appendSlice(self.allocator, "},");
        }

        var data_offset: u64 = 0;
        var first = true;

        for (self.entries.keys(), self.entries.values()) |name, entry| {
            if (!first) try json_buf.appendSlice(self.allocator, ",");
            first = false;

            var elem_count: u64 = 1;
            for (entry.dims) |dim| {
                elem_count = std.math.mul(u64, elem_count, dim) catch return error.Malformed;
            }

            const layout = quant.layout(stringToQuantType(entry.dtype) orelse return error.UnsupportedQuant);
            const data_size = std.math.mul(u64, elem_count, layout.block_bytes) catch return error.Malformed;
            const data_end = data_offset + data_size;

            try json_buf.appendSlice(self.allocator, "\"");
            try json_buf.appendSlice(self.allocator, name);
            try json_buf.appendSlice(self.allocator, "\":{\"dtype\":\"");
            try json_buf.appendSlice(self.allocator, entry.dtype);
            try json_buf.appendSlice(self.allocator, "\",\"shape\":[");

            for (entry.dims, 0..) |dim, i| {
                if (i > 0) try json_buf.appendSlice(self.allocator, ",");
                var buf: [32]u8 = undefined;
                const printed = std.fmt.bufPrint(&buf, "{}", .{dim}) catch return error.Malformed;
                try json_buf.appendSlice(self.allocator, printed);
            }

            var begin_buf: [32]u8 = undefined;
            var end_buf: [32]u8 = undefined;
            const begin_str = std.fmt.bufPrint(&begin_buf, "{}", .{data_offset}) catch return error.Malformed;
            const end_str = std.fmt.bufPrint(&end_buf, "{}", .{data_end}) catch return error.Malformed;

            try json_buf.appendSlice(self.allocator, "],\"data_offsets\":[");
            try json_buf.appendSlice(self.allocator, begin_str);
            try json_buf.appendSlice(self.allocator, ",");
            try json_buf.appendSlice(self.allocator, end_str);
            try json_buf.appendSlice(self.allocator, "]}");

            data_offset = data_end;
        }

        try json_buf.appendSlice(self.allocator, "}");

        const header_size = 8 + json_buf.items.len;
        const total_size = std.math.add(usize, header_size, @as(usize, @intCast(data_offset))) catch return error.Malformed;
        const result = try self.allocator.alloc(u8, total_size);

        var header_len: [8]u8 = undefined;
        std.mem.writeInt(u64, &header_len, @as(u64, json_buf.items.len), .little);
        @memcpy(result[0..8], &header_len);
        @memcpy(result[8 .. 8 + json_buf.items.len], json_buf.items);

        for (result[header_size..]) |*byte| {
            byte.* = 0xAA;
        }

        return result;
    }
};

test "a single tensor file parses with correct data offset" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("weight", "F32", &[_]u64{ 2, 3 });

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    const header_len = std.mem.readInt(u64, bytes[0..8], .little);
    const expected_offset = 8 + header_len;
    try std.testing.expectEqual(expected_offset, file.data_offset);
    try std.testing.expectEqual(@as(usize, 1), file.tensorCount());
}

test "shape is not reversed" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("w", "F32", &[_]u64{ 2, 3 });
    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    const t = try file.tensorAt(0);
    try std.testing.expectEqual(@as(usize, 2), t.dims[0]);
    try std.testing.expectEqual(@as(usize, 3), t.dims[1]);
}

test "tensor data bytes are correct" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("a", "F32", &[_]u64{2});
    try builder.addTensor("b", "F32", &[_]u64{3});

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    const ta = try file.tensorAt(0);
    const tb = try file.tensorAt(1);

    try std.testing.expectEqual(@as(u8, 0xAA), ta.data[0]);
    try std.testing.expectEqual(@as(u8, 0xAA), tb.data[0]);
}

test "all dtypes map correctly" {
    const test_cases = [_]struct { []const u8, quant.QuantType, u16 }{
        .{ "F64", .f64, 8 },
        .{ "F32", .f32, 4 },
        .{ "F16", .f16, 2 },
        .{ "BF16", .bf16, 2 },
        .{ "I64", .i64, 8 },
        .{ "I32", .i32, 4 },
        .{ "I16", .i16, 2 },
        .{ "I8", .i8, 1 },
        .{ "U8", .i8, 1 },
        .{ "F8_E4M3", .f8_e4m3, 1 },
        .{ "F8_E5M2", .f8_e5m2, 1 },
        .{ "F8_E8M0", .f8_e8m0, 1 },
        .{ "BOOL", .i8, 1 },
    };

    for (test_cases) |tc| {
        const qt = stringToQuantType(tc[0]) orelse return error.UnsupportedQuant;
        try std.testing.expectEqual(tc[1], qt);
        const layout = quant.layout(qt);
        try std.testing.expectEqual(tc[2], layout.block_bytes);
    }
}

test "unknown dtype gives UnsupportedQuant" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(std.testing.allocator);

    try json_buf.appendSlice(std.testing.allocator, "{\"w\":{\"dtype\":\"NOTREAL\",\"shape\":[1],\"data_offsets\":[0,1]}}");

    var result: std.ArrayList(u8) = .empty;
    defer result.deinit(std.testing.allocator);

    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json_buf.items.len, .little);
    try result.appendSlice(std.testing.allocator, &len);
    try result.appendSlice(std.testing.allocator, json_buf.items);
    try result.append(std.testing.allocator, 0xAA);

    const err = File.parse(std.testing.allocator, result.items);
    try std.testing.expectError(error.UnsupportedQuant, err);
}

test "metadata is not counted as tensor" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addMetadata("key1", "value1");
    try builder.addTensor("w", "F32", &[_]u64{1});

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    try std.testing.expectEqual(@as(usize, 1), file.tensorCount());
    try std.testing.expectEqual(@as(usize, 1), file.metadataCount());
    try std.testing.expectEqualStrings("value1", file.metadata("key1").?.asString().?);
}

test "data_offsets span must match shape times width" {
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(std.testing.allocator);

    try json_buf.appendSlice(std.testing.allocator, "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}");

    var result: std.ArrayList(u8) = .empty;
    defer result.deinit(std.testing.allocator);

    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json_buf.items.len, .little);
    try result.appendSlice(std.testing.allocator, &len);
    try result.appendSlice(std.testing.allocator, json_buf.items);
    try result.append(std.testing.allocator, 0xAA);

    const err = File.parse(std.testing.allocator, result.items);
    try std.testing.expectError(error.Malformed, err);
}

test "data_offsets with begin > end is malformed" {
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(std.testing.allocator);

    try json_buf.appendSlice(std.testing.allocator, "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[8,4]}}");

    var result: std.ArrayList(u8) = .empty;
    defer result.deinit(std.testing.allocator);

    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json_buf.items.len, .little);
    try result.appendSlice(std.testing.allocator, &len);
    try result.appendSlice(std.testing.allocator, json_buf.items);

    for (0..10) |_| try result.append(std.testing.allocator, 0xAA);

    const err = File.parse(std.testing.allocator, result.items);
    try std.testing.expectError(error.Malformed, err);
}

test "data_offsets end past data section is malformed" {
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(std.testing.allocator);

    try json_buf.appendSlice(std.testing.allocator, "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,1000]}}");

    var result: std.ArrayList(u8) = .empty;
    defer result.deinit(std.testing.allocator);

    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json_buf.items.len, .little);
    try result.appendSlice(std.testing.allocator, &len);
    try result.appendSlice(std.testing.allocator, json_buf.items);

    for (0..10) |_| try result.append(std.testing.allocator, 0xAA);

    const err = File.parse(std.testing.allocator, result.items);
    try std.testing.expectError(error.Malformed, err);
}

test "header length past end of file is not a container" {
    var buf: [20]u8 = undefined;
    std.mem.writeInt(u64, buf[0..8], 1000, .little);

    const err = File.parse(std.testing.allocator, &buf);
    try std.testing.expectError(error.NotAContainer, err);
}

test "duplicate tensor name is malformed" {
    var json_buf: std.ArrayList(u8) = .empty;
    defer json_buf.deinit(std.testing.allocator);

    try json_buf.appendSlice(std.testing.allocator, "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}");

    var result: std.ArrayList(u8) = .empty;
    defer result.deinit(std.testing.allocator);

    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, json_buf.items.len, .little);
    try result.appendSlice(std.testing.allocator, &len);
    try result.appendSlice(std.testing.allocator, json_buf.items);

    for (0..20) |_| try result.append(std.testing.allocator, 0xAA);

    const err = File.parse(std.testing.allocator, result.items);
    try std.testing.expectError(error.Malformed, err);
}

test "tensorByName finds tensor" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("weight", "F32", &[_]u64{2});

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    const t = try file.tensorByName("weight");
    try std.testing.expectEqualStrings("weight", t.name);

    const err = file.tensorByName("nonexistent");
    try std.testing.expectError(error.TensorNotFound, err);
}

test "tensorAt past end is malformed" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("w", "F32", &[_]u64{1});

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    const err = file.tensorAt(10);
    try std.testing.expectError(error.Malformed, err);
}

test "rank 4 shape reads back correctly" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("w", "F32", &[_]u64{ 2, 3, 4, 5 });

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    const t = try file.tensorAt(0);
    try std.testing.expectEqual(@as(usize, 4), t.rank());
    try std.testing.expectEqual(@as(u64, 120), try t.elementCount());
}

test "container returns same tensor" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();

    try builder.addTensor("w", "F32", &[_]u64{2});
    try builder.addMetadata("key", "value");

    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var file = try File.parse(std.testing.allocator, bytes);
    defer file.deinit();

    var c = file.container();

    try std.testing.expectEqual(@as(usize, 1), c.tensorCount());
    const t1 = try file.tensorAt(0);
    const t2 = try c.tensorAt(0);
    try std.testing.expectEqualStrings(t1.name, t2.name);
    try std.testing.expectEqualSlices(u64, t1.dims, t2.dims);

    try std.testing.expectEqualStrings("value", c.metadata("key").?.asString().?);
}

test "no truncation of a valid file causes a panic" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();
    try builder.addTensor("a", "F32", &[_]u64{4});
    try builder.addTensor("b", "I8", &[_]u64{8});
    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    var parsed: usize = 0;
    for (0..bytes.len + 1) |len| {
        const prefix = bytes[0..@min(len, bytes.len)];
        if (File.parse(std.testing.allocator, prefix)) |file| {
            var owned = file;
            owned.deinit();
            parsed += 1;
        } else |_| {}
    }

    // Only the full length holds every tensor's data, so only it may parse.
    try std.testing.expectEqual(@as(usize, 1), parsed);
}

test "no single byte change anywhere in a small file causes a panic" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();
    try builder.addTensor("a", "F32", &[_]u64{2});
    try builder.addTensor("b", "I8", &[_]u64{4});
    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    // A real allocator, so a flipped byte is carried through the WHOLE parse. The failing
    // allocator would stop every attempt at its first allocation and prove almost nothing.
    var parsed: usize = 0;
    for (0..bytes.len) |offset| {
        const original = bytes[offset];
        bytes[offset] ^= 0xFF;

        if (File.parse(std.testing.allocator, bytes)) |file| {
            var owned = file;
            for (0..owned.tensorCount()) |i| {
                const t = owned.tensorAt(i) catch continue;
                std.mem.doNotOptimizeAway(t.data.len);
            }
            owned.deinit();
            parsed += 1;
        } else |_| {}

        bytes[offset] = original;
    }

    // Flipping a byte of tensor payload leaves a perfectly valid file, so the sweep must
    // reach real parses. A zero here would mean the sweep proved nothing.
    try std.testing.expect(parsed > 0);
}

test "a header length of maxInt is refused before any allocation" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();
    try builder.addTensor("a", "F32", &[_]u64{4});
    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    std.mem.writeInt(u64, bytes[0..8], std.math.maxInt(u64), .little);
    try std.testing.expectError(
        error.NotAContainer,
        File.parse(std.testing.failing_allocator, bytes),
    );
}

test "a header length of zero is refused" {
    var builder = Builder.init(std.testing.allocator);
    defer builder.deinit();
    try builder.addTensor("a", "F32", &[_]u64{4});
    const bytes = try builder.build();
    defer std.testing.allocator.free(bytes);

    std.mem.writeInt(u64, bytes[0..8], 0, .little);
    try std.testing.expectError(error.NotAContainer, File.parse(std.testing.allocator, bytes));
}
