const std = @import("std");
const quant = @import("quant.zig");
const Tensor = @import("Tensor.zig").Tensor;
const Value = @import("gguf/Value.zig").Value;
const ValueType = @import("gguf/Value.zig").ValueType;
const Reader = @import("gguf/Value.zig").Reader;

pub const Error = quant.Error;

pub const max_dims = 4;
pub const default_alignment = 32;

const TensorInfo = struct {
    name: []const u8,
    dims: []const u64,
    quant: quant.QuantType,
    data_offset: u64,
    data_size: u64,
};

const KVPair = struct {
    key: []const u8,
    value: Value,
};

pub const File = struct {
    allocator: std.mem.Allocator,
    version: u32,
    alignment: u32,
    data_offset: usize,

    bytes: []const u8,
    tensors: []const TensorInfo,
    tensor_name_index: std.StringHashMapUnmanaged(usize),
    kvs: []const KVPair,
    kv_index: std.StringHashMapUnmanaged(usize),
    dims_backing: []u64,

    pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) Error!File {
        if (bytes.len < 24) return error.NotAContainer;
        if (!std.mem.eql(u8, bytes[0..4], "GGUF")) return error.NotAContainer;

        const version = std.mem.readInt(u32, bytes[4..8], .little);
        if (version != 2 and version != 3) return error.UnsupportedVersion;

        const tensor_count_raw = std.mem.readInt(u64, bytes[8..16], .little);
        const kv_count_raw = std.mem.readInt(u64, bytes[16..24], .little);

        const tensor_count = std.math.cast(usize, tensor_count_raw) orelse return error.Malformed;
        const kv_count = std.math.cast(usize, kv_count_raw) orelse return error.Malformed;

        const min_record_size = 8;
        if (tensor_count > bytes.len / min_record_size) return error.Malformed;
        if (kv_count > bytes.len / min_record_size) return error.Malformed;

        var cursor: usize = 24;
        var reader = Reader{ .bytes = bytes, .cursor = 24 };

        var kvs = try allocator.alloc(KVPair, kv_count);
        errdefer allocator.free(kvs);

        for (0..kv_count) |i| {
            const key = reader.readString() catch return error.Malformed;
            if (reader.bytesLeft() < 4) return error.Malformed;
            const value_type_raw = std.mem.readInt(u32, bytes[reader.cursor..][0..4], .little);
            reader.cursor += 4;

            const value_type = ValueType.fromInt(value_type_raw) orelse return error.Malformed;
            const value = reader.readValue(value_type) catch return error.Malformed;

            kvs[i] = KVPair{ .key = key, .value = value };
        }
        cursor = reader.cursor;

        var alignment: u32 = default_alignment;
        {
            var kv_idx: usize = 0;
            while (kv_idx < kv_count) : (kv_idx += 1) {
                if (std.mem.eql(u8, kvs[kv_idx].key, "general.alignment")) {
                    if (kvs[kv_idx].value.asU64()) |align_val| {
                        alignment = std.math.cast(u32, align_val) orelse return error.Malformed;
                        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) {
                            return error.Malformed;
                        }
                    }
                    break;
                }
            }
        }

        var tensors = try allocator.alloc(TensorInfo, tensor_count);
        errdefer allocator.free(tensors);

        var dims_total: usize = 0;
        for (0..tensor_count) |i| {
            if (cursor + 8 > bytes.len) return error.Malformed;
            const name_len = std.mem.readInt(u64, bytes[cursor..][0..8], .little);
            cursor += 8;
            const name_len_usize = std.math.cast(usize, name_len) orelse return error.Malformed;

            if (cursor + name_len_usize > bytes.len) return error.Malformed;
            const name = bytes[cursor .. cursor + name_len_usize];
            cursor += name_len_usize;

            if (cursor + 4 > bytes.len) return error.Malformed;
            const n_dims_raw = std.mem.readInt(u32, bytes[cursor..][0..4], .little);
            cursor += 4;

            const n_dims = std.math.cast(usize, n_dims_raw) orelse return error.Malformed;
            if (n_dims > max_dims) return error.Malformed;

            if (cursor + n_dims * 8 > bytes.len) return error.Malformed;
            const dims_start_cursor = cursor;
            cursor += n_dims * 8;

            if (cursor + 4 > bytes.len) return error.Malformed;
            const quant_int = std.mem.readInt(u32, bytes[cursor..][0..4], .little);
            cursor += 4;

            const quant_type = quant.quantTypeFromInt(quant_int) orelse return error.UnsupportedQuant;

            if (cursor + 8 > bytes.len) return error.Malformed;
            const data_offset = std.mem.readInt(u64, bytes[cursor..][0..8], .little);
            cursor += 8;

            const elem_count = blk: {
                var prod: u64 = 1;
                for (0..n_dims) |d| {
                    const dim = std.mem.readInt(u64, bytes[dims_start_cursor + d * 8 ..][0..8], .little);
                    if (dim == 0) return error.Malformed;
                    prod = std.math.mul(u64, prod, dim) catch return error.Malformed;
                }
                break :blk prod;
            };

            const data_size = quant.rowBytes(quant_type, elem_count) catch return error.Malformed;

            const data_offset_usize = std.math.cast(usize, data_offset) orelse return error.Malformed;
            const data_size_usize = std.math.cast(usize, data_size) orelse return error.Malformed;
            if (std.math.add(usize, data_offset_usize, data_size_usize)) |needed| {
                if (needed > bytes.len) return error.Malformed;
            } else |_| {
                return error.Malformed;
            }

            tensors[i] = TensorInfo{
                .name = name,
                .dims = undefined,
                .quant = quant_type,
                .data_offset = data_offset,
                .data_size = data_size,
            };

            dims_total += n_dims;
        }

        const data_offset_raw = std.math.add(usize, cursor, alignment - 1) catch return error.Malformed;
        const data_offset_aligned = data_offset_raw - (data_offset_raw % alignment);

        // A metadata-only shard declares no tensors and simply ends after its key-value
        // section, with no padding written. Shard one of every split GGUF is this shape,
        // so requiring the aligned offset to be inside the file would reject it.
        const data_offset = if (tensor_count == 0)
            @min(data_offset_aligned, bytes.len)
        else if (data_offset_aligned > bytes.len)
            return error.Malformed
        else
            data_offset_aligned;

        // The loop above could not do this, because a tensor offset is relative to the data
        // section and the data section only becomes known once every info is read.
        for (tensors) |info| {
            const relative = std.math.cast(usize, info.data_offset) orelse return error.Malformed;
            const size = std.math.cast(usize, info.data_size) orelse return error.Malformed;
            const start = std.math.add(usize, data_offset, relative) catch return error.Malformed;
            const end = std.math.add(usize, start, size) catch return error.Malformed;
            if (end > bytes.len) return error.Malformed;
        }

        var dims_backing = try allocator.alloc(u64, dims_total);
        errdefer allocator.free(dims_backing);

        {
            var dims_idx: usize = 0;
            var tensor_cursor = reader.cursor;

            for (0..tensor_count) |i| {
                if (tensor_cursor + 8 > bytes.len) return error.Malformed;
                const name_len = std.mem.readInt(u64, bytes[tensor_cursor..][0..8], .little);
                tensor_cursor += 8;
                const name_len_usize = std.math.cast(usize, name_len) orelse return error.Malformed;
                tensor_cursor += name_len_usize;

                if (tensor_cursor + 4 > bytes.len) return error.Malformed;
                const n_dims = std.math.cast(usize, std.mem.readInt(u32, bytes[tensor_cursor..][0..4], .little)) orelse return error.Malformed;
                tensor_cursor += 4;

                for (0..n_dims) |d| {
                    const idx = n_dims - 1 - d;
                    const dim = std.mem.readInt(u64, bytes[tensor_cursor + d * 8 ..][0..8], .little);
                    dims_backing[dims_idx + idx] = dim;
                }
                dims_idx += n_dims;

                tensors[i].dims = dims_backing[dims_idx - n_dims .. dims_idx];

                tensor_cursor += n_dims * 8 + 4 + 8;
            }
        }

        var tensor_name_index = std.StringHashMapUnmanaged(usize){};
        errdefer tensor_name_index.deinit(allocator);

        for (tensors, 0..) |tensor, idx| {
            const gop = try tensor_name_index.getOrPut(allocator, tensor.name);
            if (gop.found_existing) {
                return error.Malformed;
            }
            gop.value_ptr.* = idx;
        }

        var kv_index = std.StringHashMapUnmanaged(usize){};
        errdefer kv_index.deinit(allocator);

        for (kvs, 0..) |kv, idx| {
            const gop = try kv_index.getOrPut(allocator, kv.key);
            if (gop.found_existing) {
                gop.value_ptr.* = idx;
            } else {
                gop.value_ptr.* = idx;
            }
        }

        return File{
            .allocator = allocator,
            .version = version,
            .alignment = alignment,
            .data_offset = data_offset,
            .bytes = bytes,
            .tensors = tensors,
            .tensor_name_index = tensor_name_index,
            .kvs = kvs,
            .kv_index = kv_index,
            .dims_backing = dims_backing,
        };
    }

    pub fn deinit(self: *File) void {
        self.tensor_name_index.deinit(self.allocator);
        self.kv_index.deinit(self.allocator);
        self.allocator.free(self.tensors);
        self.allocator.free(self.kvs);
        self.allocator.free(self.dims_backing);
    }

    pub fn tensorCount(self: File) usize {
        return self.tensors.len;
    }

    pub fn tensorAt(self: File, index: usize) Error!Tensor {
        if (index >= self.tensors.len) return error.Malformed;
        const info = self.tensors[index];
        const relative = std.math.cast(usize, info.data_offset) orelse return error.Malformed;
        const size = std.math.cast(usize, info.data_size) orelse return error.Malformed;
        // A tensor offset is measured from the start of the data section, not the file.
        const start = std.math.add(usize, self.data_offset, relative) catch return error.Malformed;
        const end = std.math.add(usize, start, size) catch return error.Malformed;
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
        if (self.kv_index.get(key)) |idx| {
            return self.kvs[idx].value;
        }
        return null;
    }

    pub fn metadataCount(self: File) usize {
        return self.kvs.len;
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

/// Builds valid GGUF files in memory for the tests, and can corrupt one field at a time.
/// It records where it wrote each tensor info field rather than recomputing the position,
/// because the record is variable length and a recomputed offset is easy to get wrong.
/// A string array value for `Builder.build`.
pub const StringArray = struct { items: []const []const u8 };
/// An i32 array value for `Builder.build`.
pub const I32Array = struct { items: []const i32 };

pub const Builder = struct {
    allocator: std.mem.Allocator,
    buf: std.ArrayList(u8),
    type_fields: std.ArrayList(usize),
    offset_fields: std.ArrayList(usize),
    dim_count_fields: std.ArrayList(usize),

    pub fn init(allocator: std.mem.Allocator) Builder {
        return .{
            .allocator = allocator,
            .buf = .empty,
            .type_fields = .empty,
            .offset_fields = .empty,
            .dim_count_fields = .empty,
        };
    }

    pub fn deinit(self: *Builder) void {
        self.buf.deinit(self.allocator);
        self.type_fields.deinit(self.allocator);
        self.offset_fields.deinit(self.allocator);
        self.dim_count_fields.deinit(self.allocator);
    }

    pub fn u32At(self: *Builder, offset: usize, value: u32) void {
        std.mem.writeInt(u32, self.buf.items[offset..][0..4], value, .little);
    }

    pub fn u64At(self: *Builder, offset: usize, value: u64) void {
        std.mem.writeInt(u64, self.buf.items[offset..][0..8], value, .little);
    }

    fn putU32(self: *Builder, value: u32) !void {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, value, .little);
        try self.buf.appendSlice(self.allocator, &bytes);
    }

    fn putU64(self: *Builder, value: u64) !void {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, value, .little);
        try self.buf.appendSlice(self.allocator, &bytes);
    }

    fn putString(self: *Builder, s: []const u8) !void {
        try self.putU64(s.len);
        try self.buf.appendSlice(self.allocator, s);
    }

    fn putValue(self: *Builder, v: Value) !void {
        switch (v) {
            .u8 => |x| try self.buf.append(self.allocator, x),
            .i8 => |x| try self.buf.append(self.allocator, @bitCast(x)),
            .u16 => |x| {
                var b: [2]u8 = undefined;
                std.mem.writeInt(u16, &b, x, .little);
                try self.buf.appendSlice(self.allocator, &b);
            },
            .i16 => |x| {
                var b: [2]u8 = undefined;
                std.mem.writeInt(i16, &b, x, .little);
                try self.buf.appendSlice(self.allocator, &b);
            },
            .u32 => |x| try self.putU32(x),
            .i32 => |x| try self.putU32(@bitCast(x)),
            .f32 => |x| try self.putU32(@bitCast(x)),
            .bool => |x| try self.buf.append(self.allocator, @intFromBool(x)),
            .string => |x| try self.putString(x),
            .u64 => |x| try self.putU64(x),
            .i64 => |x| try self.putU64(@bitCast(x)),
            .f64 => |x| try self.putU64(@bitCast(x)),
            .array => unreachable,
        }
    }

    /// `kvs` is a tuple of `.{ key, Value }` pairs, `tensors` a tuple of
    /// `.{ name, gguf_order_dims, QuantType }`. A `general.alignment` key is honoured
    /// so the built file agrees with what the parser will compute.
    pub fn build(self: *Builder, kvs: anytype, tensors: anytype) Error![]const u8 {
        const tensor_count = @typeInfo(@TypeOf(tensors)).@"struct".field_names.len;
        const kv_count = @typeInfo(@TypeOf(kvs)).@"struct".field_names.len;

        try self.buf.appendSlice(self.allocator, "GGUF");
        try self.putU32(3);
        try self.putU64(tensor_count);
        try self.putU64(kv_count);

        var alignment: usize = default_alignment;
        inline for (@typeInfo(@TypeOf(kvs)).@"struct".field_names) |field_name| {
            const kv = @field(kvs, field_name);
            try self.putString(kv[0]);

            // A value is either a scalar `Value` or one of the array shapes below. An array
            // cannot travel as a `Value` because `Value.Array` borrows already encoded bytes
            // and a builder has none yet.
            const Given = @TypeOf(kv[1]);
            if (Given == StringArray) {
                try self.putU32(@backingInt(ValueType.array));
                try self.putU32(@backingInt(ValueType.string));
                try self.putU64(kv[1].items.len);
                for (kv[1].items) |s| try self.putString(s);
            } else if (Given == I32Array) {
                try self.putU32(@backingInt(ValueType.array));
                try self.putU32(@backingInt(ValueType.i32));
                try self.putU64(kv[1].items.len);
                for (kv[1].items) |v| try self.putU32(@bitCast(v));
            } else {
                const value: Value = kv[1];
                try self.putU32(@backingInt(std.meta.activeTag(value)));
                try self.putValue(value);
                if (std.mem.eql(u8, kv[0], "general.alignment")) {
                    if (value.asU64()) |a| {
                        if (a >= 1 and a <= 4096) alignment = @intCast(a);
                    }
                }
            }
        }

        inline for (@typeInfo(@TypeOf(tensors)).@"struct".field_names) |field_name| {
            const t = @field(tensors, field_name);
            try self.putString(t[0]);
            try self.dim_count_fields.append(self.allocator, self.buf.items.len);
            try self.putU32(@intCast(t[1].len));
            for (t[1]) |dim| try self.putU64(dim);
            try self.type_fields.append(self.allocator, self.buf.items.len);
            try self.putU32(@backingInt(t[2]));
            try self.offset_fields.append(self.allocator, self.buf.items.len);
            try self.putU64(0);
        }

        // A non power of two alignment is a case the tests want to reach, so round up
        // without assuming one.
        const infos_end = self.buf.items.len;
        const data_start = (infos_end + alignment - 1) / alignment * alignment;
        try self.buf.appendNTimes(self.allocator, 0, data_start - infos_end);

        var index: usize = 0;
        inline for (@typeInfo(@TypeOf(tensors)).@"struct".field_names) |field_name| {
            const t = @field(tensors, field_name);
            var elems: u64 = 1;
            for (t[1]) |dim| elems = std.math.mul(u64, elems, dim) catch return error.Malformed;
            // A deliberately invalid element count still needs data written, so fall back
            // to a single block rather than refusing to build the file.
            const size = quant.rowBytes(t[2], elems) catch quant.layout(t[2]).block_bytes;
            self.u64At(self.offset_fields.items[index], self.buf.items.len - data_start);
            try self.buf.appendNTimes(self.allocator, 0xAA, @intCast(size));
            index += 1;
        }

        return self.buf.items;
    }

    pub fn patchTensorType(self: *Builder, index: usize, raw: u32) void {
        self.u32At(self.type_fields.items[index], raw);
    }

    pub fn patchTensorOffset(self: *Builder, index: usize, offset: u64) void {
        self.u64At(self.offset_fields.items[index], offset);
    }

    pub fn patchTensorDimCount(self: *Builder, index: usize, count: u32) void {
        self.u32At(self.dim_count_fields.items[index], count);
    }
};

test "a minimal file parses its header and one tensor" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{ 2, 3 }, quant.QuantType.f32 }});
    var f = try File.parse(std.testing.allocator, bytes);
    defer f.deinit();

    try std.testing.expectEqual(@as(u32, 3), f.version);
    try std.testing.expectEqual(@as(u32, 32), f.alignment);
    try std.testing.expectEqual(@as(usize, 1), f.tensorCount());

    const t = try f.tensorAt(0);
    try std.testing.expectEqualStrings("a", t.name);
    try std.testing.expectEqualSlices(u64, &[_]u64{ 3, 2 }, t.dims);
    try std.testing.expectEqual(@as(u64, 6), try t.elementCount());
    try std.testing.expectEqual(@as(usize, 24), t.data.len);
}

test "the magic is checked before anything else" {
    const f = File.parse(std.testing.allocator, "NOPE" ++ @as([20]u8, @splat(0)));
    try std.testing.expectError(error.NotAContainer, f);
    try std.testing.expectError(error.NotAContainer, File.parse(std.testing.allocator, "GG"));
}

test "version one is refused and an unknown version is refused" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    b.u32At(4, 1);
    try std.testing.expectError(error.UnsupportedVersion, File.parse(std.testing.allocator, bytes));
    b.u32At(4, 99);
    try std.testing.expectError(error.UnsupportedVersion, File.parse(std.testing.allocator, bytes));
}

test "a declared tensor count of maxInt allocates nothing" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    b.u64At(8, std.math.maxInt(u64));
    try std.testing.expectError(error.Malformed, File.parse(std.testing.failing_allocator, bytes));
}

test "a declared key count of maxInt allocates nothing" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    b.u64At(16, std.math.maxInt(u64));
    try std.testing.expectError(error.Malformed, File.parse(std.testing.failing_allocator, bytes));
}

test "general.alignment is honoured and must be a power of two" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(
        .{.{ "general.alignment", Value{ .u32 = 64 } }},
        .{.{ "a", [_]u64{4}, quant.QuantType.f32 }},
    );
    var f = try File.parse(std.testing.allocator, bytes);
    defer f.deinit();
    try std.testing.expectEqual(@as(u32, 64), f.alignment);
    try std.testing.expectEqual(@as(usize, 0), f.data_offset % 64);

    var b2 = Builder.init(std.testing.allocator);
    defer b2.deinit();
    const bad = try b2.build(
        .{.{ "general.alignment", Value{ .u32 = 48 } }},
        .{.{ "a", [_]u64{4}, quant.QuantType.f32 }},
    );
    try std.testing.expectError(error.Malformed, File.parse(std.testing.allocator, bad));
}

test "an unknown ggml type is reported as an unsupported quant" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    b.patchTensorType(0, 33);
    try std.testing.expectError(error.UnsupportedQuant, File.parse(std.testing.allocator, bytes));
}

test "a tensor whose data runs past the end of the file is malformed" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    b.patchTensorOffset(0, std.math.maxInt(u64) - 8);
    try std.testing.expectError(error.Malformed, File.parse(std.testing.allocator, bytes));
}

test "a dimension count above the ggml maximum is malformed" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    b.patchTensorDimCount(0, 5);
    try std.testing.expectError(error.Malformed, File.parse(std.testing.allocator, bytes));
}

test "an element count that is not whole blocks is malformed" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{33}, quant.QuantType.q8_0 }});
    try std.testing.expectError(error.Malformed, File.parse(std.testing.allocator, bytes));
}

test "lookup by name works and an unknown name is reported" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{
        .{ "first", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "second", [_]u64{64}, quant.QuantType.f32 },
    });
    var f = try File.parse(std.testing.allocator, bytes);
    defer f.deinit();
    try std.testing.expectEqualStrings("second", (try f.tensorByName("second")).name);
    try std.testing.expectError(error.TensorNotFound, f.tensorByName("third"));
    try std.testing.expectError(error.Malformed, f.tensorAt(2));
}

test "a duplicate tensor name is malformed" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{
        .{ "same", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "same", [_]u64{32}, quant.QuantType.q8_0 },
    });
    try std.testing.expectError(error.Malformed, File.parse(std.testing.allocator, bytes));
}

test "metadata is readable by key and absent keys give null" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(
        .{
            .{ "general.architecture", Value{ .string = "glm5next" } },
            .{ "glm5next.block_count", Value{ .u32 = 46 } },
        },
        .{.{ "a", [_]u64{4}, quant.QuantType.f32 }},
    );
    var f = try File.parse(std.testing.allocator, bytes);
    defer f.deinit();
    try std.testing.expectEqualStrings("glm5next", f.metadata("general.architecture").?.asString().?);
    try std.testing.expectEqual(@as(u64, 46), f.metadata("glm5next.block_count").?.asU64().?);
    try std.testing.expectEqual(@as(?Value, null), f.metadata("nope"));
    try std.testing.expectEqual(@as(usize, 2), f.metadataCount());
}

test "no truncation of a valid file causes a panic" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(
        .{.{ "k", Value{ .u32 = 1 } }},
        .{.{ "a", [_]u64{32}, quant.QuantType.q8_0 }},
    );
    for (0..bytes.len) |n| {
        if (File.parse(std.testing.allocator, bytes[0..n])) |*f| {
            var m = f.*;
            m.deinit();
        } else |_| {}
    }
}

test "second tensor data running past end is malformed" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{
        .{ "first", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "second", [_]u64{64}, quant.QuantType.f32 },
    });
    b.patchTensorOffset(1, std.math.maxInt(u64) - 8);
    try std.testing.expectError(error.Malformed, File.parse(std.testing.allocator, bytes));
}

test "rank 4 tensor dims are reversed correctly" {
    var b = Builder.init(std.testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{
        .{ "a", [_]u64{ 2, 3, 4, 5 }, quant.QuantType.f32 },
    });
    var f = try File.parse(std.testing.allocator, bytes);
    defer f.deinit();

    const t = try f.tensorAt(0);
    try std.testing.expectEqualSlices(u64, &[_]u64{ 5, 4, 3, 2 }, t.dims);
    try std.testing.expectEqual(@as(u64, 120), try t.elementCount());
}
