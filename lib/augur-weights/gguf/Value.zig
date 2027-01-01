const std = @import("std");
const quant = @import("../quant.zig");
const Error = quant.Error;

pub const ValueType = enum(u32) {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,

    pub fn fromInt(raw: u32) ?ValueType {
        return switch (raw) {
            0 => .u8,
            1 => .i8,
            2 => .u16,
            3 => .i16,
            4 => .u32,
            5 => .i32,
            6 => .f32,
            7 => .bool,
            8 => .string,
            9 => .array,
            10 => .u64,
            11 => .i64,
            12 => .f64,
            else => null,
        };
    }

    pub fn scalarWidth(self: ValueType) ?usize {
        return switch (self) {
            .u8 => 1,
            .i8 => 1,
            .u16 => 2,
            .i16 => 2,
            .u32 => 4,
            .i32 => 4,
            .f32 => 4,
            .bool => 1,
            .u64 => 8,
            .i64 => 8,
            .f64 => 8,
            .string, .array => null,
        };
    }
};

pub const Array = struct {
    elem_type: ValueType,
    count: usize,
    bytes: []const u8,

    pub fn elem(self: Array, comptime T: type, index: usize) ?T {
        if (index >= self.count) return null;

        const elem_type = self.elem_type;
        const width = elem_type.scalarWidth() orelse return null;

        const offset = std.math.mul(usize, index, width) catch return null;
        const end = std.math.add(usize, offset, width) catch return null;
        if (end > self.bytes.len) return null;

        const elem_bytes = self.bytes[offset..end];

        switch (T) {
            u64 => {
                return switch (elem_type) {
                    .u8 => @as(u64, elem_bytes[0]),
                    .u16 => @as(u64, std.mem.readInt(u16, elem_bytes[0..2], .little)),
                    .u32 => @as(u64, std.mem.readInt(u32, elem_bytes[0..4], .little)),
                    .u64 => std.mem.readInt(u64, elem_bytes[0..8], .little),
                    // Real files store per-layer counts as i32 arrays, so a non-negative
                    // signed element widens. A negative one stays null.
                    .i8, .i16, .i32, .i64 => std.math.cast(u64, self.elem(i64, index).?),
                    else => null,
                };
            },
            i64 => {
                return switch (elem_type) {
                    .i8 => @as(i64, @as(i8, @bitCast(elem_bytes[0]))),
                    .i16 => @as(i64, std.mem.readInt(i16, elem_bytes[0..2], .little)),
                    .i32 => @as(i64, std.mem.readInt(i32, elem_bytes[0..4], .little)),
                    .i64 => std.mem.readInt(i64, elem_bytes[0..8], .little),
                    else => null,
                };
            },
            f64 => {
                // readInt covers integers only, so a float comes back through its bit pattern.
                return switch (elem_type) {
                    .f32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, elem_bytes[0..4], .little)))),
                    .f64 => @bitCast(std.mem.readInt(u64, elem_bytes[0..8], .little)),
                    else => null,
                };
            },
            bool => {
                return switch (elem_type) {
                    .bool => elem_bytes[0] != 0,
                    else => null,
                };
            },
            else => return null,
        }
    }

    pub fn strings(self: Array) ?StringIterator {
        if (self.elem_type != .string) return null;
        return StringIterator{
            .bytes = self.bytes,
            .remaining = self.count,
        };
    }
};

pub const StringIterator = struct {
    bytes: []const u8,
    cursor: usize = 0,
    remaining: usize,

    pub fn next(self: *StringIterator) ?[]const u8 {
        if (self.remaining == 0) return null;
        if (self.bytes.len - self.cursor < 8) return null;

        const len = std.mem.readInt(u64, self.bytes[self.cursor..][0..8], .little);
        const len_usize = std.math.cast(usize, len) orelse return null;

        const start = self.cursor + 8;
        // A length near the usize limit would wrap a plain add and read out of bounds.
        const end = std.math.add(usize, start, len_usize) catch return null;
        if (end > self.bytes.len) return null;

        self.cursor = end;
        self.remaining -= 1;
        return self.bytes[start..end];
    }
};

pub const Value = union(ValueType) {
    u8: u8,
    i8: i8,
    u16: u16,
    i16: i16,
    u32: u32,
    i32: i32,
    f32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    u64: u64,
    i64: i64,
    f64: f64,

    /// A signed value widens only when it is not negative. llama.cpp writes counts such as
    /// `split.tensors.count` as i32, so refusing every signed value would make real files
    /// unreadable. Refusing a NEGATIVE one is the part that matters, because a negative
    /// count reinterpreted as unsigned becomes an enormous length.
    pub fn asU64(self: Value) ?u64 {
        return switch (self) {
            .u8 => |v| v,
            .u16 => |v| v,
            .u32 => |v| v,
            .u64 => |v| v,
            .i8, .i16, .i32, .i64 => std.math.cast(u64, self.asI64().?),
            else => null,
        };
    }

    pub fn asI64(self: Value) ?i64 {
        return switch (self) {
            .i8 => |v| v,
            .i16 => |v| v,
            .i32 => |v| v,
            .i64 => |v| v,
            else => null,
        };
    }

    pub fn asF64(self: Value) ?f64 {
        return switch (self) {
            .f32 => |v| @as(f64, v),
            .f64 => |v| v,
            else => null,
        };
    }

    pub fn asBool(self: Value) ?bool {
        return switch (self) {
            .bool => |v| v,
            else => null,
        };
    }

    pub fn asString(self: Value) ?[]const u8 {
        return switch (self) {
            .string => |v| v,
            else => null,
        };
    }

    pub fn asArray(self: Value) ?Array {
        return switch (self) {
            .array => |v| v,
            else => null,
        };
    }
};

/// Reader for GGUF metadata values. Slices returned point into the input buffer,
/// so the caller must keep the input alive.
pub const Reader = struct {
    bytes: []const u8,
    cursor: usize = 0,

    pub fn bytesLeft(self: Reader) usize {
        return self.bytes.len - self.cursor;
    }

    pub fn readString(self: *Reader) Error![]const u8 {
        if (self.bytesLeft() < 8) return error.Malformed;

        const len_bytes = self.bytes[self.cursor .. self.cursor + 8];
        self.cursor += 8;

        var len_array: [8]u8 = undefined;
        @memcpy(&len_array, len_bytes);
        const len = std.mem.readInt(u64, &len_array, .little);
        const len_usize = std.math.cast(usize, len) orelse return error.Malformed;

        if (len_usize > self.bytesLeft()) return error.Malformed;

        const str = self.bytes[self.cursor .. self.cursor + len_usize];
        self.cursor += len_usize;

        return str;
    }

    pub fn readValue(self: *Reader, kind: ValueType) Error!Value {
        const width = kind.scalarWidth();

        if (width) |w| {
            if (self.bytesLeft() < w) return error.Malformed;

            const value_bytes = self.bytes[self.cursor .. self.cursor + w];
            self.cursor += w;

            return switch (kind) {
                .u8 => Value{ .u8 = value_bytes[0] },
                .i8 => Value{ .i8 = @bitCast(value_bytes[0]) },
                .u16 => {
                    var buf: [2]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .u16 = std.mem.readInt(u16, &buf, .little) };
                },
                .i16 => {
                    var buf: [2]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .i16 = std.mem.readInt(i16, &buf, .little) };
                },
                .u32 => {
                    var buf: [4]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .u32 = std.mem.readInt(u32, &buf, .little) };
                },
                .i32 => {
                    var buf: [4]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .i32 = std.mem.readInt(i32, &buf, .little) };
                },
                .f32 => {
                    var buf: [4]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .f32 = @bitCast(std.mem.readInt(u32, &buf, .little)) };
                },
                .bool => {
                    const b = value_bytes[0];
                    if (b != 0 and b != 1) return error.Malformed;
                    return Value{ .bool = b != 0 };
                },
                .u64 => {
                    var buf: [8]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .u64 = std.mem.readInt(u64, &buf, .little) };
                },
                .i64 => {
                    var buf: [8]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .i64 = std.mem.readInt(i64, &buf, .little) };
                },
                .f64 => {
                    var buf: [8]u8 = undefined;
                    @memcpy(&buf, value_bytes);
                    return Value{ .f64 = @bitCast(std.mem.readInt(u64, &buf, .little)) };
                },
                else => unreachable,
            };
        } else {
            return switch (kind) {
                .string => Value{ .string = try self.readString() },
                .array => {
                    if (self.bytesLeft() < 4) return error.Malformed;

                    var elem_type_buf: [4]u8 = undefined;
                    @memcpy(&elem_type_buf, self.bytes[self.cursor .. self.cursor + 4]);
                    const elem_type_raw = std.mem.readInt(u32, &elem_type_buf, .little);
                    self.cursor += 4;

                    const elem_type = ValueType.fromInt(elem_type_raw) orelse return error.Malformed;

                    if (elem_type == .array) return error.Malformed;

                    if (self.bytesLeft() < 8) return error.Malformed;

                    var count_buf: [8]u8 = undefined;
                    @memcpy(&count_buf, self.bytes[self.cursor .. self.cursor + 8]);
                    const count_raw = std.mem.readInt(u64, &count_buf, .little);
                    self.cursor += 8;

                    const count = std.math.cast(usize, count_raw) orelse return error.Malformed;

                    if (elem_type.scalarWidth()) |element_width| {
                        const needed = std.math.mul(usize, count, element_width) catch return error.Malformed;
                        if (needed > self.bytesLeft()) return error.Malformed;

                        const array_start = self.cursor;
                        self.cursor += needed;

                        const array_bytes = self.bytes[array_start..self.cursor];
                        return Value{ .array = Array{
                            .elem_type = elem_type,
                            .count = count,
                            .bytes = array_bytes,
                        } };
                    } else if (elem_type == .string) {
                        const min_per_string = 8;
                        const needed = std.math.mul(usize, count, min_per_string) catch return error.Malformed;
                        if (needed > self.bytesLeft()) return error.Malformed;

                        // Each element is length prefixed, so the end of the array is only
                        // known by walking it. Taking the rest of the buffer instead would
                        // leave the cursor past every later key.
                        const array_start = self.cursor;
                        var walk = array_start;
                        for (0..count) |_| {
                            if (self.bytes.len - walk < 8) return error.Malformed;
                            const raw = std.mem.readInt(u64, self.bytes[walk..][0..8], .little);
                            const str_len = std.math.cast(usize, raw) orelse return error.Malformed;
                            const after_len = walk + 8;
                            const end = std.math.add(usize, after_len, str_len) catch
                                return error.Malformed;
                            if (end > self.bytes.len) return error.Malformed;
                            walk = end;
                        }
                        self.cursor = walk;
                        const array_bytes = self.bytes[array_start..walk];

                        return Value{ .array = Array{
                            .elem_type = elem_type,
                            .count = count,
                            .bytes = array_bytes,
                        } };
                    } else {
                        return error.Malformed;
                    }
                },
                else => unreachable,
            };
        }
    }
};

test "a string reads its length prefix and its bytes" {
    const buf: [13]u8 = .{ 5, 0, 0, 0, 0, 0, 0, 0, 'h', 'e', 'l', 'l', 'o' };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectEqualStrings("hello", try r.readString());
    try std.testing.expectEqual(@as(usize, 0), r.bytesLeft());
}

test "a string whose length runs past the buffer is malformed" {
    const buf: [9]u8 = .{ 99, 0, 0, 0, 0, 0, 0, 0, 'h' };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readString());
}

test "a string length that overflows a usize is malformed and does not wrap" {
    const buf: [9]u8 = .{ 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 'h' };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readString());
}

test "a scalar array exposes every element without allocating" {
    const buf: [24]u8 = .{ 4, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0 };
    var r = Reader{ .bytes = &buf };
    const v = try r.readValue(.array);
    const a = v.asArray().?;
    try std.testing.expectEqual(@as(usize, 3), a.count);
    try std.testing.expectEqual(@as(u64, 1), a.elem(u64, 0).?);
    try std.testing.expectEqual(@as(u64, 3), a.elem(u64, 2).?);
    try std.testing.expectEqual(@as(?u64, null), a.elem(u64, 3));
}

test "an array count that cannot fit in the buffer is malformed" {
    const buf: [12]u8 = .{ 4, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0 };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.array));
}

test "an array count that overflows when multiplied is malformed" {
    const buf: [12]u8 = .{ 10, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.array));
}

test "an unknown value type identifier is rejected" {
    try std.testing.expectEqual(@as(?ValueType, null), ValueType.fromInt(13));
    try std.testing.expectEqual(@as(?ValueType, null), ValueType.fromInt(0xFFFF_FFFF));
    try std.testing.expectEqual(ValueType.array, ValueType.fromInt(9).?);
}

test "an array of arrays is rejected" {
    const buf = [_]u8{ 9, 0, 0, 0 } ++ [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.array));
}

test "a negative value never widens into an unsigned one" {
    const negative = Value{ .i32 = -1 };
    try std.testing.expectEqual(@as(?u64, null), negative.asU64());
    try std.testing.expectEqual(@as(i64, -1), negative.asI64().?);

    // llama.cpp writes split.tensors.count as i32, so a non-negative signed value must widen.
    const positive = Value{ .i32 = 1412 };
    try std.testing.expectEqual(@as(u64, 1412), positive.asU64().?);

    const unsigned = Value{ .u32 = 7 };
    try std.testing.expectEqual(@as(u64, 7), unsigned.asU64().?);
    try std.testing.expectEqual(@as(?i64, null), unsigned.asI64());
    try std.testing.expectEqual(@as(?[]const u8, null), unsigned.asString());
    try std.testing.expectEqual(@as(?f64, null), unsigned.asF64());
}

test "a negative element of a signed array never widens into an unsigned one" {
    // element type 5 (i32), count 2, values -1 and 3.
    const buf = [_]u8{ 5, 0, 0, 0 } ++ [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0 } ++
        [_]u8{ 0xFF, 0xFF, 0xFF, 0xFF, 3, 0, 0, 0 };
    var r = Reader{ .bytes = &buf };
    const a = (try r.readValue(.array)).asArray().?;
    try std.testing.expectEqual(@as(?u64, null), a.elem(u64, 0));
    try std.testing.expectEqual(@as(i64, -1), a.elem(i64, 0).?);
    try std.testing.expectEqual(@as(u64, 3), a.elem(u64, 1).?);
}

test "a string array iterates without allocating" {
    const buf: [31]u8 = .{
        8, 0, 0, 0, 2, 0, 0,   0, 0,   0,   0, 0,
        2, 0, 0, 0, 0, 0, 0,   0, 'a', 'b', 1, 0,
        0, 0, 0, 0, 0, 0, 'c',
    };
    var r = Reader{ .bytes = &buf };
    const a = (try r.readValue(.array)).asArray().?;
    var it = a.strings().?;
    try std.testing.expectEqualStrings("ab", it.next().?);
    try std.testing.expectEqualStrings("c", it.next().?);
    try std.testing.expectEqual(@as(?[]const u8, null), it.next());
}

test "a bool byte other than zero or one is malformed" {
    const buf = [_]u8{2};
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.bool));
}

test "every scalar value type round trips through readValue" {
    {
        var r = Reader{ .bytes = &[_]u8{ 0x00, 0x00, 0x80, 0x3F } };
        try std.testing.expectEqual(@as(f64, 1.0), (try r.readValue(.f32)).asF64().?);
    }
    {
        var r = Reader{ .bytes = &[_]u8{ 0, 0, 0, 0, 0, 0, 0, 0x40 } };
        try std.testing.expectEqual(@as(f64, 2.0), (try r.readValue(.f64)).asF64().?);
    }
    {
        var r = Reader{ .bytes = &[_]u8{0xFF} };
        try std.testing.expectEqual(@as(i64, -1), (try r.readValue(.i8)).asI64().?);
    }
    {
        var r = Reader{ .bytes = &[_]u8{ 0xFF, 0xFF } };
        try std.testing.expectEqual(@as(u64, 65535), (try r.readValue(.u16)).asU64().?);
    }
}

test "reading a scalar past the end of the buffer is malformed" {
    var r = Reader{ .bytes = &[_]u8{ 1, 2, 3 } };
    try std.testing.expectError(error.Malformed, r.readValue(.u32));
}

test "a string array whose last element runs past the buffer is rejected at parse" {
    // Reading such an array cannot place the cursor for the next key, so the reader
    // refuses it rather than returning an array that ends somewhere unknowable.
    const buf: [29]u8 = .{
        8, 0, 0, 0, 2, 0, 0, 0, 0,   0,  0, 0,
        1, 0, 0, 0, 0, 0, 0, 0, 'x', 99, 0, 0,
        0, 0, 0, 0, 0,
    };
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.array));
}

test "the string iterator stays in bounds even on an array it did not parse" {
    // The reader rejects this shape, so build the Array directly. The iterator is the
    // second line of defence for a caller that constructs one by hand.
    const payload = [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 } ++ "x".* ++ @as([8]u8, @splat(0xFF));
    const a = Array{ .elem_type = .string, .count = 2, .bytes = &payload };
    var it = a.strings().?;
    try std.testing.expectEqualStrings("x", it.next().?);
    try std.testing.expectEqual(@as(?[]const u8, null), it.next());
}

test "Array.elem returns null when the element type does not fit the requested type" {
    const buf: [16]u8 = .{ 5, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF };
    var r = Reader{ .bytes = &buf };
    const a = (try r.readValue(.array)).asArray().?;
    try std.testing.expectEqual(@as(?u64, null), a.elem(u64, 0));
    try std.testing.expectEqual(@as(i64, -1), a.elem(i64, 0).?);
}

test "an f32 array reads through elem as f64" {
    const buf = [_]u8{ 6, 0, 0, 0 } ++ [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 } ++
        [_]u8{ 0x00, 0x00, 0x80, 0x3F };
    var r = Reader{ .bytes = &buf };
    const a = (try r.readValue(.array)).asArray().?;
    try std.testing.expectEqual(@as(f64, 1.0), a.elem(f64, 0).?);
}

test "a string array element length near the usize limit does not panic" {
    const buf = [_]u8{ 8, 0, 0, 0 } ++ [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 } ++
        @as([8]u8, @splat(0xFF));
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.array));
}

test "a string array leaves the cursor at its end so a later value still reads" {
    // element type 8 (string), count 2, "ab" and "c", then a trailing u32 of 7.
    const buf = [_]u8{ 8, 0, 0, 0 } ++ [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0 } ++
        [_]u8{ 2, 0, 0, 0, 0, 0, 0, 0 } ++ "ab".* ++
        [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 } ++ "c".* ++
        [_]u8{ 7, 0, 0, 0 };
    var r = Reader{ .bytes = &buf };
    const a = (try r.readValue(.array)).asArray().?;
    try std.testing.expectEqual(@as(usize, 2), a.count);
    // Consuming the rest of the buffer instead would leave nothing here.
    try std.testing.expectEqual(@as(usize, 4), r.bytesLeft());
    try std.testing.expectEqual(@as(u64, 7), (try r.readValue(.u32)).asU64().?);
}

test "a string array whose declared count exceeds its contents is malformed" {
    const buf = [_]u8{ 8, 0, 0, 0 } ++ [_]u8{ 3, 0, 0, 0, 0, 0, 0, 0 } ++
        [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 } ++ "a".* ++
        [_]u8{ 1, 0, 0, 0, 0, 0, 0, 0 } ++ "b".*;
    var r = Reader{ .bytes = &buf };
    try std.testing.expectError(error.Malformed, r.readValue(.array));
}
