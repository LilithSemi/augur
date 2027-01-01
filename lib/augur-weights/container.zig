const std = @import("std");
const Tensor = @import("Tensor.zig").Tensor;
const Value = @import("gguf/Value.zig").Value;
const quant = @import("quant.zig");

pub const Error = quant.Error;

pub const Advice = enum { normal, random, sequential, willneed, dontneed };

pub const Container = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        tensorCount: *const fn (ptr: *anyopaque) usize,
        tensorAt: *const fn (ptr: *anyopaque, index: usize) Error!Tensor,
        tensorByName: *const fn (ptr: *anyopaque, name: []const u8) Error!Tensor,
        metadata: *const fn (ptr: *anyopaque, key: []const u8) ?Value,
        advise: *const fn (ptr: *anyopaque, tensor: Tensor, hint: Advice) Error!void,
        deinit: *const fn (ptr: *anyopaque) void,
    };

    pub fn tensorCount(self: Container) usize {
        return self.vtable.tensorCount(self.ptr);
    }

    pub fn tensorAt(self: Container, index: usize) Error!Tensor {
        return self.vtable.tensorAt(self.ptr, index);
    }

    pub fn tensorByName(self: Container, name: []const u8) Error!Tensor {
        return self.vtable.tensorByName(self.ptr, name);
    }

    pub fn metadata(self: Container, key: []const u8) ?Value {
        return self.vtable.metadata(self.ptr, key);
    }

    pub fn advise(self: Container, tensor: Tensor, hint: Advice) Error!void {
        return self.vtable.advise(self.ptr, tensor, hint);
    }

    pub fn deinit(self: Container) void {
        self.vtable.deinit(self.ptr);
    }
};

/// A container over tensors already in memory, with no file behind it. Its purpose is to
/// prove the seam does not assume GGUF, which is what safetensors will rely on.
const Fake = struct {
    tensors: []const Tensor,
    advised: usize = 0,
    released: bool = false,

    fn count(ptr: *anyopaque) usize {
        return self(ptr).tensors.len;
    }

    fn at(ptr: *anyopaque, index: usize) Error!Tensor {
        const me = self(ptr);
        if (index >= me.tensors.len) return error.Malformed;
        return me.tensors[index];
    }

    fn byName(ptr: *anyopaque, name: []const u8) Error!Tensor {
        for (self(ptr).tensors) |t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return error.TensorNotFound;
    }

    fn meta(ptr: *anyopaque, key: []const u8) ?Value {
        _ = ptr;
        if (std.mem.eql(u8, key, "general.architecture")) return .{ .string = "fake" };
        return null;
    }

    fn hint(ptr: *anyopaque, tensor: Tensor, advice: Advice) Error!void {
        _ = tensor;
        if (advice == .dontneed) return error.Malformed;
        self(ptr).advised += 1;
    }

    fn release(ptr: *anyopaque) void {
        self(ptr).released = true;
    }

    fn self(ptr: *anyopaque) *Fake {
        return @ptrCast(@alignCast(ptr));
    }

    const table: Container.VTable = .{
        .tensorCount = count,
        .tensorAt = at,
        .tensorByName = byName,
        .metadata = meta,
        .advise = hint,
        .deinit = release,
    };

    fn container(me: *Fake) Container {
        return .{ .ptr = me, .vtable = &table };
    }
};

test "a container that is not gguf satisfies the seam and forwards every call" {
    const bytes = [_]u8{ 1, 2, 3, 4 };
    const dims = [_]u64{4};
    const tensors = [_]Tensor{
        .{ .name = "one", .dims = &dims, .quant = .f32, .data = &bytes },
        .{ .name = "two", .dims = &dims, .quant = .i8, .data = &bytes },
    };
    var fake = Fake{ .tensors = &tensors };
    const c = fake.container();

    try std.testing.expectEqual(@as(usize, 2), c.tensorCount());
    try std.testing.expectEqualStrings("two", (try c.tensorAt(1)).name);
    try std.testing.expectEqualStrings("one", (try c.tensorByName("one")).name);
    try std.testing.expectError(error.TensorNotFound, c.tensorByName("three"));
    try std.testing.expectError(error.Malformed, c.tensorAt(2));
    try std.testing.expectEqualStrings("fake", c.metadata("general.architecture").?.asString().?);
    try std.testing.expectEqual(@as(?Value, null), c.metadata("absent"));

    try c.advise(tensors[0], .willneed);
    try std.testing.expectEqual(@as(usize, 1), fake.advised);
    try std.testing.expectError(error.Malformed, c.advise(tensors[0], .dontneed));

    try std.testing.expect(!fake.released);
    c.deinit();
    try std.testing.expect(fake.released);
}
