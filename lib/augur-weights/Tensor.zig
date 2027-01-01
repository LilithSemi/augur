const std = @import("std");
const quant = @import("quant.zig");

pub const Tensor = struct {
    name: []const u8,
    dims: []const u64,
    quant: quant.QuantType,
    data: []const u8,

    pub fn elementCount(self: Tensor) quant.Error!u64 {
        var result: u64 = 1;
        for (self.dims) |dim| {
            if (dim == 0) return error.Malformed;
            result = std.math.mul(u64, result, dim) catch return error.Malformed;
        }
        return result;
    }

    pub fn rank(self: Tensor) usize {
        return self.dims.len;
    }
};
