//! Routed expert weights of a Mistral 5 Nano checkpoint. The checkpoint stores each matrix
//! as U8 bytes holding two e2m1 values, with one e8m0 scale byte per 32 values of a row.

const std = @import("std");
const quant = @import("quant.zig");
const fp4 = @import("quant/fp4.zig");
const Store = @import("Store.zig").Store;
const Tensor = @import("Tensor.zig").Tensor;

pub const Error = quant.Error;

pub const Which = enum { w1, w2 };

/// Both tensors borrow the checkpoint mapping. Dimensions are the stored byte shapes.
pub const ExpertView = struct {
    w: Tensor,
    scale: Tensor,

    /// Logical row width in values, twice the stored byte width.
    pub fn cols(self: ExpertView) usize {
        return @intCast(self.w.dims[1] * 2);
    }

    pub fn rows(self: ExpertView) usize {
        return @intCast(self.w.dims[0]);
    }

    pub fn dequantRange(
        self: ExpertView,
        row_begin: usize,
        row_count: usize,
        out: []f32,
    ) Error!void {
        return dequantRows(self.w.data, self.scale.data, self.cols(), row_begin, row_count, out);
    }
};

const Shape = struct { rows: u64, bytes: u64, scales: u64 };

fn shape(which: Which) Shape {
    return switch (which) {
        .w1 => .{ .rows = 4096, .bytes = 384, .scales = 24 },
        .w2 => .{ .rows = 768, .bytes = 2048, .scales = 128 },
    };
}

/// Whether this is a tensor of a routed expert in the main layers, which excludes the drafting
/// head and the shared experts.
pub fn isExpert(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "layers.") and std.mem.indexOf(u8, name, ".experts.") != null;
}

/// The layer index is the checkpoint index, not the sublayer position.
pub fn expert(store: Store, layer: usize, e: usize, which: Which) Error!ExpertView {
    var layer_buf: [32]u8 = undefined;
    const layer_name = std.fmt.bufPrint(&layer_buf, "layers.{d}", .{layer}) catch return error.Malformed;
    return expertNamed(store, layer_name, e, which);
}

/// The same as `expert`, for a layer that has its own tensor name prefix, such as `mtp_layers.0`.
pub fn expertNamed(store: Store, layer_name: []const u8, e: usize, which: Which) Error!ExpertView {
    var name_buf: [96]u8 = undefined;
    const prefix = std.fmt.bufPrint(&name_buf, "{s}.experts.{d}.{s}.weight", .{
        layer_name, e, @tagName(which),
    }) catch return error.Malformed;
    const w = try store.tensorByName(prefix);

    var scale_buf: [112]u8 = undefined;
    const scale_name = std.fmt.bufPrint(&scale_buf, "{s}_scale", .{prefix}) catch
        return error.Malformed;
    const scale = try store.tensorByName(scale_name);

    const want = shape(which);
    try expectShape(w, want.rows, want.bytes);
    try expectShape(scale, want.rows, want.scales);

    return .{
        .w = .{ .name = w.name, .dims = w.dims, .quant = .fp4x2, .data = w.data },
        .scale = .{ .name = scale.name, .dims = scale.dims, .quant = .f8_e8m0, .data = scale.data },
    };
}

fn expectShape(t: Tensor, rows: u64, cols: u64) Error!void {
    if (t.quant != .i8) return error.Malformed;
    if (t.dims.len != 2 or t.dims[0] != rows or t.dims[1] != cols) return error.Malformed;
    if (t.data.len != rows * cols) return error.Malformed;
}

/// Decodes whole rows. A scale byte of 255 makes every value of its block NaN.
pub fn dequantRows(
    w: []const u8,
    scales: []const u8,
    row_elems: usize,
    row_begin: usize,
    row_count: usize,
    out: []f32,
) Error!void {
    if (row_elems == 0 or row_elems % 32 != 0) return error.Malformed;
    if (out.len != row_count * row_elems) return error.Malformed;
    const row_bytes = row_elems / 2;
    const row_scales = row_elems / 32;
    if ((row_begin + row_count) * row_bytes > w.len) return error.BufferTooSmall;
    if ((row_begin + row_count) * row_scales > scales.len) return error.BufferTooSmall;

    for (0..row_count) |r| {
        const src = row_begin + r;
        const row_out = out[r * row_elems ..][0..row_elems];
        const row_scale = scales[src * row_scales ..][0..row_scales];
        try quant.dequantizeScaled(
            .fp4x2,
            w[src * row_bytes ..][0..row_bytes],
            .f8_e8m0,
            row_scale,
            row_elems,
            .{ .inner = 32, .outer = 1 },
            row_out,
        );
        for (row_scale, 0..) |byte, block| {
            if (byte == 255) @memset(row_out[block * 32 ..][0..32], std.math.nan(f32));
        }
    }
}

comptime {
    std.debug.assert(fp4.kvalues_fp4.len == 16);
}
