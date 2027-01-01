const std = @import("std");
const ops = @import("ops.zig");
const vector = @import("vector.zig");

pub const stream_count = 3;
pub const max_forget: f32 = 0.1;

/// Mixes the streams with sigmoid(read_logit) and normalises the sum. The final readout
/// uses the same operation with its own logits and norm weight.
pub fn read(out: []f32, streams: []const f32, read_logit: *const [stream_count]f32, norm_w: []const f32, eps: f32) void {
    const dim = out.len;
    std.debug.assert(streams.len == stream_count * dim);
    std.debug.assert(norm_w.len == dim);

    const gate = [stream_count]f32{
        ops.sigmoid(read_logit[0]),
        ops.sigmoid(read_logit[1]),
        ops.sigmoid(read_logit[2]),
    };
    for (out, 0..) |*o, i| {
        o.* = gate[0] * streams[i] + gate[1] * streams[dim + i] + gate[2] * streams[2 * dim + i];
    }
    const scale = 1.0 / @sqrt(vector.sumSquares(out) / @as(f32, @floatFromInt(dim)) + eps);
    for (out, norm_w) |*o, w| o.* = o.* * scale * w;
}

/// Decays each stream and adds the update scaled by twice its write gate, in place.
pub fn write(
    streams: []f32,
    y: []const f32,
    write_logit: *const [stream_count]f32,
    retention_logit: *const [stream_count]f32,
    forget: f32,
) void {
    const dim = y.len;
    std.debug.assert(streams.len == stream_count * dim);

    for (0..stream_count) |s| {
        const keep = 1.0 - forget * ops.sigmoid(-retention_logit[s]);
        const gain = 2.0 * ops.sigmoid(write_logit[s]);
        for (streams[s * dim ..][0..dim], y) |*v, u| {
            v.* = v.* * keep + u * gain;
        }
    }
}
