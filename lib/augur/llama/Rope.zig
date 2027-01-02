//! Rotary position embedding of the heads of a query or a key.

const std = @import("std");
const config_mod = @import("Config.zig");

const Config = config_mod.Config;
const Pairing = config_mod.Pairing;

/// The turn of each rotated pair per position. `out` holds `head_dim / 2` values. `factors`
/// are the divisors of a GGUF file, for the scaling that stores them.
pub fn frequencies(out: []f32, config: *const Config, factors: ?[]const f32) void {
    std.debug.assert(out.len == config.head_dim / 2);
    const theta: f64 = config.rope.theta;
    const width: f64 = @floatFromInt(config.head_dim);
    for (out, 0..) |*f, i| {
        const base = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / width);
        f.* = @floatCast(switch (config.rope.scaling) {
            .none => base,
            .factors => base / @as(f64, factors.?[i]),
            .llama3 => |s| llama3(base, s),
        });
    }
}

/// Long waves turn slower by `factor`, short waves stay, and the waves between mix the two by
/// how far their length is from both ends.
fn llama3(base: f64, s: config_mod.Llama3) f64 {
    const original: f64 = @floatFromInt(s.original_context);
    const low_wavelen = original / s.low_freq_factor;
    const high_wavelen = original / s.high_freq_factor;
    const wavelen = 2.0 * std.math.pi / base;
    if (wavelen < high_wavelen) return base;
    if (wavelen > low_wavelen) return base / s.factor;
    const smooth = (original / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor);
    return (1.0 - smooth) * base / s.factor + smooth * base;
}

/// The cosines and sines of position `pos`.
pub fn angles(cos: []f32, sin: []f32, freqs: []const f32, pos: usize) void {
    const p: f64 = @floatFromInt(pos);
    for (freqs, cos, sin) |f, *c, *s| {
        const a = p * @as(f64, f);
        c.* = @floatCast(@cos(a));
        s.* = @floatCast(@sin(a));
    }
}

/// Turns one head in place.
pub fn rotate(pairing: Pairing, head: []f32, cos: []const f32, sin: []const f32) void {
    const half = head.len / 2;
    switch (pairing) {
        .half => for (0..half) |i| {
            const a = head[i];
            const b = head[i + half];
            head[i] = a * cos[i] - b * sin[i];
            head[i + half] = b * cos[i] + a * sin[i];
        },
        .interleaved => for (0..half) |i| {
            const a = head[2 * i];
            const b = head[2 * i + 1];
            head[2 * i] = a * cos[i] - b * sin[i];
            head[2 * i + 1] = b * cos[i] + a * sin[i];
        },
    }
}
