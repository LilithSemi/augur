const std = @import("std");
const quant = @import("augur-weights").quant;
const Kernels = @import("host_dot.zig").Kernels;

const block_bytes = 210;
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const jit = @import("jit.zig");
const pool_mod = @import("pool.zig");

// Two blocks each of three real Q6_K rows from the GLM routed down projections and the output matrix.
const routed_a = hex("" ++
    "580b934c92eac82b5c69cf990698a19a00c0602f2088e00a5e1b4585598aa7c07531ee8b5253198a8e0e" ++
    "c8bd666f3a7e23a0d0c9d8c094608451c417a2624287954dd4f108e4601036ccf48aa61acbe4f05d4063" ++
    "a9d70353e055210643fa35548b25fe7b54cb11f715076acdcecbc2d240581794613996d0f5ccaaa00bd5" ++
    "080f4991077e5daa8ba887111d7685fea0728954593b6d72c861546a0709678dac8b19aa5a5572462077" ++
    "96a11559d241694ed757682bcec746d3b529eaad98d5622298cdafa6b15a648084bbb9a3535d7445ea80" ++
    "7649a480ed45bcecd7d2e7941ce3ae4f50e45130c6a47cd017f2fcfabfef95d8b77d4c6811e8fbf384dd" ++
    "2c43fdada044865058685828002522a067112b7c616b2dc21820f0203927bdf0b90e8e20f37df446d6e0" ++
    "031650658551ac897ed6b3ca87a9f60686bc84e34d23035acc00ec7393a47e000120f79a483ef0b77de7" ++
    "e06755585e7813a1551ca755475648012d695b954b3e9a66328c8a9e5db9e16a594a96f361938c5a6d5e" ++
    "ad5a2142a65351e18a7915970fa16425a69641c5d91b1f6a4e9741ba5e36668f904db29e6968807ed000");

const routed_b = hex("" ++
    "280e04015cb773fdc8c2a9908fb707a9632c057654f4c04c24c9e3a8c4d902843830a5bade2a0ae370d8" ++
    "a498fe5fd0ca559426ab0f064b06142b0cd89d73e401f45dfde00ec291702560059b4541ce72175f43ce" ++
    "866d526eb810f730b7dc7cba6c05d9fe3107a2d9ebd86b52c4c53d6b58ab8b26d5ce1835386ccc36b1a4" ++
    "3600f2c5eb62269426599e02465c69a653aea6dd469914f548e9e089236ad545b5a29dd9d544010aa6ab" ++
    "16c9b69dbdb65959f6296a9d6765afe995c342a45259c41b5143d32e48cecf3a804f38b828cdcfca4581" ++
    "400ee4b346f9df080aed114dfa5386bfa77616dd21360049e67a949a14a07a74e6a020d1e0c645daa097" ++
    "e39712c4e46faf173f54173617b9b3dcb1d8ea0780ec5cbae6bb068846a04e323d2c843d92599b1c800b" ++
    "066d76019db3d7f010f271a15c0d8557042ffa61ec5671ea2dc005a2e74973817fe84ef5cf6d51f27f59" ++
    "0290a4a2c636aad9550aca19762d084a0e55589a858d2876aa6b1aa426942b9551556517689dc4a565dc" ++
    "6954a2a397de56665dc2a4719776c5963e6a594586be0b6b80bfba9b53763aabcd5341489abfa29ae780");

const output_row = hex("" ++
    "11161e8a2c444f3e18b52887311a6c5fc43410cd51d70dfde0c4129b29f0647d7655e4bf35235768f5d9" ++
    "00705c5a66a4ef7d7d165493926efe12aa214a0ed7dcb1e8a1f920d31005108dfca5f44e5aa297d1feab" ++
    "f28debd7231c04dc41ec8ba1284da40dffdb0fc7f5bc385c11013c3e6d2176fc022d52a815035bccc143" ++
    "22beb5f790546dafd3950d56229ba4655ca575e7d8b6d6698a8263abf591390b6ba0a4edf6e92b56e3c6" ++
    "89b8a12a3960b79ab552d18289f94ab9153e89ca6eae4aa44956627194a5a767a484acb8bcb55a80b280" ++
    "894c2ad7c0d18d0bf307a74a8c44bdc95d5079e0a0c1aa001a71f095bc18964e8ef81feb02b450019944" ++
    "c807b19d0b7d1e89c9edd030260e96152f454332ba079f0447a729d5a859d9037ff2855681257c1dac43" ++
    "0604fb021d6161c345e1b97e2442ab7c01f2cc0aad87b22af7e0caa57d6692d79769380522146d571f84" ++
    "49219a32fed0a01a8b05d59b288e605a5943459ad65662ade506d968966a6d759a99866fa7414c086216" ++
    "90c6684f24615496ad4e59199f8aa9b69f2a6696659891e1308033aeb62fc3c52db44dd23dc543500881");

fn hex(comptime text: []const u8) [text.len / 2]u8 {
    @setEvalBranchQuota(100_000);
    var out: [text.len / 2]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, text) catch unreachable;
    return out;
}

const max_cols = 2048;

const Activation = struct {
    q: [max_cols]i8 = undefined,
    d: [max_cols / 32]f32 = undefined,

    fn fill(self: *Activation, x: []const f32) void {
        for (0..x.len / 32) |b| {
            var peak: f32 = 0;
            for (x[b * 32 ..][0..32]) |v| peak = @max(peak, @abs(v));
            self.d[b] = peak / 127.0;
            const inverse: f32 = if (peak > 0) 127.0 / peak else 0;
            for (0..32) |i| self.q[b * 32 + i] = @intFromFloat(@round(x[b * 32 + i] * inverse));
        }
    }
};

fn sowScales(rng: std.Random, bytes: []u8) void {
    rng.bytes(bytes);
    for (0..bytes.len / block_bytes) |b| {
        const d: f16 = @floatCast((rng.float(f32) - 0.5) * 0.02);
        std.mem.writeInt(u16, bytes[b * block_bytes + 208 ..][0..2], @bitCast(d), .little);
    }
}

fn sowActivation(rng: std.Random, x: []f32) void {
    for (x) |*v| v.* = rng.floatNorm(f32);
}

/// The value decoded by the format definition, one value at a time.
fn specValue(row: []const u8, index: usize, comptime fault: enum { none, no_offset, scale_off_by_one }) f32 {
    const block = row[index / 256 * block_bytes ..][0..block_bytes];
    const half = index % 256 / 128;
    const l = index % 32;
    const quarter = index % 128 / 32;
    const ql = block[half * 64 ..];
    const qh = block[128 + half * 32 ..];
    const low = if (quarter % 2 == 0) ql[l] else ql[l + 32];
    const nibble = if (quarter < 2) low & 15 else low >> 4;
    const bits = (qh[l] >> @intCast(quarter * 2)) & 3;
    const code: i32 = @as(i32, nibble | (bits << 4)) - if (fault == .no_offset) @as(i32, 0) else 32;
    var group = half * 8 + quarter * 2 + l / 16;
    if (fault == .scale_off_by_one) group = (group + 1) % 16;
    const scale: i8 = @bitCast(block[192 + group]);
    const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, block[208..210], .little))));
    return d * @as(f32, @floatFromInt(scale)) * @as(f32, @floatFromInt(code));
}

const Sums = struct { value: f64, absolute: f64 };

/// Weights from the dequantizer, times the activation the kernel sees.
fn reference(row: []const u8, act: *const Activation, cols: usize) !Sums {
    var weights: [max_cols]f32 = undefined;
    try quant.dequantize(.q6_k, row, weights[0..cols]);
    var sums: Sums = .{ .value = 0, .absolute = 0 };
    for (0..cols) |i| {
        const term = @as(f64, weights[i]) * (@as(f64, act.d[i / 32]) * @as(f64, @floatFromInt(act.q[i])));
        sums.value += term;
        sums.absolute += @abs(term);
    }
    return sums;
}

fn exercise(kernels: *const Kernels, row: []const u8, x: []const f32) !void {
    const cols = x.len;
    var act: Activation = .{};
    act.fill(x);
    const got: f64 = kernels.q6_int.call(row.ptr, &act.q, &act.d, @intCast(cols / 256));
    const want = try reference(row, &act, cols);
    // Only float rounding separates the kernel from this reference.
    const tolerance = 1e-5 * want.absolute;
    try std.testing.expect(@abs(got - want.value) <= tolerance);

    // Rounding the activation moves each product by at most half a step of its block.
    var weights: [max_cols]f32 = undefined;
    try quant.dequantize(.q6_k, row, weights[0..cols]);
    var exact: f64 = 0;
    var bound: f64 = 1e-5 * want.absolute;
    for (0..cols / 32) |b| {
        var magnitude: f64 = 0;
        for (0..32) |i| {
            exact += @as(f64, weights[b * 32 + i]) * x[b * 32 + i];
            magnitude += @abs(weights[b * 32 + i]);
        }
        bound += magnitude * act.d[b] / 2;
    }
    try std.testing.expect(@abs(got - exact) <= bound);

    // A wrong decode must land outside the first tolerance.
    inline for (.{ .no_offset, .scale_off_by_one }) |fault| {
        var wrong: f64 = 0;
        for (0..cols) |i| wrong += @as(f64, specValue(row, i, fault)) * (@as(f64, act.d[i / 32]) * @as(f64, @floatFromInt(act.q[i])));
        try std.testing.expect(@abs(wrong - want.value) > tolerance);
    }
    var spec: f64 = 0;
    for (0..cols) |i| spec += @as(f64, specValue(row, i, .none)) * (@as(f64, act.d[i / 32]) * @as(f64, @floatFromInt(act.q[i])));
    try std.testing.expect(@abs(spec - want.value) <= tolerance);
}

test "Q6_K integer dot agrees with the dequantized row on random blocks" {
    var kernels = try Kernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var prng = std.Random.DefaultPrng.init(0x6b6);
    const rng = prng.random();
    for ([_]usize{ 1, 2, 3, 8 }) |blocks| {
        for (0..8) |_| {
            var bytes: [8 * block_bytes]u8 = undefined;
            var x: [max_cols]f32 = undefined;
            sowScales(rng, bytes[0 .. blocks * block_bytes]);
            sowActivation(rng, x[0 .. blocks * 256]);
            try exercise(&kernels, bytes[0 .. blocks * block_bytes], x[0 .. blocks * 256]);
        }
    }
}

test "Q6_K integer dot agrees with the dequantized row on real checkpoint rows" {
    var kernels = try Kernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var prng = std.Random.DefaultPrng.init(0x7b7);
    const rng = prng.random();
    inline for (.{ routed_a, routed_b, output_row }) |row| {
        for (0..4) |_| {
            var x: [512]f32 = undefined;
            sowActivation(rng, &x);
            try exercise(&kernels, &row, &x);
        }
    }
}

test "Q6_K paired integer dot equals two single dots bit for bit" {
    var kernels = try Kernels.init(std.testing.allocator) orelse return error.SkipZigTest;
    defer kernels.deinit();
    var prng = std.Random.DefaultPrng.init(0x8b8);
    const rng = prng.random();
    for (0..16) |_| {
        var bytes: [8 * block_bytes]u8 = undefined;
        var x: [2][max_cols]f32 = undefined;
        var act: [2]Activation = .{ .{}, .{} };
        sowScales(rng, &bytes);
        for (&x, &act) |*v, *a| {
            sowActivation(rng, v);
            a.fill(v);
        }
        var pair: [2]f32 = undefined;
        kernels.q6_int_pair.call(&bytes, &act[0].q, &act[0].d, 8, &act[1].q, &act[1].d, &pair);
        for (0..2) |i| {
            const single = kernels.q6_int.call(&bytes, &act[i].q, &act[i].d, 8);
            try std.testing.expectEqual(@as(u32, @bitCast(single)), @as(u32, @bitCast(pair[i])));
        }
    }
}

test "Q6_K gemv with the integer path stays within the activation rounding bound of the float path" {
    var compute = jit.Compute.initNamed(std.testing.allocator, "cpu", 0) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();
    const pool = try pool_mod.Pool.init(std.testing.allocator, 3);
    defer pool.deinit(std.testing.allocator);
    const exec: Context = .{ .compute = &compute, .pool = pool, .ways = pool.slots() };
    var prng = std.Random.DefaultPrng.init(0x9b9);
    const rng = prng.random();
    const rows = 16;
    const cols = 512;
    var bytes: [rows * cols / 256 * block_bytes]u8 = undefined;
    sowScales(rng, &bytes);
    var x: [cols]f32 = undefined;
    sowActivation(rng, &x);
    var scratch: [cols]f32 = undefined;
    var floats: [rows]f32 = undefined;
    var integers: [rows]f32 = undefined;
    var defaulted: [rows]f32 = undefined;

    try gemv.gemvWith(&exec, .{ .q6_integer = false }, &floats, &bytes, .q6_k, rows, cols, &x, &scratch);
    try gemv.gemvWith(&exec, .{ .q6_integer = true }, &integers, &bytes, .q6_k, rows, cols, &x, &scratch);
    try gemv.gemv(&exec, &defaulted, &bytes, .q6_k, rows, cols, &x, &scratch);
    try std.testing.expectEqualSlices(f32, &floats, &defaulted);
    try std.testing.expect(!std.mem.eql(f32, &floats, &integers));

    for (0..rows) |r| {
        const row = bytes[r * (cols / 256 * block_bytes) ..][0 .. cols / 256 * block_bytes];
        var weights: [cols]f32 = undefined;
        try quant.dequantize(.q6_k, row, &weights);
        var bound: f64 = 0;
        for (0..cols / 32) |b| {
            var peak: f32 = 0;
            for (x[b * 32 ..][0..32]) |v| peak = @max(peak, @abs(v));
            var magnitude: f64 = 0;
            for (weights[b * 32 ..][0..32]) |w| magnitude += @abs(w);
            bound += magnitude * peak / 254.0;
        }
        bound += 1e-5 * bound;
        try std.testing.expect(@abs(@as(f64, integers[r]) - floats[r]) <= bound + 1e-5 * @abs(floats[r]));
    }
}
