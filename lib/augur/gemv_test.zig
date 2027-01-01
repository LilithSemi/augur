const std = @import("std");
const gemv_mod = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const augur_weights = @import("augur-weights");
const jit_mod = @import("jit.zig");
const pool_mod = @import("pool.zig");

const Tensor = augur_weights.Tensor;

// `dims` is borrowed, not copied, so the caller has to own it. Building it here from
// runtime arguments would return a pointer to a dead stack temporary, which survives
// Debug by luck and corrupts under ReleaseFast.
fn f32Tensor(dims: *const [2]u64, data: []const f32) Tensor {
    return .{
        .name = "t",
        .dims = dims,
        .quant = .f32,
        .data = std.mem.sliceAsBytes(data),
    };
}

test "gemv contracts the last axis and vecmat contracts the first" {
    // W is 2 by 3, so gemv takes a 3 vector to a 2 vector and vecmat the other way.
    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var scratch: [3]f32 = undefined;

    var down: [2]f32 = undefined;
    try gemv_mod.vecmat(&down, std.mem.sliceAsBytes(&w), .f32, 3, 2, &.{ 1.0, 2.0, 3.0 }, scratch[0..2]);
    // Columns of a 3 by 2 reading: (1,3,5) and (2,4,6), against (1,2,3).
    try std.testing.expectEqual(@as(f32, 1.0 + 6.0 + 15.0), down[0]);
    try std.testing.expectEqual(@as(f32, 2.0 + 8.0 + 18.0), down[1]);

    var across: [2]f32 = undefined;
    try gemv_mod.gemv(&.{}, &across, std.mem.sliceAsBytes(&w), .f32, 2, 3, &.{ 1.0, 1.0, 1.0 }, &scratch);
    try std.testing.expectEqual(@as(f32, 6.0), across[0]);
    try std.testing.expectEqual(@as(f32, 15.0), across[1]);
}

test "vecmat on a matrix equals gemv on its explicit transpose" {
    const allocator = std.testing.allocator;

    const rows: usize = 7;
    const cols: usize = 5;

    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rand = prng.random();

    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (w) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const wt = try allocator.alloc(f32, rows * cols);
    defer allocator.free(wt);
    for (0..rows) |r| {
        for (0..cols) |c| wt[c * rows + r] = w[r * cols + c];
    }

    const x = try allocator.alloc(f32, rows);
    defer allocator.free(x);
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const scratch = try allocator.alloc(f32, @max(rows, cols));
    defer allocator.free(scratch);

    const got = try allocator.alloc(f32, cols);
    defer allocator.free(got);
    const want = try allocator.alloc(f32, cols);
    defer allocator.free(want);

    try gemv_mod.vecmat(got, std.mem.sliceAsBytes(w), .f32, rows, cols, x, scratch);
    try gemv_mod.gemv(&.{}, want, std.mem.sliceAsBytes(wt), .f32, cols, rows, x, scratch);

    // Both walk the same products, but in a different order, so this is a close
    // comparison rather than an exact one.
    for (want, got) |a, b| try std.testing.expect(@abs(a - b) <= 1e-5 * @abs(a) + 1e-6);
}

test "vecmat over a quantized tensor matches the same weights dequantized" {
    const allocator = std.testing.allocator;

    const rows: usize = 4;
    const cols: usize = 32;

    var prng = std.Random.DefaultPrng.init(0xd00d);
    const rand = prng.random();

    const plain = try allocator.alloc(f32, rows * cols);
    defer allocator.free(plain);
    for (plain) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    // q8_0 keeps one scale per 32 values, so a 32 wide row is exactly one block.
    const q_bytes = try augur_weights.quant.rowBytes(.q8_0, cols);
    const packed_data = try allocator.alloc(u8, @intCast(q_bytes * rows));
    defer allocator.free(packed_data);

    const round = try allocator.alloc(f32, rows * cols);
    defer allocator.free(round);

    for (0..rows) |r| {
        const src = plain[r * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        const d = amax / 127.0;
        const dst = packed_data[r * @as(usize, @intCast(q_bytes)) ..][0..@intCast(q_bytes)];
        std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(d))), .little);
        for (0..cols) |c| {
            const q: i8 = @intFromFloat(@round(src[c] / d));
            dst[2 + c] = @bitCast(q);
        }
        const back: f32 = @floatCast(@as(f16, @floatCast(d)));
        for (0..cols) |c| round[r * cols + c] = @as(f32, @floatFromInt(@as(i8, @bitCast(dst[2 + c])))) * back;
    }

    const x = try allocator.alloc(f32, rows);
    defer allocator.free(x);
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const scratch = try allocator.alloc(f32, cols);
    defer allocator.free(scratch);
    const got = try allocator.alloc(f32, cols);
    defer allocator.free(got);
    const want = try allocator.alloc(f32, cols);
    defer allocator.free(want);

    try gemv_mod.vecmat(got, packed_data, .q8_0, rows, cols, x, scratch);
    try gemv_mod.vecmat(want, std.mem.sliceAsBytes(round), .f32, rows, cols, x, scratch);

    // The quantized path and the pre-dequantized path see identical numbers, so the
    // only difference allowed is summation order, and there is none here.
    try std.testing.expectEqualSlices(f32, want, got);
}

test "vecmatTensor takes its shape from the tensor dims" {
    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var scratch: [3]f32 = undefined;
    var out: [3]f32 = undefined;

    const dims = [2]u64{ 2, 3 };
    try gemv_mod.vecmatTensor(&out, f32Tensor(&dims, &w), &.{ 1.0, 10.0 }, &scratch);
    try std.testing.expectEqual(@as(f32, 1.0 + 40.0), out[0]);
    try std.testing.expectEqual(@as(f32, 2.0 + 50.0), out[1]);
    try std.testing.expectEqual(@as(f32, 3.0 + 60.0), out[2]);
}

test "vecmat rejects a short weight span and a tensor of the wrong rank" {
    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var scratch: [2]f32 = undefined;
    var out: [2]f32 = undefined;

    // Three rows of two need 24 bytes and only 16 are present.
    try std.testing.expectError(
        error.Malformed,
        gemv_mod.vecmat(&out, std.mem.sliceAsBytes(&w), .f32, 3, 2, &.{ 1.0, 1.0, 1.0 }, &scratch),
    );

    const rank_three = Tensor{
        .name = "t",
        .dims = &.{ 1, 2, 2 },
        .quant = .f32,
        .data = std.mem.sliceAsBytes(&w),
    };
    try std.testing.expectError(
        error.Malformed,
        gemv_mod.vecmatTensor(&out, rank_three, &.{1.0}, &scratch),
    );
}

test "a zero input vector gives a zero result rather than stale accumulator content" {
    const w = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
    var scratch: [3]f32 = undefined;
    var out = [_]f32{ 99.0, 99.0, 99.0 };

    try gemv_mod.vecmat(&out, std.mem.sliceAsBytes(&w), .f32, 2, 3, &.{ 0.0, 0.0 }, &scratch);
    for (out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

// Most tests give no pool and run serially. These give one: a chunking mistake or a race
// between workers would otherwise never show up.
test "a parallel gemv gives the same answer as a serial one" {
    const allocator = std.testing.allocator;

    const rows: usize = 2048;
    const cols: usize = 512;

    var prng = std.Random.DefaultPrng.init(0xfeed);
    const rand = prng.random();

    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (w) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const serial = try allocator.alloc(f32, rows);
    defer allocator.free(serial);
    const scratch = try allocator.alloc(f32, cols);
    defer allocator.free(scratch);
    try gemv_mod.gemv(&.{}, serial, std.mem.sliceAsBytes(w), .f32, rows, cols, x, scratch);

    const p = try pool_mod.Pool.init(allocator, 5);
    defer p.deinit(allocator);

    const ways = p.slots();
    const exec: Context = .{ .pool = p, .ways = ways };

    const wide = try allocator.alloc(f32, gemv_mod.scratchLen(&exec, cols));
    defer allocator.free(wide);
    const parallel_out = try allocator.alloc(f32, rows);
    defer allocator.free(parallel_out);

    // Run it several times: a race that only shows up occasionally needs more than one shot.
    for (0..8) |_| {
        @memset(parallel_out, 0.0);
        try gemv_mod.gemv(&exec, parallel_out, std.mem.sliceAsBytes(w), .f32, rows, cols, x, wide);
        // Each row is one independent dot product, so parallelism must not change a bit.
        try std.testing.expectEqualSlices(f32, serial, parallel_out);
    }
}

test "a scratch too small for the configured ways falls back to fewer" {
    const allocator = std.testing.allocator;

    const rows: usize = 2048;
    const cols: usize = 512;

    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (w, 0..) |*v, i| v.* = @floatFromInt(i % 7);

    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    for (x, 0..) |*v, i| v.* = @floatFromInt(i % 3);

    const scratch = try allocator.alloc(f32, cols);
    defer allocator.free(scratch);
    const want = try allocator.alloc(f32, rows);
    defer allocator.free(want);
    try gemv_mod.gemv(&.{}, want, std.mem.sliceAsBytes(w), .f32, rows, cols, x, scratch);

    const p = try pool_mod.Pool.init(allocator, 5);
    defer p.deinit(allocator);
    const exec: Context = .{ .pool = p, .ways = p.slots() };

    // Only one slot fits, so this must run serially rather than overrun the buffer.
    const got = try allocator.alloc(f32, rows);
    defer allocator.free(got);
    try gemv_mod.gemv(&exec, got, std.mem.sliceAsBytes(w), .f32, rows, cols, x, scratch);
    try std.testing.expectEqualSlices(f32, want, got);
}

/// A batched product must agree with the single vector one EXACTLY, not approximately: it is
/// the same kernel over the same values in the same order, so any difference is a bug and not
/// rounding.
fn expectBatchMatchesSingle(
    quant_type: augur_weights.QuantType,
    rows: usize,
    cols: usize,
    width: usize,
) !void {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const random = prng.random();

    const row_bytes: usize = @intCast(try augur_weights.quant.rowBytes(quant_type, cols));
    const weight = try a.alloc(u8, rows * row_bytes);
    defer a.free(weight);
    if (quant_type == .f32) {
        const as_floats = std.mem.bytesAsSlice(f32, weight);
        for (as_floats) |*v| v.* = random.float(f32) * 2.0 - 1.0;
    } else {
        const layout = augur_weights.quant.layout(quant_type);
        const block_bytes: usize = @intCast(try augur_weights.quant.rowBytes(quant_type, layout.block_elems));
        gemv_mod.sowBlockScales(weight, block_bytes, random);
    }

    const xs = try a.alloc([]f32, width);
    defer {
        for (xs) |x| a.free(x);
        a.free(xs);
    }
    for (xs) |*x| {
        x.* = try a.alloc(f32, cols);
        for (x.*) |*v| v.* = random.float(f32) * 2.0 - 1.0;
    }

    const single = try a.alloc(f32, cols);
    defer a.free(single);

    const want = try a.alloc([]f32, width);
    defer {
        for (want) |w| a.free(w);
        a.free(want);
    }
    const single_scratch = try a.alloc(f32, gemv_mod.scratchLen(&.{}, cols));
    defer a.free(single_scratch);
    for (want, xs) |*w, x| {
        w.* = try a.alloc(f32, rows);
        try gemv_mod.gemv(&.{}, w.*, weight, quant_type, rows, cols, x, single_scratch);
    }

    const got = try a.alloc([]f32, width);
    defer {
        for (got) |g| a.free(g);
        a.free(got);
    }
    for (got) |*g| g.* = try a.alloc(f32, rows);

    const scratch = try gemv_mod.BatchScratch.alloc(a, &.{}, width, cols);
    defer scratch.free(a);

    const xs_const = try a.alloc([]const f32, width);
    defer a.free(xs_const);
    for (xs_const, xs) |*dst, x| dst.* = x;

    try gemv_mod.gemvBatch(&.{}, got, weight, quant_type, rows, cols, xs_const, scratch);

    for (want, got, 0..) |w, g, i| {
        std.testing.expectEqualSlices(f32, w, g) catch |err| {
            std.debug.print("batch entry {d} of {d} differs\n", .{ i, width });
            return err;
        };
    }
}

test "a batched q8_0 product matches one vector at a time" {
    try expectBatchMatchesSingle(.q8_0, 64, 256, 4);
}

test "a batched q8_0 product matches at a realistic width" {
    try expectBatchMatchesSingle(.q8_0, 512, 4096, 16);
}

test "a batched iq4_xs product matches one vector at a time" {
    try expectBatchMatchesSingle(.iq4_xs, 64, 256, 5);
}

test "a batched iq3_s product matches one vector at a time" {
    try expectBatchMatchesSingle(.iq3_s, 64, 256, 3);
}

test "a batched f32 product matches one vector at a time" {
    try expectBatchMatchesSingle(.f32, 32, 64, 4);
}

test "a batch of one matches the single vector call" {
    try expectBatchMatchesSingle(.q8_0, 64, 256, 1);
}

test "an empty batch does nothing" {
    const a = std.testing.allocator;
    const scratch = try gemv_mod.BatchScratch.alloc(a, &.{}, 1, 32);
    defer scratch.free(a);
    const weight = try a.alloc(u8, 32);
    defer a.free(weight);
    try gemv_mod.gemvBatch(&.{}, &.{}, weight, .q8_0, 0, 32, &.{}, scratch);
}

test "a batched product over a tensor takes its shape from the dims" {
    const a = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 32;

    const data = try a.alloc(f32, rows * cols);
    defer a.free(data);
    for (data, 0..) |*v, i| v.* = @floatFromInt(i % 7);

    const dims = [_]u64{ rows, cols };
    const tensor: augur_weights.Tensor = .{
        .name = "w",
        .dims = &dims,
        .quant = .f32,
        .data = std.mem.sliceAsBytes(data),
    };

    var first: [cols]f32 = @splat(0);
    var second: [cols]f32 = @splat(0);
    first[0] = 1.0;
    second[1] = 1.0;

    const out_a = try a.alloc(f32, rows);
    defer a.free(out_a);
    const out_b = try a.alloc(f32, rows);
    defer a.free(out_b);

    const scratch = try gemv_mod.BatchScratch.alloc(a, &.{}, 2, cols);
    defer scratch.free(a);
    try gemv_mod.gemvBatchTensor(
        &.{},
        &.{ out_a, out_b },
        tensor,
        &.{ &first, &second },
        scratch,
    );

    // Selecting column zero and column one picks those entries out of each row.
    for (0..rows) |r| {
        try std.testing.expectEqual(data[r * cols], out_a[r]);
        try std.testing.expectEqual(data[r * cols + 1], out_b[r]);
    }
}

test "the Anvil q8_0 kernel agrees with the Zig reference" {
    const allocator = std.testing.allocator;

    var compute = jit_mod.Compute.initDefault(allocator) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();
    const exec: Context = .{ .compute = &compute };

    // Wide enough and tall enough that the integer path is taken: it wants at least eight
    // rows, and the columns have to divide the activation's block of thirty two.
    const rows = 64;
    const cols = 512;

    const row_bytes = @as(usize, @intCast(try augur_weights.quant.rowBytes(.q8_0, cols)));
    const weight = try allocator.alloc(u8, rows * row_bytes);
    defer allocator.free(weight);

    var prng = std.Random.DefaultPrng.init(0x9e3a);
    const rand = prng.random();
    for (0..rows) |r| {
        const row = weight[r * row_bytes ..][0..row_bytes];
        var at: usize = 0;
        while (at < row_bytes) : (at += 34) {
            // A plausible scale rather than random bits, so a wild exponent cannot swamp the
            // comparison and hide a real disagreement.
            const scale: f16 = @floatCast(0.002 + 0.01 * rand.float(f32));
            std.mem.writeInt(u16, row[at..][0..2], @bitCast(scale), .little);
            rand.bytes(row[at + 2 ..][0..32]);
        }
    }

    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;

    const scratch = try allocator.alloc(f32, gemv_mod.scratchLen(&exec, cols));
    defer allocator.free(scratch);
    const zig_out = try allocator.alloc(f32, rows);
    defer allocator.free(zig_out);
    const gen_out = try allocator.alloc(f32, rows);
    defer allocator.free(gen_out);

    try gemv_mod.gemv(&.{}, zig_out, weight, .q8_0, rows, cols, x, scratch);

    try std.testing.expect(gemv_mod.generated(&exec));
    try gemv_mod.gemv(&exec, gen_out, weight, .q8_0, rows, cols, x, scratch);

    // NOT equality. The generated kernel splits its accumulator, which reassociates the f32
    // sum, so the two agree to rounding rather than to the bit. That is the same latitude any
    // vectorised sum takes, and it is why the generated function carries `vulcan.fast_math`.
    //
    // The bound is on the RELATIVE difference against the size of the terms being summed, not
    // against the result. Sixteen block terms of order one can cancel down to a result of
    // 0.05, and dividing by that turns an ordinary last-bit disagreement into 1e-5. Measuring
    // it against the scale of the sum is what the arithmetic actually promises.
    var scale: f32 = 0;
    for (zig_out) |want| scale = @max(scale, @abs(want));
    try std.testing.expect(scale > 0);

    var worst: f32 = 0;
    for (zig_out, gen_out) |want, got| worst = @max(worst, @abs(want - got));
    if (worst / scale > 1e-6) {
        std.debug.print("worst {d} against a scale of {d}\n", .{ worst, scale });
        return error.TestUnexpectedResult;
    }
}

test "a q8_0 batch on the CPU backend runs the host kernel by default and the engine when host_batch is off" {
    const a = std.testing.allocator;
    var compute = jit_mod.Compute.initNamed(a, "cpu", 0) catch |err| switch (err) {
        error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
        else => |e| return e,
    };
    defer compute.deinit();
    const exec: Context = .{ .compute = &compute };

    const rows = 64;
    const cols = 512;
    const width = 2;
    const row_bytes = @as(usize, @intCast(try augur_weights.quant.rowBytes(.q8_0, cols)));
    const weight = try a.alloc(u8, rows * row_bytes);
    defer a.free(weight);
    var prng = std.Random.DefaultPrng.init(0x4b17);
    const rand = prng.random();
    for (0..rows) |r| {
        const row = weight[r * row_bytes ..][0..row_bytes];
        var at: usize = 0;
        while (at < row_bytes) : (at += 34) {
            const scale: f16 = @floatCast(0.002 + 0.01 * rand.float(f32));
            std.mem.writeInt(u16, row[at..][0..2], @bitCast(scale), .little);
            rand.bytes(row[at + 2 ..][0..32]);
        }
    }
    var xs: [width][cols]f32 = undefined;
    var views: [width][]const f32 = undefined;
    for (&xs, &views) |*x, *view| {
        for (x) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
        view.* = x;
    }

    const scratch_row = try a.alloc(f32, gemv_mod.scratchLen(&exec, cols));
    defer a.free(scratch_row);
    var host: [width][rows]f32 = undefined;
    var engine: [width][rows]f32 = undefined;
    for (&host, views) |*out, x| try gemv_mod.gemv(&.{}, out, weight, .q8_0, rows, cols, x, scratch_row);
    for (&engine, views) |*out, x| try gemv_mod.gemv(&exec, out, weight, .q8_0, rows, cols, x, scratch_row);

    var scratch = try gemv_mod.BatchScratch.alloc(a, &exec, width, cols);
    defer scratch.free(a);
    var outs: [width][rows]f32 = undefined;
    var out_views: [width][]f32 = undefined;
    for (&outs, &out_views) |*out, *view| view.* = out;

    @memset(std.mem.sliceAsBytes(scratch.quant), 0);
    try gemv_mod.gemvBatch(&exec, &out_views, weight, .q8_0, rows, cols, &views, scratch);
    for (host, outs) |want, got| try std.testing.expectEqualSlices(f32, &want, &got);
    try std.testing.expect(!std.mem.allEqual(u8, std.mem.sliceAsBytes(scratch.quant), 0));

    scratch.options = .{ .host_batch = false };
    @memset(std.mem.sliceAsBytes(scratch.quant), 0);
    try gemv_mod.gemvBatch(&exec, &out_views, weight, .q8_0, rows, cols, &views, scratch);
    for (engine, outs) |want, got| try std.testing.expectEqualSlices(f32, &want, &got);
    try std.testing.expect(std.mem.allEqual(u8, std.mem.sliceAsBytes(scratch.quant), 0));
}

test "NVIDIA: split Q8 projection preserves device and CPU rows across uneven chunk boundaries" {
    try @import("card_test.zig").need();
    const a = std.testing.allocator;
    var engine = try jit_mod.Compute.initNamed(a, "nvidia", 0);
    defer engine.deinit();
    const pool = try pool_mod.Pool.init(a, 3);
    defer pool.deinit(a);
    const exec: Context = .{ .compute = &engine, .pool = pool, .ways = pool.slots() };

    const cols = 4096;
    const rows = [_]usize{ 1536, 37, 13, 16 };
    var shapes: [rows.len][2]u64 = undefined;
    var matrices: [rows.len]Tensor = undefined;
    var outs: [rows.len][]f32 = undefined;
    const total = 1536 + 37 + 13 + 16;
    const bytes = try a.alloc(u8, total * (cols / 32 * 34));
    defer a.free(bytes);
    var actual: [total]f32 = undefined;
    var expected: [total]f32 = undefined;
    var x: [cols]f32 = undefined;
    var scratch: [cols]f32 = undefined;
    var rand = std.Random.DefaultPrng.init(1948);
    gemv_mod.sowBlockScales(bytes, 34, rand.random());
    for (&x) |*v| v.* = rand.random().float(f32) - 0.5;
    const stride = cols / 32 * 34;
    var base: usize = 0;
    for (rows, 0..) |n, i| {
        shapes[i] = .{ n, cols };
        matrices[i] = .{ .name = "q8", .dims = &shapes[i], .quant = .q8_0, .data = bytes[base * stride ..][0 .. n * stride] };
        outs[i] = actual[base..][0..n];
        try gemv_mod.gemvTensor(&exec, expected[base..][0..n], matrices[i], &x, &scratch);
        base += n;
    }
    try std.testing.expect(try gemv_mod.projectSplit(&exec, &outs, &matrices, &x));
    try std.testing.expectEqualSlices(f32, &expected, &actual);
    var second: [cols]f32 = undefined;
    for (&second) |*v| v.* = rand.random().float(f32) - 0.5;
    var second_expected: [total]f32 = undefined;
    var second_actual: [total]f32 = undefined;
    var second_outs: [rows.len][]f32 = undefined;
    base = 0;
    for (rows, 0..) |n, i| {
        second_outs[i] = second_actual[base..][0..n];
        try gemv_mod.gemvTensor(&exec, second_expected[base..][0..n], matrices[i], &second, &scratch);
        base += n;
    }
    @memset(&actual, 0);
    try std.testing.expect(try gemv_mod.projectSplitBatch(&exec, 2, .{ &outs, &second_outs }, &matrices, .{ &x, &second }));
    try std.testing.expectEqualSlices(f32, &expected, &actual);
    try std.testing.expectEqualSlices(f32, &second_expected, &second_actual);
    second_outs[1] = second_outs[1][1..];
    try std.testing.expectError(error.Malformed, gemv_mod.projectSplitBatch(&exec, 2, .{ &outs, &second_outs }, &matrices, .{ &x, &second }));
    matrices[2].data = matrices[2].data[1..];
    try std.testing.expectError(error.Malformed, gemv_mod.projectSplit(&exec, &outs, &matrices, &x));
    matrices[2].quant = .f32;
    try std.testing.expect(!try gemv_mod.projectSplit(&exec, &outs, &matrices, &x));
}

test "the kernel switches default to the host batch on and the integer Q6_K kernel off" {
    const options = gemv_mod.Options{};
    try std.testing.expect(options.host_batch);
    try std.testing.expect(!options.q6_integer);
}
