//! Compare preallocated Anvil DMA buffers with the staged path used by decode.
const std = @import("std");
const anvil = @import("anvil");
const Buffer = anvil.Buffer(u8);
const Path = enum { h2d, d2h, upload, download };

fn once(session: anvil.Session, host: Buffer, gpu: Buffer, bytes: []u8, path: Path) !void {
    switch (path) {
        .h2d, .d2h => {
            const fence = try session.enqueueTransfer(.{ .copy = .{
                .source = if (path == .h2d) host.raw else gpu.raw,
                .destination = if (path == .h2d) gpu.raw else host.raw,
                .source_offset = 0,
                .destination_offset = 0,
                .byte_count = bytes.len,
            } });
            try fence.wait(session);
        },
        .upload => try gpu.upload(session, 0, bytes),
        .download => try gpu.download(session, 0, bytes),
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    var device = try anvil.createDevice(a, .nvidia, 0);
    defer device.deinit();
    var session = try device.createSession(a, try anvil.TenantId.init(1));
    defer session.deinit();
    const size = 16 * 1024 * 1024;
    var host = try session.createBuffer(u8, size, .host_visible);
    defer host.deinit(session) catch unreachable;
    var gpu = try session.createBuffer(u8, size, .device_local);
    defer gpu.deinit(session) catch unreachable;
    const bytes = try a.alloc(u8, size);
    defer a.free(bytes);
    const expected = try a.alloc(u8, size);
    defer a.free(expected);
    var rng = std.Random.DefaultPrng.init(42);
    rng.random().bytes(expected);
    std.debug.print("Median synchronous Anvil transfer (five rounds), NVIDIA device 0\n", .{});
    for ([_]usize{ 4, 4608, 9216, 16384, 99584, 619520, 1048576, size }) |n| {
        const reps = std.math.clamp(64 * 1024 * 1024 / n, 8, 1000);
        std.debug.print("{d:8} B", .{n});
        for (std.enums.values(Path)) |path| {
            @memset(bytes[0..n], 0);
            try gpu.upload(session, 0, if (path == .h2d or path == .upload) bytes[0..n] else expected[0..n]);
            try host.upload(session, 0, if (path == .h2d) expected[0..n] else bytes[0..n]);
            if (path == .upload) @memcpy(bytes[0..n], expected[0..n]);
            try once(session, host, gpu, bytes[0..n], path);
            var samples: [5]f64 = undefined;
            for (&samples) |*sample| {
                const start = std.Io.Clock.Timestamp.now(init.io, .awake);
                for (0..reps) |_| try once(session, host, gpu, bytes[0..n], path);
                const elapsed = start.durationTo(std.Io.Clock.Timestamp.now(init.io, .awake)).raw.nanoseconds;
                sample.* = @as(f64, @floatFromInt(elapsed)) / @as(f64, @floatFromInt(reps));
            }
            if (path == .d2h) try host.download(session, 0, bytes[0..n]) else if (path != .download) {
                @memset(bytes[0..n], 0);
                try gpu.download(session, 0, bytes[0..n]);
            }
            if (!std.mem.eql(u8, bytes[0..n], expected[0..n])) return error.TransferMismatch;
            std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
            std.debug.print("  {s} {d:.2} us {d:.2} GB/s", .{ @tagName(path), samples[2] / 1000, @as(f64, @floatFromInt(n)) / samples[2] });
        }
        std.debug.print("\n", .{});
    }
}
