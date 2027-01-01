//! Linux decode benchmark. One Augur process keeps weights and GPU caches warm.
const std = @import("std");
const linux = std.os.linux;
const Mask = linux.cpu_set_t;
const bits = @bitSizeOf(usize);
const print = std.debug.print;
const eql = std.mem.eql;
const usage =
    \\zig run src/bench_decode.zig -- MODEL [--exe PATH] [--threads 64] [--cpus N] [--worker-cpus N] [--scope] [--phases] [--layer-times] [--region-ab] [--speculate] [--adaptive-draft] [--draft-margin N] [--greedy]
    \\  [--pairs 3] [--load 8|all|other] [--prompt TEXT] [--tokens 16] [--pack-experts] [--resident-down] [--resident-active] [--pack-local] [--bind-experts] [--cluster] [--adaptive-moe] [--warmup] [--resident] [--nvfp4] [--gpu-expert-rows N]
    \\
;

fn include(mask: *Mask, cpu: usize) void {
    mask[cpu / bits] |= @as(usize, 1) << @intCast(cpu % bits);
}

fn placement(io: std.Io, alloc: std.mem.Allocator) ![]usize {
    var allowed: Mask = undefined;
    if (linux.sched_getaffinity(0, @sizeOf(Mask), &allowed) != 0) return error.GetAffinity;
    const cpus = try alloc.alloc(usize, linux.CPU_COUNT(allowed));
    var nodes: std.ArrayList([]usize) = .empty;
    var dir = std.Io.Dir.openDir(.cwd(), io, "/sys/devices/system/node", .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return ordered(allowed, cpus),
        else => return err,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (!std.mem.startsWith(u8, entry.name, "node")) continue;
        _ = std.fmt.parseInt(usize, entry.name[4..], 10) catch continue;
        const list = try dir.readFileAlloc(io, try alloc.print("{s}/cpulist", .{entry.name}), alloc, .limited(65536));
        var ranges = std.mem.tokenizeAny(u8, list, ",\n");
        var group: std.ArrayList(usize) = .empty;
        while (ranges.next()) |range| {
            var ends = std.mem.splitScalar(u8, range, '-');
            const first = try std.fmt.parseInt(usize, ends.next().?, 10);
            const last = if (ends.next()) |end| try std.fmt.parseInt(usize, end, 10) else first;
            for (first..last + 1) |cpu| {
                if (cpu < allowed.len * bits and allowed[cpu / bits] & (@as(usize, 1) << @intCast(cpu % bits)) != 0)
                    try group.append(alloc, cpu);
            }
        }
        if (group.items.len != 0) try nodes.append(alloc, group.items);
    }
    var n: usize = 0;
    for (0..cpus.len) |i| {
        for (nodes.items) |group| {
            if (i < group.len) {
                cpus[n] = group[i];
                n += 1;
            }
        }
        if (n == cpus.len) break;
    }
    if (n != cpus.len) return ordered(allowed, cpus);
    return cpus;
}

fn ordered(allowed: Mask, cpus: []usize) []usize {
    var n: usize = 0;
    for (allowed, 0..) |word, i| {
        var remaining = word;
        while (remaining != 0) : (remaining &= remaining - 1) {
            cpus[n] = i * bits + @ctz(remaining);
            n += 1;
        }
    }
    return cpus;
}

const Load = struct {
    threads: []std.Thread,
    count: usize = 0,
    ready: std.atomic.Value(usize) = .init(0),
    done: std.atomic.Value(bool) = .init(false),

    fn spin(self: *Load) void {
        _ = self.ready.fetchAdd(1, .release);
        while (!self.done.load(.acquire)) std.atomic.spinLoopHint();
    }

    fn start(self: *Load, cpus: []const usize, mask: *const Mask) !void {
        if (self.count != 0) return;
        self.ready.store(0, .monotonic);
        self.done.store(false, .release);
        // New threads inherit the caller's affinity. Restore it after spawning.
        errdefer linux.sched_setaffinity(0, mask) catch {};
        for (self.threads, cpus[0..self.threads.len]) |*thread, cpu| {
            var one: Mask = @splat(0);
            include(&one, cpu);
            try linux.sched_setaffinity(0, &one);
            thread.* = try std.Thread.spawn(.{}, spin, .{self});
            self.count += 1;
        }
        try linux.sched_setaffinity(0, mask);
        while (self.ready.load(.acquire) != self.count) std.atomic.spinLoopHint();
    }

    fn stop(self: *Load) void {
        self.done.store(true, .release);
        for (self.threads[0..self.count]) |t| t.join();
        self.count = 0;
    }
};

fn median(values: []f64) f64 {
    std.mem.sort(f64, values, {}, std.sort.asc(f64));
    return (values[values.len / 2] + values[(values.len - 1) / 2]) * 0.5;
}

fn deliveryRate(line: []const u8) !f64 {
    var fields = std.mem.tokenizeScalar(u8, line, ' ');
    if (!eql(u8, fields.next() orelse return error.BadRate, "delivery")) return error.BadRate;
    const rate = try std.fmt.parseFloat(f64, fields.next() orelse return error.BadRate);
    if (!std.math.isFinite(rate) or rate < 0 or !eql(u8, fields.next() orelse return error.BadRate, "t/s,")) return error.BadRate;
    return rate;
}

fn printDecodePhases(reader: *std.Io.Reader) !void {
    var in_decode = false;
    while (try reader.takeDelimiter('\n')) |line| {
        if (std.mem.startsWith(u8, line, "moe        ")) print("{s}\n", .{line});
        if (std.mem.startsWith(u8, line, "decode phase ")) in_decode = true;
        if (!in_decode) continue;
        print("{s}\n", .{line});
        if (std.mem.startsWith(u8, line, "measured ")) return;
    }
    return error.MissingProfile;
}

fn loadedRun(i: usize) bool {
    return i % 4 == 2 or i % 4 == 3;
}

const LoadPlacement = union(enum) {
    first: usize,
    all,
    other,

    fn select(self: LoadPlacement, cpus: []const usize, workers: usize) ![]const usize {
        if (workers > cpus.len) return error.InvalidCpuCount;
        return switch (self) {
            .first => |n| if (n <= cpus.len) cpus[0..n] else error.InvalidCpuCount,
            .all => cpus,
            .other => if (workers < cpus.len) cpus[workers..] else error.NoSeparateLoadCpus,
        };
    }
};

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.next();
    const model = args.next() orelse return print("{s}", .{usage});
    if (eql(u8, model, "--help")) return print("{s}", .{usage});
    var exe: []const u8 = "./zig-out/bin/augur";
    var prompt: []const u8 = "hello world";
    var threads: usize = 64;
    var tokens: usize = 16;
    var pairs: usize = 3;
    var speculate = false;
    var region_ab = false;
    var scope = false;
    var phases = false;
    var worker_count: ?usize = null;
    var requested_load: LoadPlacement = .{ .first = 8 };
    const available = try placement(io, a);
    var count = available.len;
    var cmd: std.ArrayList([]const u8) = .empty;
    while (args.next()) |arg| {
        if (eql(u8, arg, "--speculate") or eql(u8, arg, "--adaptive-draft") or eql(u8, arg, "--layer-times")) {
            speculate = true;
            try cmd.append(a, arg);
            continue;
        }
        if (eql(u8, arg, "--region-ab")) {
            region_ab = true;
            speculate = true;
            try cmd.append(a, arg);
            continue;
        }
        if (eql(u8, arg, "--greedy")) {
            try cmd.appendSlice(a, &.{ "--temp", "0" });
            continue;
        }
        if (eql(u8, arg, "--phases")) {
            phases = true;
            continue;
        }
        if (eql(u8, arg, "--scope")) {
            scope = true;
            continue;
        }
        if (eql(u8, arg, "--adaptive-moe") or eql(u8, arg, "--warmup") or eql(u8, arg, "--cluster") or eql(u8, arg, "--pack-local") or eql(u8, arg, "--bind-experts") or eql(u8, arg, "--nvfp4") or eql(u8, arg, "--pack-experts") or eql(u8, arg, "--resident-active") or eql(u8, arg, "--resident-down") or eql(u8, arg, "--resident")) {
            try cmd.append(a, arg);
            continue;
        }
        const value = args.next() orelse return error.MissingValue;
        if (eql(u8, arg, "--draft-margin")) {
            speculate = true;
            try cmd.appendSlice(a, &.{ arg, value });
            continue;
        }
        if (eql(u8, arg, "--gpu-expert-rows")) {
            try cmd.appendSlice(a, &.{ arg, value });
            continue;
        }
        if (eql(u8, arg, "--load") and eql(u8, value, "all")) {
            requested_load = .all;
            continue;
        }
        if (eql(u8, arg, "--load") and eql(u8, value, "other")) {
            requested_load = .other;
            continue;
        }
        if (eql(u8, arg, "--exe")) exe = value else if (eql(u8, arg, "--prompt")) prompt = value else {
            const n = try std.fmt.parseInt(u32, value, 10);
            if (n == 0) return error.InvalidCount;
            if (eql(u8, arg, "--threads")) {
                threads = n;
            } else if (eql(u8, arg, "--tokens")) {
                tokens = n;
            } else if (eql(u8, arg, "--pairs")) {
                pairs = n;
            } else if (eql(u8, arg, "--load")) {
                requested_load = .{ .first = n };
            } else if (eql(u8, arg, "--worker-cpus")) {
                worker_count = n;
            } else if (eql(u8, arg, "--cpus")) {
                count = n;
            } else return error.UnknownOption;
        }
    }
    const worker_cpus = worker_count orelse if (requested_load == .other) threads else count;
    if (count > available.len or threads > worker_cpus) return error.InvalidCpuCount;
    const cpus = available[0..count];
    const load_cpus = try requested_load.select(cpus, worker_cpus);
    var mask: Mask = @splat(0);
    for (cpus) |cpu| include(&mask, cpu);
    try cmd.insertSlice(a, 0, &.{ exe, "--model", model, "--compute", "nvidia", "--prompt", prompt });
    try cmd.appendSlice(a, &.{ "--seed", "42", "--chunk", "1", "--profile" });
    try cmd.appendSlice(a, &.{ "--threads", try a.print("{d}", .{threads}) });
    try cmd.appendSlice(a, &.{ "--tokens", try a.print("{d}", .{tokens}) });
    const runs = if (region_ab) 8 * pairs + 1 else 2 * pairs + 1;
    try cmd.appendSlice(a, &.{ "--repeat", try a.print("{d}", .{runs}) });
    if (scope) try cmd.append(a, "--scope");
    print("Augur CPUs {any}, load CPUs {any}, separate scope {}\n", .{ cpus[0..worker_cpus], load_cpus, scope });
    // The child inherits the narrower mask. Restore the full benchmark mask
    // before spawning any competing threads, including those on other nodes.
    var child_mask: Mask = @splat(0);
    for (cpus[0..worker_cpus]) |cpu| include(&child_mask, cpu);
    try linux.sched_setaffinity(0, &child_mask);
    var child = try std.process.spawn(io, .{ .argv = cmd.items, .stdout = .pipe });
    defer child.kill(io);
    try linux.sched_setaffinity(0, &mask);
    var workers = Load{ .threads = try a.alloc(std.Thread, load_cpus.len) };
    defer workers.stop();
    var buffer: [65536]u8 = undefined;
    var reader = child.stdout.?.readerStreaming(io, &buffer);
    const r = &reader.interface;
    const rates = [2][]f64{ try a.alloc(f64, pairs), try a.alloc(f64, pairs) };
    const delivery = [2][]f64{ try a.alloc(f64, pairs), try a.alloc(f64, pairs) };
    var reference: [32]u8 = undefined;
    for (0..runs) |i| {
        while (try r.takeDelimiter('\n')) |line| {
            if (std.mem.startsWith(u8, line, "prompt     ")) break;
            if (i == 0 or std.mem.startsWith(u8, line, "layer ") or std.mem.startsWith(u8, line, "projection ") or std.mem.startsWith(u8, line, "quant ") or std.mem.startsWith(u8, line, "region ") or std.mem.startsWith(u8, line, "detail ")) print("{s}\n", .{line});
        } else return error.MissingPrompt;
        const busy = if (region_ab) i != 0 and ((i - 1) / 4) % 2 == 0 else loadedRun(i);
        if (region_ab) {
            var buf: [128]u8 = undefined;
            const fd = linux.openat(linux.AT.FDCWD, "/proc/loadavg", .{}, 0);
            if (linux.errno(fd) != .SUCCESS) return error.LoadAverage;
            defer _ = linux.close(@intCast(fd));
            const len = linux.read(@intCast(fd), &buf, buf.len);
            if (len == 0 or len > buf.len) return error.LoadAverage;
            const load = buf[0..len];
            const mode = if (i == 0) "warmup" else switch (i % 4) {
                1, 3 => "control",
                2 => "fused",
                else => "static",
            };
            print("trial {d} {s} {s} {s}", .{ i, if (busy) "loaded" else "baseline", mode, load });
        }
        if (busy) try workers.start(load_cpus, &mask) else workers.stop();
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        var speed: ?f64 = null;
        var delivered: ?f64 = null;
        while (try r.takeDelimiter('\n')) |line| {
            if (std.mem.startsWith(u8, line, "prefill    ") and std.mem.endsWith(u8, line, " s")) break;
            hash.update(line);
            hash.update("\n");
        } else return error.MissingPrefill;
        const digest = hash.finalResult();
        if (i == 0) reference = digest else if (!eql(u8, &reference, &digest)) return error.OutputChanged;
        while (try r.takeDelimiter('\n')) |line| {
            if (std.mem.startsWith(u8, line, "single     ") or std.mem.startsWith(u8, line, "drafts     ") or std.mem.startsWith(u8, line, "step ms    ") or std.mem.startsWith(u8, line, "round ms  ") or std.mem.startsWith(u8, line, "attempt ") or std.mem.startsWith(u8, line, "detail ms ")) print("{s}\n", .{line});
            if (std.mem.startsWith(u8, line, "scheduler  ")) print("{s}\n", .{line});
            if (std.mem.startsWith(u8, line, "delivery   ")) {
                delivered = try deliveryRate(line);
                print("{s}\n", .{line});
            }
            if (!std.mem.startsWith(u8, line, "decode     ")) continue;
            if (std.mem.endsWith(u8, line, " t/s")) {
                var fields = std.mem.tokenizeScalar(u8, line, ' ');
                _ = fields.next();
                if (try std.fmt.parseInt(usize, fields.next() orelse return error.BadRate, 10) != tokens) {
                    print("{s}\nChoose a longer task with --prompt or reduce --tokens.\n", .{line});
                    return error.EarlyStop;
                }
                const start = std.mem.lastIndexOfScalar(u8, line[0 .. line.len - 4], ' ') orelse return error.BadRate;
                speed = try std.fmt.parseFloat(f64, line[start + 1 .. line.len - 4]);
            } else if (std.mem.indexOf(u8, line, "major faults") != null) {
                const rate = speed orelse return error.MissingRate;
                if (i != 0 and !region_ab) {
                    const pair = (i - 1) / 2;
                    rates[@intFromBool(busy)][pair] = rate;
                    delivery[@intFromBool(busy)][pair] = delivered orelse return error.MissingDelivery;
                }
                print("{s} {d:.2} t/s {s} {s}\n", .{ if (i == 0) "warmup" else if (busy) "loaded" else "baseline", rate, std.fmt.bytesToHex(digest[0..6], .lower), line });
                break;
            }
        } else return error.MissingProfile;
        if (phases) try printDecodePhases(r);
    }
    workers.stop();
    while (try r.takeDelimiter('\n')) |line| {
        if (std.mem.startsWith(u8, line, "layer ") or std.mem.startsWith(u8, line, "projection ") or std.mem.startsWith(u8, line, "quant ") or std.mem.startsWith(u8, line, "region ") or std.mem.startsWith(u8, line, "detail ")) print("{s}\n", .{line});
    }
    const term = try child.wait(io);
    if (term != .exited or term.exited != 0) return error.AugurFailed;
    if (region_ab) return;
    const normal = median(rates[0]);
    const busy = median(rates[1]);
    const quiet_delivery = median(delivery[0]);
    const busy_delivery = median(delivery[1]);
    print("Delivery median {d:.2} t/s baseline, {d:.2} t/s loaded, {d:.2} t/s slowest loaded run\n", .{ quiet_delivery, busy_delivery, delivery[1][0] });
    print("Slowest loaded {s} rate {d:.2} t/s\n", .{ if (speculate) "speculative decode" else "forward pass", rates[1][0] });
    print("Median {d:.2} t/s baseline, {d:.2} t/s loaded, {d:.1}% change\n", .{ normal, busy, 100 * (busy / normal - 1) });
}

test "counterbalance each pair and take the middle rates" {
    for ([_]bool{ false, false, true, true, false, false, true }, 0..) |expected, i| try std.testing.expectEqual(expected, loadedRun(i));
    var data = [_]f64{ 9, 4, 11, 7 };
    try std.testing.expectEqual(8.0, median(&data));
    try std.testing.expectEqual(7.0, median(data[0..3]));
}

test "delivery rate excludes step latency and count" {
    try std.testing.expectEqual(2.23, try deliveryRate("delivery   2.23 t/s, 640.29 ms worst step, 64/64 over 50 ms"));
    try std.testing.expectError(error.BadRate, deliveryRate("delivery   2.23 ms"));
    try std.testing.expectError(error.BadRate, deliveryRate("delivery   nan t/s,"));
}

test "separate load respects the full worker mask and NUMA order" {
    const cpus = [_]usize{ 32, 0, 64, 96, 33, 1, 65, 97 };
    const other: LoadPlacement = .other;
    try std.testing.expectEqualSlices(usize, cpus[4..], try other.select(&cpus, 4));
    try std.testing.expectError(error.NoSeparateLoadCpus, other.select(&cpus, cpus.len));
    try std.testing.expectError(error.InvalidCpuCount, other.select(&cpus, 9));
    const all: LoadPlacement = .all;
    try std.testing.expectEqualSlices(usize, &cpus, try all.select(&cpus, 4));
    const first: LoadPlacement = .{ .first = 3 };
    try std.testing.expectEqualSlices(usize, cpus[0..3], try first.select(&cpus, 4));
    try std.testing.expectError(error.InvalidCpuCount, first.select(cpus[0..2], 1));
}
