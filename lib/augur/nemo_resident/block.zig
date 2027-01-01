const std = @import("std");
const a = @import("anvil");
const nv = a.nvidia;
const g = @import("gdp_ir.zig");
const L = g.Long;
const R = @import("resident.zig");
const mx = @import("../mxfp4_int.zig");
const Model = @import("../nemo_loader.zig").NemoModel;
const now = @import("../profile.zig").now;
pub const extra_bytes = 4 * L.size + 2 * L.slab * L.expert_bytes;
const Span = struct {
    lo: usize = std.math.maxInt(usize),
    hi: usize = 0,
    pin: ?nv.Registration = null,
};
const Batch = struct {
    start: usize,
    count: usize = 0,
    tiles: usize = 0,
    sources: [4 * L.slab]nv.HostSlice = undefined,
};
pub const Block = struct {
    products: R.Products,
    arena: std.heap.ArenaAllocator,
    work: a.Buffer(u32),
    slabs: [2]a.Buffer(u8),
    pins: [4]Span = @splat(.{}),
    views: [][512][4]nv.HostSlice = undefined,
    packet: []f32 = undefined,
    host: []u32 = undefined,
    batches: [512 / L.slab]Batch = undefined,
    bytes: u64 = 0,
    primed: bool = false,
    registered: bool = false,
    warmer: ?std.Thread = null,
    cancel: std.atomic.Value(bool) = .init(false),
    warmed: std.atomic.Value(usize) = .init(0),
    next: usize = 0,

    pub fn startWarmup(self: *Block, model: *const Model) !void {
        self.cancel.store(false, .release);
        self.warmed.store(0, .release);
        self.next = 0;
        try self.discover(model);
        self.warmer = try std.Thread.spawn(.{}, touch, .{self});
    }

    // Touch at most 16 MiB per interval, about 2 GiB/s per model.
    fn touch(self: *Block) void {
        const page = std.heap.pageSize();
        for (&self.pins, 0..) |*span, i| {
            var addr = span.lo;
            while (addr < span.hi) {
                const begin = now();
                const end = @min(span.hi, addr + (16 << 20));
                while (addr < end) : (addr += page) {
                    if (self.cancel.load(.acquire)) return;
                    _ = @as(*const volatile u8, @ptrFromInt(addr)).*;
                }
                const elapsed = now() - begin;
                if (elapsed < 8_000_000) {
                    const ts = std.os.linux.timespec{ .sec = 0, .nsec = @intCast(8_000_000 - elapsed) };
                    _ = std.os.linux.nanosleep(&ts, null);
                }
            }
            self.warmed.store(i + 1, .release);
        }
    }

    pub fn join(self: *Block) void {
        self.cancel.store(true, .release);
        if (self.warmer) |thread| thread.join();
        self.warmer = null;
    }

    // Only the session owner can pin or publish these mappings.
    pub fn idle(self: *Block) !bool {
        return self.advance(pinSpan);
    }

    fn pinSpan(self: *Block, span: *Span) !void {
        span.pin = try nv.Registration.init(self.products.session, @as([*]const u8, @ptrFromInt(span.lo))[0 .. span.hi - span.lo]);
    }

    fn advance(self: *Block, comptime pin: fn (*Block, *Span) anyerror!void) !bool {
        if (self.registered or self.warmer == null) return false;
        const limit = self.warmed.load(.acquire);
        while (self.next < limit) {
            const span = &self.pins[self.next];
            self.next += 1;
            if (span.hi == 0) continue;
            try pin(self, span);
            break;
        }
        if (self.next == self.pins.len) {
            self.join();
            try self.publish();
            return false;
        }
        return true;
    }

    pub fn create(alloc: std.mem.Allocator, p: *R.Plan) !*Block {
        const session = p.session;
        const self = try alloc.create(Block);
        errdefer alloc.destroy(self);
        var work = try session.createBuffer(u32, L.size, .device_local);
        errdefer work.deinit(session) catch {};
        var slabs: [2]a.Buffer(u8) = undefined;
        var made: usize = 0;
        errdefer for (slabs[0..made]) |*slab| slab.deinit(session) catch {};
        for (&slabs) |*slab| {
            slab.* = try session.createBuffer(u8, L.expert_bytes * L.slab, .device_local);
            made += 1;
        }
        self.* = .{ .products = try R.Products.init(p, alloc), .arena = .init(alloc), .work = work, .slabs = slabs };
        errdefer self.products.deinit();
        errdefer self.arena.deinit();
        const arena = self.arena.allocator();
        self.views = try arena.alloc([512][4]nv.HostSlice, 28);
        self.packet = try arena.alloc(f32, L.maximum * 788);
        self.host = try arena.alloc(u32, L.input + L.max_tiles * 32 * 216);
        @memset(self.host, 0);
        @memcpy(self.host[0..256], std.mem.bytesAsSlice(u32, std.mem.asBytes(&mx.scales)));
        return self;
    }
    fn discover(self: *Block, model: *const Model) !void {
        const shards = model.store.shards;
        if (shards.len > self.pins.len) return error.Shape;
        for (self.views, 0..) |*layer, slot| for (layer, 0..) |*expert, id| {
            const up = try model.expert(slot, id, .w1);
            const down = try model.expert(slot, id, .w2);
            for (expert, [_][]const u8{ up.w.data, up.scale.data, down.w.data, down.scale.data }, 0..) |*src, v, j| {
                if (v.len != if (j % 2 == 0) @as(usize, 4096 * 768 / 2) else 4096 * 768 / 32) return error.Shape;
                const addr = @intFromPtr(v.ptr);
                for (shards, 0..) |sh, i| {
                    const base = @intFromPtr(sh.mapping.ptr);
                    if (addr < base or addr + v.len > base + sh.mapping.len) continue;
                    const span = &self.pins[i];
                    span.lo = @min(span.lo, std.mem.alignBackward(usize, addr, std.heap.pageSize()));
                    span.hi = @max(span.hi, std.mem.alignForward(usize, addr + v.len, std.heap.pageSize()));
                    src.* = .{ .registration = undefined, .bytes = v };
                    break;
                } else return error.UnmappedExpert;
            }
        };
    }
    fn publish(self: *Block) !void {
        for (self.views) |*layer| for (layer) |*expert| for (expert) |*src| {
            const addr = @intFromPtr(src.bytes.ptr);
            for (&self.pins) |*span| {
                if (addr < span.lo or addr + src.bytes.len > span.hi) continue;
                src.registration = &span.pin.?;
                break;
            } else return error.UnmappedExpert;
        };
        self.registered = true;
    }
    pub fn cancelRegistration(self: *Block) void {
        self.join();
        self.unpin();
        self.registered = false;
        self.next = 0;
        self.warmed.store(0, .release);
    }
    fn unpin(self: *Block) void {
        for (&self.pins) |*span| if (span.pin) |*reg| {
            reg.deinit();
            span.pin = null;
        };
    }
    pub fn destroy(self: *Block, alloc: std.mem.Allocator) void {
        const session = self.products.session;
        self.join();
        self.unpin();
        self.products.deinit();
        for (&self.slabs) |*b| b.deinit(session) catch unreachable;
        self.work.deinit(session) catch unreachable;
        self.arena.deinit();
        alloc.destroy(self);
    }
    pub fn move(self: *Block, p: *R.Plan, save: bool, at: usize, from: usize, len: usize) !void {
        const fence = try p.session.enqueueTransfer(.{ .copy = .{
            .source = if (save) p.work.raw else self.work.raw,
            .destination = if (save) self.work.raw else p.work.raw,
            .source_offset = 4 * (if (save) from else at),
            .destination_offset = 4 * (if (save) at else from),
            .byte_count = 4 * len,
        } });
        try fence.wait(p.session);
    }
    pub fn gather(self: *Block, p: *R.Plan, first: usize, n: usize) !void {
        const v = [_]u32{ 0, @intCast(first), 0, 0, 0 };
        var aa: [8]a.Argument = undefined;
        aa[0] = p.work.argument();
        aa[1] = self.work.argument();
        aa[2] = self.work.argument();
        for (aa[3..], &v) |*arg, *val| arg.* = a.Argument.value(u32, val);
        const grid = [_]a.Launch{.{ .kernel = &self.products.kernels[@backingInt(L.Op.gather)], .grid = try a.Dim3.init(24, @intCast(n), 1), .arguments = &aa }};
        try p.session.submitAlongside(&grid, null);
    }
    pub fn prove(self: *Block, p: *R.Plan) !void {
        try self.products.prove(p);
        try self.work.upload(p.session, 0, self.host[0..L.input]);
        self.batches[0] = .{ .start = 0, .count = 1, .tiles = 1 };
        try self.math(0);
        try self.gather(p, 0, 1);
    }
    fn math(self: *Block, i: usize) !void {
        const b = &self.batches[i];
        const v = [_]u32{ 0, @intCast(b.start), 0, 0, 0 };
        var aa: [8]a.Argument = undefined;
        aa[0] = self.work.argument();
        aa[1] = self.slabs[i % 2].argument();
        aa[2] = self.work.argument();
        for (aa[3..], &v) |*arg, *val| arg.* = a.Argument.value(u32, val);
        var grids: [4]a.Launch = undefined;
        for (&grids, [_]L.Op{ .unpack, .up, .activate, .down }, [_]u32{ 12288, 512, 128, 96 }, [_]usize{ 2 * b.count, b.tiles, 32 * b.tiles, b.tiles }) |*grid, op, x, y| {
            grid.* = .{ .kernel = &self.products.kernels[@backingInt(op)], .grid = try a.Dim3.init(x, @intCast(y), 1), .arguments = &aa };
        }
        try self.products.session.submitAlongside(&grids, null);
    }
    fn submit(self: *Block, i: usize) !nv.CopyCompletion {
        const b = &self.batches[i];
        self.bytes += b.count * L.expert_bytes;
        return nv.uploadRegistered(self.products.session, self.slabs[i % 2], b.sources[0 .. 4 * b.count]);
    }
    pub fn experts(self: *Block, k: *const mx.Kernels, slot: usize, n: usize) !void {
        var counts: [512]usize = @splat(0);
        var cursors: [512]usize = undefined;
        for (0..n) |t| {
            const packet = self.packet[t * 788 ..][0..788];
            for (packet[768..778], packet[778..]) |id, weight| {
                if (!(id >= 0 and id < 512 and @trunc(id) == id and weight >= 0 and weight <= 3.161)) return error.BadRoute;
                counts[@intFromFloat(id)] += 1;
            }
        }
        var unique: usize = 0;
        var tiles: usize = 0;
        for (counts, 0..) |c, id| {
            if (c == 0) continue;
            const b = &self.batches[unique / L.slab];
            if (unique % L.slab == 0) b.* = .{ .start = tiles };
            @memcpy(b.sources[b.count * 4 ..][0..4], &self.views[slot][id]);
            cursors[id] = tiles * 32;
            const amount = (c + 31) / 32;
            @memset(self.host[L.descriptors + tiles ..][0..amount], @intCast(b.count));
            tiles += amount;
            b.count += 1;
            b.tiles += amount;
            unique += 1;
        }
        for (0..n) |t| {
            const packet = self.packet[t * 788 ..][0..788];
            var q: [768]i8 = undefined;
            var scales: [24]f32 = undefined;
            k.quantize.call(packet.ptr, &q, &scales, 24, &mx.swap);
            for (packet[768..778], packet[778..], 0..) |id, weight, j| {
                const ptr = &cursors[@intFromFloat(id)];
                const pos = ptr.*;
                ptr.* += 1;
                const at = L.routes + 20 * t + 2 * j;
                self.host[at] = @intCast(pos * 768);
                self.host[at + 1] = @bitCast(weight);
                const base = L.input + pos / 32 * 32 * 216;
                for (0..24) |b| {
                    const a_block = (pos % 32 / 16 * 24 + b);
                    for (0..8) |plane| {
                        const ix = a_block * 128 + (pos % 8 * 4 + plane % 4) * 4 + pos % 16 / 8 + 2 * (plane / 4);
                        self.host[base + ix] = @bitCast(q[b * 32 + 4 * plane ..][0..4].*);
                    }
                    self.host[base + 32 * 24 * 8 + a_block * 16 + pos % 8 * 2 + pos % 16 / 8] = @bitCast(scales[b]);
                }
            }
        }
        try self.work.upload(self.products.session, 0, self.host[0 .. L.input + tiles * 32 * 216]);
        const len = (unique + L.slab - 1) / L.slab;
        var pending: ?nv.CopyCompletion = try self.submit(0);
        defer if (pending) |done| done.wait() catch {};
        for (0..len) |i| {
            const done = pending.?;
            pending = null;
            try done.wait();
            if (self.primed and i + 1 < len) pending = try self.submit(i + 1);
            try self.math(i);
            if (!self.primed) {
                self.primed = true;
                if (i + 1 < len) pending = try self.submit(i + 1);
            }
        }
    }
};

test "Nemo resident page warmer publishes complete shards and can be cancelled" {
    var b = Block{ .products = undefined, .arena = undefined, .work = undefined, .slabs = undefined };
    const pages = try std.heap.page_allocator.alloc(u8, 2 * std.heap.pageSize());
    defer std.heap.page_allocator.free(pages);
    @memset(pages, 42);
    b.pins[0] = .{ .lo = @intFromPtr(pages.ptr), .hi = @intFromPtr(pages.ptr) + pages.len };
    b.warmer = try std.Thread.spawn(.{}, Block.touch, .{&b});
    b.warmer.?.join();
    b.warmer = null;
    try std.testing.expectEqual(b.pins.len, b.warmed.load(.acquire));
    try std.testing.expect(!b.registered);
    b.cancelRegistration();
    b.warmed.store(0, .release);
    b.warmer = try std.Thread.spawn(.{}, Block.touch, .{&b});
    b.cancelRegistration();
    try std.testing.expectEqual(0, b.warmed.load(.acquire));
    try std.testing.expect(!try b.idle());
}

test "Nemo resident idle pins at most one ready shard and never publishes a partial table" {
    const Probe = struct {
        fn pin(b: *Block, span: *Span) !void {
            if (span == &b.pins[2]) return error.PinFailed;
            b.bytes += span.hi - span.lo;
        }
        fn done() void {}
    };
    var b = Block{ .products = undefined, .arena = undefined, .work = undefined, .slabs = undefined };
    b.pins[0] = .{ .lo = 0, .hi = 10 };
    b.pins[2] = .{ .lo = 10, .hi = 20 };
    b.warmer = try std.Thread.spawn(.{}, Probe.done, .{});
    defer b.cancelRegistration();
    try std.testing.expect(try b.advance(Probe.pin));
    try std.testing.expectEqual(0, b.next);
    b.warmed.store(4, .release);
    try std.testing.expect(try b.advance(Probe.pin));
    try std.testing.expectEqual(1, b.next);
    try std.testing.expectEqual(10, b.bytes);
    try std.testing.expectError(error.PinFailed, b.advance(Probe.pin));
    try std.testing.expect(!b.registered);
}
