//! Linux host-memory policy for CPU weights and accelerator upload buffers.
const std = @import("std");
const linux = std.os.linux;
const page = std.heap.page_size_min;
const Mask = [16]usize;
const bits = @bitSizeOf(usize);
const capacity = bits * @typeInfo(Mask).array.len;

pub const Nodes = struct {
    mask: Mask = @splat(0),
    bind_rows: bool = false,

    pub fn allowed() ?Nodes {
        if (@import("builtin").os.tag != .linux) return null;
        var nodes = Nodes{};
        // MPOL_F_MEMS_ALLOWED reports the current cpuset, including sparse IDs.
        if (linux.syscall5(.get_mempolicy, 0, @intFromPtr(&nodes.mask), capacity, 0, 4) != 0 or nodes.count() == 0) return null;
        return nodes;
    }

    /// Intersect allowed memory nodes with the calling thread's CPU mask.
    /// Unknown or incomplete sysfs topology leaves the wider policy intact.
    pub fn forAffinity(self: Nodes) Nodes {
        if (@import("builtin").os.tag != .linux) return self;
        var cpus: linux.cpu_set_t = undefined;
        if (linux.sched_getaffinity(0, @sizeOf(linux.cpu_set_t), &cpus) != 0) return self;
        var result = Nodes{ .bind_rows = self.bind_rows };
        for (0..capacity) |id| {
            if (!self.contains(id)) continue;
            var path: [96]u8 = undefined;
            const name = std.fmt.bufPrintSentinel(&path, "/sys/devices/system/node/node{d}/cpulist", .{id}, 0) catch return self;
            const fd = linux.open(name, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
            if (linux.errno(fd) != .SUCCESS) return self;
            defer _ = linux.close(@intCast(fd));
            var data: [4096]u8 = undefined;
            const n = linux.read(@intCast(fd), &data, data.len);
            if (n == 0 or n >= data.len) return self;
            if (intersects(data[0..n], &cpus) orelse return self) result.add(id);
        }
        return if (result.count() == 0) self else result;
    }

    pub fn count(self: *const Nodes) usize {
        var n: usize = 0;
        for (self.mask) |word| n += @popCount(word);
        return n;
    }

    pub fn contains(self: *const Nodes, id: usize) bool {
        return id < capacity and (self.mask[id / bits] & (@as(usize, 1) << @intCast(id % bits))) != 0;
    }

    fn add(self: *Nodes, id: usize) void {
        self.mask[id / bits] |= @as(usize, 1) << @intCast(id % bits);
    }

    pub fn interleave(self: *const Nodes, bytes: []align(page) u8, move: bool) bool {
        return linux.syscall6(.mbind, @intFromPtr(bytes.ptr), bytes.len, 3, @intFromPtr(&self.mask), capacity, if (move) 2 else 0) == 0;
    }

    /// Use the device's preferred node without forcing allocation failure
    /// when the local memory controller is under pressure.
    pub fn prefer(self: *const Nodes, bytes: []align(page) u8, node: u32) bool {
        return self.place(bytes, node, 1);
    }

    /// MPOL_BIND limits allocation to the owning work group. Only expert
    /// stripes opt into it. Device staging always uses MPOL_PREFERRED.
    pub fn placeRows(self: *const Nodes, bytes: []align(page) u8, node: u32) bool {
        return self.place(bytes, node, if (self.bind_rows) 2 else 1);
    }

    fn place(self: *const Nodes, bytes: []align(page) u8, node: u32, policy: usize) bool {
        if (!self.contains(node)) return false;
        var local = Nodes{};
        local.add(node);
        return linux.syscall6(.mbind, @intFromPtr(bytes.ptr), bytes.len, policy, @intFromPtr(&local.mask), capacity, 0) == 0;
    }
};

/// Split a packed matrix on whole hardware tiles, even for unequal tails.
/// Multiple accelerators on the same NUMA node still get separate ranges.
pub fn tileRange(tiles: usize, targets: usize, index: usize) struct { start: usize, end: usize } {
    std.debug.assert(index < targets);
    const each = tiles / targets;
    const extra = tiles % targets;
    const start = each * index + @min(index, extra);
    return .{ .start = start, .end = start + each + @as(usize, @intFromBool(index < extra)) };
}

test "four targets receive disjoint whole tiles with at most one tile of skew" {
    for (0..130) |tiles| {
        var next: usize = 0;
        for (0..4) |i| {
            const range = tileRange(tiles, 4, i);
            try std.testing.expectEqual(next, range.start);
            try std.testing.expect(range.end - range.start >= tiles / 4 and range.end - range.start <= tiles / 4 + 1);
            next = range.end;
        }
        try std.testing.expectEqual(tiles, next);
    }
}

test "node selection honors sparse masks and unavailable targets" {
    var nodes = Nodes{};
    nodes.add(1);
    nodes.add(67);
    try std.testing.expectEqual(@as(usize, 2), nodes.count());
    try std.testing.expect(nodes.contains(67));
    try std.testing.expect(!nodes.contains(0));
    try std.testing.expect(!nodes.contains(capacity));
}

fn intersects(list: []const u8, cpus: *const linux.cpu_set_t) ?bool {
    var ranges = std.mem.tokenizeAny(u8, list, ", \t\r\n");
    while (ranges.next()) |range| {
        var ends = std.mem.splitScalar(u8, range, '-');
        const first = std.fmt.parseInt(usize, ends.next().?, 10) catch return null;
        const last = if (ends.next()) |end| std.fmt.parseInt(usize, end, 10) catch return null else first;
        if (first > last or ends.next() != null) return null;
        if (first >= cpus.len * bits) continue;
        for (first..@min(last, cpus.len * bits - 1) + 1) |cpu| {
            if (cpus[cpu / bits] & (@as(usize, 1) << @intCast(cpu % bits)) != 0) return true;
        }
    }
    return false;
}

test "CPU affinity handles noncontiguous nodes and crosses word boundaries" {
    var cpus: linux.cpu_set_t = @splat(0);
    cpus[1] = 1;
    try std.testing.expect(intersects("0-31,63-65\n", &cpus).?);
    try std.testing.expect(!intersects("0-63,65,97-127", &cpus).?);
    try std.testing.expect(intersects("127-64", &cpus) == null);
}
