const std = @import("std");
const g = @import("gdp_ir.zig");
pub const Slots = struct {
    ids: [4]u32 = .{ 0, 1, 2, 3 },
    pending: usize = 0,
    pinned: bool = false,
    pub fn pin(s: *Slots) void {
        s.pinned = true;
    }
    pub fn begin(s: *Slots, n: usize, layer: usize) ![4]u32 {
        if (s.pending != 0 or n == 0 or n > g.width or layer >= 32) return error.BadWindow;
        var out: [4]u32 = undefined;
        for (&out, s.ids) |*o, i| o.* = @intCast((layer * 4 + i) * g.version);
        s.pending = if (n > g.window_banks) 1 else n;
        return out;
    }
    pub fn keep(s: *Slots, k: usize) !void {
        if (s.pending == 0 or k > s.pending) return error.BadPrefix;
        if (k != 0) {
            std.mem.swap(u32, &s.ids[0], &s.ids[k]);
            if (s.pinned) {
                std.mem.swap(u32, &s.ids[3], &s.ids[k]);
                s.pinned = false;
            }
        }
        s.pending = 0;
    }
};

test "Nemo resident commit preserves rejected banks" {
    var s = Slots{};
    const first = try s.begin(2, 1);
    try std.testing.expectError(error.BadWindow, s.begin(1, 1));
    try std.testing.expectError(error.BadPrefix, s.keep(3));
    try s.keep(1);
    const next = try s.begin(2, 1);
    try std.testing.expectEqual(first[1], next[0]);
    try std.testing.expectEqual(first[2], next[2]);
    try s.keep(0);
    try std.testing.expectEqual(next, try s.begin(2, 1));
}

test "Nemo resident keeps a turn mark through many accepted and rejected offers" {
    var bank = Slots{};
    _ = try bank.begin(1, 2);
    try bank.keep(1);
    bank.pin();
    const saved = bank;
    for (0..2) |_| {
        bank = saved;
        for (0..64) |i| {
            const ids = try bank.begin(2, 2);
            const pinned = (8 + saved.ids[0]) * g.version;
            try std.testing.expect(ids[1] != pinned and ids[2] != pinned);
            try bank.keep(1 + i % 2);
        }
    }
}

test "Nemo resident prefill keeps only the final bank and protects a pinned mark" {
    var s = Slots{};
    s.pin();
    const first = try s.begin(g.width, 0);
    try std.testing.expectError(error.BadPrefix, s.keep(2));
    try s.keep(1);
    const second = try s.begin(g.width, 0);
    try std.testing.expectEqual(first[1], second[0]);
    try std.testing.expectEqual(first[0], second[3]);
    try s.keep(1);
}

test "Nemo resident prefill block of any length keeps one bank" {
    var s = Slots{};
    for (3..g.width + 1) |n| {
        const bases = try s.begin(n, 0);
        try std.testing.expectError(error.BadPrefix, s.keep(2));
        try s.keep(1);
        try std.testing.expectEqual(bases[1], s.ids[0] * g.version);
    }
}
