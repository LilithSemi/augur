//! The part of the model that one device holds, when several devices run it in turn.
const std = @import("std");
const Sublayer = @import("../NemoConfig.zig").Sublayer;

pub const max_parts = 8;

pub const Range = struct {
    from: usize = 0,
    to: usize = 0,

    pub fn len(self: Range) usize {
        return self.to - self.from;
    }
    pub fn has(self: Range, i: usize) bool {
        return i >= self.from and i < self.to;
    }
};

/// A device and how many sublayers it takes. The next cut goes on after them.
pub const Cut = struct { ordinal: u32 = 0, sublayers: usize };

pub const Share = struct {
    /// Positions in the pattern of sublayers.
    steps: Range,
    gdp: Range,
    moe: Range,
    dense: Range,
    sparse: Range,
    /// Whether it has the output head and the drafting head too.
    last: bool,

    pub const whole: Share = .first(32, 28);

    /// Everything but the later GDP and MoE layers, for tests of a small plan.
    pub fn first(gdp: usize, moe: usize) Share {
        return .{ .steps = .{ .to = 72 }, .gdp = .{ .to = gdp }, .moe = .{ .to = moe }, .dense = .{ .to = 4 }, .sparse = .{ .to = 8 }, .last = true };
    }

    fn of(pattern: []const Sublayer, steps: Range) Share {
        var self: Share = .{ .steps = steps, .gdp = .{}, .moe = .{}, .dense = .{}, .sparse = .{}, .last = steps.to == pattern.len };
        for (pattern[0..steps.to], 0..) |kind, i| {
            const range = switch (kind) {
                .gdp => &self.gdp,
                .moe => &self.moe,
                .dense => &self.dense,
                .sparse_attn => &self.sparse,
            };
            range.to += 1;
            if (i < steps.from) range.from += 1;
        }
        return self;
    }
};

/// Gives each cut its share. A device needs a GDP layer and an MoE or dense layer, and a mixer
/// stays with the MoE or dense layer after it.
pub fn split(pattern: []const Sublayer, cuts: []const Cut, out: []Share) error{BadSplit}![]Share {
    if (cuts.len == 0 or cuts.len > out.len) return error.BadSplit;
    var from: usize = 0;
    for (cuts, out[0..cuts.len]) |cut, *share| {
        if (cut.sublayers > pattern.len - from) return error.BadSplit;
        const to = from + cut.sublayers;
        if (to < pattern.len and (pattern[to] == .moe or pattern[to] == .dense)) return error.BadSplit;
        share.* = .of(pattern, .{ .from = from, .to = to });
        if (share.gdp.len() == 0 or share.moe.len() + share.dense.len() == 0) return error.BadSplit;
        from = to;
    }
    if (from != pattern.len) return error.BadSplit;
    return out[0..cuts.len];
}

/// Reads cuts like `0:36,1:36`, each a device and its number of sublayers.
pub fn parse(text: []const u8, out: []Cut) error{BadSplit}![]Cut {
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |item| : (n += 1) {
        const at = std.mem.indexOfScalar(u8, item, ':') orelse return error.BadSplit;
        if (n == out.len) return error.BadSplit;
        out[n] = .{
            .ordinal = std.fmt.parseInt(u32, item[0..at], 10) catch return error.BadSplit,
            .sublayers = std.fmt.parseInt(usize, item[at + 1 ..], 10) catch return error.BadSplit,
        };
    }
    return out[0..n];
}

const nemo = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
fn kinds() [nemo.len]Sublayer {
    var out: [nemo.len]Sublayer = undefined;
    for (nemo, &out) |letter, *kind| kind.* = switch (letter) {
        'M' => .gdp,
        'E' => .moe,
        '-' => .dense,
        else => .sparse_attn,
    };
    return out;
}

test "shares cover every layer of the model once" {
    const pattern = kinds();
    var out: [max_parts]Share = undefined;
    try std.testing.expectEqualDeep(Share.whole, (try split(&pattern, &.{.{ .sublayers = 72 }}, &out))[0]);
    for (1..72) |at| {
        const shares = split(&pattern, &.{ .{ .sublayers = at }, .{ .sublayers = 72 - at } }, &out) catch |err| {
            try std.testing.expectEqual(error.BadSplit, err);
            continue;
        };
        try std.testing.expect(pattern[at] == .gdp or pattern[at] == .sparse_attn);
        inline for (.{ "steps", "gdp", "moe", "dense", "sparse" }) |name| {
            try std.testing.expectEqual(0, @field(shares[0], name).from);
            try std.testing.expectEqual(@field(shares[0], name).to, @field(shares[1], name).from);
            try std.testing.expectEqual(@field(Share.whole, name).to, @field(shares[1], name).to);
        }
        try std.testing.expect(!shares[0].last and shares[1].last);
    }
}

test "a split keeps a mixer with its experts and uses every sublayer" {
    const pattern = kinds();
    var out: [2]Share = undefined;
    const bad = [_][]const Cut{
        &.{},
        &.{.{ .sublayers = 71 }},
        &.{.{ .sublayers = 73 }},
        &.{ .{ .sublayers = 0 }, .{ .sublayers = 72 } },
        &.{ .{ .sublayers = 1 }, .{ .sublayers = 71 } },
        &.{ .{ .sublayers = 6 }, .{ .sublayers = 66 } },
        &.{ .{ .sublayers = 7 }, .{ .sublayers = 64 } },
        &.{ .{ .sublayers = 2 }, .{ .sublayers = 2 }, .{ .sublayers = 68 } },
    };
    for (bad) |cuts| try std.testing.expectError(error.BadSplit, split(&pattern, cuts, &out));
    const half = try split(&pattern, &.{ .{ .sublayers = 5 }, .{ .sublayers = 67 } }, &out);
    try std.testing.expectEqual(3, half[0].gdp.len());
    try std.testing.expectEqual(2, half[0].dense.len());
    try std.testing.expectEqual(0, half[0].sparse.len());
}

test "cuts are read from text" {
    var out: [2]Cut = undefined;
    try std.testing.expectEqualDeep(&[_]Cut{ .{ .ordinal = 0, .sublayers = 36 }, .{ .ordinal = 2, .sublayers = 36 } }, try parse("0:36,2:36", &out));
    for ([_][]const u8{ "", "36", "0:", ":36", "0:36,", "0:a", "-1:36", "0:1,0:1,0:70" }) |text| try std.testing.expectError(error.BadSplit, parse(text, &out));
}
