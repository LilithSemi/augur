//! One layer's key and value cache for decoding.
//!
//! A decode step appends the new position's keys and values, then attends over everything
//! stored so far. The buffers are allocated once for the longest sequence the caller intends
//! to reach, because growing them during generation would move the memory an attention call
//! is reading.

const std = @import("std");

pub const Error = error{ Full, Malformed, OutOfMemory };

pub const KvCache = struct {
    /// `[max_seq, n_kv_heads, head_dim]`, in arrival order.
    k: []f32,
    v: []f32,
    /// Positions currently stored.
    len: usize,
    max_seq: usize,
    n_kv_heads: u32,
    head_dim: u32,

    pub fn alloc(
        allocator: std.mem.Allocator,
        max_seq: usize,
        n_kv_heads: u32,
        head_dim: u32,
    ) Error!KvCache {
        if (max_seq == 0 or n_kv_heads == 0 or head_dim == 0) return error.Malformed;
        const per_position = std.math.mul(usize, n_kv_heads, head_dim) catch
            return error.Malformed;
        const total = std.math.mul(usize, max_seq, per_position) catch return error.Malformed;

        const k = try allocator.alloc(f32, total);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, total);

        return .{
            .k = k,
            .v = v,
            .len = 0,
            .max_seq = max_seq,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
        };
    }

    pub fn free(self: KvCache, allocator: std.mem.Allocator) void {
        allocator.free(self.k);
        allocator.free(self.v);
    }

    /// Elements one position occupies.
    pub fn stride(self: KvCache) usize {
        return @as(usize, self.n_kv_heads) * @as(usize, self.head_dim);
    }

    /// Store one position's keys and values. Each is `[n_kv_heads, head_dim]`.
    pub fn append(self: *KvCache, new_k: []const f32, new_v: []const f32) Error!void {
        const span = self.stride();
        std.debug.assert(new_k.len == span);
        std.debug.assert(new_v.len == span);
        if (self.len >= self.max_seq) return error.Full;

        const at = self.len * span;
        @memcpy(self.k[at..][0..span], new_k);
        @memcpy(self.v[at..][0..span], new_v);
        self.len += 1;
    }

    /// The stored keys, shaped `[len, n_kv_heads, head_dim]`, ready for an attention call.
    pub fn keys(self: KvCache) []const f32 {
        return self.k[0 .. self.len * self.stride()];
    }

    pub fn values(self: KvCache) []const f32 {
        return self.v[0 .. self.len * self.stride()];
    }

    /// Forget everything, keeping the allocation for the next sequence.
    pub fn reset(self: *KvCache) void {
        self.len = 0;
    }
};

const testing = std.testing;

test "a cache stores positions in arrival order" {
    var cache = try KvCache.alloc(testing.allocator, 4, 2, 3);
    defer cache.free(testing.allocator);

    try testing.expectEqual(@as(usize, 6), cache.stride());
    try testing.expectEqual(@as(usize, 0), cache.len);
    try testing.expectEqual(@as(usize, 0), cache.keys().len);

    try cache.append(&.{ 1, 2, 3, 4, 5, 6 }, &.{ 7, 8, 9, 10, 11, 12 });
    try cache.append(&.{ 13, 14, 15, 16, 17, 18 }, &.{ 19, 20, 21, 22, 23, 24 });

    try testing.expectEqual(@as(usize, 2), cache.len);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18 }, cache.keys());
    try testing.expectEqualSlices(f32, &.{ 7, 8, 9, 10, 11, 12, 19, 20, 21, 22, 23, 24 }, cache.values());
}

test "a full cache refuses another position rather than overwriting one" {
    var cache = try KvCache.alloc(testing.allocator, 2, 1, 2);
    defer cache.free(testing.allocator);

    try cache.append(&.{ 1, 2 }, &.{ 3, 4 });
    try cache.append(&.{ 5, 6 }, &.{ 7, 8 });
    try testing.expectError(error.Full, cache.append(&.{ 9, 10 }, &.{ 11, 12 }));

    // The refusal must not have disturbed what was already there.
    try testing.expectEqual(@as(usize, 2), cache.len);
    try testing.expectEqualSlices(f32, &.{ 1, 2, 5, 6 }, cache.keys());
}

test "reset keeps the allocation and forgets the contents" {
    var cache = try KvCache.alloc(testing.allocator, 2, 1, 2);
    defer cache.free(testing.allocator);

    try cache.append(&.{ 1, 2 }, &.{ 3, 4 });
    const before = cache.k.ptr;
    cache.reset();

    try testing.expectEqual(@as(usize, 0), cache.len);
    try testing.expectEqual(@as(usize, 0), cache.keys().len);
    try testing.expectEqual(before, cache.k.ptr);

    // The slot is reusable straight away.
    try cache.append(&.{ 9, 9 }, &.{ 8, 8 });
    try testing.expectEqualSlices(f32, &.{ 9, 9 }, cache.keys());
}

test "a degenerate shape is refused rather than allocating nothing useful" {
    try testing.expectError(error.Malformed, KvCache.alloc(testing.allocator, 0, 1, 1));
    try testing.expectError(error.Malformed, KvCache.alloc(testing.allocator, 1, 0, 1));
    try testing.expectError(error.Malformed, KvCache.alloc(testing.allocator, 1, 1, 0));
    // A shape whose element count overflows is refused rather than wrapping to something small.
    try testing.expectError(
        error.Malformed,
        KvCache.alloc(testing.allocator, std.math.maxInt(usize), 64, 128),
    );
}

test "the view grows one position at a time and stays contiguous" {
    var cache = try KvCache.alloc(testing.allocator, 8, 2, 2);
    defer cache.free(testing.allocator);

    for (0..8) |i| {
        const value: f32 = @floatFromInt(i);
        try cache.append(&.{ value, value, value, value }, &.{ value, value, value, value });
        try testing.expectEqual((i + 1) * 4, cache.keys().len);
        // The newest position is always the last stride of the view.
        const view = cache.keys();
        try testing.expectEqual(value, view[view.len - 1]);
    }
    try testing.expectError(error.Full, cache.append(&.{ 0, 0, 0, 0 }, &.{ 0, 0, 0, 0 }));
}
