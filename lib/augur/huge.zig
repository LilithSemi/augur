//! Memory for large tables that every token reads. On Linux it asks the kernel for huge pages,
//! which many systems give only on request. With pages of 4 KiB a walk over such a table spends
//! much of its time on address lookups.

const std = @import("std");
const builtin = @import("builtin");

const Alignment = std.mem.Alignment;
const huge_page: usize = 2 << 20;

/// Whether the kernel has small pages, so that huge ones of 2 MiB exist and help.
const asks = builtin.os.tag == .linux and std.heap.page_size_min == 4096;

/// Allocations of 2 MiB and more start on a huge page. Every allocation takes whole pages, so it is
/// for few and large ones. It needs no state and works from every thread.
pub const allocator: std.mem.Allocator = .{ .ptr = undefined, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };

fn alignmentOf(len: usize, alignment: Alignment) Alignment {
    return if (asks and len >= huge_page) alignment.max(.fromByteUnits(huge_page)) else alignment;
}

fn alloc(_: *anyopaque, len: usize, alignment: Alignment, ra: usize) ?[*]u8 {
    const p = std.heap.page_allocator.rawAlloc(len, alignmentOf(len, alignment), ra) orelse return null;
    // A kernel without huge pages refuses, and then the memory has small pages.
    if (asks and len >= huge_page) std.posix.madvise(@alignCast(p), std.mem.alignForward(usize, len, std.heap.page_size_min), std.posix.MADV.HUGEPAGE) catch {};
    return p;
}

fn resize(_: *anyopaque, _: []u8, _: Alignment, _: usize, _: usize) bool {
    return false;
}

fn remap(_: *anyopaque, _: []u8, _: Alignment, _: usize, _: usize) ?[*]u8 {
    return null;
}

fn free(_: *anyopaque, memory: []u8, alignment: Alignment, ra: usize) void {
    std.heap.page_allocator.rawFree(memory, alignmentOf(memory.len, alignment), ra);
}

test "large and small allocations hold their values and go away" {
    for ([_]usize{ 1, 4097, huge_page - 1, huge_page, 3 * huge_page + 5 }) |len| {
        const memory = try allocator.alloc(u8, len);
        defer allocator.free(memory);
        @memset(memory, 7);
        try std.testing.expect(std.mem.allEqual(u8, memory, 7));
        if (asks and len >= huge_page) try std.testing.expectEqual(0, @intFromPtr(memory.ptr) % huge_page);
    }
    const aligned = try allocator.alignedAlloc(u8, .@"64", huge_page + 1);
    defer allocator.free(aligned);
    aligned[huge_page] = 1;
}
