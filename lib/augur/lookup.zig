//! Drafting the next tokens from an earlier copy of the same text.
//!
//! When a reply quotes what it was given, the tokens it is about to write are already in the
//! context. Finding where the recent ones appeared before and reading on from there costs a
//! search and no pass over the weights at all, which is what makes it worth trying where a
//! drafting head that has to be run is not.

const std = @import("std");

/// How many tokens have to match before the continuation is believed.
///
/// Too short and any common pair drafts nonsense; too long and a real repeat is missed. Two
/// is the shortest that is worth anything and three is the usual choice.
pub const default_order = 3;

/// Reads on from the latest earlier occurrence of the last `order` tokens of `seen`.
///
/// Returns the slice of `out` that was filled, empty when the window does not appear again.
/// The LATEST occurrence wins: an edit that walks through a document follows the copy it is
/// working on rather than the first one that happens to match.
pub fn draft(seen: []const u32, order: usize, out: []u32) []u32 {
    if (order == 0 or out.len == 0) return out[0..0];
    if (seen.len <= order) return out[0..0];

    const needle = seen[seen.len - order ..];

    // Backwards, so the first hit is the latest one. A hit has to leave at least one token
    // after it to be worth anything, which `at + order < seen.len` says.
    var at = seen.len - order;
    while (at > 0) {
        at -= 1;
        if (!std.mem.eql(u32, seen[at..][0..order], needle)) continue;

        const rest = seen[at + order ..];
        const take = @min(out.len, rest.len);
        if (take == 0) return out[0..0];
        @memcpy(out[0..take], rest[0..take]);
        return out[0..take];
    }
    return out[0..0];
}

/// How many of a draft the tokens actually produced agree with, counting from the front.
///
/// A draft is only worth the pass it costs up to its first mistake, because everything after
/// one is thrown away.
pub fn agreement(drafted: []const u32, produced: []const u32) usize {
    const both = @min(drafted.len, produced.len);
    for (drafted[0..both], produced[0..both], 0..) |a, b, i| {
        if (a != b) return i;
    }
    return both;
}
