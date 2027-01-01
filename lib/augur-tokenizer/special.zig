//! Tokenizing text that carries special token markup.
//!
//! A rendered chat prompt is one string holding both prose and markers like `<|user|>`. The
//! ordinary encoder would spell a marker out as its characters, which is a different and
//! wrong token sequence, so the markers have to be matched before the text around them.

const std = @import("std");
const Encoder = @import("Encoder.zig").Encoder;
const TokenId = @import("Vocab.zig").TokenId;

pub const Error = @import("Vocab.zig").Error;

pub const Markers = @import("Markers.zig");

/// Encodes `text`, turning any special marker it holds into that token rather than into its
/// spelling. The runs between markers go through the ordinary encoder.
pub fn encode(
    gpa: std.mem.Allocator,
    encoder: *const Encoder,
    markers: Markers,
    text: []const u8,
) Error![]TokenId {
    var out: std.ArrayList(TokenId) = .empty;
    errdefer out.deinit(gpa);

    var pos: usize = 0;
    while (pos < text.len) {
        const end = markers.next(text, pos);
        if (end > pos) try appendPlain(&out, gpa, encoder, text[pos..end]);
        if (end == text.len) break;
        const found = markers.at(text[end..]).?;
        try out.append(gpa, found.id);
        pos = end + found.text.len;
    }

    return out.toOwnedSlice(gpa);
}

fn appendPlain(
    out: *std.ArrayList(TokenId),
    gpa: std.mem.Allocator,
    encoder: *const Encoder,
    text: []const u8,
) Error!void {
    const ids = try encoder.encode(gpa, text, false);
    defer gpa.free(ids);
    try out.appendSlice(gpa, ids);
}
