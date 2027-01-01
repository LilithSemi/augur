//! Buffer size for the generated text on standard output. A terminal gets an empty buffer, so
//! every write reaches it at once. A file or a pipe gets a large buffer, so a slow destination
//! cannot stall decoding.

const std = @import("std");

pub const block_size = 64 * 1024;

/// `--stream` and `--no-stream` win. Without either, a terminal streams and anything else buffers.
pub fn bufferLen(requested: ?bool, terminal: bool) usize {
    return if (requested orelse terminal) 0 else block_size;
}

const Recorder = struct {
    interface: std.Io.Writer,
    seen: [256]u8 = undefined,
    len: usize = 0,
    drains: usize = 0,

    fn init(buffer: []u8) Recorder {
        return .{ .interface = .{ .buffer = buffer, .vtable = &.{ .drain = drain } } };
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *Recorder = @fieldParentPtr("interface", w);
        self.drains += 1;
        const pending = w.buffered();
        @memcpy(self.seen[self.len..][0..pending.len], pending);
        self.len += pending.len;
        _ = w.consume(pending.len);
        var taken: usize = 0;
        for (data[0 .. data.len - 1]) |slice| {
            @memcpy(self.seen[self.len..][0..slice.len], slice);
            self.len += slice.len;
            taken += slice.len;
        }
        const last = data[data.len - 1];
        for (0..splat) |_| {
            @memcpy(self.seen[self.len..][0..last.len], last);
            self.len += last.len;
            taken += last.len;
        }
        return taken;
    }
};

test "bufferLen follows the flag, then the terminal" {
    try std.testing.expectEqual(@as(usize, 0), bufferLen(null, true));
    try std.testing.expectEqual(block_size, bufferLen(null, false));
    try std.testing.expectEqual(@as(usize, 0), bufferLen(true, false));
    try std.testing.expectEqual(block_size, bufferLen(false, true));
}

test "a buffered writer holds text until it is full or flushed" {
    var storage: [16]u8 = undefined;
    var recorder = Recorder.init(&storage);
    const w = &recorder.interface;
    try w.writeAll("abcd");
    try w.print("{s}", .{"efgh"});
    try std.testing.expectEqual(@as(usize, 0), recorder.drains);
    try w.writeAll("ijklmnopqrst");
    try std.testing.expect(recorder.drains > 0);
    try w.flush();
    try std.testing.expectEqualStrings("abcdefghijklmnopqrst", recorder.seen[0..recorder.len]);
}

test "an empty buffer writes every call at once" {
    var recorder = Recorder.init(&.{});
    const w = &recorder.interface;
    try w.writeAll("a");
    try std.testing.expectEqualStrings("a", recorder.seen[0..recorder.len]);
    try w.writeAll("b");
    try w.print("{s}", .{"c"});
    try std.testing.expectEqualStrings("abc", recorder.seen[0..recorder.len]);
    try std.testing.expectEqual(@as(usize, 3), recorder.drains);
}
