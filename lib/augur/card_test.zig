//! Tests that need an NVIDIA card start with `need` and have NVIDIA in their name, which is
//! what `zig build test-gpu` runs.

const std = @import("std");
const anvil = @import("anvil");

/// Skips the test with a message when there is no card. Under `zig build test-gpu` it fails.
/// `AUGUR_NO_CARD=1` skips it as well, for a card that somebody else is using.
pub fn need() error{ SkipZigTest, NoNvidiaCard }!void {
    if (std.testing.environ.getPosix("AUGUR_NO_CARD") != null) return error.SkipZigTest;
    if (anvil.nvidia.isAvailable()) return;
    if (std.testing.environ.getPosix("AUGUR_NEED_CARD") != null) return error.NoNvidiaCard;
    std.debug.print("SKIPPED, it needs an NVIDIA card. `zig build test-gpu` runs these tests.\n", .{});
    return error.SkipZigTest;
}
