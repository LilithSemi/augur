//! Holds a CPU Anvil engine for tests whose code paths call host kernels.
const std = @import("std");
const jit = @import("jit.zig");

pub const Scope = struct {
    engine: jit.Compute,

    /// Skips the test when the host kernels are not available.
    pub fn init(allocator: std.mem.Allocator) !Scope {
        var engine = jit.Compute.initNamed(allocator, "cpu", 0) catch |err| switch (err) {
            error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
            else => |e| return e,
        };
        if (engine.host == null) {
            engine.deinit();
            return error.SkipZigTest;
        }
        return .{ .engine = engine };
    }

    pub fn deinit(self: *Scope) void {
        self.engine.deinit();
    }
};
