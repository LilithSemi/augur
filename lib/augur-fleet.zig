//! Several models behind one server. The models share the worker threads, and one thread runs
//! the passes of all of them in turn.
//!
//!     var workers = try augur.Workers.init(gpa, io, .{});
//!     defer workers.deinit() catch {};
//!     var fleet: Fleet = .init(gpa, io, null);
//!     defer fleet.deinit();
//!     for (specs) |*spec| _ = try fleet.open(&workers, spec, .{}, null);
//!     var http = try io.concurrent(serve.http.listen, .{ gpa, io, fleet.service(), .{}, null });
//!     fleet.run(); // until fleet.stop(grace_ns)
//!     http.cancel(io) catch {};

pub const Dispatcher = @import("augur-fleet/Dispatcher.zig").Dispatcher;
pub const Engine = @import("augur-fleet/Engine.zig").Engine;
pub const Session = @import("augur-fleet/Engine.zig").Session;
pub const Fleet = @import("augur-fleet/Fleet.zig").Fleet;
pub const Member = @import("augur-fleet/Fleet.zig").Member;
pub const Source = @import("augur-fleet/Fleet.zig").Source;
pub const Seat = @import("augur-fleet/Fleet.zig").Seat;
pub const Defaults = @import("augur-fleet/Fleet.zig").Defaults;
pub const Place = @import("augur-fleet/Fleet.zig").Place;
pub const Other = @import("augur-fleet/Fleet.zig").Other;
pub const GpuManager = @import("augur-fleet/GpuManager.zig").GpuManager;
pub const gpu = @import("augur-fleet/GpuManager.zig");
pub const Watch = @import("augur-fleet/Fleet.zig").Watch;
pub const plan = @import("augur-fleet/plan.zig");
pub const Spec = plan.Spec;

test {
    _ = @import("augur-fleet/Shares.zig");
    _ = @import("augur-fleet/Dispatcher.zig");
    _ = @import("augur-fleet/Engine.zig");
    _ = @import("augur-fleet/Fleet_test.zig");
    _ = @import("augur-fleet/GpuManager_test.zig");
    _ = @import("augur-fleet/swap_test.zig");
    _ = plan;
}
