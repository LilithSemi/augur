//! A dense decoder with grouped attention, described by its config. One code path serves every
//! model that the config can describe.

pub const Config = @import("Config.zig").Config;
pub const config = @import("Config.zig");
pub const Weights = @import("Weights.zig").Weights;
pub const Rope = @import("Rope.zig");
pub const forward = @import("forward.zig");
pub const engine = @import("engine.zig");
pub const text = @import("text.zig");
pub const model = @import("model.zig");

test {
    _ = config;
    _ = @import("Weights.zig");
    _ = forward;
    _ = engine;
    _ = text;
    _ = model;
    _ = @import("forward_test.zig");
    _ = @import("engine_test.zig");
    _ = @import("model_test.zig");
}
