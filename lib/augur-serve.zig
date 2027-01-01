const std = @import("std");

pub const arguments = @import("augur-serve/arguments.zig");
pub const openai = @import("augur-serve/openai.zig");
pub const anthropic = @import("augur-serve/anthropic.zig");
pub const options = @import("augur-serve/options.zig");
pub const metrics = @import("augur-serve/metrics.zig");
pub const config = @import("augur-serve/config.zig");
pub const log = @import("augur-serve/log.zig");
pub const Log = log.Log;
pub const Event = log.Event;
pub const Reply = @import("augur-serve/Reply.zig");
pub const http = @import("augur-serve/http.zig");

test {
    _ = @import("augur-serve/arguments_test.zig");
    _ = @import("augur-serve/openai_test.zig");
    _ = @import("augur-serve/anthropic_test.zig");
    _ = @import("augur-serve/config_test.zig");
    _ = @import("augur-serve/metrics_test.zig");
    _ = @import("augur-serve/Reply_test.zig");
    _ = @import("augur-serve/http.zig");
}
