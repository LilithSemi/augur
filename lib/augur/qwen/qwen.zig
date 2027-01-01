//! Qwen3.8-Flash-Next.

pub const Config = @import("Config.zig").Config;
pub const LayerKind = @import("Config.zig").LayerKind;
pub const loader = @import("loader.zig");
pub const ngram = @import("ngram.zig");
pub const prefetch = @import("prefetch.zig");
pub const hyper = @import("hyper.zig");
pub const card_hyper = @import("card_hyper.zig");
pub const card_chat = @import("card_chat.zig");
pub const delta_net = @import("delta_net.zig");
pub const attention = @import("attention.zig");
pub const experts = @import("experts.zig");
pub const forward = @import("forward.zig");
pub const draft = @import("draft.zig");
/// A small engine with random weights, for tests of other modules.
pub const test_rig = @import("engine_test.zig");
pub const engine = @import("engine.zig");
pub const model = @import("model.zig");

test {
    _ = @import("Config_test.zig");
    _ = @import("loader_test.zig");
    _ = @import("ngram_test.zig");
    _ = @import("prefetch_test.zig");
    _ = @import("kernel.zig");
    _ = @import("hyper_test.zig");
    _ = @import("card_hyper_test.zig");
    _ = @import("card_chat_test.zig");
    _ = @import("card_delta_test.zig");
    _ = @import("delta_net_test.zig");
    _ = @import("attention_test.zig");
    _ = @import("experts_test.zig");
    _ = @import("forward_test.zig");
    _ = @import("draft_test.zig");
    _ = @import("engine_test.zig");
    _ = @import("model_test.zig");
}
