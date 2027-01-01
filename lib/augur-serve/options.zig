//! What a request asked for besides the conversation itself.
//!
//! Shared by both dialects so the server has one shape to act on. Absent fields stay null
//! rather than taking a value here, because the defaults belong to whoever owns the model.

/// Why a reply ended, as the engine reports it.
pub const Ending = enum {
    /// The model emitted a token that ends the turn.
    stop,
    /// The caller's token budget or the attention window ran out first.
    budget,
    /// One of the caller's own stop sequences appeared in the reply.
    sequence,
};

pub const Options = struct {
    model: []const u8 = "",
    stream: bool = false,
    /// Whether an OpenAI stream ends with a chunk that carries the token counts.
    include_usage: bool = false,
    seed: ?u64 = null,
    temperature: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    max_tokens: ?u32 = null,
    max_thinking_tokens: ?u32 = null,
    /// False when the request turned reasoning off. Only a model whose template has that switch
    /// acts on it.
    thinking: bool = true,
    /// Text the reply must not go past. Borrowed from whoever parsed the request.
    stop: []const []const u8 = &.{},
};
