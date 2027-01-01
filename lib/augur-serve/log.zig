//! What the server tells the program around it. The library prints nothing itself.

const Reply = @import("Reply.zig");

pub const Event = union(enum) {
    /// The socket is open and requests are answered from now on.
    listening: struct { service: Reply.Service, host: []const u8, port: u16, workers: usize },
    /// The body of a request was read.
    request: struct { route: []const u8, bytes: usize },
    /// A connection broke off in the middle of a request.
    broken: anyerror,
    /// A prompt took a slot. `reused` of its tokens were there already, and `rewound` says that
    /// the slot had to go back to the end of an earlier prompt for them.
    prompt: struct { model: []const u8, slot: usize, tokens: usize, reused: usize, rewound: bool, reread: usize = 0 },
    /// A model went to a device or left it, or failed to.
    moved: struct { model: []const u8, what: enum { placed, partly_placed, removed, place_failed, remove_failed, stays_on_cpu }, device: ?u32, bytes: u64 = 0, ns: u64 = 0, err: ?anyerror = null },
    /// What the model has to say about a reply that ended, such as how many drafts it took.
    reply: struct { model: []const u8, slot: usize, text: []const u8 },
};

/// The slices of an event live as long as the call. Several threads call at once.
pub const Log = struct {
    ctx: *anyopaque,
    call: *const fn (ctx: *anyopaque, event: Event) void,

    pub fn emit(self: Log, event: Event) void {
        self.call(self.ctx, event);
    }
};
