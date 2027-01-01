//! The delta nets of one chat on the cards while it writes. The cards have two copies of each state. A
//! pass reads one copy and writes the other, so the state before the pass stays good. When the model
//! takes back tokens of a pass, the next pass starts from the old copy again, with the kept tokens in
//! front of the new ones. A round takes up to 32 rows in the same time, so they cost nothing there.

const std = @import("std");
const card_hyper = @import("card_hyper.zig");
const delta_net = @import("delta_net.zig");
const forward = @import("forward.zig");
const Config = @import("Config.zig").Config;
const Context = @import("../Context.zig").Context;

const Error = forward.Error;
const State = forward.State;

/// The most rows of one round, with those that wait.
pub const max_rows = delta_net.max_rows;

/// A chat comes to the cards with its third pass in turn that no other chat shares. A move of the
/// states takes about as long as three passes save.
const patience = 3;

/// The way that a pass runs its delta nets.
pub const Way = enum {
    /// Few rows, with the hyper connections on the host.
    few,
    /// A slab of one text on the cards.
    slab,
    host,
};

pub const CardChat = struct {
    gpa: std.mem.Allocator,
    cards: card_hyper.CardHyper,
    hidden: usize,
    /// The chat whose states the cards have. Its `State.chat` points here.
    state: ?*State = null,
    /// The copy that has the state of the chat before the rows that wait.
    base: u1 = 0,
    /// The rows of the chat that no good copy has yet. They are the first ones of `inputs`.
    waiting: usize = 0,
    /// The rows that waited before the last pass, and the rows of that pass, for `keep`.
    last: struct { waiting: usize = 0, count: usize = 0 } = .{},
    /// The host has the same states.
    on_host: bool = false,
    /// The block inputs of the rows since `base`, `max_rows` rows for each delta net.
    inputs: [][]f32,
    /// The chat of the last pass with few rows, and how many such passes it had in turn. The pointer is
    /// only compared.
    seen: ?*const State = null,
    streak: usize = 0,
    /// Passes with few rows on the cards, and moves of the states to them and back.
    passes: u64 = 0,
    takes: u64 = 0,
    brings: u64 = 0,

    pub fn alloc(gpa: std.mem.Allocator, cards: card_hyper.CardHyper, config: Config) error{OutOfMemory}!CardChat {
        std.debug.assert(cards.hasRows());
        const inputs = try gpa.alloc([]f32, config.count(.delta_net));
        errdefer gpa.free(inputs);
        var made: usize = 0;
        errdefer for (inputs[0..made]) |rows| gpa.free(rows);
        for (inputs) |*rows| {
            rows.* = try gpa.alloc(f32, max_rows * @as(usize, config.hidden));
            made += 1;
        }
        return .{ .gpa = gpa, .cards = cards, .hidden = config.hidden, .inputs = inputs };
    }

    pub fn free(self: *CardChat) void {
        self.release();
        for (self.inputs) |rows| self.gpa.free(rows);
        self.gpa.free(self.inputs);
        self.* = undefined;
    }

    /// Forgets the chat. The states on the cards are lost.
    pub fn release(self: *CardChat) void {
        if (self.state) |state| state.chat = null;
        self.state = null;
        self.waiting = 0;
        self.last = .{};
        self.on_host = false;
    }

    /// `release` for a chat whose states are not good anywhere.
    pub fn fail(self: *CardChat) void {
        if (self.state) |state| state.behind = true;
        self.release();
    }

    fn hold(self: *CardChat, state: *State, on_host: bool) void {
        self.state = state;
        state.chat = self;
        self.waiting = 0;
        self.last = .{};
        self.on_host = on_host;
    }

    /// Notes that a slab left the states of `state` in the copy `base`.
    pub fn adopt(self: *CardChat, state: *State) void {
        std.debug.assert(self.state == null or self.state == state);
        self.hold(state, false);
    }

    /// Puts the states in the right place for a pass over `states`. True when the pass must call `step`
    /// for its delta nets.
    pub fn prepare(self: *CardChat, exec: *const Context, states: []const *State, way: Way) Error!bool {
        const first = states[0];
        const alone = std.mem.allEqual(*State, states, first);
        switch (way) {
            .few => {
                self.streak = if (!alone) 0 else if (self.seen == first) self.streak + 1 else 1;
                self.seen = if (alone) first else null;
                if (alone and (self.state == first or self.streak >= patience)) {
                    if (self.state != first) try self.take(exec, first);
                    if (self.waiting + states.len > max_rows) try self.settle(exec, null);
                    return true;
                }
            },
            .slab => {
                if (self.state == first) try self.settle(exec, null) else {
                    try self.evict(exec);
                    self.base = 0;
                }
                return false;
            },
            .host => {},
        }
        for (states) |state| if (self.state == state) try self.evict(exec);
        return false;
    }

    /// Gives the host the states. The chat stays on the cards.
    pub fn bring(self: *CardChat, exec: *const Context) Error!void {
        if (self.state == null or self.on_host) return;
        try self.settle(exec, self.state);
        self.on_host = true;
        self.brings += 1;
    }

    /// Gives the delta nets of `to` the states of the chat. Those of the chat on the host stay old.
    pub fn bringTo(self: *CardChat, exec: *const Context, to: *State) Error!void {
        std.debug.assert(to != self.state.? and !self.on_host);
        try self.settle(exec, to);
        self.brings += 1;
    }

    fn evict(self: *CardChat, exec: *const Context) Error!void {
        try self.bring(exec);
        self.release();
    }

    fn take(self: *CardChat, exec: *const Context, state: *State) Error!void {
        try self.evict(exec);
        var nets: Nets = .{ .state = state };
        while (nets.next()) |net| {
            net.settleWith(exec);
            try self.cards.rows(exec, .{ .index = nets.index, .from = 0, .to = 0, .load = net });
        }
        self.base = 0;
        self.hold(state, true);
        self.takes += 1;
    }

    /// Puts the rows that wait into the other copy, which is the good one after that. The delta nets of
    /// `store` get the same states.
    fn settle(self: *CardChat, exec: *const Context, store: ?*State) Error!void {
        if (self.waiting == 0 and store == null) return;
        errdefer self.fail();
        var views: [max_rows][]const f32 = undefined;
        var nets: Nets = .{ .state = store orelse self.state.? };
        while (nets.next()) |net| {
            if (store != null) net.pending = 0;
            try self.cards.rows(exec, .{ .index = nets.index, .from = self.base, .to = ~self.base, .xs = self.rowsOf(nets.index, self.waiting, &views), .store = if (store != null) net else null });
        }
        self.base = ~self.base;
        self.waiting = 0;
        self.last = .{};
    }

    fn rowsOf(self: *const CardChat, index: usize, count: usize, views: *[max_rows][]const f32) []const []const f32 {
        for (views[0..count], 0..) |*view, t| view.* = self.inputs[index][t * self.hidden ..][0..self.hidden];
        return views[0..count];
    }

    /// Runs the delta net `index` for the rows `xs` of the chat.
    pub fn step(self: *CardChat, exec: *const Context, index: usize, xs: []const []const f32, ys: []const []f32) Error!void {
        for (xs, self.waiting..) |x, t| @memcpy(self.inputs[index][t * self.hidden ..][0..self.hidden], x);
        var views: [max_rows][]const f32 = undefined;
        try self.cards.rows(exec, .{ .index = index, .from = self.base, .to = ~self.base, .xs = self.rowsOf(index, self.waiting + xs.len, &views), .outs = ys });
    }

    /// Ends a pass of `count` rows. The chat has all of them, until `keep`.
    pub fn finish(self: *CardChat, count: usize) void {
        self.last = .{ .waiting = self.waiting, .count = count };
        self.base = ~self.base;
        self.waiting = 0;
        self.on_host = false;
        self.passes += 1;
    }

    /// Keeps the first `k` rows of the last pass.
    pub fn keep(self: *CardChat, k: usize) void {
        std.debug.assert(k >= 1 and k <= self.last.count);
        if (k != self.last.count) {
            self.base = ~self.base;
            self.waiting = self.last.waiting + k;
        }
        self.last = .{};
    }
};

/// The states of the delta nets of a chat, in the order of the layers.
const Nets = struct {
    state: *State,
    layer: usize = 0,
    count: usize = 0,
    /// The number of the last one among the delta nets.
    index: usize = 0,

    fn next(self: *Nets) ?*delta_net.State {
        while (self.layer < self.state.mixers.len) {
            self.layer += 1;
            switch (self.state.mixers[self.layer - 1]) {
                .delta_net => |*s| {
                    self.index = self.count;
                    self.count += 1;
                    return s;
                },
                .attention => {},
            }
        }
        return null;
    }
};
