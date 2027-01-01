//! The tokens of one answer, one after the other, with or without drafts.
//!
//! `Chooser` draws the tokens. It is the judge of a pass with drafts, so an answer draws in the
//! same order with the same random numbers in both cases. The answer itself feeds the tokens to a
//! state, and it does that only when somebody asks for the token after them.

const std = @import("std");
const api = @import("engine.zig");
const drafts = @import("drafts.zig");
const sample = @import("sample.zig");
const Thinking = @import("Thinking.zig");
const Answer = @This();

pub const Chooser = struct {
    draw: Draw,
    thought: Thinking = .{},
    /// The tokens that end the answer. Null lets only the caller end it.
    text: ?api.Text = null,
    stop: ?u32 = null,
    /// How many tokens were chosen so far.
    count: usize = 0,
    /// Take the log probability of each token that `cut` draws. They need room for all tokens.
    logprobs: ?*std.ArrayList(f32) = null,
    cut_logprobs: ?*std.ArrayList(f32) = null,

    pub const Draw = union(enum) {
        sampler: *sample.Sampler,
        /// The whole softmax less what `min_p` leaves out, with log probabilities.
        cut: struct { temperature: f32, min_p: f32, random: std.Random },
    };

    pub fn judge(self: *Chooser) drafts.Judge {
        return .{ .ptr = self, .call = call };
    }

    fn call(ptr: *anyopaque, scores: []const f32) drafts.Choice {
        const self: *Chooser = @ptrCast(@alignCast(ptr));
        return self.choose(scores);
    }

    /// The next token. A forced end of a thought takes no random number.
    pub fn choose(self: *Chooser, scores: []const f32) drafts.Choice {
        const token = switch (self.draw) {
            .sampler => |sampler| self.thought.force(self.count) orelse sampler.pick(scores),
            .cut => |cut| token: {
                if (cut.temperature <= 0 and self.logprobs == null and self.cut_logprobs == null) {
                    break :token self.thought.force(self.count) orelse sample.argmaxWide(scores);
                }
                const drawn = self.thought.draw(self.count, scores, cut.temperature, cut.min_p, cut.random);
                if (self.logprobs) |list| list.appendAssumeCapacity(drawn.logprob);
                if (self.cut_logprobs) |list| list.appendAssumeCapacity(drawn.cut_logprob);
                break :token drawn.token;
            },
        };
        self.thought.observe(token);
        self.count += 1;
        const ends = token == self.stop or if (self.text) |text| text.isStop(token) else false;
        return .{ .token = token, .ends = ends };
    }
};

engine: api.Engine,
state: *api.State,
chooser: *Chooser,
/// The most tokens to give. The window of the state needs room for all of them.
budget: usize,
/// Whether the passes draft.
drafting: bool,
made: usize = 0,
/// Whether the last token that `next` gave is one that ends the answer.
stopped: bool = false,
/// The last token, while the state has not taken it.
owed: ?u32 = null,
ahead: [drafts.max_depth]u32 = undefined,
accepted: usize = 0,
given: usize = 0,
settled: ?drafts.Choice = null,

/// The next token, or null after the budget or a token that ends the answer. The state holds the
/// prompt before the first call.
pub fn next(self: *Answer) api.Error!?u32 {
    if (self.stopped or self.made >= self.budget) return null;
    if (self.owed) |token| {
        self.owed = null;
        try self.feed(token);
    }
    self.made += 1;
    if (self.given < self.accepted) {
        self.given += 1;
        return self.ahead[self.given - 1];
    }
    const choice = self.settled orelse self.chooser.choose(self.engine.logits(self.state));
    self.settled = null;
    self.stopped = choice.ends;
    if (!choice.ends) self.owed = choice.token;
    return choice.token;
}

fn feed(self: *Answer, token: u32) api.Error!void {
    if (!self.drafting) return self.engine.step(self.state, token);
    const most = @min(self.budget - self.made, self.engine.info.max_drafts);
    var ask: drafts.Ask = .{ .room = self.chooser.thought.room(most), .out = &self.ahead, .judge = self.chooser.judge() };
    try self.engine.stepDrafts(self.state, token, &ask);
    self.accepted = ask.accepted;
    self.given = 0;
    self.settled = ask.next;
}
