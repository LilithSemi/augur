//! One model of a fleet, with several conversations at once.
//!
//! Reading the weights is what a token costs, and one pass pays it for every reply that is
//! ready, so replies that arrive together are carried together rather than one after the other.
//! Whichever reply finds no pass running leads the next one and takes everyone else waiting
//! with it. The pass itself runs on the dispatch thread that all models share.
//!
//! A carried state is kept per slot between requests, so a conversation that grows by a turn
//! only pays for the new tokens: a harness resends the whole conversation every time, and
//! re-reading 13.8 GB of weights for each of its tokens is what makes an unprepared server
//! unusable.

const std = @import("std");
const augur = @import("augur");
const serve = @import("augur-serve");
const chat = @import("augur-chat");
const tokenizer = @import("augur-tokenizer");
const api = augur.engine;
const dispatch = @import("Dispatcher.zig");
const Dispatcher = dispatch.Dispatcher;
const tick = dispatch.now;

const TokenId = tokenizer.TokenId;
const Options = serve.options.Options;
const Ending = serve.options.Ending;

pub const Error = dispatch.Error;

/// One conversation the engine is holding open.
///
/// A harness interleaves: the conversation, a title, a sub agent. With a single slot every
/// switch is a cold prefill, which at twenty minutes for ten thousand tokens is the
/// difference between usable and not. Each slot costs a whole carried state, so they are
/// few and reclaimed by least recent use.
const Slot = struct {
    state: *api.State,
    /// The tokens this state has already seen, always in step with it. A prompt that extends
    /// them only has to prefill the difference.
    history: std.ArrayList(TokenId),
    /// The state as it stood at the end of the last prompt, and how many tokens that was.
    ///
    /// A harness drops the reply's thinking from the history it sends next, so what it sends
    /// parts from `history` at the first `<think>` and none of the state is reused. It still
    /// agrees with the prompt that came BEFORE the reply, so the state is kept there as well.
    /// The recurrent matrices and the cache lengths are all a rollback needs, about 142 MiB,
    /// not a second state.
    mark: ?*api.Mark,
    marked: usize,
    /// How much of the last prompt this slot already had, kept only to be reported.
    reused: usize,
    /// When this slot was last claimed, for choosing which to give up.
    used: u64,
    /// Whether a reply is holding it. A held slot is neither reused nor reclaimed.
    busy: bool,
    /// Whether the state was lost with the device, so that it holds nothing of the history. The
    /// next prompt reads that part again.
    stale: bool = false,

    fn freeState(self: *Slot, gpa: std.mem.Allocator, eng: api.Engine) void {
        if (self.mark) |mark| eng.markDestroy(gpa, mark);
        eng.destroy(gpa, self.state);
        self.mark = null;
        self.state = undefined;
    }

    fn makeState(self: *Slot, gpa: std.mem.Allocator, eng: api.Engine, window: u32) Error!void {
        const state = try eng.create(gpa, window);
        errdefer eng.destroy(gpa, state);
        self.mark = if (eng.info.capabilities.rewind) try eng.markCreate(gpa, state) else null;
        self.state = state;
        eng.reset(state);
    }
};

pub const Engine = struct {
    gpa: std.mem.Allocator,
    eng: api.Engine,
    nemo: ?*augur.engine_nemo.Nemo = null,
    max_thinking_tokens: ?u32 = null,
    prompt_span: ?*const std.atomic.Value(usize) = null,
    /// The rows of the widest pass that the model takes for a prompt. Zero when it has no such pass.
    prompt_rows: usize = 0,
    text: api.Text,
    slots: []Slot,
    window: u32,
    name: []const u8,
    defaults: augur.sample.Config,

    io: std.Io,
    /// Held for the length of one pass, or one chunk of a prefill.
    mutex: std.Io.Mutex,
    /// Signalled when a reply gives up its slot.
    freed: std.Io.Condition,
    /// Broadcast when a pass ends, when a reply stops, and when a prompt's read moves on.
    done: std.Io.Condition,
    /// Replies past their prompt and producing tokens. A prompt gives them a share of the
    /// engine only while there are any.
    decoders: usize,
    /// Time spent carrying tokens, which is how a prompt's read measures out that share
    /// without a clock of its own to wait on, and half of a rate to report.
    decode_ns: u64,
    /// Tokens carried, the other half of that rate.
    decode_tokens: u64,
    /// Requests waiting for a slot, and what the requests so far came to.
    waiting: usize = 0,
    totals: serve.metrics.Totals = .{},
    /// Whether a pass is running. Only one may be, because it reads all the weights.
    running: bool,
    /// When the last shared pass ended and how long it took.
    pass_end: u64 = 0,
    pass_ns: u64 = 0,
    /// The replies open on the engine, which is where a pass looks for its members.
    sessions: std.ArrayList(*Session),
    /// Working room for one pass, sized to the chunk.
    wave: []*Session,
    owners: []*api.State,
    carried: []u32,
    tick: u64,
    next_ticket: u64 = 0,
    seed: u64,
    routing: Routing = .{},
    log: ?serve.Log = null,
    /// Set by `attach`. The leader of a pass owns `job` until the pass has run.
    dispatcher: *Dispatcher = undefined,
    box: dispatch.Box = undefined,
    job: Job = undefined,
    /// Whether the slots have no states now, because they went with the device.
    stateless: bool = false,
    kernels: augur.gemv.Options = .{},
    /// The clock of the cards that the model runs on. Only the dispatch thread touches it, in
    /// `perform` and in the idle step of the fleet, and those two never overlap.
    clock: ?*augur.tensix.Clock = null,

    /// Everything that touches a state runs as one of these, because the state may live on a
    /// device that takes calls from the dispatch thread only.
    const Job = union(enum) {
        prompt: struct { slot: *const Slot, ids: []const u32, from: From },
        /// The end of a prompt, which is where the next turn will want to start from.
        head: *const Slot,
        decode: usize,
    };

    /// What a state has to be put back to before it takes a prompt.
    const From = enum { here, start, mark };

    /// Gives the engine its place on the dispatch thread. The engine must not move after it.
    /// The weight says how much of the engine time it gets beside other models.
    pub fn attach(self: *Engine, dispatcher: *Dispatcher, weight: f64) error{OutOfMemory}!void {
        self.dispatcher = dispatcher;
        self.box = .{ .ctx = self, .call = perform, .share = .{ .weight = weight } };
        try dispatcher.add(&self.box);
    }

    /// Returns how long the job ran.
    fn submit(self: *Engine, job: Job) Error!u64 {
        self.job = job;
        return self.dispatcher.submit(&self.box);
    }

    fn perform(ctx: *anyopaque) Error!void {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        const chunked = self.eng.info.capabilities.chunked;
        if (self.clock) |clock| clock.raise();
        defer if (self.clock) |clock| clock.touch(tick());
        // The states could not be made again.
        if (self.stateless) return error.OutOfMemory;
        switch (self.job) {
            .prompt => |p| {
                const state = p.slot.state;
                switch (p.from) {
                    .here => {},
                    .start => self.eng.reset(state),
                    .mark => self.eng.markRestore(p.slot.mark.?, state),
                }
                return if (chunked) self.eng.advance(state, p.ids) else self.eng.prefill(state, p.ids);
            },
            .head => |slot| {
                if (chunked) try self.eng.finish(slot.state);
                if (slot.mark) |mark| self.eng.markSave(mark, slot.state);
            },
            .decode => |count| return self.run(count),
        }
    }

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        eng: api.Engine,
        text: api.Text,
        window: u32,
        name: []const u8,
        defaults: augur.sample.Config,
        seed: u64,
        count: usize,
    ) Error!Engine {
        std.debug.assert(eng.info.max_drafts <= max_drafts);
        const slots = try gpa.alloc(Slot, @max(1, count));
        errdefer gpa.free(slots);
        var made: usize = 0;
        errdefer for (slots[0..made]) |*slot| slot.freeState(gpa, eng);
        for (slots) |*slot| {
            slot.* = .{
                .state = undefined,
                .history = .empty,
                .mark = null,
                .marked = 0,
                .reused = 0,
                .used = 0,
                .busy = false,
            };
            try slot.makeState(gpa, eng, window);
            made += 1;
        }

        const width = @max(slots.len, eng.info.chunk_width);
        const wave = try gpa.alloc(*Session, width);
        errdefer gpa.free(wave);
        const owners = try gpa.alloc(*api.State, width);
        errdefer gpa.free(owners);
        const carried = try gpa.alloc(u32, width);
        errdefer gpa.free(carried);

        return .{
            .gpa = gpa,
            .eng = eng,
            .text = text,
            .slots = slots,
            .window = window,
            .name = name,
            .defaults = defaults,
            .io = io,
            .mutex = .init,
            .freed = .init,
            .done = .init,
            .decoders = 0,
            .decode_ns = 0,
            .decode_tokens = 0,
            .running = false,
            .sessions = .empty,
            .wave = wave,
            .owners = owners,
            .carried = carried,
            .tick = 0,
            .seed = seed,
        };
    }

    pub fn deinit(self: *Engine) void {
        self.sessions.deinit(self.gpa);
        self.gpa.free(self.carried);
        self.gpa.free(self.owners);
        self.gpa.free(self.wave);
        if (!self.stateless) for (self.slots) |*slot| slot.freeState(self.gpa, self.eng);
        for (self.slots) |*slot| slot.history.deinit(self.gpa);
        self.gpa.free(self.slots);
        self.* = undefined;
    }

    /// Give every conversation slot the same kernel switches.
    pub fn setOptions(self: *Engine, options: augur.gemv.Options) void {
        self.kernels = options;
        for (self.slots) |slot| self.eng.setOptions(slot.state, options);
    }

    /// Gives up the states, because they live on a device that the model is about to leave or to
    /// enter. The slots keep what they know of their conversations. No reply may run.
    pub fn dropStates(self: *Engine) void {
        if (self.stateless) return;
        self.stateless = true;
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.slots) |*slot| {
            std.debug.assert(!slot.busy);
            slot.freeState(self.gpa, self.eng);
            slot.stale = slot.history.items.len > 0;
        }
    }

    /// Makes new states after `dropStates`, where the model runs now. On an error there are
    /// none, and every reply fails until this succeeds.
    pub fn makeStates(self: *Engine) Error!void {
        if (!self.stateless) return;
        if (self.nemo) |model| {
            const info = model.interface().info;
            self.eng.info.chunk_width = @min(info.chunk_width, @as(u32, @intCast(self.slots.len)));
            self.eng.info.capabilities.batch = info.capabilities.batch;
            self.eng.info.capabilities.copy = info.capabilities.copy;
        }
        for (self.slots, 0..) |*slot, i| {
            slot.makeState(self.gpa, self.eng, self.window) catch |err| {
                for (self.slots[0..i]) |*made| made.freeState(self.gpa, self.eng);
                return err;
            };
        }
        self.stateless = false;
        self.setOptions(self.kernels);
    }

    /// Before accepting requests, exercise both the prompt and single-reply
    /// paths without claiming a conversation or consuming the sampling seed.
    pub fn warmup(self: *Engine) Error!void {
        if (self.window < 2) return error.WindowTooSmall;
        const ids = try self.tokenize("Hello world");
        defer self.gpa.free(ids);
        if (ids.len == 0 or !self.eng.info.capabilities.chunked) return;
        const state = self.slots[0].state;
        defer self.eng.reset(state);
        const n = @min(ids.len, self.eng.info.chunk_width, self.window - 1);
        self.owners[0] = state;
        var times: [2][3]u64 = undefined;
        var reference: ?u32 = null;
        var agree = true;
        // Alternate order and discard the first pass through each path.
        for (0..4) |round| {
            for (0..2) |i| {
                const path = i ^ (round % 2);
                self.eng.reset(state);
                try self.eng.advance(state, ids[0..n]);
                try self.eng.finish(state);
                self.carried[0] = augur.sample.argmax(self.eng.logits(state));
                const start = tick();
                try self.execute(1, path == 1, null);
                if (round > 0) times[path][round - 1] = tick() - start;
                const next = augur.sample.argmax(self.eng.logits(state));
                if (reference) |expected| agree = agree and next == expected;
                reference = next;
            }
        }
        self.routing.init(times, agree);
    }

    /// What every slot is up to, and the engine wide numbers.
    pub fn sample(self: *Engine, into: []serve.metrics.Slot) serve.metrics.Report {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        var reading: usize = 0;
        for (self.sessions.items) |session| {
            if (session.reading > 0) reading += 1;
        }

        for (self.slots, 0..) |*slot, i| {
            if (i >= into.len) break;
            into[i] = .{
                .state = if (!slot.busy) .idle else if (self.readingSlot(i)) .reading else .decoding,
                .tokens = slot.history.items.len,
                .reused = slot.reused,
                .marked = slot.marked > 0,
            };
        }

        return .{
            .decoding = self.decoders,
            .reading = reading,
            .open = self.sessions.items.len,
            .tokens = self.decode_tokens,
            .decode_ns = self.decode_ns,
            .waiting = self.waiting,
            .totals = self.totals,
        };
    }

    /// Whether the reply holding this slot is still reading its prompt. The lock must be held.
    fn readingSlot(self: *const Engine, index: usize) bool {
        for (self.sessions.items) |session| {
            if (session.slot == index) return session.reading > 0;
        }
        return false;
    }

    /// A reply channel of its own for one connection. Sessions are cheap: a slot is claimed
    /// when a reply starts, not here, so an idle connection costs no carried state.
    pub fn open(self: *Engine) Error!*Session {
        self.mutex.lockUncancelable(self.io);
        const seed = self.seed;
        self.seed +%= 0x9e3779b97f4a7c15;
        self.mutex.unlock(self.io);

        const session = try self.gpa.create(Session);
        errdefer self.gpa.destroy(session);

        session.* = .{
            .engine = self,
            .slot = null,
            .prng = .init(seed),
            .sampler = undefined,
            .piece = .empty,
            .budget = null,
            .produced = 0,
            .ending = .stop,
            .pending = null,
            .reading = 0,
            .decoding = false,
            .late = false,
            .fault = null,
            .speculating = false,
            .drafts = undefined,
            .accepted = 0,
            .queued = 0,
            .room = 0,
            .held = .empty,
        };
        session.sampler = try augur.sample.Sampler.init(
            self.gpa,
            self.defaults,
            self.eng.info.vocab,
            session.prng.random(),
        );
        errdefer session.sampler.deinit(self.gpa);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        try self.sessions.append(self.gpa, session);
        return session;
    }

    /// Ends the session that `open` gave.
    pub fn close(self: *Engine, session: *Session) void {
        session.deinit();
        self.gpa.destroy(session);
    }

    fn countWaiting(self: *Engine, change: isize) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.waiting = @intCast(@as(isize, @intCast(self.waiting)) + change);
    }

    fn forget(self: *Engine, session: *Session) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.sessions.items, 0..) |open_one, i| {
            if (open_one == session) {
                _ = self.sessions.swapRemove(i);
                return;
            }
        }
    }

    /// Takes the engine for one pass over the weights, waiting for any pass in flight.
    ///
    /// A pass reads every active weight, so only one may run. Prefill uses this; a decode
    /// takes it through `carry` instead, which also gathers the other replies.
    fn take(self: *Engine) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.running) self.done.waitUncancelable(self.io, &self.mutex);
        self.running = true;
    }

    fn give(self: *Engine) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.running = false;
        self.done.broadcast(self.io);
    }

    /// Whether a prompt shorter than this one's remainder is also being read.
    ///
    /// Half as long or less, so two prompts of a similar size do not take turns pointlessly.
    /// The relation cannot hold both ways at once, so two reads can never block each other.
    /// The lock must be held.
    fn outranked(self: *const Engine, me: *const Session) bool {
        for (self.sessions.items) |other| {
            if (other == me or other.reading == 0) continue;
            if (other.reading * 2 <= me.reading) return true;
        }
        return false;
    }

    /// After a chunk of a prompt, lets the replies already decoding have the engine for a
    /// share of what that chunk cost, so a long prompt slows them down rather than stopping
    /// them for its whole length.
    fn shareWith(self: *Engine, spent: u64) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.decoders == 0) return;

        const want = self.decode_ns + spent / decode_share;
        while (self.decoders > 0 and self.decode_ns < want) {
            self.done.waitUncancelable(self.io, &self.mutex);
        }
    }

    /// How long the next pass waits for replies that still choose their token, or zero. Without
    /// the wait two replies never meet: each starts a pass alone while the other one chooses. A
    /// reply that misses the wait is not waited for until it comes back. The lock must be held.
    fn patience(self: *Engine, now: u64) u64 {
        if (!self.eng.info.capabilities.batch or self.nemo != null) return 0;
        var ready: usize = 0;
        var missing = false;
        for (self.sessions.items) |session| {
            if (session.pending != null) ready += 1 else if (session.decoding and !session.late) missing = true;
        }
        if (!missing or ready >= self.eng.info.chunk_width) return 0;
        const end = self.pass_end + self.pass_ns / 4;
        if (now < end) return end - now;
        for (self.sessions.items) |session| session.late = session.decoding and session.pending == null;
        return 0;
    }

    /// Lines up every reply that is waiting for a token. The lock must be held.
    fn gather(self: *Engine) usize {
        var count: usize = 0;
        for (self.sessions.items) |session| {
            if (count == @max(1, self.eng.info.chunk_width)) break;
            const token = session.pending orelse continue;
            const index = session.slot orelse continue;
            self.wave[count] = session;
            self.owners[count] = self.slots[index].state;
            self.carried[count] = token;
            count += 1;
        }
        if (self.nemo != null and count > 1 and count < augur.engine_nemo.resident.batch_min) {
            // Give the oldest waiting reply one turn. The others stay queued.
            var first: usize = 0;
            for (self.wave[1..count], 1..) |s, i| {
                if (s.ticket < self.wave[first].ticket) first = i;
            }
            self.wave[0] = self.wave[first];
            self.owners[0] = self.owners[first];
            self.carried[0] = self.carried[first];
            return 1;
        }
        return count;
    }

    /// Lets the members of a finished pass go. The lock must be held.
    fn settle(self: *Engine, count: usize, failure: ?Error) void {
        for (self.wave[0..count]) |session| {
            session.pending = null;
            const err = failure orelse continue;
            session.fault = err;
            // The state no longer matches the history that described it, so neither the
            // history nor the mark can be offered to the next prompt.
            if (session.slot) |index| {
                self.slots[index].history.clearRetainingCapacity();
                self.slots[index].marked = 0;
            }
        }
    }

    /// Carries the lined up tokens, one into each state.
    fn run(self: *Engine, count: usize) Error!void {
        if (count == 1 and !self.eng.info.capabilities.chunked) return self.execute(1, true, self.wave[0]);
        if (count != 1 or !self.routing.enabled) return self.execute(count, false, self.wave[0]);
        const single = self.routing.pick();
        const start = tick();
        try self.execute(1, single, self.wave[0]);
        self.routing.observe(single, tick() - start);
    }

    fn execute(self: *Engine, count: usize, single: bool, lead: ?*Session) Error!void {
        if (single or !self.eng.info.capabilities.batch) {
            std.debug.assert(count == 1);
            if (lead) |session| if (session.speculating) {
                session.accepted = try self.eng.stepMany(self.owners[0], self.carried[0], session.room, &session.drafts);
                return;
            };
            return self.eng.step(self.owners[0], self.carried[0]);
        }
        if (self.eng.info.capabilities.speculate_batch) {
            var rooms: [max_wave]usize = undefined;
            var outs: [max_wave][]u32 = undefined;
            var accepted: [max_wave]usize = undefined;
            var any = false;
            std.debug.assert(count <= max_wave);
            for (self.wave[0..count], rooms[0..count], outs[0..count]) |session, *room, *out| {
                room.* = if (session.speculating) session.room else 0;
                out.* = &session.drafts;
                any = any or room.* != 0;
            }
            if (any) {
                try self.eng.stepManyBatch(self.owners[0..count], self.carried[0..count], rooms[0..count], outs[0..count], accepted[0..count]);
                for (self.wave[0..count], accepted[0..count]) |session, got| session.accepted = got;
                return;
            }
        }
        try self.eng.stepBatch(self.owners[0..count], self.carried[0..count]);
    }

    fn nextSpan(self: *Engine) usize {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        return self.span();
    }

    /// Prompt tokens per pass. Without chunks the model feeds them one at a time, so a span
    /// only bounds how long a prompt holds the engine. The lock must be held.
    fn span(self: *const Engine) usize {
        if (self.eng.info.capabilities.chunked) return self.eng.info.chunk_width;
        // A long pass would hold up the replies that decode.
        const floor = if (self.decoders == 0) @max(unchunked_span, self.prompt_rows) else unchunked_span;
        if (self.prompt_span) |width| return @max(floor, width.load(.acquire));
        return floor;
    }

    fn tokenize(self: *Engine, text: []const u8) Error![]TokenId {
        return self.text.tokenize(self.gpa, text);
    }

    /// The state of the slot still has to be put back, which the first chunk does.
    /// `reread` tokens were in a state that is gone.
    const Choice = struct { slot: usize, keep: usize, rewound: bool, reread: usize = 0 };

    /// Takes a slot for a prompt, waiting if every one is held.
    ///
    /// The free slot holding the longest usable prefix wins, counting each slot's mark as
    /// well as everything it has seen. When none holds any, the least recently claimed is
    /// given up, because the others are likelier to be returned to. The lock must be held,
    /// and is given up while waiting.
    fn claim(self: *Engine, ids: []const TokenId) Choice {
        while (true) {
            var pick: ?usize = null;
            var keep: usize = 0;
            var rewind = false;
            var oldest: ?usize = null;

            for (self.slots, 0..) |*slot, i| {
                if (slot.busy) continue;
                if (oldest == null or slot.used < self.slots[oldest.?].used) oldest = i;

                const fit = offer(slot.history.items, slot.marked, ids);
                if (fit.keep > keep) {
                    keep = fit.keep;
                    pick = i;
                    rewind = fit.rewound;
                }
            }

            const index = pick orelse oldest orelse {
                self.waiting += 1;
                defer self.waiting -= 1;
                self.freed.waitUncancelable(self.io, &self.mutex);
                continue;
            };

            self.tick += 1;
            const slot = &self.slots[index];
            slot.busy = true;
            slot.used = self.tick;
            // Either way the mark is spent: this prompt lays down the next one.
            defer slot.marked = 0;

            slot.reused = keep;
            if (pick == null or slot.stale) {
                slot.stale = false;
                slot.history.clearRetainingCapacity();
                slot.reused = 0;
                return .{ .slot = index, .keep = 0, .rewound = false, .reread = keep };
            }
            slot.history.shrinkRetainingCapacity(keep);
            return .{ .slot = index, .keep = keep, .rewound = rewind };
        }
    }

    /// What a slot offers a prompt: how much of it is already in the state, and whether
    /// getting there means putting the state back to the mark.
    const Offer = struct { keep: usize, rewound: bool };

    /// Takes no slot, so the choice can be tested without a model behind it.
    fn offer(history: []const TokenId, marked: usize, ids: []const TokenId) Offer {
        const live = reusable(history, ids);

        // The mark is only worth taking if it beats the live state AND leaves a token to
        // prefill, since the state cannot be put back any further than the mark itself.
        if (marked > 0 and marked <= history.len and marked < ids.len) {
            const back = reusable(history[0..marked], ids);
            if (back > live) return .{ .keep = back, .rewound = true };
        }
        return .{ .keep = live, .rewound = false };
    }

    /// How much of a history a state can keep.
    ///
    /// The recurrent state cannot be rewound, so only a prompt that EXTENDS what the state
    /// already saw is reusable. Anything else starts over. That matches how a harness talks:
    /// it resends the conversation so far and adds to the end. A prompt that matches the
    /// whole history reuses nothing, because the state has already taken its last token in
    /// and feeding that token again would count it twice.
    fn reusable(history: []const TokenId, ids: []const TokenId) usize {
        if (history.len == 0) return 0;
        if (history.len >= ids.len) return 0;
        if (!std.mem.eql(TokenId, history, ids[0..history.len])) return 0;
        return history.len;
    }
};

/// One connection's reply channel. Requests on a connection are sequential, so a session
/// holds at most one slot at a time and gives it up as soon as the reply ends.
pub const Session = struct {
    engine: *Engine,
    slot: ?usize,
    /// Whether the dispatcher counts this reply.
    entered: bool = false,
    prng: std.Random.DefaultPrng,
    request_prng: std.Random.DefaultPrng = undefined,
    sampler: augur.sample.Sampler,
    /// Scratch for the text of the token just produced.
    piece: std.ArrayList(u8),
    budget: ?u32,
    produced: u32,
    ending: Ending,
    /// The token this reply is waiting to have carried into its state, if any.
    pending: ?u32,
    ticket: u64 = 0,
    /// Tokens of this reply's prompt still to read, or zero when it is not reading one.
    reading: usize,
    /// Whether this reply is counted in the engine's decoder tally.
    decoding: bool,
    /// Whether the last wait for this reply ended without it.
    late: bool,
    /// Left by a pass that failed, so every member of it learns rather than only the leader.
    fault: ?Error,
    /// Whether passes draft and check tokens, which they do for greedy replies on a model with
    /// a drafting head.
    speculating: bool,
    thought: augur.Thinking = .{},
    /// Drafts the last pass settled, `drafts[0..accepted]`. The state holds them already, so
    /// the reply only has to give them out, `queued` of them have gone.
    drafts: [max_drafts]u32,
    accepted: usize,
    queued: usize,
    /// The most drafts the next pass may take.
    room: usize,
    /// Bytes of a character that its token began and a later one finishes.
    held: std.ArrayList(u8),
    /// Clock readings of this reply, in nanoseconds: when it began, and when its first and its
    /// last token came out. `prompt_n` and `cache_n` count the prompt tokens prefilled and reused.
    t_begin: u64 = 0,
    t_first: u64 = 0,
    t_last: u64 = 0,
    prompt_n: u32 = 0,
    cache_n: u32 = 0,
    /// The part of `prompt_n` that a swap made the model read again. It is billed as cached.
    reread_n: u32 = 0,
    /// Asked while the reply waits for its model.
    cancel: ?serve.Reply.Cancel = null,
    /// When to try again after `error.Busy`.
    retry_after_ns: u64 = 0,

    pub fn deinit(self: *Session) void {
        self.release();
        self.engine.forget(self);
        self.sampler.deinit(self.engine.gpa);
        self.piece.deinit(self.engine.gpa);
        self.held.deinit(self.engine.gpa);
    }

    pub fn backend(self: *Session) serve.Reply.Backend {
        return .{
            .ptr = self,
            .model = self.engine.name,
            .window = self.engine.window,
            .features = .{ .tools = self.engine.text.features.tools, .reasoning = self.engine.text.features.reasoning },
            .reasoning_opens = self.engine.text.reasoning_opens,
            .thinking_switch = self.engine.text.thinking_switch,
            .dialect = self.engine.text.dialect,
            .vtable = &vtable,
        };
    }

    const vtable: serve.Reply.Backend.VTable = .{
        .start = startThunk,
        .next = nextThunk,
        .ending = endingThunk,
        .count = countThunk,
        .render = renderThunk,
        .timings = timingsThunk,
        .cached = cachedThunk,
        .finished = finishedThunk,
        .attend = attendThunk,
        .retry_after = retryThunk,
    };

    fn attendThunk(ptr: *anyopaque, cancel: ?serve.Reply.Cancel) void {
        const self: *Session = @ptrCast(@alignCast(ptr));
        self.cancel = cancel;
    }

    fn retryThunk(ptr: *anyopaque) u64 {
        const self: *Session = @ptrCast(@alignCast(ptr));
        return self.retry_after_ns;
    }

    fn cachedThunk(ptr: *anyopaque) u32 {
        const self: *Session = @ptrCast(@alignCast(ptr));
        return self.cache_n + self.reread_n;
    }

    fn finishedThunk(ptr: *anyopaque, outcome: serve.metrics.Outcome) void {
        const self: *Session = @ptrCast(@alignCast(ptr));
        const engine = self.engine;
        // A stop sequence or a client that left ends a reply before the model does.
        self.release();
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);
        engine.totals.outcomes.getPtr(outcome).* += 1;
        // A request that was refused before it began has no duration.
        if (self.t_begin != 0) engine.totals.duration.observe(tick() - self.t_begin);
        self.t_begin = 0;
    }

    fn startThunk(ptr: *anyopaque, prompt: []const u8, options: Options) anyerror!u32 {
        const self: *Session = @ptrCast(@alignCast(ptr));
        return self.start(prompt, options);
    }

    fn nextThunk(ptr: *anyopaque) anyerror!?[]const u8 {
        const self: *Session = @ptrCast(@alignCast(ptr));
        return self.next();
    }

    fn endingThunk(ptr: *anyopaque) Ending {
        const self: *Session = @ptrCast(@alignCast(ptr));
        return self.ending;
    }

    fn renderThunk(ptr: *anyopaque, gpa: std.mem.Allocator, conversation: chat.Conversation, generation_prompt: bool) anyerror![]u8 {
        const self: *Session = @ptrCast(@alignCast(ptr));
        return self.engine.text.render(gpa, conversation, generation_prompt);
    }

    fn timingsThunk(ptr: *anyopaque) ?serve.openai.Timings {
        const self: *Session = @ptrCast(@alignCast(ptr));
        if (self.produced == 0) return null;
        const ms = @as(f64, @floatFromInt(self.t_last -| self.t_first)) / 1e6;
        const steps: f64 = @floatFromInt(self.produced - 1);
        return .{
            .cache_n = self.cache_n,
            .prompt_n = self.prompt_n,
            .prompt_ms = @as(f64, @floatFromInt(self.t_first -| self.t_begin)) / 1e6,
            .predicted_n = self.produced,
            .predicted_ms = ms,
            .predicted_per_token_ms = if (steps > 0) ms / steps else 0,
            .predicted_per_second = if (ms > 0) steps * 1000.0 / ms else 0,
        };
    }

    fn countThunk(ptr: *anyopaque, text: []const u8) anyerror!u32 {
        const self: *Session = @ptrCast(@alignCast(ptr));
        const ids = try self.engine.tokenize(text);
        defer self.engine.gpa.free(ids);
        return @intCast(ids.len);
    }

    pub fn start(self: *Session, prompt: []const u8, options: Options) Error!u32 {
        const engine = self.engine;
        const ids = try engine.tokenize(prompt);
        defer engine.gpa.free(ids);

        const budget = options.max_tokens orelse 0;
        if (ids.len + 1 > engine.window) return error.WindowTooSmall;

        self.thought = .{};
        if (options.max_thinking_tokens orelse engine.max_thinking_tokens) |limit| {
            const mistral = engine.text.dialect == .mistral;
            const begin = try engine.tokenize(if (mistral) "[THINK]" else "<think>");
            defer engine.gpa.free(begin);
            const end = try engine.tokenize(if (mistral) "[/THINK]" else "</think>");
            defer engine.gpa.free(end);
            if (begin.len != 1 or end.len != 1 or begin[0] == end[0]) return error.Unsupported;
            const settings = augur.Thinking.Options{ .marks = .{ .start = begin[0], .end = end[0] }, .limit = limit };
            self.thought = settings.begin(ids, null) catch return error.Unsupported;
        }
        if (options.seed) |seed| self.request_prng = .init(seed);
        try self.configure(options);
        self.budget = if (budget == 0) null else budget;
        self.produced = 0;
        self.t_begin = tick();
        self.t_first = 0;
        self.t_last = 0;
        self.ending = .stop;
        self.accepted = 0;
        self.queued = 0;
        self.held.clearRetainingCapacity();

        // The reply before this one on the same connection is over, and holding its slot any
        // longer would keep it from the queue.
        self.release();
        try self.enter();

        engine.mutex.lockUncancelable(engine.io);
        const choice = engine.claim(ids);
        engine.mutex.unlock(engine.io);
        self.slot = choice.slot;

        const slot = &engine.slots[choice.slot];
        errdefer self.spoil();
        self.cache_n = @intCast(choice.keep);
        self.reread_n = @intCast(choice.reread);
        self.prompt_n = @intCast(ids.len - choice.keep);
        if (engine.log) |log| log.emit(.{ .prompt = .{
            .model = engine.name,
            .slot = choice.slot,
            .tokens = ids.len,
            .reused = choice.keep,
            .rewound = choice.rewound,
            .reread = choice.reread,
        } });

        // Reserved first so a chunk can never land in the state without landing in the
        // history, which would leave the two out of step for the next request.
        try slot.history.ensureTotalCapacity(engine.gpa, ids.len);

        // Cleared however this returns, so a read that fails does not hold anyone back.
        defer self.standAside(0);

        var from: Engine.From = if (choice.keep == 0) .start else if (choice.rewound) .mark else .here;
        var at = choice.keep;
        while (at < ids.len) {
            self.standAside(ids.len - at);
            var end: usize = undefined;
            const spent = spent: {
                engine.take();
                defer engine.give();
                end = @min(at + engine.nextSpan(), ids.len);
                break :spent try engine.submit(.{ .prompt = .{ .slot = slot, .ids = ids[at..end], .from = from } });
            };
            from = .here;

            slot.history.appendSliceAssumeCapacity(ids[at..end]);
            at = end;
            engine.shareWith(spent);
        }

        {
            engine.take();
            defer engine.give();
            _ = try engine.submit(.{ .head = slot });
            if (slot.mark != null) slot.marked = ids.len;
        }

        self.beginDecoding();
        self.countPrompt();
        return @intCast(ids.len);
    }

    /// Waits until the model is where it runs.
    fn enter(self: *Session) Error!void {
        const engine = self.engine;
        engine.countWaiting(1);
        defer engine.countWaiting(-1);
        var visit: dispatch.Visit = .{ .cancel = self.cancel };
        defer self.retry_after_ns = visit.retry_after_ns;
        try engine.dispatcher.admit(&engine.box, &visit);
        self.entered = true;
    }

    pub fn next(self: *Session) Error!?[]const u8 {
        const piece = self.step() catch |err| {
            self.release();
            return err;
        };
        if (piece == null) self.release();
        return piece;
    }

    fn step(self: *Session) Error!?[]const u8 {
        const engine = self.engine;
        const index = self.slot orelse return null;
        const slot = &engine.slots[index];

        if (self.budget) |limit| {
            if (self.produced >= limit) {
                self.ending = .budget;
                return null;
            }
        }
        if (slot.history.items.len + 1 >= engine.window) {
            self.ending = .budget;
            return null;
        }

        // A draft that the last pass settled is in the state already, so it is only given out.
        const settled = self.queued < self.accepted;

        // No lock here. The logits, the piece and the history all belong to the slot this
        // reply is holding, and `carry` takes the engine for the pass itself.
        const token = if (settled)
            self.drafts[self.queued]
        else if (self.thought.force(self.produced)) |mark|
            mark
        else if (self.speculating)
            augur.sample.argmaxWide(engine.eng.logits(slot.state))
        else
            self.sampler.pick(engine.eng.logits(slot.state));
        if (engine.text.isStop(token)) {
            self.ending = .stop;
            return null;
        }

        self.thought.observe(token);
        self.piece.clearRetainingCapacity();
        try engine.text.decodeToken(token, false, &self.piece, engine.gpa);
        if (engine.text.holdback) try self.holdBack();

        if (settled) {
            self.queued += 1;
        } else {
            self.accepted = 0;
            self.queued = 0;
            const margin = engine.eng.info.max_drafts + 3;
            self.room = if (self.speculating and slot.history.items.len + margin < engine.window) engine.eng.info.max_drafts else 0;
            self.room = self.thought.room(self.room);
            if (self.budget) |limit| self.room = @min(self.room, limit - self.produced - 1);
            try slot.history.ensureUnusedCapacity(engine.gpa, 1 + self.room);
            try self.carry(token);
            slot.history.appendAssumeCapacity(@intCast(token));
            for (self.drafts[0..self.accepted]) |draft| slot.history.appendAssumeCapacity(draft);
        }
        self.produced += 1;
        self.t_last = tick();
        if (self.produced == 1) self.t_first = self.t_last;
        self.countToken();
        return self.piece.items;
    }

    fn countPrompt(self: *Session) void {
        const engine = self.engine;
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);
        engine.totals.prompt(self.prompt_n - self.reread_n, self.cache_n, self.reread_n);
    }

    fn countToken(self: *Session) void {
        const engine = self.engine;
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);
        engine.totals.output += 1;
        if (self.produced == 1) engine.totals.first_token.observe(self.t_first - self.t_begin);
    }

    /// Keeps back the end of the piece when it stops inside a character, and puts what the
    /// last token held back in front of it.
    fn holdBack(self: *Session) Error!void {
        const gpa = self.engine.gpa;
        try self.held.appendSlice(gpa, self.piece.items);
        const whole = completeLen(self.held.items);
        self.piece.clearRetainingCapacity();
        try self.piece.appendSlice(gpa, self.held.items[0..whole]);
        const rest = self.held.items.len - whole;
        std.mem.copyForwards(u8, self.held.items[0..rest], self.held.items[whole..]);
        self.held.shrinkRetainingCapacity(rest);
    }

    /// Has the token carried into this reply's state, sharing the pass with whoever else is
    /// ready. Returns once the state has moved on and the next logits are in it.
    fn carry(self: *Session, token: u32) Error!void {
        const engine = self.engine;
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);

        self.pending = token;
        self.late = false;
        self.ticket = engine.next_ticket;
        engine.next_ticket += 1;
        // The leader of the next pass can wait for this token.
        engine.done.broadcast(engine.io);
        while (self.pending != null) {
            if (engine.running) {
                // Waiting here rather than queueing on the lock is the whole point: the
                // reply leading the next pass can see this one and take it along.
                engine.done.waitUncancelable(engine.io, &engine.mutex);
                continue;
            }
            const rest = engine.patience(tick());
            if (rest > 0) {
                engine.done.waitTimeout(engine.io, &engine.mutex, .{ .duration = .{ .raw = .fromNanoseconds(rest), .clock = .awake } }) catch |err| switch (err) {
                    error.Timeout => {},
                    error.Canceled => {
                        engine.io.recancel();
                        engine.pass_ns = 0;
                    },
                };
                continue;
            }

            engine.running = true;
            const count = engine.gather();
            // Given up for the length of the pass so the others can put their hands up and
            // be gathered by the pass after it.
            engine.mutex.unlock(engine.io);

            var failure: ?Error = null;
            const spent = engine.submit(.{ .decode = count }) catch |err| spent: {
                failure = err;
                break :spent 0;
            };

            engine.mutex.lockUncancelable(engine.io);
            engine.decode_ns += spent;
            engine.decode_tokens += count;
            if (count > 1 and failure == null) engine.totals.shared_passes += 1;
            if (failure == null and count < engine.totals.passes_by_width.len) {
                engine.totals.passes_by_width[count] += 1;
                engine.totals.ns_by_width[count] += spent;
            }
            engine.settle(count, failure);
            engine.pass_end = tick();
            engine.pass_ns = spent;
            engine.running = false;
            engine.done.broadcast(engine.io);
        }
        if (self.fault) |err| {
            self.fault = null;
            return err;
        }
    }

    /// Says how much of this reply's prompt is left to read, and gives way at this chunk
    /// boundary to any prompt less than half as long.
    ///
    /// The part already read stays in the slot and the history tracks it chunk by chunk, so
    /// giving way costs nothing at all: the read goes on afterwards from where it stopped.
    /// Called with zero, it only says the read is over.
    fn standAside(self: *Session, left: usize) void {
        const engine = self.engine;
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);

        self.reading = left;
        engine.done.broadcast(engine.io);
        while (engine.outranked(self)) engine.done.waitUncancelable(engine.io, &engine.mutex);
    }

    fn beginDecoding(self: *Session) void {
        const engine = self.engine;
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);
        if (self.decoding) return;
        self.decoding = true;
        engine.decoders += 1;
    }

    /// Drops what the slot holds after its prompt failed, since the state and the history may no
    /// longer agree, and gives it back.
    fn spoil(self: *Session) void {
        const engine = self.engine;
        const slot = &engine.slots[self.slot orelse return];
        engine.mutex.lockUncancelable(engine.io);
        slot.history.clearRetainingCapacity();
        slot.marked = 0;
        engine.mutex.unlock(engine.io);
        self.release();
    }

    /// Gives the slot back. Safe to call more than once, and called when a connection ends
    /// so a client that leaves part way through does not hold one.
    fn release(self: *Session) void {
        self.freeSlot();
        if (!self.entered) return;
        self.entered = false;
        self.engine.dispatcher.leave(&self.engine.box);
    }

    fn freeSlot(self: *Session) void {
        const index = self.slot orelse return;
        self.slot = null;

        const engine = self.engine;
        engine.mutex.lockUncancelable(engine.io);
        defer engine.mutex.unlock(engine.io);
        engine.slots[index].busy = false;
        var line: [320]u8 = undefined;
        const about = engine.eng.report(engine.slots[index].state, &line);
        if (about.len > 0) if (engine.log) |log| log.emit(.{ .reply = .{ .model = engine.name, .slot = index, .text = about } });
        if (self.decoding) {
            self.decoding = false;
            engine.decoders -= 1;
        }
        engine.freed.signal(engine.io);
        // A prompt measuring out a share may be waiting on the reply that just stopped.
        engine.done.broadcast(engine.io);
    }

    fn configure(self: *Session, options: Options) Error!void {
        const asked: augur.sample.Override = .{ .temperature = options.temperature, .top_p = options.top_p, .top_k = options.top_k, .min_p = options.min_p };
        const config = asked.over(self.engine.defaults);

        self.sampler.deinit(self.engine.gpa);
        self.sampler = try augur.sample.Sampler.init(
            self.engine.gpa,
            config,
            self.engine.eng.info.vocab,
            if (options.seed != null) self.request_prng.random() else self.prng.random(),
        );
        self.speculating = self.engine.eng.info.capabilities.speculate and config.temperature <= 0;
    }
};

const unchunked_span = 64;

/// Most drafts one pass may take.
const max_drafts = 8;

/// Most replies that one pass carries.
const max_wave = 64;

/// Length of the part of `bytes` that does not end inside a character.
fn completeLen(bytes: []const u8) usize {
    var back: usize = 0;
    while (back < bytes.len and back < 4) {
        back += 1;
        const c = bytes[bytes.len - back];
        if (c & 0xC0 == 0x80) continue;
        const need: usize = if (c < 0x80) 1 else if (c >= 0xF0) 4 else if (c >= 0xE0) 3 else if (c >= 0xC0) 2 else 1;
        return if (need > back) bytes.len - back else bytes.len;
    }
    return bytes.len;
}

/// A prompt chunk leaves the decoding replies this fraction of what it cost, as one over
/// the number: two is half, which is what Strata settled on for the same reason.
const decode_share = 2;

// One engine owns this history. The pass leader is its sole writer.
const Routing = struct {
    enabled: bool = false,
    single: bool = false,
    ns: [2]f64 = @splat(0),
    steps: usize = 0,

    fn init(self: *Routing, times: [2][3]u64, agree: bool) void {
        self.* = .{ .enabled = agree };
        for (times, 0..) |samples, i| {
            var sorted = samples;
            std.mem.sort(u64, &sorted, {}, std.sort.asc(u64));
            self.ns[i] = @floatFromInt(sorted[1]);
        }
        self.single = agree and self.ns[1] < self.ns[0] * 0.95;
    }

    fn pick(self: *Routing) bool {
        self.steps +%= 1;
        return if (self.steps % 32 == 0) !self.single else self.single;
    }

    fn observe(self: *Routing, single: bool, elapsed: u64) void {
        const i = @intFromBool(single);
        const old = self.ns[i];
        self.ns[i] += (std.math.clamp(@as(f64, @floatFromInt(elapsed)), old / 2, old * 2) - old) / 4;
        if (self.ns[@intFromBool(!self.single)] < self.ns[@intFromBool(self.single)] * 0.95)
            self.single = !self.single;
    }
};

test "routing ignores cold outliers, probes alternatives and keeps batch on disagreement" {
    var r = Routing{};
    const times = [2][3]u64{ .{ 100, 105, 99 }, .{ 80, 81, 900 } };
    r.init(times, true);
    try testing.expect(r.single);
    for (0..31) |_| try testing.expect(r.pick());
    try testing.expect(!r.pick());
    for (0..8) |_| r.observe(true, 150);
    try testing.expect(!r.single);
    r.init(times, false);
    try testing.expect(!r.enabled and !r.single);
    r.init(.{ .{ 100, 100, 100 }, .{ 96, 96, 96 } }, true);
    try testing.expect(!r.single);
}

const testing = std.testing;

test "a prompt that extends the history reuses all of it" {
    const history = [_]TokenId{ 1, 2, 3 };
    const ids = [_]TokenId{ 1, 2, 3, 4 };
    const got = Engine.offer(&history, 0, &ids);
    try testing.expectEqual(@as(usize, 3), got.keep);
    try testing.expect(!got.rewound);
}

test "a prompt matching the whole history reuses none of it" {
    // The state has already taken token 3 in, and feeding it again would count it twice.
    const history = [_]TokenId{ 1, 2, 3 };
    const ids = [_]TokenId{ 1, 2, 3 };
    try testing.expectEqual(@as(usize, 0), Engine.offer(&history, 0, &ids).keep);
}

test "a prompt shorter than the history reuses none of it" {
    const history = [_]TokenId{ 1, 2, 3, 4 };
    const ids = [_]TokenId{ 1, 2 };
    try testing.expectEqual(@as(usize, 0), Engine.offer(&history, 0, &ids).keep);
}

test "a prompt that parts from the history reuses none of it" {
    const history = [_]TokenId{ 1, 2, 3 };
    const ids = [_]TokenId{ 1, 9, 3, 4 };
    try testing.expectEqual(@as(usize, 0), Engine.offer(&history, 0, &ids).keep);
}

test "a stripped history falls back to the turn mark" {
    // The slot saw a prompt of 3 and then a reply of 3, and the next prompt keeps the
    // prompt but drops the reply's thinking, so it parts at token 4.
    const history = [_]TokenId{ 1, 2, 3, 70, 71, 72 };
    const ids = [_]TokenId{ 1, 2, 3, 71, 72, 8, 9 };

    try testing.expectEqual(@as(usize, 0), Engine.offer(&history, 0, &ids).keep);

    const got = Engine.offer(&history, 3, &ids);
    try testing.expectEqual(@as(usize, 3), got.keep);
    try testing.expect(got.rewound);
}

test "the live state wins when it reaches further than the mark" {
    const history = [_]TokenId{ 1, 2, 3, 4, 5 };
    const ids = [_]TokenId{ 1, 2, 3, 4, 5, 6 };
    const got = Engine.offer(&history, 3, &ids);
    try testing.expectEqual(@as(usize, 5), got.keep);
    try testing.expect(!got.rewound);
}

test "a mark that leaves nothing to prefill is not taken" {
    const history = [_]TokenId{ 1, 2, 3, 70 };
    const ids = [_]TokenId{ 1, 2, 3 };
    const got = Engine.offer(&history, 3, &ids);
    try testing.expectEqual(@as(usize, 0), got.keep);
    try testing.expect(!got.rewound);
}

test "a mark whose own prefix parts from the prompt is not taken" {
    const history = [_]TokenId{ 1, 2, 3, 70, 71 };
    const ids = [_]TokenId{ 1, 9, 3, 4, 5 };
    try testing.expectEqual(@as(usize, 0), Engine.offer(&history, 3, &ids).keep);
}

const Script = struct {
    ids: []const u32,
    fn tokenize(ptr: *anyopaque, gpa: std.mem.Allocator, _: []const u8) api.TextError![]u32 {
        const self: *Script = @ptrCast(@alignCast(ptr));
        return gpa.dupe(u32, self.ids);
    }
    fn prompt(_: *anyopaque, _: std.mem.Allocator, _: api.Prompt) api.TextError![]u32 {
        return error.Unsupported;
    }
    fn decode(_: *anyopaque, id: u32, _: bool, out: *std.ArrayList(u8), gpa: std.mem.Allocator) api.TextError!void {
        try out.print(gpa, "{d} ", .{id});
    }
    fn stop(_: *anyopaque, _: u32) bool {
        return false;
    }
    fn render(_: *anyopaque, gpa: std.mem.Allocator, _: chat.Conversation, _: bool) api.TextError![]u8 {
        return gpa.dupe(u8, "");
    }
    const vtable: api.Text.VTable = .{ .tokenize = tokenize, .prompt = prompt, .decode_token = decode, .is_stop = stop, .render = render };
};

fn replyWith(exec: augur.Context, width: u32, out: *std.ArrayList(u8)) !void {
    const gpa = testing.allocator;
    var fixture = try augur.test_support.Fixture.load(gpa);
    defer fixture.deinit(gpa);
    var glm = augur.engine_glm.Glm.init(gpa, exec, fixture.shape(), fixture.weights(), 0, width);
    defer glm.deinit();
    var script: Script = .{ .ids = &.{ 1, 5, 9 } };
    const text: api.Text = .{ .ptr = &script, .vtable = &Script.vtable, .reasoning_opens = false, .features = .{ .tools = false, .reasoning = false } };
    var engine = try Engine.init(gpa, testing.io, glm.interface(), text, 16, "tiny", .{ .temperature = 0 }, 1, 1);
    defer engine.deinit();
    var dispatcher: Dispatcher = .init(gpa, testing.io);
    defer dispatcher.deinit();
    try engine.attach(&dispatcher, 1);
    const thread = try std.Thread.spawn(.{}, Dispatcher.run, .{&dispatcher});
    defer thread.join();
    defer dispatcher.stop(0);

    const session = try engine.open();
    defer engine.close(session);
    _ = try session.start("x", .{ .max_tokens = 4 });
    while (try session.next()) |piece| try out.appendSlice(gpa, piece);
    session.backend().finished(.length);

    var room: [1]serve.metrics.Slot = undefined;
    const totals = engine.sample(&room).totals;
    try testing.expectEqual(3, totals.computed);
    try testing.expectEqual(0, totals.cached);
    try testing.expectEqual(1, totals.misses);
    try testing.expectEqual(4, totals.output);
    try testing.expectEqual(1, totals.outcomes.get(.length));
    var first: u64 = 0;
    for (totals.first_token.counts) |n| first += n;
    try testing.expectEqual(1, first);
}

test "a server engine without chunks answers as one with chunks" {
    var host = try augur.test_support.Scope.init(testing.allocator);
    defer host.deinit();
    var plain: std.ArrayList(u8) = .empty;
    defer plain.deinit(testing.allocator);
    var chunked: std.ArrayList(u8) = .empty;
    defer chunked.deinit(testing.allocator);
    try replyWith(.{ .compute = &host.engine }, 0, &plain);
    try replyWith(.{ .compute = &host.engine }, 2, &chunked);
    try testing.expect(plain.items.len > 0);
    try testing.expectEqualStrings(chunked.items, plain.items);
}

fn warmupWith(exec: augur.Context, width: u32) !void {
    const gpa = testing.allocator;
    var fixture = try augur.test_support.Fixture.load(gpa);
    defer fixture.deinit(gpa);
    var glm = augur.engine_glm.Glm.init(gpa, exec, fixture.shape(), fixture.weights(), 0, width);
    defer glm.deinit();
    var script: Script = .{ .ids = &.{ 1, 5, 9 } };
    const text: api.Text = .{ .ptr = &script, .vtable = &Script.vtable, .reasoning_opens = false, .features = .{ .tools = false, .reasoning = false } };
    var engine = try Engine.init(gpa, testing.io, glm.interface(), text, 16, "tiny", .{ .temperature = 0 }, 1, 1);
    defer engine.deinit();
    try engine.warmup();
}

test "warmup runs before any reply exists, with and without chunks" {
    var host = try augur.test_support.Scope.init(testing.allocator);
    defer host.deinit();
    try warmupWith(.{ .compute = &host.engine }, 0);
    try warmupWith(.{ .compute = &host.engine }, 2);
}

test "a piece is cut before a character that is not finished" {
    try testing.expectEqual(@as(usize, 2), completeLen("ab"));
    try testing.expectEqual(@as(usize, 1), completeLen("a\xe3"));
    try testing.expectEqual(@as(usize, 1), completeLen("a\xe3\x81"));
    try testing.expectEqual(@as(usize, 4), completeLen("a\xe3\x81\x82"));
    try testing.expectEqual(@as(usize, 0), completeLen("\xf0\x9f\x98"));
    try testing.expectEqual(@as(usize, 4), completeLen("\xf0\x9f\x98\x80"));
    try testing.expectEqual(@as(usize, 0), completeLen(""));
}

test "a resident prompt span grows on publication and resets on fallback" {
    var engine: Engine = undefined;
    engine.prompt_rows = 0;
    engine.decoders = 0;
    engine.eng.info.capabilities.chunked = false;
    var width = std.atomic.Value(usize).init(0);
    engine.prompt_span = &width;
    try testing.expectEqual(64, engine.span());
    width.store(2048, .release);
    try testing.expectEqual(2048, engine.span());
    engine.eng.info.capabilities.chunked = true;
    engine.eng.info.chunk_width = 32;
    try testing.expectEqual(32, engine.span());
    engine.eng.info.capabilities.chunked = false;
    width.store(0, .release);
    try testing.expectEqual(64, engine.span());
    // A model with wide passes gets a job as wide as one pass, and a narrow one keeps 64.
    engine.prompt_rows = 256;
    try testing.expectEqual(256, engine.span());
    engine.decoders = 1;
    try testing.expectEqual(64, engine.span());
    engine.decoders = 0;
    engine.prompt_rows = 32;
    try testing.expectEqual(64, engine.span());
}

test "server engine keeps the single draft path between shared passes" {
    const Calls = struct {
        plain: usize = 0,
        shared: usize = 0,
        draft: usize = 0,

        fn step(ptr: *anyopaque, _: *api.State, _: u32) api.Error!void {
            const calls: *@This() = @ptrCast(@alignCast(ptr));
            calls.plain += 1;
        }
        fn many(ptr: *anyopaque, _: *api.State, _: u32, _: usize, _: []u32) api.Error!usize {
            const calls: *@This() = @ptrCast(@alignCast(ptr));
            calls.draft += 1;
            return 0;
        }
        fn batch(ptr: *anyopaque, states: []const *api.State, _: []const u32) api.Error!void {
            const calls: *@This() = @ptrCast(@alignCast(ptr));
            calls.shared += states.len;
        }
    };
    var calls = Calls{};
    var table: api.Engine.VTable = undefined;
    table.step = Calls.step;
    table.step_batch = Calls.batch;
    table.step_many = Calls.many;
    var lead: Session = undefined;
    lead.speculating = true;
    lead.room = 1;
    var peer: Session = undefined;
    var wave = [_]*Session{ &lead, &peer };
    var owners = [_]*api.State{ @ptrCast(&lead), @ptrCast(&peer) };
    var tokens = [_]u32{ 4, 7 };
    var engine: Engine = undefined;
    engine.eng = .{ .ptr = &calls, .vtable = &table, .info = .{
        .vocab = 8,
        .context = 32,
        .chunk_width = 2,
        .max_drafts = 1,
        .capabilities = .{ .batch = true, .chunked = false, .copy = true, .rewind = true, .speculate = true },
    } };
    engine.wave = &wave;
    engine.owners = &owners;
    engine.carried = &tokens;
    try engine.run(1);
    try engine.run(2);
    try engine.run(1);
    lead.speculating = false;
    try engine.run(1);
    try testing.expectEqual(Calls{ .plain = 1, .shared = 2, .draft = 2 }, calls);
}

test "a pass waits for replies that choose a token, but not again for one that was late" {
    var engine: Engine = undefined;
    engine.nemo = null;
    engine.eng.info.chunk_width = 8;
    engine.eng.info.capabilities.batch = true;
    engine.pass_end = 1000;
    engine.pass_ns = 400;
    var sessions: [3]Session = undefined;
    var list: [3]*Session = .{ &sessions[0], &sessions[1], &sessions[2] };
    engine.sessions = .initBuffer(&list);
    engine.sessions.items.len = 3;
    for (&sessions) |*session| {
        session.pending = 1;
        session.decoding = true;
        session.late = false;
    }
    try testing.expectEqual(0, engine.patience(1010));
    sessions[1].pending = null;
    try testing.expectEqual(90, engine.patience(1010));
    // A reply that still reads its prompt is not waited for.
    sessions[1].decoding = false;
    try testing.expectEqual(0, engine.patience(1010));
    sessions[1].decoding = true;
    try testing.expectEqual(0, engine.patience(1100));
    try testing.expect(sessions[1].late and !sessions[0].late);
    try testing.expectEqual(0, engine.patience(1010));
    sessions[2].pending = null;
    try testing.expectEqual(90, engine.patience(1010));
    engine.eng.info.capabilities.batch = false;
    try testing.expectEqual(0, engine.patience(1010));
}

test "Nemo gathers the oldest waiting chat below the shared width" {
    const width = augur.engine_nemo.resident.batch_min;
    var model: augur.engine_nemo.Nemo = undefined;
    var engine: Engine = undefined;
    engine.nemo = &model;
    engine.eng.info.chunk_width = width;
    var slots: [width]Slot = undefined;
    var sessions: [width]Session = undefined;
    var list: [width]*Session = undefined;
    var wave: [width]*Session = undefined;
    var owners: [width]*api.State = undefined;
    var tokens: [width]u32 = undefined;
    engine.slots = &slots;
    engine.wave = &wave;
    engine.owners = &owners;
    engine.carried = &tokens;
    engine.sessions = .initBuffer(&list);
    engine.sessions.items.len = width;
    for (&sessions, 0..) |*session, i| {
        list[i] = session;
        session.pending = @intCast(i);
        session.ticket = width - i;
        session.slot = i;
        slots[i].state = @ptrCast(session);
    }
    try testing.expectEqual(width, engine.gather());
    sessions[0].pending = null;
    var left: usize = width - 1;
    while (left > 0) : (left -= 1) {
        try testing.expectEqual(1, engine.gather());
        try testing.expectEqual(&sessions[left], wave[0]);
        try testing.expectEqual(slots[left].state, owners[0]);
        try testing.expectEqual(left, tokens[0]);
        engine.settle(1, null);
    }
}

test "server engine drafts for the whole wave when the model has a shared draft pass" {
    const Calls = struct {
        plain: usize = 0,
        shared: usize = 0,
        rooms: [2]usize = .{ 99, 99 },

        fn batch(ptr: *anyopaque, states: []const *api.State, _: []const u32) api.Error!void {
            const calls: *@This() = @ptrCast(@alignCast(ptr));
            calls.plain += states.len;
        }
        fn many(ptr: *anyopaque, states: []const *api.State, _: []const u32, rooms: []const usize, _: []const []u32, accepted: []usize) api.Error!void {
            const calls: *@This() = @ptrCast(@alignCast(ptr));
            calls.shared += states.len;
            @memcpy(&calls.rooms, rooms);
            for (accepted, 0..) |*a, i| a.* = i + 1;
        }
    };
    var calls = Calls{};
    var table: api.Engine.VTable = undefined;
    table.step_batch = Calls.batch;
    table.step_many_batch = Calls.many;
    var lead: Session = undefined;
    lead.speculating = true;
    lead.room = 3;
    lead.accepted = 0;
    var peer: Session = undefined;
    peer.speculating = false;
    peer.room = 2;
    peer.accepted = 0;
    var wave = [_]*Session{ &lead, &peer };
    var owners = [_]*api.State{ @ptrCast(&lead), @ptrCast(&peer) };
    var tokens = [_]u32{ 4, 7 };
    var engine: Engine = undefined;
    engine.eng = .{ .ptr = &calls, .vtable = &table, .info = .{
        .vocab = 8,
        .context = 32,
        .chunk_width = 2,
        .max_drafts = 3,
        .capabilities = .{ .batch = true, .chunked = false, .copy = true, .rewind = true, .speculate = true, .speculate_batch = true },
    } };
    engine.wave = &wave;
    engine.owners = &owners;
    engine.carried = &tokens;
    try engine.run(2);
    try testing.expectEqual(Calls{ .plain = 0, .shared = 2, .rooms = .{ 3, 0 } }, calls);
    try testing.expectEqual(@as(usize, 1), lead.accepted);
    try testing.expectEqual(@as(usize, 2), peer.accepted);
    // Nobody drafts, so the pass is a plain one.
    lead.speculating = false;
    try engine.run(2);
    try testing.expectEqual(@as(usize, 2), calls.plain);
}
