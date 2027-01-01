//! The Mistral 5 Nano model behind `engine.Engine`, and its tekken tokenizer behind
//! `engine.Text`.
//!
//! A state holds the main state and, when the checkpoint has a drafting head, the head with
//! its cache. A mark is a full copy of the main state plus the length of the head cache, so a
//! state goes back to the mark by copying and cutting the head cache.

const std = @import("std");
const tokenizer = @import("augur-tokenizer");
const chat = @import("augur-chat");
const engine = @import("engine.zig");
const gemv = @import("gemv.zig");
const Context = @import("Context.zig").Context;
const latent_moe = @import("latent_moe.zig");
const mxfp4_int = @import("mxfp4_int.zig");
const loader = @import("nemo_loader.zig");
const nemo = @import("nemo.zig");
const nemo_batch = @import("nemo_batch.zig");
const nemo_spec = @import("nemo_spec.zig");
const sample = @import("sample.zig");
const drafts = @import("drafts.zig");
const NemoConfig = @import("NemoConfig.zig").NemoConfig;

const Allocator = std.mem.Allocator;
/// The most states that one pass takes on the host.
pub const max_rows = nemo_batch.max_chats;
pub const resident = @import("nemo_resident/runtime.zig");
pub const requests = @import("nemo_resident/requests.zig");

pub const Nemo = struct {
    /// Copied into every state, so what it points at must outlive them.
    exec: Context,
    model: *const loader.NemoModel,
    config: NemoConfig,
    /// The drafting head. When set, every state carries a head cache, and `stepDrafts` drafts.
    mtp: ?*const loader.MtpWeights,
    depth: usize,
    /// Lets a state choose its number of drafts, up to `depth`.
    adaptive: bool = false,
    context: u64,
    /// Replaces the routed experts of the checkpoint in every state, for tests.
    experts: ?nemo.ExpertProvider = null,
    /// Replaces the routed experts of the drafting head, for tests.
    head_experts: ?latent_moe.Experts = null,
    /// Host integer kernels for the routed experts. Every state of the engine uses them, so they
    /// must outlive the states.
    kernels: ?*const mxfp4_int.Kernels = null,
    device_model: ?*resident.Model = null,
    /// When set, every pass of a state goes through these rows, also a pass of one token. Calls
    /// that use them must not overlap. A drafting head uses them too and then takes one state.
    rows: ?*nemo_batch.Batch = null,
    /// The most states that `stepBatch` takes when `rows` is set.
    row_slots: u32 = 0,
    /// States and marks that exist. They hold memory of `device_model`, so it can only change
    /// while there are none.
    open: usize = 0,

    /// The model and the weights must outlive the engine and every state it makes.
    pub fn init(
        exec: Context,
        model: *const loader.NemoModel,
        config: NemoConfig,
        mtp: ?*const loader.MtpWeights,
        depth: usize,
        context: u64,
    ) Nemo {
        return .{ .exec = exec, .model = model, .config = config, .mtp = mtp, .depth = depth, .context = context };
    }

    /// Makes the engine step its states through `batch`, which is also where they read prompts.
    /// `slots` is the number of states that step together, and a value below two leaves
    /// `stepBatch` out. `batch` must outlive the engine and every state.
    pub fn useRows(self: *Nemo, batch: *nemo_batch.Batch, slots: u32) void {
        std.debug.assert(self.device_model == null);
        std.debug.assert(slots <= max_rows and slots <= batch.width);
        std.debug.assert(self.mtp == null or slots == 1);
        self.rows = batch;
        self.row_slots = slots;
    }

    pub fn interface(self: *Nemo) engine.Engine {
        const drafting = self.mtp != null;
        const width = if (self.device_model != null and self.device_model.?.count >= 2)
            self.device_model.?.count
        else if (self.rows != null and self.row_slots >= 2) self.row_slots else 0;
        return .{
            .ptr = self,
            .vtable = &vtable,
            .info = .{
                .vocab = self.config.vocab_size,
                .context = self.context,
                .chunk_width = @intCast(width),
                .max_drafts = if (drafting) @intCast(self.depth) else 0,
                .sampling = .{ .temperature = 1, .top_p = 1, .top_k = 0, .min_p = 0.005 },
                .capabilities = .{ .rewind = true, .copy = self.device_model != null or !drafting, .batch = width != 0, .chunked = false, .speculate = drafting },
            },
        };
    }

    const Slot = struct {
        gpu: ?*resident.Slot,
        state: nemo.State,
        spec: ?nemo_spec.Speculator,
    };

    const Saved = struct {
        gpu: ?*resident.Mark,
        state: nemo.State,
        head_len: usize,
        hidden: []f32,
    };

    /// The main state behind a handle, for the code that reads model internals.
    pub fn concrete(state: *engine.State) *nemo.State {
        return &slotOf(state).state;
    }

    /// The speculator behind a handle, when the engine has a head.
    pub fn speculator(state: *engine.State) ?*nemo_spec.Speculator {
        return if (slotOf(state).spec) |*spec| spec else null;
    }

    fn deviceError(err: anyerror) engine.Error {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Unsupported => error.Unsupported,
            error.Malformed => error.Malformed,
            else => error.ResidentFailure,
        };
    }
    pub fn residentSlot(state: *engine.State) *resident.Slot {
        return slotOf(state).gpu.?;
    }
    fn slotOf(state: *engine.State) *Slot {
        return @ptrCast(@alignCast(state));
    }

    fn from(ptr: *anyopaque) *Nemo {
        return @ptrCast(@alignCast(ptr));
    }

    fn create(ptr: *anyopaque, gpa: Allocator, window: u32) engine.Error!*engine.State {
        const self = from(ptr);
        const slot = try gpa.create(Slot);
        errdefer gpa.destroy(slot);
        self.open += 1;
        errdefer self.open -= 1;
        slot.gpu = null;
        slot.spec = null;
        if (self.device_model) |owner| {
            slot.gpu = resident.Slot.create(gpa, &self.exec, owner, self.model, self.config, self.mtp, self.kernels orelse return error.Unsupported, window) catch |err| return deviceError(err);
            slot.gpu.?.adaptive = self.adaptive;
            return @ptrCast(slot);
        }
        slot.state = try nemo.State.alloc(gpa, &self.exec, self.model, self.config, window);
        errdefer slot.state.free();
        slot.state.expert_provider = self.experts;
        if (self.kernels) |kernels| try slot.state.useInteger(kernels);
        slot.spec = null;
        if (self.mtp) |weights| slot.spec = try nemo_spec.Speculator.init(gpa, &slot.state, weights, self.config, self.depth, self.rows);
        errdefer if (slot.spec) |*spec| spec.deinit();
        if (slot.spec) |*spec| {
            if (self.kernels) |kernels| try spec.useInteger(&slot.state, kernels);
            if (self.head_experts) |provided| spec.head.experts = provided;
            spec.adaptive = self.adaptive;
        }
        return @ptrCast(slot);
    }

    fn report(_: *anyopaque, state: *engine.State, out: []u8) []const u8 {
        if (slotOf(state).gpu) |gpu| return std.fmt.bufPrint(out, "mtp passes {d}, drafts {d}, accepted {d}", .{ gpu.passes, gpu.drafts, gpu.accepted }) catch "";
        const spec = slotOf(state).spec orelse return "";
        const s = spec.stats;
        return std.fmt.bufPrint(out, "mtp passes {d}, drafts {d}, accepted {d}", .{ s.passes, s.drafts, s.accepted }) catch "";
    }

    fn destroy(ptr: *anyopaque, gpa: Allocator, state: *engine.State) void {
        const slot = slotOf(state);
        from(ptr).open -= 1;
        if (slot.gpu) |gpu| {
            gpu.destroy(gpa);
            gpa.destroy(slot);
            return;
        }
        if (slot.spec) |*spec| spec.deinit();
        slot.state.free();
        gpa.destroy(slot);
    }

    fn reset(_: *anyopaque, state: *engine.State) void {
        const slot = slotOf(state);
        if (slot.gpu) |gpu| return gpu.reset();
        slot.state.reset();
        if (slot.spec) |*spec| spec.reset();
    }

    fn setOptions(_: *anyopaque, _: *engine.State, _: gemv.Options) void {}

    fn logits(_: *anyopaque, state: *engine.State) []const f32 {
        if (slotOf(state).gpu) |gpu| return gpu.scores;
        return slotOf(state).state.logits;
    }

    fn prefill(ptr: *anyopaque, state: *engine.State, ids: []const u32) engine.Error!void {
        const self = from(ptr);
        const slot = slotOf(state);
        if (slot.gpu) |gpu| return gpu.prefill(ids) catch |err| deviceError(err);
        if (self.rows) |rows| {
            if (ids.len == 0) return error.Malformed;
            const spec = if (slot.spec) |*s| s else return nemo_batch.prefill(rows, &slot.state, self.model, ids);
            if (slot.state.pos > 0) try spec.head.remember(self.model, ids[0], spec.hidden);
            _ = try spec.prefillRows(&slot.state, self.model, ids);
            return;
        }
        const spec = if (slot.spec) |*s| s else {
            _ = try nemo.prefill(&slot.state, self.model, ids);
            return;
        };
        if (ids.len == 0) return error.Malformed;
        // The head entry of the last position waits for the token that follows it, which is
        // the first of these.
        if (slot.state.pos > 0) try spec.head.remember(self.model, ids[0], spec.hidden);
        _ = try spec.prefill(&slot.state, self.model, ids);
    }

    fn advance(_: *anyopaque, _: *engine.State, _: []const u32) engine.Error!void {
        return error.Unsupported;
    }

    fn finish(_: *anyopaque, _: *engine.State) engine.Error!void {
        return error.Unsupported;
    }

    fn step(ptr: *anyopaque, state: *engine.State, token: u32) engine.Error!void {
        const self = from(ptr);
        const slot = slotOf(state);
        if (slot.gpu) |gpu| {
            var ask: drafts.Ask = .{ .room = 0, .out = &.{} };
            return gpu.step(token, &ask) catch |err| deviceError(err);
        }
        if (slot.spec) |*spec| {
            var ask: drafts.Ask = .{ .room = 0, .out = &.{} };
            return spec.step(&slot.state, self.model, token, &ask);
        } else if (self.rows) |rows| {
            const one: [1]*nemo.State = .{&slot.state};
            return nemo_batch.forwardChats(rows, &one, self.model, &.{token});
        } else {
            _ = try nemo.forward(&slot.state, self.model, token);
        }
    }

    fn stepBatch(ptr: *anyopaque, states: []const *engine.State, tokens: []const u32) engine.Error!void {
        const self = from(ptr);
        if (self.rows) |rows| {
            if (states.len == 0 or states.len > self.row_slots) return error.Malformed;
            var chats: [max_rows]*nemo.State = undefined;
            for (states, chats[0..states.len]) |state, *chat_state| chat_state.* = &slotOf(state).state;
            return nemo_batch.forwardChats(rows, chats[0..states.len], self.model, tokens);
        }
        const owner = self.device_model orelse return error.Unsupported;
        var slots: [resident.max_slots]*resident.Slot = undefined;
        if (states.len > slots.len) return error.Malformed;
        for (states, 0..) |state, i| slots[i] = slotOf(state).gpu orelse return error.Unsupported;
        resident.stepBatch(owner, slots[0..states.len], tokens) catch |err| return deviceError(err);
    }

    fn stepDrafts(ptr: *anyopaque, state: *engine.State, token: u32, ask: *drafts.Ask) engine.Error!void {
        const self = from(ptr);
        const slot = slotOf(state);
        if (slot.gpu) |gpu| return gpu.step(token, ask) catch |err| deviceError(err);
        const spec = if (slot.spec) |*s| s else return error.Unsupported;
        return spec.step(&slot.state, self.model, token, ask);
    }

    fn markCreate(ptr: *anyopaque, gpa: Allocator, state: *engine.State) engine.Error!*engine.Mark {
        const slot = slotOf(state);
        const self = from(ptr);
        const saved = try gpa.create(Saved);
        self.open += 1;
        errdefer self.open -= 1;
        saved.gpu = null;
        errdefer gpa.destroy(saved);
        if (slot.gpu != null) {
            saved.gpu = try gpa.create(resident.Mark);
            return @ptrCast(saved);
        }
        const window = slot.state.sparse[0].kv.max_seq;
        saved.state = try nemo.State.alloc(gpa, &self.exec, self.model, self.config, window);
        errdefer saved.state.free();
        saved.head_len = 0;
        saved.hidden = try gpa.alloc(f32, slot.state.dim);
        return @ptrCast(saved);
    }

    fn markDestroy(ptr: *anyopaque, gpa: Allocator, mark: *engine.Mark) void {
        const saved = savedOf(mark);
        from(ptr).open -= 1;
        if (saved.gpu) |m| {
            gpa.destroy(m);
            gpa.destroy(saved);
            return;
        }
        gpa.free(saved.hidden);
        saved.state.free();
        gpa.destroy(saved);
    }

    fn markSave(_: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        const saved = savedOf(mark);
        const slot = slotOf(state);
        if (saved.gpu) |m| return slot.gpu.?.save(m);
        saved.state.copyFrom(&slot.state);
        if (slot.spec) |*spec| {
            saved.head_len = spec.head.len();
            @memcpy(saved.hidden, spec.hidden);
        }
    }

    fn markRestore(_: *anyopaque, mark: *engine.Mark, state: *engine.State) void {
        const saved = savedOf(mark);
        const slot = slotOf(state);
        if (saved.gpu) |m| return slot.gpu.?.restore(m);
        slot.state.copyFrom(&saved.state);
        if (slot.spec) |*spec| {
            spec.head.truncate(saved.head_len);
            @memcpy(spec.hidden, saved.hidden);
        }
    }

    fn savedOf(mark: *engine.Mark) *Saved {
        return @ptrCast(@alignCast(mark));
    }

    fn copy(_: *anyopaque, dst: *engine.State, src: *const engine.State) engine.Error!void {
        const from_slot: *const Slot = @ptrCast(@alignCast(src));
        const to_slot = slotOf(dst);
        if (to_slot.gpu) |gpu| return gpu.copyFrom(from_slot.gpu.?) catch |err| deviceError(err);
        if (to_slot.spec != null) return error.Unsupported;
        to_slot.state.copyFrom(&from_slot.state);
    }

    const vtable: engine.Engine.VTable = .{
        .create = create,
        .destroy = destroy,
        .reset = reset,
        .set_options = setOptions,
        .logits = logits,
        .prefill = prefill,
        .advance = advance,
        .finish = finish,
        .step = step,
        .step_batch = stepBatch,
        .step_drafts = stepDrafts,
        .mark_create = markCreate,
        .mark_destroy = markDestroy,
        .mark_save = markSave,
        .mark_restore = markRestore,
        .copy = copy,
        .report = report,
    };
};

pub const NemoText = struct {
    tekken: *const tokenizer.Tekken,

    pub fn init(tekken: *const tokenizer.Tekken) NemoText {
        return .{ .tekken = tekken };
    }

    pub fn text(self: *NemoText) engine.Text {
        return .{
            .ptr = self,
            .vtable = &text_vtable,
            .reasoning_opens = false,
            .dialect = .mistral,
            .holdback = true,
            .features = .{ .tools = true, .reasoning = true },
        };
    }

    fn mapped(err: tokenizer.Tekken.Error) engine.TextError {
        return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.InvalidId, error.UnknownToken => error.UnknownToken,
            else => error.Malformed,
        };
    }

    fn tekkenOf(ptr: *anyopaque) *const tokenizer.Tekken {
        const self: *NemoText = @ptrCast(@alignCast(ptr));
        return self.tekken;
    }

    fn tokenize(ptr: *anyopaque, gpa: Allocator, source: []const u8) engine.TextError![]u32 {
        return tekkenOf(ptr).encode(gpa, source, .{ .parse_specials = true }) catch |err| return mapped(err);
    }

    fn prompt(ptr: *anyopaque, gpa: Allocator, request: engine.Prompt) engine.TextError![]u32 {
        const t = tekkenOf(ptr);
        if (request.prefill != null) return error.Unsupported;
        switch (request.mode) {
            .raw, .completion => {
                if (request.system != null) return error.Unsupported;
                return t.encode(gpa, request.text, .{ .bos = true }) catch |err| return mapped(err);
            },
            .chat => {
                const user: chat.Message = .{ .role = .user, .content = request.text };
                const system: chat.Message = .{ .role = .system, .content = request.system orelse "" };
                const all = [_]chat.Message{ system, user };
                const messages = if (request.system != null) all[0..] else all[1..];
                const rendered = try chat.template_nemo.render(gpa, .{ .effort = request.effort, .messages = messages }, true);
                defer gpa.free(rendered);
                return t.encode(gpa, rendered, .{ .parse_specials = true }) catch |err| return mapped(err);
            },
        }
    }

    /// A control token adds nothing unless `special` is set, except the four that mark
    /// reasoning and tool calls, which the reply scanner needs to see.
    fn decodeToken(ptr: *anyopaque, id: u32, special: bool, out: *std.ArrayList(u8), gpa: Allocator) engine.TextError!void {
        const t = tekkenOf(ptr);
        if (t.isSpecial(id) and !special and !isBlockMarker(t.specialText(id))) return;
        const bytes = t.decode(gpa, &.{id}) catch |err| return mapped(err);
        defer gpa.free(bytes);
        try out.appendSlice(gpa, bytes);
    }

    fn isBlockMarker(name: []const u8) bool {
        const names = [_][]const u8{ "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]" };
        for (names) |known| {
            if (std.mem.eql(u8, name, known)) return true;
        }
        return false;
    }

    fn isStop(_: *anyopaque, id: u32) bool {
        return id == tokenizer.Tekken.eos_id;
    }

    fn render(_: *anyopaque, gpa: Allocator, conversation: chat.Conversation, generation_prompt: bool) engine.TextError![]u8 {
        return chat.template_nemo.render(gpa, conversation, generation_prompt);
    }

    const text_vtable: engine.Text.VTable = .{
        .tokenize = tokenize,
        .prompt = prompt,
        .decode_token = decodeToken,
        .is_stop = isStop,
        .render = render,
    };
};
