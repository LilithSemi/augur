//! What the engine is doing right now, for a dashboard or a health check.
//!
//! The shape lives here rather than in the engine so the engine fills in numbers and this
//! layer decides how they are written, which is the same split as the two chat dialects.

const std = @import("std");

pub const Error = error{OutOfMemory};

/// What one conversation slot is up to.
pub const Slot = struct {
    /// `idle` holds a conversation nobody is asking about, which is still worth keeping for
    /// the prefix it carries.
    state: enum { idle, reading, decoding },
    /// Positions the carried state holds.
    tokens: usize,
    /// Of the last prompt, how much the slot already had.
    reused: usize,
    /// Whether the slot has a turn mark to put itself back to.
    marked: bool,
};

/// How a request ended.
pub const Outcome = enum {
    stop,
    length,
    stop_sequence,
    /// The client left before the reply was complete.
    cancelled,
    /// The request was not valid or did not fit the window.
    rejected,
    failed,
};

/// Counts of observed durations, in the cumulative form that Prometheus reads.
pub const Histogram = struct {
    counts: [bounds.len + 1]u64 = @splat(0),
    sum_ns: u64 = 0,

    pub const bounds = [_]f64{ 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600 };

    pub fn observe(self: *Histogram, ns: u64) void {
        const seconds = @as(f64, @floatFromInt(ns)) / std.time.ns_per_s;
        var i: usize = 0;
        while (i < bounds.len and seconds > bounds[i]) i += 1;
        self.counts[i] += 1;
        self.sum_ns += ns;
    }
};

/// Totals since the server started. They only grow.
pub const Totals = struct {
    shared_passes: u64 = 0,
    passes_by_width: [17]u64 = @splat(0),
    ns_by_width: [17]u64 = @splat(0),
    /// Prompt tokens the model had to read.
    computed: u64 = 0,
    /// Prompt tokens a slot already held.
    cached: u64 = 0,
    /// Prompt tokens that a slot held until its model left the device, and that the model had
    /// to read once more. The usage of a request bills them as cached.
    reread: u64 = 0,
    /// Tokens given out, the same count a reply reports as its usage.
    output: u64 = 0,
    /// Prompts that found some of their tokens in a slot, and prompts that found none.
    hits: u64 = 0,
    misses: u64 = 0,
    outcomes: std.EnumArray(Outcome, u64) = .initFill(0),
    /// From the arrival of a request to its first token, the wait for a slot included.
    first_token: Histogram = .{},
    /// From the arrival of a request to the end of its reply.
    duration: Histogram = .{},

    pub fn prompt(self: *Totals, computed: u64, cached: u64, reread: u64) void {
        self.computed += computed;
        self.reread += reread;
        self.cached += cached;
        if (cached > 0) self.hits += 1 else self.misses += 1;
    }
};

/// The engine wide numbers.
pub const Report = struct {
    /// Replies between their first token and their last.
    decoding: usize,
    /// Prompts being read.
    reading: usize,
    /// Connections holding a reply channel.
    open: usize,
    /// Tokens carried and the time it took, which is where a rate comes from.
    tokens: u64,
    decode_ns: u64,
    /// Requests waiting for a slot.
    waiting: usize = 0,
    totals: Totals = .{},
};

/// Where the weights of a model run.
pub const Placement = enum {
    /// Everything that its mode can put on the device is there.
    gpu,
    /// The device had no room for a part of that.
    partial,
    cpu,
    unloaded,
};

/// One model of the server, with a sample of what it does.
pub const Model = struct {
    name: []const u8,
    window: u32,
    report: Report,
    slots: []const Slot,
    placement: Placement = .cpu,
    /// The device the model was given, when it has one.
    device: ?u32 = null,
    /// What it holds there.
    device_bytes: u64 = 0,
    /// Times it was placed on the device after another model was removed for it.
    swaps: u64 = 0,
};

/// An object with the list `models`, which holds one entry per model.
pub fn body(gpa: std.mem.Allocator, models: []const Model) Error![]u8 {
    var text: std.Io.Writer.Allocating = .init(gpa);
    defer text.deinit();
    writeBody(&text.writer, models) catch return error.OutOfMemory;
    return text.toOwnedSlice();
}

fn writeBody(out: *std.Io.Writer, models: []const Model) std.Io.Writer.Error!void {
    try out.writeAll("{\"models\":[");
    for (models, 0..) |*model, i| {
        if (i > 0) try out.writeByte(',');
        try writeModel(out, model);
    }
    try out.writeAll("]}");
}

fn writeModel(out: *std.Io.Writer, model: *const Model) std.Io.Writer.Error!void {
    const report = &model.report;
    const seconds = @as(f64, @floatFromInt(report.decode_ns)) / 1_000_000_000.0;
    const rate = if (seconds <= 0) 0.0 else @as(f64, @floatFromInt(report.tokens)) / seconds;

    return std.json.Stringify.value(.{
        .model = model.name,
        .window = model.window,
        .placement = model.placement,
        .device = model.device,
        .device_bytes = model.device_bytes,
        .swaps = model.swaps,
        .live = .{
            .decoding = report.decoding,
            .reading = report.reading,
            .open = report.open,
            .slots = model.slots,
        },
        .decode = .{
            .tokens = report.tokens,
            .shared_passes = report.totals.shared_passes,
            .passes_by_width = report.totals.passes_by_width,
            .ns_by_width = report.totals.ns_by_width,
            .seconds = seconds,
            .tokens_per_second = rate,
        },
    }, .{}, out);
}

/// The content type of the Prometheus text format.
pub const prometheus_type = "text/plain; version=0.0.4; charset=utf-8";

/// The same numbers in the Prometheus text format, one line per model under each metric.
pub fn prometheus(gpa: std.mem.Allocator, models: []const Model) Error![]u8 {
    var text: std.Io.Writer.Allocating = .init(gpa);
    defer text.deinit();
    write(&text.writer, models) catch return error.OutOfMemory;
    return text.toOwnedSlice();
}

/// A label value, with the characters escaped that would end it.
const Label = struct {
    name: []const u8,

    pub fn format(self: Label, out: *std.Io.Writer) std.Io.Writer.Error!void {
        for (self.name) |c| switch (c) {
            '\\' => try out.writeAll("\\\\"),
            '"' => try out.writeAll("\\\""),
            '\n' => try out.writeAll("\\n"),
            else => try out.writeByte(c),
        };
    }
};

fn write(out: *std.Io.Writer, models: []const Model) std.Io.Writer.Error!void {
    try head(out, "augur_model_loaded", "gauge", "Where the model runs now, 1 for the current placement.");
    for (models) |m| {
        for (std.enums.values(Placement)) |placement| {
            try out.print("augur_model_loaded{{model=\"{f}\",placement=\"{t}\"}} {d}\n", .{ label(m), placement, @intFromBool(m.placement == placement) });
        }
    }

    try head(out, "augur_model_swaps_total", "counter", "Times the model was placed on a GPU in the room of another one.");
    for (models) |m| try out.print("augur_model_swaps_total{{model=\"{f}\"}} {d}\n", .{ label(m), m.swaps });

    for (models) |m| {
        if (m.device != null) break;
    } else return writeCounts(out, models);
    try head(out, "augur_gpu_memory_bytes", "gauge", "Device memory in the buffers of the model.");
    for (models) |m| {
        if (m.device) |device| try out.print("augur_gpu_memory_bytes{{model=\"{f}\",device=\"{d}\"}} {d}\n", .{ label(m), device, m.device_bytes });
    }
    return writeCounts(out, models);
}

fn writeCounts(out: *std.Io.Writer, models: []const Model) std.Io.Writer.Error!void {
    try head(out, "augur_input_tokens_total", "counter", "Prompt tokens: read by the model, held by a slot, or read again after a swap.");
    for (models) |m| {
        try out.print("augur_input_tokens_total{{model=\"{f}\",source=\"computed\"}} {d}\n", .{ label(m), m.report.totals.computed });
        try out.print("augur_input_tokens_total{{model=\"{f}\",source=\"cached\"}} {d}\n", .{ label(m), m.report.totals.cached });
        try out.print("augur_input_tokens_total{{model=\"{f}\",source=\"reread\"}} {d}\n", .{ label(m), m.report.totals.reread });
    }

    try head(out, "augur_output_tokens_total", "counter", "Tokens generated for replies.");
    for (models) |m| try out.print("augur_output_tokens_total{{model=\"{f}\"}} {d}\n", .{ label(m), m.report.totals.output });

    try head(out, "augur_prompt_cache_requests_total", "counter", "Prompts, by whether a slot already held a part of them.");
    for (models) |m| {
        try out.print("augur_prompt_cache_requests_total{{model=\"{f}\",result=\"hit\"}} {d}\n", .{ label(m), m.report.totals.hits });
        try out.print("augur_prompt_cache_requests_total{{model=\"{f}\",result=\"miss\"}} {d}\n", .{ label(m), m.report.totals.misses });
    }

    try head(out, "augur_requests_total", "counter", "Finished requests, by how they ended.");
    for (models) |m| {
        for (std.enums.values(Outcome)) |outcome| {
            try out.print("augur_requests_total{{model=\"{f}\",outcome=\"{t}\"}} {d}\n", .{ label(m), outcome, m.report.totals.outcomes.get(outcome) });
        }
    }

    try head(out, "augur_time_to_first_token_seconds", "histogram", "Time from the arrival of a request to its first token.");
    for (models) |*m| try histogram(out, label(m.*), "augur_time_to_first_token_seconds", &m.report.totals.first_token);
    try head(out, "augur_request_duration_seconds", "histogram", "Time from the arrival of a request to the end of its reply.");
    for (models) |*m| try histogram(out, label(m.*), "augur_request_duration_seconds", &m.report.totals.duration);

    try head(out, "augur_decode_seconds_total", "counter", "Time the engine spent on generation passes.");
    for (models) |m| try out.print("augur_decode_seconds_total{{model=\"{f}\"}} {d}\n", .{ label(m), @as(f64, @floatFromInt(m.report.decode_ns)) / std.time.ns_per_s });

    try head(out, "augur_requests_waiting", "gauge", "Requests waiting for a slot or for the GPU.");
    for (models) |m| try out.print("augur_requests_waiting{{model=\"{f}\"}} {d}\n", .{ label(m), m.report.waiting });

    try head(out, "augur_slots", "gauge", "Conversation slots, by what they do now.");
    for (models) |m| {
        var states: std.EnumArray(@FieldType(Slot, "state"), usize) = .initFill(0);
        for (m.slots) |slot| states.getPtr(slot.state).* += 1;
        for (std.enums.values(@FieldType(Slot, "state"))) |state| {
            try out.print("augur_slots{{model=\"{f}\",state=\"{t}\"}} {d}\n", .{ label(m), state, states.get(state) });
        }
    }

    try head(out, "augur_context_window_tokens", "gauge", "Positions one conversation can use.");
    for (models) |m| try out.print("augur_context_window_tokens{{model=\"{f}\"}} {d}\n", .{ label(m), m.window });
}

fn label(model: Model) Label {
    return .{ .name = model.name };
}

fn head(out: *std.Io.Writer, name: []const u8, kind: []const u8, help: []const u8) std.Io.Writer.Error!void {
    try out.print("# HELP {s} {s}\n# TYPE {s} {s}\n", .{ name, help, name, kind });
}

fn histogram(out: *std.Io.Writer, model: Label, name: []const u8, h: *const Histogram) std.Io.Writer.Error!void {
    var below: u64 = 0;
    for (Histogram.bounds, h.counts[0..Histogram.bounds.len]) |bound, n| {
        below += n;
        try out.print("{s}_bucket{{model=\"{f}\",le=\"{d}\"}} {d}\n", .{ name, model, bound, below });
    }
    below += h.counts[Histogram.bounds.len];
    try out.print("{s}_bucket{{model=\"{f}\",le=\"+Inf\"}} {d}\n", .{ name, model, below });
    try out.print("{s}_sum{{model=\"{f}\"}} {d}\n", .{ name, model, @as(f64, @floatFromInt(h.sum_ns)) / std.time.ns_per_s });
    try out.print("{s}_count{{model=\"{f}\"}} {d}\n", .{ name, model, below });
}
