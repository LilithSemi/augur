//! Runs a dense checkpoint through Augur and compares it with what a reference run of
//! Hugging Face transformers printed: the residual stream after each layer at the last position,
//! the top scores of the next token and greedy tokens.
//!
//!     llama-check DIR --ref ref.json [--threads N] [--kv f32|bf16] [--rows N]
//!     llama-check DIR --tokens cases.jsonl
//!
//! `--tokens` reads lines of `{"text": ..., "ids": [...]}` and compares the ids of the tokenizer.
//! `--ref` takes a JSON file like lib/augur/testdata/llama31_8b_ref.json.
//! `--greedy-only` compares token choices alone for quantized checkpoints.

const std = @import("std");
const augur = @import("augur");

const llama = augur.llama;
const forward = llama.forward;

/// Fixed before the first run: the rms of each layer within 1e-3 of the reference, the first
/// values of the stream within 1e-3 and scores within 2e-2 of max(1, abs(reference)).
const rms_tolerance = 1e-3;
const value_tolerance = 1e-3;
const score_tolerance = 2e-2;

const Ref = struct {
    dtype: []const u8,
    prompts: []const struct {
        name: []const u8,
        ids: []const u32,
        layers: []const struct { rms: f64, head: []const f64 },
        top: []const []const f64,
        greedy: []const u32,
    },
};

const Recorder = struct {
    /// `rms` and the first eight values of the last row after the embedding and each layer.
    rms: []f64,
    head: [][8]f64,

    fn call(ctx: *anyopaque, stage: forward.Stage, layer: usize, rows: []const forward.Row, x: []const []const f32) void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        const at: usize = switch (stage) {
            .embedded => 0,
            .attention => return,
            .block => layer + 1,
            .normalized => layer,
        };
        const last = x[rows.len - 1];
        var sum: f64 = 0;
        for (last) |v| sum += @as(f64, v) * v;
        self.rms[at] = @sqrt(sum / @as(f64, @floatFromInt(last.len)));
        for (&self.head[at], last[0..8]) |*to, v| to.* = v;
    }
};

fn argmax(values: []const f32) u32 {
    var best: usize = 0;
    for (values, 0..) |v, i| if (v > values[best]) {
        best = i;
    };
    return @intCast(best);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = std.process.Args.Iterator.init(init.minimal.args);
    _ = args.next();
    const dir = args.next() orelse return usage();
    var ref_path: ?[]const u8 = null;
    var tokens_path: ?[]const u8 = null;
    var threads: ?usize = null;
    var format: forward.KvFormat = .f32;
    var rows: u32 = forward.default_rows;
    var greedy_only = false;
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ref")) {
            ref_path = args.next() orelse return usage();
        } else if (std.mem.eql(u8, arg, "--greedy-only")) {
            greedy_only = true;
        } else if (std.mem.eql(u8, arg, "--tokens")) {
            tokens_path = args.next() orelse return usage();
        } else if (std.mem.eql(u8, arg, "--threads")) {
            threads = try std.fmt.parseInt(usize, args.next() orelse return usage(), 10);
        } else if (std.mem.eql(u8, arg, "--rows")) {
            rows = try std.fmt.parseInt(u32, args.next() orelse return usage(), 10);
        } else if (std.mem.eql(u8, arg, "--kv")) {
            const name = args.next() orelse return usage();
            format = std.meta.stringToEnum(forward.KvFormat, name) orelse return usage();
        } else return usage();
    }

    if (ref_path == null and (tokens_path == null or greedy_only)) return usage();
    var workers = try augur.Workers.init(gpa, io, .{ .threads = threads });
    defer workers.deinit() catch {};
    var report: llama.model.Report = .{};
    const model = llama.model.Model.open(gpa, io, dir, &workers, .{ .kv_cache = format, .rows = rows }, &report) catch |err| {
        std.debug.print("open failed at {t}: {t} {s}\n", .{ report.step, err, report.fault.field() });
        return err;
    };
    defer model.close();
    var failures: usize = 0;
    if (tokens_path) |path| failures += try checkTokens(gpa, io, model, path);
    if (ref_path) |path| failures += try checkRef(gpa, io, model, path, format, rows, greedy_only);
    std.debug.print("{d} failures\n", .{failures});
    if (failures != 0) std.process.exit(1);
}

fn usage() error{Usage} {
    std.debug.print("usage: llama-check DIR [--ref FILE [--greedy-only]] [--tokens FILE] [--threads N] [--kv f32|bf16] [--rows N]\n", .{});
    return error.Usage;
}

fn checkTokens(gpa: std.mem.Allocator, io: std.Io, model: *llama.model.Model, path: []const u8) !usize {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(bytes);
    const text = model.text() orelse return error.NoTokenizer;
    var failures: usize = 0;
    var total: usize = 0;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const Case = struct { text: []const u8, ids: []const u32 };
        var parsed = try std.json.parseFromSlice(Case, gpa, line, .{});
        defer parsed.deinit();
        total += 1;
        const got = try text.tokenize(gpa, parsed.value.text);
        defer gpa.free(got);
        if (!std.mem.eql(u32, got, parsed.value.ids)) {
            failures += 1;
            std.debug.print("tokens differ for {f}\n  want {any}\n  got  {any}\n", .{ std.json.fmt(parsed.value.text, .{}), parsed.value.ids, got });
        }
    }
    std.debug.print("{d} strings, {d} differ\n", .{ total, failures });
    return failures;
}

fn close(want: f64, got: f64, tolerance: f64) bool {
    return @abs(want - got) <= tolerance * @max(1.0, @abs(want));
}

fn checkRef(gpa: std.mem.Allocator, io: std.Io, model: *llama.model.Model, path: []const u8, format: forward.KvFormat, rows: u32, greedy_only: bool) !usize {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
    defer gpa.free(bytes);
    var parsed = try std.json.parseFromSlice(Ref, gpa, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const c = &model.config;
    const clock = std.Io.Clock.Timestamp.now;
    var failures: usize = 0;
    if (parsed.value.prompts.len == 0 or c.hidden < 8) return error.InvalidReference;
    for (parsed.value.prompts) |prompt| {
        if (prompt.ids.len == 0 or prompt.greedy.len == 0 or prompt.top.len == 0 or prompt.layers.len != c.layers + 1) return error.InvalidReference;
        for (prompt.layers) |layer| if (layer.head.len != 8) return error.InvalidReference;
        for (prompt.top) |entry| {
            if (entry.len != 2 or !(entry[0] >= 0 and entry[0] < @as(f64, @floatFromInt(c.vocab))) or @floor(entry[0]) != entry[0]) return error.InvalidReference;
        }
        const window: usize = prompt.ids.len + prompt.greedy.len + 1;
        var state = try forward.State.alloc(gpa, &model.exec, c, &model.weights, window, format, rows);
        defer state.free();
        const rms = try gpa.alloc(f64, c.layers + 1);
        defer gpa.free(rms);
        const head = try gpa.alloc([8]f64, c.layers + 1);
        defer gpa.free(head);
        var recorder: Recorder = .{ .rms = rms, .head = head };
        const probe: forward.Probe = .{ .ctx = &recorder, .call = Recorder.call };

        const start = clock(io, .awake);
        var at: usize = 0;
        var list = try gpa.alloc(forward.Row, rows);
        defer gpa.free(list);
        while (at < prompt.ids.len) {
            const n = @min(prompt.ids.len - at, rows);
            for (list[0..n], 0..) |*row, i| row.* = .{ .state = &state, .token = prompt.ids[at + i], .pos = @intCast(at + i), .logits = at + i + 1 == prompt.ids.len };
            try forward.run(&model.exec, &model.weights, c, list[0..n], probe);
            at += n;
            state.len = at;
        }
        const read_ms = @as(f64, @floatFromInt(start.durationTo(clock(io, .awake)).raw.nanoseconds)) / 1e6;

        var bad: usize = 0;
        // Transformers returns the normalized stream in place of the last block output.
        for (prompt.layers, 0..) |want, i| {
            if (greedy_only) break;
            var ok = close(want.rms, rms[i], rms_tolerance);
            for (want.head, head[i]) |w, g| ok = ok and close(w, g, value_tolerance);
            if (!ok) {
                bad += 1;
                std.debug.print("{s}: layer {d} rms want {d:.5} got {d:.5}\n", .{ prompt.name, i, want.rms, rms[i] });
            }
        }
        const top = argmax(state.logits);
        if (top != @as(u32, @intFromFloat(prompt.top[0][0]))) {
            bad += 1;
            std.debug.print("{s}: top token want {d:.0} got {d}\n", .{ prompt.name, prompt.top[0][0], top });
        }
        for (prompt.top) |entry| {
            if (greedy_only) break;
            const id: usize = @intFromFloat(entry[0]);
            if (!close(entry[1], state.logits[id], score_tolerance)) {
                bad += 1;
                std.debug.print("{s}: score of {d} want {d:.4} got {d:.4}\n", .{ prompt.name, id, entry[1], state.logits[id] });
            }
        }

        // The prompt already produced the first prediction.
        var mismatched: usize = 0;
        const t_write = clock(io, .awake);
        for (prompt.greedy, 0..) |want, i| {
            const token = argmax(state.logits);
            if (token != want) mismatched += 1;
            if (i + 1 == prompt.greedy.len) break;
            var one: [1]forward.Row = .{.{ .state = &state, .token = want, .pos = @intCast(state.len), .logits = true }};
            try forward.run(&model.exec, &model.weights, c, &one, null);
            state.len += 1;
        }
        const write_ms = @as(f64, @floatFromInt(t_write.durationTo(clock(io, .awake)).raw.nanoseconds)) / 1e6;
        const passes = prompt.greedy.len - 1;
        if (mismatched != 0) {
            bad += 1;
            std.debug.print("{s}: {d} of {d} greedy tokens differ\n", .{ prompt.name, mismatched, prompt.greedy.len });
        }
        std.debug.print("{s}: {d} tokens read in {d:.0} ms ({d:.1} tokens per second), {d:.1} ms per written token, {s}\n", .{
            prompt.name,                                                prompt.ids.len,                                                    read_ms,
            @as(f64, @floatFromInt(prompt.ids.len)) * 1000.0 / read_ms, if (passes > 0) write_ms / @as(f64, @floatFromInt(passes)) else 0, if (bad == 0) "ok" else "FAILED",
        });
        failures += bad;
    }
    return failures;
}
