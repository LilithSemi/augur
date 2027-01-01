const std = @import("std");
const augur_weights = @import("augur-weights");
const mhc = @import("mhc.zig");
const Context = @import("Context.zig").Context;

const Tensor = augur_weights.Tensor;

const fixture_text = @embedFile("testdata/mhc_ref.json");

fn mat(data: []const f32, dims: *const [2]u64) Tensor {
    return .{ .name = "w", .dims = dims, .quant = .f32, .data = std.mem.sliceAsBytes(data) };
}

fn parseF32(hex_str: []const u8) !f32 {
    return @floatCast(try std.fmt.parseFloat(f64, std.mem.trim(u8, hex_str, " \r")));
}

fn parseJsonArray(comptime T: type, obj: std.json.ObjectMap, key: []const u8, allocator: std.mem.Allocator) ![]T {
    const arr = (obj.get(key) orelse return error.MissingKey).array;
    const result = try allocator.alloc(T, arr.items.len);

    for (arr.items, 0..) |item, i| {
        if (T == f32) {
            result[i] = try parseF32(item.string);
        } else if (T == u32) {
            result[i] = @intCast(item.integer);
        } else {
            @compileError("unsupported type");
        }
    }
    return result;
}

fn expectVectorClose(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);

    for (expected, actual, 0..) |want, got, i| {
        const diff = @abs(want - got);
        const threshold = @max(1e-5 * @abs(want), 1e-6);
        if (diff <= threshold) continue;
        std.debug.print(
            "element {d}: expected {d} got {d}, diff {d} exceeds {d}\n",
            .{ i, want, got, diff, threshold },
        );
        return error.TestExpectedEqual;
    }
}

const Fixture = struct {
    parsed: std.json.Parsed(std.json.Value),
    hidden: u32,
    streams: u32,
    rms_eps: f32,
    hc_eps: f32,
    post_mult: f32,
    sinkhorn_repeat: u32,
    fn_w: []f32,
    hc_scale: []f32,
    hc_base: []f32,
    sinkhorn: std.json.Array,
    cases: std.json.Array,

    fn_w_dims: [2]u64,

    fn load(allocator: std.mem.Allocator) !Fixture {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, fixture_text, .{});
        errdefer parsed.deinit();

        const root = parsed.value.object;

        const hidden: u32 = @intCast(root.get("hidden").?.integer);
        const streams: u32 = @intCast(root.get("streams").?.integer);
        const two_n: u64 = @as(u64, streams) * 2;
        const mixes_len: u64 = two_n + @as(u64, streams) * @as(u64, streams);

        return .{
            .parsed = parsed,
            .hidden = hidden,
            .streams = streams,
            .rms_eps = try parseF32(root.get("rms_eps").?.string),
            .hc_eps = try parseF32(root.get("hc_eps").?.string),
            .post_mult = try parseF32(root.get("post_mult").?.string),
            .sinkhorn_repeat = @intCast(root.get("sinkhorn_repeat").?.integer),
            .fn_w = try parseJsonArray(f32, root, "fn", allocator),
            .hc_scale = try parseJsonArray(f32, root, "hc_scale", allocator),
            .hc_base = try parseJsonArray(f32, root, "hc_base", allocator),
            .sinkhorn = root.get("sinkhorn").?.array,
            .cases = root.get("cases").?.array,
            .fn_w_dims = .{ mixes_len, @as(u64, streams) * hidden },
        };
    }

    fn deinit(self: *Fixture, allocator: std.mem.Allocator) void {
        allocator.free(self.fn_w);
        allocator.free(self.hc_scale);
        allocator.free(self.hc_base);
        self.parsed.deinit();
    }

    fn shape(self: Fixture) mhc.Shape {
        return .{
            .hidden = self.hidden,
            .streams = self.streams,
            .rms_eps = self.rms_eps,
            .hc_eps = self.hc_eps,
            .post_mult = self.post_mult,
            .sinkhorn_repeat = self.sinkhorn_repeat,
        };
    }

    fn weights(self: *const Fixture) mhc.Weights {
        return .{
            .fn_w = mat(self.fn_w, &self.fn_w_dims),
            .hc_scale = self.hc_scale,
            .hc_base = self.hc_base,
        };
    }
};

const Case = struct {
    residual: []f32,
    sub_out: []f32,
    mixes: []f32,
    pre: []f32,
    post: []f32,
    comb_soft: []f32,
    comb: []f32,
    layer_input: []f32,
    out: []f32,
    row_sums: []f32,
    col_sums: []f32,

    fn load(case_val: std.json.Value, allocator: std.mem.Allocator) !Case {
        const obj = case_val.object;
        return .{
            .residual = try parseJsonArray(f32, obj, "residual", allocator),
            .sub_out = try parseJsonArray(f32, obj, "sub_out", allocator),
            .mixes = try parseJsonArray(f32, obj, "mixes", allocator),
            .pre = try parseJsonArray(f32, obj, "pre", allocator),
            .post = try parseJsonArray(f32, obj, "post", allocator),
            .comb_soft = try parseJsonArray(f32, obj, "comb_soft", allocator),
            .comb = try parseJsonArray(f32, obj, "comb", allocator),
            .layer_input = try parseJsonArray(f32, obj, "layer_input", allocator),
            .out = try parseJsonArray(f32, obj, "out", allocator),
            .row_sums = try parseJsonArray(f32, obj, "row_sums", allocator),
            .col_sums = try parseJsonArray(f32, obj, "col_sums", allocator),
        };
    }

    fn deinit(self: *Case, allocator: std.mem.Allocator) void {
        allocator.free(self.residual);
        allocator.free(self.sub_out);
        allocator.free(self.mixes);
        allocator.free(self.pre);
        allocator.free(self.post);
        allocator.free(self.comb_soft);
        allocator.free(self.comb);
        allocator.free(self.layer_input);
        allocator.free(self.out);
        allocator.free(self.row_sums);
        allocator.free(self.col_sums);
    }
};

test "sinkhorn reproduces all four isolated fixture cases" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    for (fixture.sinkhorn.items) |entry_val| {
        const entry = entry_val.object;
        const reps: u32 = @intCast(entry.get("reps").?.integer);
        const input = try parseJsonArray(f32, entry, "input", allocator);
        defer allocator.free(input);
        const output = try parseJsonArray(f32, entry, "output", allocator);
        defer allocator.free(output);

        const comb = try allocator.dupe(f32, input);
        defer allocator.free(comb);

        mhc.sinkhorn(comb, fixture.streams, reps, fixture.hc_eps);
        try expectVectorClose(output, comb);
    }
}

test "sinkhorn at reps 1 ends on a column normalization, not a row one" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const n = @as(usize, fixture.streams);
    var found = false;

    for (fixture.sinkhorn.items) |entry_val| {
        const entry = entry_val.object;
        const reps: u32 = @intCast(entry.get("reps").?.integer);
        if (reps != 1) continue;
        found = true;

        const input = try parseJsonArray(f32, entry, "input", allocator);
        defer allocator.free(input);

        const comb = try allocator.dupe(f32, input);
        defer allocator.free(comb);

        mhc.sinkhorn(comb, fixture.streams, reps, fixture.hc_eps);

        for (0..n) |j| {
            var col_sum: f32 = 0.0;
            for (0..n) |i| col_sum += comb[i * n + j];
            try std.testing.expect(@abs(col_sum - 1.0) <= 1e-5);
        }

        var max_row_dev: f32 = 0.0;
        for (0..n) |i| {
            var row_sum: f32 = 0.0;
            for (0..n) |j| row_sum += comb[i * n + j];
            max_row_dev = @max(max_row_dev, @abs(row_sum - 1.0));
        }
        try std.testing.expect(max_row_dev > 0.2);
    }

    try std.testing.expect(found);
}

test "sinkhorn at reps 20 converges both row and column sums to one" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const n = @as(usize, fixture.streams);
    var found = false;

    for (fixture.sinkhorn.items) |entry_val| {
        const entry = entry_val.object;
        const reps: u32 = @intCast(entry.get("reps").?.integer);
        if (reps != 20) continue;
        found = true;

        const input = try parseJsonArray(f32, entry, "input", allocator);
        defer allocator.free(input);

        const comb = try allocator.dupe(f32, input);
        defer allocator.free(comb);

        mhc.sinkhorn(comb, fixture.streams, reps, fixture.hc_eps);

        for (0..n) |i| {
            var row_sum: f32 = 0.0;
            for (0..n) |j| row_sum += comb[i * n + j];
            try std.testing.expect(@abs(row_sum - 1.0) <= 1e-5);
        }
        for (0..n) |j| {
            var col_sum: f32 = 0.0;
            for (0..n) |i| col_sum += comb[i * n + j];
            try std.testing.expect(@abs(col_sum - 1.0) <= 1e-5);
        }
    }

    try std.testing.expect(found);
}

test "sinkhorn preserves positivity for every fixture case" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    for (fixture.sinkhorn.items) |entry_val| {
        const entry = entry_val.object;
        const reps: u32 = @intCast(entry.get("reps").?.integer);
        const input = try parseJsonArray(f32, entry, "input", allocator);
        defer allocator.free(input);

        const comb = try allocator.dupe(f32, input);
        defer allocator.free(comb);

        mhc.sinkhorn(comb, fixture.streams, reps, fixture.hc_eps);

        for (comb) |v| try std.testing.expect(v > 0.0);
    }
}

test "pre reproduces mixes for all four cases" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    for (fixture.cases.items) |case_val| {
        var case = try Case.load(case_val, allocator);
        defer case.deinit(allocator);

        try mhc.pre(&exec, &state, case.residual, shape, weights);
        try expectVectorClose(case.mixes, state.mixes_debug);
    }
}

test "pre reproduces pre_mix, post_mix, comb_soft, comb and layer_input for all four cases" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    for (fixture.cases.items) |case_val| {
        var case = try Case.load(case_val, allocator);
        defer case.deinit(allocator);

        try mhc.pre(&exec, &state, case.residual, shape, weights);

        try expectVectorClose(case.pre, state.pre_mix_debug);
        try expectVectorClose(case.post, state.post_mix_debug);
        try expectVectorClose(case.comb_soft, state.comb_soft_debug);
        try expectVectorClose(case.comb, state.comb_debug);
        try expectVectorClose(case.layer_input, state.layer_input_debug);
    }
}

test "post reproduces out for all four cases" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    const out = try allocator.alloc(f32, @as(usize, fixture.streams) * fixture.hidden);
    defer allocator.free(out);

    for (fixture.cases.items) |case_val| {
        var case = try Case.load(case_val, allocator);
        defer case.deinit(allocator);

        try mhc.pre(&exec, &state, case.residual, shape, weights);
        mhc.post(out, &state, case.residual, case.sub_out, shape);

        try expectVectorClose(case.out, out);
    }
}

test "comb row sums and column sums match the fixture for all four cases" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const n = @as(usize, fixture.streams);

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    for (fixture.cases.items) |case_val| {
        var case = try Case.load(case_val, allocator);
        defer case.deinit(allocator);

        try mhc.pre(&exec, &state, case.residual, shape, weights);

        const row_sums = try allocator.alloc(f32, n);
        defer allocator.free(row_sums);
        const col_sums = try allocator.alloc(f32, n);
        defer allocator.free(col_sums);

        for (0..n) |i| {
            var sum: f32 = 0.0;
            for (0..n) |j| sum += state.comb_debug[i * n + j];
            row_sums[i] = sum;
        }
        for (0..n) |j| {
            var sum: f32 = 0.0;
            for (0..n) |i| sum += state.comb_debug[i * n + j];
            col_sums[j] = sum;
        }

        try expectVectorClose(case.row_sums, row_sums);
        try expectVectorClose(case.col_sums, col_sums);
    }
}

test "every pre_mix entry lies strictly between hc_eps and 1 + hc_eps" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    for (fixture.cases.items) |case_val| {
        var case = try Case.load(case_val, allocator);
        defer case.deinit(allocator);

        try mhc.pre(&exec, &state, case.residual, shape, weights);

        for (state.pre_mix_debug) |v| {
            try std.testing.expect(v > shape.hc_eps);
            try std.testing.expect(v < 1.0 + shape.hc_eps);
        }
    }
}

test "every post_mix entry lies in [0, post_mult]" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    for (fixture.cases.items) |case_val| {
        var case = try Case.load(case_val, allocator);
        defer case.deinit(allocator);

        try mhc.pre(&exec, &state, case.residual, shape, weights);

        for (state.post_mix_debug) |v| {
            try std.testing.expect(v >= 0.0);
            try std.testing.expect(v <= shape.post_mult);
        }
    }
}

test "expand then contract is the identity" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const hidden = @as(usize, fixture.hidden);
    const streams = fixture.streams;

    const x = try allocator.alloc(f32, hidden);
    defer allocator.free(x);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.37 - 1.5;

    const widened = try allocator.alloc(f32, hidden * @as(usize, streams));
    defer allocator.free(widened);
    mhc.expand(widened, x, streams);

    const back = try allocator.alloc(f32, hidden);
    defer allocator.free(back);
    mhc.contract(back, widened, streams);

    try expectVectorClose(x, back);
}

test "contract of distinct streams is the plain elementwise mean" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const hidden = @as(usize, fixture.hidden);
    const streams = fixture.streams;
    const n = @as(usize, streams);

    const residual = try allocator.alloc(f32, hidden * n);
    defer allocator.free(residual);
    for (0..n) |s| {
        const row = residual[s * hidden .. s * hidden + hidden];
        for (row, 0..) |*v, d| {
            v.* = @as(f32, @floatFromInt(s + 1)) * 10.0 + @as(f32, @floatFromInt(d)) * 0.5;
        }
    }

    const mean = try allocator.alloc(f32, hidden);
    defer allocator.free(mean);
    @memset(mean, 0.0);
    for (0..n) |s| {
        const row = residual[s * hidden .. s * hidden + hidden];
        for (mean, row) |*m, v| m.* += v;
    }
    for (mean) |*m| m.* /= @as(f32, @floatFromInt(n));

    const out = try allocator.alloc(f32, hidden);
    defer allocator.free(out);
    mhc.contract(out, residual, streams);

    try expectVectorClose(mean, out);
}

test "scaling the whole residual by 8 leaves comb unchanged" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();

    var case = try Case.load(fixture.cases.items[0], allocator);
    defer case.deinit(allocator);

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);
    try mhc.pre(&exec, &state, case.residual, shape, weights);

    const original_comb = try allocator.dupe(f32, state.comb_debug);
    defer allocator.free(original_comb);

    const scaled_residual = try allocator.alloc(f32, case.residual.len);
    defer allocator.free(scaled_residual);
    for (scaled_residual, case.residual) |*s, v| s.* = v * 8.0;

    var scaled_state = try mhc.State.alloc(allocator, &exec, shape);
    defer scaled_state.free(allocator);
    try mhc.pre(&exec, &scaled_state, scaled_residual, shape, weights);

    for (original_comb, scaled_state.comb_debug, 0..) |want, got, i| {
        const diff = @abs(want - got);
        if (diff <= 1e-4) continue;
        std.debug.print("comb[{d}]: unscaled {d} scaled {d}, diff {d}\n", .{ i, want, got, diff });
        return error.TestExpectedEqual;
    }
}

test "zero hidden, zero streams or zero sinkhorn_repeat each give error.Malformed" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    var shape = fixture.shape();

    shape.hidden = 0;
    try std.testing.expectError(error.Malformed, mhc.State.alloc(allocator, &.{}, shape));

    shape.hidden = fixture.hidden;
    shape.streams = 0;
    try std.testing.expectError(error.Malformed, mhc.State.alloc(allocator, &.{}, shape));

    shape.streams = fixture.streams;
    shape.sinkhorn_repeat = 0;
    try std.testing.expectError(error.Malformed, mhc.State.alloc(allocator, &.{}, shape));
}

test "post with a zero sub_out is a pure comb-mixed combination of the input streams" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    const weights = fixture.weights();
    const hidden = @as(usize, fixture.hidden);
    const n = @as(usize, fixture.streams);

    var case = try Case.load(fixture.cases.items[0], allocator);
    defer case.deinit(allocator);

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);
    try mhc.pre(&exec, &state, case.residual, shape, weights);

    const zero_sub_out = try allocator.alloc(f32, hidden);
    defer allocator.free(zero_sub_out);
    @memset(zero_sub_out, 0.0);

    const out = try allocator.alloc(f32, n * hidden);
    defer allocator.free(out);
    mhc.post(out, &state, case.residual, zero_sub_out, shape);

    const expected = try allocator.alloc(f32, n * hidden);
    defer allocator.free(expected);
    @memset(expected, 0.0);
    for (0..n) |j| {
        const row = expected[j * hidden .. j * hidden + hidden];
        for (0..n) |i| {
            const comb_ij = state.comb_debug[i * n + j];
            const in_row = case.residual[i * hidden .. i * hidden + hidden];
            for (row, in_row) |*o, v| o.* += comb_ij * v;
        }
    }

    try expectVectorClose(expected, out);
}

test "a rank other than two on fn_w gives error.Malformed" {
    var host = try @import("host_scope_test.zig").Scope.init(std.testing.allocator);
    defer host.deinit();
    const exec: Context = .{ .compute = &host.engine };
    const allocator = std.testing.allocator;
    var fixture = try Fixture.load(allocator);
    defer fixture.deinit(allocator);

    const shape = fixture.shape();
    var weights = fixture.weights();

    const bad_dims = [_]u64{ fixture.fn_w_dims[0], fixture.fn_w_dims[1], 1 };
    weights.fn_w = .{ .name = "fn_w", .dims = &bad_dims, .quant = .f32, .data = std.mem.sliceAsBytes(fixture.fn_w) };

    var state = try mhc.State.alloc(allocator, &exec, shape);
    defer state.free(allocator);

    var case = try Case.load(fixture.cases.items[0], allocator);
    defer case.deinit(allocator);

    try std.testing.expectError(error.Malformed, mhc.pre(&exec, &state, case.residual, shape, weights));
}
