//! Limits on device memory, and models that move to a device and back. The fake device of Anvil
//! stands in for a card where only memory matters, because it runs no kernels.

const std = @import("std");
const anvil = @import("anvil");
const Tensor = @import("augur-weights").Tensor;
const jit = @import("jit.zig");
const gemv = @import("gemv.zig");
const card = @import("card_test.zig");
const Context = @import("Context.zig").Context;
const Pool = @import("pool.zig").Pool;
const Workers = @import("Workers.zig").Workers;
const Scope = @import("host_scope_test.zig").Scope;
const Fixture = @import("hybrid_test.zig").Fixture;
const Glm = @import("engine_glm.zig").Glm;
const glm_model = @import("glm_model.zig");
const nemo_model = @import("nemo_model.zig");

const Compute = jit.Compute;
const testing = std.testing;
const gpa = testing.allocator;
const mib = 1024 * 1024;
/// A debug build takes seconds to compile the kernels of each device it opens.
const rounds = if (@import("builtin").mode == .debug) 2 else 20;

const Fake = struct {
    memory: anvil.testing.MemoryFake,

    fn open(allocator: std.mem.Allocator) !struct { Fake, Compute } {
        const memory = try anvil.testing.MemoryFake.init(allocator, 3);
        return .{ .{ .memory = memory }, try Compute.init(allocator, memory.device) };
    }
};

/// Q8_0 matrices of one width with random contents.
const Matrices = struct {
    bytes: []u8,
    tensors: [count]Tensor,
    dims: *[count][2]u64,

    const count = 5;
    const cols = 1024;
    /// Two of them are large enough for a launch of their own.
    const rows = [count]usize{ 6144, 64, 128, 7168, 32 };

    fn init(seed: u64) !Matrices {
        var total: usize = 0;
        for (rows) |n| total += n * cols / 32 * 34;
        const bytes = try gpa.alloc(u8, total);
        errdefer gpa.free(bytes);
        var prng: std.Random.DefaultPrng = .init(seed);
        gemv.sowBlockScales(bytes, 34, prng.random());
        const dims = try gpa.create([count][2]u64);
        var self: Matrices = .{ .bytes = bytes, .tensors = undefined, .dims = dims };
        var at: usize = 0;
        for (&self.tensors, dims, rows) |*tensor, *shape, n| {
            shape.* = .{ n, cols };
            const size = n * cols / 32 * 34;
            tensor.* = .{ .name = "m", .dims = shape, .quant = .q8_0, .data = bytes[at..][0..size] };
            at += size;
        }
        return self;
    }

    fn deinit(self: *Matrices) void {
        gpa.destroy(self.dims);
        gpa.free(self.bytes);
    }

    /// What `prepare` is asked for: the large ones alone, and three small ones together.
    fn groups(self: *const Matrices, small: *[3][]const u8) [3]Compute.Group {
        for (small, [_]usize{ 1, 2, 4 }) |*matrix, i| matrix.* = self.tensors[i].data;
        return .{
            .{ .matrices = self.alone(0), .kind = .q8_0, .cols = cols },
            .{ .matrices = small, .kind = .q8_0, .cols = cols },
            .{ .matrices = self.alone(3), .kind = .q8_0, .cols = cols },
        };
    }

    /// All that a device without a limit copies for `multiply`. It runs two activations at once
    /// for a matrix of any size, so the small matrix that is also multiplied alone goes up twice.
    fn everything(self: *const Matrices, small: *[3][]const u8) [4]Compute.Group {
        return self.groups(small) ++ [_]Compute.Group{.{ .matrices = self.alone(1), .kind = .q8_0, .cols = cols }};
    }

    fn alone(self: *const Matrices, i: usize) []const []const u8 {
        return (&self.tensors[i].data)[0..1];
    }

    /// Every way that a pass multiplies them, with one activation and with two.
    fn multiply(self: *const Matrices, exec: *const Context, out: []f32) !void {
        var x: [2][cols]f32 = undefined;
        var prng: std.Random.DefaultPrng = .init(5);
        for (&x) |*row| for (row) |*v| {
            v.* = prng.random().float(f32) * 2 - 1;
        };
        const scratch = try gpa.alloc(f32, 2 * gemv.scratchLen(exec, cols));
        defer gpa.free(scratch);
        const small = [_]Tensor{ self.tensors[1], self.tensors[2], self.tensors[4] };
        const small_rows = 64 + 128 + 32;
        var rest = out;
        const take = struct {
            fn take(from: *[]f32, n: usize) []f32 {
                defer from.* = from.*[n..];
                return from.*[0..n];
            }
        }.take;
        for ([_]usize{ 0, 3, 1 }) |i| {
            try gemv.gemvTensor(exec, take(&rest, rows[i]), self.tensors[i], &x[0], scratch);
            const pair = [2][]f32{ take(&rest, rows[i]), take(&rest, rows[i]) };
            try gemv.projectBatchTogether(exec, &pair, self.tensors[i..][0..1], &.{ &x[0], &x[1] }, scratch);
        }
        try gemv.projectTogether(exec, take(&rest, small_rows), &small, &x[0], scratch);
        const pair = [2][]f32{ take(&rest, small_rows), take(&rest, small_rows) };
        try gemv.projectBatchTogether(exec, &pair, &small, &.{ &x[0], &x[1] }, scratch);
        // The first one goes to the device beside the others on the workers.
        const views = [_][]f32{ take(&rest, rows[0]), take(&rest, rows[1]) };
        if (!try gemv.projectSplit(exec, &views, self.tensors[0..2], &x[0])) {
            for (views, self.tensors[0..2]) |view, tensor| try gemv.gemvTensor(exec, view, tensor, &x[0], scratch);
        }
        try testing.expectEqual(0, rest.len);
    }

    const results = 3 * (rows[0] + rows[3] + rows[1]) + 3 * (64 + 128 + 32) + rows[0] + rows[1];
};

test "device memory stays under every limit and what is left out is known" {
    var m: Matrices = try .init(1);
    defer m.deinit();
    var small: [3][]const u8 = undefined;
    const groups = m.groups(&small);
    var plan: jit.SlabPlan = .{};
    for (groups) |group| plan.add(Compute.deviceBytes(group, false));

    _, var compute = try Fake.open(gpa);
    defer compute.deinit();
    var meter: std.atomic.Value(u64) = .init(0);
    compute.meter = &meter;
    var before: usize = 0;
    var limit: usize = 0;
    while (limit <= jit.scratch_room + 24 * mib) : (limit += mib / 4) {
        compute.limit = limit;
        var taken: usize = 0;
        for (groups) |group| {
            const took = try compute.prepare(group);
            try testing.expectEqual(took, compute.takes(group));
            if (took) taken += 1;
            try testing.expect(compute.held.load(.monotonic) + jit.scratch_room <= @max(limit, jit.scratch_room));
        }
        try testing.expect(taken >= before);
        before = taken;
        try testing.expectEqual(compute.held.load(.monotonic), meter.load(.monotonic));
    }
    try testing.expectEqual(3, before);
    // Scratch has its own room, however full the weights are.
    compute.limit = compute.held.load(.monotonic) + jit.scratch_room;
    try compute.reserveScratch(100_000, 32 * 1024);
    try testing.expect(compute.held.load(.monotonic) <= compute.limit.?);
    try testing.expectError(error.OutOfMemory, compute.reserveScratch(jit.scratch_room, 32));

    // Without a limit every group counts as taken, and the slabs are those of the plan.
    _, var free = try Fake.open(gpa);
    defer free.deinit();
    for (groups) |group| {
        try testing.expect(free.takes(group));
        try testing.expect(try free.prepare(group));
    }
    try testing.expectEqual(plan.total, free.held.load(.monotonic));
}

test "a pass without a limit copies the matrices that the card test places" {
    var m: Matrices = try .init(7);
    defer m.deinit();
    const out = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(out);
    const pool = try Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    _, var free = try Fake.open(gpa);
    defer free.deinit();
    try m.multiply(&.{ .compute = &free, .pool = pool, .ways = 4 }, out);
    var small: [3][]const u8 = undefined;
    const groups = m.everything(&small);
    try testing.expectEqual(groups.len, free.regions.count() + free.groups.count());
    free.limit = std.math.maxInt(usize);
    for (groups) |group| try testing.expect(free.takes(group));
}

test "matrices that a device has no room for take the host path with the same bits" {
    var m: Matrices = try .init(2);
    defer m.deinit();
    var host: Scope = try .init(gpa);
    defer host.deinit();
    const pool = try Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    const want = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(got);
    try m.multiply(&.{ .compute = &host.engine, .pool = pool, .ways = 4 }, want);

    _, var compute = try Fake.open(gpa);
    defer compute.deinit();
    for ([_]usize{ 0, jit.scratch_room, jit.scratch_room + mib }) |limit| {
        compute.limit = limit;
        @memset(got, 0);
        try m.multiply(&.{ .compute = &compute, .pool = pool, .ways = 4 }, got);
        try testing.expectEqualSlices(f32, want, got);
        try testing.expectEqual(0, compute.held.load(.monotonic));
    }
}

test "the native kernels give the same results at every limit" {
    var m: Matrices = try .init(3);
    defer m.deinit();
    const want = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(want);
    const got = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(got);
    try m.multiply(&.{}, want);
    var host: Scope = try .init(gpa);
    defer host.deinit();
    var limit: usize = 0;
    var most: u64 = 0;
    while (limit <= jit.scratch_room + 24 * mib) : (limit += 4 * mib) {
        host.engine.limit = limit;
        // One worker, which is when the native kernels run and copy what they read.
        try m.multiply(&.{ .compute = &host.engine }, got);
        for (want, got) |a, b| try testing.expectApproxEqAbs(a, b, 1e-3 * @max(1, @abs(a)));
        const held = host.engine.held.load(.monotonic);
        try testing.expect(held <= limit);
        try testing.expect(held >= most);
        most = held;
    }
    try testing.expect(most > 14 * mib);
}

test "a device that does not settle keeps its bytes on the books" {
    // The device keeps what it holds, so the memory of the test goes with an arena.
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    var m: Matrices = try .init(4);
    defer m.deinit();
    var small: [3][]const u8 = undefined;
    const fake, var compute = try Fake.open(arena.allocator());
    var meter: std.atomic.Value(u64) = .init(0);
    compute.meter = &meter;
    for (m.groups(&small)) |group| _ = try compute.prepare(group);
    const held = meter.load(.monotonic);
    try testing.expect(held > 0);
    fake.memory.failNextSynchronize(compute.session);
    try testing.expectError(error.DeviceFailure, compute.release());
    try testing.expectEqual(held, meter.load(.monotonic));
}

test "the states of a GLM engine go on while its device changes" {
    var host: Scope = try .init(gpa);
    defer host.deinit();
    const pool = try Pool.init(gpa, 2);
    defer pool.deinit(gpa);
    var fixture: Fixture = try .load(gpa);
    defer fixture.deinit(gpa);
    const ids = [_]u32{ 1, 5, 3, 2, 7, 4, 6, 1, 2 };

    var texts: [2][ids.len][]f32 = undefined;
    for (&texts, 0..) |*steps, moving| {
        var live: ?*Compute = &host.engine;
        var glm: Glm = .init(gpa, .{ .live = &live, .pool = pool, .ways = 3 }, fixture.shape(), fixture.weights(), 0, 4);
        defer glm.deinit();
        const api = glm.interface();
        const state = try api.create(gpa, 32);
        defer api.destroy(gpa, state);
        api.reset(state);
        _, var away = try Fake.open(gpa);
        defer away.deinit();
        away.limit = 0;
        for (ids, steps, 0..) |id, *logits, i| {
            if (moving == 1) live = if (i % 2 == 0) &away else &host.engine;
            try api.step(state, id);
            logits.* = try gpa.dupe(f32, api.logits(state));
        }
    }
    defer for (texts) |steps| for (steps) |logits| gpa.free(logits);
    for (texts[0], texts[1]) |a, b| try testing.expectEqualSlices(f32, a, b);
}

/// Opens the two miniature checkpoints on the host.
const Small = struct {
    glm_dir: testing.TmpDir,
    nemo_dir: testing.TmpDir,
    workers: Workers,
    glm: *glm_model.Model,
    nemo: *nemo_model.Model,

    fn init(self: *Small) !void {
        self.glm_dir = testing.tmpDir(.{});
        errdefer self.glm_dir.cleanup();
        self.nemo_dir = testing.tmpDir(.{});
        errdefer self.nemo_dir.cleanup();
        const glm_path = try @import("glm_model_test.zig").write(&self.glm_dir, null, true);
        defer gpa.free(glm_path);
        const nemo_path = try @import("nemo_model_test.zig").write(&self.nemo_dir, null);
        defer gpa.free(nemo_path);
        self.workers = try .init(gpa, testing.io, .{ .threads = 3 });
        errdefer self.workers.deinit() catch unreachable;
        var glm_report: glm_model.Report = .{};
        self.glm = glm_model.Model.open(gpa, testing.io, glm_path, &self.workers, .{ .compute = "cpu", .residency = .mapped }, &glm_report) catch |err| switch (err) {
            error.CompilationFailed, error.DeviceUnavailable, error.UnsupportedCapability => return error.SkipZigTest,
            else => return err,
        };
        errdefer self.glm.close();
        var nemo_report: nemo_model.Report = .{};
        self.nemo = try .open(gpa, testing.io, nemo_path, &self.workers, .{ .tokenizer = false, .dense_quant = .q8 }, &nemo_report);
    }

    fn deinit(self: *Small) void {
        self.nemo.close();
        self.glm.close();
        self.workers.deinit() catch unreachable;
        self.nemo_dir.cleanup();
        self.glm_dir.cleanup();
    }
};

const enough = jit.Need.session + jit.scratch_room + 64 * mib;

test "open models move to a device and back many times" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    const glm = small.glm;
    const nemo = small.nemo;
    const glm_state = try glm.engine().create(gpa, 8);
    defer glm.engine().destroy(gpa, glm_state);
    const nemo_state = try nemo.engine().create(gpa, 8);
    defer nemo.engine().destroy(gpa, nemo_state);

    try testing.expectError(error.NotPlaced, glm.remove());
    try testing.expectError(error.NotPlaced, nemo.remove());
    try testing.expectError(error.BudgetTooSmall, glm.place(.{ .budget = mib }));
    try testing.expectError(error.BudgetTooSmall, nemo.place(.{ .budget = mib }));
    for (0..rounds) |_| {
        _, const first = try Fake.open(gpa);
        try glm.placeOn(first, .{ .budget = enough });
        _, const second = try Fake.open(gpa);
        try nemo.placeOn(second, enough);
        inline for (.{ glm, nemo }) |model| {
            try testing.expectEqual(.gpu, model.placement());
            try testing.expectEqual(3, model.deviceOrdinal());
            try testing.expect(model.deviceBytes() <= enough - jit.Need.session);
        }
        try testing.expectError(error.AlreadyPlaced, glm.place(.{ .budget = enough }));
        try testing.expectError(error.AlreadyPlaced, nemo.place(.{ .budget = enough }));
        try testing.expect(gemv.deviceProjections(&glm.exec()));
        try testing.expect(gemv.deviceProjections(&nemo.nemo.exec));
        try glm.remove();
        try nemo.remove();
        inline for (.{ glm, nemo }) |model| {
            try testing.expectEqual(.cpu, model.placement());
            try testing.expectEqual(null, model.deviceOrdinal());
            try testing.expectEqual(0, model.deviceBytes());
        }
        try testing.expect(!gemv.deviceProjections(&glm.exec()));
        try testing.expect(!gemv.deviceProjections(&nemo.nemo.exec));
    }
    glm.engine().reset(glm_state);
    nemo.engine().reset(nemo_state);
}

test "a model with states cannot take the full mode, and other threads cannot move it" {
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    const nemo = small.nemo;
    const full: nemo_model.Place = .{ .budget = 1 << 40, .mode = .{ .full = 1 } };
    const state = try nemo.engine().create(gpa, 8);
    const mark = try nemo.engine().markCreate(gpa, state);
    try testing.expectError(error.StatesOpen, nemo.place(full));
    nemo.engine().destroy(gpa, state);
    try testing.expectError(error.StatesOpen, nemo.place(full));
    nemo.engine().markDestroy(gpa, mark);
    // This one has no integer experts.
    try testing.expectError(error.UnsupportedDeviceOptions, nemo.place(full));

    const Other = struct {
        fn run(both: *Small, wrong: *usize) void {
            if (both.glm.place(.{ .budget = enough })) |_| {} else |err| wrong.* += @intFromBool(err == error.WrongThread);
            if (both.nemo.place(.{ .budget = enough })) |_| {} else |err| wrong.* += @intFromBool(err == error.WrongThread);
        }
    };
    var wrong: usize = 0;
    const thread = try std.Thread.spawn(.{}, Other.run, .{ &small, &wrong });
    thread.join();
    try testing.expectEqual(2, wrong);
}

test "NVIDIA: every limit gives the results of the host" {
    try card.need();
    var m: Matrices = try .init(6);
    defer m.deinit();
    var small: [3][]const u8 = undefined;
    const groups = m.everything(&small);
    const pool = try Pool.init(gpa, 3);
    defer pool.deinit(gpa);
    const want = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(want);
    const all = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(all);
    const got = try gpa.alloc(f32, Matrices.results);
    defer gpa.free(got);
    try m.multiply(&.{ .pool = pool, .ways = 4 }, want);
    {
        var free = try Compute.initNamed(gpa, "nvidia", 0);
        defer free.deinit();
        try m.multiply(&.{ .compute = &free, .pool = pool, .ways = 4 }, all);
        for (want, all) |a, b| try testing.expectApproxEqAbs(a, b, 1e-3 * @max(1, @abs(a)));
    }
    var compute = try Compute.initNamed(gpa, "nvidia", 0);
    defer compute.deinit();
    var limit: usize = 0;
    var complete = false;
    while (limit <= jit.scratch_room + 24 * mib) : (limit += 4 * mib) {
        compute.limit = limit;
        var taken: usize = 0;
        for (groups) |group| if (try compute.prepare(group)) {
            try compute.prove(gpa, group);
            taken += 1;
        };
        const placed = compute.held.load(.monotonic);
        try m.multiply(&.{ .compute = &compute, .pool = pool, .ways = 4 }, got);
        for (want, got) |a, b| try testing.expectApproxEqAbs(a, b, 1e-3 * @max(1, @abs(a)));
        try testing.expect(compute.held.load(.monotonic) <= limit);
        // Everything went up with `prepare` and `prove`, and nothing in the pass.
        try testing.expectEqual(placed, compute.held.load(.monotonic));
        // With all of them there, each product comes from the same kernel as without a limit.
        complete = taken == groups.len;
        if (complete) try testing.expectEqualSlices(f32, all, got);
    }
    try testing.expect(complete);
}

test "NVIDIA: dense matrices of both kinds run with every number of activations" {
    try card.need();
    const rows = 96;
    const cols = 512;
    var bf16: [rows * cols * 2]u8 = @splat(0);
    var q8: [rows * cols / 32 * 34]u8 = undefined;
    var prng: std.Random.DefaultPrng = .init(8);
    gemv.sowBlockScales(&q8, 34, prng.random());
    var compute = try Compute.initNamed(gpa, "nvidia", 0);
    defer compute.deinit();
    compute.limit = jit.scratch_room + 2 * mib;
    try compute.bf16Prepare(&bf16);
    try compute.q8Prepare(&q8);
    try compute.proveDense(gpa, &bf16, .bf16, rows, cols);
    try compute.proveDense(gpa, &q8, .q8_0, rows, cols);
}

test "NVIDIA: memory comes back after every removal" {
    try card.need();
    var small: Small = undefined;
    try small.init();
    defer small.deinit();
    // More than any card holds when the rounds are added up.
    const block = try gpa.alloc(u8, 1024 * mib);
    defer gpa.free(block);
    @memset(block, 0);
    for (0..16) |_| {
        var compute = try Compute.initNamed(gpa, "nvidia", 0);
        compute.limit = jit.scratch_room + block.len;
        errdefer compute.deinit();
        try compute.bf16Prepare(block);
        try compute.release();
    }
    for (0..rounds) |_| {
        try small.glm.place(.{ .budget = enough });
        try small.nemo.place(.{ .budget = enough });
        try small.glm.remove();
        try small.nemo.remove();
        try testing.expectEqual(0, small.glm.deviceBytes() + small.nemo.deviceBytes());
    }
}
test "Nemo resident removal retains the device and byte count if it cannot settle" {
    const a = @import("anvil");
    const alloc = std.testing.allocator;
    const fake = try a.testing.MemoryFake.init(alloc, 3);
    var device = fake.device;
    defer device.deinit();
    var session = try device.createSession(alloc, try a.TenantId.init(1));
    defer session.deinit();
    var buf = try session.createBuffer(u8, 256, .device_local);
    defer buf.deinit(session) catch unreachable;

    var model: nemo_model.Model = undefined;
    model.owner = std.Thread.getCurrentId();
    model.device = null;
    var parts = [_]@import("nemo_resident/runtime.zig").Part{.{ .device = device, .session = session, .plan = undefined }};
    model.device_model = .{ .parts = &parts, .zero = &.{}, .gpa = alloc };
    model.nemo.open = 0;
    model.nemo.device_model = &model.device_model.?;
    model.status = .{};
    model.status.set(.gpu, 3);
    model.status.bytes.store(buf.raw.count, .monotonic);
    fake.failNextSynchronize(session);
    try std.testing.expectError(error.DeviceFailure, model.remove());
    try std.testing.expectEqual(256, model.deviceBytes());
    try std.testing.expectEqual(3, model.deviceOrdinal());
    try std.testing.expect(model.device_model != null and model.nemo.device_model == null);
    try std.testing.expectEqual(.cpu, model.placement());
}

/// A device that only counts memory, for tests that move models. The caller releases it.
pub fn fakeCard(allocator: std.mem.Allocator) !Compute {
    _, const compute = try Fake.open(allocator);
    return compute;
}
