const std = @import("std");
const moe = @import("../latent_moe.zig");
const ops = @import("../ops.zig");
const a = @import("anvil");
const pool = @import("../pool.zig");
const Context = @import("../Context.zig").Context;
const width = @import("gdp_ir.zig").width;
pub const Group = struct {
    exec: Context,
    s: *moe.State,
    scratch: moe.IntegerScratch,
    output: [width][7680]f32 = undefined,
    experts: moe.Experts = undefined,
    packet: []const f32 = undefined,
    sums: []f32 = undefined,
    err: ?anyerror = null,
    during: ?pool.CallerTask = null,
    /// The experts of this layer that the device has.
    held: ?*const [512]bool = null,
    on_device: bool = false,
    /// Leaves the experts in `held` to the device, and `on_device` says whether the packet has any.
    pub fn setupBeside(self: *Group, e: moe.Experts, in: []const f32, out: []f32, held: ?*const [512]bool) a.Session.Alongside {
        const task_ = self.setup(e, in, out);
        const mask = held orelse return task_;
        var at: usize = 768;
        while (at < in.len) : (at += 788) for (in[at..][0..10]) |id| {
            if (id >= 0 and id < 512 and mask[@intFromFloat(id)]) self.on_device = true;
        };
        if (self.on_device) self.held = mask;
        return task_;
    }
    pub fn setup(self: *Group, e: moe.Experts, in: []const f32, out: []f32) a.Session.Alongside {
        self.experts = e;
        self.packet = in;
        self.sums = out;
        self.err = null;
        self.held = null;
        self.on_device = false;
        return self.task();
    }
    pub fn task(self: *Group) a.Session.Alongside {
        return .{ .ctx = self, .run = run };
    }
    fn run(p: *anyopaque) void {
        const self: *Group = @ptrCast(@alignCast(p));
        self.compute() catch |err| {
            self.err = err;
        };
    }
    pub fn compute(self: *Group) !void {
        const n = self.packet.len / 788;
        if (n < 1 or n > width or n * 788 != self.packet.len or self.sums.len != n * 768) return error.Shape;
        var choices: [width][10]ops.Choice = undefined;
        var c: [width][]const ops.Choice = undefined;
        var x: [width][]const f32 = undefined;
        var y: [width][]f32 = undefined;
        var left: usize = 0;
        for (0..n) |t| {
            const buf = self.packet[t * 788 ..][0..788];
            x[t] = buf[0..768];
            y[t] = &self.output[t];
            var count: usize = 0;
            var last: ?usize = null;
            for (0..10) |k| {
                const id = buf[768 + k];
                const weight = buf[778 + k];
                if (!(id >= 0 and id < 512 and @trunc(id) == id and weight >= 0 and weight <= 3.161)) return error.BadRoute;
                const index: usize = @intFromFloat(id);
                if (last) |before| if (before >= index) return error.BadOrder;
                last = index;
                if (self.held) |held| if (held[index]) continue;
                choices[t][count] = .{ .id = @intCast(index), .weight = weight };
                count += 1;
            }
            c[t] = choices[t][0..count];
            left += count;
        }
        if (left == 0) {
            if (self.during) |own| own.run(own.ctx);
        } else try moe.runIntegerExperts(&self.exec, self.s, &self.scratch, self.experts, x[0..n], c[0..n], y[0..n], self.during);
        for (0..n) |t| {
            const out = self.sums[t * 768 ..][0..768];
            @memset(out, 0);
            for (c[t], 0..) |q, k| for (out, y[t][k * 768 ..][0..768]) |*o, v| {
                o.* += q.weight * v;
            };
        }
    }
};
