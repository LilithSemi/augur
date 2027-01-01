//! The hyper connections of a slab on the cards, which hold the residual while the slab is open, and
//! the delta nets and the experts of its layers, which take the block inputs from there.
//! `forward` sees only these functions, so a test can stand in for the cards.

const Context = @import("../Context.zig").Context;
const delta_net = @import("delta_net.zig");
const loader = @import("loader.zig");
const tensix = @import("../tensix.zig");

pub const Error = error{Malformed};

/// The parts of one round, in the order in which they run. All lists have the rows of the slab.
pub const Step = struct {
    /// The residual comes from here. The first step of a slab needs it.
    load: ?[]const []const f32 = null,
    /// Adds these block outputs to the residual, with the gains of the last read.
    write: ?[]const []const f32 = null,
    /// The same with the output of the last `CardHyper.delta`. Not together with `write` or `load`.
    write_delta: bool = false,
    /// The residual goes here.
    store: ?[]const []f32 = null,
    read: ?Read = null,
};

/// Reads the connection `index`, see `indexOf`. `xs` gets the block inputs. It is empty when only the
/// cards use them.
pub const Read = struct { index: usize, xs: []const []f32 };

/// One delta net for all rows of the slab, which are one text. The cards keep the state of one text
/// from round to round.
pub const Delta = struct {
    /// The number of the layer among those with a delta net.
    index: usize,
    /// The state before the first row, without pending updates. Null goes on from the state on the cards.
    load: ?*const delta_net.State = null,
    /// Gets the matrices and the history after the last row. It must have no pending updates.
    store: ?*delta_net.State = null,
    /// The copy of the state on the cards that the round reads and writes, see `Rows`.
    copy: u1 = 0,
};

/// One delta net for up to 32 rows of the host, which are one text. No slab is open.
pub const Rows = struct {
    index: usize,
    /// The cards have two copies of the state of a layer. The round starts from the copy `from` and
    /// leaves the state after the last row in `to`. When they differ, `from` stays as it is.
    from: u1,
    to: u1,
    /// Without rows the state only moves.
    xs: []const []const f32 = &.{},
    /// The outputs of the last `outs.len` rows.
    outs: []const []f32 = &.{},
    /// As in `Delta`. With a load the copy `from` is not read.
    load: ?*const delta_net.State = null,
    store: ?*delta_net.State = null,
};

/// The experts of a block for the block inputs of the last step.
pub const Sums = struct {
    w: *const loader.ExpertsWeights,
    /// The rows of each expert. The shared one has the number after the last expert.
    groups: []const tensix.Group,
    /// `weights[t][slot]` is the factor of the expert that row `t` has in this slot.
    weights: []const []const f32,
    /// `outs[t]` gets the weighted sum of the results of row `t`.
    outs: []const []f32,
};

/// The functions for the experts. All work on the block inputs of the last step, which was a read.
pub const Experts = struct {
    /// `scores[t]` gets the product of the router and the block input of row `t`.
    route: *const fn (ctx: *anyopaque, exec: *const Context, w: *const loader.ExpertsWeights, scores: []const []f32) Error!void,
    /// The dot product of the block input of row `row` and `with`, after `route`. Threads can call it at
    /// the same time.
    dot: *const fn (ctx: *anyopaque, row: usize, with: []const f32) f32,
    sum: *const fn (ctx: *anyopaque, exec: *const Context, todo: Sums) Error!void,
};

pub const Side = enum(u1) { mixer, experts };

/// The number of the connection before the token mixer or the experts of a layer.
pub fn indexOf(layer: usize, side: Side) usize {
    return 2 * layer + @backingInt(side);
}

pub const CardHyper = struct {
    ctx: *anyopaque,
    vtable: *const VTable,
    /// The most rows of a slab.
    most_rows: usize,

    pub const VTable = struct {
        open: *const fn (ctx: *anyopaque, rows: usize) Error!void,
        step: *const fn (ctx: *anyopaque, exec: *const Context, todo: Step) Error!void,
        close: *const fn (ctx: *anyopaque) void,
        /// Null when the delta nets are on the host.
        delta: ?*const fn (ctx: *anyopaque, exec: *const Context, todo: Delta) Error!void = null,
        rows: ?*const fn (ctx: *anyopaque, exec: *const Context, todo: Rows) Error!void = null,
        /// Null when the experts take their inputs from the host.
        experts: ?*const Experts = null,
    };

    /// Starts a slab. Only one is open at a time, and each needs `close`, also after an error.
    pub fn open(self: CardHyper, count: usize) Error!void {
        return self.vtable.open(self.ctx, count);
    }

    pub fn step(self: CardHyper, exec: *const Context, todo: Step) Error!void {
        return self.vtable.step(self.ctx, exec, todo);
    }

    pub fn hasDeltas(self: CardHyper) bool {
        return self.vtable.delta != null;
    }

    /// Runs a delta net on the block inputs of the last step, which was a read. The next step must have
    /// `write_delta`.
    pub fn delta(self: CardHyper, exec: *const Context, todo: Delta) Error!void {
        const call = self.vtable.delta orelse return error.Malformed;
        return call(self.ctx, exec, todo);
    }

    pub fn hasRows(self: CardHyper) bool {
        return self.vtable.rows != null;
    }

    /// Runs a delta net between slabs.
    pub fn rows(self: CardHyper, exec: *const Context, todo: Rows) Error!void {
        const call = self.vtable.rows orelse return error.Malformed;
        return call(self.ctx, exec, todo);
    }

    pub fn close(self: CardHyper) void {
        self.vtable.close(self.ctx);
    }
};
