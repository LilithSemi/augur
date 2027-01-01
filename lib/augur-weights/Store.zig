//! An open checkpoint. Every shard is memory mapped read only, so the weight bytes are
//! never copied and the page cache does the paging. Only the index allocates.

const std = @import("std");
const quant = @import("quant.zig");
const gguf = @import("gguf.zig");
const safetensors = @import("safetensors.zig");
const Tensor = @import("Tensor.zig").Tensor;
const Value = @import("gguf/Value.zig").Value;
const container = @import("container.zig");

pub const Advice = container.Advice;
pub const Error = quant.Error;

const page_align = std.heap.page_size_min;

pub const Options = struct {
    /// Applied to each whole mapping as it is created. A per tensor override is `advise`.
    advice: Advice = .normal,
    /// Spread each mapping's pages over every NUMA node. Worth it when the weights are
    /// read by more cores than one memory controller can feed. See `interleaveNodes`.
    interleave: bool = false,
    /// Whether to read each shard into memory of our own instead of mapping the file.
    residency: Residency = .mapped,
};

/// Where the weights live once opened.
///
/// A mapped file's page fault path delivers about a third of what anonymous memory does on a
/// machine with many cores: measured on one 674 MB tensor across 64 threads, 50 GB/s mapped
/// against 149 resident. A model that streams its whole active set for every token feels that
/// directly, so this is worth the memory when there is memory to spare.
pub const Residency = enum {
    mapped,
    /// Costs the whole checkpoint in RAM and buys the placement `interleave` cannot reach.
    resident,
    /// Resident when the shards fit with room left over, mapped otherwise. Running the
    /// machine out of memory is far worse than a slower token.
    automatic,
};

/// How much of the checkpoint has to fit beside itself for `automatic` to take it.
///
/// The weights are not all a process needs: the carried state of every slot, the scratch of
/// every worker, and whatever else the machine is doing all come out of the same memory.
const spare_fraction = 0.35;

/// The trailing `-NNNNN-of-MMMMM<ext>` of a split shard's name. Both containers use it:
/// `model-00002-of-00005.gguf` and `model-00002-of-00048.safetensors`.
const Suffix = struct {
    /// The name with the suffix removed, which every sibling shares.
    stem: []const u8,
    /// This shard's ordinal as the NAME gives it, counting from one.
    no: u32,
    count: u32,
    /// The extension the siblings carry, including the dot.
    ext: []const u8,

    const middle = "-of-";
    const digits = 5;

    fn parse(filename: []const u8) ?Suffix {
        for (Format.extensions) |ext| {
            if (parseExt(filename, ext)) |found| return found;
        }
        return null;
    }

    fn parseExt(filename: []const u8, ext: []const u8) ?Suffix {
        const len = 1 + digits + middle.len + digits + ext.len;
        if (filename.len <= len) return null;
        if (!std.mem.endsWith(u8, filename, ext)) return null;

        const start = filename.len - len;
        if (filename[start] != '-') return null;
        if (!std.mem.eql(u8, filename[start + 1 + digits ..][0..middle.len], middle)) return null;

        const no = fixedDigits(filename[start + 1 ..][0..digits]) orelse return null;
        const count = fixedDigits(filename[start + 1 + digits + middle.len ..][0..digits]) orelse
            return null;
        if (count == 0 or no == 0 or no > count) return null;
        return .{ .stem = filename[0..start], .no = no, .count = count, .ext = ext };
    }

    fn fixedDigits(text: []const u8) ?u32 {
        var value: u32 = 0;
        for (text) |c| {
            if (c < '0' or c > '9') return null;
            value = value * 10 + (c - '0');
        }
        return value;
    }
};

/// Which container a mapping holds. Chosen by sniffing the bytes, not the file name, because
/// a checkpoint may be named anything.
const Format = enum {
    gguf,
    safetensors,

    const extensions = [_][]const u8{ ".gguf", ".safetensors" };

    fn sniff(bytes: []const u8) Format {
        if (bytes.len >= 4 and std.mem.eql(u8, bytes[0..4], "GGUF")) return .gguf;
        return .safetensors;
    }
};

const Parsed = union(Format) {
    gguf: gguf.File,
    safetensors: safetensors.File,

    fn deinit(self: *Parsed) void {
        switch (self.*) {
            inline else => |*file| file.deinit(),
        }
    }

    fn tensorCount(self: Parsed) usize {
        return switch (self) {
            inline else => |file| file.tensorCount(),
        };
    }

    fn tensorAt(self: Parsed, index: usize) Error!Tensor {
        return switch (self) {
            inline else => |file| file.tensorAt(index),
        };
    }

    fn metadata(self: Parsed, key: []const u8) ?Value {
        return switch (self) {
            inline else => |file| file.metadata(key),
        };
    }
};

const Shard = struct {
    file: Parsed,
    mapping: []align(page_align) u8,
};

const Location = struct {
    shard: usize,
    index: usize,
};

pub const Store = struct {
    allocator: std.mem.Allocator,
    shards: []Shard,
    names: std.StringHashMapUnmanaged(Location),
    residency: Residency,
    /// Shards before the first overlay. Those of the overlays come after them.
    base_shards: usize = 0,
    /// Name of the tensor that made `addOverlay` fail.
    fault_buffer: [160]u8 = undefined,
    fault_len: usize = 0,

    /// Accepts the path of any one shard and opens the whole set. Tensor bytes stay in the
    /// mapping, so nothing here copies the weights.
    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        options: Options,
    ) Error!Store {
        var shards: std.ArrayList(Shard) = .empty;
        errdefer {
            for (shards.items) |*s| {
                s.file.deinit();
                std.posix.munmap(s.mapping);
            }
            shards.deinit(allocator);
        }

        var names: std.StringHashMapUnmanaged(Location) = .empty;
        errdefer names.deinit(allocator);

        const suffix = Suffix.parse(std.fs.path.basename(path));

        // Resolved once, before anything is opened, so every shard is placed the same way.
        var resolved = options;
        resolved.residency = switch (options.residency) {
            .mapped, .resident => options.residency,
            .automatic => if (fitsInMemory(io, path, suffix)) .resident else .mapped,
        };

        const first = try mapShard(allocator, io, path, resolved);
        try shards.append(allocator, first);
        const declared = shards.items[0].file.metadata("split.count");

        if (declared) |value| {
            const count_u64 = value.asU64() orelse return error.Malformed;
            const count = std.math.cast(u32, count_u64) orelse return error.Malformed;
            // Without the name pattern there is no way to reach the siblings.
            const parsed = suffix orelse return error.Malformed;
            if (count != parsed.count) return error.ShardMismatch;
            // GGUF counts shards from zero in the metadata and from one in the name.
            if (indexOf(shards.items[0]) + 1 != parsed.no) return error.ShardMismatch;
        }

        // Safetensors carries no split keys at all, so a name that says "one of N" is the
        // only signal there is. Trust it, and cross-check the metadata when a container
        // does supply it.
        if (suffix) |parsed| {
            const dir = std.fs.path.dirname(path);
            for (1..parsed.count + 1) |ordinal| {
                if (ordinal == parsed.no) continue;
                const sibling = try siblingPath(allocator, dir, parsed, @intCast(ordinal));
                defer allocator.free(sibling);
                try shards.append(allocator, try mapShard(allocator, io, sibling, resolved));
            }
        }

        for (shards.items, 0..) |*shard, shard_index| {
            for (0..shard.file.tensorCount()) |i| {
                const tensor = try shard.file.tensorAt(i);
                const slot = try names.getOrPut(allocator, tensor.name);
                if (slot.found_existing) return error.ShardMismatch;
                slot.value_ptr.* = .{ .shard = shard_index, .index = i };
            }
            if (options.advice != .normal) applyAdvice(shard.mapping, options.advice);
            if (options.interleave) interleaveNodes(shard.mapping);
        }

        if (declared != null) {
            const total = shards.items[0].file.metadata("split.tensors.count") orelse
                return error.Malformed;
            const expected = total.asU64() orelse return error.Malformed;
            if (names.count() != expected) return error.ShardMismatch;
        }

        const base_shards = shards.items.len;
        return .{
            .allocator = allocator,
            .base_shards = base_shards,
            .shards = try shards.toOwnedSlice(allocator),
            .names = names,
            .residency = resolved.residency,
        };
    }

    /// The tensor that made the last `addOverlay` fail, or an empty string.
    pub fn fault(self: *const Store) []const u8 {
        return self.fault_buffer[0..self.fault_len];
    }

    fn setFault(self: *Store, name: []const u8) void {
        const len = @min(name.len, self.fault_buffer.len);
        @memcpy(self.fault_buffer[0..len], name[0..len]);
        self.fault_len = len;
    }

    /// Replaces tensors with the ones in an overlay directory. The directory holds an index,
    /// `model.safetensors.index.json` or `consolidated.safetensors.index.json`, and the shards
    /// it names. A name the index lists is read from the overlay, every other name stays as it
    /// was. A later overlay wins over an earlier one. Nothing changes when this fails.
    pub fn addOverlay(self: *Store, io: std.Io, dir: []const u8) Error!void {
        self.fault_len = 0;
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var index_bytes: []u8 = &.{};
        for (overlay_index_names) |index_name| {
            const path = std.fs.path.join(arena, &.{ dir, index_name }) catch return error.OutOfMemory;
            index_bytes = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .unlimited) catch continue;
            break;
        }
        if (index_bytes.len == 0) return error.MissingShard;

        const Index = struct { weight_map: std.json.ArrayHashMap([]const u8) = .{} };
        const parsed = std.json.parseFromSliceLeaky(Index, arena, index_bytes, .{
            .ignore_unknown_fields = true,
        }) catch return error.Malformed;
        const listed = parsed.weight_map;

        var opened: std.ArrayList(Shard) = .empty;
        defer opened.deinit(self.allocator);
        errdefer for (opened.items) |*s| {
            s.file.deinit();
            std.posix.munmap(s.mapping);
        };
        var by_file: std.StringHashMapUnmanaged(usize) = .empty;
        const Swap = struct { name: []const u8, shard: usize, index: usize };
        var swaps: std.ArrayList(Swap) = .empty;

        for (listed.map.keys(), listed.map.values()) |name, file_name| {
            self.setFault(name);
            const base_at = self.names.get(name) orelse return error.OverlayUnknownTensor;
            const base = try self.shards[base_at.shard].file.tensorAt(base_at.index);

            const slot = by_file.getOrPut(arena, file_name) catch return error.OutOfMemory;
            if (!slot.found_existing) {
                const path = std.fs.path.join(arena, &.{ dir, file_name }) catch return error.OutOfMemory;
                var shard = try mapShard(self.allocator, io, path, .{ .residency = self.residency });
                opened.append(self.allocator, shard) catch {
                    shard.file.deinit();
                    std.posix.munmap(shard.mapping);
                    return error.OutOfMemory;
                };
                slot.value_ptr.* = opened.items.len - 1;
            }
            const local = slot.value_ptr.*;
            const found = try findIn(opened.items[local].file, name);
            const tensor = try opened.items[local].file.tensorAt(found);
            if (tensor.quant != base.quant or !std.mem.eql(u64, tensor.dims, base.dims) or
                tensor.data.len != base.data.len) return error.OverlayMismatch;
            swaps.append(arena, .{ .name = name, .shard = local, .index = found }) catch
                return error.OutOfMemory;
        }

        const first = self.shards.len;
        self.shards = self.allocator.realloc(self.shards, first + opened.items.len) catch
            return error.OutOfMemory;
        @memcpy(self.shards[first..], opened.items);
        opened.clearRetainingCapacity();
        for (swaps.items) |swap| {
            self.names.getPtr(swap.name).?.* = .{ .shard = first + swap.shard, .index = swap.index };
        }
        self.fault_len = 0;
    }

    /// Whether an overlay replaces a tensor whose name `match` accepts.
    pub fn replaces(self: *const Store, match: *const fn (name: []const u8) bool) bool {
        var it = self.names.iterator();
        while (it.next()) |entry| {
            if (entry.value_ptr.shard >= self.base_shards and match(entry.key_ptr.*)) return true;
        }
        return false;
    }

    /// Where the weights ended up, which for `automatic` is only known after opening.
    pub fn placement(self: Store) Residency {
        return self.residency;
    }

    pub fn deinit(self: *Store) void {
        for (self.shards) |*shard| {
            shard.file.deinit();
            std.posix.munmap(shard.mapping);
        }
        self.allocator.free(self.shards);
        self.names.deinit(self.allocator);
        self.* = undefined;
    }

    /// How many NUMA nodes the kernel reports online, or null when it does not say. Here
    /// because this is where the placement code already reads it, and a caller sizing a
    /// thread pool needs the same number.
    pub fn numaNodes() ?usize {
        if (@import("numa.zig").Nodes.allowed()) |nodes| return nodes.count();
        return onlineNodeCount();
    }

    /// `MemAvailable` in bytes, or null when the host does not say.
    pub fn memoryAvailable(io: std.Io) ?u64 {
        return availableBytes(io);
    }

    /// Apply the weight placement policy to an anonymous packed matrix.
    pub fn interleaveWeights(bytes: []align(page_align) u8) void {
        interleaveNodes(bytes);
    }

    pub fn shardCount(self: Store) usize {
        return self.shards.len;
    }

    pub fn tensorCount(self: Store) usize {
        var total: usize = 0;
        for (self.shards) |shard| total += shard.file.tensorCount();
        return total;
    }

    pub fn tensorAt(self: Store, index: usize) Error!Tensor {
        var seen: usize = 0;
        for (self.shards) |shard| {
            const count = shard.file.tensorCount();
            if (index < seen + count) return shard.file.tensorAt(index - seen);
            seen += count;
        }
        return error.Malformed;
    }

    pub fn tensorByName(self: Store, name: []const u8) Error!Tensor {
        const at = self.names.get(name) orelse return error.TensorNotFound;
        return self.shards[at.shard].file.tensorAt(at.index);
    }

    pub fn metadata(self: Store, key: []const u8) ?Value {
        for (self.shards) |shard| {
            if (shard.file.metadata(key)) |value| return value;
        }
        return null;
    }

    /// madvise is advisory, so a refusal from the kernel is not the caller's problem.
    pub fn advise(self: Store, tensor: Tensor, hint: Advice) Error!void {
        if (tensor.data.len == 0) return;
        std.debug.assert(self.owns(tensor));

        const page = std.heap.pageSize();
        const start = @intFromPtr(tensor.data.ptr) / page * page;
        const end = std.math.divCeil(
            usize,
            @intFromPtr(tensor.data.ptr) + tensor.data.len,
            page,
        ) catch return error.Malformed;
        const ptr: [*]align(page_align) u8 = @ptrFromInt(start);
        applyAdvice(ptr[0 .. end * page - start], hint);
    }

    fn owns(self: Store, tensor: Tensor) bool {
        const addr = @intFromPtr(tensor.data.ptr);
        for (self.shards) |shard| {
            const base = @intFromPtr(shard.mapping.ptr);
            if (addr >= base and addr + tensor.data.len <= base + shard.mapping.len) return true;
        }
        return false;
    }

    pub fn asContainer(self: *Store) container.Container {
        const vtable = struct {
            fn count(ptr: *anyopaque) usize {
                return cast(ptr).tensorCount();
            }
            fn at(ptr: *anyopaque, index: usize) Error!Tensor {
                return cast(ptr).tensorAt(index);
            }
            fn byName(ptr: *anyopaque, name: []const u8) Error!Tensor {
                return cast(ptr).tensorByName(name);
            }
            fn meta(ptr: *anyopaque, key: []const u8) ?Value {
                return cast(ptr).metadata(key);
            }
            fn hint(ptr: *anyopaque, tensor: Tensor, advice: Advice) Error!void {
                return cast(ptr).advise(tensor, advice);
            }
            fn release(ptr: *anyopaque) void {
                cast(ptr).deinit();
            }
            fn cast(ptr: *anyopaque) *Store {
                return @ptrCast(@alignCast(ptr));
            }
            const table: container.Container.VTable = .{
                .tensorCount = count,
                .tensorAt = at,
                .tensorByName = byName,
                .metadata = meta,
                .advise = hint,
                .deinit = release,
            };
        };
        return .{ .ptr = self, .vtable = &vtable.table };
    }
};

const overlay_index_names = [_][]const u8{
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
};

fn findIn(file: Parsed, name: []const u8) Error!usize {
    for (0..file.tensorCount()) |i| {
        const tensor = try file.tensorAt(i);
        if (std.mem.eql(u8, tensor.name, name)) return i;
    }
    return error.Malformed;
}

fn indexOf(first: Shard) usize {
    const value = first.file.metadata("split.no") orelse return 0;
    const raw = value.asU64() orelse return 0;
    return std.math.cast(usize, raw) orelse 0;
}

/// Whether the shards fit in memory with room left over.
///
/// Every sibling is stated rather than the first being scaled by the count, because nothing
/// promises a split is even. A stat is cheap and a wrong answer here costs the machine.
fn fitsInMemory(io: std.Io, path: []const u8, suffix: ?Suffix) bool {
    const available = availableBytes(io) orelse return false;

    var total: u64 = statSize(io, path) orelse return false;
    if (suffix) |parsed| {
        const dir = std.fs.path.dirname(path);
        var buffer: [std.fs.max_path_bytes]u8 = undefined;
        var fixed: std.heap.FixedBufferAllocator = .init(&buffer);
        for (1..parsed.count + 1) |ordinal| {
            if (ordinal == parsed.no) continue;
            fixed.reset();
            const sibling = siblingPath(fixed.allocator(), dir, parsed, @intCast(ordinal)) catch
                return false;
            total += statSize(io, sibling) orelse return false;
        }
    }

    const room = @as(f64, @floatFromInt(available)) * (1.0 - spare_fraction);
    return @as(f64, @floatFromInt(total)) <= room;
}

fn statSize(io: std.Io, path: []const u8) ?u64 {
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    const stat = file.stat(io) catch return null;
    return stat.size;
}

/// `MemAvailable` from `/proc/meminfo`, in bytes. The kernel's own estimate of what can be
/// handed out without swapping, which is the question being asked.
fn availableBytes(io: std.Io) ?u64 {
    const file = std.Io.Dir.cwd().openFile(io, "/proc/meminfo", .{}) catch return null;
    defer file.close(io);

    // A proc file reports a size of zero, so its bytes have to be read rather than sized, and
    // read STREAMING: the positional reader asks for a length the file will not admit to and
    // comes back with nothing at all.
    var buffer: [8192]u8 = undefined;
    var filled: usize = 0;
    while (filled < buffer.len) {
        const got = file.readStreaming(io, &.{buffer[filled..]}) catch break;
        if (got == 0) break;
        filled += got;
    }
    if (filled == 0) return null;

    var lines = std.mem.tokenizeScalar(u8, buffer[0..filled], '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var fields = std.mem.tokenizeAny(u8, line["MemAvailable:".len..], " \t");
        const value = fields.next() orelse return null;
        const kib = std.fmt.parseInt(u64, value, 10) catch return null;
        return kib * 1024;
    }
    return null;
}

/// Spreads a mapping over every NUMA node, moving pages that are already resident.
///
/// Left alone, a mapping sits on whichever node first touched it, and every core then reads
/// it through that one node's memory controller. On a four node machine here, reading the
/// weights from 64 cores runs at 26 GB/s that way and 179 GB/s interleaved, and decode is
/// limited by exactly this. Advisory like `madvise`: a kernel that refuses leaves the
/// mapping where it already was.
fn interleaveNodes(mapping: []align(page_align) u8) void {
    if (@import("numa.zig").Nodes.allowed()) |nodes| {
        if (nodes.interleave(mapping, true)) return;
    }
    const mpol_interleave = 3;
    const mpol_mf_move = 1 << 1;

    const nodes = onlineNodeCount() orelse return;
    if (nodes <= 1) return;

    const Word = usize;
    const bits = @bitSizeOf(Word);
    var mask: [16]Word = @splat(0);
    if (nodes > mask.len * bits) return;
    for (0..nodes) |n| mask[n / bits] |= @as(Word, 1) << @intCast(n % bits);

    _ = std.os.linux.syscall6(
        .mbind,
        @intFromPtr(mapping.ptr),
        mapping.len,
        mpol_interleave,
        @intFromPtr(&mask),
        nodes + 1,
        mpol_mf_move,
    );
}

/// Reads a shard into memory of our own, spread over every NUMA node.
///
/// A mapped file shares the kernel's page cache, and those pages sit on whichever node first
/// read them however the mapping asks: `mbind` can set the policy but cannot move a page the
/// cache also holds. Reading into anonymous memory instead means the pages are ours, so the
/// policy applies as they are first written. The whole checkpoint then costs real memory,
/// which is why this is not the default.
fn readShard(handle: std.posix.fd_t, len: usize) Error![]align(page_align) u8 {
    const buffer = std.posix.mmap(
        null,
        len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    ) catch return error.OutOfMemory;
    errdefer std.posix.munmap(buffer);

    // Before the first byte is written, so every page lands where the policy says.
    interleaveNodes(buffer);

    var at: usize = 0;
    while (at < len) {
        const want = @min(len - at, 1 << 30);
        const got = std.os.linux.pread(handle, buffer.ptr + at, want, @intCast(at));
        const signed: isize = @bitCast(got);
        if (signed <= 0) return error.MissingShard;
        at += got;
    }
    return buffer;
}

/// One past the highest online NUMA node, or null when the kernel does not say.
fn onlineNodeCount() ?usize {
    const fd = std.os.linux.open("/sys/devices/system/node/online", .{ .ACCMODE = .RDONLY }, 0);
    if (@as(isize, @bitCast(fd)) < 0) return null;
    const handle: i32 = @intCast(fd);
    defer _ = std.os.linux.close(handle);

    var buf: [64]u8 = undefined;
    const got = std.os.linux.read(handle, &buf, buf.len);
    if (@as(isize, @bitCast(got)) <= 0) return null;
    const read: usize = got;

    // The file reads like `0-3` or `0`, so the last number in it is the highest node.
    var highest: ?usize = null;
    var at: usize = 0;
    while (at < read) {
        if (!std.ascii.isDigit(buf[at])) {
            at += 1;
            continue;
        }
        var value: usize = 0;
        while (at < read and std.ascii.isDigit(buf[at])) : (at += 1) {
            value = value * 10 + (buf[at] - '0');
        }
        highest = value;
    }
    return if (highest) |h| h + 1 else null;
}

fn applyAdvice(mapping: []align(page_align) u8, hint: Advice) void {
    const advice: u32 = switch (hint) {
        .normal => std.posix.MADV.NORMAL,
        .random => std.posix.MADV.RANDOM,
        .sequential => std.posix.MADV.SEQUENTIAL,
        .willneed => std.posix.MADV.WILLNEED,
        .dontneed => std.posix.MADV.DONTNEED,
    };
    std.posix.madvise(mapping.ptr, mapping.len, advice) catch {};
}

fn siblingPath(
    allocator: std.mem.Allocator,
    dir: ?[]const u8,
    suffix: Suffix,
    ordinal: u32,
) Error![]u8 {
    var name_buf: [64]u8 = undefined;
    const name_tail = std.fmt.bufPrint(
        &name_buf,
        "-{d:0>5}-of-{d:0>5}{s}",
        .{ ordinal, suffix.count, suffix.ext },
    ) catch return error.Malformed;

    const filename = std.mem.concat(allocator, u8, &.{ suffix.stem, name_tail }) catch
        return error.OutOfMemory;
    if (dir == null or dir.?.len == 0) return filename;
    defer allocator.free(filename);
    return std.fs.path.join(allocator, &.{ dir.?, filename }) catch error.OutOfMemory;
}

fn mapShard(allocator: std.mem.Allocator, io: std.Io, path: []const u8, options: Options) Error!Shard {
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return error.MissingShard;
    defer file.close(io);

    const stat = file.stat(io) catch return error.MissingShard;
    const len = std.math.cast(usize, stat.size) orelse return error.Malformed;
    if (len == 0) return error.NotAContainer;

    const mapping = if (options.residency == .resident)
        try readShard(file.handle, len)
    else
        std.posix.mmap(
            null,
            len,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        ) catch return error.MissingShard;
    errdefer std.posix.munmap(mapping);

    const parsed: Parsed = switch (Format.sniff(mapping)) {
        .gguf => .{ .gguf = try gguf.File.parse(allocator, mapping) },
        .safetensors => .{ .safetensors = try safetensors.File.parse(allocator, mapping) },
    };
    return .{ .file = parsed, .mapping = mapping };
}

const testing = std.testing;

/// A path under the test temporary directory, relative to the working directory, because
/// `Store` resolves through `Io.Dir.cwd()`.
fn tmpPath(tmp: *const testing.TmpDir, name: []const u8) ![]u8 {
    return testing.allocator.print(
        ".zig-cache/tmp/{s}/{s}",
        .{ tmp.sub_path, name },
    );
}

fn writeShard(tmp: *const testing.TmpDir, name: []const u8, bytes: []const u8) !void {
    const file = try tmp.dir.createFile(testing.io, name, .{});
    defer file.close(testing.io);
    try file.writePositionalAll(testing.io, bytes, 0);
}

test "the split suffix parses only a real shard name" {
    const good = Suffix.parse("GLM-5.3-Flash-UD-IQ4_XS-00002-of-00005.gguf").?;
    try testing.expectEqualStrings("GLM-5.3-Flash-UD-IQ4_XS", good.stem);
    try testing.expectEqual(@as(u32, 5), good.count);

    // A name full of hyphens must not be mistaken for a split.
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("GLM-5.3-Flash.gguf"));
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("model.gguf"));
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("a-0002-of-00005.gguf"));
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("a-00002-xx-00005.gguf"));
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("a-0000x-of-00005.gguf"));
}

test "a sibling path keeps the stem and renumbers only the ordinal" {
    const suffix = Suffix.parse("weights-00002-of-00003.gguf").?;
    const bare = try siblingPath(testing.allocator, null, suffix, 1);
    defer testing.allocator.free(bare);
    try testing.expectEqualStrings("weights-00001-of-00003.gguf", bare);

    const nested = try siblingPath(testing.allocator, "some/dir", suffix, 3);
    defer testing.allocator.free(nested);
    try testing.expectEqualStrings("some/dir/weights-00003-of-00003.gguf", nested);
}

test "a single file store indexes its tensors and returns their bytes" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{
        .{ "alpha", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "beta", [_]u64{4}, quant.QuantType.f32 },
    });
    try writeShard(&tmp, "solo.gguf", bytes);
    const path = try tmpPath(&tmp, "solo.gguf");
    defer testing.allocator.free(path);

    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    try testing.expectEqual(@as(usize, 1), store.shardCount());
    try testing.expectEqual(@as(usize, 2), store.tensorCount());
    const alpha = try store.tensorByName("alpha");
    try testing.expectEqual(@as(usize, 34), alpha.data.len);
    try testing.expectEqual(@as(u8, 0xAA), alpha.data[0]);
    try testing.expectError(error.TensorNotFound, store.tensorByName("gamma"));
}

/// Builds a metadata-only shard one plus a shard two holding `tensors`, exactly the shape
/// llama.cpp produces: shard one declares zero tensors and ends after its key-value section.
fn writeSplitPair(
    tmp: *const testing.TmpDir,
    stem: []const u8,
    declared_total: i32,
    tensors: anytype,
) !void {
    var head = gguf.Builder.init(testing.allocator);
    defer head.deinit();
    const head_bytes = try head.build(.{
        .{ "split.no", Value{ .u16 = 0 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = declared_total } },
    }, .{});

    var body = gguf.Builder.init(testing.allocator);
    defer body.deinit();
    const body_bytes = try body.build(.{
        .{ "split.no", Value{ .u16 = 1 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = declared_total } },
    }, tensors);

    var name_buf: [128]u8 = undefined;
    try writeShard(tmp, try std.fmt.bufPrint(&name_buf, "{s}-00001-of-00002.gguf", .{stem}), head_bytes);
    try writeShard(tmp, try std.fmt.bufPrint(&name_buf, "{s}-00002-of-00002.gguf", .{stem}), body_bytes);
}

test "a two shard store resolves its sibling and indexes both shards" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSplitPair(&tmp, "m", 2, .{
        .{ "first", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "second", [_]u64{4}, quant.QuantType.f32 },
    });

    const path = try tmpPath(&tmp, "m-00001-of-00002.gguf");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    try testing.expectEqual(@as(usize, 2), store.shardCount());
    try testing.expectEqual(@as(usize, 2), store.tensorCount());
    try testing.expectEqualStrings("second", (try store.tensorByName("second")).name);
    try testing.expectEqual(@as(u8, 0xAA), (try store.tensorByName("first")).data[0]);
}

test "opening the second shard of a split finds the whole set" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeSplitPair(&tmp, "m", 2, .{
        .{ "first", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "second", [_]u64{4}, quant.QuantType.f32 },
    });

    const path = try tmpPath(&tmp, "m-00002-of-00002.gguf");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    try testing.expectEqual(@as(usize, 2), store.shardCount());
    try testing.expectEqual(@as(usize, 2), store.tensorCount());
    try testing.expectEqualStrings("first", (try store.tensorByName("first")).name);
}

test "a missing sibling shard is reported rather than crashing" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var head = gguf.Builder.init(testing.allocator);
    defer head.deinit();
    const head_bytes = try head.build(.{
        .{ "split.no", Value{ .u16 = 0 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = 1 } },
    }, .{});
    try writeShard(&tmp, "lonely-00001-of-00002.gguf", head_bytes);

    const path = try tmpPath(&tmp, "lonely-00001-of-00002.gguf");
    defer testing.allocator.free(path);
    try testing.expectError(
        error.MissingShard,
        Store.open(testing.allocator, testing.io, path, .{}),
    );
}

test "a split tensor total that disagrees with the shards is rejected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    // Two tensors exist but the header claims three.
    try writeSplitPair(&tmp, "m", 3, .{
        .{ "first", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "second", [_]u64{4}, quant.QuantType.f32 },
    });

    const path = try tmpPath(&tmp, "m-00001-of-00002.gguf");
    defer testing.allocator.free(path);
    try testing.expectError(
        error.ShardMismatch,
        Store.open(testing.allocator, testing.io, path, .{}),
    );
}

test "the same tensor name in two shards is rejected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var head = gguf.Builder.init(testing.allocator);
    defer head.deinit();
    const head_bytes = try head.build(.{
        .{ "split.no", Value{ .u16 = 0 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = 2 } },
    }, .{.{ "same", [_]u64{32}, quant.QuantType.q8_0 }});

    var body = gguf.Builder.init(testing.allocator);
    defer body.deinit();
    const body_bytes = try body.build(.{
        .{ "split.no", Value{ .u16 = 1 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = 2 } },
    }, .{.{ "same", [_]u64{32}, quant.QuantType.q8_0 }});

    try writeShard(&tmp, "dup-00001-of-00002.gguf", head_bytes);
    try writeShard(&tmp, "dup-00002-of-00002.gguf", body_bytes);

    const path = try tmpPath(&tmp, "dup-00001-of-00002.gguf");
    defer testing.allocator.free(path);
    try testing.expectError(
        error.ShardMismatch,
        Store.open(testing.allocator, testing.io, path, .{}),
    );
}

test "split keys on a path with no shard suffix are rejected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{
        .{ "split.no", Value{ .u16 = 0 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = 1 } },
    }, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    try writeShard(&tmp, "nosuffix.gguf", bytes);

    const path = try tmpPath(&tmp, "nosuffix.gguf");
    defer testing.allocator.free(path);
    try testing.expectError(
        error.Malformed,
        Store.open(testing.allocator, testing.io, path, .{}),
    );
}

test "advise accepts every hint on a mapped tensor" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "a", [_]u64{256}, quant.QuantType.q8_0 }});
    try writeShard(&tmp, "advice.gguf", bytes);

    const path = try tmpPath(&tmp, "advice.gguf");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{ .advice = .random });
    defer store.deinit();

    const tensor = try store.tensorByName("a");
    inline for (.{ .normal, .random, .sequential, .willneed, .dontneed }) |hint| {
        try store.advise(tensor, hint);
    }
}

test "a store used through the container seam answers the same as calling it directly" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.build(
        .{.{ "general.architecture", Value{ .string = "glm5next" } }},
        .{.{ "only", [_]u64{32}, quant.QuantType.q8_0 }},
    );
    try writeShard(&tmp, "seam.gguf", bytes);

    const path = try tmpPath(&tmp, "seam.gguf");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    const c = store.asContainer();
    try testing.expectEqual(store.tensorCount(), c.tensorCount());
    try testing.expectEqualStrings("only", (try c.tensorByName("only")).name);
    try testing.expectEqualSlices(u8, (try store.tensorAt(0)).data, (try c.tensorAt(0)).data);
    try testing.expectEqualStrings("glm5next", c.metadata("general.architecture").?.asString().?);
    try testing.expectError(error.TensorNotFound, c.tensorByName("missing"));
}

/// A minimal valid safetensors file with one f32 tensor of `elems` elements.
fn safetensorsBytes(name: []const u8, elems: usize) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(testing.allocator);
    try header.print(testing.allocator, "{{\"{s}\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ name, elems, elems * 4 });

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(testing.allocator);
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header.items.len, .little);
    try out.appendSlice(testing.allocator, &len_bytes);
    try out.appendSlice(testing.allocator, header.items);
    try out.appendNTimes(testing.allocator, 0xAA, elems * 4);
    return out.toOwnedSlice(testing.allocator);
}

test "the suffix parser accepts both container extensions and reports the ordinal" {
    const gg = Suffix.parse("m-00002-of-00005.gguf").?;
    try testing.expectEqualStrings("m", gg.stem);
    try testing.expectEqual(@as(u32, 2), gg.no);
    try testing.expectEqual(@as(u32, 5), gg.count);
    try testing.expectEqualStrings(".gguf", gg.ext);

    const st = Suffix.parse("model-00002-of-00048.safetensors").?;
    try testing.expectEqualStrings("model", st.stem);
    try testing.expectEqual(@as(u32, 2), st.no);
    try testing.expectEqual(@as(u32, 48), st.count);
    try testing.expectEqualStrings(".safetensors", st.ext);

    // An ordinal above the count, or of zero, is not a shard name.
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("m-00009-of-00005.gguf"));
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("m-00000-of-00005.gguf"));
    try testing.expectEqual(@as(?Suffix, null), Suffix.parse("m-00001-of-00002.bin"));
}

test "the format is chosen by sniffing the bytes and not the name" {
    try testing.expectEqual(Format.gguf, Format.sniff("GGUF\x03\x00\x00\x00"));
    try testing.expectEqual(Format.safetensors, Format.sniff("\x58\x00\x00\x00\x00\x00\x00\x00{"));
    try testing.expectEqual(Format.safetensors, Format.sniff("GG"));
}

test "a single safetensors file opens through the same store" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const bytes = try safetensorsBytes("solo", 4);
    defer testing.allocator.free(bytes);
    try writeShard(&tmp, "one.safetensors", bytes);

    const path = try tmpPath(&tmp, "one.safetensors");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    try testing.expectEqual(@as(usize, 1), store.shardCount());
    try testing.expectEqual(@as(usize, 1), store.tensorCount());
    const t = try store.tensorByName("solo");
    try testing.expectEqualSlices(u64, &[_]u64{4}, t.dims);
    try testing.expectEqual(@as(u8, 0xAA), t.data[0]);
}

test "a split safetensors set resolves from the name alone, with no split metadata" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const one = try safetensorsBytes("first", 4);
    defer testing.allocator.free(one);
    const two = try safetensorsBytes("second", 8);
    defer testing.allocator.free(two);
    try writeShard(&tmp, "m-00001-of-00002.safetensors", one);
    try writeShard(&tmp, "m-00002-of-00002.safetensors", two);

    // Opening the SECOND shard must still find the first, which is the case that breaks
    // when the self ordinal is taken from metadata safetensors does not carry.
    const path = try tmpPath(&tmp, "m-00002-of-00002.safetensors");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    try testing.expectEqual(@as(usize, 2), store.shardCount());
    try testing.expectEqual(@as(usize, 2), store.tensorCount());
    try testing.expectEqualStrings("first", (try store.tensorByName("first")).name);
    try testing.expectEqualStrings("second", (try store.tensorByName("second")).name);
}

test "a gguf shard whose name ordinal disagrees with split.no is rejected" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    // The metadata says shard index 1, but the name says shard one of two, index 0.
    const bytes = try b.build(.{
        .{ "split.no", Value{ .u16 = 1 } },
        .{ "split.count", Value{ .u16 = 2 } },
        .{ "split.tensors.count", Value{ .i32 = 1 } },
    }, .{.{ "a", [_]u64{4}, quant.QuantType.f32 }});
    try writeShard(&tmp, "bad-00001-of-00002.gguf", bytes);

    const path = try tmpPath(&tmp, "bad-00001-of-00002.gguf");
    defer testing.allocator.free(path);
    try testing.expectError(
        error.ShardMismatch,
        Store.open(testing.allocator, testing.io, path, .{}),
    );
}

test "a store over mixed shards indexes both container kinds" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    // Deliberately odd but legal: the name pattern says two shards, and each is sniffed
    // independently, so a set does not have to be homogeneous.
    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const gg = try b.build(.{}, .{.{ "from_gguf", [_]u64{4}, quant.QuantType.f32 }});
    const st = try safetensorsBytes("from_safetensors", 4);
    defer testing.allocator.free(st);

    try writeShard(&tmp, "mix-00001-of-00002.gguf", gg);
    try writeShard(&tmp, "mix-00002-of-00002.gguf", st);

    const path = try tmpPath(&tmp, "mix-00001-of-00002.gguf");
    defer testing.allocator.free(path);
    var store = try Store.open(testing.allocator, testing.io, path, .{});
    defer store.deinit();

    try testing.expectEqual(@as(usize, 2), store.tensorCount());
    try testing.expectEqualStrings("from_gguf", (try store.tensorByName("from_gguf")).name);
    try testing.expectEqualStrings("from_safetensors", (try store.tensorByName("from_safetensors")).name);
}

test "a resident store reads the same bytes a mapped one does" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{
        .{ "alpha", [_]u64{32}, quant.QuantType.q8_0 },
        .{ "beta", [_]u64{4}, quant.QuantType.f32 },
    });
    try writeShard(&tmp, "placed.gguf", bytes);
    const path = try tmpPath(&tmp, "placed.gguf");
    defer testing.allocator.free(path);

    var mapped = try Store.open(testing.allocator, testing.io, path, .{ .residency = .mapped });
    defer mapped.deinit();
    var resident = try Store.open(testing.allocator, testing.io, path, .{ .residency = .resident });
    defer resident.deinit();

    try testing.expectEqual(Residency.mapped, mapped.placement());
    try testing.expectEqual(Residency.resident, resident.placement());
    try testing.expectEqual(mapped.tensorCount(), resident.tensorCount());

    for (0..mapped.tensorCount()) |i| {
        const want = try mapped.tensorAt(i);
        const got = try resident.tensorAt(i);
        try testing.expectEqualStrings(want.name, got.name);
        try testing.expectEqual(want.quant, got.quant);
        try testing.expectEqualSlices(u64, want.dims, got.dims);
        try testing.expectEqualSlices(u8, want.data, got.data);
    }
}

test "an automatic store settles on one placement or the other" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var b = gguf.Builder.init(testing.allocator);
    defer b.deinit();
    const bytes = try b.build(.{}, .{.{ "alpha", [_]u64{32}, quant.QuantType.q8_0 }});
    try writeShard(&tmp, "auto.gguf", bytes);
    const path = try tmpPath(&tmp, "auto.gguf");
    defer testing.allocator.free(path);

    var store = try Store.open(testing.allocator, testing.io, path, .{ .residency = .automatic });
    defer store.deinit();

    // A few hundred bytes against whatever the machine has free, so this should be resident,
    // but the point of the test is that `automatic` never survives into the answer.
    try testing.expect(store.placement() != .automatic);
    const tensor = try store.tensorAt(0);
    try testing.expectEqualStrings("alpha", tensor.name);
}
