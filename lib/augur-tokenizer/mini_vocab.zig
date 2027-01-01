//! A small byte level BPE vocabulary in the shape of the GLM tokenizer: the 256 byte tokens,
//! one token per merge, then the markers. Reference ids come from HuggingFace `tokenizers`
//! 0.23.3 reading the same merges and markers with the GLM-4 pre-tokenizer pattern.

const std = @import("std");
const weights = @import("augur-weights");
const gguf = weights.gguf;
const gpt2_bytes = @import("gpt2_bytes.zig");
const special = @import("special.zig");
const Vocab = @import("Vocab.zig").Vocab;
const Encoder = @import("Encoder.zig").Encoder;

/// Merge `i` joins the two halves of its text and makes token `256 + i`.
pub const merges = [_][]const u8{
    "i n",
    "t h",
    "\u{120} w",
    "\u{120} \u{120}",
    "a n",
    "e a",
    "l l",
    "in g",
    "an d",
    "i x",
    "i th",
    "l a",
    "l d",
    "o r",
    "v e",
    "\u{e3} \u{123}",
    "\u{120} I",
    "\u{120} d",
    "\u{120} f",
    "\u{120} s",
    "\u{120} and",
    "ll o",
    "H e",
    "M a",
    "c a",
    "e d",
    "e s",
    "l ea",
    "n ing",
    "q u",
    "r e",
    "t u",
    "\u{b2} \u{d1}",
    "\u{c3} \u{a9}",
    "\u{ce} \u{b5}",
    "\u{cf} \u{125}",
    "\u{d0} \u{b2}\u{d1}",
    "\u{d1} \u{122}",
    "\u{e3} \u{124}",
    "\u{e3} \u{125}",
    "\u{eb} \u{12d}",
    "\u{f0} \u{141}",
    "\u{120} o",
    "\u{120} t",
    "\u{120} \u{ce}",
    "\u{120} th",
    "\u{120} ca",
    "\u{120} lea",
    "\u{120} \u{f0}\u{141}",
    "\u{120}w ith",
    "\u{120}w or",
    "\u{120}\u{120} \u{120}",
    "ix ed",
    "\u{120}d o",
    "He llo",
    "\u{cf}\u{125} \u{ce}",
    "\u{120}th e",
    "\u{120}wor ld",
    "' S",
    "' d",
    "' m",
    "' s",
    "' t",
    "' ll",
    "' ve",
    "( x",
    ") :",
    "* *",
    "- p",
    "/ and",
    "0 0",
    "1 2",
    "1 4",
    "4 2",
    "4 5",
    "5 9",
    "A S",
    "C AS",
    "E f",
    "E x",
    "F F",
    "M ixed",
    "N ix",
    "O S",
    "R ea",
    "T h",
    "\\ s",
    "_ w",
    "a i",
    "a \u{c3}",
    "a re",
    "b r",
    "c h",
    "c k",
    "c t",
    "d e",
    "d y",
    "d ing",
    "e m",
    "e x",
    "e ld",
    "f or",
    "f \u{c3}\u{a9}",
    "h es",
    "h \u{c3}\u{a9}",
    "i d",
    "i p",
    "i s",
    "i t",
    "i ck",
    "i eld",
    "j i",
    "j u",
    "l ing",
    "m p",
    "m ixed",
    "m id",
    "n y",
    "n a\u{c3}",
    "n ct",
    "o w",
    "o x",
    "o ning",
    "o ji",
    "p ea",
    "p la",
    "p ip",
    "r n",
    "r ning",
    "r ai",
    "s hes",
    "s oning",
    "u nct",
    "x FF",
    "z y",
    "| pip",
    "\u{a4} \u{ed}",
    "\u{a5} \u{e6}",
    "\u{a7} \u{e3}\u{123}",
    "\u{aa} \u{140}",
    "\u{ac} \u{e8}",
    "\u{ae} \u{e3}\u{125}",
    "\u{af} ve",
    "\u{b0} \u{d0}\u{b2}\u{d1}",
    "\u{b4} \u{d1}\u{122}",
    "\u{b5} \u{143}",
    "\u{b8} \u{ec}",
    "\u{b8} \u{d1}\u{122}",
    "\u{b9} \u{ce}",
    "\u{b9} \u{e3}\u{125}",
};

/// The marker texts and their token types, in id order after the merge tokens.
pub const markers = [_]struct { []const u8, i32 }{
    .{ "[gMASK]", 3 },
    .{ "<sop>", 3 },
    .{ "<|system|>", 3 },
    .{ "<|user|>", 3 },
    .{ "<|assistant|>", 3 },
    .{ "<think>", 4 },
    .{ "</think>", 4 },
    .{ "<|begin_of_image|>", 3 },
    .{ "<|begin_of_", 4 },
};

/// Filled in place, never returned by value: the encoder keeps a pointer to the vocabulary,
/// so moving the struct after building it would leave that pointer behind.
pub const Loaded = struct {
    arena: std.heap.ArenaAllocator,
    bytes: []const u8,
    file: gguf.File,
    vocab: Vocab,
    encoder: Encoder,
    markers: special.Markers,

    /// `skip_merge` leaves one merge out of the merge list and keeps its token.
    pub fn init(out: *Loaded, gpa: std.mem.Allocator, skip_merge: ?usize) !void {
        out.arena = std.heap.ArenaAllocator.init(gpa);
        errdefer out.arena.deinit();
        const a = out.arena.allocator();

        const count = 256 + merges.len + markers.len;
        const tokens = try a.alloc([]const u8, count);
        const types = try a.alloc(i32, count);
        for (0..256) |b| {
            var buf: [4]u8 = undefined;
            const n = try std.unicode.utf8Encode(gpt2_bytes.byte_to_code[b], &buf);
            tokens[b] = try a.dupe(u8, buf[0..n]);
            types[b] = 1;
        }
        var kept: std.ArrayList([]const u8) = .empty;
        for (merges, 0..) |merge, i| {
            const space = std.mem.indexOfScalar(u8, merge, ' ').?;
            tokens[256 + i] = try std.mem.concat(a, u8, &.{ merge[0..space], merge[space + 1 ..] });
            types[256 + i] = 1;
            if (skip_merge != i) try kept.append(a, merge);
        }
        for (markers, 0..) |marker, i| {
            tokens[256 + merges.len + i] = marker[0];
            types[256 + merges.len + i] = marker[1];
        }

        var builder = gguf.Builder.init(gpa);
        defer builder.deinit();
        const built = try builder.build(.{
            .{ "tokenizer.ggml.model", weights.gguf_value.Value{ .string = "gpt2" } },
            .{ "tokenizer.ggml.pre", weights.gguf_value.Value{ .string = "glm4" } },
            .{ "tokenizer.ggml.tokens", gguf.StringArray{ .items = tokens } },
            .{ "tokenizer.ggml.token_type", gguf.I32Array{ .items = types } },
            .{ "tokenizer.ggml.merges", gguf.StringArray{ .items = kept.items } },
        }, .{});
        out.bytes = try a.dupe(u8, built);

        out.file = try gguf.File.parse(gpa, out.bytes);
        errdefer out.file.deinit();
        out.vocab = try Vocab.fromGguf(gpa, &out.file);
        errdefer out.vocab.deinit();
        out.encoder = try Encoder.init(gpa, &out.vocab, &out.file);
        errdefer out.encoder.deinit();
        out.markers = try special.Markers.init(gpa, &out.vocab);
    }

    pub fn deinit(self: *Loaded, gpa: std.mem.Allocator) void {
        self.markers.deinit(gpa);
        self.encoder.deinit();
        self.vocab.deinit();
        self.file.deinit();
        self.arena.deinit();
    }
};
