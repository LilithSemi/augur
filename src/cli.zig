//! Command line grammar of the augur driver.
//!
//! One table of options drives both the parser and the two help texts, so a flag cannot be
//! accepted without being listed or listed without being accepted. Parsing takes a slice of
//! strings and touches nothing else, which keeps it testable with literals.

const std = @import("std");

pub const version = "0.1.0";
pub const default_address = "127.0.0.1:8080";

/// How hard the model is told to think. The template accepts these three words only, and
/// capitalises whichever it is given.
///
/// The whole line goes to the encoder in one piece. Encoding "Reasoning Effort: " and "Max"
/// apart gives a different and wrong split, because the space belongs to the word after it.
pub const Effort = enum {
    low,
    high,
    max,

    pub fn system(self: Effort) []const u8 {
        return switch (self) {
            .low => "Reasoning Effort: Low",
            .high => "Reasoning Effort: High",
            .max => "Reasoning Effort: Max",
        };
    }
};

pub const Action = enum { run, help, help_all, version, list_devices };

pub const Mode = enum { serve, chat, oneshot };

pub const Args = struct {
    action: Action = .run,
    model: ?[]const u8 = null,
    /// A file that names the models to serve and all their settings.
    config: ?[]const u8 = null,
    prompt: ?[]const u8 = null,
    prompt_file: ?[]const u8 = null,
    system: ?[]const u8 = null,
    prefill: ?[]const u8 = null,
    effort: ?Effort = null,
    /// Set by `--effort none`: the model starts its answer with no thinking.
    thinking_off: bool = false,
    temp: ?f32 = null,
    top_p: ?f32 = null,
    top_k: ?usize = null,
    min_p: ?f32 = null,
    seed: ?u64 = null,
    tokens: ?u32 = null,
    max_thinking_tokens: ?u32 = null,
    seq: ?u32 = null,
    /// Null leaves the choice to whether stdin is a terminal.
    conversation: ?bool = null,
    perf: bool = true,
    trace: bool = false,
    sums: bool = false,
    profile: bool = false,
    layer_times: bool = false,
    nvfp4: bool = false,
    expert_rows: usize = 0,
    resident_down: bool = false,
    resident_active: bool = false,
    pack_experts: bool = false,
    cluster: bool = false,
    pack_local: bool = false,
    bind_experts: bool = false,
    repeat: u32 = 1,
    region_ab: bool = false,
    draft: bool = false,
    lookup: u32 = 0,
    speculate: bool = false,
    mtp: bool = false,
    mtp_depth: u32 = 1,
    adaptive_moe: bool = false,
    adaptive_draft: bool = false,
    draft_margin: f32 = 0,
    /// Null takes the default of the model.
    chunk: ?u32 = null,
    slots: u32 = 3,
    workers: u32 = 8,
    stop_timeout_s: u32 = 10,
    serve: ?[]const u8 = null,
    chat: bool = false,
    score: bool = false,
    shared_only: bool = false,
    layers: ?u32 = null,
    raw: bool = false,
    perf_map: bool = false,
    /// Null leaves the choice to whether stdout is a terminal.
    stream: ?bool = null,
    threads: ?usize = null,
    kernel_cache: ?[]const u8 = null,
    compute: []const u8 = "auto",
    /// Card numbers for `--compute tenstorrent`, with commas between them. Null takes all cards.
    cards: ?[]const u8 = null,
    /// From `--card-clock`. Null is `auto`, and the option needs `--compute tenstorrent`.
    card_clock: ?CardClock = null,
    /// From `--card-hyper`. Null is on with cards, and the option needs `--compute tenstorrent`.
    card_hyper: ?bool = null,
    /// From `--card-delta`. Null follows `card_hyper`, and on needs it.
    card_delta: ?bool = null,
    /// From `--card-delta-write`. Null follows `card_delta`, and on needs it.
    card_delta_write: ?bool = null,
    /// From `--card-experts`. Null follows `card_delta`, and on needs `card_hyper`.
    card_experts: ?bool = null,
    /// Format of the attention cache on the host, from `--kv-cache cpu=FORMAT`. Null takes the model default.
    kv_cache_cpu: ?KvFormat = null,
    /// Rows of a pass that reads a prompt, from `--slab`. Null lets the model choose.
    slab: ?u32 = null,
    device: u32 = 0,
    warmup: ?bool = null,
    prefault: bool = false,
    bench: bool = false,
    kernels: bool = false,
    /// The `--scope` argument itself, so the re-exec can drop that one and no other. A prompt
    /// may literally be "--scope".
    scope_arg: ?[*]const u8 = null,
    no_interleave: bool = false,
    no_host_batch: bool = false,
    q6_integer: bool = false,
    resident: ?bool = null,
    nemo_resident: bool = false,
    nemo_block_prefill: bool = true,
    nemo_parts: ?[]const u8 = null,
    dense_quant: DenseQuant = .none,
    expert_load: ExpertLoad = .demand,
    /// Paths with commas between them.
    expert_list: ?[]const u8 = null,
    expert_math: ExpertMath = .exact,
    overlays: [max_overlays][]const u8 = undefined,
    overlay_count: usize = 0,
    prompt_ids: ?[]const u8 = null,
    emit_ids: bool = false,
    ids_out: ?[]const u8 = null,
    logprobs: bool = false,
    requests: ?[]const u8 = null,
    /// Set by `--score-ids`: the requests carry the response ids, which are scored.
    score_ids: bool = false,
    responses: ?[]const u8 = null,
};

/// Which dense matrices of a Nemo checkpoint load as blocks of 8 or 4 bit codes instead of bf16.
pub const DenseQuant = enum {
    none,
    q8,
    q8_head,
    q4,
    q4_head,

    fn parse(text: []const u8) ?DenseQuant {
        if (std.mem.eql(u8, text, "q8+head")) return .q8_head;
        if (std.mem.eql(u8, text, "q4+head")) return .q4_head;
        const found = std.meta.stringToEnum(DenseQuant, text) orelse return null;
        return if (found == .q8_head or found == .q4_head) null else found;
    }
};

pub const ExpertLoad = enum { demand, ram, vram, vram_ram };

/// How the routed experts of a Nemo checkpoint are multiplied on the host.
pub const ExpertMath = enum { exact, integer };
/// When Tenstorrent cards run at the full tile clock.
pub const CardClock = enum { auto, full, low };
/// Format of the keys and values in an attention cache.
pub const KvFormat = enum { f32, bf16 };

/// Most `--overlay` directories one run takes.
pub const max_overlays = 8;

pub const Error = error{
    UnknownOption,
    MissingValue,
    InvalidValue,
    UnexpectedValue,
    Conflict,
    ConfigCovers,
    MissingModel,
    MissingPrompt,
};

/// What went wrong, for the message. Both slices borrow from the argument list.
pub const Diagnostic = struct {
    option: []const u8 = "",
    value: []const u8 = "",
    reason: []const u8 = "",

    pub fn write(self: Diagnostic, err: Error, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (err) {
            error.UnknownOption => try w.print("error: unknown option '{s}'\n", .{self.option}),
            error.MissingValue => try w.print("error: option '{s}' needs a value\n", .{self.option}),
            error.InvalidValue => try w.print("error: invalid value '{s}' for '{s}'{s}{s}\n", .{
                self.value, self.option, if (self.reason.len > 0) ": " else "", self.reason,
            }),
            error.UnexpectedValue => try w.print("error: option '{s}' takes no value\n", .{self.option}),
            error.Conflict => try w.print("error: {s}\n", .{self.reason}),
            error.ConfigCovers => try w.print("error: '{s}' {s}\n", .{ self.option, self.reason }),
            error.MissingModel => try w.writeAll("error: no model given, use -m <gguf>\n"),
            error.MissingPrompt => try w.writeAll("error: no prompt given, use -p <text>, -f <file> or -cnv\n"),
        }
        try w.writeAll("try 'augur --help' for the list of options\n");
    }
};

const Opt = enum {
    help,
    help_all,
    version,
    list_devices,
    perf_map,
    model,
    config,
    prompt,
    file,
    system,
    tokens,
    max_thinking_tokens,
    seq,
    chunk,
    threads,
    seed,
    stream,
    no_stream,
    temp,
    top_k,
    top_p,
    min_p,
    conversation,
    no_conversation,
    raw,
    effort,
    perf,
    no_perf,
    compute,
    cards,
    card_clock,
    card_hyper,
    card_delta,
    card_delta_write,
    card_experts,
    kv_cache,
    slab,
    device,
    resident,
    no_resident,
    nemo_resident,
    no_nemo_block_prefill,
    nemo_parts,
    expert_load,
    expert_list,
    dense_quant,
    expert_math,
    serve,
    chat,
    prefill,
    nvfp4,
    gpu_expert_rows,
    resident_active,
    resident_down,
    pack_experts,
    pack_local,
    bind_experts,
    prefault,
    no_interleave,
    no_host_batch,
    q6_integer,
    cluster,
    scope,
    kernel_cache,
    warmup,
    no_warmup,
    layers,
    shared_only,
    score,
    trace,
    sums,
    layer_times,
    profile,
    region_ab,
    repeat,
    bench,
    kernels,
    draft,
    lookup,
    speculate,
    mtp,
    mtp_depth,
    adaptive_moe,
    adaptive_draft,
    draft_margin,
    slots,
    workers,
    stop_timeout,
    overlay,
    prompt_ids,
    emit_ids,
    ids_out,
    logprobs,
    requests,
    score_ids,
    responses,
};

const Group = enum {
    input,
    generation,
    sampling,
    chat,
    compute,
    server,
    info,
    prompt_format,
    memory,
    warmup,
    diagnostics,
    speculation,
    server_tuning,

    fn heading(self: Group) []const u8 {
        return switch (self) {
            .input => "Model and prompt",
            .generation => "Generation",
            .sampling => "Sampling",
            .chat => "Chat",
            .compute => "Compute",
            .server => "Server",
            .info => "Information",
            .prompt_format => "Prompt format (developer)",
            .memory => "Memory and placement (developer)",
            .warmup => "Warmup (developer)",
            .diagnostics => "Diagnostics (developer)",
            .speculation => "Speculation and tuning (experimental)",
            .server_tuning => "Server tuning (developer)",
        };
    }

    fn common(self: Group) bool {
        return switch (self) {
            .input, .generation, .sampling, .chat, .compute, .server, .info => true,
            else => false,
        };
    }
};

const Spec = struct {
    opt: Opt,
    group: Group,
    /// Names shown in the help.
    names: []const []const u8,
    /// Names that are still accepted but no longer shown.
    aliases: []const []const u8 = &.{},
    /// The placeholder for the value, or null when the option is a switch.
    meta: ?[]const u8 = null,
    /// The value may be left off, in which case the option takes none.
    optional_value: bool = false,
    help: []const u8,
    /// Shown only by `--help-all`, whatever the group says.
    all_only: bool = false,
};

const specs = [_]Spec{
    .{ .opt = .model, .group = .input, .names = &.{ "-m", "--model" }, .meta = "PATH", .help = "first shard of the checkpoint, the one holding the metadata" },
    .{ .opt = .config, .group = .server, .names = &.{"--config"}, .meta = "FILE", .help = "serve the models of a ZON file, see examples/fleet.zon" },
    .{ .opt = .prompt, .group = .input, .names = &.{ "-p", "--prompt" }, .meta = "TEXT", .help = "text to condition on, or the first message with -cnv" },
    .{ .opt = .file, .group = .input, .names = &.{ "-f", "--file" }, .aliases = &.{"--prompt-file"}, .meta = "PATH", .help = "read the prompt from a file instead" },
    .{ .opt = .system, .group = .input, .names = &.{ "-sys", "--system-prompt" }, .meta = "TEXT", .help = "system message for chat" },

    .{ .opt = .tokens, .group = .generation, .names = &.{ "-n", "--n-predict" }, .aliases = &.{"--tokens"}, .meta = "N", .help = "tokens to generate, default until the model stops" },
    .{ .opt = .max_thinking_tokens, .group = .generation, .names = &.{"--max-thinking-tokens"}, .meta = "N", .help = "close an open thought after N new tokens, default unlimited" },
    .{ .opt = .seq, .group = .generation, .names = &.{ "-c", "--ctx-size" }, .aliases = &.{"--seq"}, .meta = "N", .help = "attention window to reserve, default enough for the prompt and the tokens" },
    .{ .opt = .chunk, .group = .generation, .names = &.{ "-b", "--batch-size" }, .aliases = &.{"--chunk"}, .meta = "N", .help = "prefill this many tokens per pass over the weights, default 64 for GLM and Llama and 256 for DeepSeek" },
    .{ .opt = .threads, .group = .generation, .names = &.{ "-t", "--threads" }, .meta = "N", .help = "worker threads for the matrix kernels, default half the cores on multi-node hosts" },
    .{ .opt = .seed, .group = .generation, .names = &.{ "-s", "--seed" }, .meta = "N", .help = "sampling seed, default a fresh one each run" },

    .{ .opt = .prompt_ids, .group = .input, .names = &.{"--prompt-ids"}, .meta = "FILE", .help = "prompt as token ids, decimal numbers split by white space or commas, or a JSON array, no BOS added, no tokenizer, no chat template" },
    .{ .opt = .emit_ids, .group = .generation, .names = &.{"--emit-ids"}, .help = "print the generated ids as a JSON array on the last line of stdout, with the EOS id when it stopped there" },
    .{ .opt = .ids_out, .group = .generation, .names = &.{"--ids-out"}, .meta = "FILE", .help = "write the generated ids as a JSON array to a file instead of stdout" },
    .{ .opt = .logprobs, .group = .generation, .names = &.{"--logprobs"}, .help = "with --emit-ids, also give the log probability of each id, a line before the ids on stdout or a second line in the file" },
    .{ .opt = .requests, .group = .input, .names = &.{"--requests"}, .meta = "FILE", .help = "JSON lines of id, prompt_token_ids, max_tokens, seed and temperature, answered with one model load, - reads stdin. A row needs a seed, or --seed N gives it N plus its row index" },
    .{ .opt = .score_ids, .group = .input, .names = &.{"--score-ids"}, .meta = "FILE", .help = "like --requests, but a row also holds response_token_ids, and the answer is the log probability of each one given the ones before it, no sampling" },
    .{ .opt = .responses, .group = .generation, .names = &.{"--responses"}, .meta = "FILE", .help = "JSON lines of id, response_token_ids and logprobs for --requests, default stdout" },
    .{ .opt = .stream, .group = .generation, .names = &.{"--stream"}, .help = "write every token as it arrives, the default on a terminal" },
    .{ .opt = .no_stream, .group = .generation, .names = &.{"--no-stream"}, .help = "write output in large blocks, the default for a file or a pipe" },

    .{ .opt = .temp, .group = .sampling, .names = &.{"--temp"}, .meta = "X", .help = "sampling temperature, zero for greedy, default 0.6 for GLM and 1.0 for Nemo" },
    .{ .opt = .top_k, .group = .sampling, .names = &.{"--top-k"}, .meta = "N", .help = "keep at most this many tokens, default 40, zero for all, the default for Nemo" },
    .{ .opt = .top_p, .group = .sampling, .names = &.{"--top-p"}, .meta = "X", .help = "keep the smallest set of tokens holding this much mass, default 0.95 for GLM and 1.0 for Nemo" },
    .{ .opt = .min_p, .group = .sampling, .names = &.{"--min-p"}, .meta = "X", .help = "drop tokens below this share of the most likely one, default 0 for GLM and 0.005 for Nemo" },

    .{ .opt = .conversation, .group = .chat, .names = &.{ "-cnv", "--conversation" }, .help = "chat even when stdin is not a terminal" },
    .{ .opt = .no_conversation, .group = .chat, .names = &.{ "-no-cnv", "--no-conversation" }, .help = "never chat, answer the prompt once" },
    .{ .opt = .raw, .group = .chat, .names = &.{"--raw"}, .help = "encode the prompt with no prefix, matching llama-cli" },
    .{ .opt = .effort, .group = .chat, .names = &.{"--effort"}, .meta = "LEVEL", .help = "reasoning effort for chat: low, high or max, default max for GLM and high for Nemo, Qwen also takes none, which leaves the thinking out" },
    .{ .opt = .perf, .group = .chat, .names = &.{"--perf"}, .help = "print a speed line on stderr after each reply, the default" },
    .{ .opt = .no_perf, .group = .chat, .names = &.{"--no-perf"}, .help = "hide the speed line" },

    .{ .opt = .compute, .group = .compute, .names = &.{"--compute"}, .meta = "NAME", .help = "Anvil backend: auto, cpu, nvidia or tenstorrent, default auto, tenstorrent runs Mistral 5 Nano and Qwen on cards and needs bf16 matrices" },
    .{ .opt = .cards, .group = .compute, .names = &.{"--cards"}, .meta = "LIST", .help = "with --compute tenstorrent: the card numbers with commas between them, such as 0,1,2,3, default every card that opens" },
    .{ .opt = .card_clock, .group = .compute, .names = &.{"--card-clock"}, .meta = "MODE", .help = "with --compute tenstorrent: auto, full or low, the tile clock of the cards, auto is full while a request is read or answered and low after some seconds without work in a server, default auto" },
    .{ .opt = .card_hyper, .group = .compute, .names = &.{"--card-hyper"}, .meta = "MODE", .help = "Qwen only, with --compute tenstorrent: on or off, run the hyper connections on the cards while a prompt is read, needs 0.8 GiB more on every card, default on" },
    .{ .opt = .card_delta, .group = .compute, .names = &.{"--card-delta"}, .meta = "MODE", .help = "Qwen only, with four cards and --card-hyper on: on or off, run the delta nets on the cards too while a prompt is read, needs less card memory than their copies for the host, default as --card-hyper" },
    .{ .opt = .card_delta_write, .group = .compute, .names = &.{"--card-delta-write"}, .meta = "MODE", .help = "Qwen only, with --card-delta on: on or off, run the delta nets on the cards also while one chat writes an answer, default as --card-delta" },
    .{ .opt = .card_experts, .group = .compute, .names = &.{"--card-experts"}, .meta = "MODE", .help = "Qwen only, with --card-hyper on: on or off, the router and the experts take their inputs from the cards while a prompt is read, default as --card-delta" },
    .{ .opt = .kv_cache, .group = .compute, .names = &.{"--kv-cache"}, .meta = "LIST", .help = "Qwen and Llama: format of the attention cache per device, as device=format with commas between them, devices: cpu, formats: f32 or bf16, default cpu=f32" },
    .{ .opt = .slab, .group = .compute, .names = &.{"--slab"}, .meta = "N", .help = "Llama: 1 to 512 prompt tokens per pass, default 64. Qwen, and Mistral 5 Nano with --compute tenstorrent: prompt tokens that one pass reads, 32 to 256, default 256 with --compute tenstorrent and 32 without" },
    .{ .opt = .device, .group = .compute, .names = &.{ "-dev", "--device" }, .meta = "N", .help = "device ordinal for an explicit backend, default zero" },
    .{ .opt = .list_devices, .group = .compute, .names = &.{"--list-devices"}, .help = "print the available devices and exit" },
    .{ .opt = .perf_map, .group = .compute, .names = &.{"--perf-map"}, .help = "write /tmp/perf-<pid>.map so perf names the generated kernels" },
    .{ .opt = .overlay, .group = .compute, .names = &.{"--overlay"}, .meta = "DIR", .help = "load the tensors an overlay directory lists on top of the model, repeatable, later ones win" },
    .{ .opt = .resident, .group = .compute, .names = &.{"--resident"}, .help = "read the weights into our own memory rather than mapping them" },
    .{ .opt = .dense_quant, .group = .compute, .names = &.{"--dense-quant"}, .meta = "MODE", .help = "Nemo only: none, q8, q8+head, q4 or q4+head, load the dense bf16 matrices as 8 or 4 bit blocks to read fewer bytes per token, q4 saves space only with --nemo-resident and the head stays at 8 bits, default none" },
    .{ .opt = .expert_math, .group = .compute, .names = &.{"--expert-math"}, .meta = "MODE", .help = "Nemo only: exact or integer, how the host multiplies the routed experts, default exact" },
    .{ .opt = .no_resident, .group = .compute, .names = &.{"--no-resident"}, .help = "map the weights even when there is room to read them in" },
    .{ .opt = .nemo_resident, .group = .compute, .names = &.{"--nemo-resident"}, .help = "keep Nemo state and dense layers on NVIDIA with q8 or q4 weights and integer experts" },
    .{ .opt = .nemo_parts, .group = .compute, .names = &.{"--nemo-parts"}, .meta = "PARTS", .help = "with --nemo-resident: the cards that run the layers in turn, each as CARD:SUBLAYERS with commas between them, 72 sublayers in total" },
    .{ .opt = .no_nemo_block_prefill, .group = .compute, .names = &.{"--no-nemo-block-prefill"}, .help = "disable background registration and block prefill for resident Nemo" },
    .{ .opt = .expert_load, .group = .compute, .names = &.{"--expert-load"}, .meta = "MODE", .help = "Nemo only: demand, ram, vram or vram+ram, where the routed experts are, default demand" },
    .{ .opt = .expert_list, .group = .compute, .names = &.{"--expert-list"}, .meta = "FILES", .help = "Nemo only: JSON lists of the experts that the vram modes put on the card, commas between the files, the first one has priority" },

    .{ .opt = .help, .group = .info, .names = &.{ "-h", "--help" }, .help = "print the common options" },
    .{ .opt = .help_all, .group = .info, .names = &.{"--help-all"}, .help = "print every option, including developer and experimental ones" },
    .{ .opt = .version, .group = .info, .names = &.{"--version"}, .help = "print the version" },

    .{ .opt = .serve, .group = .server, .names = &.{}, .aliases = &.{"--serve"}, .meta = "ADDR", .optional_value = true, .help = "" },

    .{ .opt = .chat, .group = .prompt_format, .names = &.{"--chat"}, .help = "wrap the prompt in the model's user and assistant turns" },
    .{ .opt = .prefill, .group = .prompt_format, .names = &.{"--prefill"}, .meta = "TEXT", .help = "text the model has already said, to carry on from" },

    .{ .opt = .nvfp4, .group = .memory, .names = &.{"--nvfp4"}, .help = "experimental lossy Q8_0 projections on NVIDIA SM120" },
    .{ .opt = .gpu_expert_rows, .group = .memory, .names = &.{"--gpu-expert-rows"}, .meta = "N", .help = "offload Q6_K down rows per expert (power of two up to 2048)" },
    .{ .opt = .resident_active, .group = .memory, .names = &.{"--resident-active"}, .help = "pack experts and keep remaining decode matrices in RAM" },
    .{ .opt = .resident_down, .group = .memory, .names = &.{"--resident-down"}, .help = "copy routed down weights into NUMA-interleaved RAM" },
    .{ .opt = .pack_experts, .group = .memory, .names = &.{"--pack-experts"}, .help = "expand signed IQ3 into interleaved RAM for faster decode" },
    .{ .opt = .pack_local, .group = .memory, .names = &.{"--pack-local"}, .help = "pack experts across memory nodes in the CPU affinity mask" },
    .{ .opt = .bind_experts, .group = .memory, .names = &.{"--bind-experts"}, .help = "bind packed rows to equal NUMA groups, implies --cluster --pack-local" },
    .{ .opt = .prefault, .group = .memory, .names = &.{"--prefault"}, .help = "ask the kernel for the whole checkpoint before decoding" },
    .{ .opt = .no_interleave, .group = .memory, .names = &.{"--no-interleave"}, .help = "keep the weights on the node that first touched them" },
    .{ .opt = .no_host_batch, .group = .memory, .names = &.{"--no-host-batch"}, .help = "serve a batch on the CPU backend one activation at a time" },
    .{ .opt = .q6_integer, .group = .diagnostics, .names = &.{"--q6-integer"}, .help = "dot Q6_K rows with the integer kernel instead of the f32 kernels" },
    .{ .opt = .cluster, .group = .memory, .names = &.{"--cluster"}, .help = "distribute workers across NUMA nodes, one per physical core" },
    .{ .opt = .scope, .group = .memory, .names = &.{"--scope"}, .help = "run in a separate systemd user scope, inheriting nice and affinity" },
    .{ .opt = .kernel_cache, .group = .memory, .names = &.{"--kernel-cache"}, .meta = "DIR", .help = "reuse Anvil code in a private Linux directory" },

    .{ .opt = .warmup, .group = .warmup, .names = &.{"--warmup"}, .help = "prime kernels before generation, the default when serving" },
    .{ .opt = .no_warmup, .group = .warmup, .names = &.{"--no-warmup"}, .help = "skip startup inference" },

    .{ .opt = .layers, .group = .diagnostics, .names = &.{"--layers"}, .meta = "N", .help = "run only the first n layers, for bisecting by depth" },
    .{ .opt = .shared_only, .group = .diagnostics, .names = &.{"--shared-only"}, .help = "zero the routed experts, leaving only the shared one" },
    .{ .opt = .score, .group = .diagnostics, .names = &.{"--score"}, .help = "report the log probability of the prompt's own tokens" },
    .{ .opt = .trace, .group = .diagnostics, .names = &.{"--trace"}, .help = "run one token and dump per layer scales, then stop" },
    .{ .opt = .sums, .group = .diagnostics, .names = &.{"--sums"}, .help = "sum each layer over the prompt, to diff against another engine" },
    .{ .opt = .layer_times, .group = .diagnostics, .names = &.{"--layer-times"}, .help = "report per-layer timings for paired NVIDIA verification" },
    .{ .opt = .profile, .group = .diagnostics, .names = &.{"--profile"}, .help = "report where the time goes, by phase" },
    .{ .opt = .region_ab, .group = .diagnostics, .names = &.{"--region-ab"}, .help = "alternate control, fused, control and static verification in repeated runs" },
    .{ .opt = .repeat, .group = .diagnostics, .names = &.{"--repeat"}, .meta = "N", .help = "repeat generation with the same seed and loaded weights" },
    .{ .opt = .bench, .group = .diagnostics, .names = &.{"--bench"}, .help = "stream every tensor once and report the rate" },
    .{ .opt = .kernels, .group = .diagnostics, .names = &.{"--kernels"}, .help = "time gemv on one thread, per quant type in this checkpoint" },

    .{ .opt = .draft, .group = .speculation, .names = &.{"--draft"}, .help = "report how often the drafting head agrees with the stack" },
    .{ .opt = .lookup, .group = .speculation, .names = &.{"--lookup"}, .meta = "N", .help = "report what a prompt lookup draft of n tokens would win" },
    .{ .opt = .speculate, .group = .speculation, .names = &.{"--speculate"}, .help = "decode with the drafting head" },
    .{ .opt = .mtp, .group = .speculation, .names = &.{"--mtp"}, .help = "Nemo and Qwen: decode with the multi token prediction head, at any temperature. Nemo runs on the CPU or with --compute tenstorrent (one chat), Qwen on both with any --slots" },
    .{ .opt = .mtp_depth, .group = .speculation, .names = &.{"--mtp-depth"}, .meta = "N", .help = "most drafts per pass with --mtp, 1 to 4, default 1. An answer takes fewer when its drafts are often wrong" },
    .{ .opt = .adaptive_moe, .group = .speculation, .names = &.{"--adaptive-moe"}, .help = "tune GPU shared expert overlap by routed expert count" },
    .{ .opt = .adaptive_draft, .group = .speculation, .names = &.{"--adaptive-draft"}, .help = "select single or paired verification from measured costs" },
    .{ .opt = .draft_margin, .group = .speculation, .names = &.{"--draft-margin"}, .meta = "N", .help = "speculate only when the top two draft logits differ by at least N" },

    .{ .opt = .slots, .group = .server_tuning, .names = &.{"--slots"}, .meta = "N", .help = "conversations to keep warm when serving, default 3" },
    .{ .opt = .workers, .group = .server_tuning, .names = &.{"--workers"}, .meta = "N", .help = "connections served at once, default 8, and never fewer than --slots" },
    .{ .opt = .stop_timeout, .group = .server_tuning, .names = &.{"--stop-timeout"}, .meta = "SECONDS", .help = "how long running replies may go on after SIGINT or SIGTERM, default 10" },
};

fn find(name: []const u8) ?Spec {
    for (specs) |spec| {
        for (spec.names) |n| if (std.mem.eql(u8, n, name)) return spec;
        for (spec.aliases) |n| if (std.mem.eql(u8, n, name)) return spec;
    }
    return null;
}

const Cursor = struct {
    argv: []const []const u8,
    at: usize = 0,

    fn next(self: *Cursor) ?[]const u8 {
        if (self.at >= self.argv.len) return null;
        defer self.at += 1;
        return self.argv[self.at];
    }

    fn peek(self: *const Cursor) ?[]const u8 {
        if (self.at >= self.argv.len) return null;
        return self.argv[self.at];
    }
};

/// Parses everything after the program name.
///
/// A value is whatever follows its option, even when it starts with a dash, so a prompt may
/// be "--scope" or "-n". Options with a value also take `--name=value`.
pub fn parse(argv: []const []const u8, diag: *Diagnostic) Error!Args {
    var out: Args = .{};
    var cursor: Cursor = .{ .argv = argv };
    // The first argument that a config file decides instead.
    var covered: ?[]const u8 = null;

    if (argv.len > 0 and std.mem.eql(u8, argv[0], "serve")) {
        _ = cursor.next();
        out.serve = default_address;
        if (cursor.peek()) |address| {
            if (!std.mem.startsWith(u8, address, "-")) {
                out.serve = address;
                covered = address;
                _ = cursor.next();
            }
        }
    }

    while (cursor.next()) |arg| {
        var name = arg;
        var inline_value: ?[]const u8 = null;
        if (std.mem.startsWith(u8, arg, "--")) {
            if (std.mem.indexOfScalar(u8, arg, '=')) |eq| {
                name = arg[0..eq];
                inline_value = arg[eq + 1 ..];
            }
        }
        const spec = find(name) orelse {
            diag.* = .{ .option = arg };
            return error.UnknownOption;
        };
        diag.* = .{ .option = name };

        var value: ?[]const u8 = null;
        if (spec.meta != null) {
            if (inline_value) |v| {
                value = v;
            } else if (spec.optional_value) {
                if (cursor.peek()) |v| {
                    if (!std.mem.startsWith(u8, v, "-")) value = cursor.next();
                }
            } else {
                value = cursor.next() orelse return error.MissingValue;
            }
        } else if (inline_value != null) {
            return error.UnexpectedValue;
        }

        try apply(&out, spec.opt, arg, value, diag);
        if (covered == null and !besideConfig(spec.opt)) covered = name;
        switch (out.action) {
            .run => {},
            else => return out,
        }
    }
    if (out.config != null) {
        if (covered) |given| {
            diag.option = given;
            diag.reason = "cannot be combined with --config, set it in the file";
            return error.ConfigCovers;
        }
        return out;
    }
    try check(out, diag);
    return out;
}

/// Whether an option still means something next to a config file, for all of its models.
fn besideConfig(opt: Opt) bool {
    return switch (opt) {
        .config, .max_thinking_tokens, .temp, .top_k, .top_p, .min_p, .seed, .warmup, .no_warmup, .no_host_batch, .q6_integer, .scope => true,
        else => false,
    };
}

const kv_devices = "cpu";

fn parseKvCache(out: *Args, value: []const u8, diag: *Diagnostic) Error!void {
    var items = std.mem.splitScalar(u8, value, ',');
    while (items.next()) |item| {
        const eq = std.mem.indexOfScalar(u8, item, '=') orelse return invalid(diag, item, "expected device=format, devices: " ++ kv_devices ++ ", formats: f32, bf16");
        const format = std.meta.stringToEnum(KvFormat, item[eq + 1 ..]) orelse return invalid(diag, item[eq + 1 ..], "formats are f32 and bf16");
        if (!std.mem.eql(u8, item[0..eq], "cpu")) return invalid(diag, item[0..eq], "devices are " ++ kv_devices);
        out.kv_cache_cpu = format;
    }
}

fn invalid(diag: *Diagnostic, value: []const u8, reason: []const u8) Error {
    diag.value = value;
    diag.reason = reason;
    return error.InvalidValue;
}

fn number(comptime T: type, value: []const u8, diag: *Diagnostic) Error!T {
    const parsed = switch (@typeInfo(T)) {
        .float => std.fmt.parseFloat(T, value),
        else => std.fmt.parseInt(T, value, 10),
    };
    return parsed catch invalid(diag, value, "");
}

fn onOff(value: []const u8, diag: *Diagnostic) Error!bool {
    if (std.mem.eql(u8, value, "on")) return true;
    return if (std.mem.eql(u8, value, "off")) false else invalid(diag, value, "expected on or off");
}

fn apply(out: *Args, opt: Opt, arg: []const u8, value: ?[]const u8, diag: *Diagnostic) Error!void {
    switch (opt) {
        .help => out.action = .help,
        .help_all => out.action = .help_all,
        .version => out.action = .version,
        .list_devices => out.action = .list_devices,
        .model => out.model = value.?,
        .config => out.config = value.?,
        .prompt => out.prompt = value.?,
        .file => out.prompt_file = value.?,
        .system => out.system = value.?,
        .tokens => out.tokens = try number(u32, value.?, diag),
        .max_thinking_tokens => out.max_thinking_tokens = try number(u32, value.?, diag),
        .seq => out.seq = try number(u32, value.?, diag),
        .chunk => out.chunk = try number(u32, value.?, diag),
        .threads => out.threads = try number(usize, value.?, diag),
        .seed => out.seed = try number(u64, value.?, diag),
        .temp => out.temp = try number(f32, value.?, diag),
        .top_k => out.top_k = try number(usize, value.?, diag),
        .top_p => out.top_p = try number(f32, value.?, diag),
        .min_p => out.min_p = try number(f32, value.?, diag),
        .conversation => out.conversation = true,
        .no_conversation => out.conversation = false,
        .raw => out.raw = true,
        .effort => if (std.mem.eql(u8, value.?, "none")) {
            out.thinking_off = true;
        } else {
            out.effort = std.meta.stringToEnum(Effort, value.?) orelse
                return invalid(diag, value.?, "expected none, low, high or max");
        },
        .perf => out.perf = true,
        .no_perf => out.perf = false,
        .stream => out.stream = true,
        .no_stream => out.stream = false,
        .compute => out.compute = value.?,
        .cards => out.cards = value.?,
        .card_clock => out.card_clock = std.meta.stringToEnum(CardClock, value.?) orelse return invalid(diag, value.?, "expected auto, full or low"),
        .card_hyper => out.card_hyper = try onOff(value.?, diag),
        .card_delta => out.card_delta = try onOff(value.?, diag),
        .card_delta_write => out.card_delta_write = try onOff(value.?, diag),
        .card_experts => out.card_experts = try onOff(value.?, diag),
        .kv_cache => try parseKvCache(out, value.?, diag),
        .slab => out.slab = try number(u32, value.?, diag),
        .device => out.device = try number(u32, value.?, diag),
        .resident => out.resident = true,
        .no_resident => out.resident = false,
        .nemo_resident => out.nemo_resident = true,
        .no_nemo_block_prefill => out.nemo_block_prefill = false,
        .nemo_parts => out.nemo_parts = value.?,
        .dense_quant => out.dense_quant = DenseQuant.parse(value.?) orelse return invalid(diag, value.?, "expected none, q8, q8+head, q4 or q4+head"),
        .expert_math => out.expert_math = if (std.mem.eql(u8, value.?, "exact")) .exact else if (std.mem.eql(u8, value.?, "integer")) .integer else return invalid(diag, value.?, "expected exact or integer"),
        .expert_load => out.expert_load = if (std.mem.eql(u8, value.?, "vram+ram")) .vram_ram else if (std.mem.eql(u8, value.?, "vram_ram")) return invalid(diag, value.?, "expected demand, ram, vram or vram+ram") else std.meta.stringToEnum(ExpertLoad, value.?) orelse return invalid(diag, value.?, "expected demand, ram, vram or vram+ram"),
        .expert_list => out.expert_list = value.?,
        .perf_map => out.perf_map = true,
        .serve => out.serve = value orelse default_address,
        .chat => out.chat = true,
        .prefill => out.prefill = value.?,
        .nvfp4 => out.nvfp4 = true,
        .gpu_expert_rows => {
            out.expert_rows = try number(usize, value.?, diag);
            if (!std.math.isPowerOfTwo(out.expert_rows) or out.expert_rows > 2048)
                return invalid(diag, value.?, "expected a power of two up to 2048");
        },
        .resident_active => {
            out.resident_active = true;
            out.pack_experts = true;
            out.resident_down = true;
        },
        .resident_down => out.resident_down = true,
        .pack_experts => out.pack_experts = true,
        .pack_local => {
            out.pack_local = true;
            out.pack_experts = true;
        },
        .bind_experts => {
            out.bind_experts = true;
            out.cluster = true;
            out.pack_local = true;
            out.pack_experts = true;
        },
        .prefault => out.prefault = true,
        .no_interleave => out.no_interleave = true,
        .no_host_batch => out.no_host_batch = true,
        .q6_integer => out.q6_integer = true,
        .cluster => out.cluster = true,
        .scope => {
            if (out.scope_arg != null) {
                diag.reason = "--scope given twice";
                return error.Conflict;
            }
            out.scope_arg = arg.ptr;
        },
        .kernel_cache => out.kernel_cache = value.?,
        .warmup => out.warmup = true,
        .no_warmup => out.warmup = false,
        .layers => out.layers = try number(u32, value.?, diag),
        .shared_only => out.shared_only = true,
        .score => out.score = true,
        .trace => out.trace = true,
        .sums => out.sums = true,
        .layer_times => {
            out.profile = true;
            out.layer_times = true;
            out.speculate = true;
        },
        .profile => out.profile = true,
        .region_ab => {
            out.region_ab = true;
            out.layer_times = true;
            out.profile = true;
            out.speculate = true;
        },
        .repeat => {
            out.repeat = try number(u32, value.?, diag);
            if (out.repeat == 0) return invalid(diag, value.?, "expected at least 1");
        },
        .bench => out.bench = true,
        .kernels => out.kernels = true,
        .draft => out.draft = true,
        .lookup => out.lookup = try number(u32, value.?, diag),
        .speculate => out.speculate = true,
        .mtp => out.mtp = true,
        .mtp_depth => {
            out.mtp_depth = try number(u32, value.?, diag);
            if (out.mtp_depth == 0 or out.mtp_depth > 4) return invalid(diag, value.?, "expected 1 to 4");
            out.mtp = true;
        },
        .adaptive_moe => {
            out.adaptive_moe = true;
            out.pack_experts = true;
        },
        .adaptive_draft => {
            out.adaptive_draft = true;
            out.speculate = true;
        },
        .draft_margin => {
            out.draft_margin = try number(f32, value.?, diag);
            if (!std.math.isFinite(out.draft_margin) or out.draft_margin < 0)
                return invalid(diag, value.?, "expected a finite number, zero or more");
            out.speculate = true;
        },
        .slots => out.slots = try number(u32, value.?, diag),
        .workers => out.workers = try number(u32, value.?, diag),
        .stop_timeout => out.stop_timeout_s = try number(u32, value.?, diag),
        .overlay => {
            if (out.overlay_count == max_overlays) return invalid(diag, value.?, "too many overlays");
            out.overlays[out.overlay_count] = value.?;
            out.overlay_count += 1;
        },
        .prompt_ids => out.prompt_ids = value.?,
        .emit_ids => out.emit_ids = true,
        .ids_out => out.ids_out = value.?,
        .logprobs => out.logprobs = true,
        .requests => out.requests = value.?,
        .score_ids => {
            out.requests = value.?;
            out.score_ids = true;
        },
        .responses => out.responses = value.?,
    }
}

/// Rules that involve more than one option.
fn check(args: Args, diag: *Diagnostic) Error!void {
    if (args.model == null) return error.MissingModel;
    if (args.conversation == true and args.raw) {
        diag.reason = "--raw cannot be combined with -cnv, a chat needs the model's turns";
        return error.Conflict;
    }
    if (args.system != null and args.raw) {
        diag.reason = "--system-prompt cannot be combined with --raw";
        return error.Conflict;
    }
    if (args.conversation == true and args.serve != null) {
        diag.reason = "-cnv cannot be combined with serve";
        return error.Conflict;
    }
    const ids_mode = args.prompt_ids != null or args.requests != null;
    if (args.prompt_ids != null and args.requests != null) {
        diag.reason = "--prompt-ids cannot be combined with --requests";
        return error.Conflict;
    }
    if (ids_mode and (args.chat or args.raw or args.conversation == true or args.serve != null)) {
        diag.reason = "--prompt-ids and --requests take ids as given, so --chat, --raw, -cnv and serve cannot be combined with them";
        return error.Conflict;
    }
    if (ids_mode and (args.prompt != null or args.prompt_file != null)) {
        diag.reason = "--prompt-ids and --requests cannot be combined with -p or -f";
        return error.Conflict;
    }
    if (args.requests != null and (args.emit_ids or args.ids_out != null)) {
        diag.reason = "--requests answers through --responses, not --emit-ids";
        return error.Conflict;
    }
    if (args.responses != null and args.requests == null) {
        diag.reason = "--responses needs --requests";
        return error.Conflict;
    }
    if (args.logprobs and !args.emit_ids and args.ids_out == null and args.requests == null) {
        diag.reason = "--logprobs needs --emit-ids or --ids-out";
        return error.Conflict;
    }
}

/// What to do with a parsed command line, given whether stdin is a terminal.
///
/// A prompt makes a one shot unless -cnv asks for a chat, in which case the prompt is the
/// first message. With no prompt a terminal gets a chat and anything else is an error.
pub fn mode(args: Args, stdin_is_tty: bool) Error!Mode {
    if (args.serve != null) return .serve;
    if (args.bench or args.kernels) return .oneshot;
    const has_prompt = args.prompt != null or args.prompt_file != null or args.prompt_ids != null or args.requests != null;
    if (args.conversation == true) return .chat;
    if (has_prompt) return .oneshot;
    if (args.conversation == null and stdin_is_tty) return .chat;
    return error.MissingPrompt;
}

pub const usage_line = "usage: augur [command] [options]\n";

/// Writes the help. The common text lists the options most runs need, and the full text
/// adds the developer and experimental ones.
pub fn writeHelp(w: *std.Io.Writer, full: bool) std.Io.Writer.Error!void {
    try w.writeAll(usage_line);
    try w.writeAll(
        \\
        \\Commands:
        \\  serve [ADDR]    answer OpenAI and Anthropic requests, default 127.0.0.1:8080
        \\
        \\With a model and no command, -p or -f answers once and a terminal starts a chat.
        \\
    );
    for (std.enums.values(Group)) |group| {
        if (full or group.common()) try writeGroup(w, group);
    }
}

fn writeGroup(w: *std.Io.Writer, group: Group) std.Io.Writer.Error!void {
    var heading_done = false;
    for (specs) |spec| {
        if (spec.group != group or spec.names.len == 0) continue;
        if (!heading_done) {
            try w.print("\n{s}:\n", .{group.heading()});
            heading_done = true;
        }
        var width: usize = 2;
        try w.writeAll("  ");
        for (spec.names, 0..) |name, i| {
            if (i > 0) {
                try w.writeAll(", ");
                width += 2;
            }
            try w.writeAll(name);
            width += name.len;
        }
        if (spec.meta) |meta| {
            try w.print(" {s}", .{meta});
            width += 1 + meta.len;
        }
        const column = 30;
        if (width >= column) {
            try w.writeAll("\n");
            width = 0;
        }
        for (width..column) |_| try w.writeByte(' ');
        try w.print("{s}\n", .{spec.help});
    }
}

// Tests

fn parseOk(argv: []const []const u8) !Args {
    var diag: Diagnostic = .{};
    return parse(argv, &diag);
}

fn expectError(expected: Error, argv: []const []const u8) !Diagnostic {
    var diag: Diagnostic = .{};
    try std.testing.expectError(expected, parse(argv, &diag));
    return diag;
}

const testing = std.testing;

test "short flags and long names parse to the same values" {
    const pairs = [_][2][]const []const u8{
        .{ &.{ "-m", "a.gguf" }, &.{ "--model", "a.gguf" } },
        .{ &.{ "-p", "hi", "-m", "x" }, &.{ "--prompt", "hi", "-m", "x" } },
        .{ &.{ "-f", "p.txt", "-m", "x" }, &.{ "--file", "p.txt", "-m", "x" } },
        .{ &.{ "-n", "8", "-m", "x" }, &.{ "--n-predict", "8", "-m", "x" } },
        .{ &.{ "-c", "512", "-m", "x" }, &.{ "--ctx-size", "512", "-m", "x" } },
        .{ &.{ "-t", "4", "-m", "x" }, &.{ "--threads", "4", "-m", "x" } },
        .{ &.{ "-s", "7", "-m", "x" }, &.{ "--seed", "7", "-m", "x" } },
        .{ &.{ "-sys", "be brief", "-m", "x" }, &.{ "--system-prompt", "be brief", "-m", "x" } },
        .{ &.{ "-b", "32", "-m", "x" }, &.{ "--batch-size", "32", "-m", "x" } },
        .{ &.{ "-dev", "1", "-m", "x" }, &.{ "--device", "1", "-m", "x" } },
        .{ &.{ "-cnv", "-m", "x" }, &.{ "--conversation", "-m", "x" } },
        .{ &.{ "-no-cnv", "-m", "x" }, &.{ "--no-conversation", "-m", "x" } },
    };
    for (pairs) |pair| {
        const a = try parseOk(pair[0]);
        const b = try parseOk(pair[1]);
        try testing.expectEqualDeep(a, b);
    }
    const a = try parseOk(&.{ "-n", "8", "-c", "512", "-b", "32", "-t", "4", "-s", "7", "-sys", "s", "-dev", "2", "-m", "m" });
    try testing.expectEqual(@as(?u32, 8), a.tokens);
    try testing.expectEqual(@as(?u32, 512), a.seq);
    try testing.expectEqual(@as(u32, 32), a.chunk);
    try testing.expectEqual(@as(?usize, 4), a.threads);
    try testing.expectEqual(@as(?u64, 7), a.seed);
    try testing.expectEqualStrings("s", a.system.?);
    try testing.expectEqual(@as(u32, 2), a.device);
}

test "old long names stay accepted" {
    const a = try parseOk(&.{ "--model", "m", "--prompt-file", "f", "--tokens", "5", "--seq", "99", "--chunk", "16", "--serve", "0.0.0.0:9" });
    try testing.expectEqualStrings("f", a.prompt_file.?);
    try testing.expectEqual(@as(?u32, 5), a.tokens);
    try testing.expectEqual(@as(?u32, 99), a.seq);
    try testing.expectEqual(@as(u32, 16), a.chunk);
    try testing.expectEqualStrings("0.0.0.0:9", a.serve.?);
}

test "name=value form" {
    const a = try parseOk(&.{ "--model=m.gguf", "--n-predict=12", "--temp=0.25", "--prompt=a=b" });
    try testing.expectEqualStrings("m.gguf", a.model.?);
    try testing.expectEqual(@as(?u32, 12), a.tokens);
    try testing.expectEqual(@as(?f32, 0.25), a.temp);
    try testing.expectEqualStrings("a=b", a.prompt.?);
    const diag = try expectError(error.UnexpectedValue, &.{ "-m", "x", "--raw=1" });
    try testing.expectEqualStrings("--raw", diag.option);
}

test "a value may look like an option" {
    const a = try parseOk(&.{ "-m", "x", "-p", "--scope", "-s", "3" });
    try testing.expectEqualStrings("--scope", a.prompt.?);
    try testing.expect(a.scope_arg == null);
    const b = try parseOk(&.{ "-m", "x", "--prompt", "-n", "-n", "4" });
    try testing.expectEqualStrings("-n", b.prompt.?);
    try testing.expectEqual(@as(?u32, 4), b.tokens);
}

test "scope is the argument itself, once" {
    const argv = [_][]const u8{ "-m", "x", "--scope" };
    const a = try parseOk(&argv);
    try testing.expect(a.scope_arg.? == argv[2].ptr);
    _ = try expectError(error.Conflict, &.{ "-m", "x", "--scope", "--scope" });
}

test "unknown options and missing values name the option" {
    var diag = try expectError(error.UnknownOption, &.{ "-m", "x", "--bogus" });
    try testing.expectEqualStrings("--bogus", diag.option);
    diag = try expectError(error.UnknownOption, &.{ "-m", "x", "--bogus=3" });
    try testing.expectEqualStrings("--bogus=3", diag.option);
    diag = try expectError(error.MissingValue, &.{ "-m", "x", "-n" });
    try testing.expectEqualStrings("-n", diag.option);
    diag = try expectError(error.InvalidValue, &.{ "-m", "x", "--n-predict", "abc" });
    try testing.expectEqualStrings("--n-predict", diag.option);
    try testing.expectEqualStrings("abc", diag.value);

    var buffer: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try Diagnostic.write(.{ .option = "--bogus" }, error.UnknownOption, &w);
    try testing.expect(std.mem.startsWith(u8, w.buffered(), "error: unknown option '--bogus'\n"));
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "--help") != null);
}

test "serve with and without an address" {
    const bare = try parseOk(&.{ "serve", "-m", "x" });
    try testing.expectEqualStrings(default_address, bare.serve.?);
    const named = try parseOk(&.{ "serve", "0.0.0.0:9000", "-m", "x" });
    try testing.expectEqualStrings("0.0.0.0:9000", named.serve.?);
    try testing.expectEqual(Mode.serve, try mode(named, true));
    const legacy = try parseOk(&.{ "-m", "x", "--serve" });
    try testing.expectEqualStrings(default_address, legacy.serve.?);
    const legacy_named = try parseOk(&.{ "--serve=1.2.3.4:5", "-m", "x" });
    try testing.expectEqualStrings("1.2.3.4:5", legacy_named.serve.?);
}

test "serve with no model is an error" {
    _ = try expectError(error.MissingModel, &.{"serve"});
    _ = try expectError(error.MissingModel, &.{ "serve", "127.0.0.1:1" });
    _ = try expectError(error.MissingModel, &.{ "-p", "hi" });
}

test "mode rules for conversation and prompts" {
    const bare = try parseOk(&.{ "-m", "x" });
    try testing.expectEqual(Mode.chat, try mode(bare, true));
    try testing.expectError(error.MissingPrompt, mode(bare, false));

    const forced = try parseOk(&.{ "-m", "x", "-cnv" });
    try testing.expectEqual(Mode.chat, try mode(forced, false));

    const once = try parseOk(&.{ "-m", "x", "-p", "hi" });
    try testing.expectEqual(Mode.oneshot, try mode(once, true));

    const first = try parseOk(&.{ "-m", "x", "-p", "hi", "-cnv" });
    try testing.expectEqual(Mode.chat, try mode(first, false));

    const off = try parseOk(&.{ "-m", "x", "-no-cnv" });
    try testing.expectError(error.MissingPrompt, mode(off, true));
    const off_prompt = try parseOk(&.{ "-m", "x", "-no-cnv", "-p", "hi", "-cnv", "-no-cnv" });
    try testing.expectEqual(Mode.oneshot, try mode(off_prompt, true));

    const file = try parseOk(&.{ "-m", "x", "-f", "p.txt" });
    try testing.expectEqual(Mode.oneshot, try mode(file, true));

    _ = try expectError(error.Conflict, &.{ "-m", "x", "-cnv", "--raw" });
    _ = try expectError(error.Conflict, &.{ "-m", "x", "-sys", "s", "--raw" });
}

test "common help hides developer options and full help lists them" {
    var buffer: [32768]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try writeHelp(&w, false);
    const common = w.buffered();
    try testing.expect(std.mem.indexOf(u8, common, "usage: augur [command] [options]") != null);
    try testing.expect(std.mem.indexOf(u8, common, "serve [ADDR]") != null);
    try testing.expect(std.mem.indexOf(u8, common, "--n-predict") != null);
    try testing.expect(std.mem.indexOf(u8, common, "--list-devices") != null);
    try testing.expect(std.mem.indexOf(u8, common, "--region-ab") == null);
    try testing.expect(std.mem.indexOf(u8, common, "--prompt-file") == null);
    try testing.expect(std.mem.indexOf(u8, common, "--serve") == null);
    try testing.expect(std.mem.indexOf(u8, common, "--q6-integer") == null);

    var wide: std.Io.Writer = .fixed(&buffer);
    try writeHelp(&wide, true);
    const all = wide.buffered();
    try testing.expect(std.mem.indexOf(u8, all, "--region-ab") != null);
    try testing.expect(std.mem.indexOf(u8, all, "--bind-experts") != null);
    try testing.expect(std.mem.indexOf(u8, all, "--q6-integer") != null);
    try testing.expect(std.mem.indexOf(u8, all, "--n-predict") != null);
    try testing.expect(std.mem.indexOf(u8, all, "--prompt-file") == null);
}

test "the q6 integer switch is off unless asked for" {
    var diag: Diagnostic = .{};
    try testing.expect(!(try parse(&.{ "-m", "x" }, &diag)).q6_integer);
    try testing.expect((try parse(&.{ "-m", "x", "--q6-integer" }, &diag)).q6_integer);
}

test "stream flags set the output mode" {
    var diag: Diagnostic = .{};
    try testing.expectEqual(@as(?bool, null), (try parse(&.{ "-m", "x" }, &diag)).stream);
    try testing.expectEqual(@as(?bool, true), (try parse(&.{ "-m", "x", "--stream" }, &diag)).stream);
    try testing.expectEqual(@as(?bool, false), (try parse(&.{ "-m", "x", "--no-stream" }, &diag)).stream);
}

test "every option is reachable by its documented names" {
    for (specs) |spec| {
        for (spec.names) |name| try testing.expect(find(name) != null);
    }
}

test "help and version stop parsing" {
    var diag: Diagnostic = .{};
    try testing.expectEqual(Action.help, (try parse(&.{"-h"}, &diag)).action);
    try testing.expectEqual(Action.help_all, (try parse(&.{ "--help-all", "--bogus" }, &diag)).action);
    try testing.expectEqual(Action.version, (try parse(&.{"--version"}, &diag)).action);
    try testing.expectEqual(Action.list_devices, (try parse(&.{"--list-devices"}, &diag)).action);
}

test "perf is on unless hidden" {
    try testing.expect((try parseOk(&.{ "-m", "x" })).perf);
    try testing.expect(!(try parseOk(&.{ "-m", "x", "--no-perf" })).perf);
}

test "a nemo run takes a directory, a prompt file, a budget and residency" {
    const a = try parseOk(&.{ "-m", "/models/nemo", "-f", "vm.txt", "-n", "64", "--resident", "--chat" });
    try testing.expectEqualStrings("/models/nemo", a.model.?);
    try testing.expectEqualStrings("vm.txt", a.prompt_file.?);
    try testing.expectEqual(@as(?u32, 64), a.tokens);
    try testing.expectEqual(@as(?bool, true), a.resident);
    try testing.expect(a.chat);
    try testing.expectEqual(Mode.oneshot, try mode(a, false));
}

test "dense quant takes its five modes and defaults to none" {
    try testing.expectEqual(DenseQuant.none, (try parseOk(&.{ "-m", "x", "-p", "hi" })).dense_quant);
    try testing.expectEqual(DenseQuant.none, (try parseOk(&.{ "-m", "x", "--dense-quant", "none" })).dense_quant);
    try testing.expectEqual(DenseQuant.q8, (try parseOk(&.{ "-m", "x", "--dense-quant", "q8" })).dense_quant);
    try testing.expectEqual(DenseQuant.q8_head, (try parseOk(&.{ "-m", "x", "--dense-quant=q8+head" })).dense_quant);
    try testing.expectEqual(DenseQuant.q4, (try parseOk(&.{ "-m", "x", "--dense-quant", "q4" })).dense_quant);
    try testing.expectEqual(DenseQuant.q4_head, (try parseOk(&.{ "-m", "x", "--dense-quant", "q4+head" })).dense_quant);
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--dense-quant", "q4_head" });
    try testing.expectEqual(ExpertMath.exact, (try parseOk(&.{ "-m", "x" })).expert_math);
    try testing.expectEqual(ExpertMath.integer, (try parseOk(&.{ "-m", "x", "--expert-math", "integer" })).expert_math);
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--dense-quant", "fp4" });
    _ = try expectError(error.MissingValue, &.{ "-m", "x", "--dense-quant" });
}

test "overlay is repeatable and keeps its order" {
    const a = try parseOk(&.{ "-m", "x", "-p", "hi", "--overlay", "one", "--overlay=two" });
    try testing.expectEqual(@as(usize, 2), a.overlay_count);
    try testing.expectEqualStrings("one", a.overlays[0]);
    try testing.expectEqualStrings("two", a.overlays[1]);
}

test "id mode takes ids as given and rejects the chat template" {
    const a = try parseOk(&.{ "-m", "x", "--prompt-ids", "p.txt", "--emit-ids", "--logprobs", "--temp", "0" });
    try testing.expectEqualStrings("p.txt", a.prompt_ids.?);
    try testing.expectEqual(Mode.oneshot, try mode(a, false));
    try testing.expect(a.emit_ids and a.logprobs);

    _ = try expectError(error.Conflict, &.{ "-m", "x", "--prompt-ids", "p.txt", "--chat" });
    _ = try expectError(error.Conflict, &.{ "-m", "x", "--prompt-ids", "p.txt", "-p", "hi" });
    _ = try expectError(error.Conflict, &.{ "-m", "x", "--requests", "r.jsonl", "--prompt-ids", "p.txt" });
    _ = try expectError(error.Conflict, &.{ "-m", "x", "--responses", "o.jsonl", "-p", "hi" });
    _ = try expectError(error.Conflict, &.{ "-m", "x", "-p", "hi", "--logprobs" });

    const batch = try parseOk(&.{ "-m", "x", "--requests", "r.jsonl", "--responses", "o.jsonl" });
    try testing.expectEqual(Mode.oneshot, try mode(batch, false));

    const scored = try parseOk(&.{ "-m", "x", "--score-ids", "s.jsonl", "--responses", "o.jsonl" });
    try testing.expect(scored.score_ids);
    try testing.expectEqualStrings("s.jsonl", scored.requests.?);
    try testing.expectEqual(Mode.oneshot, try mode(scored, false));
    try testing.expect(!batch.score_ids);
    _ = try expectError(error.Conflict, &.{ "-m", "x", "--score-ids", "s.jsonl", "--chat" });
}

test "Nemo resident execution is independent of host placement" {
    const base = try parseOk(&.{ "-m", "x", "-p", "hi", "--resident" });
    try testing.expect(!base.nemo_resident);
    const opt = try parseOk(&.{ "-m", "x", "-p", "hi", "--nemo-resident" });
    try testing.expect(opt.nemo_resident);
    try testing.expect(opt.resident == null);
    try testing.expect(opt.nemo_block_prefill);
    const disabled = try parseOk(&.{ "-m", "x", "--nemo-resident", "--no-nemo-block-prefill" });
    try testing.expect(!disabled.nemo_block_prefill);
    try testing.expect(disabled.nemo_parts == null);
    try testing.expectEqualStrings("0:36,1:36", (try parseOk(&.{ "-m", "x", "--nemo-resident", "--nemo-parts", "0:36,1:36" })).nemo_parts.?);
}

test "cards come with the Tenstorrent backend" {
    const base = try parseOk(&.{ "-m", "x", "-p", "hi" });
    try testing.expect(base.cards == null);
    const opt = try parseOk(&.{ "-m", "x", "--compute", "tenstorrent", "--cards", "0,1,2,3" });
    try testing.expectEqualStrings("tenstorrent", opt.compute);
    try testing.expectEqualStrings("0,1,2,3", opt.cards.?);
    _ = try expectError(error.MissingValue, &.{ "-m", "x", "--cards" });
}

test "expert load takes four modes and a list of files" {
    const base = try parseOk(&.{ "-m", "x", "-p", "hi" });
    try testing.expectEqual(ExpertLoad.demand, base.expert_load);
    try testing.expect(base.expert_list == null);
    for ([_][]const u8{ "demand", "ram", "vram", "vram+ram" }, std.enums.values(ExpertLoad)) |text, load| {
        try testing.expectEqual(load, (try parseOk(&.{ "-m", "x", "--expert-load", text })).expert_load);
    }
    try testing.expectEqualStrings("a.json,b.json", (try parseOk(&.{ "-m", "x", "--expert-list", "a.json,b.json" })).expert_list.?);
    for ([_][]const u8{ "gpu", "vram_ram" }) |text| _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--expert-load", text });
}

test "a config file replaces every option about one model" {
    var diag: Diagnostic = .{};
    const args = try parse(&.{ "serve", "--config", "fleet.zon", "--temp", "0", "--no-warmup" }, &diag);
    try std.testing.expectEqualStrings("fleet.zon", args.config.?);
    _ = try parse(&.{"--config=fleet.zon"}, &diag);
    for ([_][]const []const u8{
        &.{ "--config", "f", "-m", "x" },
        &.{ "--threads", "4", "--config", "f" },
        &.{ "serve", "0.0.0.0:80", "--config", "f" },
        &.{ "--config", "f", "-p", "hi" },
    }, [_][]const u8{ "-m", "--threads", "0.0.0.0:80", "-p" }) |argv, name| {
        try std.testing.expectError(error.ConfigCovers, parse(argv, &diag));
        try std.testing.expectEqualStrings(name, diag.option);
    }
}

test "thinking limit accepts zero and defaults to unlimited" {
    try testing.expectEqual(null, (try parseOk(&.{ "-m", "x" })).max_thinking_tokens);
    try testing.expectEqual(0, (try parseOk(&.{ "-m", "x", "--max-thinking-tokens", "0" })).max_thinking_tokens.?);
}

test "kv cache takes device equals format and names what exists" {
    try testing.expectEqual(@as(?KvFormat, null), (try parseOk(&.{ "-m", "x" })).kv_cache_cpu);
    try testing.expectEqual(@as(?KvFormat, .bf16), (try parseOk(&.{ "-m", "x", "--kv-cache", "cpu=bf16" })).kv_cache_cpu);
    var diag = try expectError(error.InvalidValue, &.{ "-m", "x", "--kv-cache", "cpu=f16" });
    _ = &diag;
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--kv-cache", "gpu=bf16" });
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--kv-cache", "bf16" });
}

test "slab takes a number and stays unset without the option" {
    try testing.expectEqual(@as(?u32, null), (try parseOk(&.{ "-m", "x" })).slab);
    try testing.expectEqual(@as(?u32, 256), (try parseOk(&.{ "-m", "x", "--slab", "256" })).slab);
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--slab", "many" });
}

test "card hyper is on or off and stays unset without the option" {
    try testing.expectEqual(@as(?bool, null), (try parseOk(&.{ "-m", "x" })).card_hyper);
    try testing.expectEqual(@as(?bool, true), (try parseOk(&.{ "-m", "x", "--card-hyper", "on" })).card_hyper);
    try testing.expectEqual(@as(?bool, false), (try parseOk(&.{ "-m", "x", "--card-hyper", "off" })).card_hyper);
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--card-hyper", "yes" });
    _ = try expectError(error.MissingValue, &.{ "-m", "x", "--card-hyper" });
}

test "card delta is on or off and stays unset without the option" {
    try testing.expectEqual(@as(?bool, null), (try parseOk(&.{ "-m", "x", "--card-hyper", "on" })).card_delta);
    try testing.expectEqual(@as(?bool, true), (try parseOk(&.{ "-m", "x", "--card-delta", "on" })).card_delta);
    try testing.expectEqual(@as(?bool, false), (try parseOk(&.{ "-m", "x", "--card-delta", "off" })).card_delta);
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--card-delta", "yes" });
    _ = try expectError(error.MissingValue, &.{ "-m", "x", "--card-delta" });
    try testing.expectEqual(@as(?bool, null), (try parseOk(&.{ "-m", "x", "--card-delta", "on" })).card_delta_write);
    try testing.expectEqual(@as(?bool, true), (try parseOk(&.{ "-m", "x", "--card-delta-write", "on" })).card_delta_write);
    try testing.expectEqual(@as(?bool, false), (try parseOk(&.{ "-m", "x", "--card-delta-write", "off" })).card_delta_write);
}

test "card experts is on or off and stays unset without the option" {
    try testing.expectEqual(@as(?bool, null), (try parseOk(&.{ "-m", "x", "--card-delta", "on" })).card_experts);
    try testing.expectEqual(@as(?bool, true), (try parseOk(&.{ "-m", "x", "--card-experts", "on" })).card_experts);
    try testing.expectEqual(@as(?bool, false), (try parseOk(&.{ "-m", "x", "--card-experts", "off" })).card_experts);
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--card-experts", "yes" });
}

test "card clock takes three modes and stays unset without the option" {
    try testing.expectEqual(@as(?CardClock, null), (try parseOk(&.{ "-m", "x" })).card_clock);
    for ([_][]const u8{ "auto", "full", "low" }, std.enums.values(CardClock)) |text, want| {
        const opt = try parseOk(&.{ "-m", "x", "--compute", "tenstorrent", "--card-clock", text });
        try testing.expectEqual(want, opt.card_clock.?);
    }
    _ = try expectError(error.InvalidValue, &.{ "-m", "x", "--card-clock", "fast" });
    _ = try expectError(error.MissingValue, &.{ "-m", "x", "--card-clock" });
}
