# augur

Inference engine in pure Zig.

## Measuring NVIDIA decode

Build with `zig build -Doptimize=ReleaseFast`. Pass the first GGUF shard as
the model.

```sh
./zig-out/bin/augur --model "$MODEL" --compute nvidia --prompt "hello world" \
  --threads 64 --seed 42 --profile --repeat 2
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --pairs 3 --load 8
```

Anvil schedules the selected experts on its native worker pool while the
calling thread submits shared expert projections to NVIDIA. On AArch64
with dot product support, the compute context owns the CPU JIT kernels.
F32, Q8_0 and unpacked IQ3_S go through Vulcan IR and the host optimization
pipeline. Packed IQ3_S, IQ4_XS and Q6_K use Vulcan's AArch64 instruction
encoders and executable buffers directly. Other CPU targets retain the Zig
row kernels. The AArch64 JIT also quantizes Q8 input vectors.

On Linux, pass `--kernel-cache "$HOME/.cache/augur/kernels"` to reuse compiled
AArch64 and NVIDIA code across processes. Use a trusted directory owned by
your account with mode 0700. Augur creates it if missing. Anyone who can
replace these files can supply executable code. The cache is off by default.

Anvil keys entries by executable identity, Vulcan IR, calling convention
and CPU microarchitecture or GPU name. It checks each payload before use
and replaces damaged entries atomically after recompiling. Each session
still creates its own buffers and uploads its GPU code. Directly encoded
CPU kernels are cheap to regenerate and bypass the disk cache. The exit
summary counts hits, misses and successful writes. To reclaim space after
rebuilding, remove the dedicated cache directory. No model weights or
conversation state are stored there.

Anvil keeps up to 16 compiled NVIDIA kernels in a 1 MiB device buffer
per session. Once a device transfer has established staging memory, the
first launch of each kernel uploads its code through the copy engine.
Later launches reuse that code. If staging, device memory or a free slot
is unavailable, Anvil submits the code from host memory.

For Q8, Q6_K, IQ4_XS and NVFP4 projections on NVIDIA, Augur submits the
activation upload with the kernel. Anvil places aligned inputs up to 32 KiB in the
same command buffer as a resident kernel and orders the upload before
dispatch. Larger inputs and nonresident programs use a separate transfer.

On SM120, `--nvfp4` opts into lossy conversion of eligible NVIDIA Q8_0
projections. Augur packs weights once per compute context and packs each
input vector at dispatch. Vulcan emits block-scaled E2M1 Tensor Core
instructions with FP32 accumulation. This path accepts widths of 1536,
2048, 4096, 8192 and 16384 with complete 64-row output groups. During paired verification,
alternating Tensor Core columns process the two input vectors using the
same weights and separate activation scales. CPU experts and the
GGUF files are unchanged. The same flag works with `src/bench_decode.zig`.
Compare generated answers as well as speed because quantization can change
the routing decisions and output tokens.

For the GLM-5.3 Flash IQ4_XS checkpoint, `--gpu-expert-rows 2048` places
half of each Q6_K expert down projection on NVIDIA and runs the remaining
rows on the CPU concurrently. Layers 11, 12 and 44 each have 288 experts.
At 2048 rows the three layers reserve 4.22 GiB in total. Pair this setting
with `--nvfp4` on a 12 GiB GPU. With the original Q8_0 projections, try
`--gpu-expert-rows 512` (1.05 GiB) instead. The option accepts powers of
two up to 2048 and defaults to CPU execution for routed expert rows.
The GPU retains the original Q6_K values. Its reduction order can change
floating-point rounding. Augur packs and uploads all selected row prefixes
before inference. Each routed dispatch uploads only activations and expert
offsets. The benchmark accepts the same option.

During single-token MLA decode,
when the Q8 projections share an input, Augur quantizes it once. The GPU
computes the large query projection while CPU workers compute the smaller
KV, indexer key and gate projections. The `mla` time includes both.

With the AArch64 JIT and multiple workers, MLA uses a separate score and
value pass for 256–2,048 positions when the latent rank is 512 and the head
count is a multiple of four. Each worker transposes 16 cache rows in local
scratch for scoring across heads. The value pass shares each cache load
across four heads and sums in token order. Both passes use the original
latent cache, including after a speculative rollback. Other shapes and
sequence lengths keep the per-head path.
The reported decode rate measures
forward passes and excludes sampling, printing, model loading and prefill.
The profile shows major page faults, voluntary and involuntary context
switches, average CPU usage and the calling thread's nice value at the
start and end of decode. Nested phase times are included in their parent.
For packed experts, `gate/up` includes activation, quantization and any
overlapping shared expert work. `down` includes the weighted sum of the
selected experts. The nested `shared` timer covers the submitting thread's
shared expert computation, including transfers, activation and device waits.
`tail` measures the interval from its return until the concurrent routed
stage finishes, including any CPU chunks the submitting thread claims.
Both are already counted in `gate/up` or, with adaptive scheduling, `down`.
When KDA projects Q8 gates in the same worker pass as
the recurrent update, their row products are timed under `rule`.

On Linux, pools with at least eight background workers periodically sample
involuntary context switches for the Augur process. When preemptions are
frequent, idle workers briefly sleep between jobs. After three quiet samples
they resume spinning. Each idle worker increases its requested sleep
by 2 µs per retry up to about 16 µs and resets it on new work. Linux
timer slack can extend these sleeps. The pool keeps its own history and leaves scheduler
policy and CPU affinity unchanged.

The Linux benchmark runs one warmup, then alternates the order of baseline
and loaded generations in the same process. It uses a fixed seed, 16 decode
steps and single-position prefill. It checks the generated text and prints
each rate and the two medians. Competing threads are pinned across NUMA
nodes. Augur can use the entire allowed CPU set unless you specify, for
example, `--cpus 64` to test direct contention on 64 CPUs. Other work on the
host can still affect both measurements.

Use `--worker-cpus 64` to restrict Augur alone to 64 CPUs spread across
the available NUMA nodes. With `--load all`, the benchmark still competes
on every allowed CPU. The optional `--scope` flag launches Augur in a
transient systemd user scope, leaving the load generator in its original
control group. This requires a running systemd user manager. The scope
inherits the launching process's nice value. Host scheduling services can
change it during execution. CPU sharing depends on the host's cgroup
hierarchy and where the competing processes run. A scope reserves no cores.
To use it for a single generation, run

```sh
./zig-out/bin/augur --model "$MODEL" --compute nvidia --threads 64 \
  --scope --pack-experts --profile --prompt "hello world"
```

### Startup calibration

The HTTP server warms up before it opens the listening socket. It replays
a short private prompt and compares the single-token and batch kernels for
one reply. The first pass through each path primes caches. The median of
three more passes determines the initial choice. The single-token path must
win by over 5% and agree on the top token. Disagreement keeps the batch path.
The server probes the other path every 32 single-reply steps and updates its
timings as load changes. Concurrent replies still use the batched kernels.
Use `--no-warmup` to skip calibration and retain batch execution.

For command-line generation, add `--warmup` to prime the selected backend.
With `--adaptive-draft` and a window of at least four positions, Augur
also measures the draft head, single-token decode and paired verification.
These timings initialize the verification policy. The actual conversation
supplies the acceptance statistics. Warmup uses a separate sampler and
resets model state before reading the prompt. It adds startup time and
does not visit every expert.

### Adaptive MoE scheduling

`--adaptive-moe` enables expert packing and measures two ways to overlap
the NVIDIA shared expert with CPU work on packed IQ3_S and IQ4_XS layers.
The shared expert runs during either the gate/up projection or the down
projection. Augur measures both stages together, including synchronization.
The Anvil session creator handles HTTP inference passes as well as startup
so both use the same device and CPU pool.

The compute context tracks single and paired passes separately. For a pair
with eight routes per token, it distinguishes 8 through 16 distinct experts.
Each observed case starts with 12 alternating trials, drops the first
measurement of each schedule, then probes the alternative every 32 calls.
A switch requires a 5% improvement. `--profile` reports estimated times and
sample counts including initial probes. These are online samples from real
layers, not identical-input microbenchmarks. This option leaves routed
expert weights on the CPU and does not change which experts GLM selects.

### NUMA placement

Use `--cluster --threads 64` to create one Anvil CPU cluster. Each work
group represents a NUMA node and each worker runs on a distinct physical
core within the inherited CPU mask. The requested count includes the
submitting thread. Augur gives the first group to the selected accelerator's
local node when available. Worker zero in this group submits device work.
The pool balances the count across available nodes, redistributing any
remainder when a node runs out of cores. A request exceeding the available
physical cores fails. Workers take unclaimed chunks from their own group
first, then help other groups. Without `--cluster`, the OS schedules the pool freely.

`--pack-local` enables expert packing across the memory nodes in the process's
original CPU mask. With `--cluster`, each equal-sized work group gets a range
of rows in every routed expert. Augur prefers the group's node for those
gate and up rows and for down rows copied with `--resident-down`. Workers
can still steal work. This uses one memory mapping per group per matrix,
about 143,000 mappings for four groups on GLM-5.3 Flash. Augur falls back
to interleaving if a range cannot be placed, if the groups are uneven, or
if `--cluster` is omitted.

`--bind-experts` implies `--cluster --pack-local` and requires Linux to
allocate each packed stripe on its group's node. Add `--resident-down`
or `--resident-active` to bind the copied down rows too. Device uploads
retain their preferred-node policy. Augur returns `PlacementFailed` for
uneven groups, incompatible stripe sizes or rejected binding requests.
Use this only with enough memory on **each** node. For this checkpoint
with four groups and resident down rows, budget about 38 GiB per node
for the stripes alone. Under memory pressure Linux can run out of memory
on one node even when other nodes have space. The default placement
allows spills to those nodes.

With `--speculate --bind-experts`, the CLI also tries to place each KDA
head's live state and rollback buffer on its worker group's node before
first use. This requires page-aligned head boundaries and at least one
head per worker. On GLM-5.3 Flash with 64 workers in four equal groups,
that places 68 MiB of recurrent state per node. If Linux rejects a request,
the remaining state keeps its original memory policy.

For example, on a host where nodes 0 and 1 own CPUs 0 through 63, run

```sh
taskset -c 0-63 ./zig-out/bin/augur --model "$MODEL" --compute nvidia \
  --cluster --threads 64 --pack-local --draft-margin 2 --prompt "hello world"
```

Linux may allocate pages elsewhere under memory pressure. File-backed
weights can also retain their existing page-cache placement. Anvil reports
device locality separately, and Augur prefers that node for each device's
host weight upload buffer. These options do not split a model across GPUs.

To measure a narrower affinity mask against the full competing load, run

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --worker-cpus 64 \
  --scope --load all --pairs 2 --pack-experts --tokens 64 \
  --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

For heavy contention, use `--load all` to pin one competing thread to each
allowed CPU, including CPUs outside Augur's worker count. On a 128-core
host with 64 workers this adds 128 runnable threads during loaded runs.
The synthetic load exercises scheduling contention. A concurrent build can
also compete for memory bandwidth and storage.

Use `--load other` to put the spinners on the remaining CPUs. This mode
defaults the Augur affinity mask to `--threads` CPUs, distributed across
NUMA nodes. If you specify `--worker-cpus`, the entire mask is excluded
from the load. At least one CPU must remain for the spinners. These masks
apply only to the benchmark and its child process. Other jobs on the host
can still run on either set of CPUs.

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --load other --scope \
  --bind-experts --resident-active --speculate --draft-margin 0 --tokens 64 \
  --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --load all --pairs 2 \
  --pack-experts --tokens 64 --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

For scheduling comparisons, run the decode benchmark with `--region-ab
--pairs 5 --load all --phases` and the usual speculative options. The
benchmark warms up once and repeats four runs under load followed by four
without synthetic load. Each group runs control, fused verification,
control, then static scheduling. Each test pairs with its preceding
control. The benchmark checks the complete output digest on every run.
The `trial` rows include the Linux load averages sampled before prefill.
Fused verification includes FFN routing in the mHC transition timer and
the previous residual update in the next attention preparation timer.
Compare their combined time across modes. The last two parallel regions
of a paired sparse layer are the routed gate/up and down stages.
The default inference path uses work stealing.

Use `--layer-times` with the CLI or decode benchmark to profile paired
speculative verification. It enables speculation and profiling. Each `layer` row
reports mean microseconds per verified pair at that layer. Prefill, draft
generation and single-token fallback are excluded.

The `attempt` rows report nanoseconds for each speculative attempt. They
are buffered until decode ends. `draft_head_ns` is part of `draft_ns`.
The target `head_ns` and fallback `single_ns` exclude sampling. The
`sample_ns` column includes the initial draw on the first attempt and the
next-token draw after an accepted draft. `skipped` and `accepted` are
per-attempt flags. `rate` is cumulative acceptance among offered drafts.
`wall_ns` includes output and loop overhead. The final attempt includes
any trailing token emission. The `quant` rows list GGUF gate, up and
down formats, successful paired expert dispatches and verified pairs.
Dense layers have no routed experts.

The `round ms` line accounts for decode wall time per draft attempt,
including attempts that ran the target on a single token. It separates
MTP, verification, the output head, sampling, rollback and delivery.
Single-token time includes its own sampling. The first sample and output
are amortized over all attempts. The FFN remainder includes dense layers,
mixing and scheduling outside the recorded routed phases.

The `detail ms` line averages over verified pairs only. Its timers overlap.
`hc_pre` covers attention input preparation, and `hc_post` covers the
transition to the FFN plus the final residual update. Both include their
respective `pair_project` work. `post_batch` spans the two residual updates.
MLA `finish_split` includes the query projection, so its GPU time also
appears in the projection report. Per-layer `detail` rows give the number
of parallel regions per pair and the nested phase times in microseconds.
Repeat counts compare each committed route with the previous committed
route at that layer, ignoring rejected draft positions and breaking the
chain at single-token fallbacks. They measure immediate reuse, not the
hit rate of a fixed cache.

Each `region` row aggregates the same dispatch ordinal within a layer.
Setup runs through publication, wake measures time to the first observed
non-caller claim, and join measures the caller's wait after it finishes
its own tasks. Wake averages only over dispatches with a worker claim.
Join can include outstanding computation. Wall covers the whole parallel
region, including concurrent GPU work. The first 32 ordinals are listed
individually, with all regions included in totals.

Each `projection` row identifies a GPU matrix by layer and launch order.
Effective GB/s divides resident packed matrix bytes by elapsed host time
from submission through completion, excluding result download. Count the
matrix once for a pair. This measures useful throughput including launch
and inline upload overhead. It does not measure physical DRAM traffic.

The attention total includes NVIDIA submissions, synchronization, result
downloads and the CPU work. Submission includes inline activation upload
and the wait for GPU completion, so it cannot isolate GPU execution time.
The rule column covers the KDA worker dispatch including convolution and
gating. Post-attention covers residual mixing and preparation for the FFN.
Shared expert time overlaps gate/up or down. Do not add it twice.

The `delivery` line includes sampling, text output and the forward pass for
each completed step. It reports the longest step and how many exceeded
50 ms, the per-token budget at 20 tokens/s. Prefill and startup are excluded.
The benchmark reports median delivery for each condition and the slowest
loaded run. Check the longest step alongside those rates to identify stalls.
Add `--phases` to the benchmark to print Augur's per-step breakdown for
each generation, including the loaded runs. The warmup is reported separately.

To compare speculative verification with ordinary decode, run the same
benchmark with and without `--speculate`. Add `--greedy` to both runs to
test temperature zero. Otherwise both use the CLI's default sampling
settings with seed 42. Compare the printed output hashes and delivery rates.

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --scope --load all \
  --pack-experts --pairs 2 --tokens 64 --speculate \
  --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

The MTP head proposes its highest-scoring token. Only the main model draws
from the sampler. Verification processes two positions together and saves
the state after the first so a rejected draft needs no replay. The two
tokens can arrive close together after a long verification pause. In this
mode the delivery profile measures gaps between emissions and includes
drafting and verification time. The first token uses the prefill logits
and the last token can end generation without another verification.

`--draft-margin 2` enables speculation and falls back to a single target
step when the two highest raw draft logits differ by less than 2. The
draft head still runs, and only the target sampler consumes randomness.
The default margin is zero. The benchmark accepts the same option.
Compare delivery rates and output hashes at the same seed. The reported
acceptance rate excludes skipped proposals, so it can rise even when
throughput falls. Draft time averages over all proposals, verification
and restore times over offered pairs, and single-step time over skips.

`--adaptive-draft` uses the one-draft version of the throughput objective
in [HybridSpec](https://arxiv.org/abs/2611.04055). Each generation tracks
the time for single and paired target passes and how often the draft matches
the target in four logit-gap ranges. Even a skipped draft can be compared
with the token sampled after the single pass. The selector verifies a pair
when the predicted extra token yield exceeds the incremental target time
multiplied by recent throughput. It starts with a gap of 2 until both paths
have been timed. A separate `--draft-margin` sets a hard minimum if supplied.
This implementation makes the decision before the target pass and leaves
the model's expert assignments and target sampling unchanged.

With `--speculate --pack-experts` on AArch64 with dot product support,
verification merges the two sorted expert lists across all 42 routed
layers of the GLM-5.3 Flash IQ4_XS checkpoint. For shared selections,
the CPU JIT decodes packed IQ3_S or IQ4_XS gate and up weights once
for both positions. IQ4_XS and Q6_K down projections also share decoded
weights. The three Q6_K layers keep separate FP32 activations and
accumulators for the two positions. Each position retains its own router
probabilities and summation order. Setting `--gpu-expert-rows` on NVIDIA
keeps the existing split execution path for Q6_K layers.
On NVIDIA, both positions run the Q8 shared expert together while CPU
workers process the routed experts. The GPU reads the gate and up weights
once for both inputs, then does the same for the down projection.
The two positions also share a single pass over the resident
Q6_K vocabulary matrix when it is at least 128 MiB. The kernel keeps
separate accumulators for the two output rows of logits.

To estimate when speculation pays off, divide the average time for a
complete speculative step (draft, verify, heads and restore) by the time
for one ordinary token under the same load. A step advances one token
plus one for an accepted draft. At a cost ratio of 1.68, acceptance has
to exceed 68% to break even. Use the delivery rate for the final comparison
because it also accounts for sampling, emission and the token budget.

With `--profile --speculate`, the `moe` line reports the average number of
distinct and shared routed experts per verified layer pair. The byte ratio
compares the paired kernels with one ordinary position, using half the
weight bytes of two separate positions as the reference.
It excludes cache effects, shared feed-forward layers, and any layer
that bypasses the paired routed kernels.

For the routed weights, count the distinct experts across both positions.
If each position selects eight and the pair uses 14 distinct experts,
the paired kernels read 14 sets of weights. At 75% acceptance the same
step advances 1.75 tokens on average, so that still costs eight sets per
delivered token. This estimate excludes cache effects and unpaired layers.

On a NUMA host, `--resident-down` copies only the routed down-projection
weights into RAM before inference, interleaved by default. This can help when the
file cache already holds most pages on a few nodes. The original quantized
bytes are preserved. With GLM-5.3 Flash UD-IQ4_XS, allow another 52.15 GiB
in addition to the 96.57 GiB used by `--pack-experts` and the mapped files.
Use `--pack-local` to restrict both allocations to nodes in the CPU affinity
mask. The decode benchmark accepts the same flags.

For sustained multithreaded decode under memory pressure, use
`--resident-active`. This enables `--pack-experts` and `--resident-down`,
then copies the remaining matrices into NUMA-interleaved memory. These
include the embedding, attention, router, shared experts, output head,
unpacked gates and, with `--speculate` or `--draft`, the draft head.
For GLM-5.3 Flash UD-IQ4_XS with speculation, this last copy takes
14.59 GiB, bringing the three allocations to about 163.31 GiB before
scratch space, KV cache and mapped file pages. The copy adds startup
time so the first decode can avoid storage faults.
`--pack-local` restricts placement to allowed nodes. The original files
remain mapped for metadata and fallback paths. The copied buffers are
ordinary anonymous memory and can be swapped on systems with swap.
The benchmark accepts the same option. If you also specify `--resident`,
the full checkpoint is already in RAM and Augur only adds packed experts.

For a checkpoint that fits comfortably in RAM, add `--resident` to read all
shards into interleaved memory before the warmup. This can take several
minutes. Augur skips the separate down copy when the full checkpoint is
resident. With mapped weights, a new expert selection can cause storage I/O
even after the GPU projections are warm.

For repeated generation on a high-memory host, `--pack-experts` expands the
IQ3_S gate and up matrices once. This preserves the exact signed weights
and scales. The five-shard GLM-5.3 Flash IQ4_XS checkpoint needs about 97 GiB
of additional RAM. The original GGUF files stay unchanged. Combining this
flag with `--resident` keeps both copies in RAM. The packed layout applies
to multithreaded inference and is shared across repetitions.
During chunked prefill, Augur processes packed experts one position at a
time and batches the dense Q8 projections in pairs on NVIDIA. Each warp
reads one weight row and computes two dot products. An odd final position
uses the single-input kernel. The benchmark accepts the same flag.

To measure a longer answer under CPU load, choose a prompt that fills the
token budget. The benchmark rejects early stops so every run does the same
number of decode steps.

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --pack-experts --pairs 2 \
  --tokens 64 --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

## Profiling CPU work during NVIDIA decode

On Linux, use a release binary with debug information. Start a long
generation with `--profile --repeat 2` and wait for the second answer to
start streaming. In another terminal, set `PID` to the Augur process ID.
When using the contention benchmark, attach to the child named `augur`
so the samples exclude the load generator.

```sh
nix shell nixpkgs#perf nixpkgs#binutils
perf record -F 149 -e cycles:u -p "$PID" -o decode.data -- sleep 5
perf report -i decode.data --stdio --no-children -s symbol
perf annotate -i decode.data --stdio -s augur.gemv.dotPackedIQ3
perf stat -p "$PID" -e task-clock,context-switches,cpu-migrations,cycles:u,instructions:u -- sleep 4
```

On the Neoverse N1 host, `armv8_pmuv3_0/cpu_cycles/u` selects the core
counter specifically. Use `perf list` to check available events. For an
inlined worker, get the sampled instruction address with
`perf script -i decode.data -F ip,sym` and run
`addr2line -ife ./zig-out/bin/augur ADDRESS` against the same non-PIE
binary. CPU cycle shares include idle spinning and exclude GPU execution.
Compare them with the wall-clock phase times from `--profile`.

## Measuring NVIDIA transfers

Run `zig build bench-transfers -Doptimize=ReleaseFast` on Linux with the GPU
idle. The probe checks the copied bytes and reports median time per operation
and decimal GB/s over five rounds. The `h2d` and `d2h` columns use Anvil
copies between preallocated host-visible and device-local buffers. The
`upload` and `download` columns include the CPU staging copy used by Augur.
All four measurements include submission and completion, so even a four-byte
transfer measures more than the latency of a single PCIe access.

## Fast prompt reading for Mistral 5 Nano

Use `augur serve` with `--compute nvidia --nemo-resident --dense-quant q8 --expert-math integer`.
On the RTX 5070, one slot uses about 6.84 GiB of device buffers, plus driver and session memory.
Augur stops with an error when the free device memory is too small.
The server prepares the mapped expert weights in the background and pins one shard at a time
while idle. Allow about 24 seconds on the test host with the files already in RAM. Cold files
take longer. The host needs enough memory to keep roughly 48 GB of expert weights pinned.

Once ready, the server reads 512 to 2,048 prompt tokens at a time and reuses one layer of
scratch space. It uses smaller batches during preparation, for shorter inputs, and if the
extra buffers or host registration are unavailable. To disable preparation and block prefill,
pass `--no-nemo-block-prefill` or set `.nemo_block_prefill = false` in the fleet model options.

`--dense-quant q8+head`, or `.dense_quant = .q8_head`, also stores the output head as 8 bit
blocks. That frees 672 MiB on the device. It changes the scores a little, so compare the
answers before you use it.

`--dense-quant q4`, or `.dense_quant = .q4`, stores most dense matrices with 4 bit codes. With
`--nemo-resident` they take 20 bytes on the device for 32 values, not 36. The indexer and the
drafting head keep 8 bits. `q4+head`, or `.q4_head`, is `q4` with the output head as 8 bit
blocks. The scores change more than with `q8`, so test the answers before you use it.

## Mistral 5 Nano on several cards

`--nemo-parts` divides the layers over several NVIDIA cards. Each part is a card and its number
of sublayers. The model has 72 sublayers, and the parts take all of them in order:

```
augur -m DIR -p "Hello" --compute nvidia --nemo-resident --dense-quant q8 --expert-math integer --nemo-parts 0:36,1:36
```

A card holds the weights and the chat memory of its own layers. The last card also holds the
output head and the drafting head. The state goes from card to card through host memory, about
37 KB for each chat and token. The cards work in turn, so this adds memory for the model and not
speed. The same card can take more than one part, which is useful for tests.

A mixer and the MoE or dense layer after it stay on one card, and Augur rejects other cuts. With
more than one part, block prefill is off and the routed experts stay in host memory.

## Experts of Mistral 5 Nano on the card

Mistral 5 Nano has 14,336 routed experts, about 48 GB. `--expert-load` says where they are:

| Mode | On the card | In host memory |
| --- | --- | --- |
| `demand`, the default | none | mapped, so the system reads an expert when a token first needs it |
| `ram` | none | all of them, read at startup |
| `vram` | the experts of the lists, as many as fit | the others, as in `demand` |
| `vram+ram` | the experts of the lists, as many as fit | the others, as in `ram` |

The `vram` modes need `--nemo-resident` and `--expert-list FILE`. An expert takes 3.3 MB, and
the setup lines say how many of the list fit. The host then skips those experts. Commas join
several lists, and the first list has priority. Put the list for your task before a general one:

```
--expert-load vram --expert-list zig.json,general.json
```

With `--cluster --expert-math integer`, each NUMA node gets its own part of every expert, and its
workers read that part first. The parts together take 48 GB in every mode, and `ram` then keeps
the files mapped, so there is no second copy in program memory. The parts have a layout for a
faster kernel, whose scores differ a little in rounding.
Leave it out when other programs use many cores, because each worker stays on one core.

A list is a JSON object. Each entry starts with an expert layer, counted from zero, and an
expert, with the most used first:

```json
{"experts": [[3, 17], [0, 511]]}
```

The scores change a little, because the card rounds in another way than the host. In a config file for
several models, use `.expert_load = .vram` or `.vram_ram` and `.expert_lists = .{"zig.json"}`.
Without `--no-nemo-block-prefill`, the server still pins all experts in host memory for fast
prompt reading, in every mode.

## Mistral 5 Nano overlays and token ids

`--overlay DIR` loads a directory of changed tensors on top of the released
checkpoint. The directory holds `consolidated.safetensors.index.json` (or
`model.safetensors.index.json`) and the shards it names. Every name in the
index comes from the overlay and every other name from the base. A name
that the base lacks, or a dtype or shape that differs, stops the run and
names the tensor. The flag repeats and later directories win. An index with
an empty `weight_map` loads as the base. All paths, including `--resident`,
`--compute nvidia` and `--nemo-resident`, read the overlay bytes. Block prefill copies
the routed experts straight from the checkpoint, so it is switched off when an overlay
replaces any of them, and the setup lines say so. In a config file for several models,
`.options = .{ .overlays = .{ "DIR" } }` does the same.

`--prompt-ids FILE` gives the prompt as ids (decimal numbers split by white
space or commas, or a JSON array). No BOS is added, no tokenizer runs and
`--chat` is rejected. The answer samples from the full softmax at `--temp`
(default 1.0, `--temp 0` is greedy) with a xoshiro generator started from
`--seed` (default 0), so a seed repeats exactly. Generation stops at the
EOS id 2, which stays in the list, or at `-n` tokens, and the prompt plus
the answer holds at most 4096 ids. `--emit-ids` prints the answer ids as a
JSON array on the last line of stdout, `--ids-out FILE` writes it to a
file, and `--logprobs` adds the natural log probability of each id.

`--requests FILE` (`-` for stdin) answers JSON lines of `id`,
`prompt_token_ids`, `max_tokens`, `seed` and `temperature` with one model
load, and writes `id`, `response_token_ids` and `logprobs` lines to
`--responses FILE` or stdout. Requests with the same prompt as the next
line share one prefill. A row without a `seed` is an
error naming its id, unless `--seed N` is given, which seeds each such row with
N plus its row index. A row with `min_p` leaves out the tokens less likely than that
share of the best one, and `--min-p` sets it for the rows that do not. It is off by
default. `logprobs` stay those of the full softmax, and `sampled_logprobs` then has
them among the tokens that were left. Extra fields in a row are ignored. Each serial row prints a
timing line on stderr.

Use `--slots 8` through `--slots 16` with resident Nemo to batch request
files. Equal prompts share a prefill, and a start that the next prompts have in
common is read once. Finished rows flush in completion
order with their id, a log probability per generated token and a
`finish_reason`. Keep the prompt and answer within 8192 tokens per row.
The server shares a pass when at least eight resident Nemo chats are ready.
Below that width it takes the oldest waiting chat. Request files always share a
pass, so an answer does not depend on the other rows. A request that exceeds the
context gets a warning on stderr and its answer is limited to the space left.
A lone greedy chat can still draft. `/metrics.json` reports the number of
completed shared passes in `decode.shared_passes`. The arrays `decode.passes_by_width`
and `decode.ns_by_width` count passes and elapsed nanoseconds by row count up to 16.

`--max-thinking-tokens N` closes an open thought after N new tokens.
Zero closes it immediately. The default is unlimited. A model's
`max_thinking_tokens` in fleet config overrides the flag, and the same
field in a request row or OpenAI chat overrides both. A forced close
takes no random draw. Request files report its first zero-based
`forced_index` or null and keep the model's log probability for that token.
An integer OpenAI `seed` restarts sampling for that request, even on a reused connection. Omit it or use null for the server's stream.

## DeepSeek V4.1 Flash

Pass the first GGUF shard of a DeepSeek-V4.1-Flash-1214 checkpoint as the model. The
one shot prompt, the terminal chat, the server and a config file all accept it, with
tools and reasoning. `--effort` sets the thinking budget: `low` is 50, `high` is 75 and
`max` is 100. The default is `high`, with temperature 1.0 and top-p 1.0.

Support is new. The model runs on the CPU only and reads a prompt one token at a
time. On a busy machine with 128 cores it writes about two or three tokens per second.
`--pack-experts` unpacks most experts into memory at startup, which takes about
140 GiB more. Its kernel is four times as fast on one core, but the gain on a whole
token is not shown yet. `--profile` prints the time of each part. Images and the
drafting model are not supported. The word sequence tables are read from the files as
needed, about 160 GB that do not have to fit in memory.

## Serving several models

`augur serve --config FILE` serves the models of a ZON file on one address.
[`examples/fleet.zon`](examples/fleet.zon) shows the settings:

```zig
.{
    .listen = "127.0.0.1:8080",
    .default_model = "nemo",
    .gpus = .{.{ .device = 0, .memory_gib = 12, .reserve_gib = 1 }},
    .models = .{
        .{
            .name = "nemo",
            .path = "/models/mistral-5-nano",
            .context = 8192,
            .gpu = .{ .device = 0 },
            .options = .{ .nemo_resident = true, .dense_quant = .q8, .expert_math = .integer },
        },
        .{ .name = "glm", .path = "/models/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf", .slots = 3 },
    },
}
```

A request selects its model with the `model` field. The default model answers a
request without that field. An unknown name gets status 404 with the error type
`model_not_found`. A server with one model accepts every name.

All models load at startup and share the worker threads. One thread runs the
passes of all models. While several models have work, each gets the same share of
the time, however long its passes are. `weight` changes that: a model with weight 2
gets twice the time of a model with weight 1. A model that was idle has no claim to
the time it did not use, and a model that is alone gets all of it. A pass is never
interrupted, so the first token can wait for one pass of another model.

A model with a `gpu` block uses that device, a model without one runs on the
CPU. `share` is the part of its memory that the model may use: a percentage, a size in
GiB, or by default what the model needs. Two models on one device need `memory_gib`, because the driver does not report
the memory. The memory need includes an estimate of 0.5 GiB per model for the
driver, the kernels and the activations. A model with a share below its need puts a
part of its matrices on the device. With `.too_small = .refuse`, startup stops
instead. `nemo_resident` needs all of its memory.

The file replaces the options for one model, and the two cannot be combined.
The sampling defaults (`--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`)
and `--no-warmup` stay on the command line and apply to all models. Without them each
model uses the values that its maker recommends. For Mistral 5 Nano those are
temperature 1.0, top-p 1.0, min-p 0.005 and the thinking effort `high`.

### Taking turns on a GPU

Models whose shares fit together stay on the GPU together. Otherwise they take turns,
and `when_full` says what a request does while other models hold the device:

- `.{ .queue = .{ .max_wait_s = 120 } }`, the default: the request waits. The models
  in its way keep answering until they are idle. After `max_wait_s` they take no new
  request, finish their replies, and the swap runs.
- `.reject`: the request gets status 503 with a `Retry-After` header, until the
  models in its way have no reply. The next request then starts the swap.

A swap never stops a reply. A model stays for at least `min_hold_s` of its GPU, 30
seconds by default. No model runs while another one moves. If a model cannot be
placed, it runs on the CPU until the server is started again, and the log says why.

With `nemo_resident` the conversations live on the GPU, so the model reads them again
after a swap. The usage of a request reports those tokens as cached. `/metrics` counts
them under `source="reread"`. Other models keep their conversations.

### Stopping

SIGINT or SIGTERM lets the running replies end within `stop_timeout_s`, or
`--stop-timeout` without a config file. The default is 10 seconds. New requests get
status 503 with a `Retry-After` header, and so does `GET /health`. When the time is
up, a reply without streaming gets status 503, and a stream ends with an error event
of its dialect. The models are then closed and the exit code is 0.

A second signal does not wait for the replies. The exit code is then 130. The pass
that runs always ends first, which can take seconds with a large model on the CPU. A
third signal kills the process.

Before the server listens, a signal ends the process at once. All of this also holds
for a server with one model that was started with flags.

### Limits

Startup refuses `load = .on_demand`, `unload_after_s`, `limit = .soft` and the
`when_full` value `.roll_in`, which this version does not have.

## Monitoring the server

`GET /metrics` returns the Prometheus text format. `GET /metrics.json` returns
the state of each slot as JSON, in the shape `{"models":[...]}` with one entry per
model. A server with one model uses the same shape. The endpoints have no access
control, and they use the address of the API. Do not expose that address to the
public.

```yaml
scrape_configs:
  - job_name: augur
    static_configs:
      - targets: ["127.0.0.1:8080"]
```

| Metric | Type | Meaning |
|---|---|---|
| `augur_input_tokens_total{source}` | counter | Prompt tokens. `computed` tokens were read by the model, `cached` tokens were already in a slot. `reread` tokens were in a slot until a swap, and the model read them again |
| `augur_output_tokens_total` | counter | Generated tokens, reasoning included |
| `augur_prompt_cache_requests_total{result}` | counter | Prompts with a cache `hit` or `miss` |
| `augur_requests_total{outcome}` | counter | Requests that ended with `stop`, `length`, `stop_sequence`, `cancelled`, `rejected` or `failed` |
| `augur_time_to_first_token_seconds` | histogram | Arrival to first token, the wait for a slot included |
| `augur_request_duration_seconds` | histogram | Arrival to the end of the reply |
| `augur_decode_seconds_total` | counter | Time in generation passes |
| `augur_requests_waiting` | gauge | Requests that wait for a slot or for the GPU |
| `augur_slots{state}` | gauge | Slots that are `idle`, `reading` or `decoding` |
| `augur_context_window_tokens` | gauge | Positions for one conversation |
| `augur_model_loaded{placement}` | gauge | 1 for the current placement of the model, `gpu`, `partial`, `cpu` or `unloaded`, and 0 for the others |
| `augur_gpu_memory_bytes{device}` | gauge | Memory that the buffers of the model take on the device |
| `augur_model_swaps_total` | counter | Times the model was placed on a GPU in the room of another one |

Each metric has a `model` label. The counters start at zero when the server
starts. Useful queries for Grafana:

```promql
# Output tokens per second
sum(rate(augur_output_tokens_total[5m]))

# Part of the input tokens that came from the cache
sum(rate(augur_input_tokens_total{source="cached"}[1h])) / sum(rate(augur_input_tokens_total[1h]))

# 95th percentile of the time to the first token
histogram_quantile(0.95, sum by (le) (rate(augur_time_to_first_token_seconds_bucket[5m])))

# Revenue of 30 days, at example prices per million tokens
(
  0.50 * sum(increase(augur_input_tokens_total{source="computed"}[30d]))
  + 0.05 * sum(increase(augur_input_tokens_total{source="cached"}[30d]))
  + 1.50 * sum(increase(augur_output_tokens_total[30d]))
) / 1e6
```

The totals cover all clients together. Prometheus estimates increases between
scrapes and can miss the tokens before a restart. Use these numbers to set
prices and to plan capacity. Bill a customer from the usage of each request.

Each reply reports its own token counts:

- `/v1/chat/completions`: `usage.prompt_tokens` includes the cached tokens, and
  `usage.prompt_tokens_details.cached_tokens` gives their number.
  `usage.completion_tokens_details.reasoning_tokens` gives the tokens of the
  thought, which `usage.completion_tokens` includes. A stream sends
  `usage` in its last chunk when the request sets
  `"stream_options": {"include_usage": true}`.
- `/v1/messages`: `usage.input_tokens` does not include the cached tokens.
  `usage.cache_read_input_tokens` gives their number. A stream sends both in
  `message_start` and the output tokens in `message_delta`.

A client that disconnects from a stream does not receive the final counts. The
metrics include the tokens of that request.
