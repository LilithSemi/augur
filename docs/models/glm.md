# GLM-5.3 Flash

Pass the first GGUF shard as the model. The model runs on the CPU, or on the CPU
and one NVIDIA card together:

```sh
augur -m "$MODEL" --compute nvidia --threads 64 -p "hello world"
```

[cpu.md](../targets/cpu.md) says how to place the weights and the threads, and
[nvidia.md](../targets/nvidia.md) describes the work on the card.

## Expert rows on the card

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

## Latent attention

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

## Adaptive MoE scheduling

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

## Weights in memory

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

## Speculative decoding

The MTP head proposes its highest-scoring token. Only the main model draws
from the sampler. Verification processes two positions together and saves
the state after the first so a rejected draft needs no replay. The two
tokens can arrive close together after a long verification pause. In this
mode the delivery profile measures gaps between emissions and includes
drafting and verification time. The first token uses the prefill logits
and the last token can end generation without another verification.

### Draft margin

`--draft-margin 2` enables speculation and falls back to a single target
step when the two highest raw draft logits differ by less than 2. The
draft head still runs, and only the target sampler consumes randomness.
The default margin is zero. The benchmark accepts the same option.
Compare delivery rates and output hashes at the same seed. The reported
acceptance rate excludes skipped proposals, so it can rise even when
throughput falls. Draft time averages over all proposals, verification
and restore times over offered pairs, and single-step time over skips.

### Adaptive drafts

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

### Paired verification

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

### When it pays off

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
