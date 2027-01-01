# Profiling

`--profile` reports where the time of a run goes, by phase. `--layer-times` adds a
row for each layer. The [decode benchmark](#decode-benchmark) prints the same reports.

```sh
augur -m "$MODEL" --compute nvidia -p "hello world" --threads 64 --seed 42 \
  --profile --repeat 2
```

## Phases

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

## Layer times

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

## Rounds and details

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

## Regions and projections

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

## Attention and delivery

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

## CPU samples with perf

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

## Compare speeds

Compare speeds only when both programs answer the same questions on the same machine, and
when nothing else runs there. The first answers after a cold start are slower, because the
files are not in memory yet. The
results of our machines are in [benchmarks.md](benchmarks.md).

## Decode benchmark

The decode benchmark runs Augur with a fixed seed, with and without load from
other programs. Build a release binary first. `$MODEL` is the first GGUF shard.

```sh
zig build -Doptimize=ReleaseFast
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --pairs 3 --load 8
```

The Linux benchmark runs one warmup, then alternates the order of baseline
and loaded generations in the same process. It uses a fixed seed, 16 decode
steps and single-position prefill. It checks the generated text and prints
each rate and the two medians. Competing threads are pinned across NUMA
nodes. Augur can use the entire allowed CPU set unless you specify, for
example, `--cpus 64` to test direct contention on 64 CPUs. Other work on the
host can still affect both measurements.

### CPU masks and scopes

Use `--worker-cpus 64` to restrict Augur alone to 64 CPUs spread across
the available NUMA nodes. With `--load all`, the benchmark still competes
on every allowed CPU. The optional `--scope` flag launches Augur in a
transient systemd user scope, leaving the load generator in its original
control group. This requires a running systemd user manager. The scope
inherits the launching process's nice value. Host scheduling services can
change it during execution. CPU sharing depends on the host's cgroup
hierarchy and where the competing processes run. A scope reserves no cores.

To measure a narrower affinity mask against the full competing load, run

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --worker-cpus 64 \
  --scope --load all --pairs 2 --pack-experts --tokens 64 \
  --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

### Load on other CPUs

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

### Long answers

To measure a longer answer under CPU load, choose a prompt that fills the
token budget. The benchmark rejects early stops so every run does the same
number of decode steps.

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --pack-experts --pairs 2 \
  --tokens 64 --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

### Scheduling comparisons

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

### Speculation against ordinary decode

To compare speculative verification with ordinary decode, run the same
benchmark with and without `--speculate`. Add `--greedy` to both runs to
test temperature zero. Otherwise both use the CLI's default sampling
settings with seed 42. Compare the printed output hashes and delivery rates.

```sh
zig run src/bench_decode.zig -- "$MODEL" --threads 64 --scope --load all \
  --pack-experts --pairs 2 --tokens 64 --speculate \
  --prompt 'Explain how virtual memory works, including page tables, page faults, and a worked example.'
```

## NVIDIA transfers

Run `zig build bench-transfers -Doptimize=ReleaseFast` on Linux with the GPU
idle. The probe checks the copied bytes and reports median time per operation
and decimal GB/s over five rounds. The `h2d` and `d2h` columns use Anvil
copies between preallocated host-visible and device-local buffers. The
`upload` and `download` columns include the CPU staging copy used by Augur.
All four measurements include submission and completion, so even a four-byte
transfer measures more than the latency of a single PCIe access.
