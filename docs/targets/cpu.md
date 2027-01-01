# CPU threads and memory

Augur reads the weights from every memory node of the host. On a machine with
several nodes, the place of the weights and of the threads decides the speed.

## Worker pool

On Linux, pools with at least eight background workers periodically sample
involuntary context switches for the Augur process. When preemptions are
frequent, idle workers briefly sleep between jobs. After three quiet samples
they resume spinning. Each idle worker increases its requested sleep
by 2 µs per retry up to about 16 µs and resets it on new work. Linux
timer slack can extend these sleeps. The pool keeps its own history and leaves scheduler
policy and CPU affinity unchanged.

## One worker for each core

Use `--cluster --threads 64` to create one Anvil CPU cluster. Each work
group represents a NUMA node and each worker runs on a distinct physical
core within the inherited CPU mask. The requested count includes the
submitting thread. Augur gives the first group to the selected accelerator's
local node when available. Worker zero in this group submits device work.
The pool balances the count across available nodes, redistributing any
remainder when a node runs out of cores. A request exceeding the available
physical cores fails. Workers take unclaimed chunks from their own group
first, then help other groups. Without `--cluster`, the OS schedules the pool freely.

## Experts near their workers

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

## Limit Augur to some nodes

For example, on a host where nodes 0 and 1 own CPUs 0 through 63, run

```sh
taskset -c 0-63 ./zig-out/bin/augur --model "$MODEL" --compute nvidia \
  --cluster --threads 64 --pack-local --draft-margin 2 --prompt "hello world"
```

Linux may allocate pages elsewhere under memory pressure. File-backed
weights can also retain their existing page-cache placement. Anvil reports
device locality separately, and Augur prefers that node for each device's
host weight upload buffer. These options do not split a model across GPUs.

## Run in a systemd scope

`--scope` starts Augur in a transient systemd user scope. This requires a running
systemd user manager. The scope inherits the nice value of the process that starts
it. A scope reserves no cores.

```sh
./zig-out/bin/augur --model "$MODEL" --compute nvidia --threads 64 \
  --scope --pack-experts --profile --prompt "hello world"
```
