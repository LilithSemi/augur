# Mistral 5 Nano

Pass the checkpoint directory as the model. It runs on the CPU, on one or more
NVIDIA cards, or on [Tenstorrent cards](../targets/tenstorrent.md).

The option names use the short name Nemo for this model.

## Fast prompt reading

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

## On Tenstorrent cards

```sh
augur serve -m DIR --compute tenstorrent --cards 0,1,2,3 -t 16 --slots 1 \
  --cluster --mtp --mtp-depth 2
```

With `--compute tenstorrent`, one pass reads up to 256 prompt tokens. `--slab N` sets a
smaller number, from 32 on. The cards run the matrices and all experts, and the host runs the
recurrent mixers, the sparse attention and the choice of the experts. The matrices that
every prompt token needs also get a copy on each card, about 3.5 GiB for a card. When the
cards have no room for the copies, Augur says so and reads prompts slower.

## Several cards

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

## Drafts

`--mtp` decodes with the drafting head, and `--mtp-depth N` sets the most drafts for each pass,
1 to 4. With `--nemo-resident` the depth is 1. It works at every temperature, see
[Drafts](../models.md#drafts). On Tenstorrent cards the server needs `--slots 1`. With
`--requests` and `--mtp`, Augur answers one request at a time. `--score-ids` does not go with
`--mtp`.

## Experts on the card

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

## How the answers are checked

- `zig build test` compares each kind of layer, and small complete models, with a second
  implementation in double precision or with values from one in numpy. Some of these tests use
  rows of the real checkpoint. The drafts are tested against plain decoding.
- `zig build nemo-check -- DIR` runs the released checkpoint on the CPU. It compares the
  size of the stream after every sublayer, the five best scores and the first answer tokens with
  the numpy implementation.
- `--score-ids` gives the log probability of known answers, so two builds or two targets can be
  compared over many tokens. See [token-ids.md](../token-ids.md).

The numpy implementation is our own. It follows the vLLM code that Mistral published for this
model, but nobody ran both on the same tokens yet. That code also rounds some weights and inputs
to 8 bits, and Augur does not, so small differences are expected. Above 2,048 tokens the sparse
attention starts to choose positions. There, only synthetic data checks it against the second
implementation.

## Overlays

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

## Request files

[token-ids.md](../token-ids.md) describes prompts and answers as token ids, and
files with many requests.
