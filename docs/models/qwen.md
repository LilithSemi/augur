# Qwen3.8-Flash-Next

Pass the checkpoint directory as the model. It holds `config.json`,
`tokenizer.json` and the safetensors shards. Augur reads the bf16 weights as they
are. The model runs on the CPU or on [Tenstorrent cards](../targets/tenstorrent.md).

```sh
augur -m DIR -p "Hello" --cluster --threads 16 --temp 0 --mtp --mtp-depth 4
augur serve -m DIR --compute tenstorrent --cards 0,1,2,3 --cluster \
  --kv-cache cpu=bf16 --mtp --mtp-depth 4
```

## Options

| Option | Function |
| ------ | -------- |
| `--effort LEVEL` | `low`, `high`, `max` or `none`. `none` leaves the thinking out. |
| `--mtp`, `--mtp-depth N` | Decode with the drafting head, with 1 to 4 drafts for each pass. It drafts only at temperature 0, and the answer keeps the same ids. A request with another temperature runs without drafts. |
| `--slab N` | Prompt tokens that one pass reads, 32 to 256. The default is 256 on Tenstorrent cards and 32 without them. |
| `--kv-cache cpu=FORMAT` | Format of the attention cache in host memory, `f32` or `bf16`. `bf16` takes half the memory. |
| `--card-hyper on\|off` | Run the hyper connections on the cards while a prompt is read. |
| `--card-delta on\|off` | Run the delta nets there too. This needs four cards and `--card-hyper on`. |
| `--card-delta-write on\|off` | Run the delta nets there also while one chat writes an answer. This needs `--card-delta on` and is on with it. |
| `--card-experts on\|off` | The router and the experts take their inputs from the cards, and the host adds the results while the cards work. This needs `--card-hyper on`. |

The server reads a model only from flags. A config file for several models cannot
load this model yet.

## Layers

The model has 48 layers. Three of four mix the tokens with a delta net, which keeps a
state of a fixed size. Every fourth layer uses sparse attention. Four residual streams
run through all layers, and hyper connections read and write them around each mixer
and each expert block. One layer also looks up word sequences in a large table. Augur
reads the rows of that table from the files as needed.

## What runs where

With `--compute tenstorrent`, each part of a prompt runs here:

| Part | Place while a prompt is read | Place while an answer is written |
| ---- | ---- | ---- |
| Matrix products | cards | cards |
| Experts | cards | cards |
| Hyper connections | cards | host |
| Delta nets | cards | cards, or the host when one pass has rows of several chats |
| Attention scores and values | host | host |
| Word sequence table | host | host |

The last tokens of a prompt, up to 32 of them, use the path for writing. A slab with
the tokens of several conversations keeps its delta nets on the host. So does a chat that
has just written in shared passes: it comes back to the cards with its third pass alone.
