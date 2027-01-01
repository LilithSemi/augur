# Architecture

Augur is a set of Zig libraries with a thin program on top. The code that compiles and
runs kernels is in two other projects:

```mermaid
flowchart TD
    cli["src/<br>the augur program"] --> serve["augur-serve<br>OpenAI and Anthropic API"]
    cli --> fleet["augur-fleet<br>several models, GPU turns"]
    serve --> chat["augur-chat<br>templates, tools, stops"]
    fleet --> engine["augur<br>models and kernels"]
    chat --> tok["augur-tokenizer"]
    engine --> weights["augur-weights<br>GGUF and safetensors"]
    engine --> anvil["Anvil<br>runs kernels on devices"]
    anvil --> vulcan["Vulcan<br>compiles kernels"]
    anvil --> devices["CPU, NVIDIA,<br>Tenstorrent"]
```

## Libraries

| Path | Contents |
| ---- | -------- |
| `src/` | The command line, the terminal chat and the start of each model. |
| `lib/augur/` | The models, the matrix kernels, the worker pool and the link to the devices. `lib/augur/qwen/` holds all of Qwen. |
| `lib/augur-weights/` | The checkpoint reader for GGUF and safetensors, and the number formats. |
| `lib/augur-tokenizer/` | The tokenizers and their rules for splitting text. |
| `lib/augur-chat/` | The chat templates, the tool calls, the stop rules and the stream of a reply. |
| `lib/augur-serve/` | The HTTP API, the config file and the metrics. |
| `lib/augur-fleet/` | The scheduler for several models, and the swaps on a GPU. |

## Kernels

[Vulcan](https://git.lilithsemi.com/LilithSemi/vulcan) makes machine code from a small
IR, for the CPU, for NVIDIA cards and for the tiles of Tenstorrent cards. It does not use
LLVM or CUDA. [Anvil](https://git.lilithsemi.com/LilithSemi/anvil) loads that code, moves
the data and keeps the order of the work. Some CPU kernels are Zig code.

## A pass

One pass runs a batch of token rows through all layers. While a prompt is read, the rows
are tokens of one prompt. While answers are written, the rows belong to several
conversations, or to drafts of one conversation.

Each conversation has a slot. The slot owns the attention cache and the states of the
layers, so a follow-up question reads only its new tokens.
