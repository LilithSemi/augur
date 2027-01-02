# Llama 3.1 on the CPU

Augur runs Llama 3.1 8B Instruct from a safetensors directory or a Q8_0 GGUF file.
For safetensors, keep the shards, index, `config.json`, `generation_config.json` and
`tokenizer.json` in the same directory.

```sh
augur -m ~/models/llama-3.1-8b-instruct -p "Why is the sky blue?"
augur serve -m ~/models/llama-3.1-8b-instruct-q8/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf
augur -m DIR --requests requests.jsonl --seed 1
augur -m DIR -p "What is 2+2?" --temp 0 --profile
```

Use `--compute cpu` or leave the compute option unset. NVIDIA, Tenstorrent and drafting
are unavailable for Llama.

## Options

| Option | Function |
| ------ | -------- |
| `--kv-cache cpu=FORMAT` | Format of the attention cache, `f32` or `bf16`. `bf16` takes half the memory. |
| `--batch-size N`, `--slab N` | Prompt tokens per pass, 1 to 512. The default is 64. If both options are set, `--slab` takes precedence. |
| `--profile` | Print time by phase for a single prompt. |

## What Augur reads

| Part | Support |
| ---- | ------- |
| Architectures | `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen3ForCausalLM`, GGUF `llama` and `qwen3` |
| Attention | grouped query attention, rope, optional query and key norms, optional q, k, v and o biases |
| Rope | plain, and `llama3` scaling with its low and high factors. GGUF files with `rope_freqs.weight` work too. |
| Head | a separate head, or tied to the embedding |
| Weight types | bf16, f32 and q8_0 are tested with this model code. Other types of the shared matrix code, such as f16 and q4_k, are not tested here. |
| Tokenizer | Llama 3 byte pair encoding, from `tokenizer.json` or from the GGUF vocabulary |
| Chat template | the Llama 3.1 template, with the fixed date `26 Jul 2024`. The template of the checkpoint has the same date, so the prompt is the same. |

Augur reads a GGUF file of arch `llama` with the row order that llama.cpp writes. That
order pairs the neighbours for rope, and Augur uses the same pairing. It does not copy the
weights.

An unknown key in `config.json` gives an error that names the key, because it can change
the result. These give an error too: a sliding window shorter than the context, a
`quantization_config`, a `hidden_act` other than `silu`, `mlp_bias`, a partial rotary
factor, other rope types, and tool calls in the chat template.

## Checking the 8B Instruct checkpoint

The reference in `lib/augur/testdata/llama31_8b_ref.json` comes from Hugging Face
Transformers with the original bf16 weights loaded as f32. It covers a 6-token completion,
a 47-token chat and a 512-token prompt. The chat ends after three tokens including the
stop token. The other two cases each check 20 tokens.

For safetensors, `llama-check` compares the RMS and first eight components of the last
position at each recorded layer, the scores of the ten leading tokens and all 43 greedy
choices. The last recorded vector follows the final normalization. For the quantized
checkpoint, `--greedy-only` checks token choices without requiring f32 activations.

```sh
zig build llama-check -Doptimize=ReleaseFast
ref=lib/augur/testdata/llama31_8b_ref.json
./zig-out/bin/llama-check ~/models/llama-3.1-8b-instruct --ref "$ref"
./zig-out/bin/llama-check ~/models/llama-3.1-8b-instruct-q8/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf --ref "$ref" --greedy-only
```

The tokenizer check compared 199 strings with Hugging Face `tokenizers`. A smaller fixture
runs in `zig build test`. The Qwen3 and Mistral layouts have only been tested on tiny models.

## Known limits

- Only byte pair tokenizers of the Llama 3 kind are tested. Checkpoints with a
  SentencePiece vocabulary, such as Llama 2, the llama2.c TinyStories models and early
  Mistral, do not work yet.

- Prompts of several chats and blocks of one chat share one code path. A pass that writes one
  token uses one work item for each key and value head, so a long context does not use all
  workers yet.
- f16 weights have no fast matrix path. They are correct and slower than bf16.
- Every matrix product goes through the shared matrix code. Four things read the weights
  directly: the embedding row, the norm vectors, the biases and the rope factors. The
  attention scores, softmax, rope and the activation are not matrix products and run in the
  model code.
- The stop ids come from `generation_config.json`, or from the GGUF keys.
