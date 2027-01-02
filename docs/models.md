# Models

| Model | Files | CPU | NVIDIA | Tenstorrent | Drafting head |
| ----- | ----- | --- | ------ | ----------- | ------------- |
| [GLM-5.3 Flash](models/glm.md) | GGUF | yes | yes | no | `--speculate` |
| [Mistral 5 Nano](models/mistral5.md) | safetensors | yes | yes | yes | `--mtp` |
| [DeepSeek V4.1 Flash](models/deepseek.md) | GGUF | yes | no | no | no |
| [Qwen3.8-Flash-Next](models/qwen.md) | safetensors | yes | no | yes | `--mtp` |
| [Llama 3.1 and other dense decoders](models/llama.md) | safetensors, GGUF | yes | no | no | no |

`-m` takes the first shard of a GGUF checkpoint, or the directory of a safetensors
checkpoint. Augur finds the kind of model from the files.

The first four are mixture of experts models. They have many experts in each layer, and a
token uses only a few of them. Thus the checkpoint can be much larger than the memory of
a card, and the memory of the host holds the rest.

## Drafts

With `--mtp`, a small head proposes the next tokens, and one pass of the model checks all of
them. This works at every temperature. The sampler of the request draws each token from the
scores of the model, in order and with one random number for each token, as it does without
drafts. A draft stays when the sampler draws the same token. Thus the answers have the same
distribution as without drafts, and equal scores and an equal seed give an equal answer.

The scores of a pass with one token and of a pass with several tokens can differ in the last
bits, because the hardware rounds in another order. Then an answer can take another path after
some tokens, also with the same seed. The number of drafts depends on running times, so two runs
with drafts can differ in this way too. This is also true at temperature 0.

Augur chooses the number of drafts for each pass, up to `--mtp-depth`. It compares the time of
one more token in a pass, and of one more draft, with the chance that the draft is right. Both
come from the last passes. At a high temperature drafts are wrong more often, so an answer takes
fewer of them and gains less speed.

## Sampling defaults

Each model starts with the values that its maker recommends. `--temp`, `--top-k`,
`--top-p`, `--min-p` and `--effort` change them, and `--seed` makes an answer
repeatable.
