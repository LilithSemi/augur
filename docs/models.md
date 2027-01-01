# Models

| Model | Files | CPU | NVIDIA | Tenstorrent | Drafting head |
| ----- | ----- | --- | ------ | ----------- | ------------- |
| [GLM-5.3 Flash](models/glm.md) | GGUF | yes | yes | no | `--speculate` |
| [Mistral 5 Nano](models/mistral5.md) | safetensors | yes | yes | yes | `--mtp` |
| [DeepSeek V4.1 Flash](models/deepseek.md) | GGUF | yes | no | no | no |
| [Qwen3.8-Flash-Next](models/qwen.md) | safetensors | yes | no | yes | `--mtp` |

`-m` takes the first shard of a GGUF checkpoint, or the directory of a safetensors
checkpoint. Augur finds the kind of model from the files.

All four are mixture of experts models. They have many experts in each layer, and a
token uses only a few of them. Thus the checkpoint can be much larger than the memory of
a card, and the memory of the host holds the rest.

`--mtp` drafts only at temperature 0.

## Sampling defaults

Each model starts with the values that its maker recommends. `--temp`, `--top-k`,
`--top-p`, `--min-p` and `--effort` change them, and `--seed` makes an answer
repeatable.
