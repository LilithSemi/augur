# augur

Inference engine in pure Zig.

Augur runs dense and mixture of experts models on one machine. It uses the CPU and the cards
together, so a model can be larger than the memory of the cards. It compiles its own
kernels with [Vulcan](https://git.lilithsemi.com/LilithSemi/vulcan) and runs them with
[Anvil](https://git.lilithsemi.com/LilithSemi/anvil), without LLVM, CUDA or TT-Metal.

| Model | Files | CPU | NVIDIA | Tenstorrent |
| ----- | ----- | --- | ------ | ----------- |
| [GLM-5.3 Flash](docs/models/glm.md) | GGUF | yes | yes | no |
| [Mistral 5 Nano](docs/models/mistral5.md) | safetensors | yes | yes | yes |
| [DeepSeek V4.1 Flash](docs/models/deepseek.md) | GGUF | yes | no | no |
| [Qwen3.8-Flash-Next](docs/models/qwen.md) | safetensors | yes | no | yes |
| [Llama 3.1 and other dense decoders](docs/models/llama.md) | safetensors, GGUF | yes | no | no |

## Quick start

```sh
nix develop
zig build -Doptimize=ReleaseFast

./zig-out/bin/augur -m "$MODEL" -p "Why is the sky blue?"  # one answer
./zig-out/bin/augur -m "$MODEL"                            # a chat
./zig-out/bin/augur serve -m "$MODEL"                      # an API at 127.0.0.1:8080
```

`$MODEL` is the first GGUF shard or the directory of a safetensors checkpoint. The server
answers OpenAI and Anthropic requests. `--compute nvidia` or `--compute tenstorrent`
selects the cards, and `augur --help` prints the common options. See
[docs/getting-started.md](docs/getting-started.md).

## Documentation

- [docs/README.md](docs/README.md) - the index of every page
- [docs/getting-started.md](docs/getting-started.md) - build, ask, chat, serve and test
- [docs/architecture.md](docs/architecture.md) - the libraries, the kernels and a pass
- [docs/models.md](docs/models.md) - the models, their files and options
- [docs/targets.md](docs/targets.md) - the CPU, NVIDIA cards and Tenstorrent cards
- [docs/serving.md](docs/serving.md) - the API and several models on one address
- [docs/monitoring.md](docs/monitoring.md) - the metrics and the token counts
- [docs/benchmarks.md](docs/benchmarks.md) - the results on each machine
- [docs/profiling.md](docs/profiling.md) - how to find where the time goes, and how to compare speed

## License

See [LICENSE](LICENSE).
