# Documentation

Augur runs dense and mixture of experts models on one machine. These pages describe how to
run it, the models, and the hardware that it uses.

- [getting-started.md](getting-started.md) - build, ask, chat, serve and test.
- [architecture.md](architecture.md) - the libraries, the kernels and a pass.

## Models

- [models.md](models.md) - the models, their files and the targets that they run on.
- [models/glm.md](models/glm.md) - GLM-5.3 Flash on the CPU and an NVIDIA card.
- [models/mistral5.md](models/mistral5.md) - Mistral 5 Nano on NVIDIA and Tenstorrent
  cards, its experts and its overlays.
- [models/deepseek.md](models/deepseek.md) - DeepSeek V4.1 Flash on the CPU.
- [models/qwen.md](models/qwen.md) - Qwen3.8-Flash-Next on the CPU and on Tenstorrent
  cards.
- [models/llama.md](models/llama.md) - Llama 3.1 on the CPU, with safetensors or GGUF.

## Targets

- [targets.md](targets.md) - what runs on the CPU and on each kind of card.
- [targets/cpu.md](targets/cpu.md) - threads, memory nodes and the place of the weights.
- [targets/nvidia.md](targets/nvidia.md) - the work on an NVIDIA card and the kernel cache.
- [targets/tenstorrent.md](targets/tenstorrent.md) - Blackhole cards, their clock and their errors.

## Server

- [serving.md](serving.md) - the API, several models on one address and GPU turns.
- [monitoring.md](monitoring.md) - the metrics and the token counts.
- [token-ids.md](token-ids.md) - prompts as token ids and files with many requests.

## Speed

- [benchmarks.md](benchmarks.md) - the results on each machine.
- [profiling.md](profiling.md) - how to read the reports, sample the CPU and compare two
  builds or two settings.

## Where to start

| You want to | Read |
| ----------- | ---- |
| Run a first model | [getting-started.md](getting-started.md) |
| Serve a model to other programs | [serving.md](serving.md) |
| Serve several models with one GPU | [serving.md](serving.md#taking-turns-on-a-gpu) |
| Get more speed from a machine with several memory nodes | [targets/cpu.md](targets/cpu.md) |
| Use Tenstorrent cards | [targets/tenstorrent.md](targets/tenstorrent.md), then [models/qwen.md](models/qwen.md) |
| Find out where the time goes | [profiling.md](profiling.md) |
| Change the code | [architecture.md](architecture.md) |
