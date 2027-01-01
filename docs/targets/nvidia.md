# NVIDIA cards

`--compute nvidia` runs the dense part of a model on a card. The routed experts
stay on the CPU by default, and both work at the same time. The model pages say
which parts go on the card: [GLM-5.3 Flash](../models/glm.md) and
[Mistral 5 Nano](../models/mistral5.md).

## How the work is split

Anvil schedules the selected experts on its native worker pool while the
calling thread submits shared expert projections to NVIDIA. On AArch64
with dot product support, the compute context owns the CPU JIT kernels.
F32, Q8_0 and unpacked IQ3_S go through Vulcan IR and the host optimization
pipeline. Packed IQ3_S, IQ4_XS and Q6_K use Vulcan's AArch64 instruction
encoders and executable buffers directly. Other CPU targets retain the Zig
row kernels. The AArch64 JIT also quantizes Q8 input vectors.

## Kernel cache

On Linux, pass `--kernel-cache "$HOME/.cache/augur/kernels"` to reuse compiled
AArch64 and NVIDIA code across processes. Use a trusted directory owned by
your account with mode 0700. Augur creates it if missing. Anyone who can
replace these files can supply executable code. The cache is off by default.

Anvil keys entries by executable identity, Vulcan IR, calling convention
and CPU microarchitecture or GPU name. It checks each payload before use
and replaces damaged entries atomically after recompiling. Each session
still creates its own buffers and uploads its GPU code. Directly encoded
CPU kernels are cheap to regenerate and bypass the disk cache. The exit
summary counts hits, misses and successful writes. To reclaim space after
rebuilding, remove the dedicated cache directory. No model weights or
conversation state are stored there.

Anvil keeps up to 16 compiled NVIDIA kernels in a 1 MiB device buffer
per session. Once a device transfer has established staging memory, the
first launch of each kernel uploads its code through the copy engine.
Later launches reuse that code. If staging, device memory or a free slot
is unavailable, Anvil submits the code from host memory.

## Input upload

For Q8, Q6_K, IQ4_XS and NVFP4 projections on NVIDIA, Augur submits the
activation upload with the kernel. Anvil places aligned inputs up to 32 KiB in the
same command buffer as a resident kernel and orders the upload before
dispatch. Larger inputs and nonresident programs use a separate transfer.

## NVFP4 projections

On SM120, `--nvfp4` opts into lossy conversion of eligible NVIDIA Q8_0
projections. Augur packs weights once per compute context and packs each
input vector at dispatch. Vulcan emits block-scaled E2M1 Tensor Core
instructions with FP32 accumulation. This path accepts widths of 1536,
2048, 4096, 8192 and 16384 with complete 64-row output groups. During paired verification,
alternating Tensor Core columns process the two input vectors using the
same weights and separate activation scales. CPU experts and the
GGUF files are unchanged. The same flag works with `src/bench_decode.zig`.
Compare generated answers as well as speed because quantization can change
the routing decisions and output tokens.
