# Targets

`--compute` selects the target. `auto` is the default, and `augur --list-devices` prints
the devices of the host.

| Target | Option | What runs there |
| ------ | ------ | --------------- |
| [CPU](targets/cpu.md) | `--compute cpu` | Everything. |
| [NVIDIA](targets/nvidia.md) | `--compute nvidia` | The dense layers. The experts stay on the CPU, or the most used ones go on the card. |
| [Tenstorrent](targets/tenstorrent.md) | `--compute tenstorrent` | The matrices and all experts, and for Qwen also most of the work that reads a prompt. |

[models.md](models.md) says which model runs on which target.

## CPU

AArch64 with dot product support has the most kernels: Vulcan compiles them for the host
when Augur starts. Other CPUs use the kernels in Zig. Build with `-Dcpu` for the exact CPU
of the host, because the Zig kernels use the vector instructions that the build allows.

## Hosts with several memory nodes

Most hosts read the experts from the memory of the host, so the speed of that memory is
often the limit. On a host with several memory nodes, read
[targets/cpu.md](targets/cpu.md) first.
