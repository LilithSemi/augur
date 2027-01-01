# Tenstorrent cards

`--compute tenstorrent` runs [Qwen3.8-Flash-Next](../models/qwen.md) and
[Mistral 5 Nano](../models/mistral5.md) on Blackhole p150a cards. Augur writes its own
programs for the tiles with Vulcan. It does not use TT-Metal.

## Requirements

- Linux with the tt-kmd 2.7.0 driver, see
  [tenstorrent.zig](https://git.lilithsemi.com/LilithSemi/tenstorrent.zig)
- Read and write access to `/dev/tenstorrent/*`
- No other program on the same cards

## Options

| Option | Function |
| ------ | -------- |
| `--cards LIST` | The card numbers, such as `0,1,2,3`. The default is every card that opens. |
| `--card-clock MODE` | `auto`, `full` or `low`. `auto` uses the full clock while a request runs. A server goes back to the low clock after some seconds without work. |

The setup lines say how much card memory the model takes, and which parts stay on the
host because the cards have no room for them. Augur stops with an error when the cards
cannot hold the matrices.

## Cards and rows

A matrix is split over the cards for short passes. For the long passes that read a
prompt, each card holds a copy of the matrix and takes a part of the rows. An expert is
on one card. Inputs and results go through host memory. The Ethernet links between the
cards are not used.

## When a card hangs

A tile waits only for a limited time, and Augur then reports the tile and the step. The
programs of the other cards stop too. If the next start says that a card may need a
reset, stop every program that uses the cards, then reset all of them together with
`tt-smi -r`.
