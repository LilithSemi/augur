# Getting started

## Build

Augur builds with Zig 0.17. The Nix dev shell gives the right version:

```sh
nix develop
zig build -Doptimize=ReleaseFast
```

The binary is `zig-out/bin/augur`. Zig fetches Vulcan, Anvil and the card drivers, so
you do not need other checkouts. Use `-Dcpu` and `-Dtarget` to build for another
machine.

## Ask one question

```sh
augur -m "$MODEL" -p "Why is the sky blue?"
```

`$MODEL` is a checkpoint. See [models.md](models.md) for the files that each model
needs.

## Chat

Without a prompt, a terminal starts a chat:

```sh
augur -m "$MODEL"
```

`--system-prompt` sets the system message, and `--effort` sets how long the model
thinks.

## Serve

```sh
augur serve -m "$MODEL"
```

This answers OpenAI and Anthropic requests at `127.0.0.1:8080`. See
[serving.md](serving.md).

## Pick the hardware

`augur --list-devices` prints the devices. `--compute` selects one: `auto`, `cpu`,
`nvidia` or `tenstorrent`. See [targets.md](targets.md).

`augur --help` prints the common options, and `augur --help-all` prints every option.

## Test

```sh
zig build test                            # all tests that need no model
zig build test -Dtest-filter="some name"  # only the tests with this text in the name
zig build test-gpu                        # the tests that need an NVIDIA card
nix fmt                                   # format the tree
nix flake check                           # the build, the tests and the format
```

The tests carry their data in the source, so they need no checkpoint.
