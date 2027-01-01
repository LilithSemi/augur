# Serving

`augur serve` answers OpenAI and Anthropic requests. The default address is
`127.0.0.1:8080`:

```sh
augur serve 127.0.0.1:8080 -m "$MODEL" --slots 3
```

| Path | Answer |
| ---- | ------ |
| `POST /v1/chat/completions` | OpenAI chat, as a stream or as one response |
| `POST /v1/messages` | Anthropic messages, as a stream or as one response |
| `POST /v1/messages/count_tokens` | The number of tokens of a prompt |
| `GET /v1/models` | The models of this server |
| `GET /health` | 200 while the server takes requests |
| `GET /metrics`, `GET /metrics.json` | See [monitoring.md](monitoring.md) |

`--slots` sets how many conversations stay in memory. A request that goes on from
one of them reads only its new tokens. The server has no access control, so do not
expose the address to the public.

## Startup calibration

The HTTP server warms up before it opens the listening socket. It replays
a short private prompt and compares the single-token and batch kernels for
one reply. The first pass through each path primes caches. The median of
three more passes determines the initial choice. The single-token path must
win by over 5% and agree on the top token. Disagreement keeps the batch path.
The server probes the other path every 32 single-reply steps and updates its
timings as load changes. Concurrent replies still use the batched kernels.
Use `--no-warmup` to skip calibration and retain batch execution.

For command-line generation, add `--warmup` to prime the selected backend.
With `--adaptive-draft` and a window of at least four positions, Augur
also measures the draft head, single-token decode and paired verification.
These timings initialize the verification policy. The actual conversation
supplies the acceptance statistics. Warmup uses a separate sampler and
resets model state before reading the prompt. It adds startup time and
does not visit every expert.

## Several models

`augur serve --config FILE` serves the models of a ZON file on one address.
[`examples/fleet.zon`](../examples/fleet.zon) shows the settings:

```zig
.{
    .listen = "127.0.0.1:8080",
    .default_model = "nemo",
    .gpus = .{.{ .device = 0, .memory_gib = 12, .reserve_gib = 1 }},
    .models = .{
        .{
            .name = "nemo",
            .path = "/models/mistral-5-nano",
            .context = 8192,
            .gpu = .{ .device = 0 },
            .options = .{ .nemo_resident = true, .dense_quant = .q8, .expert_math = .integer },
        },
        .{ .name = "glm", .path = "/models/GLM-5.3-Flash-UD-IQ4_XS-00001-of-00005.gguf", .slots = 3 },
    },
}
```

A request selects its model with the `model` field. The default model answers a
request without that field. An unknown name gets status 404 with the error type
`model_not_found`. A server with one model accepts every name.

All models load at startup and share the worker threads. One thread runs the
passes of all models. While several models have work, each gets the same share of
the time, however long its passes are. `weight` changes that: a model with weight 2
gets twice the time of a model with weight 1. A model that was idle has no claim to
the time it did not use, and a model that is alone gets all of it. A pass is never
interrupted, so the first token can wait for one pass of another model.

A model with a `gpu` block uses that device, a model without one runs on the
CPU. `share` is the part of its memory that the model may use: a percentage, a size in
GiB, or by default what the model needs. Two models on one device need `memory_gib`, because the driver does not report
the memory. The memory need includes an estimate of 0.5 GiB per model for the
driver, the kernels and the activations. A model with a share below its need puts a
part of its matrices on the device. With `.too_small = .refuse`, startup stops
instead. `nemo_resident` needs all of its memory.

The file replaces the options for one model, and the two cannot be combined.
The sampling defaults (`--temp`, `--top-k`, `--top-p`, `--min-p`, `--seed`)
and `--no-warmup` stay on the command line and apply to all models. Without them each
model uses the values that its maker recommends. For Mistral 5 Nano those are
temperature 1.0, top-p 1.0, min-p 0.005 and the thinking effort `high`.

## Taking turns on a GPU

Models whose shares fit together stay on the GPU together. Otherwise they take turns,
and `when_full` says what a request does while other models hold the device:

- `.{ .queue = .{ .max_wait_s = 120 } }`, the default: the request waits. The models
  in its way keep answering until they are idle. After `max_wait_s` they take no new
  request, finish their replies, and the swap runs.
- `.reject`: the request gets status 503 with a `Retry-After` header, until the
  models in its way have no reply. The next request then starts the swap.

A swap never stops a reply. A model stays for at least `min_hold_s` of its GPU, 30
seconds by default. No model runs while another one moves. If a model cannot be
placed, it runs on the CPU until the server is started again, and the log says why.

With `nemo_resident` the conversations live on the GPU, so the model reads them again
after a swap. The usage of a request reports those tokens as cached. `/metrics` counts
them under `source="reread"`. Other models keep their conversations.

## Stopping

SIGINT or SIGTERM lets the running replies end within `stop_timeout_s`, or
`--stop-timeout` without a config file. The default is 10 seconds. New requests get
status 503 with a `Retry-After` header, and so does `GET /health`. When the time is
up, a reply without streaming gets status 503, and a stream ends with an error event
of its dialect. The models are then closed and the exit code is 0.

A second signal does not wait for the replies. The exit code is then 130. The pass
that runs always ends first, which can take seconds with a large model on the CPU. A
third signal kills the process.

Before the server listens, a signal ends the process at once. All of this also holds
for a server with one model that was started with flags.

## Limits

Startup refuses `load = .on_demand`, `unload_after_s`, `limit = .soft` and the
`when_full` value `.roll_in`, which this version does not have.
