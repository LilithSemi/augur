# Monitoring

`GET /metrics` returns the Prometheus text format. `GET /metrics.json` returns
the state of each slot as JSON, in the shape `{"models":[...]}` with one entry per
model. A server with one model uses the same shape. The endpoints have no access
control, and they use the address of the API. Do not expose that address to the
public.

## Prometheus

```yaml
scrape_configs:
  - job_name: augur
    static_configs:
      - targets: ["127.0.0.1:8080"]
```

| Metric | Type | Meaning |
|---|---|---|
| `augur_input_tokens_total{source}` | counter | Prompt tokens. `computed` tokens were read by the model, `cached` tokens were already in a slot. `reread` tokens were in a slot until a swap, and the model read them again |
| `augur_output_tokens_total` | counter | Generated tokens, reasoning included |
| `augur_prompt_cache_requests_total{result}` | counter | Prompts with a cache `hit` or `miss` |
| `augur_requests_total{outcome}` | counter | Requests that ended with `stop`, `length`, `stop_sequence`, `cancelled`, `rejected` or `failed` |
| `augur_time_to_first_token_seconds` | histogram | Arrival to first token, the wait for a slot included |
| `augur_request_duration_seconds` | histogram | Arrival to the end of the reply |
| `augur_decode_seconds_total` | counter | Time in generation passes |
| `augur_requests_waiting` | gauge | Requests that wait for a slot or for the GPU |
| `augur_slots{state}` | gauge | Slots that are `idle`, `reading` or `decoding` |
| `augur_context_window_tokens` | gauge | Positions for one conversation |
| `augur_model_loaded{placement}` | gauge | 1 for the current placement of the model, `gpu`, `partial`, `cpu` or `unloaded`, and 0 for the others |
| `augur_gpu_memory_bytes{device}` | gauge | Memory that the buffers of the model take on the device |
| `augur_model_swaps_total` | counter | Times the model was placed on a GPU in the room of another one |

Each metric has a `model` label. The counters start at zero when the server
starts.

## Queries

Useful queries for Grafana:

```promql
# Output tokens per second
sum(rate(augur_output_tokens_total[5m]))

# Part of the input tokens that came from the cache
sum(rate(augur_input_tokens_total{source="cached"}[1h])) / sum(rate(augur_input_tokens_total[1h]))

# 95th percentile of the time to the first token
histogram_quantile(0.95, sum by (le) (rate(augur_time_to_first_token_seconds_bucket[5m])))

# Revenue of 30 days, at example prices per million tokens
(
  0.50 * sum(increase(augur_input_tokens_total{source="computed"}[30d]))
  + 0.05 * sum(increase(augur_input_tokens_total{source="cached"}[30d]))
  + 1.50 * sum(increase(augur_output_tokens_total[30d]))
) / 1e6
```

The totals cover all clients together. Prometheus estimates increases between
scrapes and can miss the tokens before a restart. Use these numbers to set
prices and to plan capacity. Bill a customer from the usage of each request.

## Token counts of a reply

Each reply reports its own token counts:

- `/v1/chat/completions`: `usage.prompt_tokens` includes the cached tokens, and
  `usage.prompt_tokens_details.cached_tokens` gives their number.
  `usage.completion_tokens_details.reasoning_tokens` gives the tokens of the
  thought, which `usage.completion_tokens` includes. A stream sends
  `usage` in its last chunk when the request sets
  `"stream_options": {"include_usage": true}`.
- `/v1/messages`: `usage.input_tokens` does not include the cached tokens.
  `usage.cache_read_input_tokens` gives their number. A stream sends both in
  `message_start` and the output tokens in `message_delta`.

A client that disconnects from a stream does not receive the final counts. The
metrics include the tokens of that request.
