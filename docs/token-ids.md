# Token ids and request files

These options take and give token ids, without a tokenizer or a chat template.
They are for evaluation and for training programs.

## One prompt

`--prompt-ids FILE` gives the prompt as ids (decimal numbers split by white
space or commas, or a JSON array). No BOS is added, no tokenizer runs and
`--chat` is rejected. The answer samples from the full softmax at `--temp`
(default 1.0, `--temp 0` is greedy) with a xoshiro generator started from
`--seed` (default 0), so a seed repeats exactly. Generation stops at the
EOS id 2, which stays in the list, or at `-n` tokens, and the prompt plus
the answer holds at most 4096 ids. `--emit-ids` prints the answer ids as a
JSON array on the last line of stdout, `--ids-out FILE` writes it to a
file, and `--logprobs` adds the natural log probability of each id.

## Request files

`--requests FILE` (`-` for stdin) answers JSON lines of `id`,
`prompt_token_ids`, `max_tokens`, `seed` and `temperature` with one model
load, and writes `id`, `response_token_ids` and `logprobs` lines to
`--responses FILE` or stdout. Requests with the same prompt as the next
line share one prefill. A row without a `seed` is an
error naming its id, unless `--seed N` is given, which seeds each such row with
N plus its row index. A row with `min_p` leaves out the tokens less likely than that
share of the best one, and `--min-p` sets it for the rows that do not. It is off by
default. `logprobs` stay those of the full softmax, and `sampled_logprobs` then has
them among the tokens that were left. Extra fields in a row are ignored. Each serial row prints a
timing line on stderr.

## Shared passes

Use `--slots 8` through `--slots 16` with resident Nemo to batch request
files. Equal prompts share a prefill, and a start that the next prompts have in
common is read once. Finished rows flush in completion
order with their id, a log probability per generated token and a
`finish_reason`. Keep the prompt and answer within 8192 tokens per row.
The server shares a pass when at least eight resident Nemo chats are ready.
Below that width it takes the oldest waiting chat. Request files always share a
pass, so an answer does not depend on the other rows. A request that exceeds the
context gets a warning on stderr and its answer is limited to the space left.
A lone greedy chat can still draft. `/metrics.json` reports the number of
completed shared passes in `decode.shared_passes`. The arrays `decode.passes_by_width`
and `decode.ns_by_width` count passes and elapsed nanoseconds by row count up to 16.

These numbers are for Mistral 5 Nano. `--score-ids FILE` takes the same rows with
`response_token_ids` in each one. The answer is the log probability of each of those
ids, and nothing is sampled.

## Thinking limit

`--max-thinking-tokens N` closes an open thought after N new tokens.
Zero closes it immediately. The default is unlimited. A model's
`max_thinking_tokens` in fleet config overrides the flag, and the same
field in a request row or OpenAI chat overrides both. A forced close
takes no random draw. Request files report its first zero-based
`forced_index` or null and keep the model's log probability for that token.
An integer OpenAI `seed` restarts sampling for that request, even on a reused connection. Omit it or use null for the server's stream.
