# Benchmarks

The speeds are in tokens per second. "Writing" is the speed of the answer for one user,
without the time to read the prompt. Results with drafts are at temperature 0, because
drafts need it. Other temperatures write slower.
[profiling.md](profiling.md#compare-speeds) says how to compare speeds.

## Tenstorrent QuietBox (Blackhole)

### Qwen3.8-Flash-Next

One user, 8 different questions of each size, 512 answer tokens, 4 drafts, on 2027-01-01.

| Prompt | Reading | First token | Writing |
| ------ | ------- | ----------- | ------- |
| about 30 tokens | | 0.15 s | 83.4 |
| about 900 tokens | 1,052 | 0.87 s | 82.4 |
| about 8,000 tokens | 657 | 12.2 s | 80.3 |

```sh
augur serve -m DIR --compute tenstorrent --cards 0,1,2,3 -t 16 --slots 1 \
  --cluster --kv-cache cpu=bf16 --mtp --mtp-depth 4
```

### Mistral 5 Nano

One user, 8 different questions, 512 answer tokens, 2 drafts, on 2026-12-30.

| Prompt | Reading | Writing |
| ------ | ------- | ------- |
| short | | 41.9 |
| about 6,700 tokens | 207 | 36.5 |

Several users at the same time, short prompts, no drafts, on 2026-12-30:

| Users | Writing, each user | All users together |
| ----- | ------------------ | ------------------ |
| 1 | 36 | 35.5 |
| 4 | 21.7 | 83 |
| 16 | 11.7 | 174 |
| 32 | 7.3 | 214 |

## Ampere Altra M128-26, RTX 5070 (12GB), 512GB DDR4

### Mistral 5 Nano

`--compute nvidia --nemo-resident --expert-math integer`, no drafts. Other programs used
a part of the CPU during these runs.

| Work | Date | Tokens/s |
| ---- | ---- | -------- |
| One user, writing | 2026-12-28 | 63 |
| 296 requests from a file, 16 at a time, 80 threads, `--cluster --dense-quant q8+head`, start and reading included | 2026-12-27 | 127 |
