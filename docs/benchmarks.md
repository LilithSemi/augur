# Benchmarks

The speeds are in tokens per second. "Writing" is the speed of the answer for one user,
without the time to read the prompt. The temperature is 0 where a table does not name one.
[profiling.md](profiling.md#compare-speeds) says how to compare speeds.

## Tenstorrent QuietBox (Blackhole)

### Qwen3.8-Flash-Next

One user, 8 different questions of each size, 512 answer tokens, 4 drafts, the mean of two
runs on 2027-01-01. Temperature 0.6 has one run.

| Prompt | Reading | First token | Writing | Writing, temperature 0.6 |
| ------ | ------- | ----------- | ------- | ------------------------ |
| about 30 tokens | | 0.36 s | 82.6 | 74.9 |
| about 900 tokens | 1,103 | 0.83 s | 81.5 | 73.2 |
| about 8,000 tokens | 664 | 12.1 s | 76.4 | |

The word sequence table stays in the checkpoint file. Writing is slower while its pages are not
in memory yet: 52 to 59 for the first questions after another model had filled the memory.

```sh
augur serve -m DIR --compute tenstorrent --cards 0,1,2,3 -t 16 --slots 1 \
  --cluster --kv-cache cpu=bf16 --mtp --mtp-depth 4
```

### Mistral 5 Nano

One user, 8 different questions of each size, 384 answer tokens, on 2027-01-01. The longest
prompts are 4 questions with 256 answer tokens.

| Prompt | Reading | First token | Writing, 2 drafts | 2 drafts, temperature 0.6 | No drafts |
| ------ | ------- | ----------- | ----------------- | ------------------------- | --------- |
| about 40 tokens | | 0.16 s | 86.8 | 83.9 | 68.2 |
| about 870 tokens | 813 | 1.07 s | 93.7 | 91.9 | 66.9 |
| about 7,900 tokens | 622 | 12.7 s | 80.7 | | |

```sh
augur serve -m DIR --compute tenstorrent --cards 0,1,2,3 -t 16 --slots 1 \
  --cluster --mtp --mtp-depth 2
```

Several users at the same time, short prompts, no drafts, 384 answer tokens, on 2027-01-01.
`--slots` is the number of users. The last column includes the time to read the prompts.

| Users | First token | Writing, each user | All users together |
| ----- | ----------- | ------------------ | ------------------ |
| 1 | 0.17 s | 68.2 | 66.4 |
| 4 | 0.55 s | 42.4 | 160 |
| 16 | 1.51 s | 19.4 | 288 |
| 32 | 2.88 s | 11.6 | 340 |

## Ampere Altra M128-26, RTX 5070 (12GB), 512GB DDR4

### Mistral 5 Nano

One user, 6 different questions of each size, 384 answer tokens, no drafts, on 2027-01-01.
Another program used about 57 of the 128 cores during these runs.

| Prompt | Reading | First token | Writing |
| ------ | ------- | ----------- | ------- |
| about 40 tokens | | 0.29 s | 63.3 |
| about 890 tokens | 276 | 3.2 s | 63.0 |

```sh
augur serve -m DIR --compute nvidia --nemo-resident --dense-quant q8+head \
  --expert-math integer --expert-load ram -t 80 --cluster --slots 1
```

Many requests, also with a part of the CPU in use by other programs:

| Work | Date | Tokens/s |
| ---- | ---- | -------- |
| 296 requests from a file, 16 at a time, 80 threads, `--cluster --dense-quant q8+head`, start and reading included | 2026-12-27 | 127 |

### DeepSeek V4.1 Flash

CPU only, the card is not used. Maya-XS IQ1_S checkpoint, 256 answer tokens, on 2027-01-01.
Other programs also used the CPU during these runs (load average 30 to 80).

One user, the middle of 3 or 4 different questions of each size:

| Prompt | Reading | First token | Writing |
| ------ | ------- | ----------- | ------- |
| about 55 tokens | | 6.6 s | 3.1 |
| about 890 tokens | 26 | 34 s | 4.4 |

Four users, short prompts, the middle of 3 runs:

| Users | First token | Tokens/s each | Tokens/s total |
| ----- | ----------- | ------------- | -------------- |
| 4 | 9.4 s | 2.6 | 9.5 |

```sh
augur serve MODEL.gguf --compute cpu -t 64 --slots 1
```
