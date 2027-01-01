# DeepSeek V4.1 Flash

Pass the first GGUF shard of a DeepSeek-V4.1-Flash-1214 checkpoint as the model. The
one shot prompt, the terminal chat, the server and a config file all accept it, with
tools and reasoning. `--effort` sets the thinking budget: `low` is 50, `high` is 75 and
`max` is 100. The default is `high`, with temperature 1.0 and top-p 1.0.

Support is new. The model runs on the CPU only and reads a prompt one token at a
time. On a busy machine with 128 cores it writes about two or three tokens per second.
`--pack-experts` unpacks most experts into memory at startup, which takes about
140 GiB more. Its kernel is four times as fast on one core, but the gain on a whole
token is not shown yet. `--profile` prints the time of each part. Images and the
drafting model are not supported. The word sequence tables are read from the files as
needed, about 160 GB that do not have to fit in memory.
