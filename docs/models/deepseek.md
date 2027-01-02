# DeepSeek V4.1 Flash

Pass the first GGUF shard of a DeepSeek-V4.1-Flash-1214 checkpoint as the model. The
one shot prompt, the terminal chat, the server and a config file all accept it, with
tools and reasoning. `--effort` sets the thinking budget: `low` is 50, `high` is 75 and
`max` is 100. The default is `high`, with temperature 1.0 and top-p 1.0.

The model runs on the CPU only. Images and the drafting model are not supported. The word
sequence tables are read from the files as needed, about 160 GB that do not have to fit in
memory.

## Reading a prompt

A pass reads a block of 256 prompt tokens, and the answer does not depend on the size of
the block. `-b N` or `batch_size` in a config file changes it, up to 4,096. A larger block
shares each expert between more tokens, but it takes about 1 MiB per token, and a server
writes nothing for other chats while it reads a block. Chats that write at the same time
share a pass.

On a busy machine with 128 Neoverse N1 cores and 64 threads, the IQ1_S checkpoint reads 12
to 20 prompt tokens per second and writes two to five. The first prompts are slower,
because the experts come from the disk.

`--profile` prints the time of each part, for the prompt and for the answer.

## Formats of the experts

The experts have fast kernels for Q8_0, Q6_K, Q4_K, IQ2_XXS and IQ1_S, and the three
matrices of an expert can have different formats, as in Q4_K_M files. Other formats work,
but they are slow. Q4_K and Q8_0 were tested with small models only.

`--pack-experts` unpacks the IQ1_S experts into memory at startup, which takes about
140 GiB more. Its kernel is three times as fast for one token on one core, but the gain on
a whole token is not shown yet. An expert with eight or more tokens in a block does not
use it.
