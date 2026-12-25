# BetterBench of Pyroclast 0.5.11

Made on 2026-12-25 with `python tools/version_bench.py --only muse-3bit,muse-int4,muse`: this version adds the 3-bit file of Muse Glimmer and changes the speed of that model only.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run; expect a few percent of difference between runs.

| Tokens per second | 3-bit, 0.5.11 | INT4, 0.5.4 | INT4, 0.5.11 | Unbound Q4_K_M, 0.5.4 | Unbound Q4_K_M, 0.5.11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writes, weighted average | 226.8 | 206.7 | 207.5 | 170.7 | 165.9 |
| Reads, 2K tokens | 1,467 | 1,463 | 1,493 | 1,452 | 1,491 |
| Reads, 8K tokens | 1,488 | 1,501 | 1,546 | 1,500 | 1,533 |
| Reads, 16K tokens | 1,472 | 1,466 | 1,524 | 1,468 | 1,522 |
| Reads, 32K tokens | 1,409 | 1,388 | 1,461 | 1,392 | 1,457 |
| First token, weighted median | 159 ms | 160 ms | 154 ms | 162 ms | 152 ms |

The Unbound file is not slower than before, although it looks so here: the texts are drawn at random, and how well they can be guessed differs. With the same text and the same guesses a pass takes as long as in 0.5.9
or a little less (two rounds each, in turns; 14.2 tokens a pass):

| Milliseconds per pass | 0.5.9 | 0.5.11 |
| --- | ---: | ---: |
| Unbound Q4_K_M | 28.3 and 28.7 | 28.2 and 28.7 |
| INT4 | 24.3 and 24.3 | 24.0 and 23.9 |

## Long chats

After a prompt of 59,253 tokens in English and one of 59,256 with Python code, 20 answers of 256 tokens each at temperature 1:

| Tokens per second | INT4, before | INT4, 0.5.11 | 3-bit, 0.5.11 |
| --- | ---: | ---: | ---: |
| English | 97.9 | 120.9 | 148.0 |
| Python | 117.6 | 147.8 | 170.2 |

All 20 answers to each prompt found the codes hidden in it.

## What changed

- **3-bit files.** The file mixes 13 formats. Each is multiplied in its own way, with the matrix units of the card. The tables of patterns lie in the memory of a group of threads; in graphics memory a look into them had to wait for the
  weights that were asked for earlier. That was the largest gain. A pass of 16 tokens takes 23 ms with this file and 24 ms with INT4.
- **Passes of up to 8 tokens** take 21 instead of 28 ms with the 3-bit file, the guess included. Pyroclast measures both kinds while it writes and takes the one that promises more tokens per second. Prose gains most: 132 instead of 120 tokens per second.
- **Attention without a window** (13 of the 52 layers). Four tokens of a pass share the keys and values they fetch, and the loop has fewer instructions. After 59,000 tokens it takes 5.3 instead of 9.5 ms for 16 tokens, and 1.0 instead of 4.2 ms for one.
  The keys are cut at fixed places, so that a token's result has the same bits whatever else is in its pass.
- **Reading.** Prompts use the same shorter loop.
- **4-bit files.** The scales of the rows lie side by side, as the weights do.

In a pass of 7 tokens, about 14 of 21 ms go into the products with the weights, which are read at 500 to 830 GB/s; the best this card reached in the trials was 870.

## Checks

- Against a calculation of the same 3-bit file in 32-bit numbers, over 600 tokens of code and prose: the same most likely token in 600 of 600, both when writing and when reading; mean distance (KL divergence) 0.000001 to 0.000003.
- `mix-test`: products in all formats, against exact sums, with the code for RDNA 3, RDNA 2 and RDNA 4, run on this RDNA 3 card. The two kinds of passes give the same bits.
- `check` at up to 20,000 tokens (INT4: 30,000), also with the code for RDNA 2 and RDNA 4: passes of 2 to 16 tokens, with and without branches, give the same numbers as single tokens, to the last bit.
- `same`, 200 tokens each at temperature 0, 0.7 and 1, after 8,100 and 20,000 tokens (3-bit) and after 900 and 8,100 (INT4): all texts the same with and without guesses.
- `tools/server_test.py` with the 3-bit file: 46 of 47 passed, pictures too. In the last one the model repeats a list in its thoughts instead of answering; it does the same with the older attention code.
- Texts of INT4 and Unbound can differ from those of 0.5.10 after a while, because the new attention rounds the last bit differently.
- With `--card 16` and `--card 12 --draft off --reserve 2` it starts, reads and writes. No real card of that size has run it yet.
- 148 unit tests pass, and the code for Linux compiles. It has not run on Linux.
