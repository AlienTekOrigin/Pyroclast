# Muse Glimmer's draft model in Q8_0

[#230](https://github.com/AlienTekOrigin/Pyroclast/issues/230): with `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` of [Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) beside the model,
0.7.6 stopped with `blk.0.attn_q.weight: numbers of type 8 are not supported here`. Now it works, and a draft model that cannot be used is left out instead of ending the start.

Windows 11, RX 7900 XTX (gfx1100), Ryzen 7 5800X3D, 64 GB of RAM. Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (14.6 GiB), both draft models from the same page. Default settings unless named.

## Speed

Writing, in tok/s:

| | no draft model | Q4_K_M, 1.8 GiB | Q8_0, 2.8 GiB |
| --- | ---: | ---: | ---: |
| English prose, 3 x 500 tokens | 48 | 94.5 | 94.0 |
| Polish prose, 2 x 500 tokens | 50 | 65 | 64 |
| Polish prose, a story that falls into repeating itself | 163 | 187 | 212 |
| `tools/bench.py`: short, 4K and 16K prompt, medians | | 170, 178, 163 | 168, 150, 151 |
| `bench`, average of three texts, two runs | 115 (two texts) | 324 | 314 |
| Longest chat (`--reserve 3`) | 514,048 | 369,664 | 296,960 |

- **The 8-bit file brings nothing.** It guesses about as well (English prose: 921 instead of 914 of 1,500 tokens were guessed), each guess takes a little longer, and it needs 1 GiB more, which is 73,000 tokens of chat.
- **Prose is the slowest kind of text.** `bench` takes its texts from source files, where the draft model is right much more often: 5 to 12 tokens per pass, against 1.7 to 2.7 in a story.
- Every text is the same with all three. One measurement per text (`prose.py`), so differences of a few percent mean nothing.

Reading does not change beyond what varies from run to run.

## Checks

[Output](checks.txt).

- **The new kernels against f64** (`mix-test`): errors as with Q4_0, about 1e-8 for products and 8e-8 for the scores of the candidates. A mistake there would not change the text, only how often a guess is right, so `check` and `same` cannot find it.
- **`check`**: all passes of 2 to 16 tokens identical to the last bit. **`same --at 5000`**: 200 of 200 tokens identical at three temperatures with the draft model in Q8_0, Q4_K_M and Q4_0, and with four chats at once.
- **Server test**: 48 of 49 checks, and all of `--only-slots` with `--slots 4`. The other one, "context grows while writing", fails in the same way on 0.7.6 without this change and with the Q4_K_M draft model: 3,645 to 4,381 tokens both times.
  The picture reader was the one in BF16: Unsloth's in Q8_0 is refused at the first picture (`mm.0.weight: unexpected type or size`), by code that this change does not touch.
- **The other kernels** are the same on all 13 chips, instruction by instruction, but for the distances to tables that moved. None of the new ones spills registers.
- **The code for RDNA 2 and RDNA 4**, run on this RX 7900 XTX with the Q8_0 draft model: `mix-test` passes, `check` gives the same bits for all passes, `same --at 900 --n 80` 80 of 80 tokens three times.
  (With the code for RDNA 4, which is very slow this way, `check` was stopped by a time limit in its last step, saving a chat to a file.) Nobody has tried it on such a card.
- **Which file is taken**, tried with `check`: the Q8_0 file beside the model; one with matrices in Q6_K beside it, which is left out, so that the start goes on without; the same with a usable one in another model's folder, which is then taken; and the unusable one
  named with `--draft`, which is an error before the model is read.
