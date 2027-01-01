# Agnes 3.1 Flash, 1 January 2027

Agnes 3.1 Flash is Qwen4 35B-A3B with 48 blocks in place of 40. It runs on Qwen4's code, compiled once more with other sizes (`src/agnes`), and on the kernels for files in any format with room for 12 attention layers (`qwen4h`).

PC: Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D, 64 GB RAM, Windows 11, ROCm 10.2. Pyroclast 0.7.6 with `src/agnes`. Files:

- **regular:** `Agnes-3.1-Flash-Q4_K_M` from Preyazz, 36.1 GiB
- **uncensored:** `Agnes-3.1-Flash-Plato-v1-Heretic-Q4_K_M` from smoothovalrock, 36.3 GiB
- **Qwen4:** `UD-Q4_K_XL` from Unsloth with its word table in 8 bits from another file, for comparison. Not the author's PC, and not quite the same files as in [v0.7.6](../v0.7.6/README.md)

## Speed

BetterBench 26.12.2.2 `--quick`, with the settings of `tools/version_bench.py` (`--ctx 524288 --learn off`), tokens per second, one run each:

| | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Agnes, regular** | **210.8** | 5,433 | 5,901 | 6,013 | 5,803 | 184 ms |
| **Agnes, uncensored** | **198.2** | 5,287 | 5,942 | 5,554 | 5,470 | 204 ms |
| Qwen4 4-bit | 256.7 | 5,728 | 6,511 | 7,057 | 6,481 | 100 ms |
| Agnes, regular, llama.cpp | 62.7 | 924 | 279 | 279 | 337 | 458 ms |
| the same with `--moe-cache-mib 11000` | 58.5 | 762 | 1,346 | 1,507 | 1,638 | 452 ms |

Four kinds of text at temperature 1.0 without thinking, median of 4 answers of up to 512 tokens, with `--reserve 3.5` and otherwise default settings, tokens per second:

| | English prose | Polish prose | New code | JSON | Harmonic mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Agnes, regular** | 173.2 | 159.5 | 181.4 | 268.5 | **188.0** |
| **Agnes, uncensored** | 165.7 | 160.0 | 184.4 | 267.7 | **186.5** |
| Qwen4 4-bit | 192.3 | 181.3 | 273.7 | 352.1 | 232.4 |
| Agnes, regular, llama.cpp | 51.0 | 49.3 | 60.6 | 78.2 | 57.8 |
| the same with `--moe-cache-mib 11000` | 48.4 | 52.8 | 54.4 | 65.3 | 54.6 |

llama.cpp is `b13901` with the patches rdna-boosts r727, `-c 65536 -cmoe -ctk q8_0 -ctv q8_0 -ub 1024 --spec-type draft-mtp --spec-draft-n-max 2`. By itself its expert cache leaves no graphics memory free, and long prompts are then read four to five times as slowly.
It was not tuned beyond that. About 9,000 of the 12,288 experts are on the card with Pyroclast.

## Is it calculated correctly?

- **Against llama.cpp** (rdna-boosts r583), next-token probabilities of the same text, tails below e^-16 of the best token left out: mean KL divergence 0.0057 (regular) and 0.0068 (uncensored) at positions 1,024 to 2,046, 0.0071 at 3,072 to 6,142 (regular), the same best token
  at 97.6, 97.0 and 96.3%. Both predict the text equally well (mean loss 1.420 and 1.422 at the longer positions). llama.cpp is no exact reference: read at once or written one by one, it gives different probabilities itself.
- `check` at 60 and 3,000 tokens: 2 to 6 tokens per pass are identical to the last bit, with both files. `same --at 5000`: 200 of 200 tokens identical with and without guessing at temperatures 0, 0.7 and 1, with both files.
- The chat layout is that of the template in the file, character for character, in 7 chats with and without tools, thinking and earlier answers.
- The instructions of all 21 other kernel files are the same as before. `qwen4h` has as many register spills as `qwen4a`, and differs from it only in the number of attention layers.
- **Qwen4 is as before:** with a fixed division of work (`--swaps 0 --prefill-cpu-cost 1 --learn off`) 0.7.6 without and with this change write the same three texts, and they are equally fast. Its server test fails one check in both: this file declines to repeat "token-3-111".
- The server test passes all other checks with Agnes (regular) and with Qwen4.

## What is open

- **The last bits in `check`:** directly after a prompt, one-by-one writing sometimes differs in the last bits from later runs (4,088 and 8,186 tokens, KL about 1e-11), also with `--swaps 0`. 0.7.6 without this change does the same with Qwen4 on a smaller card (`--card 14`, 8,186 tokens, KL 5e-10).
  So it is not new, but the cause is not known.
- **The server test:** "context grows while writing" fails with the regular file. After a list of 280 lines the model copies the list instead of counting. For the same tokens llama.cpp gives the same odds (14.8 to 84.8%, Pyroclast 14.5 to 84.2%); there the model is undecided, and how it is calculated tips it.
- Not tried: other files, several chats at once, smaller cards, `--kv` in fewer bits, chats of more than 24,000 tokens. `--kv-spill` is refused.
