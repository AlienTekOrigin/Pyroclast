# BetterBench of Pyroclast 0.7.6

Made on 2026-12-31 with `python tools/version_bench.py`.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Expect a few percent of difference between runs.

Tokens per second, against the last version that was measured with the same file. Those runs are from other days.

| Model | Before | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk 95B | 0.6.3 | 224.6 → 236.7 (+5%) | 4,485 → 4,999 (+11%) | 5,315 → 5,885 (+11%) | 5,495 → 5,884 (+7%) | 5,404 → 6,008 (+11%) | 163 → 155 ms |
| Qwen4 4-bit | 0.6.3 | 305.6 → 312.0 (+2%) | 6,138 → 6,500 (+6%) | 7,500 → 7,880 (+5%) | 7,779 → 8,154 (+5%) | 7,731 → 7,965 (+3%) | 105 → 99 ms |
| Qwen4 8-bit | 0.6.3 | 211.1 → 208.9 (−1%) | 4,910 → 4,848 (−1%) | 6,665 → 6,806 (+2%) | 7,345 → 7,389 (+1%) | 7,279 → 7,320 (+1%) | 176 → 169 ms |
| Qwen4 3-bit | 0.6.3 | 323.8 → 315.5 (−3%) | 6,085 → 6,471 (+6%) | 7,456 → 8,016 (+8%) | 7,883 → 8,258 (+5%) | 7,811 → 8,033 (+3%) | 112 → 96 ms |
| Muse Glimmer 4-bit | 0.6.3 | 177.0 → 198.8 (+12%) | 1,662 → 1,634 (−2%) | 1,682 → 1,701 (+1%) | 1,663 → 1,697 (+2%) | 1,593 → 1,633 (+2%) | 134 → 142 ms |
| Muse Glimmer INT4 | 0.6.3 | 227.1 → 257.7 (+13%) | 1,681 → 1,653 (−2%) | 1,688 → 1,723 (+2%) | 1,667 → 1,708 (+2%) | 1,597 → 1,643 (+3%) | 129 → 134 ms |
| Muse Glimmer 3-bit | 0.6.3 | 241.2 → 268.6 (+11%) | 1,576 → 1,513 (−4%) | 1,569 → 1,566 (0%) | 1,554 → 1,546 (−1%) | 1,494 → 1,495 (0%) | 137 → 155 ms |
| Gemma 4 26B-A4B | 0.7.0 | 384.1 → 404.2 (+5%) | 5,847 → 6,679 (+14%) | 6,510 → 7,060 (+8%) | 6,166 → 6,535 (+6%) | 5,208 → 5,463 (+5%) | 99 → 93 ms |
| Gemma 4 31B | 0.7.0 | 158.9 → 176.4 (+11%) | 1,108 → 1,120 (+1%) | 1,134 → 1,170 (+3%) | 1,098 → 1,133 (+3%) | 978 → 1,016 (+4%) | 206 → 203 ms |
| DeepSeek V4.1 Flash, 2-bit | 0.5.11 | 47.6 → 47.9 (+1%) | 628 → 637 (+2%) | 1,449 → 1,532 (+6%) | 1,942 → 2,105 (+8%) | 2,176 → 2,700 (+24%) | 854 → 886 ms |
| Qwen3.8-Flash-Next, UD-IQ4_XS | none | 99.8 | 1,526 | 3,288 | 3,629 | 3,742 | 425 ms |

One run per file, but three for NemoChonk, whose writing speed differs most from run to run: 226.5, 236.67 and 236.71 tokens per second. The middle one is in the table.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. Not run: Qwen3.8-Flash-Next as UD-Q4_K_XL and Qwen4 Unbound, whose files were not on this PC any more.

## Where a number looks worse

Both cases were compared again with `pyroclast bench`, 0.6.4 and 0.7.6 in turns with the same text:

| | 0.6.4 | 0.7.6 |
| --- | ---: | ---: |
| Qwen4 3-bit writes | 347.2 | 347.7 |
| Qwen4 3-bit reads 8K | 8,269 | 8,899 |
| Muse Glimmer 3-bit reads 200 tokens | 1,134 | 1,143 |
| Muse Glimmer 3-bit reads 2K | 1,633 | 1,634 |

- **Qwen4 3-bit** wrote 3% slower in BetterBench only because it wrote other texts.
- **Muse Glimmer's first token** comes 5 to 18 ms later here than with 0.6.3, less than one pass of the model (about 22 ms). It goes both ways, depending on the task, and the engine reads short prompts as fast as before. Where the rest comes from is not known.

## What was not checked

The server test (`tools/server_test.py`) has not been run in full with this version. Unit tests, `check` and `same` with Muse Glimmer INT4, and the comparisons above were.
