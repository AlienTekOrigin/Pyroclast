# NemoChonk Nano 95B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon-TP](https://github.com/chaples55/Avalon-TP) on the same PC, in two setups each for writing and reading.

<a href="../img/nemochonk-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/nemochonk-dark.svg">
  <img src="../img/nemochonk-light.svg" width="880" alt="NemoChonk, Pyroclast against Avalon-TP. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- nemochonk: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon-TP<br>DFlash2 drafts | Avalon-TP<br>MTP drafts | Speedup<br>over the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 232.4 | 125.1 | 113.3 | 1.86x |
| Math | 214.7 | 126.7 | 115.7 | 1.69x |
| JSON | 205.3 | 118.1 | 111.3 | 1.74x |
| Code | 194.6 | 111.9 | 108.1 | 1.74x |
| Summary | 182.0 | 116.6 | 112.4 | 1.56x |
| Reasoning | 175.1 | 94.6 | 104.5 | 1.68x |
| Prose | 168.3 | 104.2 | 98.9 | 1.62x |
| Chat | 163.2 | 82.8 | 85.3 | 1.91x |
| **Weighted average** | **190.9** | **110.0** | **107.4** | **1.73x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon-TP<br>16,384-token blocks | Avalon-TP<br>4,096-token blocks | Speedup<br>over the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 4,055 | 721 | 818 | 4.96x |
| 8K tokens | 4,789 | 1,477 | 1,176 | 3.24x |
| 16K tokens | 4,840 | 1,814 | 1,330 | 2.67x |
| 32K tokens | 4,736 | 1,783 | 1,311 | 2.66x |

**Time to the first token:** 164 ms against 867 ms (weighted median).

<!-- end of nemochonk -->

Same thinking effort for both. Pyroclast 0.2.2 ran on 22 December, Avalon-TP on the 20th. The graphics card's power limit was changed in between, so it may
not have been the same for both. Avalon-TP is tuned for other
hardware (RX 7900 XT) and needed a small fix to finish the test here. Its author measured it on one and two RX 7900 XT:
[those numbers](older-runs.md#betterbench---quick-same-benchmark-as-the-avalon-tp-card).

## Pyroclast's own benchmark

Before version 0.2.0, temperature 0, median of 3.

| Prompt | Reads | Writes | First token after |
| --- | ---: | ---: | ---: |
| 44 tokens | 291 tok/s | 176.0 tok/s | 0.17 s |
| 4,096 tokens | 3,974 tok/s | 149.9 tok/s | 1.06 s |
| 16,360 tokens | 3,839 tok/s | 145.4 tok/s | 4.28 s |

It also passed all 12 sanity checks: following instructions, finding a hidden value, calling tools.

## Very long chats and pictures

Measured one by one with an early version.

| | |
| --- | --- |
| Reading a 249,554-token text (about 25,000 lines) | 101 s, then found all 3 hidden facts |
| Continuing that chat | only what is new gets read |
| Looking at a 640 x 480 picture | 0.35 s |
| Looking at a 1400 x 1000 picture | 2.8 s |

## Saved runs

[Pyroclast 0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md) ·
[side by side with Avalon-TP](../bench-results/2026-12-20-betterbench-same-pc/README.md) ·
[old against new version](../bench-results/2026-12-20-betterbench-faster/README.md) ·
[what made it faster](../bench-results/2026-12-20-skip-zeros/README.md) ·
[own benchmark](../bench-results/2026-12-20-pyroclast-xtx-193756/README.md) ·
[pictures and long chat](../bench-results/2026-12-20-pictures-and-long-chat/README.md)
