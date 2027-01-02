# Qwen4 35B-A3B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the three files.

## 4-bit (UD-Q4_K_XL)

<a href="../img/qwen4-4bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-4bit-dark.svg">
  <img src="../img/qwen4-4bit-light.svg" width="880" alt="Qwen4 35B-A3B, 4-bit, Pyroclast against Avalon: 312.0 tokens per second writing, 1.99 times as fast; reading 1.51x to 4.07x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-4bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 373.1 | 177.4 | 2.10x |
| File edit | 360.6 | 162.1 | 2.22x |
| JSON | 339.3 | 173.8 | 1.95x |
| Code | 332.9 | 164.7 | 2.02x |
| Reasoning | 297.9 | 139.6 | 2.13x |
| Summary | 295.9 | 165.9 | 1.78x |
| Chat | 258.8 | 133.4 | 1.94x |
| Prose | 240.2 | 137.5 | 1.75x |
| **Weighted average** | **312.0** | **156.8** | **1.99x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 6,500 | 1,598 | 4.07x |
| 8K tokens | 7,880 | 4,693 | 1.68x |
| 16K tokens | 8,154 | 4,388 | 1.86x |
| 32K tokens | 7,965 | 5,271 | 1.51x |

**Time to the first token:** 99 ms against 171 ms (weighted median).

<!-- end of qwen4-4bit -->

## 8-bit (UD-Q8_K_XL)

<a href="../img/qwen4-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-dark.svg">
  <img src="../img/qwen4-light.svg" width="880" alt="Qwen4 35B-A3B, 8-bit, Pyroclast against Avalon: 208.9 tokens per second writing, 1.71 times as fast; reading 1.15x to 5.07x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-8bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 245.5 | 136.6 | 1.80x |
| File edit | 242.6 | 126.6 | 1.92x |
| JSON | 223.0 | 129.2 | 1.73x |
| Summary | 222.4 | 119.9 | 1.85x |
| Code | 210.2 | 126.3 | 1.66x |
| Reasoning | 201.8 | 122.8 | 1.64x |
| Chat | 175.6 | 106.2 | 1.65x |
| Prose | 170.0 | 106.6 | 1.59x |
| **Weighted average** | **208.9** | **122.5** | **1.71x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,848 | 956 | 5.07x |
| 8K tokens | 6,806 | 3,174 | 2.14x |
| 16K tokens | 7,389 | 5,787 | 1.28x |
| 32K tokens | 7,320 | 6,354 | 1.15x |

**Time to the first token:** 169 ms against 468 ms (weighted median).

<!-- end of qwen4-8bit -->

## 3-bit (UD-Q3_K_XL)

<a href="../img/qwen4-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-3bit-dark.svg">
  <img src="../img/qwen4-3bit-light.svg" width="880" alt="Qwen4 35B-A3B, 3-bit, Pyroclast against Avalon: 315.5 tokens per second writing, 1.86 times as fast; reading 1.25x to 2.22x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

On a 24 GB card this file is hardly faster than the 4-bit one. It is meant for [cards with 12 or 16 GB](../bench-results/2026-12-22-qwen4-3bit/README.md).

<!-- qwen4-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| JSON | 369.8 | 182.7 | 2.02x |
| Math | 348.6 | 188.4 | 1.85x |
| File edit | 337.6 | 172.5 | 1.96x |
| Code | 325.6 | 175.7 | 1.85x |
| Summary | 308.8 | 171.6 | 1.80x |
| Reasoning | 298.9 | 167.7 | 1.78x |
| Chat | 276.7 | 141.5 | 1.96x |
| Prose | 252.8 | 142.7 | 1.77x |
| **Weighted average** | **315.5** | **169.4** | **1.86x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 6,471 | 2,911 | 2.22x |
| 8K tokens | 8,016 | 5,741 | 1.40x |
| 16K tokens | 8,258 | 6,180 | 1.34x |
| 32K tokens | 8,033 | 6,450 | 1.25x |

**Time to the first token:** 96 ms against 154 ms (weighted median).

<!-- end of qwen4-3bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
Pyroclast 0.7.6 ran on 31 December. Avalon ran on the 22nd with the 3-bit file and on the 21st with the other two, possibly with a lower power limit of the graphics card.
How much of the lead is due to that is not known; Pyroclast's versions of those days are [here](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) · [3-bit](../bench-results/2026-12-22-qwen4-3bit/README.md) ·
[Pyroclast 0.7.6](../bench-results/v0.7.6/README.md) · [0.6.3](../bench-results/v0.6.3/README.md) · [0.6.25](../bench-results/v0.6.25/README.md) · [0.5.5](../bench-results/v0.5.5/README.md) · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
