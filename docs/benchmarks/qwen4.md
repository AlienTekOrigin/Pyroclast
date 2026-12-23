# Qwen4 35B-A3B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the three files.

## 4-bit (UD-Q4_K_XL)

<a href="../img/qwen4-4bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-4bit-dark.svg">
  <img src="../img/qwen4-4bit-light.svg" width="880" alt="Qwen4 4-bit, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-4bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 321.6 | 177.4 | 1.81x |
| JSON | 308.8 | 173.8 | 1.78x |
| File edit | 299.5 | 162.1 | 1.85x |
| Code | 296.1 | 164.7 | 1.80x |
| Reasoning | 281.0 | 139.6 | 2.01x |
| Summary | 280.4 | 165.9 | 1.69x |
| Chat | 246.7 | 133.4 | 1.85x |
| Prose | 230.0 | 137.5 | 1.67x |
| **Weighted average** | **283.9** | **156.8** | **1.81x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,307 | 1,598 | 3.32x |
| 8K tokens | 6,804 | 4,693 | 1.45x |
| 16K tokens | 7,154 | 4,388 | 1.63x |
| 32K tokens | 6,995 | 5,271 | 1.33x |

**Time to the first token:** 137 ms against 171 ms (weighted median).

<!-- end of qwen4-4bit -->

## 8-bit (UD-Q8_K_XL)

<a href="../img/qwen4-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-dark.svg">
  <img src="../img/qwen4-light.svg" width="880" alt="Qwen4 8-bit, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-8bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 219.5 | 136.6 | 1.61x |
| File edit | 206.2 | 126.6 | 1.63x |
| Summary | 201.0 | 119.9 | 1.68x |
| Code | 194.1 | 126.3 | 1.54x |
| Reasoning | 192.5 | 122.8 | 1.57x |
| JSON | 190.2 | 129.2 | 1.47x |
| Prose | 172.5 | 106.6 | 1.62x |
| Chat | 169.0 | 106.2 | 1.59x |
| **Weighted average** | **191.9** | **122.5** | **1.57x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,900 | 956 | 5.13x |
| 8K tokens | 6,161 | 3,174 | 1.94x |
| 16K tokens | 6,808 | 5,787 | 1.18x |
| 32K tokens | 6,660 | 6,354 | 1.05x |

**Time to the first token:** 179 ms against 468 ms (weighted median).

<!-- end of qwen4-8bit -->

## 3-bit (UD-Q3_K_XL)

<a href="../img/qwen4-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-3bit-dark.svg">
  <img src="../img/qwen4-3bit-light.svg" width="880" alt="Qwen4 3-bit, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

On a 24 GB card this file is hardly faster than the 4-bit one. It is meant for [cards with 12 or 16 GB](../bench-results/2026-12-22-qwen4-3bit/README.md).

<!-- qwen4-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 334.5 | 188.4 | 1.78x |
| File edit | 329.3 | 172.5 | 1.91x |
| JSON | 326.1 | 182.7 | 1.79x |
| Summary | 312.9 | 171.6 | 1.82x |
| Code | 291.7 | 175.7 | 1.66x |
| Reasoning | 281.6 | 167.7 | 1.68x |
| Chat | 259.6 | 141.5 | 1.83x |
| Prose | 230.2 | 142.7 | 1.61x |
| **Weighted average** | **291.5** | **169.4** | **1.72x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,527 | 2,911 | 1.90x |
| 8K tokens | 6,848 | 5,741 | 1.19x |
| 16K tokens | 7,176 | 6,180 | 1.16x |
| 32K tokens | 7,075 | 6,450 | 1.10x |

**Time to the first token:** 130 ms against 154 ms (weighted median).

<!-- end of qwen4-3bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
With the 3-bit file, both ran on 22 December. With the other two, Pyroclast 0.3.0 ran on 22 December and Avalon on the 21st, possibly with a lower power limit of the graphics card. How much of the lead is due to that is not known; Pyroclast's versions of those
two days are [here](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) · [3-bit](../bench-results/2026-12-22-qwen4-3bit/README.md) ·
[Pyroclast 0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
