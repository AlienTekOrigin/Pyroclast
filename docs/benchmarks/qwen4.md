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
| Math | 318.5 | 177.4 | 1.80x |
| File edit | 312.3 | 162.1 | 1.93x |
| JSON | 309.7 | 173.8 | 1.78x |
| Summary | 289.5 | 165.9 | 1.75x |
| Code | 284.3 | 164.7 | 1.73x |
| Reasoning | 279.5 | 139.6 | 2.00x |
| Chat | 240.6 | 133.4 | 1.80x |
| Prose | 229.4 | 137.5 | 1.67x |
| **Weighted average** | **282.2** | **156.8** | **1.80x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,392 | 1,598 | 3.37x |
| 8K tokens | 6,943 | 4,693 | 1.48x |
| 16K tokens | 7,238 | 4,388 | 1.65x |
| 32K tokens | 7,092 | 5,271 | 1.35x |

**Time to the first token:** 122 ms against 171 ms (weighted median).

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
| Math | 217.0 | 136.6 | 1.59x |
| File edit | 206.7 | 126.6 | 1.63x |
| JSON | 202.4 | 129.2 | 1.57x |
| Summary | 197.6 | 119.9 | 1.65x |
| Code | 197.2 | 126.3 | 1.56x |
| Reasoning | 186.4 | 122.8 | 1.52x |
| Chat | 172.7 | 106.2 | 1.63x |
| Prose | 168.0 | 106.6 | 1.58x |
| **Weighted average** | **192.4** | **122.5** | **1.57x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,887 | 956 | 5.11x |
| 8K tokens | 6,278 | 3,174 | 1.98x |
| 16K tokens | 6,850 | 5,787 | 1.18x |
| 32K tokens | 6,718 | 6,354 | 1.06x |

**Time to the first token:** 165 ms against 468 ms (weighted median).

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
| Math | 338.8 | 188.4 | 1.80x |
| JSON | 334.6 | 182.7 | 1.83x |
| Code | 321.4 | 175.7 | 1.83x |
| File edit | 318.2 | 172.5 | 1.84x |
| Summary | 304.9 | 171.6 | 1.78x |
| Reasoning | 290.8 | 167.7 | 1.73x |
| Chat | 262.2 | 141.5 | 1.85x |
| Prose | 230.1 | 142.7 | 1.61x |
| **Weighted average** | **301.6** | **169.4** | **1.78x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,711 | 2,911 | 1.96x |
| 8K tokens | 6,893 | 5,741 | 1.20x |
| 16K tokens | 7,252 | 6,180 | 1.17x |
| 32K tokens | 7,122 | 6,450 | 1.10x |

**Time to the first token:** 132 ms against 154 ms (weighted median).

<!-- end of qwen4-3bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
With the 3-bit file, both ran on 22 December. With the other two, Pyroclast 0.3.0 ran on 22 December and Avalon on the 21st, possibly with a lower power limit of the graphics card. How much of the lead is due to that is not known; Pyroclast's versions of those
two days are [here](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) · [3-bit](../bench-results/2026-12-22-qwen4-3bit/README.md) ·
[Pyroclast 0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
