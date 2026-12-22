# Qwen4 35B-A3B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the two files.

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
| Math | 320.4 | 177.4 | 1.81x |
| File edit | 309.6 | 162.1 | 1.91x |
| JSON | 302.9 | 173.8 | 1.74x |
| Summary | 293.3 | 165.9 | 1.77x |
| Code | 289.7 | 164.7 | 1.76x |
| Reasoning | 282.2 | 139.6 | 2.02x |
| Chat | 258.0 | 133.4 | 1.93x |
| Prose | 221.9 | 137.5 | 1.61x |
| **Weighted average** | **282.4** | **156.8** | **1.80x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,316 | 1,598 | 3.33x |
| 8K tokens | 6,650 | 4,693 | 1.42x |
| 16K tokens | 6,895 | 4,388 | 1.57x |
| 32K tokens | 6,740 | 5,271 | 1.28x |

**Time to the first token:** 130 ms against 171 ms (weighted median).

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
| JSON | 210.9 | 129.2 | 1.63x |
| Summary | 210.3 | 119.9 | 1.75x |
| Math | 207.4 | 136.6 | 1.52x |
| File edit | 202.4 | 126.6 | 1.60x |
| Code | 196.8 | 126.3 | 1.56x |
| Prose | 169.2 | 106.6 | 1.59x |
| Reasoning | 165.5 | 122.8 | 1.35x |
| Chat | 161.3 | 106.2 | 1.52x |
| **Weighted average** | **190.4** | **122.5** | **1.55x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,724 | 956 | 4.94x |
| 8K tokens | 6,094 | 3,174 | 1.92x |
| 16K tokens | 6,555 | 5,787 | 1.13x |
| 32K tokens | 6,398 | 6,354 | 1.01x |

**Time to the first token:** 184 ms against 468 ms (weighted median).

<!-- end of qwen4-8bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
Pyroclast 0.2.2 ran on 22 December, Avalon on the 21st, possibly with a lower power limit of the graphics card. Pyroclast's own speeds of those two days
differ [by 4% at most](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) ·
[Pyroclast 0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
