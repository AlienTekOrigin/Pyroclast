# Muse Glimmer 1.5 30B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), unmodified, on the same PC, both with the DFlash2 draft model.

## 4-bit (Unbound Q4_K_M)

<a href="../img/muse-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-dark.svg">
  <img src="../img/muse-light.svg" width="880" alt="Muse Glimmer 1.5 30B, 4-bit, Pyroclast against Avalon: 198.8 tokens per second writing, 2.37 times as fast; reading 1.48x to 1.64x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- muse: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 281.4 | 103.3 | 2.72x |
| File edit | 260.2 | 92.5 | 2.81x |
| Code | 213.2 | 78.8 | 2.71x |
| Math | 205.0 | 84.6 | 2.42x |
| JSON | 199.5 | 93.2 | 2.14x |
| Reasoning | 158.6 | 80.1 | 1.98x |
| Chat | 155.8 | 76.0 | 2.05x |
| Prose | 127.1 | 72.5 | 1.75x |
| **Weighted average** | **198.8** | **84.1** | **2.37x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,634 | 996 | 1.64x |
| 8K tokens | 1,701 | 1,142 | 1.49x |
| 16K tokens | 1,697 | 1,122 | 1.51x |
| 32K tokens | 1,633 | 1,100 | 1.48x |

**Time to the first token:** 142 ms against 349 ms (weighted median).

<!-- end of muse -->

## 3-bit (GSQ-RCO IQ3_XXS)

<a href="../img/muse-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-3bit-dark.svg">
  <img src="../img/muse-3bit-light.svg" width="880" alt="Muse Glimmer 1.5 30B, 3-bit, Pyroclast against Avalon: 268.6 tokens per second writing, 2.50 times as fast; reading 1.39x to 1.53x as fast. All numbers are in the tables of docs/benchmarks.">
</picture>
</a>

*Click the picture for a wide version.*

This file is meant for [cards with 16 GB](../MODELS.md#the-3-bit-file). It writes faster than the 4-bit one and reads a little slower, because its weights take more work to unpack.

<!-- muse-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 381.2 | 124.4 | 3.06x |
| File edit | 378.8 | 109.9 | 3.45x |
| JSON | 331.7 | 122.7 | 2.70x |
| Math | 314.4 | 110.5 | 2.84x |
| Code | 274.4 | 110.1 | 2.49x |
| Chat | 229.5 | 116.0 | 1.98x |
| Reasoning | 182.0 | 98.3 | 1.85x |
| Prose | 160.9 | 86.0 | 1.87x |
| **Weighted average** | **268.6** | **107.4** | **2.50x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,513 | 988 | 1.53x |
| 8K tokens | 1,566 | 1,123 | 1.39x |
| 16K tokens | 1,546 | 1,106 | 1.40x |
| 32K tokens | 1,495 | 1,078 | 1.39x |

**Time to the first token:** 155 ms against 365 ms (weighted median).

<!-- end of muse-3bit -->

## Settings and saved runs

Pyroclast 0.7.6 ran on 31 December, Avalon on the 22nd and with the 3-bit file on the 25th. Writing speed varies with the text: two builds of 22 December reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [3-bit](../bench-results/2026-12-25-muse-3bit-avalon/README.md) · [Pyroclast 0.7.6](../bench-results/v0.7.6/README.md) · [0.6.3](../bench-results/v0.6.3/README.md) · [0.6.25](../bench-results/v0.6.25/README.md) · [0.5.11](../bench-results/v0.5.11/README.md), all also with the INT4 and the 3-bit file · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
