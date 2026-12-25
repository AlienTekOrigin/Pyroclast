# Muse Glimmer 1.5 30B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), unmodified, on the same PC, both with the DFlash2 draft model.

<a href="../img/muse-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-dark.svg">
  <img src="../img/muse-light.svg" width="880" alt="Muse Glimmer, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- muse: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 216.5 | 103.3 | 2.10x |
| File edit | 190.2 | 92.5 | 2.06x |
| JSON | 179.1 | 93.2 | 1.92x |
| Math | 177.7 | 84.6 | 2.10x |
| Code | 156.7 | 78.8 | 1.99x |
| Chat | 155.9 | 76.0 | 2.05x |
| Reasoning | 153.3 | 80.1 | 1.91x |
| Prose | 137.9 | 72.5 | 1.90x |
| **Weighted average** | **165.9** | **84.1** | **1.97x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,491 | 996 | 1.50x |
| 8K tokens | 1,533 | 1,142 | 1.34x |
| 16K tokens | 1,522 | 1,122 | 1.36x |
| 32K tokens | 1,457 | 1,100 | 1.32x |

**Time to the first token:** 152 ms against 349 ms (weighted median).

<!-- end of muse -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [Pyroclast 0.5.11](../bench-results/v0.5.11/README.md), also with the INT4 and the 3-bit file · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
