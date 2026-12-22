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
| File edit | 216.2 | 92.5 | 2.34x |
| Summary | 208.2 | 103.3 | 2.02x |
| Math | 171.9 | 84.6 | 2.03x |
| JSON | 168.7 | 93.2 | 1.81x |
| Code | 164.1 | 78.8 | 2.08x |
| Reasoning | 144.8 | 80.1 | 1.81x |
| Chat | 135.6 | 76.0 | 1.78x |
| Prose | 119.9 | 72.5 | 1.65x |
| **Weighted average** | **163.9** | **84.1** | **1.95x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,479 | 996 | 1.48x |
| 8K tokens | 1,493 | 1,142 | 1.31x |
| 16K tokens | 1,493 | 1,122 | 1.33x |
| 32K tokens | 1,383 | 1,100 | 1.26x |

**Time to the first token:** 163 ms against 349 ms (weighted median).

<!-- end of muse -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [Pyroclast 0.2.2](../bench-results/v0.2.2/README.md)
