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
| JSON | 199.8 | 93.2 | 2.14x |
| File edit | 194.1 | 92.5 | 2.10x |
| Summary | 192.9 | 103.3 | 1.87x |
| Code | 169.0 | 78.8 | 2.15x |
| Math | 168.2 | 84.6 | 1.99x |
| Reasoning | 158.8 | 80.1 | 1.98x |
| Chat | 139.4 | 76.0 | 1.83x |
| Prose | 132.4 | 72.5 | 1.83x |
| **Weighted average** | **171.0** | **84.1** | **2.03x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,479 | 996 | 1.48x |
| 8K tokens | 1,499 | 1,142 | 1.31x |
| 16K tokens | 1,475 | 1,122 | 1.31x |
| 32K tokens | 1,398 | 1,100 | 1.27x |

**Time to the first token:** 159 ms against 349 ms (weighted median).

<!-- end of muse -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [Pyroclast 0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
