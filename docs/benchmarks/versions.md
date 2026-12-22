# From version to version

[← All models](../BENCHMARKS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/versions-dark.svg">
  <img src="../img/versions-light.svg" width="880" alt="Pyroclast 0.2.2 against 0.2.0. Reading, average of four prompt lengths: NemoChonk 1% faster, Qwen4 4-bit 1% slower, Qwen4 8-bit 1% slower. Writing: NemoChonk 1% slower, Qwen4 4-bit 4% faster, Qwen4 8-bit 2% faster. All numbers are in the tables below.">
</picture>

What changed in each version is in the [changelog](../../CHANGELOG.md). `pyroclast --version` tells which one you have.

Tokens per second, in brackets the change against the version before. On this PC, 0.2.2 is about as fast as 0.2.0. What got faster shows on other PCs:
[cards with 12 to 20 GB](../bench-results/2026-12-22-table-on-ssd/README.md) and [slower processors](../bench-results/2026-12-22-processor-timing/README.md).

<!-- versions: filled in by tools/readme_art.py -->

**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.2** | 190.9 (−1%) | 4,055 (+1%) | 4,789 (0%) | 4,840 (+1%) | 4,736 (+1%) | 164 ms |
| 0.2.0 | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.2** | 282.4 (+4%) | 5,316 (−2%) | 6,650 (−1%) | 6,895 (−1%) | 6,740 (−1%) | 130 ms |
| 0.2.0 | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.2** | 190.4 (+2%) | 4,724 (−2%) | 6,094 (0%) | 6,555 (−1%) | 6,398 (0%) | 184 ms |
| 0.2.0 | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

**Muse Glimmer 30B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.2** | 163.9 | 1,479 | 1,493 | 1,493 | 1,383 | 163 ms |

<!-- end of versions -->

One quick BetterBench run per version and model, on the same PC with the same model files. The texts the models write differ from run to run, so
changes of a few percent mean nothing. Version 0.1.0 with NemoChonk is a run from 21 December, after the graphics card's power limit was lowered,
like the one of 0.2.0. Version 0.2.2 ran on 22 December, possibly with a higher limit. Runs: [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md) · [0.1.0](../bench-results/v0.1.0/README.md)
