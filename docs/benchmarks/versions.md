# From version to version

[← All models](../BENCHMARKS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/versions-dark.svg">
  <img src="../img/versions-light.svg" width="880" alt="Pyroclast 0.5.4 against 0.5.2. Coding answers, against 0.5.3: NemoChonk 95B +8%, Qwen4 4-bit +20%, Qwen4 8-bit +16%, Muse Glimmer INT4 +14%. Reading, average of four prompt lengths: NemoChonk 95B −2%, Qwen4 4-bit −2%, Qwen4 8-bit −1%, Qwen4 3-bit −1%, Muse Glimmer 30B −1%. Writing: NemoChonk 95B −2%, Qwen4 4-bit +1%, Qwen4 8-bit 0%, Qwen4 3-bit −3%, Muse Glimmer 30B 0%. All numbers are in the tables below.">
</picture>

## What each version brought

| Version | In short | Speed on this PC |
| --- | --- | --- |
| **0.5.4** | [repeated code is written faster](../bench-results/2026-12-23-copies/README.md) | coding answers 8 to 20% faster, the rest the same |
| 0.5.3 | [NemoChonk and 8-bit Qwen4 with 32 GB of RAM](../bench-results/2026-12-23-experts-on-ssd/README.md) | the same |
| 0.5.2 | [Qwen4 35B-A3B Unbound](../MODELS.md#qwen4-35b-a3b-unbound) | the same |
| 0.5.1 | the [live display](../USAGE.md#live-display) on Linux | the same |
| 0.5.0 | settings page in the live display; [old parts of a chat in RAM](../bench-results/2026-12-23-kv-spill/README.md), for small cards | the same |
| 0.4.2 | [INT4 files of Muse Glimmer](../MODELS.md#the-int4-files) | the same |
| 0.4.1 | [GSQ-RCO files of Qwen4](../MODELS.md#qwen4-files-with-experts-in-i-quants-gsq-rco) | the same |
| 0.4.0 | [Qwen4 in 3 bits](qwen4.md#3-bit-ud-q3_k_xl) | the same |
| 0.3.0 | faster prompts and pictures | reads NemoChonk 7 to 12% faster, Qwen4 up to 5%, [17% with 130,000 tokens](../bench-results/2026-12-22-long-prompts/README.md) |
| 0.2.2 | Muse Glimmer; PCs with [32 GB of RAM or a small card](../bench-results/2026-12-22-table-on-ssd/README.md); [slower processors](../bench-results/2026-12-22-processor-timing/README.md) | about the same, faster on such PCs |
| 0.2.0 | faster prompts | reads NemoChonk 16 to 25% faster |
| 0.1.0 | NemoChonk and Qwen4 | |

Everything in detail: [changelog](../../CHANGELOG.md). `pyroclast --version` tells which version you have.

## Measurements

Tokens per second, in brackets the change against the measured version before. Versions 0.4.0 to 0.5.1 run the same code on the graphics card as 0.3.0
for the models that were there before, so they were not measured. 0.5.3 runs the same as 0.5.2; NemoChonk and 4-bit Qwen4 were compared side by side and are as fast.

0.5.4 looks 1 to 2% slower at reading here. It is not: with the same prompts in direct turn it reads [as fast as 0.5.3](../bench-results/v0.5.4/README.md#as-fast-as-before), and the code that
reads prompts on the graphics card is the same, instruction for instruction. What it does faster, repeating code, is no part of BetterBench: see [Copying code](../bench-results/2026-12-23-copies/README.md).

<!-- versions: filled in by tools/readme_art.py -->

**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 189.2 (−2%) | 4,189 (−5%) | 5,092 (−1%) | 5,258 (−1%) | 5,232 (0%) | 173 ms |
| 0.5.2 | 193.8 (+1%) | 4,398 (+1%) | 5,149 (−1%) | 5,311 (−1%) | 5,247 (−1%) | 163 ms |
| 0.3.0 | 192.2 (+1%) | 4,356 (+7%) | 5,186 (+8%) | 5,350 (+11%) | 5,281 (+12%) | 171 ms |
| 0.2.2 | 190.9 (−1%) | 4,055 (+1%) | 4,789 (0%) | 4,840 (+1%) | 4,736 (+1%) | 164 ms |
| 0.2.0 | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 283.9 (+1%) | 5,307 (−2%) | 6,804 (−2%) | 7,154 (−1%) | 6,995 (−1%) | 137 ms |
| 0.5.2 | 282.2 (−1%) | 5,392 (−2%) | 6,943 (+1%) | 7,238 (+1%) | 7,092 (+1%) | 122 ms |
| 0.3.0 | 284.0 (+1%) | 5,481 (+3%) | 6,841 (+3%) | 7,159 (+4%) | 7,024 (+4%) | 130 ms |
| 0.2.2 | 282.4 (+4%) | 5,316 (−2%) | 6,650 (−1%) | 6,895 (−1%) | 6,740 (−1%) | 130 ms |
| 0.2.0 | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 191.9 (0%) | 4,900 (0%) | 6,161 (−2%) | 6,808 (−1%) | 6,660 (−1%) | 179 ms |
| 0.5.2 | 192.4 (+1%) | 4,887 (+3%) | 6,278 (0%) | 6,850 (0%) | 6,718 (0%) | 165 ms |
| 0.3.0 | 191.4 (+1%) | 4,742 (0%) | 6,274 (+3%) | 6,819 (+4%) | 6,720 (+5%) | 178 ms |
| 0.2.2 | 190.4 (+2%) | 4,724 (−2%) | 6,094 (0%) | 6,555 (−1%) | 6,398 (0%) | 184 ms |
| 0.2.0 | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

**Qwen4 3-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 291.5 (−3%) | 5,527 (−3%) | 6,848 (−1%) | 7,176 (−1%) | 7,075 (−1%) | 130 ms |
| 0.5.2 | 301.6 | 5,711 | 6,893 | 7,252 | 7,122 | 132 ms |

**Muse Glimmer 30B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 170.7 (0%) | 1,452 (−2%) | 1,500 (0%) | 1,468 (0%) | 1,392 (0%) | 162 ms |
| 0.5.2 | 171.0 (+2%) | 1,479 (−1%) | 1,499 (−2%) | 1,475 (−2%) | 1,398 (−2%) | 159 ms |
| 0.3.0 | 167.2 (+2%) | 1,496 (+1%) | 1,536 (+3%) | 1,504 (+1%) | 1,423 (+3%) | 161 ms |
| 0.2.2 | 163.9 | 1,479 | 1,493 | 1,493 | 1,383 | 163 ms |

**Qwen4 35B-A3B Unbound**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 286.3 (0%) | 5,518 (+1%) | 6,737 (−2%) | 7,103 (−1%) | 6,934 (−2%) | 136 ms |
| 0.5.2 | 287.0 | 5,467 | 6,907 | 7,205 | 7,059 | 136 ms |

**Muse Glimmer 30B, INT4**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.4** | 206.7 (−2%) | 1,463 (−1%) | 1,501 (−1%) | 1,466 (−1%) | 1,388 (−1%) | 160 ms |
| 0.5.2 | 211.0 | 1,473 | 1,509 | 1,478 | 1,402 | 156 ms |

<!-- end of versions -->

One quick BetterBench run per version and model, on the same PC with the same model files. The texts the models write differ from run to run, so
changes of a few percent mean nothing. Version 0.1.0 with NemoChonk is a run from 21 December, after the graphics card's power limit was lowered,
like the one of 0.2.0. Version 0.2.2 ran on 22 December, possibly with a higher limit, and 0.3.0 later the same day. Runs: [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md) · [0.1.0](../bench-results/v0.1.0/README.md)
