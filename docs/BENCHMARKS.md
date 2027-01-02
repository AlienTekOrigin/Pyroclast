# Benchmarks

[← Start page](../README.md)

Measured numbers only, each with the machine and settings it was measured with. A number without
a run behind it does not go in this file or in the README.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/models-dark.svg">
  <img src="img/models-light.svg" width="880" alt="How fast Pyroclast is on an RX 7900 XTX. NemoChonk Nano 95B, Uncensored MXFP4: writes 237 tokens per second, reads 5,694. Qwen4 35B-A3B, UD-Q4_K_XL: writes 312 tokens per second, reads 7,625. Qwen4 35B-A3B, UD-Q8_K_XL: writes 209 tokens per second, reads 6,591. Qwen4 35B-A3B, UD-Q3_K_XL: writes 315 tokens per second, reads 7,695. Qwen3.8-Flash-Next, UD-IQ4_XS: writes 100 tokens per second, reads 3,046. Muse Glimmer 1.5 30B, Unbound Q4_K_M: writes 199 tokens per second, reads 1,666. Muse Glimmer 1.5 30B, GSQ-RCO IQ3_XXS: writes 269 tokens per second, reads 1,530. DeepSeek V4.1 Flash, GSQ-RCO IQ2_XXS: writes 52 tokens per second, reads 1,744. Hy4.1 Flash, IQ2_M: writes 65 tokens per second, reads 1,894. Agnes 3.1 Flash, IQ2_XXS: writes 264 tokens per second, reads 6,511. Gemma 4 26B-A4B, QAT UD-Q4_K_XL: writes 404 tokens per second, reads 6,434. Gemma 4 31B, Q4_K_S: writes 176 tokens per second, reads 1,110.">
</picture>

<!-- summary: filled in by tools/readme_art.py -->

| Model | Against | Writes | Speedup | Reads up to | Speedup, 2K to 32K prompts | First token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [NemoChonk Nano 95B](benchmarks/nemochonk.md) | Valinor | 237 tok/s | 1.54x | 6,008 tok/s | 1.81x to 2.39x | 155 ms, instead of 250 |
| [Qwen4 35B-A3B, 4-bit](benchmarks/qwen4.md) | Avalon | 312 tok/s | 1.99x | 8,154 tok/s | 1.51x to 4.07x | 99 ms, instead of 171 |
| [Qwen4 35B-A3B, 8-bit](benchmarks/qwen4.md) | Avalon | 209 tok/s | 1.71x | 7,389 tok/s | 1.15x to 5.07x | 169 ms, instead of 468 |
| [Qwen4 35B-A3B, 3-bit](benchmarks/qwen4.md) | Avalon | 315 tok/s | 1.86x | 8,258 tok/s | 1.25x to 2.22x | 96 ms, instead of 154 |
| [Qwen3.8-Flash-Next, 4-bit](benchmarks/flash-next.md) | Avalon | 90 tok/s | 1.31x | 3,260 tok/s | 1.01x to 3.21x | 496 ms, instead of 1027 |
| [Muse Glimmer 1.5 30B, 4-bit](benchmarks/muse.md) | Avalon | 199 tok/s | 2.37x | 1,701 tok/s | 1.48x to 1.64x | 142 ms, instead of 349 |
| [Muse Glimmer 1.5 30B, 3-bit](benchmarks/muse.md) | Avalon | 269 tok/s | 2.50x | 1,566 tok/s | 1.39x to 1.53x | 155 ms, instead of 365 |
| [Qwen3.8-Flash-Next, UD-IQ4_XS](benchmarks/flash-next.md) | not compared | 100 tok/s | | 3,742 tok/s | | 425 ms |
| [Gemma 4 26B-A4B, 4-bit](benchmarks/gemma.md) | not compared | 404 tok/s | | 7,060 tok/s | | 93 ms |
| [Gemma 4 31B, 4-bit](benchmarks/gemma.md) | not compared | 176 tok/s | | 1,170 tok/s | | 203 ms |
| [DeepSeek V4.1 Flash, 2-bit](benchmarks/deepseek.md) | Avalon cannot run it | 52 tok/s | | 2,700 tok/s | | 864 ms |
| [Agnes 3.1 Flash, 2-bit](benchmarks/agnes.md) | not compared | 264 tok/s | | 6,873 tok/s | | 142 ms |
| [Hy4.1 Flash, 2-bit](benchmarks/hy4.md) | not compared | 65 tok/s | | 2,218 tok/s | | 390 ms |

<!-- end of summary -->

**Every task and prompt length:** [NemoChonk](benchmarks/nemochonk.md) · [Qwen4](benchmarks/qwen4.md) · [Muse Glimmer](benchmarks/muse.md) · [Qwen3.8-Flash-Next](benchmarks/flash-next.md) · [DeepSeek V4.1 Flash](benchmarks/deepseek.md) · [Hy4.1 Flash](benchmarks/hy4.md) · [Agnes](benchmarks/agnes.md) · [Gemma 4](benchmarks/gemma.md)<br>
**On other PCs:** [measured by users](benchmarks/community.md), by model and graphics card<br>
**Quality:** [against Avalon and Strata](QUALITY.md)<br>
**Over time:** [from version to version](benchmarks/versions.md) · [older runs](benchmarks/older-runs.md)

## How the comparison was made

One engine after the other on the same PC with the same model file: Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: five passes for each of eight writing tasks at temperature 0.7, eight prompts for each of four lengths.
That is little, so small differences mean nothing. Where the other engine ran in several setups, the faster one counts.
DeepSeek V4.1 Flash ran with Pyroclast only, because Avalon does not support it. The row of Qwen3.8-Flash-Next against Avalon is an older one, with Pyroclast 0.5.8; UD-IQ4_XS is the file that newer versions are measured with.

The models ran against different engines on different days. Compare each model with its rival, not the models with each other.
