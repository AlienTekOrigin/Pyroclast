<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. NemoChonk Nano 95B: writes 192 tokens per second, reads up to 4,791 tokens per second, 173 ms to the first token. Qwen4 35B-A3B in 4 bits: writes 272 tokens per second, reads up to 6,933 tokens per second, 131 ms to the first token.">
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.2.0-257de0" alt="Version 0.2.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-noncommercial-lightgrey" alt="License: noncommercial"></a>
  <a href="#models"><img src="https://img.shields.io/badge/models-NemoChonk%2095B%20%7C%20Qwen4%2035B-d9581c" alt="Models: NemoChonk 95B and Qwen4 35B"></a>
  <a href="#supported-graphics-cards"><img src="https://img.shields.io/badge/GPU-RDNA%203%20%7C%20RDNA%204%20(experimental)-ED1C24?logo=amd" alt="GPU: Radeon RDNA 3, RDNA 4 experimental"></a>
  <a href="#will-it-run-on-my-pc"><img src="https://img.shields.io/badge/OS-Windows%2011%20%7C%20Linux-0078D4" alt="Windows 11 and Linux"></a>
  <img src="https://img.shields.io/badge/Rust-no%20crates-orange?logo=rust" alt="Written in Rust without crates">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991" alt="OpenAI-compatible API">
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#supported-graphics-cards">Graphics cards</a> ·
  <a href="#supported-processors">Processors</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#versions">Versions</a> ·
  <a href="#what-it-can-do">Features</a> ·
  <a href="#will-it-run-on-my-pc">Compatibility</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#limits">Limits</a>
</p>

Pyroclast runs AI models that are larger than your graphics card's memory, entirely on your own PC. It splits the work between one
Radeon and the processor and keeps both busy.

It is an *inference engine*: the program that loads a model and makes it answer. It is written from scratch in Rust, with its own
GPU code for each model it supports, which is where the speed comes from. Chat apps and coding tools connect to it as they would to
OpenAI, except that nothing leaves your computer.

## Models

| | **NemoChonk Nano 95B** | **Qwen4 35B-A3B, 4-bit** | **Qwen4 35B-A3B, 8-bit** |
| --- | --- | --- | --- |
| **Made by** | [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) | the same |
| **Version that runs** | "Uncensored", from [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | the same |
| **Quantization** | MXFP4_MOE | UD-Q4_K_XL | UD-Q8_K_XL |
| **Size** | 95 billion parameters, 53 GB | 35 billion parameters, 36 GB | 35 billion parameters, 62 GB |
| **Writes** | **192 tok/s** | **272 tok/s** | **186 tok/s** |
| **Reads** | up to **4,791 tok/s** | up to **6,933 tok/s** | up to **6,606 tok/s** |
| **First token after** | 173 ms | 131 ms | 166 ms |
| **Longest chat** | 524,288 tokens; up to 1,048,576 with `--kv-spill` (experimental); tested with 249,554 | 524,288 tokens; up to 1,048,576 with `--kv-spill` (experimental); tested with 32,000 | 524,288 tokens; up to 1,048,576 with `--kv-spill` (experimental); tested with 32,000 |
| **Text, tools, JSON, thinking** | ✅ | ✅ | ✅ |
| **Pictures** | ✅ | ✅ | ✅ |
| **Start it with** | `pyroclast serve` | `pyroclast serve --model qwen4-4bit` | `pyroclast serve --model qwen4` |

*Version 0.2.0, measured on an RX 7900 XTX with a Ryzen 9 9950X3D. A token is a piece of text, on average about three quarters of an English word.*

One model runs at a time. NemoChonk also runs from Unsloth's UD-Q4_K_XL file (`--model` with its folder; tested by
[noctrex](https://github.com/noctrex)). Other models, and other quantizations of these, do not work. **Which Qwen4?** The 4-bit file is faster and needs less
RAM, the 8-bit file is closer to the original model. [More about the models](#more-about-the-models)

## Supported graphics cards

| | Graphics card | Memory | Chip |
| --- | --- | --- | --- |
| ✅ | **RX 7900 XTX** | 24 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7900 XT, RX 7900 GRE | 20, 16 GB | RDNA 3, `gfx1100` |
| 🟡 | Radeon PRO W7900, W7800 | 48, 32 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7800 XT, RX 7700 XT, RX 7700, Radeon PRO W7700 | 16, 12, 16, 16 GB | RDNA 3, `gfx1101` |
| 🟡 | RX 7600 XT, RX 7600 | 16, 8 GB ⚠️ | RDNA 3, `gfx1102` |
| 🧪 | RX 9070 XT, RX 9070, RX 9070 GRE | 16 GB | RDNA 4, `gfx1201` |
| 🧪 | Radeon AI PRO R9700, R9600 | 32 GB | RDNA 4, `gfx1201` |
| 🧪 | RX 9060 XT, RX 9060, RX 9050 | 16, 8 ⚠️, 8 GB ⚠️ | RDNA 4, `gfx1200` |
| 🧪 | Graphics inside Ryzen processors, such as Radeon 780M, 890M, 8060S | shared with the PC | RDNA 3 and 3.5, `gfx1103`, `gfx1150` to `gfx1153` |
| ❌ | RX 9050 with 4 GB, RX 6000 and older, NVIDIA, Intel | | |

- ✅ **Tested.** Every speed on this page was measured on this card.
- 🟡 **Should work, but nobody has tried it on such a card yet.** With NemoChonk, the GPU code for these chips gives bit-identical results on an RX 7900 XTX.
- 🧪 **Experimental: never run on this hardware.** RDNA 4 has its own code for its matrix units, tested only by imitating them on an RX 7900 XTX.
  For the graphics inside processors, the RDNA 3 code (`gfx1103`) gave the right results on that card too; the RDNA 3.5 code has only been compiled.
- ⚠️ **8 GB is very tight.** It starts only if other programs use hardly any graphics memory, and may need `--reserve 2`.

Pyroclast finds the card by itself. **Have one that is not tested?** Please run `pyroclast.exe probe` and open an issue with what it prints.
It needs no model.

The checks for cards other than the RX 7900 XTX were made with NemoChonk. Qwen4 has been compiled for all of these chips, but run only on the RX 7900 XTX.

## Supported processors

| | Processor | Uses |
| --- | --- | --- |
| ✅ | **Ryzen 9 9950X3D** | AVX-512, and AVX2 with AVX-512 switched off |
| ✅ | **Ryzen 9 5950X**, on Linux, tested by [tanc](https://github.com/tanc) | AVX2 |
| 🟡 | Ryzen 7000, 8000G and 9000, Ryzen AI 300, Threadripper 7000 and 9000 | AVX-512 |
| 🟡 | Intel Core of the 11th generation, Core X from the 7000 series on, Xeon Scalable | AVX-512 |
| 🟡 | Other Ryzen 1000 to 5000, Threadripper 1000 to 5000 | AVX2 |
| 🟡 | Intel Core of the 4th to 10th generation and from the 12th on, Core Ultra | AVX2 |
| ❌ | Processors without AVX2, such as Intel Core of the 3rd generation and older, AMD FX and many Pentium and Celeron; ARM, such as Snapdragon | |

- ✅ **Tested.** Unless it says otherwise, the speeds on this page were measured with the Ryzen 9 9950X3D.
- 🟡 **Should work, but nobody has reported trying one yet.** Windows 11 itself officially asks for a Ryzen 2000, an 8th-generation Core or newer.

Pyroclast finds out by itself what the processor can do and how many cores it has. The answers are the same either way: AVX2 and AVX-512 give
identical results, to the last bit.

**How much does the processor matter?** Less than one might think, because it mostly waits for RAM. [Measured](docs/bench-results/2026-12-21-avx2/README.md)
on the Ryzen 9 9950X3D:

- **AVX2 instead of AVX-512:** no difference beyond the usual variation.
- **8 cores instead of 16, with AVX2:** NemoChonk reads 8% slower and writes as fast. Qwen4 reads as fast.

An older processor also has slower cores and often slower RAM, so it loses more than that. With the same graphics card, model and settings, tanc's
Ryzen 9 5950X on Linux wrote [about a quarter slower](docs/bench-results/2026-12-21-avx2/README.md#a-processor-without-avx-512), at 110 to 127 tok/s, and read 7% slower at 16K tokens and 21% slower at 4K.

**Intel processors with fast and slow cores:** Pyroclast uses up to 16 cores, the fast ones first. If it seems slow, try `--threads` with the number of fast cores.

## Benchmarks

Each model was measured against a fast llama.cpp-based engine that also runs it on Radeon cards: same PC, same model file, one engine
after the other, with [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`. Unless noted, these runs do not use `--kv-spill`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/overview-dark.svg">
  <img src="docs/img/overview-light.svg" width="880" alt="How many times as fast Pyroclast is. NemoChonk against Avalon-TP: writing 1.74, reading 4.90 at 2K tokens, 3.23 at 8K, 2.64 at 16K, 2.63 at 32K. Qwen4 4-bit against Avalon: writing 1.74, reading 3.39 at 2K tokens, 1.43 at 8K, 1.58 at 16K, 1.29 at 32K. Qwen4 8-bit against Avalon: writing 1.52, reading 5.03 at 2K tokens, 1.92 at 8K, 1.14 at 16K, 1.01 at 32K.">
</picture>

- **Writing:** Pyroclast is 1.74 times as fast with NemoChonk and with Qwen4 in 4 bits, and 1.52 times in 8 bits.
- **Reading:** 2.63 to 4.90 times as fast with NemoChonk and 1.29 to 3.39 times with Qwen4 in 4 bits. In 8 bits it is well ahead on short prompts;
  **at 32K tokens the two are equal** (1.01 times).
- **First token:** 173 ms against 867 ms with NemoChonk, 131 ms against 171 ms with Qwen4 in 4 bits, 166 ms against 468 ms in 8 bits.

`--quick` is only five passes per task, so small differences mean nothing. NemoChonk and Qwen4 ran against different engines on
different days, so compare each model with its rival, not the models with each other.

### NemoChonk Nano 95B

Against [Avalon-TP](https://github.com/chaples55/Avalon-TP), in two setups each for writing and reading.

<a href="docs/img/nemochonk-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/nemochonk-dark.svg">
  <img src="docs/img/nemochonk-light.svg" width="880" alt="NemoChonk: Pyroclast against Avalon-TP. Writing: 191.9 tokens per second on weighted average, 1.74 times as fast. Reading: 2.63 to 4.90 times as fast. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<details>
<summary><b>All NemoChonk numbers and how they were measured</b></summary>

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon-TP<br>DFlash2 drafts | Avalon-TP<br>MTP drafts | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 216.4 | 125.1 | 113.3 | 1.73x |
| Math | 210.8 | 126.7 | 115.7 | 1.66x |
| JSON | 209.2 | 118.1 | 111.3 | 1.77x |
| Code | 196.8 | 111.9 | 108.1 | 1.76x |
| Summary | 181.8 | 116.6 | 112.4 | 1.56x |
| Reasoning | 180.7 | 94.6 | 104.5 | 1.73x |
| Prose | 170.5 | 104.2 | 98.9 | 1.64x |
| Chat | 161.3 | 82.8 | 85.3 | 1.89x |
| **Weighted average** | **191.9** | **110.0** | **107.4** | **1.74x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon-TP<br>blocks of 16,384 | Avalon-TP<br>blocks of 4,096 | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 4,011 | 721 | 818 | 4.90x |
| 8K tokens | 4,767 | 1,477 | 1,176 | 3.23x |
| 16K tokens | 4,791 | 1,814 | 1,330 | 2.64x |
| 32K tokens | 4,682 | 1,783 | 1,311 | 2.63x |

**Time to the first token:** 173 ms against 867 ms (weighted median).

Same thinking effort for both. Pyroclast 0.2.0 ran on 21 December, Avalon-TP on the 20th, before the graphics card's power limit was lowered;
that can only have helped Avalon-TP. Avalon-TP is tuned for other
hardware (RX 7900 XT) and needed a small fix to finish the test here. Its author measured it on one and two RX 7900 XT:
[those numbers](docs/BENCHMARKS.md#betterbench---quick-same-benchmark-as-the-avalon-tp-card).

**Pyroclast's own benchmark** (before version 0.2.0, temperature 0, median of 3)

| Prompt | Reads | Writes | First token after |
| --- | ---: | ---: | ---: |
| 44 tokens | 291 tok/s | 176.0 tok/s | 0.17 s |
| 4,096 tokens | 3,974 tok/s | 149.9 tok/s | 1.06 s |
| 16,360 tokens | 3,839 tok/s | 145.4 tok/s | 4.28 s |

It also passed all 12 sanity checks: following instructions, finding a hidden value, calling tools.

**Very long chats and pictures**, measured one by one with an early version:

| | |
| --- | --- |
| Reading a 249,554-token text (about 25,000 lines) | 101 s, then found all 3 hidden facts |
| Continuing that chat | only what is new gets read |
| Looking at a 640 x 480 picture | 0.35 s |
| Looking at a 1400 x 1000 picture | 2.8 s |

Saved runs: [Pyroclast 0.2.0](docs/bench-results/v0.2.0/README.md) ·
[side by side with Avalon-TP](docs/bench-results/2026-12-20-betterbench-same-pc/README.md) ·
[old against new version](docs/bench-results/2026-12-20-betterbench-faster/README.md) ·
[what made it faster](docs/bench-results/2026-12-20-skip-zeros/README.md) ·
[own benchmark](docs/bench-results/2026-12-20-pyroclast-xtx-193756/README.md) ·
[pictures and long chat](docs/bench-results/2026-12-20-pictures-and-long-chat/README.md)

</details>

### Qwen4 35B-A3B

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the two files.

**4-bit (UD-Q4_K_XL)**

<a href="docs/img/qwen4-4bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/qwen4-4bit-dark.svg">
  <img src="docs/img/qwen4-4bit-light.svg" width="880" alt="Qwen4 4-bit: Pyroclast against Avalon. Writing: 272.2 tokens per second on weighted average, 1.74 times as fast. Reading: 1.29 to 3.39 times as fast. All numbers are in the tables below.">
</picture>
</a>

**8-bit (UD-Q8_K_XL)**

<a href="docs/img/qwen4-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/qwen4-dark.svg">
  <img src="docs/img/qwen4-light.svg" width="880" alt="Qwen4 8-bit: Pyroclast against Avalon. Writing: 186.0 tokens per second on weighted average, 1.52 times as fast. Reading: 5.03 times as fast at 2K tokens, 1.01 times at 32K. All numbers are in the tables below.">
</picture>
</a>

*Click a picture for a wide version.*

<details>
<summary><b>All Qwen4 numbers and how they were measured</b></summary>

#### 4-bit

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Math | 301.3 | 177.4 | 1.70x |
| JSON | 299.7 | 173.8 | 1.72x |
| Summary | 287.1 | 165.9 | 1.73x |
| File edit | 283.6 | 162.1 | 1.75x |
| Reasoning | 278.0 | 139.6 | 1.99x |
| Code | 273.0 | 164.7 | 1.66x |
| Chat | 244.7 | 133.4 | 1.83x |
| Prose | 217.8 | 137.5 | 1.58x |
| **Weighted average** | **272.2** | **156.8** | **1.74x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,413 | 1,598 | 3.39x |
| 8K tokens | 6,733 | 4,693 | 1.43x |
| 16K tokens | 6,933 | 4,388 | 1.58x |
| 32K tokens | 6,790 | 5,271 | 1.29x |

**Time to the first token:** 131 ms against 171 ms (weighted median).

#### 8-bit

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Summary | 211.0 | 119.9 | 1.76x |
| Math | 209.8 | 136.6 | 1.54x |
| File edit | 199.5 | 126.6 | 1.58x |
| JSON | 192.7 | 129.2 | 1.49x |
| Code | 190.8 | 126.3 | 1.51x |
| Reasoning | 173.1 | 122.8 | 1.41x |
| Chat | 162.5 | 106.2 | 1.53x |
| Prose | 160.9 | 106.6 | 1.51x |
| **Weighted average** | **186.0** | **122.5** | **1.52x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,813 | 956 | 5.03x |
| 8K tokens | 6,088 | 3,174 | 1.92x |
| 16K tokens | 6,606 | 5,787 | 1.14x |
| 32K tokens | 6,390 | 6,354 | 1.01x |

**Time to the first token:** 166 ms against 468 ms (weighted median).

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
[Exact settings, caveats and raw results](docs/bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) ·
[Pyroclast 0.2.0](docs/bench-results/v0.2.0/README.md)

</details>

Every number has a saved run behind it: [how they were measured](docs/BENCHMARKS.md).

## Versions

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/versions-dark.svg">
  <img src="docs/img/versions-light.svg" width="880" alt="Pyroclast 0.2.0 against 0.1.0. Reading, average of four prompt lengths: NemoChonk 22% faster, Qwen4 4-bit 2% faster, Qwen4 8-bit 2% faster. Writing: NemoChonk 2% faster, Qwen4 4-bit the same, Qwen4 8-bit 1% slower. All numbers are in the tables below.">
</picture>

What changed in each version is in the [changelog](CHANGELOG.md). `pyroclast --version` tells which one you have.

<details>
<summary><b>All versions in numbers</b></summary>

Tokens per second, in brackets the change against the version before.

<!-- versions: filled in by tools/readme_art.py -->

**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

<!-- end of versions -->

One quick BetterBench run per version and model, on the same PC with the same model files. The texts the models write differ from run to run, so
changes of a few percent mean nothing. Version 0.1.0 with NemoChonk is a run from 21 December, after the graphics card's power limit was lowered,
so that both versions ran under the same conditions. Runs: [0.2.0](docs/bench-results/v0.2.0/README.md) · [0.1.0](docs/bench-results/v0.1.0/README.md)

</details>

## What it can do

<table>
<tr><td nowrap><b>Pictures</b></td><td>Reads screenshots, photos and charts (PNG, JPEG, WebP, BMP and other formats Windows can open). Both models.</td></tr>
<tr><td nowrap><b>Tools</b></td><td>The model can call functions, which is what coding assistants need to edit files and run commands.</td></tr>
<tr><td nowrap><b>Reliable JSON</b></td><td>Give it a JSON schema and the answer fits it, unless the length limit cuts it off.</td></tr>
<tr><td nowrap><b>Thinking, adjustable</b></td><td>Reasoning effort from <code>none</code> to <code>max</code>, delivered separately from the answer.</td></tr>
<tr><td nowrap><b>Long memory</b></td><td>Continues a chat without reading it again, keeps several long chats ready in RAM, and with <code>--kv-spill</code> can hold up to 1,048,576 tokens.</td></tr>
<tr><td nowrap><b>Guessing ahead</b></td><td>Drafts several tokens at once and keeps only what the model would have written anyway.</td></tr>
<tr><td nowrap><b>Repetition control</b></td><td>Frequency, presence and repeat penalties, if you want them.</td></tr>
<tr><td nowrap><b>Private</b></td><td>Only programs on your own PC can connect. Other websites' pages are refused.</td></tr>
</table>

**No shortcuts for speed.** Pyroclast does not make a model smaller or skip any of its experts to be faster.
A built-in check (`pyroclast same`) confirms that guessing ahead leaves the text unchanged. New GPU code for reading Qwen4 prompts was
compared with a slow, exact version: it is as close to it as the code it replaced. Offloading old KV blocks with `--kv-spill` stores the same
numbers; it only changes where they live.

## Will it run on my PC?

Pyroclast was built on one PC with Windows, and [tanc](https://github.com/tanc) has tested it on a second one with Linux. The further yours is from these, the less certain it is to work.

| | Tested | Others |
| --- | --- | --- |
| **Graphics card** | Radeon RX 7900 XTX, 24 GB | See [the list at the top](#supported-graphics-cards). |
| **Processor** | Ryzen 9 9950X3D (16 cores); Ryzen 9 5950X (16 cores), on Linux | AVX2 is required. See [the list at the top](#supported-processors). |
| **RAM** | 96 GB | NemoChonk takes 47 GiB, Qwen4 34 GiB in 4 bits and 53 GiB in 8 bits, parked chats up to 8 GiB more (`--park`), and `--kv-spill` adds its spill size (see [Limits](#limits)). Qwen4 with 64 GB is untested; the 8-bit file will be very tight there. With 64 GB Windows lets a program lock less RAM; Pyroclast then locks what it may. With NemoChonk that is [tested with the limit lowered](docs/bench-results/2026-12-20-page-lock-limit/README.md), not on a PC with 64 GB. If RAM is short, some experts are kept in graphics memory only: Qwen4 in 4 bits then runs with 32 GB of RAM and a 20 GB card (tried by blocking the rest of the test PC's RAM), with up to 32K tokens of context and slower writing. |
| **System** | Windows 11 | **Linux works too:** ported and tested by [tanc](https://github.com/tanc) on Fedora, with NemoChonk. See [Pyroclast on Linux](docs/LINUX-PORT.md). Qwen4 has not been tried there yet. macOS: no. |
| **GPU software** | ROCm 10.2 for Windows | On Linux ROCm 10.2, an earlier version of the port also with 7.10. Other versions are untested. |

**How much graphics memory?** Less graphics memory means that more experts stay with the processor, which makes writing slower but not worse. To see how much
fits, an RX 7900 XTX was limited to the memory of smaller cards (`--card`), with NemoChonk. A real smaller card is also slower in itself:

| Graphics memory | Experts on the card | Writes, on a limited XTX |
| --- | ---: | ---: |
| 24 GB | 4,839 of 14,336 | 173 to 208 tok/s |
| 16 GB | 2,274 | 131 to 174 tok/s |
| 12 GB | 1,230 | 112 to 140 tok/s |
| 8 GB, with `--reserve 2` | 346 | 97 to 121 tok/s |

These are three short rounds each, not the benchmark above. With 8 GB it only starts if other programs use very little graphics memory.
[These runs](docs/bench-results/2026-12-20-betterbench-faster/README.md#cards-with-less-memory) ·
[how the other cards were checked](docs/bench-results/2026-12-20-more-radeons/README.md).

**Programs that can use it**

<table>
<tr><td nowrap><b>opencode</b></td><td>Tested with NemoChonk, including tools and pictures, and briefly with both Qwen4 files</td></tr>
<tr><td nowrap><b>Other OpenAI-compatible apps</b></td><td>Should work with the address <code>http://127.0.0.1:8083/v1</code> and any API key</td></tr>
<tr><td><b>Apps that need <code>/v1/completions</code>, <code>/v1/responses</code> or embeddings</b></td><td>No: only chat completions are offered</td></tr>
</table>

## Getting started

These steps are for Windows. **On Linux,** get the models as below, then follow [Pyroclast on Linux](docs/LINUX-PORT.md).

**1. Lay out the folders.** Pyroclast looks for the models and ROCm next to its own folder. You need only the model you want to use:

```text
AI\
├─ Pyroclast\                 this repository
├─ rocm-10.2\                 ROCm 10.2 for Windows
└─ models\
   ├─ NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE\     NemoChonk, 49.7 GiB
   ├─ NemoChonk-MTP\          its draft head, 3.3 GiB (optional, for speed)
   ├─ NemoChonk-llama\        its picture reader, 3.1 GiB (optional, for pictures)
   └─ Qwen4-35B-A3B-GGUF\     its picture reader, 0.8 GiB (optional, for pictures), and one or both of:
      ├─ UD-Q4_K_XL\          Qwen4 in 4 bits, 33.7 GiB (its draft head is inside)
      └─ UD-Q8_K_XL\          Qwen4 in 8 bits, 58.0 GiB, and its draft head, 1.9 GiB (optional, for speed)
```

**2. Download a model** with the [Hugging Face command line tool](https://huggingface.co/docs/huggingface_hub/guides/cli), from the `AI` folder:

NemoChonk:

```powershell
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" --local-dir models
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir models\NemoChonk-MTP
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir models\NemoChonk-llama
```

Qwen4 in 4 bits, with its picture reader:

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-GGUF
```

Qwen4 in 8 bits, with its picture reader (the draft head has to lie next to the model, hence the last line):

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q8_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models\Qwen4-35B-A3B-GGUF
move models\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf models\Qwen4-35B-A3B-GGUF\UD-Q8_K_XL
```

**3. Build it.** You need [Rust](https://rustup.rs). In the `AI` folder:

```powershell
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
target\release\pyroclast.exe probe      # is the card recognized, and does it behave as expected?
```

**4. Start it.** On the test PC it is ready after about 20 seconds. Close other programs that use a lot of graphics memory first.

```powershell
target\release\pyroclast.exe serve                       # NemoChonk
target\release\pyroclast.exe serve --model qwen4-4bit    # or Qwen4 in 4 bits
target\release\pyroclast.exe serve --model qwen4         # or Qwen4 in 8 bits
```

**5. Say hello,** from a second window:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello! Who are you?" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8083/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

The old Windows PowerShell 5 may garble curly quotes and accents; the answer itself is fine.

<details>
<summary><b>Use it in opencode</b></summary>

Add this to `opencode.json` (tested with opencode 2.5.1), then pick the model that is running under
**Pyroclast (local)** in the model list:

```json
{
  "providers": {
    "pyroclast": {
      "name": "Pyroclast (local)",
      "package": "aisdk:@ai-sdk/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8083/v1", "timeout": false },
      "models": {
        "nemochonk-nano-95b": {
          "modelID": "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE",
          "name": "NemoChonk Nano 95B",
          "settings": { "reasoningEffort": "low" },
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 524288, "input": 458752, "output": 65536 }
        },
        "qwen4-35b": {
          "modelID": "Qwen4-35B-A3B-UD-Q8_K_XL",
          "name": "Qwen4 35B-A3B, 8-bit",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 524288, "input": 458752, "output": 65536 }
        },
        "qwen4-35b-4bit": {
          "modelID": "Qwen4-35B-A3B-UD-Q4_K_XL",
          "name": "Qwen4 35B-A3B, 4-bit",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 524288, "input": 458752, "output": 65536 }
        }
      }
    }
  }
}
```

</details>

<details>
<summary><b>Start options</b></summary>

| Option | Default | Meaning |
| --- | --- | --- |
| `--ctx` | 524288 | longest chat, in tokens; set 1048576 for a one-million-token chat with `--kv-spill` |
| `--reserve` | 4 or more; less on cards under 20 GB | GiB of graphics memory left for Windows and other programs |
| `--gpu` | the largest supported card | which graphics card to use, by number |
| `--threads` | the processor's cores, at most 16 | processor threads for the experts |
| `--simd` | the best there is | `avx2` or `avx512`: instructions for the experts on the processor |
| `--card` | all there is | use no more graphics memory than a card with this many GiB has |
| `--park` | 8 | GiB of RAM for keeping other chats ready (0 = off) |
| `--kv-spill` | 0 | GiB of page-locked RAM for old KV blocks (0 = off); rounded down to multiples of 32 MiB (NemoChonk) or 90 MiB (Qwen4); see the long chats note under Limits |
| `--kv-window` | auto | 4096-position KV blocks kept in graphics memory when `--kv-spill` is on; rounded down to a power of two and at least 1 plus the chunk's blocks |
| `--ram` | what is free | GiB of RAM Pyroclast may use, including `--kv-spill` and `--park`. If the experts do not fit, some are kept in graphics memory only |
| `--port` | 8083,8082 | ports to listen on |
| `--hosts` | none | names under which a proxy on this PC, such as llama-swap, is reached, separated by commas. Not needed for `localhost` and plain addresses, except if a web page served by the proxy is to use Pyroclast |
| `--model` | nemochonk | `nemochonk`, `qwen4` (8-bit), `qwen4-4bit`, or a model folder |
| `--draft` | found by itself | draft head: a folder for NemoChonk, a file for Qwen4, or `off` |
| `--eyes` | found by itself | picture reader file, or `off` |

`pyroclast.exe` without arguments lists all commands, such as `chat` for a single question without a server.

</details>

<details>
<summary><b>API reference</b></summary>

`POST /v1/chat/completions`, streaming or not. Also `/v1/models`, `/health`, `/stats` and `/props`. While the model loads, `/health` answers with
code 503 and `"status":"loading"`; chat requests wait until it is ready.

| Setting | Notes |
| --- | --- |
| `temperature`, `top_p`, `min_p`, `top_k`, `seed` | choosing words |
| `max_tokens`, `stop` | ending an answer |
| `reasoning_effort` | `none`, `low`, `high`, `max` |
| `tools`, `tool_choice` | function calls |
| `response_format` | `json_object` or `json_schema`. The model does not see the schema, so describe what you want in the prompt. Refused with error 400: `not`, `patternProperties`, `uniqueItems`, `contains`, `multipleOf`, `if`. `oneOf` counts as `anyOf`. |
| `frequency_penalty`, `presence_penalty` | over the answer so far |
| `repeat_penalty` with `repeat_last_n` | as in llama.cpp, over the last 64 tokens |
| `repetition_penalty` | as in vLLM, over everything |

**Pictures** go into user messages or tool results as base64 `data:` URLs; links are not fetched. NemoChonk: the longer side is reduced to
1,540 pixels, every 28 x 28 pixels take one token, at most about 3,100 per picture. Qwen4: every 32 x 32 pixels take one token; pictures are
reduced to at most 4,096 tokens, about 4 megapixels.

Answers carry OpenAI's `usage` and llama.cpp's `timings`.

</details>

## How it works

Both models are a *mixture of experts*: thousands of small networks, of which each token needs only a few. Pyroclast uses that. All
experts lie in RAM, and the most useful ones are also on the graphics card, changing as the topic changes. With 24 GB of
graphics memory that is about a third of NemoChonk's 14,336 experts about half of Qwen4's 10,240 in 8 bits and three quarters of them in 4 bits.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/flow-dark.svg">
  <img src="docs/img/flow-light.svg" width="880" alt="Diagram: your chat is read in blocks; for every layer the graphics card and the processor work at the same time; out come the next tokens for the answer; a draft head guesses what follows, and the guesses are checked in the next pass.">
</picture>

1. **Reading.** Prompts go through the graphics card in large blocks, with missing experts streamed in from RAM.
2. **Writing.** The graphics card and the processor work on the same layer at the same time, each on the experts it holds.
3. **Guessing ahead.** A small draft model suggests the next tokens, and repeated text is suggested from earlier on. The big
   model checks several at once. A guess counts only if it is the very token the model picks itself.
4. **JSON.** If a token would break the required form, it is drawn again among the allowed ones.
5. **Pictures.** A separate network (30 layers for NemoChonk, 27 for Qwen4) turns a picture into tokens. It borrows graphics memory only while it works.

## More about the models

Quantization stores a model's numbers in fewer bits so that it fits into memory.

<details>
<summary><b>NemoChonk Nano 95B</b></summary>

| | |
| --- | --- |
| **Name** | NemoChonk Nano 95B A7B Preview, Uncensored, MXFP4_MOE |
| **On disk** | 49.7 GiB (53 GB), GGUF in two files |
| **Type** | Mixture of experts: 40 layers, 28 of them with 512 experts each, 14,336 in total. Each token uses 10 per layer, about 7 billion parameters. |
| **Context** | 1,048,576 tokens by design; Pyroclast supports 524,288 by default and up to 1,048,576 with `--kv-spill` (see Limits) |
| **License** | Mistral 5 Ecosystem Open-Weight License (comes with the model) |

> [!IMPORTANT]
> "Uncensored" means that its makers removed much of the original model's refusal behavior. Judge its answers accordingly.

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | MXFP4 (4-bit floating point with a shared scale per 32 numbers) | about 95% |
| Attention and all other large layers | Q8_0 (8-bit) | about 5% |
| Routing and normalization | 32- and 16-bit | under 0.1% |
| Draft head (guesses ahead), separate file | Q8_0 and MXFP4 | 3.3 GiB |
| Picture reader, separate file | BF16 (16-bit) | 3.1 GiB |

</details>

<details>
<summary><b>Qwen4 35B-A3B</b></summary>

| | |
| --- | --- |
| **Name** | Qwen4 35B-A3B, UD-Q4_K_XL or UD-Q8_K_XL |
| **On disk** | 4-bit: 33.7 GiB (36 GB); 8-bit: 58.0 GiB (62 GB); GGUF in two files each |
| **Type** | Mixture of experts: 40 layers with 256 experts each, 10,240 in total. Each token uses 8 per layer and a shared one, about 3 billion parameters. 30 layers use linear attention; the other 10 look back at the most relevant parts of the chat. |
| **Context** | 1,048,576 tokens by design; Pyroclast supports 524,288 by default and up to 1,048,576 with `--kv-spill` (see Limits) |
| **License** | Apache 2.0 |

The 8-bit file:

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | mostly Q8_0 (8-bit), some BF16 (16-bit) | about 58% |
| Word table for the layers | Q8_0 | about 35% |
| Attention and everything else | BF16 and Q8_0, a little in 32-bit | about 7% |
| Draft head (guesses ahead), separate file | Q8_0 | 1.9 GiB |
| Picture reader, separate file, for both | BF16 (16-bit) | 0.8 GiB |

In the 4-bit file the experts have 4 to 6 bits, the word table for the layers 4 and the output layer 6; its draft head is inside. On 1,000 positions
of ordinary text the two files agree on the most likely next token 956 times.

</details>

## Limits

- **One answer at a time.** Further requests wait their turn.
- **One model and one graphics card at a time.** To change the model, stop Pyroclast and start it with the other one.
- **Long chats with `--kv-spill`:** keeps old KV blocks in RAM so 500,000 and 1,000,000 token chats can fit; the KV numbers are exact, but long chats are much slower. See "Long chats with `--kv-spill`" below.
- **Two models, in three files.** Every model needs its own GPU code, so others cannot simply be loaded.
- **Large pictures take time with Qwen4:** 0.1 s for 500 x 380 pixels, 1.1 s for 1500 x 900, about 9 s for the largest.
- **The answers are the model's.** It can be wrong, above all when asked for one line among thousands of nearly identical ones.
- Not offered: several answers per request (`n` > 1), video and sound, links to pictures, access from other PCs.

### Long chats with `--kv-spill`

A chat's KV cache is the model's memory of the tokens it has already read.
Normally it lives in graphics memory and grows with the chat.
A chat of half a million or one million tokens is too large for 24 GB of graphics memory.
With `--kv-spill`, the keys used to find relevant old tokens and the newest KV blocks stay in graphics memory.
Older KV blocks live in page-locked RAM, and the graphics card reads them when the model looks back at earlier tokens.
This is what makes 500,000 and 1,000,000 token chats possible on this card.

**The two options**

- `--kv-spill GIB` (default `0`, off): enables streaming and reserves that many GiB of page-locked RAM for old KV blocks.
  The value is rounded down to whole spill blocks: 32 MiB on NemoChonk and 90 MiB on Qwen4.
  A value below one block is an error.
  The rounded amount is allocated at startup and counts against system RAM, the Windows page-lock limit, and the `--ram` budget.
- `--kv-window N` (default `0`, automatic): sets how many 4096-position KV blocks stay in the graphics-memory ring.
  `N` is rounded down to a power of two and must be at least `1 + ceil(chunk / 4096)`.
  With the default `--chunk 16384` that minimum is 5, so an explicit window must be 8 or more; with `--chunk 4096`, `--kv-window 2` works.
  A window that does not fit in the graphics memory left for the arena is rejected at startup.
  `--kv-window` does nothing while `--kv-spill` is `0`.

Other options interact with these:

- `--ctx` sets the wanted chat length, default 524,288; raise it to `1048576` for a one-million-token chat.
- `--chunk` sets the prompt block size, default 16,384, and so sets the smallest window through `1 + ceil(chunk / 4096)`.
- `--reserve` sets the graphics memory left for Windows and other programs; a lower reserve leaves more room for the window and experts.
- `--park` keeps other chats in system RAM; lower `--park` when `--kv-spill` takes a large part of the RAM budget.

When `--kv-window` is automatic, Pyroclast tries to keep the whole `--ctx` in graphics memory, rounded up to a power of two.
It never picks more than fits beside the prompt scratch, 64 reserved expert slots, and the first indexer block.
If that window is too small for one prompt chunk, it halves `--chunk` down to 256 and tries again.
The automatic choice often keeps the whole context in graphics memory and leaves the spill unused; set `--kv-window` yourself when you want offloading.

**What is kept where**

Each 4096-token block has two parts:

- **Indexer keys**: always in graphics memory, in a stack just below the window ring; 8 MiB per block on NemoChonk (8 layers x 1 MiB) and 2.5 MiB on Qwen4 (10 layers x 0.25 MiB).
- **K/V data**: the newest blocks are in the window ring, older blocks are in the spill; 32 MiB per block on NemoChonk and 90 MiB on Qwen4, with Qwen4's rope key kept with its K/V.

The window ring has `W` slots, and block number `b` sits in slot `b mod W`; `W` is a power of two.
The oldest block is copied as raw bytes from its slot to the spill when the chat grows past `W` blocks, and its slot is then free for the next block.
The spill keeps the same block layout and each block stays at its absolute block number.
When attention needs a token in a spilled block, the kernel reads its K/V directly from the page-locked RAM over PCIe.
The indexer stack and its lookup always stay in graphics memory.

At startup the KV layout uses `W` window blocks plus one indexer block in graphics memory.
Each further 4096 positions adds one indexer block, 8 MiB on NemoChonk or 2.5 MiB on Qwen4, instead of a full old-style KV block of 40 MiB or 92.5 MiB.
The rest of the arena holds prompt scratch and expert slots.
This is why streaming leaves more room for experts as the context grows, and also why the set of experts in graphics memory differs from a non-streamed run.

The largest usable context is the smallest of `--ctx`, the model's context length, `(W + spill_blocks) * 4096`, and the number of indexer blocks that fit after the window, prompt scratch, and reserved expert slots.
The startup line prints `KV streaming: window of W blocks (...) spill of S blocks (...)`, and the `ready` line prints `context up to ...`.
To reach 1,000,000 tokens you need `--ctx 1048576` and enough `--kv-spill`; the default `--ctx` is 524,288.

A rewind into a checkpoint inside a spilled block copies the affected blocks from the spill back into window slots.
Parked chats keep their indexer stack and full blocks in normal RAM, separately from the spill.
`reset` starts again with an empty window; old spill bytes are ignored and overwritten later.

**Exactness**

The spill does not compress the numbers.
The KV values are copied exactly as they are.
If the same experts stay in graphics memory, the model's scores for the next word are exactly the same.
Offloading changes how many expert slots fit in graphics memory, however, so some experts run on the processor instead of the card.
The two expert paths round their sums slightly differently.
The difference is very small and does not lower the model's quality, but over half a million or a million tokens a close call can choose a different word.
After that, the rest of the answer follows the new word.
`check` and `same` still pass for the offloaded engine.

| Chat length | NemoChonk | Qwen4 |
| --- | --- | --- |
| `524,288` tokens | `--ctx 524288 --kv-spill 4 --kv-window 8` | `--ctx 524288 --kv-spill 11 --kv-window 8` |
| `1,048,576` tokens | `--ctx 1048576 --kv-spill 8 --kv-window 8` | `--ctx 1048576 --kv-spill 22 --kv-window 8` |

These values are for the default prompt chunk of 16,384 tokens and a window of 8 blocks (8 x 4096 = 32,768 positions).
With `--chunk 4096 --kv-window 2`, NemoChonk still needs 4 and 8 GiB of spill, and Qwen4 needs 12 and 23 GiB.
With a small window, the default `--kv-spill 1` only reaches about 139,000 tokens on NemoChonk and about 53,000 on Qwen4; the automatic window can hold more in graphics memory when VRAM permits.
A larger window keeps more KV in graphics memory and makes long-chat attention faster, but leaves fewer experts on the card.
An 8-block window keeps only the newest 32,768 positions in graphics memory, so at 500,000 or 1,000,000 tokens almost all attended keys are read from RAM.

**Graphics memory saved**

The tables below show the KV cache in graphics memory at the full context, and how much that is less than the default non-streamed cache.
The saving equals the K/V bytes moved to page-locked RAM; the indexer stack stays in graphics memory.
KV graphics memory here is only the window ring plus the indexer stack, not prompt scratch, model weights, or experts.
The `--kv-spill` column is the option value needed, rounded up to whole spill blocks; window 2 requires `--chunk 4096`, and the other rows use the default `--chunk 16384`.
At shorter contexts a large window can use more graphics memory than the non-streamed cache; these values are for the full context shown.

NemoChonk:

| `--kv-window` | 524,288 tokens: KV VRAM (saving) | `--kv-spill` | 1,048,576 tokens: KV VRAM (saving) | `--kv-spill` |
| --- | --- | ---: | --- | ---: |
| off | 5.00 GiB (baseline) | - | 10.00 GiB (baseline) | - |
| 2 | 1.06 GiB (saves 3.94 GiB, 79%) | 4 | 2.06 GiB (saves 7.94 GiB, 79%) | 8 |
| 8 | 1.25 GiB (saves 3.75 GiB, 75%) | 4 | 2.25 GiB (saves 7.75 GiB, 78%) | 8 |
| 32 | 2.00 GiB (saves 3.00 GiB, 60%) | 3 | 3.00 GiB (saves 7.00 GiB, 70%) | 7 |
| 64 | 3.00 GiB (saves 2.00 GiB, 40%) | 2 | 4.00 GiB (saves 6.00 GiB, 60%) | 6 |
| 128 | 5.00 GiB (saves nothing) | - | 6.00 GiB (saves 4.00 GiB, 40%) | 4 |

Qwen4:

| `--kv-window` | 524,288 tokens: KV VRAM (saving) | `--kv-spill` | 1,048,576 tokens: KV VRAM (saving) | `--kv-spill` |
| --- | --- | ---: | --- | ---: |
| off | 11.56 GiB (baseline) | - | 23.13 GiB (baseline) | - |
| 2 | 0.49 GiB (saves 11.07 GiB, 96%) | 12 | 0.80 GiB (saves 22.32 GiB, 97%) | 23 |
| 8 | 1.02 GiB (saves 10.55 GiB, 91%) | 11 | 1.33 GiB (saves 21.80 GiB, 94%) | 22 |
| 32 | 3.13 GiB (saves 8.44 GiB, 73%) | 9 | 3.44 GiB (saves 19.69 GiB, 85%) | 20 |
| 64 | 5.94 GiB (saves 5.63 GiB, 49%) | 6 | 6.25 GiB (saves 16.88 GiB, 73%) | 17 |
| 128 | 11.56 GiB (saves nothing) | - | 11.88 GiB (saves 11.25 GiB, 49%) | 12 |

On NemoChonk one expert slot takes 3.19 MiB, so the 3.75 GiB saved by an 8-block window at 524,288 tokens is room for about 1,200 more experts in graphics memory; at 1,048,576 tokens its 7.75 GiB saving is about 2,490 more experts.

**Sensible starting settings**

Keep the default prompt chunk of 16,384 unless VRAM is very tight: it needs a window of 8 blocks or more.

| Use | Flags |
| --- | --- |
| NemoChonk, 500k tokens | `--ctx 524288 --kv-spill 4 --kv-window 8` |
| NemoChonk, 1M tokens | `--ctx 1048576 --kv-spill 8 --kv-window 8` |
| Qwen4 4-bit, 500k tokens | `--ctx 524288 --kv-spill 11 --kv-window 8 --park 0` |
| Qwen4 4-bit, 1M tokens | `--ctx 1048576 --kv-spill 22 --kv-window 8 --park 0` |

What each setting uses and buys at its full length:

| Setting | KV in graphics memory (saving) | Spill in page-locked RAM | Model plus spill in RAM | Extra experts in graphics memory |
| --- | --- | --- | --- | --- |
| NemoChonk 500k | 1.25 GiB (saves 3.75 GiB) | 4 GiB allocated, 3.75 GiB used | about 51 GiB (47 + 4) | about 1,200 |
| NemoChonk 1M | 2.25 GiB (saves 7.75 GiB) | 8 GiB allocated, 7.75 GiB used | about 55 GiB (47 + 8) | about 2,490 |
| Qwen4 4-bit 500k | 1.02 GiB (saves 10.55 GiB) | 11 GiB allocated, 10.55 GiB used | about 45 GiB (34 + 11) | more fit, depending on the file |
| Qwen4 4-bit 1M | 1.33 GiB (saves 21.80 GiB) | 22 GiB allocated, 21.80 GiB used | about 56 GiB (34 + 22) | more fit, depending on the file |

The model plus spill column uses the model RAM from the compatibility table and does not include parked chats.
NemoChonk with the default `--park 8` can use up to 8 GiB more.
Qwen4 8-bit at 500k with `--kv-spill 11 --park 0` uses about 64 GiB of RAM (53 + 11), close to the 76 GiB page-lock limit.
At 1M it would use about 75 GiB (53 + 22), too tight; use the 4-bit file there.

Start with an 8-block window: it gives most of the VRAM saving without making the minimum window too large.
A window of 16 or 32 keeps more KV in graphics memory and reduces PCIe reads, but leaves fewer expert slots.
A window of 2 saves little extra graphics memory and requires `--chunk 4096`, which lowers prompt reading speed.

Long chats are much slower than short chats in this version.
The program does not prepare a copy of spilled KV in advance yet: the part of the model that looks back at earlier tokens reads it from RAM over the link between the card and RAM (PCIe) while it runs.
When almost every attended key is spilled, one generated token reads about 16 MiB for NemoChonk or 40 MiB for Qwen4 over PCIe, plus waiting time.
Reading a 500,000 or 1,000,000 token prompt moves far more data, so expect minutes or more rather than seconds.
Measure the real speed on your PC before relying on a one-million-token session.

Spilled KV lives in page-locked RAM: normal RAM that Windows lets the graphics card read directly.
Windows lets one program page-lock about 76 GiB on a 96 GB PC.
NemoChonk at 1,048,576 tokens adds about 8 GiB of spill to its normal memory use, which fits.
Qwen4 in 8 bits already uses about 53 GiB of RAM, so adding about 22 GiB of spill is very tight and may exceed the page-lock limit; some experts then fall back to a slower transfer path.
Use Qwen4 in 4 bits, or lower `--park`, if RAM or the page-lock limit runs short.
Pyroclast's documented context is 524,288 tokens; treat 1,048,576 as experimental.
The model's own long-context quality is separate from offloading: the numbers are exact, but a one-million-token chat can still lose details the model would keep at shorter lengths.

## For developers

<details>
<summary><b>Source code and checks</b></summary>

| Where | What |
| --- | --- |
| `src/engine.rs` | the engine: reading, writing, expert cache, guessing |
| `src/nemochonk/`, `src/qwen4/` | each model's weights, its layers and its experts on the processor (`avx512.rs`, `avx2.rs`) |
| `kernels/` | the GPU code (C++/HIP), compiled by `build.rs` |
| `src/picture.rs`, `src/qwen4/eyes.rs` | opening pictures; the picture readers |
| `src/grammar.rs` | JSON schemas as rules for the next token |
| `src/server.rs`, `src/prompt.rs` | the server, chat layout and tool calls |
| `tools/` | tests, benchmark and the drawings on this page |

```powershell
cargo test --release                      # unit tests
python tools\server_test.py               # a running server, from outside
python tools\bench.py                     # the standard benchmark, with a running server
tools\run.ps1 "same --at 5000" 150        # guessing on and off give the same text
tools\run.ps1 "same --json any" 150       # the same for JSON answers
tools\run.ps1 "check --at 9000" 150       # writing one by one and reading in blocks agree
target\release\pyroclast.exe attn-test    # Qwen4's attention for prompts alone, against 64-bit arithmetic, without the model
cargo build --release --features as-rdna4 --target-dir target\as-rdna4   # RDNA 4 code on an RDNA 3 card, slow, for tests
python tools\version_bench.py --models ..\models   # BetterBench of this version with every model, for the charts
python tools\readme_art.py                # redraws the charts from the saved results and prints the tables
```

The build contains GPU code for ten chips. `PYROCLAST_CHIPS=gfx1201` (a list with commas) builds only what you need.

Stop the server before `same` and `check`: only one engine fits on the graphics card. Both use the engine's own source as
text unless you pass `--text FILE`; compare two versions with the same file. The rules for changes are in [AGENTS.md](AGENTS.md).

`pyroclast.ps1` starts and stops the server on the author's PC, together with other engines that are not part of this repository.
On Linux `run.sh` and `tools/run.sh` take the place of the PowerShell scripts.

</details>

## License and credits

Pyroclast is free for noncommercial use under its [own license](LICENSE), © 2026 AlienTekOrigin. Selling it or using it in a
paid product or service is not allowed.

The model files are not part of this repository and have their own license. Thanks to Mistral AI for NemoChonk and Qwen for
Qwen4, AtomicChat and Unsloth for the GGUF files, GGZ14 for BetterBench, chaples55 for Avalon-TP and its published numbers, and
freriadoc for Avalon. The Linux version is the work of [tanc](https://github.com/tanc).