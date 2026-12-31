<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. NemoChonk Nano 95B, Uncensored MXFP4: writes 225 and reads up to 5,495 tokens per second, first token after 163 ms; Qwen4 35B-A3B, UD-Q4_K_XL: writes 306 and reads up to 7,779 tokens per second, first token after 105 ms; Qwen3.8-Flash-Next, UD-Q4_K_XL: writes 90 and reads up to 3,260 tokens per second, first token after 496 ms; Muse Glimmer 1.5 30B, Unbound Q4_K_M: writes 177 and reads up to 1,682 tokens per second, first token after 134 ms; Gemma 4 26B-A4B, QAT UD-Q4_K_XL: writes 384 and reads up to 6,510 tokens per second, first token after 99 ms; Gemma 4 31B, Q4_K_S: writes 159 and reads up to 1,134 tokens per second, first token after 206 ms; DeepSeek V4.1 Flash, GSQ-RCO IQ2_XXS: writes 48 and reads up to 2,176 tokens per second, first token after 854 ms">
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.7.6-257de0" alt="Version 0.7.6"></a>
  <a href="docs/HARDWARE.md"><img src="https://img.shields.io/badge/GPU-RDNA%203%20%7C%20RDNA%202%20and%204%20(experimental)-ED1C24?logo=amd" alt="GPU: Radeon RDNA 3; RDNA 2 and 4 experimental"></a>
  <a href="docs/HARDWARE.md#ram-and-system"><img src="https://img.shields.io/badge/OS-Windows%2011%20%7C%20Linux-0078D4" alt="Windows 11 and Linux"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/alientekorigin"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" height="40" alt="Buy me a coffee"></a>
</p>

<p align="center">
  <b><a href="#getting-started">Getting started</a></b> ·
  <a href="#models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#will-it-run-on-my-pc">Hardware</a> ·
  <a href="#documentation">Documentation</a>
</p>

Pyroclast runs large AI models on your own PC with one AMD Radeon card. It is written from scratch in Rust, with its own GPU code for every
model it supports. You use it on a page in your browser: get a model there, start it, chat, and watch what it does. Chat apps and coding tools connect to it as they would to OpenAI,
except that what you write stays on your computer.

<p align="center">
  <a href="docs/USAGE.md#page-in-the-browser"><img src="docs/img/page-status.png" width="880" alt="The Status page of Pyroclast with 4-bit Qwen4 at work: reading 5,737 and writing about 420 tokens per second in total, four agents with their speeds, graphs of the last minute, what limits the speed, the load of the PC and what fills the graphics memory"></a><br>
  <sub>Version 0.7.3 with 4-bit Qwen4 and four agents at once on an RX 7900 XTX. <a href="docs/USAGE.md#page-in-the-browser">More about the page</a></sub>
</p>

> [!NOTE]
> **Testers wanted:** the page on Linux, where it has not been tried yet; [NemoChonk and 8-bit Qwen4 with 32 GB of RAM](docs/bench-results/2026-12-23-experts-on-ssd/README.md) and an SSD, and
> [4-bit Qwen4 with 32 GB](docs/bench-results/2026-12-22-table-on-ssd/README.md) and a 12 or 16 GB card, both only measured by limiting a bigger PC ([tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/29));
> and the [RX 6000 series](docs/HARDWARE.md#testing-on-an-rx-6000).

## Models

| | Model family | What runs | Needs | Longest chat |
| --- | --- | --- | --- | ---: |
| <img src="docs/img/makers/mistral.svg" width="28" alt="Mistral AI"> | **[NemoChonk Nano 95B](docs/MODELS.md#nemochonk-nano-95b)** | the original and [finetunes](docs/MODELS.md#nemochonk-finetunes-and-other-files) | 28 GiB of RAM (2-bit) to 47 GiB (4-bit), or 32 GB and an SSD | 1,048,576 tokens |
| <img src="docs/img/makers/qwen.svg" width="28" alt="Qwen"> | **[Qwen4 35B‑A3B](docs/MODELS.md#qwen4-35b-a3b)** | the original and [finetunes](docs/MODELS.md#qwen4-finetunes-and-other-files) | 29 GiB of RAM (3-bit) to 53 GiB (8-bit), or 32 GB and an SSD | 675,840 tokens |
| <img src="docs/img/makers/qwen.svg" width="28" alt="Qwen"> | **[Qwen3.8‑Flash‑Next](docs/MODELS.md#qwen38-flash-next)** | the original and [finetunes](docs/MODELS.md#qwen38-flash-next-finetunes-and-other-files) | 96 GB of RAM, a 24 GB card and an SSD | 262,144 tokens |
| <img src="docs/img/makers/meta.svg" width="28" alt="Meta"> | **[Muse Glimmer 1.5 30B](docs/MODELS.md#muse-glimmer-15-30b)** | the original and [finetunes](docs/MODELS.md#muse-finetunes-and-other-files) | a card with 16 GB (3-bit) to 24 GB (4-bit) | 761,856 tokens |
| <img src="docs/img/makers/deepseek.svg" width="28" alt="DeepSeek"> | **[DeepSeek V4.1 Flash](docs/MODELS.md#deepseek-v41-flash)** | one 2-bit file | 96 GB of RAM, a 24 GB card and a fast SSD | 1,048,576 tokens |
| <img src="docs/img/makers/gemma.svg" width="28" alt="Google Gemma"> | **[Gemma 4](docs/MODELS.md#gemma-4)** | 26B-A4B and 31B, 4-bit | a 24 GB card | 262,144 tokens (31B: 35,840) |

All of them read pictures, call tools, answer in JSON and think before they answer, if you want. Finetunes run in the common formats; the page checks a file before you download it.
The longest chat is what fitted on a card with 24 GB, with the smallest file of the family; larger files leave less room. [Which file to take, and all tested ones](docs/MODELS.md#which-one)

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/models-dark.svg">
    <img src="docs/img/models-light.svg" width="880" alt="How fast Pyroclast is on an RX 7900 XTX. NemoChonk Nano 95B, Uncensored MXFP4: writes 225 tokens per second, reads 5,175. Qwen4 35B-A3B, UD-Q4_K_XL: writes 306 tokens per second, reads 7,287. Qwen4 35B-A3B, UD-Q8_K_XL: writes 211 tokens per second, reads 6,550. Qwen4 35B-A3B, UD-Q3_K_XL: writes 324 tokens per second, reads 7,309. Qwen3.8-Flash-Next, UD-Q4_K_XL: writes 90 tokens per second, reads 2,716. Muse Glimmer 1.5 30B, Unbound Q4_K_M: writes 177 tokens per second, reads 1,650. Muse Glimmer 1.5 30B, GSQ-RCO IQ3_XXS: writes 241 tokens per second, reads 1,548. Gemma 4 26B-A4B, QAT UD-Q4_K_XL: writes 384 tokens per second, reads 5,933. Gemma 4 31B, Q4_K_S: writes 159 tokens per second, reads 1,079. DeepSeek V4.1 Flash, GSQ-RCO IQ2_XXS: writes 48 tokens per second, reads 1,549.">
</picture>

Reading speed depends on the length of the prompt. With Qwen4, long ones are no slower: [130,000 tokens are read as fast as 32,000](docs/bench-results/2026-12-22-long-prompts/README.md).
One quick run each, so small differences mean nothing.

**Writing code:** where a coding tool shows files and the model repeats parts of them, 0.5.5 is [7 to 21% faster than 0.5.3](docs/bench-results/2026-12-23-copies/README.md#with-version-055).

**[All numbers](docs/BENCHMARKS.md)** · [NemoChonk](docs/benchmarks/nemochonk.md) · [Qwen4](docs/benchmarks/qwen4.md) · [Muse Glimmer](docs/benchmarks/muse.md) · [Qwen3.8-Flash-Next](docs/benchmarks/flash-next.md) · [DeepSeek](docs/benchmarks/deepseek.md) · [Gemma 4](docs/benchmarks/gemma.md) · [from version to version](docs/benchmarks/versions.md)

**On other PCs:** [speeds measured by users](docs/benchmarks/community.md), by model and graphics card, from the RX 6800M in a laptop to the RX 7900 XTX.

## Will it run on my PC?

| | Graphics card | Processor | System |
| --- | --- | --- | --- |
| ✅ **Tested**, some with [certain models only](docs/HARDWARE.md#graphics-cards) | RX 7900 XTX, RX 7900 XT, RX 7800 XT, RX 9070 XT, RX 9060 XT, RX 6950 XT, RX 6800 XT, RX 6800M | Ryzen 9 9950X3D and 5950X, Ryzen 7 5700X, 5800X3D and 7700 | Windows 11, Windows 10 (one report), Linux (the page not yet) |
| 🟡 **Should work** | other RX 7000 and Radeon PRO W7000 | any other with AVX2 | |
| 🧪 **Experimental** | other RX 6000 from the RX 6600 up, other RX 9000, graphics inside Ryzen processors | | |
| ❌ **No** | RX 6500 XT, RX 6400, RX 5000 and older, NVIDIA, Intel | without AVX2, ARM | macOS |

Building it needs ROCm 10.2. On Windows, running it needs only a current graphics driver. [Every card, processor and memory size in detail](docs/HARDWARE.md)

## Getting started

For Windows. On Linux, follow [Pyroclast on Linux](docs/LINUX-PORT.md#building-and-running) or use [Docker](docs/DOCKER.md).

**1. Make a folder** `AI` with ROCm 10.2 for Windows in `AI\rocm-10.2`. If you have installed ROCm already, skip that: `HIP_PATH`, which its installer sets, is enough.

**2. Build Pyroclast.** You need [Rust](https://rustup.rs). In the `AI` folder:

```powershell
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
```

That builds for the graphics card in your PC. After changing the card, or to run the program on another PC, build again with `$env:PYROCLAST_CHIPS="all"`, which takes much longer. [More build options](docs/DEVELOPMENT.md)

**3. Double-click `open-pyroclast.bat`.** The page opens in your browser and leads through the rest: it checks your PC, shows which models fit, downloads the one you
choose and starts it. Close programs that use a lot of graphics memory first.

**4. Use it:** in the page's own chat, or connect your app to `http://127.0.0.1:8083/v1`, with any API key when authentication is off, or the key you set under **Setup → For other programs**.

[More about the page](docs/USAGE.md#page-in-the-browser) · [set up opencode](docs/USAGE.md#opencode) · [several agents at once](docs/USAGE.md#several-agents-at-once) · [API](docs/USAGE.md#api)

<details>
<summary><b>Without the page, from the command line</b></summary>
<br>

[Download a model](docs/MODELS.md#folders) into `AI\models`, then:

```powershell
target\release\pyroclast.exe probe               # does the graphics card work as expected?
target\release\pyroclast.exe serve --model muse   # start a model
```

And from a second window:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello! Who are you?" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8083/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

[All start options](docs/USAGE.md#start-options)

</details>

## Good to know

- **Speed never costs quality.** Pyroclast skips nothing and stays very close to a full-precision calculation: [the numbers](docs/QUALITY.md).
  It guesses ahead, but keeps only what the model would have written anyway.
- **Long chats continue at once.** Only what is new gets read, and several chats stay ready in RAM.
- **Private.** What you write stays on your PC, unless you let the chat search the internet. Only programs on your own PC can connect, unless you [open it to your network](docs/USAGE.md#page-and-api-on-one-address), with [a key](docs/USAGE.md#a-key-for-page-and-api) if you like.
- **One model, one graphics card.** Answers come one after another, or [several at once](docs/USAGE.md#several-agents-at-once) with `--slots`.
- **Not offered:** video, sound, embeddings, links to pictures, encryption, chat passwords.

## Documentation

| | |
| --- | --- |
| [Models](docs/MODELS.md) | downloads, folders, formats, pictures |
| [Hardware](docs/HARDWARE.md) | graphics cards, processors, memory |
| [Using it](docs/USAGE.md) | the page, opencode, start options, API |
| [Benchmarks](docs/BENCHMARKS.md) | every number and how it was measured |
| [Quality](docs/QUALITY.md) | how exactly it calculates |
| [How it works](docs/HOW-IT-WORKS.md) | why it is fast |
| [Linux](docs/LINUX-PORT.md) | setup and test results |
| [For developers](docs/DEVELOPMENT.md) | source code, tests, tools |
| [Changelog](CHANGELOG.md) | what each version brought |

## License and credits

Open source under the [MIT license](LICENSE), © 2026 AlienTekOrigin and the Pyroclast contributors. You may use, change and sell it, companies too.
The model files have their own licenses.

Thanks to Mistral AI, Qwen, Meta, DeepSeek and Google for the models; AtomicChat, Unsloth, nokeep labs and ISTA-DASLab for the GGUF files; GGZ14 for BetterBench; chaples55 for Valinor (before: Avalon-TP)
and its published numbers; and freriadoc for Avalon. The Linux version is the work of [tanc](https://github.com/tanc), and Gemma 4 support that of [ppkrol](https://github.com/ppkrol);
[tuukka-miettinen](https://github.com/tuukka-miettinen), [noctrex](https://github.com/noctrex) and [kpolo528491](https://github.com/kpolo528491) contributed code. The makers' logos are from [Lobe Icons](docs/img/makers/README.md).
