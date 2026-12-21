<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. NemoChonk Nano 95B: writes 189 tokens per second, reads up to 3,912 tokens per second, 176 ms to the first token. Qwen4 35B-A3B: writes 172 tokens per second, reads up to 5,680 tokens per second, 175 ms to the first token.">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-noncommercial-lightgrey" alt="License: noncommercial"></a>
  <a href="#models"><img src="https://img.shields.io/badge/models-NemoChonk%2095B%20%7C%20Qwen4%2035B-d9581c" alt="Models: NemoChonk 95B and Qwen4 35B"></a>
  <a href="#supported-graphics-cards"><img src="https://img.shields.io/badge/GPU-RDNA%203%20%7C%20RDNA%204%20(experimental)-ED1C24?logo=amd" alt="GPU: Radeon RDNA 3, RDNA 4 experimental"></a>
  <img src="https://img.shields.io/badge/OS-Windows%2011-0078D4" alt="Windows 11">
  <img src="https://img.shields.io/badge/Rust-no%20crates-orange?logo=rust" alt="Written in Rust without crates">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991" alt="OpenAI-compatible API">
</p>

<p align="center">
  <a href="#models">Models</a> ·
  <a href="#supported-graphics-cards">Graphics cards</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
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

> [!NOTE]
> Qwen4 support is new and lives on this branch, `qwen4`. The `main` branch runs NemoChonk only.

## Models

| | **NemoChonk Nano 95B** | **Qwen4 35B-A3B** |
| --- | --- | --- |
| **Made by** | [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| **Version that runs** | "Uncensored", from [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| **Quantization** | MXFP4_MOE | UD-Q8_K_XL |
| **Size** | 95 billion parameters, 53 GB | 35 billion parameters, 62 GB |
| **Writes** | **189 tok/s** | **172 tok/s** |
| **Reads** | up to **3,912 tok/s** | up to **5,680 tok/s** |
| **First token after** | 176 ms | 175 ms |
| **Longest chat** | 524,288 tokens; tested with 249,554 | 524,288 tokens; tested with 32,000 |
| **Text, tools, JSON, thinking** | ✅ | ✅ |
| **Pictures** | ✅ | ❌ not yet |
| **Start it with** | `pyroclast serve` | `pyroclast serve --model qwen4` |

*Measured on an RX 7900 XTX with a Ryzen 9 9950X3D. A token is a piece of text, on average about three quarters of an English word.*

One model runs at a time. Other models, and other quantizations of these two, do not work. [More about the models](#more-about-the-models)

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

## Benchmarks

Each model was measured against a fast llama.cpp-based engine that also runs it on Radeon cards: same PC, same model file, one engine
after the other, with [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/overview-dark.svg">
  <img src="docs/img/overview-light.svg" width="880" alt="How many times as fast Pyroclast is. NemoChonk against Avalon-TP: writing 1.72, reading 4.38 at 2K tokens, 2.65 at 8K, 2.16 at 16K, 2.15 at 32K. Qwen4 against Avalon: writing 1.49, reading 4.67 at 2K tokens, 1.69 at 8K, 1.03 at 16K, 0.94 at 32K.">
</picture>

- **Writing:** Pyroclast is 1.72 times as fast with NemoChonk and 1.49 times with Qwen4.
- **Reading:** at least twice as fast with NemoChonk. With Qwen4 it is well ahead on short prompts, about equal at 16K tokens, and
  **at 32K tokens Avalon is 6% faster**.
- **First token:** 176 ms against 867 ms with NemoChonk, 175 ms against 485 ms with Qwen4.

`--quick` is only five passes per task, so small differences mean nothing. The two models ran against different engines on different
days, so compare each model with its rival, not the models with each other.

### NemoChonk Nano 95B

Against [Avalon-TP](https://github.com/chaples55/Avalon-TP), in two setups each for writing and reading.

<a href="docs/img/nemochonk-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/nemochonk-dark.svg">
  <img src="docs/img/nemochonk-light.svg" width="880" alt="NemoChonk: Pyroclast against Avalon-TP. Writing: 189.0 tokens per second on weighted average, 1.72 times as fast. Reading: 2.15 to 4.38 times as fast. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<details>
<summary><b>All NemoChonk numbers and how they were measured</b></summary>

**Writing** (tokens per second, median of 5 passes, for Pyroclast of 10, temperature 0.7)

| Task | Pyroclast | Avalon-TP<br>DFlash2 drafts | Avalon-TP<br>MTP drafts | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 222.7 | 125.1 | 113.3 | 1.78x |
| Math | 209.3 | 126.7 | 115.7 | 1.65x |
| JSON | 202.9 | 118.1 | 111.3 | 1.72x |
| Code | 192.2 | 111.9 | 108.1 | 1.72x |
| Summary | 184.6 | 116.6 | 112.4 | 1.58x |
| Reasoning | 180.7 | 94.6 | 104.5 | 1.73x |
| Prose | 159.9 | 104.2 | 98.9 | 1.53x |
| Chat | 153.9 | 82.8 | 85.3 | 1.80x |
| **Weighted average** | **189.0** | **110.0** | **107.4** | **1.72x** |

**Reading** (prompt tokens per second, median of 8, for Pyroclast of 16, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon-TP<br>blocks of 16,384 | Avalon-TP<br>blocks of 4,096 | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 3,585 | 721 | 818 | 4.38x |
| 8K tokens | 3,911 | 1,477 | 1,176 | 2.65x |
| 16K tokens | 3,912 | 1,814 | 1,330 | 2.16x |
| 32K tokens | 3,825 | 1,783 | 1,311 | 2.15x |

**Time to the first token:** 176 ms against 867 ms (weighted median).

Same thinking effort for both. Pyroclast was measured again after a speedup, Avalon-TP the night before. The old Pyroclast, run once
more that evening, came within 1% of its own weighted result from that night, so the two fit together. Avalon-TP is tuned for other
hardware (RX 7900 XT) and needed a small fix to finish the test here. Its author measured it on one and two RX 7900 XT:
[those numbers](docs/BENCHMARKS.md#betterbench---quick-same-benchmark-as-the-avalon-tp-card).

**Pyroclast's own benchmark** (temperature 0, median of 3)

| Prompt | Reads | Writes | First token after |
| --- | ---: | ---: | ---: |
| 44 tokens | 291 tok/s | 176.0 tok/s | 0.17 s |
| 4,096 tokens | 3,974 tok/s | 149.9 tok/s | 1.06 s |
| 16,360 tokens | 3,839 tok/s | 145.4 tok/s | 4.28 s |

It also passed all 12 sanity checks: following instructions, finding a hidden value, calling tools.

**Very long chats and pictures**, measured one by one, before the latest speedup:

| | |
| --- | --- |
| Reading a 249,554-token text (about 25,000 lines) | 101 s, then found all 3 hidden facts |
| Continuing that chat | only what is new gets read |
| Looking at a 640 x 480 picture | 0.35 s |
| Looking at a 1400 x 1000 picture | 2.8 s |

Saved runs: [side by side with Avalon-TP](docs/bench-results/2026-12-20-betterbench-same-pc/README.md) ·
[old against new version](docs/bench-results/2026-12-20-betterbench-faster/README.md) ·
[what made it faster](docs/bench-results/2026-12-20-skip-zeros/README.md) ·
[own benchmark](docs/bench-results/2026-12-20-pyroclast-xtx-193756/README.md) ·
[pictures and long chat](docs/bench-results/2026-12-20-pictures-and-long-chat/README.md)

</details>

### Qwen4 35B-A3B

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC.

<a href="docs/img/qwen4-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/qwen4-dark.svg">
  <img src="docs/img/qwen4-light.svg" width="880" alt="Qwen4: Pyroclast against Avalon. Writing: 172.0 tokens per second on weighted average, 1.49 times as fast. Reading: 4.67 times as fast at 2K tokens, 0.94 times at 32K. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<details>
<summary><b>All Qwen4 numbers and how they were measured</b></summary>

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Math | 199.9 | 130.6 | 1.53x |
| Summary | 193.8 | 115.9 | 1.67x |
| File edit | 187.1 | 117.0 | 1.60x |
| Code | 175.8 | 122.2 | 1.44x |
| JSON | 169.9 | 123.2 | 1.38x |
| Reasoning | 161.7 | 107.0 | 1.51x |
| Prose | 155.3 | 106.5 | 1.46x |
| Chat | 149.2 | 101.1 | 1.47x |
| **Weighted average** | **172.0** | **115.8** | **1.49x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,435 | 949 | 4.67x |
| 8K tokens | 5,338 | 3,150 | 1.69x |
| 16K tokens | 5,662 | 5,474 | 1.03x |
| 32K tokens | 5,680 | 6,039 | 0.94x |

**Time to the first token:** 175 ms against 485 ms (weighted median).

The two engines were not set up identically. Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16. Avalon also had its
picture reader loaded (about 0.9 GB of graphics memory), which Pyroclast does not have for Qwen4.
[Exact settings, caveats and raw results](docs/bench-results/2026-12-21-betterbench-qwen4/README.md)

</details>

Every number has a saved run behind it: [how they were measured](docs/BENCHMARKS.md).

## What it can do

Both models unless noted.

<table>
<tr><td nowrap><b>Pictures</b></td><td>Reads screenshots, photos and charts (PNG, JPEG, WebP, BMP and other formats Windows can open). <b>NemoChonk only</b> for now.</td></tr>
<tr><td nowrap><b>Tools</b></td><td>The model can call functions, which is what coding assistants need to edit files and run commands.</td></tr>
<tr><td nowrap><b>Reliable JSON</b></td><td>Give it a JSON schema and the answer fits it, unless the length limit cuts it off.</td></tr>
<tr><td nowrap><b>Thinking, adjustable</b></td><td>Reasoning effort from <code>none</code> to <code>max</code>, delivered separately from the answer.</td></tr>
<tr><td nowrap><b>Long memory</b></td><td>Continues a chat without reading it again and keeps several long chats ready in RAM.</td></tr>
<tr><td nowrap><b>Guessing ahead</b></td><td>Drafts several tokens at once and keeps only what the model would have written anyway.</td></tr>
<tr><td nowrap><b>Repetition control</b></td><td>Frequency, presence and repeat penalties, if you want them.</td></tr>
<tr><td nowrap><b>Private</b></td><td>Only programs on your own PC can connect. Other websites' pages are refused.</td></tr>
</table>

**No shortcuts for speed.** Pyroclast does not make a model smaller or skip any of its experts to be faster.
A built-in check (`pyroclast same`) confirms that guessing ahead leaves the text unchanged. New GPU code for reading Qwen4 prompts was
compared with a slow, exact version: it is as close to it as the code it replaced.

## Will it run on my PC?

Pyroclast was built and tested on one PC. The further yours is from it, the less certain it is to work.

| | Tested | Others |
| --- | --- | --- |
| **Graphics card** | Radeon RX 7900 XTX, 24 GB | See [the list at the top](#supported-graphics-cards). |
| **Processor** | Ryzen 9 9950X3D (16 cores) | AVX-512 is required. Other Ryzen 9000: untested. Ryzen 7000: set `target-cpu=znver4` in `.cargo/config.toml`, untested. With fewer than 16 cores, start with `--threads` and the number of cores. |
| **RAM** | 96 GB | NemoChonk takes 47 GiB, Qwen4 53 GiB, parked chats up to 8 GiB more (`--park`). Qwen4 with 64 GB is untested and will be very tight. With 64 GB Windows lets a program lock less RAM; Pyroclast then locks what it may. With NemoChonk that is [tested with the limit lowered](docs/bench-results/2026-12-20-page-lock-limit/README.md), not on a PC with 64 GB. |
| **System** | Windows 11 | Linux and macOS: no. |
| **GPU software** | ROCm 10.2 for Windows | Other versions are untested. |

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
<tr><td nowrap><b>opencode</b></td><td>Tested with NemoChonk, including tools and pictures</td></tr>
<tr><td nowrap><b>Other OpenAI-compatible apps</b></td><td>Should work with the address <code>http://127.0.0.1:8083/v1</code> and any API key</td></tr>
<tr><td><b>Apps that need <code>/v1/completions</code>, <code>/v1/responses</code> or embeddings</b></td><td>No: only chat completions are offered</td></tr>
</table>

## Getting started

**1. Lay out the folders.** Pyroclast looks for the models and ROCm next to its own folder. You need only the model you want to use:

```text
AI\
├─ Pyroclast\                 this repository
├─ rocm-10.2\                 ROCm 10.2 for Windows
└─ models\
   ├─ NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE\     NemoChonk, 49.7 GiB
   ├─ NemoChonk-MTP\          its draft head, 3.3 GiB (optional, for speed)
   ├─ NemoChonk-llama\        its picture reader, 3.1 GiB (optional, for pictures)
   └─ Qwen4-35B-A3B-GGUF\
      └─ UD-Q8_K_XL\          Qwen4, 58.0 GiB, and its draft head, 1.9 GiB (optional, for speed)
```

**2. Download a model** with the [Hugging Face command line tool](https://huggingface.co/docs/huggingface_hub/guides/cli), from the `AI` folder:

NemoChonk:

```powershell
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" --local-dir models
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir models\NemoChonk-MTP
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir models\NemoChonk-llama
```

Qwen4 (the draft head has to lie next to the model, hence the last line):

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q8_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models\Qwen4-35B-A3B-GGUF
move models\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf models\Qwen4-35B-A3B-GGUF\UD-Q8_K_XL
```

**3. Build it.** You need [Rust](https://rustup.rs). On any processor other than a Ryzen 9000, first change `target-cpu` in
`.cargo/config.toml`. In the `AI` folder:

```powershell
git clone -b qwen4 https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
target\release\pyroclast.exe probe      # is the card recognized, and does it behave as expected?
```

**4. Start it.** On the test PC it is ready after about 20 seconds. Close other programs that use a lot of graphics memory first.

```powershell
target\release\pyroclast.exe serve                  # NemoChonk
target\release\pyroclast.exe serve --model qwen4    # or Qwen4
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
**Pyroclast (local)** in the model list. The Qwen4 entry has not been tried in opencode yet:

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
          "name": "Qwen4 35B-A3B",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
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
| `--ctx` | 524288 | longest chat, in tokens |
| `--reserve` | 4 or more; less on cards under 20 GB | GiB of graphics memory left for Windows and other programs |
| `--gpu` | the largest supported card | which graphics card to use, by number |
| `--threads` | 16 | processor threads for the experts; no more than the processor has cores |
| `--card` | all there is | use no more graphics memory than a card with this many GiB has |
| `--park` | 8 | GiB of RAM for keeping other chats ready (0 = off) |
| `--port` | 8083,8082 | ports to listen on |
| `--model` | nemochonk | `nemochonk`, `qwen4`, or a model folder |
| `--draft` | found by itself | draft head: a folder for NemoChonk, a file for Qwen4, or `off` |
| `--eyes` | found by itself | picture reader file, or `off` (NemoChonk) |

`pyroclast.exe` without arguments lists all commands, such as `chat` for a single question without a server.

</details>

<details>
<summary><b>API reference</b></summary>

`POST /v1/chat/completions`, streaming or not. Also `/v1/models`, `/health`, `/stats` and `/props`.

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

**Pictures** (NemoChonk) go into user messages or tool results as base64 `data:` URLs; links are not fetched. The longer side is reduced to
1,540 pixels. Every 28 x 28 pixels take one token, at most about 3,100 per picture.

Answers carry OpenAI's `usage` and llama.cpp's `timings`.

</details>

## How it works

Both models are a *mixture of experts*: thousands of small networks, of which each token needs only a few. Pyroclast uses that. All
experts lie in RAM, and the most useful ones are also on the graphics card, changing as the topic changes. With 24 GB of
graphics memory that is about a third of NemoChonk's 14,336 experts and about half of Qwen4's 10,240.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/flow-dark.svg">
  <img src="docs/img/flow-light.svg" width="880" alt="Diagram: your chat is read in blocks; for every layer the graphics card and the processor work at the same time; out come the next tokens for the answer; a draft head guesses what follows, and the guesses are checked in the next pass.">
</picture>

1. **Reading.** Prompts go through the graphics card in large blocks, with missing experts streamed in from RAM.
2. **Writing.** The graphics card and the processor work on the same layer at the same time, each on the experts it holds.
3. **Guessing ahead.** A small draft model suggests the next tokens, and repeated text is suggested from earlier on. The big
   model checks several at once. A guess counts only if it is the very token the model picks itself.
4. **JSON.** If a token would break the required form, it is drawn again among the allowed ones.
5. **Pictures** (NemoChonk). A separate network of 30 layers turns a picture into tokens. It borrows graphics memory only while it works.

## More about the models

Quantization stores a model's numbers in fewer bits so that it fits into memory.

<details>
<summary><b>NemoChonk Nano 95B</b></summary>

| | |
| --- | --- |
| **Name** | NemoChonk Nano 95B A7B Preview, Uncensored, MXFP4_MOE |
| **On disk** | 49.7 GiB (53 GB), GGUF in two files |
| **Type** | Mixture of experts: 40 layers, 28 of them with 512 experts each, 14,336 in total. Each token uses 10 per layer, about 7 billion parameters. |
| **Context** | 1,048,576 tokens by design; Pyroclast supports 524,288, or what fits on the card |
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
| **Name** | Qwen4 35B-A3B, UD-Q8_K_XL |
| **On disk** | 58.0 GiB (62 GB), GGUF in two files |
| **Type** | Mixture of experts: 40 layers with 256 experts each, 10,240 in total. Each token uses 8 per layer and a shared one, about 3 billion parameters. 30 layers use linear attention; the other 10 look back at the most relevant parts of the chat. |
| **Context** | 1,048,576 tokens by design; Pyroclast supports 524,288, or what fits on the card |
| **License** | Apache 2.0 |

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | mostly Q8_0 (8-bit), some BF16 (16-bit) | about 58% |
| Word table for the layers | Q8_0 | about 35% |
| Attention and everything else | BF16 and Q8_0, a little in 32-bit | about 7% |
| Draft head (guesses ahead), separate file | Q8_0 | 1.9 GiB |

</details>

## Limits

- **One answer at a time.** Further requests wait their turn.
- **One model and one graphics card at a time.** To change the model, stop Pyroclast and start it with the other one.
- **Two models, one quantization each.** Every model needs its own GPU code, so others cannot simply be loaded.
- **No pictures with Qwen4 yet.**
- **The answers are the model's.** It can be wrong, above all when asked for one line among thousands of nearly identical ones.
- Not offered: several answers per request (`n` > 1), video and sound, links to pictures, access from other PCs.

## For developers

<details>
<summary><b>Source code and checks</b></summary>

| Where | What |
| --- | --- |
| `src/engine.rs` | the engine: reading, writing, expert cache, guessing |
| `src/nemochonk/`, `src/qwen4/` | each model's weights, its layers and its experts on the processor (AVX-512) |
| `kernels/` | the GPU code (C++/HIP), compiled by `build.rs` |
| `src/picture.rs` | opening pictures and the picture reader |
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
python tools\readme_art.py                # redraws the charts from the saved results and prints the tables
```

The build contains GPU code for ten chips. `PYROCLAST_CHIPS=gfx1201` (a list with commas) builds only what you need.

Stop the server before `same` and `check`: only one engine fits on the graphics card. Both use the engine's own source as
text unless you pass `--text FILE`; compare two versions with the same file. The rules for changes are in [AGENTS.md](AGENTS.md).

`pyroclast.ps1` starts and stops the server on the author's PC, together with other engines that are not part of this repository.

</details>

## License and credits

Pyroclast is free for noncommercial use under its [own license](LICENSE), © 2026 AlienTekOrigin. Selling it or using it in a
paid product or service is not allowed.

The model files are not part of this repository and have their own license. Thanks to Mistral AI for NemoChonk and Qwen for
Qwen4, AtomicChat and Unsloth for the GGUF files, GGZ14 for BetterBench, chaples55 for Avalon-TP and its published numbers, and
freriadoc for Avalon.