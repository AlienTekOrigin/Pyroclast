# Using Pyroclast

[← Start page](../README.md)

[Programs](#programs-that-can-use-it) · [opencode](#opencode) · [Page in the browser](#page-in-the-browser) · [Live display](#live-display) · [Start options](#start-options) · [API](#api)

## Programs that can use it

<table>
<tr><td nowrap><b>opencode</b></td><td>Tested with NemoChonk, including tools and pictures, and briefly with both Qwen4 files. Not tried with Muse Glimmer yet</td></tr>
<tr><td nowrap><b>Other OpenAI-compatible apps</b></td><td>Should work with the address <code>http://127.0.0.1:8083/v1</code> and any API key</td></tr>
<tr><td><b>Apps that need <code>/v1/completions</code> or embeddings</b></td><td>These endpoints are not offered</td></tr>
</table>

## opencode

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
        "muse-glimmer-30b": {
          "modelID": "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M",
          "name": "Muse Glimmer 1.5 30B",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 81920, "input": 65536, "output": 16384 }
        },
        "qwen3.8-flash-next": {
          "modelID": "Qwen3.8-Flash-Next-UD-Q4_K_XL",
          "name": "Qwen3.8-Flash-Next",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 262144, "input": 196608, "output": 65536 }
        },
        "deepseek-v4.1-flash": {
          "modelID": "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS",
          "name": "DeepSeek V4.1 Flash",
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 1048576, "input": 983040, "output": 65536 }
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

The `context` of Muse Glimmer depends on what else uses the graphics card. Pyroclast prints the real number when it starts; lower the values here if it is smaller.

## Page in the browser

```powershell
target\release\pyroclast.exe ui      # Linux: target/release/pyroclast ui
```

On Windows you can also double-click `open-pyroclast.bat`. It opens `http://127.0.0.1:8090` in your browser; a second time it shows the page that is already there. There you can start and stop models, change their settings and chat, without any other program and without Python:

- **Status:** what the live display shows: the speed, the last minute of reading and writing, what limits it right now, the agents, how busy the PC is and what fills the graphics memory. If a model does not start, it says why.
- **Chat:** a simple chat with the running model. Earlier chats are at the side; they are kept in the folder `chats` beside `pyroclast.ps1`, on this PC only, until you delete them.
  You can attach text files (code, notes, CSV, up to 4 MiB) and, if the model can see them, pictures. Word, Excel and PDF files cannot be read.
- **Models:** the GGUF files in the folder `models` and in one more that you can name. Each says whether Pyroclast can run it, and if not, why. It reads only the beginning of the files.
- **Settings:** those of the [live display](#settings), in the same `settings.json`.
- **Setup:** three steps for a first start (your PC, a model, start it), and a check of the graphics card, driver, HIP library, processor, RAM and room for models. It opens
  by itself as long as there is no model.
- **Get models** (on the Models page): the tested models with their size and whether they fit your PC, and a search for finetunes and other files on Hugging Face. Of those the first
  megabytes are read, and the same check as at a start says whether they can run, before anything large is downloaded. A draft model and a picture reader come along if the
  file has none and there is none on the PC.
- **Downloads** can be paused, go on after a crash or a restart, and are compared with the checksum on Hugging Face. They need the program `curl`, which is part of Windows 10 and 11.
  Files that ask for a login are not supported.

The window that `pyroclast ui` runs in belongs to the page: closing it also stops the model that was started there. An engine started in another way is shown, but the page does not stop it. Only this PC can open the page.

| | |
| --- | --- |
| `--port N` | port of the page, 8090 |
| `--browser off` | does not open the browser |
| `--models DIR` | looks for models there too |
| `--engine-port A,B` | ports of the engine, 8083,8082 |

It has not been tried on Linux yet.

## Live display

<img src="img/live-display.png" width="720" alt="The live display while Pyroclast writes: speed, the last minute, what limits the speed right now, the PC, the model and graphics memory">

`pyroclast.ps1` (Windows) and `pyroclast.sh` (Linux) open a window that shows what Pyroclast is doing: the speed, what limits it right now, how busy the PC is and what fills the graphics
memory. It needs Python with `psutil` (`pip install psutil`, or your distribution's `python3-psutil`) and costs no measurable speed. Closing it does not stop Pyroclast. `PYROCLAST_MONITOR=0`
switches it off.

```sh
./pyroclast.sh start qwen4-4bit     # Linux; the other names: nemochonk, qwen4, qwen4-3bit, qwen4-unbound, flash-next, deepseek, muse, muse-int4, muse-3bit
./pyroclast.sh stop                 # also: status, restart
```

On Linux the window is a terminal of 108 x 39 characters with true colour. Without a desktop, for example over SSH, run `python3 tools/monitor.py` in a second terminal. The Linux version has not been tried with a real graphics card yet.

If you start Pyroclast yourself (`pyroclast.exe`, `run.sh`), `python tools/monitor.py` opens it. The last speeds and the share of experts on the card are missing then: they come from the logs that the script writes.

### Settings

<img src="img/live-settings.png" width="720" alt="The settings page of the live display: 16 settings for Qwen4, the chosen one explained below">

Press **S** in the live display to change how a model starts: longest chat, graphics memory left for other programs, old chat parts in RAM and 14 more (7 in all for Muse Glimmer). Every one has a sentence that says
what it does. **Enter** saves them for this model and restarts it, which takes 10 to 30 seconds; if it does not start, the settings before come back. They also count when opencode starts the model.
**R** sets everything back to automatic.

They are kept in `settings.json` beside `pyroclast.ps1` and `pyroclast.sh`, which pass them on as the options below. Pyroclast must have been started by one of these scripts. Options that open Pyroclast to a network
are left out on purpose: they are only for the command line.

## Start options

| Option | Default | Meaning |
| --- | --- | --- |
| `--ctx` | the model's own limit | longest chat, in tokens. Without it a chat can grow to what the model was made for, or to what fits on the card; the start says how far. If RAM is short, some experts live in graphics memory alone, which leaves less room; a number given here comes first, and more experts go to the SSD instead |
| `--reserve` | 4 or more; Muse 3 or more; less on cards under 20 GB | GiB of graphics memory left for Windows and other programs |
| `--gpu` | the largest supported card | which graphics card to use, by number |
| `--prefill-cpu-cost` | measured | how expensive the processor's part of reading a prompt is taken to be. Higher: the graphics card fetches more of the missing experts instead. Without this option Pyroclast [times the processor at the start](bench-results/2026-12-22-processor-timing/README.md), which is usually best. A number switches that off: 1 stands for a Ryzen 9 9950X3D. Not for Muse; Qwen4 files with NVFP4 experts always count as 1 |
| `--prefill-cpu-cost-1k` | off | the same per 1,024 new tokens, at most `--prefill-cpu-cost`: with 64 and 4 it is 4 up to 1K tokens, 16 at 4K and 64 from 16K on |
| `--slots` | 1 | answers written at the same time, up to 16, for [several agents](#several-agents-at-once). Not for Muse, and not together with `--kv-spill` |
| `--threads` | the processor's cores, at most 16 | processor threads for the experts |
| `--simd` | the best there is | `avx2` or `avx512`: instructions for the experts on the processor |
| `--card` | all there is | use no more graphics memory than a card with this many GiB has |
| `--park` | 8 | GiB of RAM for keeping other chats ready (0 = off) |
| `--ram` | what is free | GiB of RAM Pyroclast may use. If the experts do not fit, some are kept in graphics memory only, and the rarest on the SSD |
| `--ssd` | auto | whether the experts that are needed least may stay on the SSD (NemoChonk and Qwen4). `auto`: only if the model would not start otherwise. `on`: also if the longest chat would be under 65,536 tokens otherwise. `off`: never. The answers are as good either way, but prompts are read slower. [More](HARDWARE.md#nemochonk-and-8-bit-qwen4-with-32-gb-of-ram) |
| `--table` | auto | Qwen4 only: where its word table for the layers is (4-bit file 10.7 GiB, 8-bit 20.3). `ram`, or `disk`: it stays on the SSD, and only the rows that are needed get read. The answers are the same. `auto` takes the SSD if RAM is so short that Pyroclast would not start or the longest chat would be under 65,536 tokens. [More](HARDWARE.md#qwen4-with-32-gb-of-ram) |
| `--belt` | auto | how many batches of experts move between RAM and the graphics card at once. More than 1 also lets the card calculate some experts straight from RAM (Qwen4 only). `auto` is 4 where few experts fit on the card, otherwise 1. The answers are as good either way |
| `--port` | 8083,8082 | ports to listen on |
| `--bind` | 127.0.0.1 | address to listen on. `0.0.0.0` opens Pyroclast to your network: **every device there can use it, without password or encryption** |
| `--tailscale` | off | `on`: learn this PC's name from Tailscale at the start, so that `tailscale serve --bg 8083`, which you run yourself, can pass requests on. Everyone your tailnet lets in can then use the model |
| `--hosts` | none | names under which a proxy on this PC, such as llama-swap, is reached, separated by commas. Not needed for `localhost` and plain addresses, except if a web page served by the proxy is to use Pyroclast |
| `--kv` | f16 | Qwen4 only. `int8` keeps the context's keys and values in 8 bits instead of 16, `nvfp4` or `q4_0` in 4, so that 1.7 or 2.6 times as many tokens fit on the card. **Not exact:** [answers can differ](MODELS.md#qwen4-files-with-nvfp4-experts) from those without it |
| `--model` | nemochonk | `nemochonk`, `qwen4` (8-bit), `qwen4-4bit`, `qwen4-3bit`, `qwen4-unbound`, `flash-next`, `deepseek`, `muse`, `muse-int4`, `muse-3bit`, or a model folder or file |
| `--kv-spill` | 0 (off) | GiB of page-locked RAM for streaming old KV blocks out of VRAM. Rounded down to whole blocks of the selected `--kv` format: 32 MiB for NemoChonk, and 90, 51.25 or 32.5 MiB for Qwen4 `f16`, `int8` or 4-bit. Prompt reading stages spilled rows ahead in VRAM; writing reads them directly over PCIe; not for Muse |
| `--kv-window` | automatic, at most 8 | blocks of 4,096 positions kept in VRAM for streamed KV; a power of two. Requires `--kv-spill`; must hold the prompt chunk and at least one open block |
| `--ple` | off | Qwen4 only: the word table for the layers from a file of its own, instead of the one in the model file. [More](MODELS.md#a-word-table-from-another-file) |
| `--draft` | found by itself | draft head: a folder for NemoChonk, a file for Qwen4 and Muse, or `off` |
| `--eyes` | found by itself | picture reader file, or `off` |

**Which `--reserve`?** What it keeps free is never used for the chat, so the task manager always shows that much as free. With `--ctx`, or if the chat is shorter than the
model allows, the start says where the graphics memory went. An example from an RX 7900 XT with 20 GB and Muse Glimmer in 4 bits, [measured by its owner](https://github.com/AlienTekOrigin/Pyroclast/issues/51):

| `--reserve` | Longest chat |
| ---: | ---: |
| 3 (default) | 56,320 tokens |
| 2.5 | 96,256 |
| 1 | 217,088 |
| 0 | 226,304 |

Below 1 there is little to gain, and Windows may move parts of the model to RAM, which makes everything very slow.

**`HIP ... failed: unspecified launch failure (719)` at the start?** [One PC](https://github.com/AlienTekOrigin/Pyroclast/issues/48) with an RX 9070 XT and 64 GB of RAM did not cope with so much page-locked
RAM. Set the environment variable `PYROCLAST_LOCK` to the most GiB to lock, or to 0: `$env:PYROCLAST_LOCK = "0"`.

`pyroclast.exe` without arguments lists all commands, such as `chat` for a single question without a server.

## Several agents at once

With `--slots 4`, or **Agents at once** in the settings (key S in the live display), Pyroclast writes up to four answers at the same time. A program
like opencode can then run several agents side by side instead of one after another. Requests beyond that wait in line.

All agents share each pass through the model, so together they are faster and each one alone is slower. Tokens per second on an RX 7900 XTX, short
questions on different topics:

| Agents | NemoChonk | Qwen4, 4-bit | Qwen3.8-Flash-Next |
| ---: | ---: | ---: | ---: |
| 1 | 145 | 198 | 64 |
| 2 | 204 | 299 | 77 |
| 4 | 262 | 361 | 82 |
| 6 | 281 | 422 | 79 |
| 8 | 269 | 390 | |

- **The text does not change.** Every agent gets what it would get alone.
- **Long prompts** are read in portions, so the others go on writing meanwhile. Instructions that all agents share are read once.
- **Memory** for chats is shared. If the chats outgrow the graphics card, a new one waits, or one steps aside in the middle of its answer and goes on later.
- **More than six** take turns, six in each pass.
- DeepSeek and chat memory with fewer bits (`--kv`) take turns too: that is no faster, but nobody waits for a long answer to end. Muse Glimmer writes one answer
  at a time.

`/stats` and the live display show what each agent does. [Measurements](bench-results/2026-12-26-several-chats/README.md).

## API

`POST /v1/chat/completions` and `POST /v1/responses`, streaming or not. The Responses API is stateless: send the full conversation in `input`;
`previous_response_id` and `conversation` are not supported. Also `/v1/models`, `/v1/models/{id}`, `/v1/context`, `/health`, `/stats`, `/status` (busy or not, sizes of the last request), `/metrics` (counters
for Prometheus, named as in llama.cpp) and `/props`. While the model loads, `/health` answers with
code 503 and `"status":"loading"`; chat requests wait until it is ready.

| Setting | Notes |
| --- | --- |
| `temperature`, `top_p`, `min_p`, `top_k`, `seed` | choosing words |
| `max_tokens`, `stop` | ending an answer |
| `reasoning_effort` | `none`, `low`, `high`, `max` |
| `reasoning_budget_tokens` | ends the model's thoughts after so many tokens, so that `max_tokens` leaves room for the answer. 0 = no thoughts, -1 = no limit. A thought cut short can make the answer worse. `thinking_budget_tokens` means the same. Not for Muse Glimmer |
| `tools`, `tool_choice` | function calls |
| `response_format` | `json_object` or `json_schema`. The model does not see the schema, so describe what you want in the prompt. Refused with error 400: `not`, `patternProperties`, `uniqueItems`, `contains`, `multipleOf`, `if`. `oneOf` counts as `anyOf`. |
| `frequency_penalty`, `presence_penalty` | over the answer so far |
| `repeat_penalty` with `repeat_last_n` | as in llama.cpp, over the last 64 tokens |
| `repetition_penalty` | as in vLLM, over everything |

Muse Glimmer also takes `medium` and `xhigh` as `reasoning_effort`; without it, it thinks at `xhigh`, as its own template does. Its makers recommend `temperature` 1.0,
`top_p` 0.95 and `top_k` 64.

**Pictures** go into user messages or tool results as base64 `data:` URLs; links are not fetched. [What a picture costs](MODELS.md#pictures).

Answers carry OpenAI's `usage` and llama.cpp's `timings`.
