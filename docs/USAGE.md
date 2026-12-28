# Using Pyroclast

[← Start page](../README.md)

[Page in the browser](#page-in-the-browser) · [Programs](#programs-that-can-use-it) · [opencode](#opencode) · [Start options](#start-options) · [Several agents](#several-agents-at-once) · [API](#api)

## Page in the browser

<img src="img/page.png" width="820" alt="The Status page of Pyroclast with 4-bit Qwen4 at work: reading 5,879 and writing 433 tokens per second in total, four agents with their speeds, graphs of the last minute, what limits the speed, the load of the PC and what fills the graphics memory">

On this page you get models, start and stop them, change their settings, chat, and see what Pyroclast is doing. It is part of `pyroclast.exe`: nothing else has to be installed.

**To open it,** double-click `open-pyroclast.bat` or `pyroclast.exe`, or run `pyroclast ui`. Its address is `http://127.0.0.1:8090`. It also opens by itself when `pyroclast.ps1` (Windows),
`pyroclast.sh` (Linux) or opencode, if you set it up to call one of them, starts a model, unless you have it open already. `PYROCLAST_PAGE=0` switches that off.

| | |
| --- | --- |
| **Status** | reading and writing speed, how far a long prompt is, graphs of the last minute, every agent, what limits the speed right now, how busy the PC is and what fills the graphics memory. If a model does not start, it says why |
| **Chat** | a chat with the running model, which can [look things up on the internet](#looking-things-up-on-the-internet) if you let it |
| **Models** | the GGUF files in the folder `models` and in one more that you can name. Each says whether Pyroclast can run it, and if not, why. They can be [deleted](#delete-a-model) here too |
| **Get models** | a search on Hugging Face for the five models and their finetunes. It says whether a file can run and fits your PC, and can be filtered by that and by bits |
| **Settings** | how a model starts: longest chat, graphics memory left for other programs, agents at once and 16 more (fewer for Muse Glimmer), each one explained. [More](#settings) |
| **Setup** | three steps for a first start (your PC, a model, start it), and a check of the graphics card, driver, HIP library, processor, RAM and room for models. It opens by itself as long as there is no model. [opencode](#opencode) is connected here too |

### Chat

<img src="img/page-chat.png" width="820" alt="The Chat page: earlier chats at the side, what the model looked up on the internet, its answer with the sources, and its speed below">

Earlier chats are at the side. They are kept in the folder `chats` beside `pyroclast.ps1`, on this PC only, until you delete them. You can attach text files (code, notes, CSV, up to 4 MiB)
and, if the model can see them, pictures. Word, Excel and PDF files cannot be read.

- **Below a message** are buttons to copy it, to have the last answer written again, and to change one of your own messages. A changed message replaces the old one and everything after it.
- **Code** has a button to copy it.
- **Without a model** the page offers to start one.

#### Looking things up on the internet

The switch **Web** below the message lets the model open web pages, follow their links and search while it answers. It is off until you switch it on, and works with every model.
Above the answer you see each search and each page, with links to what was found. Long pages are read in parts, and one answer can look up ten things at most.

- **No account and no key:** Pyroclast opens the pages itself. If the model knows a site that has the answer, it goes straight there. Only a search needs somebody's index of the web, and that is
  DuckDuckGo's. It sometimes refuses programs. Pyroclast then leaves it alone for 15 minutes and searches only Wikipedia; naming the site in your question helps.
- **What leaves your PC:** the words of a search go to [DuckDuckGo](https://duckduckgo.com) (to Wikipedia if DuckDuckGo does not answer), and the sites that are opened see your internet address, as they would in a browser. The model picks
  the words of a search, and they can come from your chat or your files. With Web off, the chat asks nothing on the internet.
- **It may open any public site,** but nothing on your PC or in your own network.
- **Be careful with secrets.** A web page can try to talk a model into things, for example into opening an address that has something from your chat in it. The model is told not to, but that is no guarantee.
  You see each address it opens. For chats with passwords or private files, leave Web off.
- **Limits:** pages that show their text only with scripts, that want a login, or that keep programs out cannot be read, and neither can PDF files. Pages can be wrong, and so can the model about them.
- **Other programs** that use Pyroclast's API do not get this: they bring tools of their own.

### Delete a model

**Delete** on the Models page first shows the files that belong to the model, with their sizes, and deletes them only after you confirm. A draft model, picture reader or word table beside it goes too, unless another
model of the same family is on the PC: that one may use it. A running model is stopped first. The files do not go to the recycle bin, so this cannot be undone.

### Get models

<img src="img/page-get.png" width="820" alt="The page Get models: projects with 4-bit files that fit this PC, and the files of one of them">

- **Filters:** by family, words in the name, bits per number, and whether a file fits your PC. The list can be ordered by downloads, likes, last change or age. Nothing is asked on the internet before your first search.
- **"Fits this PC"** goes by the sizes that were tested. In the list of projects it is an estimate from the bits in the file names; the check before a download is exact.
- **Before the download** of anything large, the first megabytes of a file are read, and the same check as at a start says whether it can run. A draft model and a picture reader
  come along if the file has none and there is none on the PC.
- **Downloads** can be paused, go on after a crash or a restart, and are compared with the checksum on Hugging Face. They need the program `curl`, which is part of Windows 10 and 11.
  Files that ask for a login are not supported.

### Settings

The settings are kept in `settings.json` beside `pyroclast.ps1` and `pyroclast.sh`, for each model. They are the [start options](#start-options) below and count for every start from the page, from these scripts and from opencode, but not for
`pyroclast serve`. Saving them for the running model restarts it, which takes 10 to 30 seconds. If it does not start with the new ones, the ones before come back. Options that open Pyroclast to a network are left out on purpose: they are only for the command line.

### Good to know

- **Closing its window stops the model.** The window that `pyroclast ui` runs in belongs to the page, and the model that was started there ends with it. Closing only the browser stops nothing.
- **A page that a script opened** has no window. It ends by itself when no model runs and nobody has had it open for ten minutes, and a model that the script started runs on without it.
  The page can stop and restart that one too, but not a model of another copy of Pyroclast.
- **Only this PC can open it.** Without a desktop, for example over SSH, open it on your own PC through a tunnel: `ssh -L 8090:127.0.0.1:8090 NAME`.
- **It has not been tried on Linux yet.** If something looks wrong there, please open an issue.

| Option of `pyroclast ui` | |
| --- | --- |
| `--port N` | port of the page, 8090 |
| `--browser off` | does not open the browser |
| `--models DIR` | looks for models there too |
| `--engine-port A,B` | ports of the engine, 8083,8082 |

On Linux a script starts a model in the background and opens the page:

```sh
./pyroclast.sh start qwen4-4bit     # the other names: nemochonk, qwen4, qwen4-3bit, qwen4-unbound, flash-next, deepseek, muse, muse-int4, muse-3bit
./pyroclast.sh stop                 # also: status, restart
```

## Programs that can use it

<table>
<tr><td nowrap><b>opencode</b></td><td>Tested with NemoChonk, including tools and pictures, with Qwen4 and with Muse Glimmer</td></tr>
<tr><td nowrap><b>Other OpenAI-compatible apps</b></td><td>Should work with the address <code>http://127.0.0.1:8083/v1</code> and any API key</td></tr>
<tr><td><b>Apps that need <code>/v1/completions</code> or embeddings</b></td><td>These endpoints are not offered</td></tr>
</table>

## opencode

**The easy way:** on the page, open **Setup** and click **Connect opencode**. Your models then stand in opencode's list under **Pyroclast (local)**. New downloads are added and deleted models removed for as
long as it is on, whenever the page program runs. Tested with opencode 2.5.1.

- **Start the model on the page first,** then pick it in opencode. Picking one there does not start it.
- **Chat length:** how long a chat can get depends on your card and settings, so the right number is entered when a model runs for the first time. Until then it says 65,536 tokens, or what you chose for `--ctx`.
- **Your settings stay yours.** Pyroclast changes only the section `pyroclast` of `opencode.json` (or `opencode.jsonc`), comments and everything else stay. When you connect, it saves a copy beside it,
  `opencode.json.before-pyroclast`. If the file has a mistake in it, nothing is changed, and the page shows what to add by hand.
- **Models you have added yourself** for the same address are recognized and left as they are.
- **Disconnect** takes out what Pyroclast has added, and nothing else.

**By hand:** add this to `opencode.json`, then pick the model that is running under **Pyroclast (local)** in the model list:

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

## Start options

For `pyroclast serve`, `chat` and the other commands. Most of them are also on the page, under [Settings](#settings).

| Option | Default | Meaning |
| --- | --- | --- |
| `--ctx` | the model's own limit | longest chat, in tokens. Without it a chat can grow to what the model was made for, or to what fits on the card; the start says how far. If RAM is short, some experts live in graphics memory alone, which leaves less room; a number given here comes first, and more experts go to the SSD instead |
| `--reserve` | 4 or more; Muse 3 or more; less on cards under 20 GB | GiB of graphics memory left for Windows and other programs |
| `--gpu` | the largest supported card | which graphics card to use, by number |
| `--prefill-cpu-cost` | measured | how expensive the processor's part of reading a prompt is taken to be. Higher: the graphics card fetches more of the missing experts instead. Without this option Pyroclast [times the processor at the start](bench-results/2026-12-22-processor-timing/README.md), which is usually best. A number switches that off: 1 stands for a Ryzen 9 9950X3D. Not for Muse; Qwen4 files with NVFP4 experts always count as 1 |
| `--prefill-cpu-cost-1k` | off | the same per 1,024 new tokens, at most `--prefill-cpu-cost`: with 64 and 4 it is 4 up to 1K tokens, 16 at 4K and 64 from 16K on |
| `--slots` | 1 | answers written at the same time, up to 16, for [several agents](#several-agents-at-once). Not together with `--kv-spill` |
| `--turns` | reading | with `--slots`: who comes first while a long prompt is read. `reading`: the prompt; `even`: the others write for as long as the prompt is read; `writing`: they write for twice as long. [Numbers](#several-agents-at-once) |
| `--threads` | the processor's cores, at most 16 | processor threads for the experts |
| `--simd` | the best there is | `avx2` or `avx512`: instructions for the experts on the processor |
| `--card` | all there is | use no more graphics memory than a card with this many GiB has |
| `--park` | 8 (Muse 24) | GiB of RAM for keeping other chats ready (0 = off) |
| `--keep-chats` | 0 (off) | GiB on the SSD for long chats, so that they need not be read again after a restart. [More](#chats-that-outlast-a-restart) |
| `--slot-save-path` | off | a folder for chats that a program saves and restores by request. [More](#chats-that-outlast-a-restart) |
| `--ram` | what is free | GiB of RAM Pyroclast may use. If the experts do not fit, some are kept in graphics memory only, and the rarest on the SSD |
| `--learn` | on | only with experts on the SSD: `serve` counts which experts your chats use, and the next start has those in memory first. The first answer after a start came 1 to 15% faster. The folder `expert-use` beside the program holds these counts and no words; delete it to start afresh. `off`: neither counts nor looks |
| `--ssd` | auto | whether the experts that are needed least may stay on the SSD (NemoChonk and Qwen4). `auto`: only if the model would not start otherwise. `on`: also if the longest chat would be under 65,536 tokens otherwise. `off`: never. The answers are as good either way, but prompts are read slower. [More](HARDWARE.md#nemochonk-and-8-bit-qwen4-with-32-gb-of-ram) |
| `--table` | auto | Qwen4 only: where its word table for the layers is (4-bit file 10.7 GiB, 8-bit 20.3). `ram`, or `disk`: it stays on the SSD, and only the rows that are needed get read. The answers are the same. `auto` takes the SSD if RAM is so short that Pyroclast would not start or the longest chat would be under 65,536 tokens. [More](HARDWARE.md#qwen4-with-32-gb-of-ram) |
| `--belt` | auto | how many batches of experts move between RAM and the graphics card at once. More than 1 also lets the card calculate some experts straight from RAM (Qwen4 only). `auto` is 4 where few experts fit on the card, otherwise 1. The answers are as good either way |
| `--port` | 8083,8082 | ports to listen on |
| `--bind` | 127.0.0.1 | address to listen on. `0.0.0.0` opens Pyroclast to your network: **every device there can use it, without password or encryption** |
| `--tailscale` | off | `on`: learn this PC's name from Tailscale at the start, so that `tailscale serve --bg 8083`, which you run yourself, can pass requests on. Everyone your tailnet lets in can then use the model |
| `--hosts` | none | names under which a proxy on this PC, such as llama-swap, is reached, separated by commas. Not needed for `localhost` and plain addresses, except if a web page served by the proxy is to use Pyroclast |
| `--kv` | f16 | Not for DeepSeek. Keeps the context's keys and values in fewer bits than 16, so that more tokens fit on the card. Qwen4: `int8`, or `nvfp4` or `q4_0` with 4 bits, for 1.7 or 2.6 times as many tokens. NemoChonk and Muse Glimmer: `int8`, `k6v4` (keys in 6 bits, values in 4) or `q4_0`, for 1.6, 2.1 or 2.4 times as many with NemoChonk and 1.9, 2.9 or 3.6 times with Muse. **Not exact:** answers can differ from those without it ([Qwen4](MODELS.md#qwen4-files-with-nvfp4-experts), [NemoChonk and Muse](MODELS.md#a-chat-in-fewer-bits)) |
| `--model` | nemochonk | `nemochonk`, `qwen4` (8-bit), `qwen4-4bit`, `qwen4-3bit`, `qwen4-unbound`, `flash-next`, `deepseek`, `muse`, `muse-int4`, `muse-3bit`, or a model folder or file |
| `--kv-spill` | 0 (off) | GiB of page-locked RAM for streaming old KV blocks out of VRAM. Rounded down to whole blocks of the selected `--kv` format: 32 MiB for NemoChonk, 52, 27.6, 17.9 or 14.6 MiB for Muse Glimmer `f16`, `int8`, `k6v4` or `q4_0`, and 90, 51.25 or 32.5 MiB for Qwen4 `f16`, `int8` or 4-bit. Prompt reading stages spilled rows ahead in VRAM; Muse also stages them during writing, while NemoChonk and Qwen4 writing reads them directly over PCIe. Muse writing at 262K tokens is slower than without spill with an 8-block window (INT4: 197.5 tok/s off, 128.2 on; the automatic window reaches 199.9; [measurements](bench-results/2026-12-23-muse-kv-spill/README.md)) |
| `--kv-window` | automatic | blocks of 4,096 positions kept in VRAM for streamed KV; a power of two. Automatic keeps at most 8 blocks for NemoChonk and Qwen4; Muse Glimmer chooses the largest power of two that preserves the most context and fits its two staging buffers. Requires `--kv-spill`; must hold the prompt chunk and at least one open block |
| `--ple` | off | Qwen4 only: the word table for the layers from a file of its own, instead of the one in the model file. [More](MODELS.md#a-word-table-from-another-file) |
| `--lora` | off | Muse Glimmer 1.5 only: a GGUF LoRA adapter, rank 16 for `attn_output` and `ffn_down` |
| `--lora-scale` | 1 | strength of `--lora`; 0 turns it off and keeps the base model |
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
RAM. Just start the model again: since 0.6.25 Pyroclast notes such a start, also if the whole PC went down, and locks a quarter less from the next one on, until it works. The note is `page-lock.txt` beside the
program; delete it to try everything again. To choose yourself, set the environment variable `PYROCLAST_LOCK` to the most GiB to lock, or to 0: `$env:PYROCLAST_LOCK = "0"`.
On [a PC with graphics inside the processor](https://github.com/AlienTekOrigin/Pyroclast/issues/48) it went away once HIP saw only the card: `$env:HIP_VISIBLE_DEVICES = "1"`. The error message says which number yours has.

`pyroclast help` lists all commands, such as `chat` for a single question without a server.

## Several agents at once

With `--slots 4`, or **Agents at once** in the settings, Pyroclast writes up to four answers at the same time. A program
like opencode can then run several agents side by side instead of one after another. Requests beyond that wait in line.

All agents share each pass through the model, so together they are faster and each one alone is slower. Tokens per second on an RX 7900 XTX, short
questions on different topics:

| Agents | NemoChonk | Qwen4, 4-bit | Qwen3.8-Flash-Next | Muse Glimmer, INT4 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 145 | 198 | 64 | 114 |
| 2 | 204 | 299 | 77 | 145 |
| 4 | 262 | 361 | 82 | 201 |
| 6 | 281 | 422 | 79 | 243 |
| 8 | 269 | 390 | | 273 |

- **The text does not change.** Every agent gets what it would get alone.
- **Long prompts** are read in portions, so the others go on writing meanwhile, but slower. Instructions that all agents share are read once. **While a long prompt is read** in the settings, or `--turns`, says who comes first.
  With NemoChonk, one agent writing and another bringing a prompt of 143,588 tokens:

  | `--turns` | The writer meanwhile | The prompt is read in |
  | --- | ---: | ---: |
  | `reading` (default) | 35 tok/s | 57 s |
  | `even` | 59 tok/s | 78 s |
  | `writing` | about 85 tok/s | about 2 minutes |

  Alone, the writer gets 157 tok/s, and a prompt of 125,329 tokens takes 27 s. [Measurements](bench-results/2026-12-28-turns-and-saved-chats/README.md).
- **Memory** for chats is shared. If the chats outgrow the graphics card, a new one waits, or one steps aside in the middle of its answer and goes on later.
- **More than six** take turns, six in each pass. With Muse Glimmer all of them share every pass.
- DeepSeek takes turns too, and so do Qwen4, NemoChonk and Flash-Next with chat memory in fewer bits (`--kv`): that is no faster, but nobody waits for a long answer to end.

`/stats` and the page show what each agent does. Measurements: [most models](bench-results/2026-12-26-several-chats/README.md), [Muse Glimmer](bench-results/2026-12-27-muse-several-chats/README.md).

## Chats that outlast a restart

Pyroclast remembers what it has read of a chat only while it runs. After a restart a long chat has to be read again, which can take a minute. Two ways around that:

- **By itself:** choose **Chats kept on the SSD** in the settings, or start with `--keep-chats 32` for up to 32 GiB. Once Pyroclast has had nothing to do for ten seconds, it writes chats of more than 8,192 tokens to the
  folder `saved-chats`, and later those that have grown by an eighth. If a request goes on with one of them, it comes back, whichever program asks. When the room is used up, the chats that were not used for longest go.
- **By request,** as with llama.cpp and Strata: start with `--slot-save-path FOLDER`, then

  ```
  curl -X POST "http://127.0.0.1:8083/slots/0?action=save"    -H "Content-Type: application/json" -d "{\"filename\":\"chat1.bin\"}"
  curl -X POST "http://127.0.0.1:8083/slots/0?action=restore" -H "Content-Type: application/json" -d "{\"filename\":\"chat1.bin\"}"
  ```

  After a restore the next request sends the whole chat as always, and only what is new is read. The errors are 400, 404 (no such file), 501 (started without the option) and 507 (the drive is nearly full).

Good to know:

- **The chat comes back bit for bit,** and `pyroclast check` tests that. An answer can still be worded differently than without the restart, as it can after a visit to another chat: other experts are on the graphics card then, and card and processor round differently. Muse Glimmer has no experts, so there the words stay the same.
- **Private things:** the files hold what was said, and nothing protects them but your account. Delete the folder to be rid of them; deleting a chat on the page does not do that.
- **How fast:** a chat of 40,000 tokens was back in 0.1 to 0.4 seconds; reading it took 7 to 29. [Measurements](bench-results/2026-12-28-turns-and-saved-chats/README.md).
- **They only fit** the same model file, version of Pyroclast and `--kv`, `--kv-spill` and `--draft`. Others are not used, and the chat is read as usual.
- **The room:** a chat of 41,000 tokens took 0.5 GiB with NemoChonk, one of 44,000 took 1.2 GiB with 4-bit Qwen4, and one of 40,000 took 0.9 GiB with Muse Glimmer INT4. Pyroclast keeps 4 GiB of the drive free. A chat must also fit into the RAM for other chats (`--park`, 8 GiB).

## Experts that your chats use

If a model has more experts than graphics memory and RAM can hold, the rest stay on the SSD, and an answer that needs one of them waits for it. Which ones those are at the start follows from a list that is built in, the average of
many texts. So `serve` counts which experts your chats really use, and the next start has those in memory first.

- **On the Status page** a fire shows what is learnt: the bigger it is, the more. Its outline is real, a place along it for each layer of the model, and the height for how many of the layer's experts your chats need. Below it stands how much of what earlier chats needed was in memory at this start, and how much it would have been without learning.
- **What it brings:** with Qwen3.8-Flash-Next and `--ram 50`, the first 300 tokens after a start came 8 to 12% faster for code and 3 to 6% faster for everyday questions, also when the chats before were about something else.
  Pyroclast notices new topics by itself after some 160 tokens, so the difference then gets smaller.
- **What is noted:** how often each expert was used, in a file of about 100 KB for each model, in the folder `expert-use` beside the program. No words, nothing about what was said. Older counts fade. Delete the folder to start afresh.
- **Off:** **Learn from your chats** in the settings, or `--learn off`. The other commands, such as `bench` and `check`, never learn or look.

## API

`POST /v1/chat/completions` and `POST /v1/responses`, streaming or not. The Responses API is stateless: send the full conversation in `input`;
`previous_response_id` and `conversation` are not supported. Also `/v1/models`, `/v1/models/{id}`, `/v1/context`, `/health`, `/stats`, `/status` (busy or not, sizes of the last request), `/metrics` (counters
for Prometheus, named as in llama.cpp), `/props` and [`/slots`](#chats-that-outlast-a-restart). While the model loads, `/health` answers with
code 503 and `"status":"loading"`; chat requests wait until it is ready.

During a long wait both streaming endpoints send an SSE comment every 15 seconds of silence.
Clients reading the stream line by line should ignore lines starting with `:`. These comments carry no tokens.

| Setting | Notes |
| --- | --- |
| `temperature`, `top_p`, `min_p`, `top_k`, `seed` | choosing words |
| `max_tokens`, `stop` | ending an answer |
| `reasoning_effort` | `none`, `low`, `high`, `max` |
| `reasoning_budget_tokens` | ends the model's thoughts after so many tokens, so that `max_tokens` leaves room for the answer. 0 = no thoughts, -1 = no limit. A thought cut short can make the answer worse. `thinking_budget_tokens` means the same. Muse Glimmer cannot stop a thought: there it only chooses the effort (up to 512 `low`, up to 2,048 `medium`, above `high`), unless `reasoning_effort` is given |
| `tools`, `tool_choice` | function calls |
| `response_format` | `json_object` or `json_schema`. The model does not see the schema, so describe what you want in the prompt. Refused with error 400: `not`, `patternProperties`, `uniqueItems`, `contains`, `multipleOf`, `if`. `oneOf` counts as `anyOf`. |
| `frequency_penalty`, `presence_penalty` | over the answer so far |
| `repeat_penalty` with `repeat_last_n` | as in llama.cpp, over the last 64 tokens |
| `repetition_penalty` | as in vLLM, over everything |

Muse Glimmer also takes `medium` and `xhigh` as `reasoning_effort`; without it, it thinks at `xhigh`, as its own template does. Its makers recommend `temperature` 1.0,
`top_p` 0.95 and `top_k` 64.

**Thoughts** come as `reasoning_content`. The model remembers them only if the program sends them back with its next request, in `reasoning_content` or `reasoning` of that answer; the chat on the page does.

**Changing `reasoning_effort` within a NemoChonk chat** makes it read the whole chat again, because the effort stands at the start of the prompt. After 40,000 tokens that took [one user 9 seconds](https://github.com/AlienTekOrigin/Pyroclast/issues/75).

**Pictures** go into user messages or tool results as base64 `data:` URLs; links are not fetched. [What a picture costs](MODELS.md#pictures).

Answers carry OpenAI's `usage` and llama.cpp's `timings`, including `switch_ms`, `prepare_ms`, `slot_id`, `queue_ms`, `prefill_ms`, `ttft_ms` and `cache_diag`. `serve` writes JSON lines to stdout for token gaps over 500 ms, phases over 1 s and one summary per request; `/stats` keeps the last summary under `stall`. Token text is never recorded.

**Prompt progress.** With `"stream": true` and `"return_progress": true`, `/v1/chat/completions` says how far the prompt is, the way
[llama.cpp does](https://github.com/ggml-org/llama.cpp/commit/d7302849d26676f2a9f4b8f70c2e7e70c1b5da69): chunks with a `prompt_progress` of `total` (tokens
of the prompt), `cache` (known from before), `processed` (known by now, `cache` included) and `time_ms` (since the request came). `processed` only
rises, at most ten times a second, and ends at `total`. `/stats` has the same for the prompt that is being read: `"prompt": [known, all, known from
before, milliseconds of reading]`, or `null`.
