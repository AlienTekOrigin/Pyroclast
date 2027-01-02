# Using Pyroclast

[← Start page](../README.md)

[Page in the browser](#page-in-the-browser) · [Programs](#programs-that-can-use-it) · [opencode](#opencode) · [Start options](#start-options) · [Several agents](#several-agents-at-once) · [API](#api)

## Page in the browser

<img src="img/page.png" width="820" alt="The Status page of Pyroclast with 4-bit Qwen4 at work: reading 6,521 and writing 417 tokens per second in total, four agents with their speeds, graphs of the last minute, the load of the PC, and a picture of the PC that shows which part limits the speed, what fills the graphics memory, and where the model is">

On this page you get models, start and stop them, change their settings, chat, and see what Pyroclast is doing. It is part of `pyroclast.exe`: nothing else has to be installed.

**To open it,** double-click `open-pyroclast.bat` or `pyroclast.exe`, or run `pyroclast ui`. Its address is `http://127.0.0.1:8090`. It also opens by itself when `pyroclast.ps1` (Windows),
`pyroclast.sh` (Linux) or opencode, if you set it up to call one of them, starts a model, unless you have it open already. `PYROCLAST_PAGE=0` switches that off.

**From other devices,** or with one program for page and API: [`pyroclast serve --ui`](#page-and-api-on-one-address).

| | |
| --- | --- |
| **Status** | reading and writing speed, how far a long prompt is, graphs of the last minute, every agent, how busy the PC is, what fills the graphics memory, [where the weights are, and what limits the speed](#what-limits-the-speed). If a model does not start, it says why |
| **Chat** | a chat with a model, which can [look things up on the internet](#looking-things-up-on-the-internet) if you let it. If none runs, the first message starts the one that is chosen below it |
| **Models** | the GGUF files in the folder `models` and in one more that you can name. Each says whether Pyroclast can run it, and if not, why. They can be [deleted](#delete-a-model) here too |
| **Get models** | a search on Hugging Face for the models and their finetunes, and a list of those that were tested. It says whether a file can run and fits your PC |
| **Settings** | how a model starts: longest chat, graphics memory left for other programs, agents at once and many more, each one explained. [More](#settings) |
| **Setup** | three steps for a first start (your PC, a model, start it), and a check of the graphics card, driver, HIP library, processor, RAM and room for models. It opens by itself as long as there is no model. [opencode](#opencode) is connected here too, and other programs find their address here |

### What limits the speed

This section of the Status page names the part of your PC that holds up the writing, and what would help. It adds up everything a model has done on this PC, over all its runs, and moves on after every answer.

- **The picture** shows the parts of the PC in the order in which the model's data passes them. The rings say how much of the time of writing each part takes, in the last answer and on average. The one with the most glows, it is the limit. A light runs around the parts that work right now, faster the busier they are, and dots between them show which way data flows:
  - **Graphics card:** only the card works.
  - **Processor and RAM:** the processor reads and calculates the experts that are not on the card. The card works on its own meanwhile.
  - **SSD:** waiting for experts that are neither on the card nor in RAM. "Not needed" when the whole model fits into those two.
  - **Choosing words:** from the last layer with experts of one pass to the first of the next.

  The parts are measured, on one clock, by what Pyroclast waits for. Models without experts (Muse Glimmer, Gemma 4 31B) have no such parts: there it is always the card.
- **All numbers** opens a table with the averages while writing and while reading, and what is possible: 100% for the card and its memory, the highest clock that was seen, and the GB/s that Pyroclast has measured at its start for the ways from RAM to the
  processor and to the card. How busy the card's memory is comes from AMD's driver; not every card says it.

The sums lie in `logs/history.json`. Delete that file, or the model's entry in it, to begin anew, for example after a new graphics card.
What is wrong right now, such as a card that is too hot or graphics memory that is full, appears above it.

**Where the model is** shows how much of the weights lies in graphics memory, in RAM and on the SSD. Every weight counts once, where it is used: an expert on the card that also has a copy in RAM counts for the card.

Programs get the same from `/stats`: `storage` (bytes in graphics memory, RAM and on the SSD), `token_time` (of the last answer, in ms for one token: all of it, then the four parts) and `work` (of all answers since the start: tokens, ms, the four
parts in ms, passes, experts looked up, those not on the card, and bytes: read from RAM by the processor, sent to the card while writing and while reading, come from there while writing and while reading; and guesses), `paths` (the GB/s measured at the start, from RAM to the processor and to the card).

### Chat

<img src="img/page-chat.png" width="820" alt="The Chat page: earlier chats at the side, an answer with its sources on the internet, and its speed below">

Earlier chats are at the side. They are kept in the folder `chats` beside `pyroclast.ps1`, on this PC only, until you delete them. You can attach text files (code, notes, CSV, up to 4 MiB)
and, if the model can see them, pictures. Word, Excel and PDF files cannot be read.

- **Below a message** are buttons to copy it, to have the last answer written again, and to change one of your own messages. A changed message replaces the old one and everything after it.
- **Code** has a button to copy it.
- **Below the message** you choose the model and how much it thinks. The plus sign has files, the web and **Tuning**: temperature, top-p and a system prompt, which count for all chats on this browser. They can be saved together as a profile with a name, to switch between them.

#### Looking things up on the internet

**Web search**, behind the plus sign below the message, lets the model open web pages, follow their links and search while it answers. It is off until you switch it on, and works with every model.
Above the answer you see each search and each page, with links to what was found. Long pages are read in parts, and one answer can look up ten things at most.

- **No account and no key:** Pyroclast opens the pages itself. If the model knows a site that has the answer, it goes straight there. Only a search needs somebody's index of the web, and that is
  DuckDuckGo's. It sometimes refuses programs. Pyroclast then leaves it alone for 15 minutes and searches only Wikipedia; naming the site in your question helps.
- **What leaves your PC:** the words of a search go to [DuckDuckGo](https://duckduckgo.com) (to Wikipedia if DuckDuckGo does not answer), and the sites that are opened see your internet address, as they would in a browser. The model picks
  the words of a search, and they can come from your chat or your files. With web search off, the chat asks nothing on the internet.
- **It may open any public site,** but nothing on your PC or in your own network.
- **Be careful with secrets.** A web page can try to talk a model into things, for example into opening an address that has something from your chat in it. The model is told not to, but that is no guarantee.
  You see each address it opens. For chats with passwords or private files, leave web search off.
- **Limits:** pages that show their text only with scripts, that want a login, or that keep programs out cannot be read, and neither can PDF files. Pages can be wrong, and so can the model about them.
- **Other programs** that use Pyroclast's API do not get this: they bring tools of their own.

### Delete a model

The bin beside a model first shows the files that belong to the model, with their sizes, and deletes them only after you confirm. A draft model, picture reader or word table beside it goes too, unless another
model of the same family is on the PC: that one may use it. A running model is stopped first. The files do not go to the recycle bin, so this cannot be undone.

### Get models

The search looks on Hugging Face for the models that Pyroclast runs and for their finetunes. **Tested models** below it unfolds the versions that were tried with Pyroclast, each with a word on whom it suits.

<img src="img/page-get.png" width="820" alt="The page Get models: the search, and the tested models unfolded below it">

- **Filters:** by family, words in the name, bits per number, and whether a file fits your PC. The list can be ordered by downloads, likes, last change or age. Nothing is asked on the internet before your first search.
- **"Fits this PC"** goes by the sizes that were tested. In the list of projects it is an estimate from the bits in the file names; the check before a download is exact.
- **Before the download** of anything large, the first megabytes of a file are read, and the same check as at a start says whether it can run. A draft model and a picture reader
  come along if the file has none and there is none on the PC.
- **Downloads** can be paused, go on after a crash or a restart, and are compared with the checksum on Hugging Face. They need the program `curl`, which is part of Windows 10 and 11.
  Set `PYROCLAST_DOWNLOADS` to override the default downloads directory; an explicitly chosen folder or `--models` still takes precedence.
  Files that ask for a login are not supported.
- **Where models come from:** Hugging Face. Where it cannot be reached, **Download from** below the search takes the address of a mirror of your own choice, such as `https://mirror.example`; **Back to Hugging Face** undoes that.
  Search, checks and downloads then all go there and never quietly to another site. Use only a mirror that you trust: the checksums come from it too. It has to be `https://`, except for a program on the same PC, and no login is sent to it.
  With `serve --ui` only the PC that Pyroclast runs on can change it; for one without a browser, set `PYROCLAST_HUB` to the address before the start. What was chosen on the page counts more.
- **Behind a proxy:** searches and downloads use `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` from the environment that Pyroclast was started in, as `curl` does. This is not "Names of your proxy" in the settings, which is about requests that come in.

### Settings

The settings are kept in `settings.json` beside `pyroclast.ps1` and `pyroclast.sh`, for each model. They are the [start options](#start-options) below and count for every start from the page, from these scripts and from opencode, but not for
`pyroclast serve`. Saving them for the running model restarts it, which takes 10 to 30 seconds. If it does not start with the new ones, the ones before come back. Options that open Pyroclast to a network are not among them: that is the switch **LAN access** under **For other programs** on the Setup page, or the command line.

**LoRA adapter** (Muse Glimmer) lists the adapters that lie in your model folders, and **Strength of the adapter** how much they count. [More](MODELS.md#lora-adapters)

**Names of your proxy** are typed, not chosen: the names under which a proxy on this PC, such as llama-swap, passes requests on, with commas between them. In `settings.json` that is `"hosts": "ai.example.com,my-box"`, without spaces. An address copied from the browser is cut down to its name.

### Page and API on one address

`pyroclast serve --ui` serves the page on the server's own address and port, so `--bind`, `--lan` and `--port` count for both:

```
pyroclast serve --model qwen4-4bit --bind 192.168.1.5 --port 8080 --ui --api-key KEY
```

| Address | |
| --- | --- |
| `http://192.168.1.5:8080` | the page |
| `http://192.168.1.5:8080/v1` | the [API](#api), with `/health`, `/stats` and the others beside it as always |

- **With `--bind` or `--lan on`, everybody who reaches the address can do all that the page can:** start and stop models, delete them, download others, change settings and read the chats that are kept on this PC. So give it
  [a key](#a-key-for-page-and-api), or do that only in a network where you trust everybody. Web pages from elsewhere are still refused. Without both only this PC gets in.
- **The switch LAN access** on the Setup page opens and closes the page and the API together, until Pyroclast ends; to have it on from the start, add `--lan on`. Only the PC that Pyroclast runs on can switch it.
- **The page stays** when you change the model, stop it, or when it ends with an error, and so does the address for your programs. Requests that come while a model loads wait for it. Without a model the API answers with code 503.
  A model that has ended with an error is not started again by itself: the page says why and has a button for it.
- **What you type counts for the model you name:** it starts with exactly these options. If you start it again on the page, the [settings](#settings) you have chosen there come on top, and count more where both say something.
  Other models that you start on the page get their own settings, and of what you typed only `--api-key`, `--gpu`, `--simd`, `--hosts`, `--progress`, `--tailscale` and `--slot-save-path`.
- **Without `--model`** it starts NemoChonk as `serve` always does; if that is not on the PC, nothing, and you choose a model on the page. `--models DIR` looks for models there too.
- **The engine is a process of its own,** which listens on a port from 18083 on that only this PC reaches. It ends with the program you started. What it says appears in your terminal, and in the folder `logs`. Runtime log lines use `YYYY-MM-DDTHH:MM:SSZ LEVEL message`; `PYROCLAST_LOG_LEVEL=error`, `warn`, `info` (default), or `debug` controls their verbosity.

### Several models on one address

`pyroclast serve --ui --router` starts without a model. Every request names the one it wants in `model`, and Pyroclast loads it when it is needed:

```
pyroclast serve --ui --router --bind 192.168.1.5 --port 8080 --api-key KEY
```

- **There is no list to write:** `/v1/models` shows every model that the page finds and that can run, with its state (`unloaded`, `loading` or `loaded`). `--models DIR` looks in another folder too. The short names of `--model` also work.
- **One model at a time.** Requests stand in one line, in the order they came. If the next one names another model, the answers that are being written are finished first, then the model is changed. So programs that take turns with
  different models wait for a load each time, and a chat has to be read again after a change.
- **The first answer takes as long as the model loads,** and until then nothing is sent. Give your program enough time.
- **Each model has its own [settings](#settings)** from the page. `--model` and options about one model, such as `--ctx`, are refused here.
- **A request without `model`, or with a name that is not there,** gets code 400. Only `/v1/chat/completions` and `/v1/responses` load a model; `/stats`, `/metrics` and the others are about the one that runs, and answer with 503 if there is none.
  `/health` says 200 as soon as Pyroclast runs, with or without a model.
- **Stop on the page** frees the card and sends away the requests that wait. The next request loads a model again. Start and Stop on the page do not wait for answers that are being written.
- **A model that does not start** is not tried again for a minute; the answer (503) says why.

### A key for page and API

With a key only those who know it get in. Without one nobody is asked.

- **On the page:** **Setup**, **For other programs**, **API key**. Type one or let the page make one, copy it, and save it. It counts at once, also for a model that is running. **Remove key** lets everybody in again.
  It is kept in `ui.json` beside `pyroclast.ps1` and `pyroclast.sh`, readable like a password in a text file, and counts for every start of this Pyroclast: from the page, from the scripts and for `pyroclast serve`.
- **On the command line:** `--api-key KEY` or `PYROCLAST_API_KEY`. Either counts more than the saved one, and then the page does not change it.
- **With `serve --ui`** only the PC that Pyroclast runs on can change it, and after a change everybody has to log in again. In Docker set [`API_KEY`](DOCKER.md) instead.

What it does:

- **The page** (`--ui`) shows a login that asks for the key. A browser stays logged in for 30 days, until you click **Log out**, or until Pyroclast is started anew or gets another key.
- **Programs** send it as their API key, that is as `Authorization: Bearer KEY`. Without it, or with a wrong one, they get error 401. Only `/health` answers everybody: it says whether Pyroclast runs, and with which model.
- **opencode** gets the key too if you connect it on the page. It is then in opencode's settings file.
- **Take a long one,** as **Make one** on the page does, or `openssl rand -hex 24`. It may have letters, digits and signs, but no spaces. A wrong key is answered only after a second, so that nobody can try many.
- **There is still no encryption.** Who can listen in on your network can read the key and your chats. Over the internet put a proxy with https in front, or use [Tailscale](#start-options).
- **Other users of the same PC** can see what follows a command. `PYROCLAST_API_KEY=KEY pyroclast serve ...` keeps it out of there.
- **`pyroclast ui`** asks for no key, because only this PC can open it. For a server that was started with `--api-key`, give it the same: `pyroclast ui --api-key KEY`.

### New versions

Once a day, while the page is open, Pyroclast asks GitHub for the list of its versions. The request says nothing about you or your PC, not even which version you have. If there is a newer one, **"0.8.1 is out"** appears at the bottom left. A click shows what changed since your version, and these choices:

- **Update now** loads the new version, checks it against the checksum of the release, and goes on as the new one. The page comes back by itself, and a model that was running is started again.
- **Remind me in a week**, **Skip this version** and **Never tell me** hide the notice. The switch **Look for new versions once a day** on the Setup page brings it back or ends the daily look, and **Check now** looks at once.
- **The version before** stays on your PC and can be brought back in the same place.

The button is there if Pyroclast was installed with [the one command](../README.md#getting-started) and the page runs as `pyroclast ui`. Otherwise (Docker, `serve --ui`, built by yourself, a package) the page shows the command that brings yours up to date.

### Start and stop from a terminal

| | |
| --- | --- |
| `pyroclast` | starts the page in the background and opens it |
| `pyroclast start --model FILE --port 8080` | starts a model in the background and waits until it is ready. Any name from the list of models and any [option](#start-options) can follow |
| `pyroclast status` | the version, what is running, where, and whether it answers |
| `pyroclast restart` | the same model with the same options once more; options that you name take the place of the old ones |
| `pyroclast stop` | stops model and page |
| `pyroclast update`, `update --check` | installs the newest version, or only says whether there is one |

An API key that follows `start` does not show in the list of processes, and it is not kept: `restart` asks for it again, unless it is [saved on the page](#a-key-for-page-and-api).

**Logs:** while a server runs, every line has date, time and level. `PYROCLAST_LOG_LEVEL` is `error`, `warn`, `info` (default) or `debug`.

### Good to know

- **Closing its window stops the model.** The window that `pyroclast ui` runs in belongs to the page, and the model that was started there ends with it. Closing only the browser stops nothing.
- **A page that a script opened** has no window. It ends by itself when no model runs and nobody has had it open for ten minutes, and a model that the script started runs on without it.
  The page can stop and restart that one too, but not a model of another copy of Pyroclast.
- **Only this PC can open it.** Without a desktop, for example over SSH, open it on your own PC through a tunnel: `ssh -L 8090:127.0.0.1:8090 NAME`. Or let the server show it: [`serve --ui`](#page-and-api-on-one-address).

| Option of `pyroclast ui` | |
| --- | --- |
| `--port N` | port of the page, 8090 |
| `--browser off` | does not open the browser |
| `--models DIR` | looks for models there too |
| `--engine-port A,B` | ports of the engine, 8083,8082 |
| `--api-key KEY` | the key of the server, if it was started with [one](#a-key-for-page-and-api) |

On Linux a script starts a model in the background and opens the page:

```sh
./pyroclast.sh start qwen4-4bit     # the other names: nemochonk, qwen4, qwen4-3bit, qwen4-unbound, flash-next, deepseek, hy4, muse, muse-int4, muse-3bit, muse-ora, gemma-26b-qat, gemma-31b
./pyroclast.sh start --model /models/x.gguf --port 8080 --kv int8   # any model name or file, and any option of the engine
./pyroclast.sh stop                 # also: status, restart (with the model and options of the last start)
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
| `--reserve` | 4 or more; Muse 3 or more; less on cards under 20 GB | GiB of graphics memory that Pyroclast's own buffers leave. The graphics driver, Windows and other programs take theirs from it, so less than that stays free |
| `--keep-free` | off | instead of `--reserve`: MiB of graphics memory that stay really free. What the driver and other programs hold is measured at the start and left besides. [More](#which-reserve) |
| `--gpu` | the largest supported card | which graphics card to use, by number |
| `--prefill-cpu-cost` | measured | how expensive the processor's part of reading a prompt is taken to be. Higher: the graphics card fetches more of the missing experts instead. Without this option Pyroclast [times the processor at the start](bench-results/2026-12-22-processor-timing/README.md), which is usually best. A number switches that off: 1 stands for a Ryzen 9 9950X3D. Not for Muse; Qwen4 files with NVFP4 experts always count as 1 |
| `--prefill-cpu-cost-1k` | off | the same per 1,024 new tokens, at most `--prefill-cpu-cost`: with 64 and 4 it is 4 up to 1K tokens, 16 at 4K and 64 from 16K on |
| `--slots` | 1 | answers written at the same time, up to 16, for [several agents](#several-agents-at-once). Not together with `--kv-spill` |
| `--turns` | reading | with `--slots`: who comes first while a long prompt is read. `reading`: the prompt; `even`: the others write for as long as the prompt is read; `writing`: they write for twice as long. [Numbers](#several-agents-at-once) |
| `--threads` | the processor's cores, at most 16 | processor threads for the experts, up to the number of cores. With more than 16 cores, more threads can be a little faster: [on a Threadripper with 32](https://github.com/AlienTekOrigin/Pyroclast/issues/156) reading gained 2 to 10% |
| `--simd` | the best there is | `avx2` or `avx512`: instructions for the experts on the processor |
| `--card` | all there is | use no more graphics memory than a card with this many GiB has |
| `--park` | 8 | GiB of RAM for keeping other chats ready (0 = off) |
| `--keep-chats` | 0 (off) | GiB on the SSD for long chats, so that they need not be read again after a restart. [More](#chats-that-outlast-a-restart) |
| `--keep-idle` | 10 | seconds without work before a chat is saved to the SSD, with `--keep-chats` |
| `--slot-save-path` | off | a folder for chats that a program saves and restores by request. [More](#chats-that-outlast-a-restart) |
| `--system-append` | off | a text file whose contents are added to the system message of every request, for example rules that should count for every program. The file is read when the model starts |
| `--ram` | what is free | GiB of RAM Pyroclast may use. If the experts do not fit, some are kept in graphics memory only, and the rarest on the SSD |
| `--learn` | on | only with experts on the SSD: `serve` counts which experts your chats use, and the next start has those in memory first. The first answer after a start came 1 to 15% faster. The folder `expert-use` beside the program holds these counts and no words; delete it to start afresh. `off`: neither counts nor looks |
| `--ssd` | auto | whether the experts that are needed least may stay on the SSD (NemoChonk and Qwen4). `auto`: only if the model would not start otherwise. `on`: also if the longest chat would be under 65,536 tokens otherwise. `off`: never. The answers are as good either way, but prompts are read slower. [More](HARDWARE.md#nemochonk-and-8-bit-qwen4-with-32-gb-of-ram) |
| `--table` | auto | Qwen4 only: where its word table for the layers is (4-bit file 10.7 GiB, 8-bit 20.3). `ram`, or `disk`: it stays on the SSD, and only the rows that are needed get read. The answers are the same. `auto` takes the SSD if RAM is so short that Pyroclast would not start or the longest chat would be under 65,536 tokens. [More](HARDWARE.md#qwen4-with-32-gb-of-ram) |
| `--belt` | auto | how many batches of experts move between RAM and the graphics card at once. More than 1 also lets the card calculate some experts straight from RAM (Qwen4 only). `auto` is 4 where few experts fit on the card, otherwise 1. The answers are as good either way |
| `--port` | 8083,8082 | ports to listen on |
| `--bind` | 127.0.0.1 | address to listen on. `0.0.0.0` opens Pyroclast to your network: **every device there can use it, without encryption, and without password unless you set `--api-key`** |
| `--temp`, `--top-p`, `--min-p`, `--top-k` | what suits the model | temperature, top-p, min-p and top-k for requests that name none. [More](#how-words-are-chosen) |
| `--parts` | none | another folder in which parts of a split model may lie, for example on another drive; several as in `PATH`. The page looks in all its folders by itself |
| `--lan` | off | `on`: other devices in this PC's network can use the model too, **without encryption, and without password unless you set `--api-key`**. The Setup page switches it while the model runs. While it is off, Pyroclast does not listen on the network at all |
| `--lan-bind` | 0.0.0.0 | with `--lan on`: the address of this PC through which other devices reach it. `0.0.0.0`: all of them. The Setup page has a list |
| `--lan-port` | first of `--port` | with `--lan on`: the port for other devices. For this PC those of `--port` stay |
| `--progress` | 0 (off) | print a line in the terminal every so many seconds while a prompt is read and while an answer is written: the speed since the last line and the average. With `--slots`, the lines of an answer carry its slot, and reading is not shown |
| `--ui` | off | `serve` only: also serves [the page](#page-and-api-on-one-address), on the same address and port |
| `--unload-after` | off | with `--ui`: minutes without a request after which the model gives back the card and the RAM; the next request for an answer loads it again, which takes as long as a start. For example `--unload-after 15` |
| `--router` | off | with `--ui`: no model at the start; [every request names one](#several-models-on-one-address), which is loaded when it is needed |
| `--api-key` | none | `serve` only: the API answers only programs that send this key, and the page of `--ui` [asks for it](#a-key-for-page-and-api) first. Without it nobody is asked. The variable `PYROCLAST_API_KEY` does the same |
| `--tailscale` | off | `on`: learn this PC's name from Tailscale at the start, so that `tailscale serve --bg 8083`, which you run yourself, can pass requests on. Everyone your tailnet lets in can then use the model |
| `--hosts` | none | names under which a proxy on this PC, such as llama-swap, is reached, separated by commas. Also on the [Settings page](#settings). Not needed for `localhost` and plain addresses, except if a web page served by the proxy is to use Pyroclast |
| `--kv` | f16 | Not for DeepSeek and Hy4.1. Keeps the context's keys and values in fewer bits than 16, so that more tokens fit on the card. Qwen4: `int8`, or `nvfp4` or `q4_0` with 4 bits, for 1.7 or 2.6 times as many tokens. NemoChonk, Muse Glimmer and Gemma 4: `int8`, `k6v4` (keys in 6 bits, values in 4) or `q4_0`, for 1.6, 2.1 or 2.4 times as many with NemoChonk and 1.9, 2.9 or 3.6 times with Muse. **Not exact:** answers can differ from those without it ([Qwen4](MODELS.md#qwen4-files-with-nvfp4-experts), [NemoChonk and Muse](MODELS.md#a-chat-in-fewer-bits)) |
| `--model` | nemochonk | `nemochonk`, `qwen4` (8-bit), `qwen4-4bit`, `qwen4-3bit`, `qwen4-unbound`, `flash-next`, `deepseek`, `hy4`, `muse`, `muse-int4`, `muse-3bit`, `muse-ora`, `gemma-26b-qat`, `gemma-26b`, `gemma-26b-8bit`, `gemma-31b`, or a model folder or file |
| `--kv-spill` | 0 (off) | GiB of page-locked RAM for streaming old KV blocks out of VRAM. Not for Qwen3.8-Flash-Next, DeepSeek and Hy4.1. Rounded down to whole blocks of the selected `--kv` format: 32 MiB for NemoChonk, 52, 27.6, 17.9 or 14.6 MiB for Muse Glimmer `f16`, `int8`, `k6v4` or `q4_0`, and 90, 51.25 or 32.5 MiB for Qwen4 `f16`, `int8` or 4-bit. Prompt reading stages spilled rows ahead in VRAM; Muse also stages them during writing, while NemoChonk and Qwen4 writing reads them directly over PCIe. Muse writing at 262K tokens is slower than without spill with an 8-block window (INT4: 197.5 tok/s off, 128.2 on; the automatic window reaches 199.9; [measurements](bench-results/2026-12-23-muse-kv-spill/README.md)) |
| `--kv-window` | automatic | blocks of 4,096 positions kept in VRAM for streamed KV; a power of two. Automatic keeps at most 8 blocks for NemoChonk and Qwen4; Muse Glimmer chooses the largest power of two that preserves the most context and fits its two staging buffers. Requires `--kv-spill`; must hold the prompt chunk and at least one open block |
| `--ple` | off | Qwen4 only: the word table for the layers from a file of its own, instead of the one in the model file. [More](MODELS.md#a-word-table-from-another-file) |
| `--lora` | off | Muse Glimmer 1.5 only: a GGUF LoRA adapter of any rank up to 256, for `attn_q`, `attn_gate`, `attn_k`, `attn_v`, `attn_output` and `ffn_down`. A path, or the name of a file in the model folders. The Settings page offers those it finds |
| `--lora-scale` | 1 | strength of `--lora`; 0 turns it off and keeps the base model |
| `--draft` | found by itself | draft head: a folder for NemoChonk, a file for Qwen4 and Muse, or `off` |
| `--eyes` | found by itself | picture reader file, or `off` |
| `--eyes-memory` | auto | NemoChonk and Qwen4/Flash picture readers: `ram` keeps the reader in RAM (page-locked when possible), `file` streams it from the GGUF file, `auto` keeps it in RAM and uses the file only when there is not enough free RAM (512 MiB is left free besides the reader's size). `file` uses about 3 GiB less RAM for the BF16 NemoChonk reader but reads it from the drive again when the file is not in the page cache. The picture output is the same in both modes. Muse Glimmer, DeepSeek and Gemma 4 keep their picture reader in RAM |

<a id="which-reserve"></a>**Which `--reserve`?** It is what Pyroclast's own buffers leave of the whole card, not what the task manager shows as free: the driver's share for Pyroclast and everything other programs hold
come out of it. Without the option Pyroclast adds up what other programs hold at the start; a number given here is taken as it is. To say what is to stay free in the end, use
`--keep-free` with a number of MiB, such as `--keep-free 1024`. It counts what is in use at the start: programs opened later take from what is free. What the driver takes last was measured under Windows
on an RX 7900 XTX only, where about 0.1 GiB more than that stayed free at most; elsewhere it can be a little more or less. With `--ctx`, or if the chat is shorter than the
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

**The PC goes down while a prompt is read?** Black screen, fans at full speed, then a restart: on one PC with an RX 6800 XT, Windows and NemoChonk in 2 bits that went away with the environment variable
`PYROCLAST_CARD_COPIES` set to `off`: `$env:PYROCLAST_CARD_COPIES = "off"`. Reading a prompt then copies no experts from place to place inside the card. Only files with experts of several sizes do that, such as NemoChonk in 2 and
3 bits; for all others the setting changes nothing. It was as fast there. The cause is not known, so please tell if it helps you too.

**"The model's scores are no numbers any more", or one word again and again?** The graphics card has probably miscalculated. On [one PC](https://github.com/AlienTekOrigin/Pyroclast/issues/135) it was undervolted by 125 mV, and at 50 mV
the fault was gone. Games can run fine with such settings all the same. Please try the card's standard settings, and run `pyroclast check`: "identical to the last bit" has to say `yes` everywhere.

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

- **By itself:** choose **Chats kept on the SSD** in the settings, or start with `--keep-chats 32` for up to 32 GiB. Once Pyroclast has had nothing to do for ten seconds (change this with `--keep-idle SEC`), it writes chats of more than 8,192 tokens to the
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
- **What is noted:** how often each expert was used, in a file of about 100 KB for each model, in the folder `expert-use` beside the program. No words, nothing about what was said. Older counts fade. Delete the folder to start afresh. The environment variable `PYROCLAST_NOTES` names another folder for `expert-use` and `page-lock.txt`, for example where nothing can be written beside the program. `PYROCLAST_DATA` does the same for what belongs to the page: settings, chats, logs and the chats saved on the SSD.
- **Off:** **Learn from your chats** in the settings, or `--learn off`. The other commands, such as `bench` and `check`, never learn or look.

## API

`POST /v1/chat/completions` and `POST /v1/responses`, streaming or not. With [`--api-key`](#a-key-for-page-and-api) every request needs the key, except `/health`. The Responses API is stateless: send the full conversation in `input`;
`previous_response_id` and `conversation` are not supported. Also `/v1/models`, `/v1/models/{id}`, `/v1/context`, `/health`, `/stats`, `/status` (busy or not, sizes of the last request), `/metrics` (counters
for Prometheus, named as in llama.cpp), `/props` and [`/slots`](#chats-that-outlast-a-restart). While the model loads, `/health` answers with
code 503 and `"status":"loading"`; chat requests wait until it is ready.

During a long wait both streaming endpoints send an SSE comment every 15 seconds of silence.
Clients reading the stream line by line should ignore lines starting with `:`. These comments carry no tokens.

| Setting | Notes |
| --- | --- |
| `temperature`, `top_p`, `min_p`, `top_k`, `seed` | choosing words. What you leave out is set [for each model](#how-words-are-chosen) |
| `max_tokens`, `stop` | ending an answer. Thoughts count as well: see [below](#thoughts-and-max_tokens) |
| `reasoning_effort` | `none`, `low`, `high`, `max` |
| `reasoning_budget_tokens` | ends the model's thoughts after so many tokens, so that `max_tokens` leaves room for the answer. 0 = no thoughts, -1 = no limit. A thought cut short can make the answer worse. `thinking_budget_tokens` means the same. With Muse Glimmer it only chooses the effort (up to 512 `low`, up to 2,048 `medium`, above `high`), unless `reasoning_effort` is given |
| `tools`, `tool_choice` | function calls. While streaming, the arguments arrive in pieces as they are written. The last piece of a call also has `"end": true`, which is not part of OpenAI's format and can be ignored |
| `response_format` | `json_object` or `json_schema`. The model does not see the schema, so describe what you want in the prompt. Refused with error 400: `not`, `patternProperties`, `uniqueItems`, `contains`, `multipleOf`, `if`. `oneOf` counts as `anyOf`. |
| `frequency_penalty`, `presence_penalty` | over the answer so far |
| `repeat_penalty` with `repeat_last_n` | as in llama.cpp, over the last 64 tokens |
| `repetition_penalty` | as in vLLM, over everything |
| `logit_bias` | makes single tokens more or less likely from the first word on, thoughts included: `{"1234": -4}`, the number of a token and -100 to 100, added to its score. At most 64 tokens; control tokens such as the end of the answer are left alone. The numbers differ from model to model |

Muse Glimmer also takes `medium` and `xhigh` as `reasoning_effort`; without it, it thinks at `xhigh`, as its own template does.

<a id="how-words-are-chosen"></a>
**How words are chosen** if your program does not say it. These are the values from the model cards, except for NemoChonk. What your program sends always counts instead, each value by itself. To change temperature and top-p for programs that send none, use the Settings page or `--temp` and `--top-p`; `--min-p` and `--top-k` exist as options only.

| Model | `temperature` | `top_p` | `min_p` | `top_k` |
| --- | ---: | ---: | ---: | ---: |
| [NemoChonk Nano 95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | 0.7 | 0.95 | 0.005 | off |
| [Qwen4 35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | 1.0 | 0.95 | off | 20 |
| The same without thinking (before 0.6.7 as with thinking) | 0.7 | 0.8 | off | 20 |
| [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 1.0 | 0.95 | off | 64 |
| [DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | 1.0 | 1.0 | off | off |
| [Hy4.1 Flash](MODELS.md#hy41-flash) | 0.9 | 1.0 | off | off |
| [Gemma 4](https://huggingface.co/google/gemma-4-31B-it) | 1.0 | 0.95 | off | 64 |

**NemoChonk:** Mistral recommends `temperature` 1.0 and `top_p` 1.0. Answers get more varied that way, but the next words are harder to guess: here it wrote about 187 instead of 203 tok/s. To use these values, choose them on the Settings page, or send them with the request.

For Qwen without thinking the makers also name a `presence_penalty` of 1.5 against endless repetition. Pyroclast does not set it by itself, because they warn that it can mix languages and make answers slightly worse.

<a id="thoughts-and-max_tokens"></a>
**Thoughts and `max_tokens`.** A model that thinks for long can use up `max_tokens` before it answers. If your request says nothing about thinking, Pyroclast keeps the last quarter of `max_tokens` (64 to 1,024 tokens) for
the answer: a model that is still thinking then has to stop and answer. With 1,280 that is after 960 tokens. An answer that begins earlier stays as it is. A thought cut short can make the answer worse, so give hard questions plenty of
`max_tokens`, or choose a lower `reasoning_effort`. A request with `reasoning_effort` or `reasoning_budget_tokens` is left alone: there the thoughts may take everything, and `content` stays empty. `reasoning_budget_tokens: -1` switches this off.

**Thoughts** come as `reasoning_content`. The model remembers them only if the program sends them back with its next request, in `reasoning_content` or `reasoning` of that answer; the chat on the page does.

**Changing `reasoning_effort` within a NemoChonk chat** makes it read the whole chat again, because the effort stands at the start of the prompt. After 40,000 tokens that took [one user 9 seconds](https://github.com/AlienTekOrigin/Pyroclast/issues/75).

**Pictures** go into user messages or tool results as base64 `data:` URLs; links are not fetched. [What a picture costs](MODELS.md#pictures).

Answers carry OpenAI's `usage` and llama.cpp's `timings`.

**Prompt progress.** With `"stream": true` and `"return_progress": true`, `/v1/chat/completions` says how far the prompt is, the way
[llama.cpp does](https://github.com/ggml-org/llama.cpp/commit/d7302849d26676f2a9f4b8f70c2e7e70c1b5da69): chunks with a `prompt_progress` of `total` (tokens
of the prompt), `cache` (known from before), `processed` (the engine's confirmed token position, `cache` included) and `time_ms` (accumulated processing time, excluding queueing and pauses between portions). `processed` only
rises, at most ten times a second, and ends at `total`. It only counts whole chunks
that are read, so with long chunks it moves in large steps. `/stats` has the same for the prompt that is being read: `"prompt": [known, all, known from
before, milliseconds of reading]`, or `null`; there the first number is also estimated within a chunk.
