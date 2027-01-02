# Changelog

Speeds are from an RX 7900 XTX with a Ryzen 9 9950X3D. All numbers: [from version to version](docs/benchmarks/versions.md).

## 0.8.0 - 2027-01-02

**New**
- **Agnes 3.1 Flash**, a relative of Qwen4 with 48 layers, by [ppkrol](https://github.com/ppkrol) (#239, #240). The 2-bit file writes **264** tok/s here and reads up to **6,873**, with all experts on a 24 GB card. [More](docs/MODELS.md#agnes-31-flash) · [Numbers](docs/bench-results/v0.8.0/README.md)
- **The page tells you about new versions,** shows what changed and installs them with one click. A model that runs is started again afterwards, and the version before can be brought back. You can postpone a notice, skip a version, or switch the daily look at GitHub off. [More](docs/USAGE.md#new-versions)
- **`pyroclast start`, `stop`, `status`, `restart` and `update`** work from any terminal, by [PaulichP](https://github.com/PaulichP) (#267, #212). `pyroclast` alone opens the page. [More](docs/USAGE.md#start-and-stop-from-a-terminal)
- **A model that nobody uses can give the card back:** `serve --ui --unload-after 15` unloads it after 15 minutes without a request, and the next request loads it again. Asked for by [thigger](https://github.com/thigger) (#275).
- **Log lines with date, time and level** while a server runs, and `PYROCLAST_LOG_LEVEL` for more or fewer of them, by [epic0421](https://github.com/epic0421) (#266).
- **`--system-append FILE`** adds a text of yours to the system message of every request, by [eri-ku](https://github.com/eri-ku) (#272, #237).
- **`serve` takes `--min-p` and `--top-k`** for requests that name none, as it did `--temp` and `--top-p`. Asked for by [tannisroot](https://github.com/tannisroot) (#282).

**Faster**
- **Qwen4 files with 2 or 3 bits** that fit none of the kernels made for one kind of file keep their experts as tight as in the file, and so does Agnes. Before, they were unpacked to 4 bits. Far more of them fit in graphics memory now: with Agnes in 2 bits all 12,288 on 24 GB instead of 9,505, which made a step of writing about 9% shorter together with leaner kernels. The results are the same.
- **Hy4.1 Flash keeps other chats in RAM,** as the other models do. A new chat with instructions it has read before starts at once: 13 tokens to read instead of 2,731 in the test.

**Fixed**
- **Gemma 4 no longer stops on RX 6000 cards** when it guesses ahead. A kernel read behind the end of its weights there. Found by [drittich](https://github.com/drittich) (#276). Tested here with the kernels for these cards on an RX 7900 XTX, not on one of them.
- **A connection could break off while Pyroclast started another program.** On Windows that program inherited the connection if it came in at the same moment.
- **The body of a request is never taken for the next request,** and unclear lengths are refused, by [sonjek](https://github.com/sonjek) (#273).
- **Requests to save or restore a chat end when their client leaves,** instead of holding a connection and being done later all the same, by [sonjek](https://github.com/sonjek) (#278).

## 0.7.9 - 2027-01-02

**New**
- **An API key can be saved on the Setup page**, made there with one click, and changed or removed while a model runs. It counts for every start of this Pyroclast, and opencode gets it too. Asked for and first built by [KikDaCat](https://github.com/KikDaCat) (#213). [More](docs/USAGE.md#a-key-for-page-and-api)
- **Muse Glimmer takes more LoRA adapters:** any rank up to 256, and six kinds of matrices instead of two. The Settings page offers those in your model folders, with their strength. Asked for by [264-bit](https://github.com/264-bit) (#216). [More](docs/MODELS.md#lora-adapters)
- **Mistyped options are refused** before a model loads, with their name, by [epic0421](https://github.com/epic0421) (#260, #250).
- **Docker:** downloads stay in the data folder (#246), published images carry a list of what is in them and how they were built (#248), the settings are explained in order (#247), the health check is simpler (#264), all by [epic0421](https://github.com/epic0421); and `SLOTS` in `.env` for several agents at once.
- **Pyroclast builds with ROCm 7.1 too**, by [Floris-Jan](https://github.com/Floris-Jan) (#245).

**Faster**
- **Hy4.1 Flash reads long prompts about a third faster:** 8K tokens 1,617 -> **2,188** tok/s, 16K 1,618 -> **2,149**, 32K 1,612 -> **2,218**. It writes 62.6 -> **65.2** tok/s, and the first word of an answer comes after 390 ms instead of 479. [Numbers](docs/bench-results/v0.7.9/README.md)
- **DeepSeek V4.1 Flash writes about 8% faster**, 47.9 -> **51.7** tok/s. Its attention while writing takes 40% less time.
- **Muse Glimmer writes about 1% faster on RDNA 3** (#254, #255), and choosing the words takes less time with every model (#262), by [fritanga](https://github.com/fritanga). On RDNA 2 its steps take 1 to 2% less time by the author's measurement, by [de0rc](https://github.com/de0rc) (#269).
- **NemoChonk reads about 2% faster**, by [NickyADuck](https://github.com/NickyADuck) (#263).

**Fixed**
- **Qwen4 and Qwen3.8-Flash-Next could look at wrong places of a long chat.** Where more than 2,048 blocks of four tokens were nearly equally important, half of a group on the card could read scores before the other half had written them. It happened now and then, on RDNA 3 at least; for RDNA 2 it had been fixed before. `search-test` now repeats that case 300 times.
- **DeepSeek without its draft model no longer stops in long chats** with `--ctx` below about 650,000 (#253). Found by [mimimiflapjack-gif](https://github.com/mimimiflapjack-gif).
- **The server drops what it is not going to read**, and slow connections no longer keep others out, by [sonjek](https://github.com/sonjek) (#251, #252).
- **The page no longer takes the last line of the log for the reason** when something else ended the program (#259).
- **A launch with too few arguments stops with a message** instead of a memory fault of the card, as in 0.7.7.
- **Hy4.1 Flash refuses messages with an unknown role**, as the other models do.
- **`server_test.py` allows for Muse's long guesses**, found by [ppkrol](https://github.com/ppkrol) (#265).

## 0.7.8 - 2027-01-02

**Fixed**
- **Muse Glimmer and Gemma 4 31B answer again.** In 0.7.7 both stopped at the first word of an answer, with a memory fault of the graphics card or a card that stayed busy for ever. The kernels that draw the next word take 16 rows since 0.7.7, and these two engines still passed them 8. The other models were not affected. Found and fixed by [fritanga](https://github.com/fritanga) (#256, #249, #258).

## 0.7.7 - 2027-01-02

**New**
- **Hy4.1 Flash**, Tencent's mixture of 20,992 experts, after [noctrex](https://github.com/noctrex)'s #110: text, pictures, tools, several agents, finetunes, and a chat of 139,264 tokens on a 24 GB card. The 2-bit file writes 63 tok/s here and reads up to 1,618. It is new and not tuned as far as the others yet. [More](docs/MODELS.md#hy41-flash)
- **The Status page shows the context:** how long a chat can get, and how much of that the present one takes, also while it is answered.
- **Installing with one command**, without Rust and ROCm: [how](README.md#getting-started). Every version now has a page on GitHub with its changelog and ready-made programs for Windows and Linux (#212, #224).
- **A finished Docker image** for all supported cards, `ghcr.io/alientekorigin/pyroclast` (#143, #223), and the page in Docker, with its chats and settings in a volume, after [epic0421](https://github.com/epic0421)'s #219. [More](docs/DOCKER.md#without-building)
- **Models from a mirror**, where Hugging Face cannot be reached: **Download from** on Get models takes its address. Everybody else goes on as before (#221).
- **The server loads the model that a request names:** `serve --ui --router`, by [sonjek](https://github.com/sonjek) (#214).
- **The arguments of a tool call arrive while they are written**, by [en-b](https://github.com/en-b) (#217).
- **`logit_bias`** in the API makes single tokens more or less likely, by [fahad-hasan](https://github.com/fahad-hasan) (#236).
- **Muse Glimmer:** picture readers (#235) and draft models (#234) in Q8_0, by [ppkrol](https://github.com/ppkrol). A draft model that cannot be used no longer stops the start (#230).
- **`--keep-free MIB`** says how much graphics memory stays really free. `--reserve` only limits Pyroclast's own buffers, and its description promised more. By [ppkrol](https://github.com/ppkrol) (#241).
- **`--keep-idle SEC`:** how long nothing may happen before a chat is saved to the SSD, by [iSkaCh](https://github.com/iSkaCh) (#242).

**Faster**
- **Qwen4 35B-A3B reads prompts faster on RDNA 2**: 6 to 17% less time for 1,500 to 60,000 tokens with UD-IQ4_NL, 5 to 7% for 8,000 to 60,000 with UD-Q3_K_XL, by [de0rc](https://github.com/de0rc). Measured with an RX 6800 XT in a PCIe 3.0 x4 slot on Linux; a faster slot should gain less. The part for prompts of 16,384 tokens or more is off on Windows, where nobody has tried it yet.
- **The same on Linux with one hardware queue**, as an RX 6800 XT in a PCIe 3.0 x4 slot has: prompts take 22 to 41% less time with UD-Q3_K_XL by its author's measurement, by [de0rc](https://github.com/de0rc) (#228).
- **DeepSeek reads prompts faster**, by [leisenx111](https://github.com/leisenx111) (#226). Here it is about 2.5% with a prompt of 16K tokens: 1,987 -> 2,037 tok/s.

**Fixed**
- **Experts on the SSD: no more stop after hours** with "the drive with the model file has delivered nothing for a minute" (#227, #101). If all places in RAM of one size were taken, nobody made room. [ciskje](https://github.com/ciskje) found the cause.
- **A chat with Muse keeps the date it began with.** With the new date after midnight the whole chat was read again, and chats on the SSD were not found (#243).
- **After error 719 at a start the page starts the model once more** with less page-locked RAM, instead of leaving that to you. Why some PCs do not cope with much of it is still not known (#48).
- **Linux: RAM that the graphics card reads stays where it is**, if `ulimit -l` allows it. Before, the card stood still whenever Linux moved some of it. Found and solved by [davdittrich](https://github.com/davdittrich) (#220).
- **Files with another number of blocks are refused.** Before, only the first ones were calculated, and the answers were nonsense (#239).
- **`bench` says so if the context is too small**, by [yesisr](https://github.com/yesisr) (#233).

## 0.7.6 - 2026-12-31

**New**
- **The Status page shows what limits the speed**, as a picture of the PC: SSD, processor and RAM, graphics card, and choosing the words. The part that holds up the writing glows, a light runs around those that work right now, and dots show which way data flows and how fast. The numbers are averages over all chats with a model, beside what the hardware can do.
- **The model has its icon on the Status page**, with its file, its size and what it can do.
- **The page for other devices, with a login:** `pyroclast serve --ui` serves page and API on one address, and `--api-key` lets in only who knows the key, by [D4rkTT](https://github.com/D4rkTT) (#134).
- **Address and port for other devices** can be chosen on the Setup page or with `--lan-bind` and `--lan-port`, and the Status page shows where the model's weights are, by [CodeXTF2](https://github.com/CodeXTF2) (#169).
- **The menu folds to its icons**, by [sonjek](https://github.com/sonjek) (#207).
- **Packages for Linux distributions:** the build takes the usual variables `ROCM_PATH`, `HIP_PATH`, `HIPCXX`, `HIP_DEVICE_LIB_PATH` and `GPU_TARGETS`, and Pyroclast finds a HIP runtime among the system's own libraries, asked for by [dmach](https://github.com/dmach) (#210). Tried on Windows only so far.

**Faster**
- **Gemma 4 31B reads about 3% faster**: 1,205 -> 1,237 tok/s with a prompt of 8K tokens.
- **NemoChonk reads very long prompts about 1% faster** (96K tokens), by [NickyADuck](https://github.com/NickyADuck) (#205).
- **Muse Glimmer writes faster on RDNA 3**, by [fritanga](https://github.com/fritanga) (#211). It depends on the power limit: 1% on our card with the INT4 file, 3 to 8% on the author's RX 7900 XTX at 300 and 400 W. RDNA 2 and 4 calculate as before until somebody has tried it there.

All models were measured again with BetterBench, in tok/s, against the last version that was measured with the same file. Reading is the average of 2K to 32K prompts. [All numbers](docs/bench-results/v0.7.6/README.md)

| Model | Before | Writing | Reading |
|---|---|--:|--:|
| NemoChonk 95B | 0.6.3 | 225 -> **237** | 5,175 -> **5,694** |
| Qwen4 4-bit | 0.6.3 | 306 -> **312** | 7,287 -> **7,625** |
| Qwen4 8-bit | 0.6.3 | 211 -> **209** | 6,550 -> **6,591** |
| Qwen4 3-bit | 0.6.3 | 324 -> **315** | 7,309 -> **7,695** |
| Muse Glimmer 4-bit | 0.6.3 | 177 -> **199** | 1,650 -> **1,666** |
| Muse Glimmer INT4 | 0.6.3 | 227 -> **258** | 1,658 -> **1,682** |
| Muse Glimmer 3-bit | 0.6.3 | 241 -> **269** | 1,548 -> **1,530** |
| Gemma 4 26B-A4B | 0.7.0 | 384 -> **404** | 5,933 -> **6,434** |
| Gemma 4 31B | 0.7.0 | 159 -> **176** | 1,079 -> **1,110** |
| DeepSeek V4.1 Flash, 2-bit | 0.5.11 | 48 -> **48** | 1,549 -> **1,744** |
| Qwen3.8-Flash-Next, UD-IQ4_XS | none | **100** | **3,046** |

**Fixed**
- **Docker:** one card out of several can be chosen, Pyroclast's notes outlive the container, and errors are clearer, by [ramontriton](https://github.com/ramontriton) (#209).
- **Every page fits narrow windows.** At about 900 pixels the Models page lost the names of the models, and the chat its send button.
- **A page that was left open over an update loads itself anew.**

## 0.7.5 - 2026-12-31

**Faster**

Measured against 0.7.4 with `pyroclast bench`, in tok/s:

| Model | Prompt | Reading | | Writing |
|---|--:|--:|--:|--:|
| DeepSeek V4.1 Flash, 2-bit | 16K | 2,018 -> **2,171** | +7.6% | no clear difference |
| NemoChonk, 4-bit | 32K | 5,731 -> **6,051** | +5.6% | 208 -> 208 |
| Gemma 4 31B, 4-bit | 8K | 1,205 -> **1,247** | +3.5% | 172 -> **180**\* |
| Qwen4 35B-A3B, 4-bit | 8K | 8,440 -> **8,687** | +2.9% | 361 -> 360 |
| Qwen3.8-Flash-Next, 4-bit | 16K | 3,608 -> **3,714** | +2.9% | no clear difference |
| Gemma 4 26B, 4-bit | 8K | 7,517 -> **7,569** | +0.7% | 414 -> **427** |

NemoChonk in BetterBench, one run each: 2K 4,778 -> 4,894, 8K 5,419 -> 5,879, 16K 5,573 -> 5,914, 32K 5,581 -> 5,937 tok/s.

\* In BetterBench, with a build from shortly before this version.

- **DeepSeek reads prompts about 7% faster**, by [leisenx111](https://github.com/leisenx111) (#198): half of the threads unpack the next weights while the others multiply. Prompts of 64,000 tokens gain more, because the card now reads 32,768 tokens at a time where it has room for that.
- **NemoChonk reads about 6% faster**, with the same results to the last bit. Groups with few words of an expert left half of the threads idle, and the weights of the experts' second half waited for each other on their way into the card's fast memory.
- **Qwen4 and Qwen3.8-Flash-Next read about 3% faster.**
- **Gemma 4 writes 3 to 5% faster**, and the 31B reads 3% faster.
- **RDNA 2:** NemoChonk in i-quants read about 6% slower since 0.7.3 (#200, reported by [douggreer](https://github.com/douggreer)). The calculation runs in its old order again there. We have no such card: please tell us whether it is as fast as before.

**New**
- **DeepSeek V4.1 Flash in IQ1_S**, the smallest file so far, by [tuukka-miettinen](https://github.com/tuukka-miettinen) (#195).
- **Names of a proxy**, such as llama-swap, can be set on the Settings page and not only with `--hosts`, by [ramontriton](https://github.com/ramontriton) (#196, #194).
- **Docker:** a script writes the `.env` file, and the container has fewer rights, by [ramontriton](https://github.com/ramontriton) (#197).
- **`PYROCLAST_CARD_COPIES=off`** for PCs that crash while NemoChonk in i-quants reads a prompt, by [douggreer](https://github.com/douggreer) (#199).

**Fixed**
- **The graph of the reading speed moves while a prompt is read**, not only when it is done, by [ppkrol](https://github.com/ppkrol) (#204, #201).
- **Qwen4 files whose word table is laid out differently load**, by [cwtopel](https://github.com/cwtopel) (#203, #202).

## 0.7.4 - 2026-12-31

**Fixed**
- **Qwen4 and Qwen3.8-Flash-Next could give broken answers to long prompts**, such as one number over and over, if Pyroclast was built with certain versions of ROCm (10.2.0a20261022 and 10.4.0a20261229). Their compiler gets a maximum wrong; Pyroclast now calculates it in another way. Found and fixed by [abddba1313-art](https://github.com/abddba1313-art) (#192). `pyroclast attn-test 2600 64 1 --model qwen4-4bit` shows whether your build is affected. Speed and results are the same as before.

## 0.7.3 - 2026-12-31

**New**
- **Temperature and top-p can be set for programs that send none**, on the Settings page or with `--temp` and `--top-p` (#154). What a model uses by itself has not changed.
- **Profiles in the chat:** temperature, top-p and system prompt can be saved under a name (#172).
- **The chat shows how fast the model thinks**, while it does and afterwards (#168).
- **The parts of a model may lie on different drives** (#190): the page looks in all its folders for a missing part. Without the page, `--parts` names the other folder.

**Faster**
- **Prompts are read about 5% faster** with Qwen4, Gemma 4 26B and DeepSeek (long prompts), and 3% with NemoChonk in 2 bits, on an RX 7900 XTX. By [leisenx111](https://github.com/leisenx111) (#182).
- **NemoChonk in i-quants writes faster on processors with AVX-512**, by [mldixdev](https://github.com/mldixdev) (#191): 10 to 19%\* with the IQ3_S file on a Ryzen 7 7800X3D. With the 2-bit file it made no difference here.

**Changed**
- **Gemma 4 31B leaves its draft model in the bits of the file.** In 0.7.2 an 8-bit one became 4 bits without a word. It is as fast without that.

**Fixed**
- **DeepSeek could stop at the start with error 719** on Windows, when page-locked RAM left nothing to promise to other programs. Pyroclast now waits for the page file to grow, and unlocks a little if it does not.
- After such a failure the next start locks less RAM. The note for that was not always written.
- A folder that holds only a picture reader, with the model in a folder in it, starts the model (#178).

\* Measured by the author.

## 0.7.2 - 2026-12-31

Almost everything in this version was written by other people. Thank you! Speeds marked with \* are the author's, on the card named there.

**New**
- **The page has a new design**, by [PaulichP](https://github.com/PaulichP) (#165): the pages are on the left, and in the chat you can choose the model and how much it thinks. The first message starts the
  model by itself, and you can set a system prompt and the temperature. "Get models" begins with the search, and what other programs need is under "Setup". On Linux the page finds the card's sensors more reliably.
- **Gemma 4 31B in the QAT version by Google**, which loses less in 4 bits, and other files in Q4_0 for Gemma 4 31B and Muse Glimmer, by [eri-ku](https://github.com/eri-ku) (#179).
- **Picture readers can stay in the file** if RAM is short: `--eyes-memory auto`, `ram` or `file`, for NemoChonk, Qwen4 and Flash-Next, by [NickyADuck](https://github.com/NickyADuck) (#147). A picture that cannot be read ends that answer only, not the program.

**Faster**
- **NemoChonk reads long prompts about 5% faster** on RDNA 3 (16K tokens: 5,360 -> 5,620 tok/s), by [yzguy128](https://github.com/yzguy128) (#184) and [NickyADuck](https://github.com/NickyADuck) (#167).
- **NemoChonk in i-quants** (GSQ-RCO files), by [PaulichP](https://github.com/PaulichP) (#189): the 2-bit file takes 8% less time per step while writing and reads 4% faster. IQ3_S and IQ3_XXS gain more: up to 14%\* writing on an RX 7900 XTX.
- **Gemma 4 31B** takes 7% less time per step while writing, by [ppkrol](https://github.com/ppkrol) (#185).
- **RDNA 2:** NemoChonk in i-quants reads up to 50%\* faster on Linux (RX 6800 XT in a PCIe 3.0 x4 slot; less in a faster one) and writes faster, by [de0rc](https://github.com/de0rc) (#183, #186).
- **RDNA 4:** Muse Glimmer in mixed formats reads 11%\* faster (RX 9060 XT), by [harshavardhanab](https://github.com/harshavardhanab) (#144).
- **Flash-Next files with experts in IQ2_S** (such as UD-IQ3_XXS) take as little memory as on the drive, by [ppkrol](https://github.com/ppkrol) (#170). On a PC with 64 GB that read from the SSD before, reading went from about 1,300 to 3,100 tok/s\* (#157).
- **The same long text with another question** is not read again from the start, by [ramontriton](https://github.com/ramontriton) (#187): 0.2 instead of 13 seconds\* after 60,000 tokens with NemoChonk.
- Processors without AVX-512 calculate NemoChonk's experts a little faster, by [NickyADuck](https://github.com/NickyADuck) (#180).

**Fixed**
- **Gemma 4 26B could get stuck at a slower speed** (about 250 instead of up to 400 tok/s) after answers that were hard to guess, such as JSON in an unusual form, and stay there for many chats. The other models with experts could too, on fast cards.
- A picture reader that was loaded after the start could make Pyroclast lock less RAM at every following start (#162, by [NickyADuck](https://github.com/NickyADuck) in #147).
- NemoChonk at the effort `max` could lose a tool call that it had to make, by [ppkrol](https://github.com/ppkrol) (#175).
- With little RAM and a very long `--ctx`, Pyroclast could lock more RAM than `--ram` allows, by [ramontriton](https://github.com/ramontriton) (#188).
- RDNA 2: Muse Glimmer gives the same bits again for every number of tokens per pass, by [de0rc](https://github.com/de0rc) (#171).

## 0.7.1 - 2026-12-30

**Fixed**
- **Gemma 4 26B-A4B no longer slows down after an answer with repetition penalties.** It stopped guessing words ahead for the next 2,000 words or so and wrote about 245 instead of 390 tok/s. Now such an answer keeps to itself how often its guesses were right.
  That holds for all models that guess with a draft model of their own, except Muse Glimmer, which decides in another way. The words they write stay the same.

**Changed**
- The front page names the exact file that was measured for every model.

## 0.7.0 - 2026-12-29

**New**
- **Gemma 4 from Google**, as 26B-A4B and as 31B, with text, thoughts, tools, JSON, pictures and several agents at once. Get them on the page under "Get models". Support was written by [ppkrol](https://github.com/ppkrol) (#150, #127); faster
  passes, the agents and longer chats with the 31B came on top. [More](docs/MODELS.md#gemma-4)
- In BetterBench the 26B-A4B writes 384 tok/s and reads up to 6,510 tok/s, the 31B 159 and 1,134. [All numbers](docs/benchmarks/gemma.md)

> **Gemma support is still early.** Both models work and their answers were checked, but they are not tuned as far as the other models yet. The coming versions will make them faster, above all reading with the 31B. So far they ran on an RX 7900 XTX only: if you try another card, please tell how it goes.

**Fixed**
- **"Sees pictures"** on the page, and in opencode's model list, is now right for every model: it was missing where the picture reader has another name than expected.
- **Muse Glimmer with several agents:** a follow-up question goes on in its own chat however long the last answer was, so nothing is read again.

**Changed**
- The front page shows Pyroclast's own numbers only, for all models in one chart.

## 0.6.8 - 2026-12-29

**Changed**
- **Pyroclast is open source now, under the [MIT license](LICENSE).** Everyone may use, change and sell it, companies too. Before, only noncommercial use was allowed. Thank you to everyone who agreed to this for their code (#106).
- A few parts were written anew for this: loading weights in BF16 and F16, `--bind`, `/status` and `/metrics`. The weights are the same to the last bit, and `/status` and `/metrics` keep their names. Only the descriptions in `/metrics` are worded
  differently.

## 0.6.7 - 2026-12-29

**Changed**
- **Qwen4 and Qwen3.8-Flash-Next without thinking** now draw words with `temperature` 0.7 and `top_p` 0.8, as Qwen recommends, if your program does not set them. [What each model uses](docs/USAGE.md#how-words-are-chosen), and how to
  get Mistral's own values for NemoChonk (#154).

**Fixed**
- **No more empty answers because of long thoughts.** If a program sets `max_tokens` but says nothing about thinking, the last quarter (64 to 1,024 tokens) is now kept for the answer. Before, Muse Glimmer above all could think until
  the end. Requests with `reasoning_effort` or `reasoning_budget_tokens` stay as they were. Found by [wjjgy](https://github.com/wjjgy) (#141). [More](docs/USAGE.md#thoughts-and-max_tokens)
- **No more endless repetition of one word.** If a calculation goes wrong and the model's scores are no numbers any more, the answer now ends with an error, and the next request starts clean. In the report (#135)
  the graphics card was undervolted too far, and the message says to check that. Not for Muse Glimmer yet.
- **Experts on the SSD:** a drive that is too slow while an answer is written now ends only that answer, not the whole server. If it delivers nothing for a minute while a prompt is read, the message says why (#101).
- **Error 719 at the start:** the message now also names a second graphics unit as a possible cause, and says so if locking less RAM cannot help (#48).
- **`--kv-spill`** is refused with Qwen3.8-Flash-Next, where it was never checked, and with DeepSeek, where it never worked.
- **RX 6000 on Linux:** the protection against hanging prompts (one hardware queue) now also works if the processor has older graphics inside. Beside a newer card, Pyroclast says what to set if a prompt hangs (#32).

**Faster**
- **Muse Glimmer on RX 6000** reads 42 to 66% faster, and a writing step takes 41 to 53% less time, measured on an RX 6800 XT by [de0rc](https://github.com/de0rc) (#151). That was with `--kv int8`, of which a part that rounded more was left
  out here, so with `int8` the gain may be smaller. NemoChonk and Qwen4 read a little faster there too.
- **Muse Glimmer in 4 bits** reads short questions about 20% faster (32 tokens) and longer prompts 3 to 5% faster. By [fritanga](https://github.com/fritanga) (#140). [Numbers](docs/bench-results/v0.6.7/README.md)

**New**
- **LoRA adapters for Muse Glimmer:** `--lora FILE` adds an adapter (GGUF, rank 16) to the model, `--lora-scale` sets its strength. By [NickyADuck](https://github.com/NickyADuck) (#146). [More](docs/MODELS.md#muse-glimmer-15-30b)
- **`--progress SEC`** prints the speed in the terminal every so many seconds while the model reads and writes. Off if you do not ask for it. By [ppkrol](https://github.com/ppkrol) (#142, #124).
- **`--threads` above 16** for processors with more cores. On a Threadripper with 32 cores, NemoChonk read prompts 2 to 10% faster with all of them, measured by [tbocek](https://github.com/tbocek) (#156). By itself Pyroclast still takes
  16 at most.
- **`--model muse-ora`** is a short name for Muse Glimmer Ora 3.1 bpw. By [NickyADuck](https://github.com/NickyADuck) (#145).
- **Docker:** `docker compose ps` shows when the model is ready, pictures can be switched on with `EYES`, and the container can have a network of its own. Not yet tried in Docker by us (#143). [More](docs/DOCKER.md)
- Four more results on the page of [speeds measured by users](docs/benchmarks/community.md), by iwzoo, cwtopel and epic0421 (#152, #153, #155).

## 0.6.6 - 2026-12-29

**Faster**
- **Qwen3.8-Flash-Next with experts on the SSD** writes faster: 8 to 19% with `--ram 25`, as on a PC with 32 GB of RAM, and 3 to 4% with `--ram 50`. What gives up its place in RAM is now chosen once per step, no longer for every
  expert that is missing. The idea is from [FasterFall](https://github.com/FasterFall) (#80). [Numbers](docs/bench-results/v0.6.6/README.md)
- **Drawing a word** with `top_p` takes about a quarter less time (0.03 ms less per word). The words are the same. By [NickyADuck](https://github.com/NickyADuck) (#90).

**New**
- **NemoChonk's picture reader in 8 bits** (Q8_0): 1.7 instead of 3.1 GiB of RAM. By [D4rkTT](https://github.com/D4rkTT) (#67). [More](docs/MODELS.md)
- **`pyroclast.sh` on Linux** takes any model and any option of the engine, on any port and address, and `restart` remembers them. By [D4rkTT](https://github.com/D4rkTT) (#67). [More](docs/USAGE.md)
- **For other programs:** `timings` says how many experts an answer needed (`expert_n`) and how many of them were in graphics memory (`expert_n_vram`). By [CodeXTF2](https://github.com/CodeXTF2) (#74).

**Fixed**
- **Linux:** changing the model on the page could fail with "Another program uses port 8083", because the old one was still ending. By [sonjek](https://github.com/sonjek) (#138).
- **Crash at the first question** with a model that takes nearly all RAM: Pyroclast page-locked RAM right up to the limit of Windows, and the graphics driver gave up (error 719), for example with Qwen3.8-Flash-Next GSQ-RCO IQ3_S on a PC
  with 96 GB. Now 2 GiB stay free below that limit. If the driver still gives up at the first calculation, the next start locks less by itself.
- **"Not enough RAM"** named far too much: it now says how much more is needed if the rarest experts may stay on the SSD.

## 0.6.5 - 2026-12-29

Almost everything in this version comes from other people. Thank you! Same quality as before: nothing here uses fewer bits, leaves something out or approximates more.

**New**
- **LAN access can be switched while a model runs,** on the Status page under **For other programs**: phones and other PCs in your network can then use the model. It is off at first, and while it is off Pyroclast does not listen on the
  network at all. There is no password and no encryption, so switch it on only in a network you trust. By [1RAFAL](https://github.com/1RAFAL) (#133). [More](docs/USAGE.md#start-options)
- **Docker on Linux,** without ROCm or Rust on the PC itself. By [Fluorax](https://github.com/Fluorax) (#103, #84). [More](docs/DOCKER.md)
- **Arch Linux:** how to install Pyroclast from the AUR. By [ponleou](https://github.com/ponleou) (#121). [More](docs/LINUX-PORT.md)

**Fixed**
- **Experts on the SSD:** Qwen3.8-Flash-Next could end with "no place in RAM for an expert from the SSD" while it wrote, with files in which one layer has experts of a size of its own. Found by [FasterFall](https://github.com/FasterFall) (#80).

**Faster**
- **NemoChonk in 2 and 3 bits** (GSQ-RCO) writes 7 to 27% faster where the processor calculates a part of the experts, measured with the 3-bit file and a Ryzen 7 5800X3D by [ppkrol](https://github.com/ppkrol) (#137).
  [Numbers](docs/bench-results/2026-12-29-nemochonk-iq-faster/README.md)
- **Muse Glimmer** reads short messages faster: 20 to 30 tokens about 60%, 45 tokens 20%. Longer prompts are read as fast as before. From the work of [NickyADuck](https://github.com/NickyADuck) (#90).
- **RX 6000:** Muse Glimmer files in mixed formats are read about 80% faster, measured on an RX 6800 XT by [douggreer](https://github.com/douggreer) (#119).
- **RX 9000:** prompts of Qwen4 and Muse Glimmer are read about 3% faster, measured on an RX 9060 XT by [sonjek](https://github.com/sonjek) (#131).
- **Experts on the SSD:** `--chunk` takes up to 32768 now. With 32 GB of RAM and an RX 7900 XT, NemoChonk read a prompt of 134,000 tokens 51% faster that way. It stays at 8192 if you do not ask for more.
  By [calebrio02](https://github.com/calebrio02) (#112).
- **NemoChonk** writes about 1% faster. By [NickyADuck](https://github.com/NickyADuck) (#132).
- **NemoChonk on processors without AVX-512:** experts that several words of a prompt share are calculated 5 to 8% faster, measured on a Ryzen 7 5700X by [tuukka-miettinen](https://github.com/tuukka-miettinen) (#98).

**Better**
- **Progress of a prompt for other programs** (`prompt_progress`) counts only what has really been read, and only the time spent reading. The page still moves smoothly in between. By [kraptor](https://github.com/kraptor) (#123).
- `tools/bench.py --pause-seconds` lets a hot graphics card rest between requests. By [tuukka-miettinen](https://github.com/tuukka-miettinen) (#92).

**Corrected**
- The notes for 0.6.4 say that Qwen4 writes 1 to 3% faster. That was measured in direct comparisons with prescribed texts. BetterBench showed no clear difference to 0.6.3.

[What was measured and checked](docs/bench-results/v0.6.5/README.md)

## 0.6.4 - 2026-12-29

Same quality: nothing here uses fewer bits, leaves something out or approximates more than before.

**Fixed**
- **Qwen4 in 3 and 4 bits wrote 10 to 29% slower with 0.6.3 than with 0.6.25** on processors without AVX-512, if some of its experts lie in RAM. The new way of building the program made those experts up to five times as slow
  to calculate. They are as fast as before again. Found and fixed by [ppkrol](https://github.com/ppkrol) (#128, #130), confirmed by [petzlux](https://github.com/petzlux) and [de0rc](https://github.com/de0rc). Sorry!
- **Qwen3.8-Flash-Next** ended at the start with "no place in RAM for an expert" on PCs with little free RAM, for example with 64 GB.
- **Experts on the SSD:** with a file whose largest experts are in only a few layers, some could be missing without a message, and the answers got worse. No file is known that this happened with.
  By [ppkrol](https://github.com/ppkrol) (#129).
- **NemoChonk** in mixed formats could crash on processors with AVX-512, depending on where its experts happened to lie in RAM. By [shanetab](https://github.com/shanetab) (#126).

**Faster with experts on the SSD**
- An expert that comes from the SSD is put in order 5 to 13 times as fast. On an imitated PC with 64 GB of RAM, Qwen3.8-Flash-Next writes 24% faster and reads 2,000 tokens 69% faster; NemoChonk in 2 bits writes about 30% faster
  with 16 GB of RAM and a 16 GB card. Files whose experts are only copied, such as NemoChonk MXFP4, gain nothing.
- **DeepSeek V4.1 Flash** reads its experts in smaller pieces, more of them at a time, and writes 4% faster.
- **Pyroclast learns which experts your chats use** and has those in memory first at the next start. With Qwen3.8-Flash-Next and little RAM, the first answer after a start came 1 to 15% faster in eight comparisons. The Status page shows what it has learnt as a fire that grows. It notes counts and no words,
  in the folder `expert-use` beside the program; `--learn off` or **Learn from your chats** in the settings switches it off. With all experts in memory there is nothing to learn, and nothing changes. [More](docs/USAGE.md#experts-that-your-chats-use)

**The page**
- **Qwen3.8-Flash-Next and DeepSeek V4.1 Flash have settings** now: longest chat, graphics memory for other programs, RAM, learning, pictures, draft model and processor threads.

**Faster with all experts in memory**
- The processor hears of its experts while the graphics card still chooses them. Qwen4 writes 1 to 3% faster. Qwen3.8-Flash-Next, whose guesses the processor now helps with as well, writes 5% faster.

## 0.6.3 - 2026-12-28

Same quality: nothing here uses fewer bits, leaves something out or approximates more than before.

**Faster**
- **Qwen4** reads 4 to 11% and writes 4 to 8% faster. It now guesses up to five words in a row instead of three, and so does Qwen3.8-Flash-Next.
- **NemoChonk** writes 2% faster, and more on cards with 12 to 20 GB. It reads 1 to 4% faster.
- **Muse Glimmer** writes 2 to 7% faster, by [fritanga](https://github.com/fritanga) (#116), and reads up to 4% faster. Two of the ideas for reading, to fetch the next numbers early and to show
  the draft model a prompt all at once, and a part of the code are [fritanga](https://github.com/fritanga)'s too (#107).

**Much shorter builds**
- `cargo build --release` finds the graphics card in your PC and builds for that one only, no longer for all 13 chips. Nothing has to be set. After changing the card, or for a program that others are to run, `PYROCLAST_CHIPS=all`
  builds for every card; a program without code for your card says so and names the setting.
- The program itself is compiled in parts side by side. On a Ryzen 9 9950X3D a first build now takes under two minutes; the engine measured as fast as before with NemoChonk, Flash-Next and DeepSeek, which calculate on the processor too.
- `PYROCLAST_KERNELS=muse` builds the GPU code of one model only. By [PzaThief](https://github.com/PzaThief) (#111).

**Fixed**
- **Experts on the SSD:** while a long prompt was read, Pyroclast could wait for an expert that nobody had asked the drive for, and ended after a minute. It asks again now.
  By [ciskje](https://github.com/ciskje) (#118, #101).
- **Muse Glimmer:** calls of tools under a longer name, such as `functions.exec` for `exec`, reach the tool. By [petzlux](https://github.com/petzlux) (#113).

## 0.6.25 - 2026-12-28

**New**
- **Long chats can outlast a restart:** with **Chats kept on the SSD** in the settings (`--keep-chats`) they are saved while nothing else is to do and come back by themselves. Off at first.
  Programs can also save and restore a chat by request, as with llama.cpp and Strata (`--slot-save-path`). [More](docs/USAGE.md#chats-that-outlast-a-restart). (#89)
- **Several agents:** choose who comes first **while a long prompt is read** (`--turns`): the prompt, as before, equal shares, or the answers. [Numbers](docs/USAGE.md#several-agents-at-once). (#99)
- Streamed answers send a sign of life after 15 seconds of silence, so that a proxy does not cut them off. By [tuukka-miettinen](https://github.com/tuukka-miettinen) (#95).

**Better**
- **NemoChonk** splits the work of reading a prompt between processor and graphics card by the times it measured, which helps with slower processors. By [NickyADuck](https://github.com/NickyADuck) (#109).
- **Muse Glimmer:** its draft model runs faster. By [fritanga](https://github.com/fritanga) (#108).
- Long numbers in logs, and large files in tool results, are prepared faster. By [tuukka-miettinen](https://github.com/tuukka-miettinen) (#96, #97).

**Fixed**
- **Experts or the word table on the SSD:** a drive that refuses reads for a moment no longer ends Pyroclast. It tries again, for up to a minute while a prompt is read. In the middle of writing an answer it still has only about a second. (#101)
- **Error 719 at the start, or a PC that restarts then:** the next start locks less RAM, by itself. (#48)
- A path to a model file that does not exist is reported, instead of another file from that folder being opened. By [tuukka-miettinen](https://github.com/tuukka-miettinen) (#94).
- `chats-test` no longer asks for impossible positions. By [tuukka-miettinen](https://github.com/tuukka-miettinen) (#93).

## 0.6.24 - 2026-12-27

**New**
- **Several agents at once with Muse Glimmer,** with `--slots` or **Agents at once** in the settings: eight agents get [about 2.4 times as much in total](docs/bench-results/2026-12-27-muse-several-chats/README.md) as one, and each gets
  the text it would get alone. It works with chat memory in fewer bits (`--kv`) too, but not with `--kv-spill`.

## 0.6.23 - 2026-12-27

**New**
- **The chat can use the internet,** if you switch on **Web** below the message: the model opens pages, follows links and searches by itself, without an account or a key, and you see each step. Off at first. [More](docs/USAGE.md#looking-things-up-on-the-internet).
- **How far a long prompt is:** the Status page and the chat show a bar with the share that is read, the tokens and the time left.
- **Prompt progress for other programs:** streamed chat requests with `"return_progress": true` hear how far their prompt is, the way llama.cpp does it, for
  example for the bar of [pi-prefill](https://github.com/eliaskg/pi-prefill). [More](docs/USAGE.md#api). By [kraptor](https://github.com/kraptor) (#91).
- **Models can be deleted** on the Models page. It first shows which files that means and how much room they take.
- **Filters** on Get models: bits per number, whether it fits your PC, all families at once, and the order (downloads, likes, last change, newest).
- **DeepSeek V4.1 Flash:** finetunes and [files in all common formats](docs/MODELS.md#deepseek-finetunes-and-other-files), such as those from Unsloth from UD-IQ1_S to UD-Q8_K_XL.
- **NemoChonk:** [files with IQ1, IQ2 or IQ3_XXS](docs/MODELS.md#nemochonk-finetunes-and-other-files) beside other formats, so finetunes in 1 to 3 bits run too.
- [Eleven more files and finetunes were run](docs/bench-results/2026-12-27-other-files/README.md), at least one of every model, among them Agent-Venus-125BA6B: speeds, and which of them are too small to be good.
- **Chat:** copy an answer or its code, have the last answer written again, change an earlier message, search earlier chats, and start a model right there.

**Better**
- The chat has a new design. It fills the window: the list of chats and the box for your message stay in place while the messages scroll.
- Answers show lists inside lists, code inside lists, quotes, italics and plain links as such, and code in colours.

**Fixed**
- Pictures: a finetune whose folder does not say which model it is could be given the picture reader of another model, and then had none.

## 0.6.22 - 2026-12-27

**New**
- [Finetunes of Qwen3.8-Flash-Next](docs/MODELS.md#qwen38-flash-next-finetunes-and-other-files), and other files of it than UD-Q4_K_XL, in the common formats from IQ1_S to Q8_0. By their headers, all files of
  Agent-Venus-125BA6B from bartowski can run but the 16-bit one; none was run yet.
- Qwen4 finetunes may also have experts in Q4_1, Q5_1, IQ4_NL, IQ3_XXS, IQ2 and IQ1.

**Better**
- Get models: one search for all five models, in place of a list of tested ones. It also finds finetunes that have a name of their own.
- Get models says when a file of Qwen3.8-Flash-Next is larger than what fits into your RAM, so that a part of it stays on the SSD.

**Fixed**
- Qwen4 files that write the sizes of a matrix with two more ones at the end (`[128, 160003584, 1, 1]`) were refused. That was the case for all files of Agent-Venus-35BA3B from bartowski.

## 0.6.21 - 2026-12-26

**New**
- [Connect opencode](docs/USAGE.md#opencode): a switch on the page, under Setup, that puts your models into opencode's list with the right chat length and keeps it up to date. It changes only its own section of opencode's
  settings and saves a copy first. It is off until you switch it on.

**Better**
- "Check again" under Setup shows that it is checking, and then the result with the time.

## 0.6.2 - 2026-12-26

**Fixed**
- [Short questions in very long NemoChonk chats](https://github.com/AlienTekOrigin/Pyroclast/issues/86): from about 163,000 tokens on, the search for the most relevant earlier positions wrote past the end of its
  memory if the new part of the chat was short. Wrong answers or a crash of the graphics driver were possible. Versions 0.5.12 to 0.6.1 have this fault on RDNA 3 and 4, so please update if your chats get that long. The speed is the same.

**New**
- [NemoChonk in 2 and 3 bits](docs/MODELS.md#nemochonk-in-2-and-3-bits-gsq-rco): ISTA-DASLab's GSQ-RCO files load, in which every matrix has another format of 1.75 to 4.5 bits. Two files were run, each on one PC with an RX 7900 XTX:
  IQ3_S takes about 8 GiB less RAM than a 4-bit file, writes as fast and reads 4 to 6% slower. IQ2_XXS takes 19 GiB less, writes 9% faster and reads 8% slower, but fewer bits mean a less exact model.
  By [ppkrol](https://github.com/AlienTekOrigin/Pyroclast/pull/82). [Measurements](docs/bench-results/2026-12-26-nemochonk-iquants/README.md).
- NemoChonk finds a draft head (`mtp-*.gguf`) in the model's own folder too, if there is no `NemoChonk-MTP` folder.
- Muse Glimmer can keep old parts of a long chat in RAM, with [`--kv-spill`](docs/MODELS.md#streamed-kv-for-contexts-larger-than-vram) as NemoChonk and Qwen4 do. It is off unless you set it.
  By [noctrex](https://github.com/AlienTekOrigin/Pyroclast/pull/40). [Measurements](docs/bench-results/2026-12-23-muse-kv-spill/README.md).
- NemoChonk and Muse Glimmer can keep a chat in fewer bits, as Qwen4 could already: [`--kv int8`, `k6v4` or `q4_0`](docs/MODELS.md#a-chat-in-fewer-bits), or "Chat memory" on the settings page.
  In the same memory fit 1.6, 2.1 or 2.4 times as long chats with NemoChonk and 1.9, 2.9 or 3.6 times with Muse. It is not exact, answers can differ, so it is off unless you set it.
  Measurements: [NemoChonk](docs/bench-results/2026-12-26-nemochonk-kv-bits/README.md), [Muse](docs/bench-results/2026-12-26-muse-kv-bits/README.md).

**Faster**
- NemoChonk writes about 2% faster in ordinary chats, 168.0 instead of 164.3 tokens per second, with the same exactness. Not in files with other formats than the listed one.
  By [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/73). [Measurements](docs/bench-results/v0.6.2/README.md).

## 0.6.1 - 2026-12-26

<img src="docs/img/page.png" width="600" alt="The new page in the browser with 4-bit Qwen4 at work">

**New: a page in the browser**
- [The page](docs/USAGE.md#page-in-the-browser) takes the place of the terminal window. A double-click on `open-pyroclast.bat` or `pyroclast.exe` opens it, and so does a start with `pyroclast.ps1` or `pyroclast.sh`.
  It shows the speed with graphs of the last minute, every agent, what limits the speed, the PC and the graphics memory. It starts and stops models and changes their settings. Not tried on Linux yet.
- **Setup:** without a model it opens with three steps: check the PC, get a model that suits it, start it.
- **Get models:** the ten tested models, whether each fits the PC, and a search for finetunes on Hugging Face. Whether one of those can run is checked before the download, by its first megabytes.
  Downloads can be paused, go on after a crash, and are compared with their checksum.
- **Chat:** a simple chat that keeps earlier chats and takes pictures and text files.

**New: several agents at once** ([#69](https://github.com/AlienTekOrigin/Pyroclast/issues/69))
- With `--slots 4`, or "Agents at once" in the settings, Pyroclast [writes up to four answers at the same time](docs/USAGE.md#several-agents-at-once), at most 16. On an RX 7900 XTX six agents get 422 tokens per
  second in total from 4-bit Qwen4 (one alone: 198) and 281 from NemoChonk (145); four get 82 from Qwen3.8-Flash-Next (64). [Measurements](docs/bench-results/2026-12-26-several-chats/README.md).
- Each agent alone is slower than it would be by itself. If the graphics memory gets short, chats take turns. DeepSeek also takes turns instead of sharing passes, and Muse stays at one.
  Without the option everything runs as before.

**New: finetunes**
- Any finetune of [NemoChonk Nano 95B](docs/MODELS.md#nemochonk-finetunes-and-other-files), [Qwen4 35B-A3B](docs/MODELS.md#qwen4-finetunes-and-other-files) and [Muse Glimmer 1.5 30B](docs/MODELS.md#muse-finetunes-and-other-files) in the
  common formats, not only the listed files: `--model` takes the file. For Qwen4 the experts may have any of eleven formats from 2 to 8 bits, another mix in every layer. By their headers 101 of 104 files on
  Hugging Face fit, about 19 did before. For NemoChonk 39 of 75 files fit; most others have experts of 1 to 3 bits in formats that are still missing.
- One finetune each of Qwen4 and Muse Glimmer was run; the Qwen4 one is as fast as the 4-bit file of the original. The files that worked before use the same GPU code as before.
  Measurements: [Qwen4](docs/bench-results/2026-12-26-qwen4-any-format/README.md), [NemoChonk](docs/bench-results/2026-12-26-nemochonk-any-format/README.md).
- NemoChonk uses the draft head inside a model file if there is no other. Finetunes without a picture reader use that of another model of their family.

**Easier to run**
- ROCm is not needed to run Pyroclast on Windows, only to build it: the current graphics driver brings the library. On an RX 7900 XTX with AMD Software 26.12.1 4-bit Qwen4 writes the same text at the same speed.
- When building, [ROCm is found](https://github.com/AlienTekOrigin/Pyroclast/issues/71) by `HIP_PATH` or `ROCM_PATH`, if it is in none of the usual folders.
- Muse Glimmer takes a thinking budget, as llama.cpp's chat page sends for Low, Medium and High, and chooses the effort by it. By [ppkrol](https://github.com/AlienTekOrigin/Pyroclast/pull/78).
- New setting "Draft model" (`--draft off`): more room on small cards, but much slower writing.
- After error 719 at the start on a PC with graphics inside the processor, the message [says how to hide them](https://github.com/AlienTekOrigin/Pyroclast/issues/48).

**Fixed**
- [Pictures with Muse Glimmer on a full card](https://github.com/AlienTekOrigin/Pyroclast/issues/79): Windows moved the memory they were read in to system RAM, and a picture of 832 x 1472 pixels took 19 to 24 seconds instead of 2 to 3.
  It is now read where the first weights of the model lie, which come back from RAM afterwards. That works at every context length, and no picture is refused for lack of graphics memory any more. Found and measured by ppkrol.
- Muse Glimmer writes faster if the card is too full: after a prompt of 40,000 tokens the Unbound file writes 125 tokens per second instead of 85, because the chat's memory is in several pieces and Windows
  moves less of it. [Measurements of both](docs/bench-results/2026-12-26-muse-full-card/README.md).
- Load, clock and power are those of the graphics card also in PCs with graphics inside the processor. Found by [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/74).
- Word tables with "ngram" in their name are found, not only those with "engram". Several Qwen4 projects with GSQ-RCO files name them that way.

**Gone**
- The terminal window (`tools/monitor.py`) and with it the need for Python. `PYROCLAST_MONITOR=0` is now `PYROCLAST_PAGE=0`. Without arguments `pyroclast` opens the page; `pyroclast help` lists the commands.

With one chat the speed is that of 0.5.12: [ten models compared](docs/bench-results/2026-12-26-page-and-downloads/README.md). [More cards were tested](docs/HARDWARE.md#graphics-cards) by their owners: RX 9070 XT, RX 9060 XT, RX 7800 XT and RX 6800 XT.

## 0.5.12 - 2026-12-25

**Faster**
- NemoChonk reads very long chats faster: 23% between 284,000 and 452,000 tokens and 28% between 452,000 and 574,000 (RX 7900 XTX). For every new token it looks
  for the 2,048 most relevant earlier positions, and that search took longer the longer the chat was. From 131,072 tokens on, a sample now gives a limit that the best 2,048 are
  proven to reach, and everything below it is dropped at once. The choice is the same, to the last bit. RDNA 3 and 4; not measured on a real RDNA 4 card.
  [Measurements](docs/bench-results/2026-12-25-nemochonk-deep-search/README.md).
- NemoChonk writes 5% faster in BetterBench, 205 tokens per second, and more right after the start: the busiest experts are on the card before the first word (about 8% in the first round of chats on a 24 GB card, 4% with 16 GB, simulated). On cards with more than
  18 GB its draft head also chooses among four times as many words, which makes it 2 to 3% faster after that. The model still checks every guess, so the text is as exact as before.
  By [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/68). [Measurements](docs/bench-results/2026-12-25-nemochonk-first-words/README.md).

**New**
- DeepSeek V4.1 Flash: the attention for prompts on matrix units, which made RDNA 3 faster in 0.5.11, now also exists for RDNA 4 (RX 9000). Its results are checked, its speed is not measured yet, so it is
  off unless `PYROCLAST_MATRIX_ATTN=1` is set. [How to try it](docs/HARDWARE.md#deepseek-on-an-rx-9000-card-testers-wanted).

The other models run the same code as before on RDNA 3. [Measurements](docs/bench-results/v0.5.12/README.md).

## 0.5.11 - 2026-12-25

**New**
- [Muse Glimmer 1.5 30B in 3 bits](docs/MODELS.md#the-3-bit-file) (GSQ-RCO IQ3_XXS), for [cards with 16 GB](https://github.com/AlienTekOrigin/Pyroclast/issues/41): there it has room for a chat of about 127,000 tokens, on a
  24 GB card for 762,000. It writes 240 tokens per second in BetterBench, the INT4 file 198.

**Faster**
- Muse Glimmer in long chats: after a prompt of 59,000 tokens the INT4 file writes 121 and 148 tokens per second instead of 98 and 118 (an English and a Python text). The tokens of a pass now share
  the keys and values they look at, instead of each fetching them for itself.
- Muse Glimmer reads 7 to 13% faster than in 0.5.4, the last version it was measured with: the INT4 file up to 1,651 tokens per second.
- DeepSeek V4.1 Flash reads long prompts 8 to 16% faster: 2,176 instead of 1,878 tokens per second at 32,000 tokens. Its attention now uses the matrix units of RDNA 3 cards. It writes as fast as before.

The other models run the same code as before. [Measurements and checks](docs/bench-results/v0.5.11/README.md).

## 0.5.10 - 2026-12-25

**New**
- The Responses API: `POST /v1/responses`, streamed or not, with thoughts, tool calls and JSON answers, for apps that no longer use chat completions. Also `/v1/models/{id}`, `/v1/context` and more about
  the model in `/v1/models`. By [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/58).
- `reasoning_budget_tokens` ends the model's thoughts after so many tokens, so that room is left for the answer. Not for Muse Glimmer. After an idea by
  [KikDaCat](https://github.com/AlienTekOrigin/Pyroclast/pull/47).
- The start says why a chat or `--chunk` is shorter than asked for, and for Muse Glimmer [where the graphics memory went](https://github.com/AlienTekOrigin/Pyroclast/issues/51).
- Builds use `ccache` if it is installed. By [noctrex](https://github.com/AlienTekOrigin/Pyroclast/pull/46).

**Fixed**
- Qwen3.8-Flash-Next starts with draft heads in Q4_0. By [noctrex](https://github.com/AlienTekOrigin/Pyroclast/pull/55).
- RDNA 2 on Linux: prompts [could hang](https://github.com/AlienTekOrigin/Pyroclast/issues/32). Pyroclast now uses a single hardware queue there, with which ten of ten runs of the person who reported it finished.
- If the driver gives up at the start after much RAM was page-locked, the message [says what helps](https://github.com/AlienTekOrigin/Pyroclast/issues/48).

[Reports from owners](docs/HARDWARE.md#graphics-cards) of an RX 7800 XT and an RX 9060 XT, the first RDNA 4 card to run a model. The code for the graphics card is the same as in 0.5.9, and so are the speeds. [Checks](docs/bench-results/v0.5.10/README.md).

## 0.5.9 - 2026-12-24

**Faster**
- DeepSeek V4.1 Flash writes 5% faster: 47.5 instead of 45.2 tokens per second in BetterBench, and at least as fast in all eight tasks. The graphics card guesses better which experts the next layer
  will choose, the processor's threads work on all experts of a layer in turns, and processors with AVX-512 VBMI and VNNI (Zen 4 and later) calculate its 2-bit experts with fewer instructions, as
  exactly as before.

The other models write the same texts as before, or run the same code. [Measurements](docs/bench-results/v0.5.9/README.md).

## 0.5.8 - 2026-12-24

**Faster**
- Qwen3.8-Flash-Next writes 12% faster: 90 instead of 80 tokens per second in BetterBench, and faster in all eight tasks. Most of its experts lie in RAM, and the RAM had nothing to do for about half of
  every step, because it waited until a layer had chosen its experts. Now the graphics card guesses early which ones the next layer will choose, and they come into the processor's caches meanwhile.
  A wrong guess costs a little time and never changes the text.
- Its first answers are faster too: the experts that are busy in most chats are on the graphics card from the start.
- It reads prompts of 2,000 tokens 8% faster, and longer ones 2%.

The older models write the same texts as before. [Measurements](docs/bench-results/v0.5.8/README.md).

## 0.5.7 - 2026-12-24

**New**
- Two new models, each with pictures, tools, JSON answers and thinking: **Qwen3.8-Flash-Next** in 4 bits (`--model flash-next`) and **DeepSeek V4.1 Flash 1214** in 2 bits (`--model deepseek`).
  In BetterBench, Flash-Next writes 80 tokens per second and reads up to 3,191, DeepSeek 45 and 1,861. Both need 96 GB of RAM as far as anyone has tried, and DeepSeek 241 GiB on a fast SSD.
  [Downloads](docs/MODELS.md#qwen38-flash-next) · [measurements](docs/bench-results/v0.5.7/README.md).
- Longer chats: a chat can now grow to what the model was made for, if the card has room. Until now 524,288 tokens were the most without `--ctx`. On a 24 GB card NemoChonk now offers 1,048,576 tokens
  and 4-bit Qwen4 671,744. `--ctx` sets any other length, and where RAM is short it now comes first, with more experts on the SSD instead.

**Fixed**
- JSON answers (`response_format`) could come out empty with models that begin their thoughts on a new line, such as Qwen3.8-Flash-Next.
- A picture reader that belongs to a model of another size is refused at the start.

The older models write the same texts as before. Version 0.5.6 was skipped, because each new model counts as one version.

## 0.5.5 - 2026-12-23

**Faster**
- NemoChonk and Qwen4 write 2 to 6% faster than with 0.5.4. In BetterBench, 4-bit Qwen4 goes from 284 to 298 tokens per second, 8-bit from 192 to 203, 3-bit from 292 to 305,
  Unbound from 286 to 292 and NemoChonk from 189 to 196. While it waited for the graphics card, the processor used to take short naps, and so saw the words of a step about 0.3 ms late;
  a step takes about 9 ms. Now it stays awake, for about 2% more processor time. [Measurements](docs/bench-results/v0.5.5/README.md).

The texts are the same as before. Reading and the six [coding tasks](docs/bench-results/2026-12-23-copies/README.md#with-version-055) are about as fast as with 0.5.4 (NemoChonk's coding tasks 1% slower, within what one
run can tell). Nothing changes for Muse Glimmer, which already waited this way.

## 0.5.4 - 2026-12-23

**Faster**
- Coding answers that repeat code: on six typical requests of a coding tool, 4-bit Qwen4 writes 20% faster (312 to 376 tokens per second), 8-bit Qwen4 16%, Muse Glimmer INT4 14% and
  NemoChonk 8%. Whole files gain most, up to 39%. Coding tools show files with line numbers, which the model leaves out when it writes the code back; Pyroclast now guesses from the files
  without the numbers. [Measurements](docs/bench-results/2026-12-23-copies/README.md).
- Qwen4 checks up to six tokens per pass instead of four, on cards with 22 GB or more. This takes about 130 MB of graphics memory. Smaller cards keep four, and their memory.

Ordinary chats and reading are as fast as before, and the first token comes as soon as before. Guesses still never change an answer.

## 0.5.3 - 2026-12-23

**New**
- Models that do not fit into graphics memory and RAM together: the experts that are needed least stay in the model file on the SSD and are read when one is needed. NemoChonk now starts
  on PCs with 32 GB of RAM, and so does 8-bit Qwen4 with cards under 24 GB. The answers are as good as before, and nothing is ever written to the drive. Asked for by FasterFall (#42).
  On a PC limited to a 24 GB card and 32 GB of RAM, NemoChonk writes 110 to 150 tokens per second; prompts are read much slower than with enough RAM. Not yet tried on a real PC of that size.
  [Measurements](docs/bench-results/2026-12-23-experts-on-ssd/README.md).
- `--ssd on` does the same for longer chats: 8-bit Qwen4 with a 24 GB card and 32 GB of RAM gets 65,536 tokens instead of 36,864. `--ssd off` never uses the SSD.
  Also on the settings page of the live display ("Rarest experts"). For NemoChonk and Qwen4; Muse Glimmer has no experts.

Nothing changes on PCs where the model fits: the same texts at the same speed, and the graphics card runs the same instructions as in 0.5.2.

## 0.5.2 - 2026-12-23

**New**
- New model: Qwen4 35B-A3B Unbound (version 2.0, the "Paired" Q4_K_M file), with its draft head and pictures, started with `--model qwen4-unbound`. It is as fast as 4-bit Qwen4: it
  writes 287 and reads up to 7,205 tokens per second. Its experts have 4, 6 or 8 bits, another mix in every layer, and nothing is rounded.
  [How to get it](docs/MODELS.md#qwen4-35b-a3b-unbound) · [measurements](docs/bench-results/2026-12-23-qwen4-unbound/README.md).
- A model without a word table for its layers finds one by itself: a file with "engram" in its name, in the model's folder, the one above, or a folder `engram` in either.
- First report from a real RDNA 4 card: on an RX 9070 XT, `probe` shows what was expected. No model has run there yet. By SeanCreations15 (#38).

The other models write the same texts and are as fast as before. All of them were [measured again](docs/benchmarks/versions.md).

## 0.5.1 - 2026-12-23

**New**
- The live display and its settings page also run on Linux. `./pyroclast.sh start qwen4-4bit` starts a model in the background and opens the window; `stop`, `status` and `restart` do what they
  say. Tried on Ubuntu 22.04 and 24.04 in seven terminal programs, but not yet with a real graphics card: if a number looks wrong, please open an issue.

Only scripts have changed: the engine is the same as in 0.5.0.

## 0.5.0 - 2026-12-23

**New**
- Old parts of a long chat can move from the graphics card to RAM, with the same answers: `--kv-spill GIB`. It is meant for small cards. With a card limited to 12 GB, 4-bit Qwen4 has
  room for 311,296 tokens instead of 192,512, and with 128K tokens in the chat it writes 22% faster. Reading is as fast as before. It is off by default: with 24 GB, Qwen4 writes
  about 10% slower with it, and short chats gain nothing. For NemoChonk and Qwen4, not for Muse Glimmer. By [noctrex](https://github.com/noctrex) (#25, asked for in #23).
  [Options](docs/USAGE.md#start-options) · [measurements](docs/bench-results/2026-12-23-kv-spill/README.md).
- The live display has a settings page (key S): 16 start options with a sentence on each, kept for every model in `settings.json`. Enter restarts the model with them; if it does not start,
  the settings before come back. [More](docs/USAGE.md#settings).
- `--model muse-int4` starts the INT4 files of Muse Glimmer from `models\Muse-Glimmer-1.5-30B-INT4`, also in `pyroclast.ps1`.

**Fixed**
- `pyroclast.ps1` can stop Pyroclast on PCs that do not have the scripts of the author's other engines.

Nothing changes without the new options: the graphics card runs the same instructions as in 0.4.2. The benchmarks were therefore not repeated.

## 0.4.2 - 2026-12-22

By [noctrex](https://github.com/noctrex) (#36, asked for in #35).

**New**
- The official INT4 (Q4_K) files of Muse Glimmer 1.5 30B load, with their draft model and picture reader. Compared with the Unbound file they read about 5% faster
  and write 23% faster on average (one of three texts was slower), and a 24 GB card has room for chats of 378,880 tokens instead of 121,856.
  With a card limited to 20 GB there is room for about 56,000. [How to get them](docs/MODELS.md#the-int4-files) · [measurements](docs/bench-results/2026-12-22-muse-int4/README.md).
- The server test (`tools/server_test.py`) knows Muse Glimmer.

Muse Glimmer Unbound writes the same texts at the same speed as with 0.4.1, and the kernels for NemoChonk and Qwen4 are the same. The benchmarks were therefore not repeated.

## 0.4.1 - 2026-12-22

Both by [D4rkTT](https://github.com/D4rkTT) (#33).

**Faster**
- Linux: a word table that stays on the SSD is read faster. 128 threads take the rows of a request in long strides instead of side by side, a row across
  two pages is two reads, and the drive is kept from resting (a row a second, one every 0.5 ms while an answer is written, 65,536 rows while the model
  loads). On one Linux PC with an RX 7900 XTX, a Ryzen 9 7950X3D, 32 GB of RAM and a Crucial T500 the drive gives 610,000 to 640,000 rows per second where
  it gave 140,000 to 310,000; measured before 0.3.0, the first prompt of 4,096 tokens after the start took 0.71 to 0.73 s instead of 0.94 to 1.06, one of
  40,000 tokens 6.4 to 6.8 s instead of 6.7 to 7.4. Writing is as fast as before, and nothing changes on Windows. `rows::tests::drive` measures a drive.
  [Measurements](docs/bench-results/2026-12-22-iquants-on-main/README.md#the-table-on-the-ssd).

**New**
- Qwen4 files with experts in i-quants (GSQ-RCO) load: the experts in IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another in every block, the large
  projections in Q4_K, Q5_K, Q6_K or IQ4_XS, the words in 16 bits, the draft head inside. Every expert takes 3.625 bits per weight in memory, and nothing is
  rounded but the experts of the draft head. Their word table for the layers (10.7 GiB in 4 bits, or 38.1 GiB in 16) stays on the SSD like any other.
  On the same Linux PC, 40,000 tokens are read at 6,400 to 6,500 per second, and 133 are written per second without guesses, 190 to
  290 with them. The kernels of the other files are the same; `iq-test` checks the new ones.
  On Windows one file was tried (IQ3_XXS): it works, but on an RX 7900 XTX it is not faster than `UD-Q3_K_XL` and less close to the 8-bit file
  ([comparison](docs/bench-results/2026-12-22-iquants-windows/README.md)).
  [More](docs/MODELS.md#qwen4-files-with-experts-in-i-quants-gsq-rco) · [measurements](docs/bench-results/2026-12-22-iquants-on-main/README.md).

The other files give the same texts at the same speed as with 0.4.0. Their benchmarks were therefore not repeated.

## 0.4.0 - 2026-12-22

**New**
- Qwen4 in 3 bits (`UD-Q3_K_XL`, 28.8 GiB), with `--model qwen4-3bit`. It is meant for smaller cards: with 12 and 16 GB it writes 31 and 14% faster than the 4-bit file and
  has room for two to three times longer chats, tried by limiting a bigger PC. With 24 GB it is hardly faster. It is a little less exact than the 4-bit file.
  Against Avalon with the same file, it writes 1.74 times as fast and reads 1.10 to 1.93 times as fast.
  [Speed and quality](docs/bench-results/2026-12-22-qwen4-3bit/README.md).

Nothing changes for the other files: the graphics card runs the same instructions for them as in 0.3.0. Their benchmarks were therefore not repeated.

## 0.3.0 - 2026-12-22

**Faster**
- Qwen4 no longer slows down with long prompts on RDNA 3 and 4: the 8-bit file reads 130,000 tokens at 6,967 instead of 5,954 tokens per second (+17%), as fast as
  32,768 tokens. Those are read 5% faster than before, 6% with the 4-bit file. [Why it slowed down](docs/bench-results/2026-12-22-long-prompts/README.md).
- NemoChonk reads long prompts 12% faster: 32,768 tokens at 5,253 instead of 4,697 tokens per second, 130,000 tokens at 4,940 instead of 4,412.
- Pictures are read faster: one of 1400 x 1000 pixels takes NemoChonk 2.0 instead of 4.0 seconds, Qwen4 0.75 instead of 1.2 and Muse Glimmer 1.8 instead of 2.2.

The answers stay the same: identical test texts with all three models on an RX 7900 XTX, and identical results of the picture readers. Writing speed has not changed.

**New**
- `search-test` checks the faster search of Qwen4, and `PYROCLAST_STAMPS=1` with `bench` shows how long the graphics card spends in each step.

**Known**
- The RDNA 4 code, tried on an RX 7900 XTX, writes other texts than the RDNA 3 code. That was already so in 0.2.2. The difference is as small as rounding makes it, but
  its cause has not been found.

## 0.2.2 - 2026-12-22

**Faster**
- Qwen4 writes 18 to 30% faster in fresh chats on cards with 12 to 20 GB when RAM is short: experts move to the card in several batches at once, and the card calculates some of those
  that are only in RAM itself, instead of waiting for the processor. Nothing changes where most experts fit on the card. `--belt` decides otherwise, `share-test` checks it.
  Tried by limiting a bigger PC: [measurements](docs/bench-results/2026-12-22-table-on-ssd/README.md).
- Qwen4 writes 3 to 5% faster, in 4 and in 8 bits: the gates of its mixers read their weights first and are split into smaller pieces. The text stays
  the same.
- NemoChonk writes up to 1% faster: the routed experts start while the block's attention or recurrence is still at work. The text stays the same.
- NemoChonk without thoughts (`reasoning_effort: none`) no longer reads thousands of tokens again for a follow-up question, only the last answer and the
  question: 0.13 to 0.23 s to the first token instead of 0.4 to 2.7 s. What the model reads is the same as before.
- Pyroclast times the processor at the start and gives a slower one less to do while a prompt is read. On an RX 7900 XTX that runs the RDNA 2 code with 16 GB,
  limited to 8 cores with AVX2, NemoChonk reads 2,000 to 4,000 tokens in about a fifth less time, with 4 cores in half the time. Nothing changes with a Ryzen 9
  9950X3D, or if `--prefill-cpu-cost` is set. [Measurements](docs/bench-results/2026-12-22-processor-timing/README.md).
- `--prefill-cpu-cost` and `--prefill-cpu-cost-1k` shift work from the processor to the graphics card while prompts are read, for PCs with a slower processor.
  By tuukka-miettinen (#20).
- The header of a model file is read past the Windows file cache. As long as the cache had something of the file, Windows did all other reads of it one by one.

**New**
- New model: Muse Glimmer 1.5 30B (Q4_K_M), with its DFlash2 draft model, tools, JSON, thinking and pictures. It needs a card with 24 GB. Start it with
  `--model muse`. [Benchmarks](docs/benchmarks/muse.md).
- Qwen4 for PCs with 32 GB of RAM: if RAM is short, its word table for the layers (10.7 GiB in the 4-bit file, 20.3 in the 8-bit one) stays on the SSD, and only the
  rows a token needs are read. With 25 GiB of RAM free, the 4-bit file
  now starts with a card of 12, 16 or 20 GB, where it did not before. The text is the same, and nothing changes with enough RAM. `--table` decides otherwise, `table-test` checks it. Tried by
  limiting a bigger PC: [measurements](docs/bench-results/2026-12-22-table-on-ssd/README.md). Asked for by tanzim-vibecoder (#29).
- RX 6000 cards (RDNA 2) are supported experimentally, with ordinary instructions in place of the matrix units they lack. The code for RDNA 3 and 4 is the same as before.
- First report from a real RX 6000 card: an RX 6800 XT with a Ryzen 7 5800X3D runs NemoChonk and 4-bit Qwen4. With the processor timed, it reads NemoChonk prompts at 1,574
  instead of 903 tokens per second. By maxrightgame (#26).
- A live display for Windows: a window with the speed, what limits it right now, the PC's load and temperatures, and what fills the graphics memory.
- Qwen4: `--ple FILE` takes the word table for the layers from a file of its own, for model files that come without one, or in place of the model's.
  Besides the model's own format it can be Q8_0 or BF16, and it can stay on the SSD like any other. [More](docs/MODELS.md#a-word-table-from-another-file). By noctrex (#28).
- Qwen4 files with NVFP4 experts, as they are made for the Ember engine (experts in NVFP4, the word table for the layers in FP8, everything else in
  Q8_0), are loaded: `--model` takes the file. With 32 GB of RAM most of their experts live in graphics memory alone. Tried with one finetune on
  one Linux PC with an RX 7900 XTX, not on Windows: [numbers](docs/bench-results/2026-12-22-nvfp4-kv-on-main/README.md). `nv-test` checks their kernels. By D4rkTT (#22).
- Qwen4: `--kv int8`, `--kv nvfp4` and `--kv q4_0` keep the context's keys and values in 8 or 4 bits instead of 16, so 1.7 or 2.6 times as many
  tokens fit on the card. This is not exact, and the first setting that gives up precision: only when asked for, and said at the start. With
  `int8` prompts are read as fast as before, in 4 bits 2 to 7% slower. `kv-test` and `attn-test --kv` check the kernels. By D4rkTT (#22).
- NemoChonk loads the official MXFP4 file from ggml-org, with the draft head that is built into it. Its 16-bit weights outside the experts are turned into
  Q8_0 while loading, the format they have in the MXFP4_MOE file; the experts stay as they are. By kpolo528491 (#14).
- NemoChonk loads Unsloth's UD-Q4_K_XL file: its eight small F32 matrices are turned into Q8_0, as they are in the MXFP4_MOE file. By noctrex (#12).
- `--bind` opens the server to the network, if you want that. `/status` and `/metrics` for dashboards. By kpolo528491 (#21).
- `--tailscale on` finds the name under which `tailscale serve` passes requests on. By tuukka-miettinen (#17).
- Proxies on this PC that pass on the address their client called are served; `--hosts` allows names as well. Web pages are still refused. After an idea
  by Tony Dwire (#6).
- `/health` answers with code 503 while the model loads, so llama-swap waits for it. The body still names engine and model. By noctrex (#10).
- The `timings` of an answer say how many tokens were guessed and how many of them were right (`draft_n`, `draft_n_accepted`), as llama.cpp does. By
  noctrex (#8).
- New page: [how exactly Pyroclast, Avalon and Strata calculate](docs/QUALITY.md), measured with Qwen4 against a full-precision reference.
- The start page is much shorter. The details have pages of their own in `docs`.

**Fixed**
- `--model` with a folder no longer takes a draft model (`mtp-*`, `dflash-*`) or a picture reader (`mmproj`) in it for a part of the model. With Muse Glimmer's folder,
  Pyroclast did not start.
- NemoChonk could read prompts wrongly when built with another compiler than ROCm 10.2's, such as LLVM 21: in the last, incomplete group of 16 earlier
  tokens. `tiles-test` finds it. Builds with ROCm 10.2 were not affected. By tuukka-miettinen (#15).
- Linux: HIP events are no longer recorded again while they are pending (#19), and `PYROCLAST_HUGEPAGES=1` asks for large memory pages, which shortens the
  start (#18). Runs with NemoChonk and Qwen4 on a Ryzen 7 5700X (#16). By tuukka-miettinen.
- Linux with several graphics cards: the memory that other programs use is that of the card Pyroclast runs on, not of the busiest one. By iojeda (#30).
- If a wrong calculation leaves no usable score for any token, the server says so in its log instead of stopping. By iojeda (#31).

## 0.2.0 - 2026-12-21

**Faster**
- NemoChonk reads prompts 16 to 25% faster: 4,011 to 4,791 instead of 3,452 to 3,855 tokens per second. More of its work now runs on the graphics
  card's matrix units.
- Qwen4 reads prompts of 8K tokens and more 2 to 5% faster.
- 8-bit Qwen4 fills the graphics card with the right experts sooner: the first chats after a start are written about 5% faster (`--swaps` is 32 there).

**New**
- PCs with little RAM: when RAM is short, experts that are in graphics memory are no longer kept in RAM as well. 4-bit Qwen4 runs with 32 GB of RAM and
  a 20 GB card (tried by blocking the rest of the test PC's RAM). `--ram` sets how much RAM to use.
- Picture readers (`mmproj`) in F16 work, not only those in BF16. A quantized one is reported at the start instead of failing at the first picture.
- `pyroclast --version`, and the version in `/health`.

**Fixed**
- The server could stop with "arena too small" when nearly all experts that may give way to a growing chat belonged to the draft head.

**Unchanged**
- Writing speed is the same within the usual variation (+2%, 0% and -1%), and so is reading 2K-token prompts with Qwen4 (-1%).
- Guessing ahead still leaves the text as it would have been without it.

## 0.1.0 - 2026-12-21

The first numbered version: NemoChonk Nano 95B and Qwen4 35B-A3B (4-bit and 8-bit) on RDNA 3 and, untested, RDNA 4; Windows and Linux; AVX-512 and AVX2;
pictures, tools, JSON schemas, thinking and penalties.
