# AGENTS.md

Pyroclast: a from-scratch inference engine in Rust (no crates) with HIP C++ kernels, written for six
families of models, NemoChonk Nano 95B A7B, Qwen4 35B-A3B, Qwen3.8-Flash-Next, DeepSeek V4.1 Flash, Hy4.1 Flash, Muse Glimmer 1.5 30B and Gemma 4 (26B-A4B and 31B), with their finetunes in the common formats, on one Radeon with RDNA 2, 3 or 4. Developed and tested on one PC with Windows;
the Linux version (docs/LINUX-PORT.md) and all other cards were tested by others (docs/HARDWARE.md, docs/benchmarks/community.md). Every other number comes from this PC:
Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM.
See [README.md](README.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Layout:

- `src/main.rs` commands: `serve`, `chat`, `bench`, `logits`, `check`, `same`, `tune`, `profile`,
  `tokens`, `see`, `probe`, `prompt`, `gdn-test`, `attn-test`, `tiles-test`, `search-test`, `nv-test`, `kv-test`, `iq-test`
- `src/engine.rs` the engine (prefill/decode, expert cache, draft guessing), shared by all models with experts: it is included by
  the `mod.rs` of `src/nemochonk/`, `src/qwen4/`, `src/flash/` (Qwen3.8-Flash-Next, with most of Qwen4's code), `src/deepseek/`, `src/hy4/` and `src/gemma/moe/`. Each of these folders holds what is the model's own: `model.rs` shapes and weight
  loading, `graph.rs` what a pass launches on the GPU, `experts.rs` the experts on the CPU, their maths
  twice: `avx512.rs` and `avx2.rs`, chosen at the start (`src/cpu.rs`)
- `src/source.rs` texts to guess from besides the chat (`Lookup::ready` in `engine.rs`): files with numbered lines without the numbers, for NemoChonk also as a
  JSON string. They are made while the prompt is read, and only for the parts that are new, so that they do not hold up the first token
- Tokens per pass: `VT` in each `graph.rs`. Qwen4 has 6, on cards under `ROOMY` 4 (`FEW_STATES`): two more recurrent states take 130 MB, which halved the chunk of a 12 GB card.
  With 7 or 8 its kernels spill registers, and a pass costs more per token than with 6. Tests must not assume that `VT` divides anything
- `src/agnes/` Agnes 3.1 Flash: Qwen4 35B-A3B with 48 blocks in place of 40. Only `model.rs`, `engine.rs` and `graph.rs` are compiled once more, all else is Qwen4's own. Its kernels, `qwen4h` (`-DDEEP`), are `qwen4a` with
  another `ATTNS`; it has no others, so every file takes `Sort::Any`. `is_agnes` and `Model::blocks_fit` go by `block_count`: a file with other blocks must be refused, or only the first ones are calculated. Blocks 16 to 27 are one group of four
  three times over: their dense matrices are the same bytes, their experts are not (the files quantize each block by itself)
- `src/muse/` Muse Glimmer: a dense model that lies in VRAM as a whole, so it has an engine of its own (`engine.rs`), its draft model
  (`draft.rs`), chat layout (`chat.rs`), several chats at once (`chats.rs`) and picture reader (`eyes.rs`). Kernels: `kernels/muse.cpp`, `kernels/museeyes.h`
- `src/gemma/dense/` Gemma 4 31B, dense as well, with an engine of its own; what both Gemma models share is in `src/gemma/`. Kernels: `gemma`, `gemmax`, `gemmad`, `gemmadx`
- `src/qwen4/nv.rs` Qwen4 files with NVFP4 experts (made for the Ember engine: experts NVFP4, word table FP8, the rest Q8_0). Their word
  table takes 19.6 GiB of RAM, so with 32 GB most of their experts live in VRAM alone (`src/store.rs`): they are loaded like any others.
  `src/qwen4/kvq.rs` keys and values of the context in 8 or 4 bits (`--kv int8|nvfp4|q4_0`), the same rounding as the kernels, and its tests
`src/muse/kvq.rs` what the codes of `--kv int8|k6v4|q4_0` stand for in Muse and NemoChonk (`kernels/kvq.h`, `kvless.h`, `musefar.h`, `musespill.h`); `kv-test` checks the kernels against it
- `src/nemochonk/fore.rs` while NemoChonk writes, a second queue reads the matrices of the next launches into the Infinity Cache (`d_fore`). Launches tell it how far they are (`Tell`): one that moves to another
  place in the pass needs its stage in `Model::in_order` too, or its matrix is read too late. `PYROCLAST_FORE=0` is without it: the numbers must stay the same (compare `logits` files)
- `src/nemochonk/iq.rs` NemoChonk files with experts in i-quants (GSQ-RCO of ISTA-DASLab, other formats in every layer): the experts on the CPU, with AVX2, and
  in IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S with AVX-512 where there are VBMI and GFNI (`iq512.rs`: other last bits). An expert is its two matrices in the order of
  `src/muse/mixed.rs`, row after row, in RAM and in VRAM: at most 4% more than in the file, nothing rounded. The large matrices keep the formats of the file too (`Loader::few_mat`); what the file has in 16 bits becomes Q8_0 as ever. The layers' experts differ in
  size (`Sizes`), and the three largest layers share the class of the draft head's MXFP4 experts, or that class would have too few places when RAM is short
- `src/qwen4/iq.rs` Qwen4 files with experts in i-quants (GSQ-RCO: IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another in every block; the large
  projections in Q4_K, Q5_K, Q6_K or IQ4_XS, the words bf16, the draft head inside, the word table for the layers 4 bits or bf16). Every expert takes
  the same 3.625 bits per weight, whatever its type was, and nothing is rounded but the draft head's experts. `src/qwen4/grids.rs` their codebooks
  (ggml's, MIT), which `build.rs` also writes into `grids.h` for the kernels
- `src/rows.rs` rows of a table that stays on the SSD: Qwen4's n-gram table when RAM is short (`table_on_disk` in `main.rs`, `Near` in `src/qwen4/graph.rs`,
  kernels `d_ple_here` and `p_ple_here`). The CPU finds the rows (`rows_of` must do what `ple_row` does: `table-test` compares them)
- Experts outside VRAM, where few fit (`Options::belt`, chosen in `Engine::new`): `swap_in` keeps several batches of swaps on their way, and `d_route_share` gives the
  GPU some of a token's missing experts, which `d_ffn1_both` and `d_ffn2_both` read from page-locked RAM. The choice may depend on that token only, never on the others in the
  pass: GPU and CPU round differently, and `check` must stay identical to the last bit. `share-test` checks the kernels alone
- `src/run.rs` what commands and the server need from either engine; `src/cpu.rs` the thread pool; `src/mem.rs` VRAM and page-locked RAM;
  `src/fetch.rs` reads experts that stay on the SSD, `src/habit.rs` keeps which ones the chats use
- `src/server.rs` OpenAI-compatible HTTP server (`/v1/chat/completions`, `/health`, `/stats`, `/props`);
  `src/prompt.rs` chat layout and tool calls; `src/tok.rs` tokenizer; `src/json.rs` JSON
- `src/ui/` the page in the browser (`pyroclast ui`): it loads no model and never touches the card. `mod.rs` serves it and refuses everybody but the
  page itself. `serve --ui` (`front`) is the same program on the server's address: it answers what belongs to the page and hands everything else on to the engine, unchanged, so `welcome` in `server.rs` still decides who may ask
  that, and `invited` who may use the page. With it LAN access opens that program's own ports (`switch_ports`), never the engine's (`behind`), and nothing under `/_pyroclast/` is handed on: to the engine everybody would seem to be on this PC.
  `router.rs` (`--router`) lets requests choose the model: one line for all, and only its first may start a model. Whatever goes to the engine there needs a `Place`, or a change of the model cuts it off.
  New paths of the engine must not begin with `/api/` or be a file of the page. `login.rs` asks for the key of `--api-key` (`src/key.rs`; for the API `knows` in `server.rs` does) before anything of the page is answered; `keeper.rs` the engine as a child process; `watch.rs` what `/health`, `/stats` and `/metrics` say; `hub.rs` the search on Hugging Face, what belongs to a download, and the list of models a first start picks from; `jobs.rs` the queue of downloads; `fetch.rs` loads files through `curl` and checks them; `chats.rs` keeps the chats, one file each; `connect.rs` writes our section of opencode's settings, and must never change anything else in that file; `models.rs` finds GGUF files, and its
  `check` alone decides from the header whether one can run; `web.rs` searches the internet and opens pages for the chat: only if the user has switched it on, and never an address in a private network; `remove.rs` deletes a model: only what the page has shown before, and all of it or nothing; `sensors.rs` reads the card, the processor and what goes to and from the drive, `history.rs` adds up over all runs of a model what its time went into and says what limits the speed, `insight.rs` warns of what slows it down right now,
  `settings.rs` has the options. `page/` is built into the program; nothing is loaded from elsewhere. Without a card: set
  `PYROCLAST_UI_ENGINE` to another program that answers like the engine
- `src/grammar.rs` answers that must be JSON (schema to byte rules); `src/picture.rs` pictures: opening, cutting up, the picture reader
- `kernels/formats.h` the formats of files in which every matrix has another one, for `mix.h` (Muse) and `iqn.h` (NemoChonk with i-quants: `nemochonk.cpp` with `-DIQ`, `nemochonki`; with `-DIQ -DMORE`, `nemochonkm`, for files that also have experts in K-formats, Q8_0, IQ4_XS or MXFP4).
  `iqn.h` has the same functions for these files as `anyn.h` and `anyx.h` for those with `-DANY`
- `kernels/nemochonk.cpp`, `kernels/qwen4.cpp` (sharing `gemv.h`, `gemm.h`, `tiles.h`, `sample.h`; compiled five times: 8-bit files, `-DK4`
  4-bit files, `-DK4 -DK3` 3-bit files, `-DK4 -DKM` files with mixed experts (Qwen4 Unbound), `-DNV4` NVFP4 files, `-DIQ` files with i-quants, `-DK4 -DANY -DMORE` finetunes and other files in any common formats, see `kernels/any.h`; with `-DNEXT` Qwen3.8-Flash-Next: `-DK4` for UD-Q4_K_XL, `-DK4 -DANY -DMORE` for all others; with `-DDEEP` Agnes 3.1 Flash), `kernels/probe.cpp` HIP kernels, compiled by `build.rs` with the ROCm 10.2 in `..\rocm-10.2`
  (override with `PYROCLAST_ROCM`; without that folder also what `ROCM_PATH` or `HIP_PATH` name; `HIPCXX`, `HIP_DEVICE_LIB_PATH` and `GPU_TARGETS` count too, see docs/DEVELOPMENT.md) once per chip: RDNA 2 (gfx1030 to 1032), 3 (gfx1100 to 1103), 3.5 (gfx1150 to 1153), 4 (gfx1200, 1201).
  `src/hip.rs` picks the card and its code. What differs on RDNA 4 is behind `RDNA4` in `kernels/prelude.h`,
  what replaces the matrix units on RDNA 2 behind `RDNA2` (`mmuls`)
- `PYROCLAST_KERNELS` (like `PYROCLAST_CHIPS`) builds only the named kernel variants; the others are embedded empty and `Module::load` refuses them with a message naming the included ones.
- `tools/server_test.py` checks a running server from outside; `tools/bench.py` the standard benchmark

Rules of the road:

- Only one engine fits in VRAM/RAM. Never start a second Pyroclast (its `bench`/`check`/`same`/`profile`
  load the model too) while the server is up, and stop the server before running them.
- Every measured number needs its machine and settings. Run `python tools/bench.py` and keep the run
  under `docs/bench-results/`; never paste a number you did not measure.
- Speed must never come from lower precision, skipped experts or approximations: `check` (both paths
  agree) and `same` (guessing changes speed, not text) must keep passing after engine changes.
- `--kv int8|nvfp4|q4_0` is the one place where precision is given up, for 1.7 times the context (8 bits) or 2.6 times (4 bits): only when
  asked for, never the default, and said at the start. The kernels must write exactly what `kvq.rs` writes (`kv-test`) and read it as it is
  (`attn-test --kv`, also with `PYROCLAST_ATTN_OUTLIERS=1`).
- Qwen4 files take the kernels made for their few formats first and `-DANY` only if none fit (`Model::way`, which plans the whole load without a card). `PYROCLAST_ANY=1` sends every
  Qwen4 file through `-DANY`, and Qwen3.8-Flash-Next's: `same` and `bench` must then give the same quality and speed. `-DMORE` are formats that NemoChonk's kernels do not have: theirs must stay the same, instruction for instruction. In `any.h` a format is chosen once before a loop, never inside it: that cost 5 to 14%.
- Flash-Next's experts in IQ2_S lie as in the file (`IQ2_T` in `src/qwen4/kq.rs`, `A_IQ2T` in `kernels/any.h`): 24 is no GGUF format, only `any::expert_own` gives it, and only to experts. Whoever reads an expert's bytes directly must
  ask `any::ranges` where they are: `touch` assumed the usual places once and read beyond the end.
- NemoChonk has the same pair: `nemochonk.cpp` for MXFP4 experts with Q8_0 matrices, and with `-DANY` (`anyx.h`, `src/nemochonk/any.rs`) for everything else. `PYROCLAST_ANY=1` sends every file there,
  `PYROCLAST_ANY=mix` also turns the MXFP4 experts into other formats without changing a number. Never index an array of registers with a number known only at run time: it goes to scratch memory, six
  times as slow.
- `Model::fits` (NemoChonk) and `Model::formats` (Qwen4) answer from the header alone whether a file can run. The page in the browser asks them; keep them free of reads and of the card.
- `COST` in the `experts.rs` files (how long the processor takes for an expert of a prompt) holds for the Ryzen 9 9950X3D. Without `--prefill-cpu-cost*`,
  `time_cpu` in `engine.rs` times the processor at the start and the CPU/PCIe split uses those times directly, except on a processor about as fast as that one, which keeps `COST`. `TIMED` is the baseline for the printed
  pace (and for GPU RAM sharing); fixed costs (`--prefill-cpu-cost*`) use `COST` with pace (1, 1). After a change to the CPU kernels measure `TIMED` again:
  `PYROCLAST_PACE=1` prints it.
- New kinds of files or of KV must leave the code of the others alone: compare the disassembly of all their kernels before and after
  (the f16 `a_val` and `p_attn_exact` are kept apart from their 4-bit twins for this reason, and int8 has kernels of its own:
  `p_int8`, `p_int8_sum` beside `p_flash`, `p_flash_sum`).
- NVFP4 files and the 8- and 4-bit KV were tested on one Linux PC only (RX 7900 XTX, Ryzen 9 7950X3D, 32 GB RAM, ROCm 10.1), with one model
  (a Qwen4 35B-A3B finetune), not on Windows: see `docs/bench-results/2026-12-22-nvfp4-kv-on-main`, and `2026-12-21-nvfp4-kv4` for what 8 and
  4 bits cost. There the longest chat depends on `--chunk`: smaller chunks leave more VRAM for the context.
- Files with i-quants (GSQ-RCO) were tested on that Linux PC with two models (`docs/bench-results/2026-12-22-iquants-on-main`) and on Windows with one
  (`2026-12-22-iquants-windows`; one check of the server test fails there: whether to repeat "token-3-111" is a close call with that file, and the 16-bit prompt tips it).
  A full-precision reference must cover every format of the file: see `llama-exact.patch` in `2026-12-22-qwen4-3bit`.
  Their readers must give the weights gguf-py gives (`iq::tests::real_files` with `tools/gguf_weights.py`), their kernels what `iq.rs` computes
  (`iq-test`). A kernel must never spread the bits of a codebook entry with a product: its copies overlap and carry (`iq_two`, `iq_three`).
- NemoChonk with i-quants was made on one PC (RX 7900 XTX, Ryzen 7 5800X3D, 64 GB of RAM, Windows) with one file, IQ3_S (others have run IQ2_S, IQ2_XXS and IQ3_XXS since), and `iq512.rs` on another with a Ryzen 7 7800X3D
  (`docs/bench-results/2026-12-30-nemochonk-iq-avx512`). `iq-test` compares the card's kernels with f64.
  A kernel gets group memory for every tile it declares, used or not: with one tile for Q8 and one for the other formats, half as many groups ran side by side and
  even Q8 took twice as long. In Rust, a `const fn` in a hot loop may stay a call (`const { }` around it prevents that).
  While writing, the second matrix of such an expert goes to the threads in 24 pieces (`Model::pieces`), not in 6: it takes as long as the first, and few experts are missing at a time. `ram_speed` in
  `iq.rs` times that with experts from RAM; one core with weights from its cache (`speed`) says little about it. What was tried without success: `docs/bench-results/2026-12-29-nemochonk-iq-faster`.
  An i-quant's number in an expert's kind is 32 more than in the file: IQ3_S is also one of the formats of `any.rs`, where it lies in another way.
- Gemma 4 31B on RDNA 3: whoever writes the inputs of a Q4_K or Q5_K matrix in a pass also writes their sums (`MIX_SUMS` in `kernels/mix.h`; `low` in `src/gemma/dense/engine.rs` says when). Inputs from
  elsewhere need `d_sums` first, or the scores are wrong without any warning: `check` shows it. `PYROCLAST_STAMPS=1` with `bench` or `tune` prints the GPU's time per step of an answer.
- With the INT4 files of Muse Glimmer one check of the server test fails ("context grows while writing"): the model repeats the list instead of counting, and full
  precision prefers that too (`docs/bench-results/2026-12-22-muse-int4`).
- Only the RX 7900 XTX is tested here, other cards by their owners (docs/HARDWARE.md says which, and with what). Never claim that another card works, or how fast it is, without a run on that card.
- After changing a kernel, check that it still fits into the registers: `llvm-readelf --notes FILE.co` must show `.vgpr_spill_count: 0`. Values the compiler
  keeps in memory made one prompt kernel take four times as long, without any warning. `PYROCLAST_STAMPS=1` with `bench` shows the GPU's time per step.
- Do not open another HIP stream without need, and take one that is there instead: all streams share a few hardware queues, and one more changes which of them share.
  A `Stream::new()` while loading made the copy of the experts' inputs hold up the main queue, and Qwen4 read prompts 5 to 16% slower with the very same kernels.
  So after changes to loading or streams, compare the reading speed of 8-bit Qwen4 with the version before (step "router, route" of `PYROCLAST_STAMPS=1`).
- RDNA 2 and RDNA 4 changes must not touch RDNA 3: compare the disassembly of the gfx1100 code object before and after.
- Qwen4 35B has ways of its own on RDNA 2: `RDNA2_35B` in `kernels/qwen4.cpp` and `rdna2_35b()` in `src/qwen4/graph.rs` are one condition, so change both. Measured on one Linux PC with an RX 6800 XT in a
  PCIe 3.0 x4 slot (`docs/bench-results/2027-01-01-qwen4-rx-6800-xt`), not with a faster slot and not on Windows.
  - What it shares with the other cards and models is shared as text, by a macro or a file that is included twice (`gemm_few`, `ROWS_AHEAD` with `mulv_row.h`). A function around the old one changed their machine code too.
  - `p_route_send` sends an expert's inputs to RAM only for tokens that need an expert outside VRAM. The other tokens' places in `h_lat` hold old numbers: never read them.
  - `gpu_only` leaves the processor out of prompt chunks of 16,384 tokens or more (`FULL_PARTS`). Any `--prefill-cpu-cost` turns that off, so test it without. The card then calculates what the processor did
    before, which rounds differently: compare with `--prefill-cpu-cost 1e9`, where the processor gets nothing either.
- What a group writes to VRAM and then reads itself needs `barrier_vram()` (`kernels/prelude.h`), on every card. With a plain fence the compiler puts the wait for the writes behind the barrier: `p_rest*` then
  chose wrong blocks now and then, on RDNA 3 until 0.7.9. In the disassembly `s_waitcnt_vscnt` has to stand before `s_barrier`.
- `kernels/sample.h` serves every engine. Whoever changes the arguments of its kernels changes them for all, and runs all models: 0.7.7 stopped Muse and Gemma 31B that way. `launch` now compares the
  size of the arguments with what the kernel takes (`src/takes.rs`), but a field that has moved within the same size it cannot see.
- Changes to the code for the processor or to how it is built (`[profile.release]`, `build.rs`): compare the microseconds per expert that `PYROCLAST_PACE=1` prints, with `--simd avx2` too and for every format of experts. 0.6.3 checked only AVX-512 and made 4-bit Qwen4 up to 29% slower (#130)
  Test RDNA 4 code with `--features as-rdna4`: logits should be bit-identical to the normal build's. Since 0.2.2 or earlier they are not (Qwen4 4-bit: mean KL
  0.009, cause unknown), so compare with the as-rdna4 build of the version before until that is found.
  Test RDNA 2 code with `--features as-rdna2`: `check`, `same` and the server test must pass (its sums round differently).
- Windows limits page-locked RAM per program (76 GiB with 96 GB of RAM, about 46.5 with 64). Anything big that is only copied
  must also work unlocked (`Ferry`). To test: `docs/bench-results/2026-12-20-page-lock-limit/less-page-locking.patch`.
- On Linux an event must not be recorded again while it is pending: `record` waits for it there. Where the record only hands work over, use
  `hand_over`, and where the same event returns in every layer, a `Relay`, or the program stalls. `--features as-linux` does the same on Windows, for tests.
- `src/store.rs` knows where each expert is in RAM. With enough RAM every expert has its place. With less (`--ram GIB` imitates it) the experts in the
  slots `Cache::lone` have no copy there: only `swap_in` may change who lives in them (`Swap::Saving` copies the victim to RAM first), prompts never
  touch them. `PYROCLAST_SUMS=1` makes `bench`, `same` and `check` compare every expert's bytes with the file at the end; `PYROCLAST_LOCK=GIB`
  imitates a lower page-lock limit. The draft head's experts can fill every slot that may give way, so `idlest` takes them last.
- Third place for experts (`Store::on_ssd`, `--ssd`): those that fit in neither VRAM nor RAM are only in the model file. `src/fetch.rs` reads them with the loader's own code
- What earlier chats needed (`src/habit.rs`, `--learn`): only `serve` counts, only with experts on the SSD, and only counts are written, never words. It may decide where an expert begins, never who calculates it or whether it is used. Runs that are compared need `--learn off` or the same file in `expert-use`
  (`Model::load_part`) into RAM, never straight to the GPU. The service thread waits for them (`read_in`) while the GPU waits for it, so it gives up after `PATIENCE`, before Windows resets the
  driver, and the engine stops rather than hand out a wrong token (never tested with a drive that hangs). In prompts they come last in `experts` (`FromSsd`). The rules, each learned from a fault:
  - A place in RAM may only be given away when nobody can read it any more. `Store::pin` marks those a swap is about to read or has as the only copy; release first, unpin after.
    In prompts the copy queue must be past it (`FromSsd::read` and `pass`).
  - An expert that was read ahead may lose its place again: ask the store whether it is there (`has`, `coming`), not a list.
  - What lies outside an expert's place (`Store::apart`, Qwen4 Unbound) stays in VRAM for good and must be read at the start for experts on the SSD too. `PYROCLAST_SUMS` does not cover it:
    `same` with `--swaps 0` must be repeatable.
  - The draft head's experts are never on the SSD.
  - Tried without success: guessing the next layer's experts with its router. A layer is over before the SSD has delivered, and wrong guesses hold up the reads that are needed (0 to 7% slower).
- With the table on the SSD the CPU waits for the rows before it launches the kernel that needs them. Never let a kernel wait for a drive: Windows kills one that
  takes too long, and the driver with it. That is also why single tokens are not queued ahead there (`step_by_step`).
- How the rows of a table are read outside Windows was measured on that Linux PC, with one drive (Crucial T500), not guessed: rows asked for in sorted
  order come at 29 to 88% of the speed (hence strides, `far`), one read of two pages slows the drive's other answers down (hence two reads), 128
  threads read 30% more than 64, and a drive that has rested for seconds reads its next 65,536 rows at 44 to 66% of the speed (hence a row a second, and
  many at the start; while an answer is written a row every 0.5 ms, `awake`). `rows::tests::drive` says what a drive does: run it before and after
  changing any of this. The Windows reader is as it was: nobody has measured these things there.
- Never open a model file without `open_raw`: as long as Windows has pages of it in its cache, unbuffered reads of it are done one after another (10,000 instead
  of 700,000 per second).
- `same` prints a fingerprint of every text. To compare two builds give both `--text FILE`: the built-in sample is made of source files, so every
  change of the code changes the prompt. Speeds of `bench` depend on the text too; compare ms per pass, not tok/s.
- `draw` samples all tokens of a pass in one row of launches; `check` ends with `verify_sampler` (8 rows at once against one at a time).
- `avx512.rs` and `avx2.rs` must give the same results to the last bit (test `both_kinds_of_kernels_agree`): change both together.
  AVX-512 instructions belong nowhere else, or the program no longer starts on other processors. The exceptions, `deepseek/raw.rs` and `nemochonk/iq512.rs`, add in another order
  (other last bits) and keep them in functions with `target_feature` that are called only after a check at run time. Speed of both:
  `cargo test --release speed -- --ignored --nocapture`.
- NemoChonk: an expert's second matrix lies column by column (`pack2` in `experts.rs`), because most of its inputs are exactly zero. RAM and VRAM hold the
  same bytes: a change of layout means `pack2`, `layer2`, `columns` in `nemochonk.cpp` and `MX4C` in `gemm.h` together.
- NemoChonk's prompts: linear attention, position scores and queries x keys run on the matrix units (`p_gdp_blocks`, `p_gdp_scan`,
  `p_idx_tiles`, `p_dot_tiles`). `tiles-test` compares them with f64 and with the kernels they replaced; `PYROCLAST_PROMPT=fp32`
  (the old ones) and `=exact` (f64, slow) do it on real text. Judge changes against `exact`, on text the model wrote itself.
- A matrix unit rounds its running sum 8 times per product: add long sums outside it (`d += mmul(a, b, zero)`), and look at the
  register spills in the `.co` notes afterwards: a spilling kernel is 4 times slower and still right.
- Decode passes with guesses are handed to the GPU in pieces (`hand_over`) while they are still being queued: `target` must be set before the
  first piece, or the GPU waits for answers nobody is working on. Experts that return after a prompt (`rebalance`) arrive while the
  answer is being written: whatever touches slots or the table calls `finish_swap` first.
- NemoChonk's `p_expert*` and `p_expert*_wide` must give the same bits (compare `logits` files of a prompt over 4,096 tokens).
- Several chats in a pass (`--slots`, `together` in `src/engine.rs`): the kernels for that begin with `c_` and share their bodies with those for one chat through
  headers that are included twice (`gdp.h`, `attend.h`, `gdn.h`, `lookup.h`), so that the latter stay what they are. `chats-test` compares both, bit for bit;
  `same --slots 4` compares whole texts (Flash-Next needs `PYROCLAST_SHARE=0` for that: who calculates an expert depends on how many are missing).
  `tools/server_test.py --only-slots` with `serve --slots 4 --card 12` covers cancelling, queueing, pictures and chats that outgrow the card
- Muse has slots of its own (`src/muse/chats.rs`, kernels `j_*` in `kernels/musejoint.h`): blocks with a window have a ring per slot, the others share one memory in which
  every chat has a stretch that grows and moves. After a stretch gets another beginning, `tell` must run, or `m_move` moves the keys of another chat. `same --slots 4 --ctx 16384`
  makes them move. Compare texts only between chats that were read the same way: going on from a checkpoint cuts the prompt elsewhere, which rounds differently
- Before calling a change done: `cargo test --release`, `python tools/server_test.py` against a
  running server, and `tools\run.ps1 "same --at 5000" 150` with the server stopped.

## Versions

`version` in `Cargo.toml` is the only place the program takes it from (`--version`, the first line at the start, `/health`). Before 1.0 the second
number rises when something gets faster, new or different, the third for corrections. For a new version, in this order:

1. Raise `version` in `Cargo.toml`, build, run the checks (unit tests, `check`, `same`, `tools/server_test.py` with every model the change can touch).
2. `python tools/version_bench.py --models DIR`: BetterBench `--quick` with every model file, two to seven minutes each, to `docs/bench-results/vX.Y.Z`.
   `--only NAME,NAME` if a change cannot touch the others: the charts then keep their last run.
   Same PC, same power limit, same settings as the version before, or say so on the page.
   If writing got faster where text is repeated, also `docs/bench-results/2026-12-23-copies/coding.py` with this version and the one before: `MODEL-VERSION.json` in that folder is drawn too.
3. `python tools/readme_art.py` draws every chart with the newest version, compares it with the one before (or the one named in `AGAINST`) and fills in the tables in `docs`. Adapt the badge
   and the texts of `README.md` by hand. The start page stays short: details belong in `docs`, a new model is one more row (see `MODELS` in the script).
4. A section in `CHANGELOG.md`. A slowdown is named there like a gain.
5. After the merge, a tag `vX.Y.Z` on `main`.

A newly added model or model file raises the last number by one (0.4.0 to 0.4.1). If the kernels of the other files are the same, step 2 is not needed for it.
