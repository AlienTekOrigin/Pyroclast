# Pyroclast

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-noncommercial-lightgrey" alt="License: noncommercial"></a>
  <img src="https://img.shields.io/badge/Rust-2021-orange?logo=rust" alt="Rust 2021">
  <img src="https://img.shields.io/badge/GPU-RX%207900%20XTX%20(gfx1100)-ED1C24?logo=amd" alt="Radeon RX 7900 XTX">
  <img src="https://img.shields.io/badge/dependencies-none-brightgreen" alt="No dependencies">
</p>

An inference engine for one model on one PC: NemoChonk Nano 95B A7B (MXFP4_MOE) on a Radeon RX 7900 XTX (24 GB),
a Ryzen 9 9950X3D and 96 GB of RAM. Written from scratch in Rust without any crates; the GPU kernels are C++ (HIP),
compiled by `build.rs` with the ROCm 10.2 in `..\rocm-10.2`. No lower precision and no skipped experts:
guessing ahead only changes the speed, never the text.

## Benchmarks

2026-12-20, RX 7900 XTX / Ryzen 9 9950X3D / 96 GB RAM, greedy, 512-token cap, median of 3 rounds
(full run with per-request records: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Prompt | Read tok/s | Decode tok/s | TTFT |
| --- | ---: | ---: | ---: |
| short (43 tok) | 233 | 154.0 | 0.20 s |
| 4K (4,095 tok) | 3,466 | 143.8 | 1.22 s |
| 16K (16,359 tok) | 3,689 | 138.7 | 4.47 s |

Sanity checks 12/12 (instruction, retrieval at 4K/16K, tool calls). Decode in ordinary chats is often
higher when the draft head and repeated-text guessing accept more per pass.

### BetterBench --quick comparison (Avalon-TP card benchmark)

Same benchmark as in chaples55's Avalon-TP card: BetterBench v26.12.2.2 `--quick`, corpus v1.0,
T=0.7, cold prefix cache, MXFP4_MOE, decode medians over 5 passes per category:

| Category | Pyroclast (1x RX 7900 XTX) | Avalon-TP 1x RX 7900 XT | Avalon-TP 2x RX 7900 XT TP |
| --- | ---: | ---: | ---: |
| JSON | 184.0 | 111.7 | 156.5 |
| File Edit | 183.1 | 103.3 | 159.5 |
| Math | 185.9 | 109.0 | 167.7 |
| Code | 167.5 | 88.3 | 166.5 |
| Summary | 186.0 | 109.6 | 163.0 |
| Prose | 150.6 | 84.8 | 141.4 |
| Reasoning | 160.9 | 91.3 | 125.7 |
| Chat | 139.1 | 82.0 | 129.4 |
| **Weighted decode** | **169.5 tok/s** | 95.5 tok/s | 152.0 tok/s |

Weighted TTFT p50 232 ms vs his 835 ms; end-to-end prefill 2,654 / 3,588 / 3,779 / 3,712 tok/s at
2k/8k/16k/32k vs his 829 / 1,172 / 1,336 / 1,327. Different hardware (XTX + 9950X3D here, XT +
Threadripper 2920X there) and only 5 passes - full setup details for both sides, reproduction
commands and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) ·
[run folder](docs/bench-results/2026-12-20-betterbench-quick/README.md).

## Building

You need Windows, a Radeon RX 7900 XTX (the kernels are compiled for `gfx1100`), Rust (see
`rust-toolchain.toml`), a ROCm 10.2 folder (clang at `lib\llvm\bin\clang++.exe`; default
`..\rocm-10.2` next to this repo, or set `PYROCLAST_ROCM`), and the model files in
`..\models\NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (or pass `--model DIR`).
Pictures also need the picture reader, `mmproj-NemoChonk-*.gguf`, in `..\models\NemoChonk-llama` (or `--eyes FILE`;
`--eyes off` turns pictures off).

```powershell
cargo build --release        # target\release\pyroclast.exe
cargo test --release         # unit tests (JSON and its rules, prompt layout, tool calls, pictures)
```

`.cargo/config.toml` pins `-C target-cpu=znver5` (this PC's CPU); remove or change that line on
any other machine.

## Use

- `..\start-pyroclast.bat` stops any other local engine and starts the server on `http://127.0.0.1:8083/v1`.
- Or run the binary directly: `target\release\pyroclast.exe serve`.
- `pyroclast.ps1 -Do stop` stops it, `-Do status` shows what is running.
- In opencode, it is the default model and listed as **Pyroclast (local)**. The live tok/s readout reads `/stats`.

**Changing between Strata and Pyroclast.** Both use ports 8082 and 8083 and call themselves NemoChonk there, so opencode talks
to whichever is running. `start-nemochonk.bat` (Strata) says "already running" while Pyroclast is up: stop Pyroclast first.
If neither is running, opencode's engine-switch plugin starts Pyroclast.

## Server

`/v1/chat/completions` (streaming or not, reasoning, tool calls, `tool_choice`, stop strings, `seed`, `temperature`, `top_p`,
`min_p`, `top_k`, `max_tokens`, `reasoning_effort` none/low/high/max), `/v1/models`, `/health`, `/stats`, `/props`.
Responses carry llama.cpp-style `timings` and OpenAI `usage`, which is what `tools\bench.py` measures.

- Answers programs on this PC only, and refuses requests from web pages of other sites.
- One request at a time; others wait. If the client leaves, the work stops (while reading a prompt: after the current chunk).
- A chat continues from where it was. An answer that comes back from the client with other spaces or key order (opencode
  rewrites tool arguments) is recognised by what it says and not read again. New chats reuse the instructions they share
  with earlier ones. Up to 8 GiB of RAM (`--park`) keeps other long chats, so switching back is immediate.
- Pictures in user messages and tool results, as `data:` URLs in base64 (links are not fetched): PNG, JPEG, WebP, GIF (first
  frame), BMP, TIFF, whatever Windows can open. The longer side is reduced to 1,540 pixels; every 28 x 28 pixels take one
  token, at most about 3,100 per picture. The first picture after a start loads the picture reader (3.2 GiB of RAM).
- JSON answers: `response_format` with `json_object` or `json_schema`. Tokens that would break the form cannot be drawn, so the
  answer always fits, unless `max_tokens` ends it early. The schema is not shown to the model: say in the prompt what you want.
  With `tools` in the request the model may call a tool instead. Not supported in schemas, and refused with error 400: `not`,
  `patternProperties`, `uniqueItems`, `contains`, `multipleOf`, `if`. `oneOf` counts as `anyOf`.
- Repetition penalties, off by default: `frequency_penalty` and `presence_penalty` (over the answer), `repeat_penalty` with
  `repeat_last_n` (llama.cpp's, over the last 64 tokens) or `repetition_penalty` (vLLM's, over everything).
- Not supported: `n` > 1.

## How it works

- All 14,336 experts lie in page-locked RAM; about 4,900 of the busiest are in VRAM as well and are swapped as the topic changes.
- The CPU computes the experts that are not in VRAM while the GPU works on the same layer.
- The model's own draft head and earlier text guess tokens ahead: up to three from
  the draft head, up to seven when the model repeats earlier text, as when it rewrites code. A guess only counts if the model
  draws that very token itself, so guessing changes the speed and not the text.
- Prompts are read in chunks of up to 16,384 tokens on the GPU.
- JSON rules are checked on the CPU after the GPU has drawn a token; a forbidden one is drawn again among the allowed ones,
  which gives the same probabilities as ruling them out beforehand and leaves guessing ahead intact.
- A picture goes through a 30-layer transformer of its own. Its weights stream from RAM through the GPU layer by layer, in
  VRAM that a few experts give up meanwhile. It works in full precision: rounding its values to 16 bits moves single patches far off.
- Speed never comes from lower precision, skipped experts or approximations.

## Checks

    cargo test --release                      unit tests (JSON and its rules, prompt layout, tool calls, pictures)
    tools\run.ps1 "same --at 5000" 150        guessing on and off give the same text
    tools\run.ps1 "same --json any" 150       the same while the answer has to be JSON (also: --repeat 1.15 --frequency 0.4)
    tools\run.ps1 "check --at 9000" 150       one-by-one writing and block reading give the same answers
    python tools\server_test.py               the running server, from outside
    python tools\bench.py                     standard benchmark (docs\BENCHMARKS.md)

`check` and `same` use the engine's own source code as text unless `--text FILE` is given: compare two versions of the
engine with the same file. Only one engine fits on the GPU, so stop the server before `same`, `check` or `bench`
(the in-engine one).

Commands: `serve`, `chat`, `bench`, `logits`, `check`, `same`, `tune`, `profile`, `tokens`, `see`, `probe` —
run `pyroclast.exe` with no arguments for the full list.

## License

[Noncommercial license](LICENSE) by AlienTekOrigin: use, copy, modify and share freely for
noncommercial purposes; selling the software or using it in a paid product or service is not allowed.
The NemoChonk model files are not part of this repo and have their own license.
