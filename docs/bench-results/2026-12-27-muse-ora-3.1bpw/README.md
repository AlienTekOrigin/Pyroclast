# Muse Glimmer 1.5 30B, the Ora 3.1 bpw file

The language model is [oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF) (3.1 bits per weight). The draft model is Meta's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, and the LoRA is the Unbound `rank16` adapter from [the INT4 notes](../2026-12-22-muse-int4/README.md).

RX 7900 XTX (24 GB), Ryzen 7 3700X (8 cores), 64 GB DDR4 3600 MT/s, Ubuntu 26.04.1 LTS, 27 December 2026. Branch of PR #90 at `fa603cc` with the `muse-ora` alias and UI label added; binary SHA-256 `c6f0b0f41bc1d3c3d9aec99818d55be308d3af3ba8884948ac29ceb79e4c51bc`. One engine at a time. The raw commands, file hashes and memory counters are in [resources.txt](resources.txt).

| File | Size | SHA-256 |
| --- | ---: | --- |
| `Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` | 10.0 GiB (10.74 GB) | `96dafa5e967489dd0b4fdecd9a1854588f6b667bcc1e86de1534bd3ca9e63c52` |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1.75 GiB (1.88 GB) | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| `Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.gguf` | 59.3 MiB | `475e811c5076979bf9c5e79f9d0d43a6966be814afce5609e9a5e027b18ca706` |

`check` and `same` used `--model muse-ora --lora ... --lora-scale 1 --ctx 16384 --reserve 3`. The server test used the same files with `--ctx 262144 --reserve 3 --port 8083,8082`. The draft model was found automatically beside the language model (`dflash-*.gguf`). The model is in `models/Muse-Glimmer-1.5-30B-Ora-3.1bpw/`.

## `check`

Command: `check --at 1 --n 1`. Exit code 0; [output](check.txt).

- Weights loaded after 24.2 s: 11.34 GiB in VRAM.
- LoRA loaded: rank 16, scale 1.00.
- Ready after 25.0 s: context up to 16384, prompts in chunks of 1536, 12.15 GiB of VRAM in all.
- Position 1: mean KL 0.000001, worst 0.000001, same best token 1/1. Tokens per pass 2 to 16 identical to the last bit.
- `indexer: too early for a test of branches`.
- `drawing: the kernels of the other engines`. Muse has no separate sampler drawing test in `check`; `same` below covers sampling.

## `same`

Command: `same --at 900 --n 60`. Exit code 0; [output](same.txt).

| Temperature | Control | With guesses | Output hash | Passes | Guesses right | Speed with guesses → without |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 60/60 | 60/60 | `b333768e` | 16 | 44 | 126 → 47 tok/s |
| 0.7 | 60/60 | 60/60 | `99a30acd` | 12 | 48 | 162 → 47 tok/s |
| 1 | 60/60 | 60/60 | `73dffd1d` | 14 | 46 | 139 → 47 tok/s |

"Control" is two runs without guesses; "with guesses" uses three guessed tokens per pass. Every run gave the same tokens. Speed is for 60 tokens and includes only generation (`same` prints it); it is one run per temperature, not a benchmark.

## Server test

Command: `serve --model muse-ora --lora ... --lora-scale 1 --ctx 262144 --reserve 3 --port 8083,8082`, then `python3 tools/server_test.py` in a second shell. Exit code 0; [output](server-test.txt); [server log](server-test-server.txt).

- Server startup: weights loaded after 23.9 s (11.34 GiB in VRAM); LoRA rank 16, scale 1.00; ready after 24.7 s with context up to 262,144, prompts in chunks of 1,536, 15.19 GiB of VRAM in all.
- All 48 checks passed: both ports, model list, web-page refusal, short and streamed answers, drafted tokens (109 of 522 right, 147 written), tools, JSON and schema, Responses API, pictures, cancelled requests, long chats, chat switching, and four requests at once.
- `context grows while writing` passed (3,645 to 4,145 tokens). This check fails with the INT4 file.
- Switching between two long chats reused 8,886 and 8,855 of 8,887 tokens, ready in 343 ms; the restored chat found code 13752.
- No picture reader is in the Ora folder. The server found `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` in the sibling `Muse-Glimmer-1.5-30B-INT4` folder automatically, reported `vision: true`, and passed the picture checks with it.

## Memory

| Run | Wall time | Maximum RSS | VRAM reported by Pyroclast | Card VRAM before → peak |
| --- | ---: | ---: | ---: | ---: |
| `check` | 26.19 s | 2.40 GiB (2,517,384 KiB) | 12.15 GiB | 2.36 → 15.34 GiB (increase 12.98 GiB) |
| `same` | 34.86 s | 2.41 GiB (2,528,784 KiB) | 12.15 GiB | 2.43 → 15.15 GiB (increase 12.72 GiB) |
| server test | 217.53 s | 8.38 GiB (8,782,192 KiB) | 15.19 GiB | 1.82 → 17.98 GiB (increase 16.16 GiB) |

Wall time and maximum RSS are from `/usr/bin/time -v`. The server test wall time is the server process from start to stop, including startup and the idle time after the test; the server was stopped with SIGINT. Card VRAM is `/sys/class/drm/card1/device/mem_info_vram_used`, sampled every 0.1 s; the value before includes other programs (1.8 to 2.4 GiB at the starts).

`check` and `same` printed `Warning: Resource leak detected by SharedSignalPool` when they exited; the exit code was 0.

Only this card was tested. The checks cover one position for `check`, one 900-token prompt for `same`, and the server test with a 262,144-token context. No speed benchmark was run.
