# Asynchronous checkpoint copies on 0.6.5

29 December 2026. Branch on upstream `ef7dcf3` (Pyroclast 0.6.5). Muse Glimmer checkpoint copies run on a second HIP stream (`COPIES = 8` event slots), ordered after the main stream with events. Passes wait only when they will overwrite ring positions a pending copy still reads; buffer reuse and checkpoint hand-off wait for copies into those buffers. This keeps the existing synchronous semantics for chat export/import and reset. No LoRA, streaming picture reader, chat parking or telemetry changes from #90 are included.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time. 275 W GPU cap.

- Base 0.6.5 binary SHA-256: `c61ed3946760bf71a114f7594013caca8999e0612b6a50e888efb6842ffeb7ab`.
- Branch binary SHA-256: `b101b93bff93310f3f537e8e2487d830cb7336b6b1cd30a16a840c480a805615`.

## Build and unit tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `cargo test --release --offline`: **264 passed, 0 failed, 19 ignored** (includes the new ring-overlap unit test). [cargo-test.txt](cargo-test.txt)

The `reaches` overlap check was corrected after an audit found that its first version ignored the wrapped ring interval. It now compares half-open position ranges modulo the ring, and a unit test checks every combination for rings of 1 to 10 positions plus the 3,616-position wrap case.

## Model checks

Files: `models/Muse-Glimmer-1.5-30B-INT4/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.

- `check --ctx 16384 --reserve 3 --at 1 --n 1`: exit 0. Ready in 33.4 s (16.60 GiB VRAM). Position 1: mean KL 0.000001, worst KL 0.000001, same best token 1/1; pass lengths 2 to 16 identical to the last bit; chat to a file and back 16,383 tokens with 3 checkpoints (567.5 MiB), every bit the same. [muse-check.txt](muse-check.txt)
- `same --ctx 16384 --reserve 3 --at 5000 --n 150`: exit 0. **150/150 identical** control and guessed text at temperatures 0, 0.7 and 1; text hashes `6a874f3b`, `d4ab05cc`, `532953b4`. [muse-same.txt](muse-same.txt)
- `python tools/server_test.py` against `serve --model ...INT4... --draft ... --ctx 262144 --reserve 3`: 46 checks passed, 1 failed. The failure is the known Muse INT4 `context grows while writing` check (documented in AGENTS.md); picture checks, cancellation, long-chat switching and checkpoint reuse checks passed. [server_test.log](server_test.log)

## Speed before and after

Six coding requests from `docs/bench-results/2026-12-23-copies/coding.py` (temperature 0.6, seed 7, max 3,500 tokens), one server at a time: `serve --port 8090 --ctx 262144 --reserve 3 --model ...INT4... --draft ...`. All six answers completed in both builds.

| Task | Base prompt ms | Branch prompt ms | Difference | Same answer |
| --- | ---: | ---: | ---: | --- |
| small edit | 2,385.9 | 2,381.6 | −4.3 | no (sampled) |
| several edits | 2,447.8 | 2,445.5 | −2.3 | no (sampled) |
| rewrite a file | 1,808.0 | 1,752.2 | −55.8 | no (sampled) |
| full code in chat | 2,756.6 | 2,732.3 | −24.3 | yes |
| new tests | 3,316.7 | 3,268.7 | −48.0 | no (sampled) |
| explain | 1,965.1 | 1,872.4 | −92.7 | yes |
| **Total prompt ms** | **14,680.1** | **14,452.7** | **−227.4 (−1.55%)** | |

- Writing rate is unchanged: 6,362 tokens at 285.8 tok/s base and 285.7 tok/s branch (−0.03%). No steady-state regression from the extra stream.
- Prompt total is 1.55% lower; because sampled coding answers differ between runs, treat this as a small positive signal, not a large speed claim.
- Logs: [base-coding.txt](base-coding.txt), [copies-coding.txt](copies-coding.txt), raw [base-coding.json](base-coding.json), [copies-coding.json](copies-coding.json), server logs [base-server.log](base-server.log), [copies-server.log](copies-server.log).
