# PR #90 on upstream 0.6.4: rebase checks and upstream overlap

29 December 2026. Branch of PR #90 rebased onto upstream `main` `7c87ef6` (Pyroclast 0.6.4) from the prior 0.6.3 rebase `1c9a861`. Conflicts in `src/engine.rs` and `src/server.rs` kept both 0.6.4 and PR #90 code: 0.6.4's `Habit`/`Notes` support, `learnt` `/stats` field and SSD expert loading together with the PR's `CacheDiag`, `stall` telemetry and Muse changes.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time. Binary SHA-256: `f11b061fdc722503cfaf248bcb15b54c1adcd7f633c2f0fa9f9f2e0d623cb2cf`.

## Upstream overlap check

Upstream 0.6.4 (`7c87ef6`) does not already contain the PR's changes:

- `CHANGELOG.md` for 0.6.4 has no Muse short-prompt, attention-output split, LoRA, park, picture-reader or stall-telemetry entry.
- `FA_SPLIT` is 8 in 0.6.4 (not the PR's 32); there is no `pmul_body`, `SMALL_REST`, `small_cuts`, `CacheDiag`, `src/stall.rs`, `m_lora_a`/`m_lora_b`, `muse-ora` alias or `--lora`/`--lora-scale` option.
- The maintainer comment on PR #90 (2026-12-29) says two parts, short prompts and the split attention output while writing, are planned for 0.6.5, which is not on `main` yet. `FA_SPLIT 32` and two-step-ahead fetching were tried and not retained upstream.

## Build and unit tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 warnings. [build.txt](build.txt)
- `cargo test --release --offline`: **259 passed, 0 failed, 18 ignored**. [cargo-test.txt](cargo-test.txt)

## Kernel spills

`kernels/muse.cpp` compiled for gfx1030, gfx1100 and gfx1200 with the same clang flags as `build.rs`, comparing the pure 0.6.4 baseline (`7c87ef6` kernels, including its own `sample.h`) with the merged tree. [spills.txt](spills.txt)

- New kernels `m_lora_a` and `m_lora_b`: **0 spills on all three chips**.
- `s_pick`: `.vgpr_spill_count: 0` in the built gfx1100 Muse, NemoChonk and Qwen4 objects.
- gfx1100 merged: no new nonzero spill kernel; baseline's `p_mul_q8_tall` spill (83) is gone.
- gfx1030 merged: max is 82 as before; changed prompt kernels have small nonzero counts (`p_mul_k6` 5 to 7, `p_mul_k4` 1 to 3, `p_ffn1` 1 to 2, `p_mul_q8` 1 to 2). gfx1200: 0 spills.

## Model checks

Model files: `models/Muse-Glimmer-1.5-30B-INT4/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, its `dflash-*.gguf` draft, `Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.gguf`; server check used `models/Muse-Glimmer-1.5-30B-Ora-3.1bpw/Muse-Glimmer-1.5-30B-Ora-3.1bpw.gguf` with the same draft and LoRA.

- `check --model ...INT4... --lora ...rank16... --lora-scale 1 --ctx 16384 --reserve 3 --at 1 --n 1`: exit 0; weights loaded in 32.7 s (15.90 GiB VRAM), LoRA rank 16 scale 1.00, ready in 33.9 s with 16.71 GiB VRAM in all; position 1 mean KL 0.000001, worst KL 0.000001, same best token 1/1; tokens per pass 2 to 16 identical to the last bit; chat to file and back 16,383 tokens with 3 checkpoints (567.5 MiB), every bit the same. [muse-check.txt](muse-check.txt)
- `same --model ...INT4... --lora ...rank16... --lora-scale 1 --ctx 16384 --reserve 3 --at 900,5000 --n 200`: exit 0; **200/200 identical** control and guessed text at temperatures 0, 0.7 and 1.0 for both prompts (six rows, hashes and pass counts in the log). [muse-same.txt](muse-same.txt)
- Server test with `serve --model ...Ora... --lora ...rank16... --lora-scale 1 --ctx 262144 --reserve 3 --port 8083,8082` and `python3 tools/server_test.py`: exit 0, **ALL CHECKS PASSED**. Startup: weights loaded in 23.7 s (11.34 GiB VRAM), LoRA rank 16 scale 1.00, ready in 24.7 s with 15.19 GiB VRAM in all, vision true. Includes `context grows while writing` (3,645 to 4,145 tokens), chat switching (8,886 and 8,855 of 8,887 tokens reused, ready in 389 ms), restored chat code 13752 and the picture checks. [server-test.txt](server-test.txt), [server log](server-test-server.txt)

No speed benchmark and no NemoChonk or Qwen4 runtime check were run on 0.6.4; the PR's measured speed results remain the earlier 0.6.24 logs, and the shared engine is covered by unit tests and the Muse runs above. `check` and `same` printed the existing `SharedSignalPool` leak warning on exit with exit code 0.
