# NemoChonk: split MX4C weight staging into 8-row halves on 0.6.6 (2026-12-29)

Base: upstream `v0.6.6` (`f23aa8b`). Only `kernels/gemm.h` changes; this evidence folder is added. The earlier 0.6.5 worktree also had a `draft_step` router/choice fusion, but its profile draft-head difference was about 0.9% (386.8 to 383.3 us per guess), too small to show end to end, so it is not ported to this branch.

## Change

In `gemm<..., MX4C>` (`kernels/gemm.h`):

- Before: one lane handled 8 columns x 16 rows of an MX4C weight block with `u32x2 v[8]` and `f16x8 e[16]`, then wrote the 16 rows (8 at `at` and 8 at `at + 64`) in one step.
- After: the loop counts each 16-row block as two 8-row halves (`q < NN / 16 * (KS / 8) * 2`, `hw = q & 1`). Each step loads one `u32` (8 rows) per column and unpacks `f16x8 e[8]`, then writes 4 rows at `at + hw * 4` and 4 at `+ 64`. The scale mapping selects the same `sv` bytes for each half.

The packed weight layout, tile layout and the f16 weights staged into each tile position are unchanged. All `any-test` error lines before the timing section are identical between base and branch for all five alternating pairs.

## PC and build

- AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), 8-core CPU with AVX2; other programs held 1.2-1.3 GiB of VRAM during the runs.
- Base: clean `v0.6.6` `f23aa8b` worktree (`/tmp/pyroclast-066-base`), binary SHA-256 `b8241be67bbf9a90af170db20ddd773c48608129139d93c94136ca0b7e24c09e`.
- Branch: `v0.6.6` plus the `kernels/gemm.h` change, binary SHA-256 `ac3aa9dfee0416e510c3ba8601807c24a2a4078d1f2fbfae89f999d9c6730ad6`.
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`.
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf`; draft: `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`.
- Fixed text: `docs/bench-results/2026-12-29-nemochonk-mx4c-066/long-text.txt` (1,783,728 bytes, SHA-256 `f3a65652db4defa0a225751583ca1c7f39da6ab47fdddd953b75d00a2df7c053`).

## Kernel microbenchmark (`any-test`, five alternating pairs)

Each pair ran base then branch back to back. Table entries are medians of five runs; ranges are in parentheses.

| MXFP4 kernels (us) | Base | Branch | Change |
|---|---:|---:|---:|
| first matrix, 1 token | 23.7 (23.6-23.8) | 23.6 (23.4-24.5) | -0.4% |
| first matrix, 4 tokens | 72.9 (72.3-74.4) | 73.7 (73.4-75.5) | +1.1% |
| second matrix, 1 token | 15.7 (15.5-15.8) | 15.6 (15.6-15.9) | -0.6% |
| second matrix, 4 tokens | 42.0 (41.8-42.1) | 42.1 (41.9-42.3) | +0.2% |
| 16 groups, first matrix | 110.1 (109.9-111.3) | 110.2 (109.0-111.1) | +0.1% |
| 16 groups, second matrix | 283.9 (283.3-285.0) | 257.5 (256.0-257.5) | -9.3% |
| wide, first matrix | 179.6 (177.9-180.6) | 179.9 (179.2-180.4) | +0.2% |
| wide, second matrix | 344.7 (343.3-345.6) | 296.9 (295.1-297.8) | -13.9% |

All 10 runs print `any-test: PASS`; all error/verification lines before the timing section are identical between base and branch. The affected second-matrix rows drop by 9.3% and 13.9%; the other rows stay within +/-1.1%.

## Fixed-text benchmark

Commands were run one process at a time in alternating order (`base`, `branch`, `branch`, `base`), with the same flags and `--rounds 2` each:

```
PYROCLAST_ROCM=/tmp/rocm-compat <binary> bench --model <model> --draft <draft> \
  --ctx 524288 --reserve 4 --text <long-text.txt> --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1
```

| Run | Build | 131K read | 256-token write | Tokens/pass | Log |
|---|---|---:|---:|---:|---|
| base-1, round 1 | Base `v0.6.6` | 32.220 s (4068 tok/s) | 178.7 tok/s | 2.55 | `bench-base.log` |
| base-1, round 2 | Base `v0.6.6` | 32.233 s (4066 tok/s) | 183.9 tok/s | 2.58 | `bench-base.log` |
| opt-1, round 1 | Branch | 31.392 s (4175 tok/s) | 180.0 tok/s | 2.55 | `bench-opt.log` |
| opt-1, round 2 | Branch | 31.376 s (4177 tok/s) | 194.4 tok/s | 2.74 | `bench-opt.log` |
| opt-2, round 1 | Branch | 31.373 s (4178 tok/s) | 180.9 tok/s | 2.55 | `bench-opt-2.log` |
| opt-2, round 2 | Branch | 31.352 s (4181 tok/s) | 186.3 tok/s | 2.60 | `bench-opt-2.log` |
| base-2, round 1 | Base `v0.6.6` | 32.559 s (4026 tok/s) | 180.1 tok/s | 2.52 | `bench-base-2.log` |
| base-2, round 2 | Base `v0.6.6` | 32.617 s (4018 tok/s) | 198.0 tok/s | 2.74 | `bench-base-2.log` |

Summary of all four read rounds per build:

| Build | Mean read | Median read | Mean tok/s | Median tok/s |
|---|---:|---:|---:|---:|
| Base `v0.6.6` | 32.407 s | 32.396 s | 4045 | 4046 |
| Branch | 31.373 s | 31.375 s | 4178 | 4178 |

Mean read time is 3.19% lower (median 3.15% lower); mean throughput is 3.29% higher (median 3.25% higher). Every branch round is faster than every base round (31.352-31.392 s against 32.220-32.617 s). Write throughput has the same mean in both builds (185.2 vs 185.4 tok/s) and varies with guesses per pass (2.52-2.74 tokens/pass), so this is not a decode speedup or regression claim.

## Tests

- Build passes with the two baseline warnings (`build-base.log`, `build-opt.log`).
- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo test --release --offline`: PASS, 268 passed, 0 failed, 19 ignored (`cargo-test.log`).
- `tiles-test`: PASS (`tiles-test.log`).
- `spill-test`: PASS for NemoChonk, Qwen4 f16/nvfp4/q4_0/int8 and Muse (`spill-test.log`).
- `iq-test`: PASS, including i-quant NemoChonk checks (`iq-test.log`).
- `kv-test`: PASS (`kv-test.log`).
- `check --text <long-text> --at 5000 --n 12 --park 0`: PASS on both base and branch (`check-fixed-base.log`, `check-fixed-opt.log`). Both have the same best token 12/12, tokens per pass 2..8 bit-identical to the last bit, 2048 chosen of 5012 positions matching a plain sort exactly, and matching drawing checks. Base KL mean 0.000212 / worst 0.000895; branch KL mean 0.000295 / worst 0.001365.
- `same --at 900,5000 --n 200 --park 0`: PASS (`same.log`). Temperatures 0, 0.7 and 1 at both prompts: control and guessed 200/200 identical in all six runs.

## Kernel resources

`resources.log` has `llvm-readelf --notes` extractions for `p_expert1`, `p_expert2`, `p_expert1_wide` and `p_expert2_wide` in the four NemoChonk kernel variants. The source staging loop now uses one `u32` and `f16x8 e[8]` instead of `u32x2 v[8]` and `f16x8 e[16]`. The compiled standard `p_expert2` and `p_expert2_wide` still hit the 256-VGPR cap with spills (wide VGPR spill count 244 to 211; normal 219 to 223), so the measured speedup above is the basis of this change, not a register-count claim.

Only gfx1100 (RX 7900 XTX) was run; Windows, RDNA 2 and RDNA 4 were not tested. The `Warning: Resource leak detected by SharedSignalPool` line at the end of GPU test logs is also present in the upstream baseline.

## Log files

- `resources.log`: spill/resource notes for the changed expert kernels.
- `long-text.txt`: fixed benchmark/check input text.
- `any-test/summary.txt` and `any-test/base-0..4.log`, `any-test/opt-0..4.log`: alternating kernel microbenchmark logs.
- `bench-base.log`, `bench-base-2.log`, `bench-opt.log`, `bench-opt-2.log`: fixed-text benchmark runs above.
- `tiles-test.log`, `spill-test.log`, `iq-test.log`, `kv-test.log`: kernel tests.
- `check-fixed-base.log`, `check-fixed-opt.log`, `same.log`: model checks.
- `cargo-test.log`: full unit test run.
- `build-base.log`, `build-opt.log`: release builds.
- `commands.txt`: exact commands, paths and binary hashes.
