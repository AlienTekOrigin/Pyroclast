# NemoChonk: split MX4C weight staging into 8-row halves on 0.6.8 (2026-12-29)

Base: upstream `v0.6.8` (`b49d6d9`). The only production-code change is in `kernels/gemm.h`; this new evidence folder is added, and the earlier 0.6.6 evidence folder from this branch is kept as historical ([2026-12-29-nemochonk-mx4c-066](../2026-12-29-nemochonk-mx4c-066/README.md)). The 0.6.8 changes in the same file (the `lead` and `mmul_led` prompt path) are unchanged.

## Change

In `gemm<..., MX4C>` (`kernels/gemm.h`):

- Before: one lane handled 8 columns x 16 rows of an MX4C weight block with `u32x2 v[8]` and `f16x8 e[16]`, then wrote the 16 rows (8 at `at` and 8 at `at + 64`) in one step.
- After: the loop counts each 16-row block as two 8-row halves (`q < NN / 16 * (KS / 8) * 2`, `hw = q & 1`). Each step loads one `u32` (8 rows) per column and unpacks `f16x8 e[8]`, then writes 4 rows at `at + hw * 4` and 4 at `+ 64`. The scale mapping selects the same `sv` bytes for each half.

The packed weight layout, tile layout and the f16 weights staged into each tile position are unchanged. All `any-test` error lines before the timing section are identical between base and branch for all five alternating pairs.

## PC and build

- AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), 8-core CPU with AVX2; other programs held 1.4-1.6 GiB of VRAM during the runs.
- Base: clean `v0.6.8` `b49d6d9` worktree (`/home/nicky/Desktop/LocalAI/Pyroclast-068`), binary SHA-256 `88a597f1c2701844690da042e542245e4f61704a85a6cbbf27bfcac9923da6bf`.
- Branch: `v0.6.8` plus the `kernels/gemm.h` change, binary SHA-256 `858b318ec13755ca29db99bb6ec2b8de9e491ebf4daaa9567f2c56c2e54b3648`.
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`.
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf`; draft: `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`.
- Fixed text: `docs/bench-results/2026-12-29-nemochonk-mx4c-066/long-text.txt` (same file as the 0.6.6 run; 1,783,728 bytes, SHA-256 `f3a65652db4defa0a225751583ca1c7f39da6ab47fdddd953b75d00a2df7c053`).

## Kernel microbenchmark (`any-test`, five alternating pairs)

Each pair ran base then branch back to back. Table entries are medians of five runs; ranges are in parentheses.

| MXFP4 kernels (us) | Base | Branch | Change |
|---|---:|---:|---:|
| first matrix, 1 token | 23.9 (23.6-24.6) | 23.6 (23.5-24.6) | -1.3% |
| first matrix, 4 tokens | 73.6 (72.0-74.5) | 73.5 (72.2-73.8) | -0.1% |
| second matrix, 1 token | 15.5 (15.5-15.7) | 15.7 (15.6-16.0) | +1.3% |
| second matrix, 4 tokens | 41.9 (41.0-42.7) | 42.0 (41.2-42.2) | +0.2% |
| 16 groups, first matrix | 110.3 (109.7-111.2) | 110.9 (110.0-111.7) | +0.5% |
| 16 groups, second matrix | 283.4 (282.5-284.8) | 257.7 (256.8-260.0) | -9.1% |
| wide, first matrix | 179.7 (178.5-180.9) | 179.7 (178.8-179.9) | +0.0% |
| wide, second matrix | 344.8 (343.4-345.6) | 296.2 (294.3-297.0) | -14.1% |

All 10 runs print `any-test: PASS`; all error/verification lines before the timing section are identical between base and branch. The affected second-matrix rows drop by 9.1% and 14.1%; the other rows stay within +/-1.3%.

## Fixed-text benchmark

Commands were run one process at a time in alternating order (`base`, `branch`, `branch`, `base`), with the same flags and `--rounds 2` each:

```
PYROCLAST_ROCM=/tmp/rocm-compat <binary> bench --model <model> --draft <draft> \
  --ctx 524288 --reserve 4 --text <long-text.txt> --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1
```

| Run | Build | 131K read | 256-token write | Tokens/pass | Log |
|---|---|---:|---:|---:|---|
| base-1, round 1 | Base `v0.6.8` | 32.504 s (4032 tok/s) | 180.3 tok/s | 2.55 | `bench-base.log` |
| base-1, round 2 | Base `v0.6.8` | 32.552 s (4027 tok/s) | 189.0 tok/s | 2.63 | `bench-base.log` |
| opt-1, round 1 | Branch | 31.663 s (4140 tok/s) | 184.5 tok/s | 2.60 | `bench-opt.log` |
| opt-1, round 2 | Branch | 31.679 s (4137 tok/s) | 187.0 tok/s | 2.60 | `bench-opt.log` |
| opt-2, round 1 | Branch | 31.664 s (4139 tok/s) | 180.2 tok/s | 2.55 | `bench-opt-2.log` |
| opt-2, round 2 | Branch | 31.701 s (4135 tok/s) | 188.5 tok/s | 2.60 | `bench-opt-2.log` |
| base-2, round 1 | Base `v0.6.8` | 32.572 s (4024 tok/s) | 176.9 tok/s | 2.50 | `bench-base-2.log` |
| base-2, round 2 | Base `v0.6.8` | 32.610 s (4019 tok/s) | 189.4 tok/s | 2.63 | `bench-base-2.log` |

Summary of all four read rounds per build:

| Build | Mean read | Median read | Mean tok/s | Median tok/s |
|---|---:|---:|---:|---:|
| Base `v0.6.8` | 32.560 s | 32.562 s | 4026 | 4026 |
| Branch | 31.677 s | 31.672 s | 4138 | 4138 |

Mean read time is 2.71% lower (median 2.73% lower); mean throughput is 2.79% higher (median 2.79% higher). Every branch round is faster than every base round (31.663-31.701 s against 32.504-32.610 s). Write throughput has nearly the same mean in both builds (183.9 vs 185.1 tok/s) and varies with guesses per pass (2.55-2.60 branch against 2.50-2.63 base), so this is not a decode speedup or regression claim.

## Tests

- Build passes with the two baseline warnings (`build-base.log`, `build-opt.log`).
- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo test --release --offline`: PASS, 284 passed, 0 failed, 20 ignored (`cargo-test.log`).
- `tiles-test`: PASS (`tiles-test.log`).
- `spill-test`: PASS for NemoChonk, Qwen4 f16/nvfp4/q4_0/int8 and Muse (`spill-test.log`).
- `iq-test`: PASS, including i-quant NemoChonk checks (`iq-test.log`).
- `kv-test`: PASS (`kv-test.log`).
- `check --text <long-text> --at 5000 --n 12 --park 0`: PASS on both base and branch (`check-fixed-base.log`, `check-fixed-opt.log`). Both have the same best token 12/12, tokens per pass 2..8 bit-identical to the last bit, 2048 chosen of 5012 positions matching a plain sort exactly, and matching drawing checks. Base KL mean 0.000075 / worst 0.000416; branch KL mean 0.000188 / worst 0.001173.
- `same --at 900,5000 --n 200 --park 0`: PASS (`same.log`). Temperatures 0, 0.7 and 1 at both prompts: control and guessed 200/200 identical in all six runs.

## Kernel resources

`resources.log` has `llvm-readelf --notes` extractions for `p_expert1`, `p_expert2`, `p_expert1_wide` and `p_expert2_wide` in the four NemoChonk kernel variants. The source staging loop now uses one `u32` and `f16x8 e[8]` instead of `u32x2 v[8]` and `f16x8 e[16]`. The compiled standard `p_expert2` and `p_expert2_wide` still hit the 256-VGPR cap with spills (wide VGPR spill count 244 to 211; normal 219 to 223), so the measured speedup above is the basis of this change, not a register-count claim.

Only gfx1100 (RX 7900 XTX) was run; Windows, RDNA 2 and RDNA 4 were not tested. The `Warning: Resource leak detected by SharedSignalPool` line at the end of GPU test logs is also present in the upstream baseline.

## Log files

- `resources.log`: spill/resource notes for the changed expert kernels.
- `any-test/summary.txt` and `any-test/base-0..4.log`, `any-test/opt-0..4.log`: alternating kernel microbenchmark logs.
- `bench-base.log`, `bench-base-2.log`, `bench-opt.log`, `bench-opt-2.log`: fixed-text benchmark runs above.
- `tiles-test.log`, `spill-test.log`, `iq-test.log`, `kv-test.log`: kernel tests.
- `check-fixed-base.log`, `check-fixed-opt.log`, `same.log`: model checks.
- `cargo-test.log`: full unit test run.
- `build-base.log`, `build-opt.log`: release builds.
- `commands.txt`: exact commands, paths and binary hashes.
- The fixed text is shared with the 0.6.6 run: `../2026-12-29-nemochonk-mx4c-066/long-text.txt`.
