# NemoChonk lossless prefill/decode optimizations on 0.6.5 (2026-12-29)

PR #136 updated to upstream `main` `ef7dcf3` (`v0.6.5`). The `src/nemochonk/graph.rs` conflict with #132 was resolved by dropping the old prompt-only `p_attn_val` kernel: 0.6.5's four-group `a_val` from #132 replaces it (43 VGPR, 34 SGPR, 0 spills against 192 VGPR, 107 SGPR and 30 SGPR spills for 0.6.4's `a_val`). The remaining changes are:

- `kernels/idxtiles.h`, `src/nemochonk/graph.rs`: `p_idx_tiles` and `p_idx_tiles_l` use groups of 256 threads. Each group stages 32 tokens x 4 heads x 128 dims of f16 queries in 32 KiB of LDS and processes 256 keys in two passes, with two 16-token subtiles per wave. The per-head `mmul` and head-weight accumulation order stay the same.
- `kernels/sample.h`: `t_row` builds `gt`/`eq` bitmasks in registers during the count pass when a thread's run is at most 512 values (n <= 131072), and emits indices from the bitmasks. Output stays sorted by index with ties to the lower index; larger rows use the original path.
- `src/nemochonk/graph.rs`: `search_keys(n, t)` caps indexer key groups by the token batch for long rows: 32 keys/group for `t <= 1`, 64 for `t <= 4`, 128 for `t >= 5` (short rows keep the 16-key minimum). Each score depends only on its key.
- `kernels/nemochonk.cpp`, `src/nemochonk/graph.rs`: standard Q8_0 `p_gemm` and `p_gemm_act` use WG256, TW=4, NW=2, P=4, Q=4, KS=32 (256 tokens x 128 rows per group); `gemm_tiles` picks the grid order. ANY/IQ shapes are unchanged. The earlier 128-token tile is kept as `p_gemm_ref`/`p_gemm_ref_act` for the byte-exact test in `spill-test`.
- `src/probe.rs`: update the `p_gemm` probe geometry to the new standard 256-thread, 256-token x 128-row tile and pass the complete 8-field `GemmArgs` (`rows = 0`).

## PC and build

- AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), 8-core CPU with AVX2; other programs held 1.2-1.7 GiB of VRAM during the runs.
- Upstream baseline: `ef7dcf3` (`v0.6.5`), built in a separate clean worktree (`Pyroclast-065`), binary SHA-256 `c61ed3946760bf71a114f7594013caca8999e0612b6a50e888efb6842ffeb7ab`.
- Patched tree: `v0.6.5` plus the five files above. The engine test and benchmark logs were recorded with binary SHA-256 `1eca66179c7dafb32aa418ddc7448f48555c7eff061959b9d22d47f3d6a61d94` (before the `probe.rs`-only fix). The final commit with the `probe.rs` fix built to binary SHA-256 `3413b6dda117fe3d2e7078e5c1736325a7306e0a9d524a0ef0341509ab1e2df3`; `cargo test`, `probe` and the server health check were run on that final binary. `probe.rs` affects only the `probe` command.
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`.
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf`; draft: `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`.
- Fixed text: `docs/bench-results/2026-12-29-nemochonk-opt-065/long-text.txt` in this evidence folder (1,783,728 bytes, SHA-256 `f3a65652db4defa0a225751583ca1c7f39da6ab47fdddd953b75d00a2df7c053`).

## Kernel resources (`llvm-readelf --notes`)

`nemochonk-gfx1100.co` standard Q8_0 kernels changed or added here all have 0 VGPR and 0 SGPR spills and `private_segment_fixed_size = 0`:

| Kernel | VGPR | SGPR | VGPR spills | SGPR spills |
|---|---:|---:|---:|---:|
| `p_idx_tiles` / `p_idx_tiles_l` | 230 | 24 / 25 | 0 | 0 |
| `t_row` | 99 | 22 | 0 | 0 |
| `p_gemm` / `p_gemm_act` | 227 | 26 | 0 | 0 |
| `p_gemm_ref` / `p_gemm_ref_act` | 232 | 28 | 0 | 0 |
| `a_val` (existing 0.6.5, replaces `p_attn_val`) | 43 | 34 | 0 | 0 |

`p_attn_val` is not present in this build. `a_val` has the same 43 VGPR / 34 SGPR / 0 spills in the standard, ANY and IQ builds. `p_idx_tiles`, `p_idx_tiles_l` and `t_row` have 0 spills in the ANY build too. ANY `p_gemm` uses 207 VGPR, 67 SGPR and 0 spills; IQ `p_gemm` uses 256 VGPR, 43 SGPR and keeps its pre-existing 6 VGPR spills from upstream 0.6.5. `resources.log` has the full extraction for the standard, ANY and IQ NemoChonk builds and for the shared top-row kernels in Qwen4, DeepSeek and Muse variants.

## Fixed-text benchmark

Commands, run back to back with the same text and flags in both orders (`--rounds 2` each):

```
PYROCLAST_ROCM=/tmp/rocm-compat <binary> bench --model <model> --draft <draft> \
  --ctx 524288 --reserve 4 --text <long-text.txt> --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1
```

| Run | Build | 131K read | 256-token write | Tokens/pass | Log |
|---|---|---:|---:|---:|---|
| A, round 1 | Upstream `v0.6.5` | 34.129 s (3841 tok/s) | 176.4 tok/s | 2.55 | `bench-base.log` |
| A, round 2 | Upstream `v0.6.5` | 32.811 s (3995 tok/s) | 180.6 tok/s | 2.58 | `bench-base.log` |
| A, round 1 | Patched | 32.619 s (4018 tok/s) | 173.3 tok/s | 2.58 | `bench-opt.log` |
| A, round 2 | Patched | 32.642 s (4015 tok/s) | 197.9 tok/s | 2.80 | `bench-opt.log` |
| B, round 1 | Patched | 31.959 s (4101 tok/s) | 182.8 tok/s | 2.58 | `bench-opt-2.log` |
| B, round 2 | Patched | 31.935 s (4104 tok/s) | 196.4 tok/s | 2.74 | `bench-opt-2.log` |
| B, round 1 | Upstream `v0.6.5` | 32.161 s (4075 tok/s) | 182.9 tok/s | 2.58 | `bench-base-2.log` |
| B, round 2 | Upstream `v0.6.5` | 32.222 s (4068 tok/s) | 188.0 tok/s | 2.60 | `bench-base-2.log` |

Summary of all four read rounds per build:

| Build | Mean read | Median read | Mean tok/s |
|---|---:|---:|---:|
| Upstream `v0.6.5` | 32.831 s | 32.517 s | 3995 |
| Patched | 32.289 s | 32.289 s | 4060 |

The mean read time is 1.65% lower and the median is 0.70% lower (median tok/s +0.71%). The base mean includes one slower first round (34.129 s); the other base rounds are 32.161-32.811 s, so the steady difference is small and run noise is comparable. Write throughput and tokens per pass vary between runs (guesses differ), so this is not a decode speedup or regression claim. Kernel microbenchmarks isolate the search and top-2048 changes below.

## Kernel microbenchmark (`tiles-test`)

Selected rows from `tiles-test-base.log` and `tiles-test.log`; all lists are identical to the reference kernels:

| Case | Upstream `v0.6.5` | Patched |
|---|---:|---:|
| search in 262144, 128 tokens, every 16th: scores | 0.994 ms | 0.855 ms |
| search in 262144, 64 tokens, every 16th: scores | 0.354 ms | 0.268 ms |
| search in 131072, 128 tokens, every 16th: scores | 0.328 ms | 0.293 ms |
| search in 131072, 128 tokens, every 8th: scores | 0.332 ms | 0.255 ms |
| best 2048 of 131072, 64 rows (one launch) | 0.261 ms | 0.235 ms |
| best 2048 of 32768, 128 rows (one launch) | 0.154 ms | 0.137 ms |

`p_gemm`/`p_gemm_act` are checked byte-for-byte against `p_gemm_ref`/`p_gemm_ref_act` on full and partial tiles in both grid orders in `spill-test`; no isolated speed claim is made for that tile change.

## Tests

- Build passes with the two baseline warnings (`build.txt`).
- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo test --release --offline`: PASS, 263 passed, 0 failed, 19 ignored (`cargo-test.log`, rerun on the final binary).
- `probe`: PASS on the final binary (`probe.log`); the two `p_gemm` rows complete at K 3072/N 18432 and K 4096/N 3072 with the new 256-thread, 256-token geometry and 8-field argument block.
- `spill-test`: PASS for NemoChonk, Qwen4 f16/nvfp4/q4_0/int8 and Muse (`spill-test.log`). Includes `p_idx_tiles` against `p_idx_tiles_s`, 32/64/128-key indexer checks for batches 1..8, and `p_gemm`/`p_gemm_act` against the 128-token reference kernels. The old `p_attn_val` comparison test was removed with the kernel.
- `tiles-test`: PASS (`tiles-test.log`).
- `kv-test`: PASS (`kv-test.log`).
- `check` on the built-in sample with default settings for both builds (no `--park`; chat round-trip runs): PASS, exit 0 (`check.log` branch, `check-base.log` base). Both have 11/12 best token at position 1 and 12/12 at positions 60, 1500, 2040, 2200 and 3000. At position 5000 the branch has 11/12 (mean KL 1e-6, worst 3e-6) and the base has 12/12 (mean KL 1e-6, worst 8e-6). Tokens per pass 2..8 are bit-identical at every position on both builds; indexer lists of 2048 chosen positions match a plain sort exactly through 5012 positions; drawing checks match; 21,100-token chat round-trip is bit-identical.
- `check --text <long-text> --at 5000 --n 12 --park 0` on the fixed text in this folder: PASS on both builds (`check-fixed-base.log`, `check-fixed-opt.log`), best token 12/12 on both; base KL mean 5.9e-5 / worst 3.6e-4, patched KL mean 3.0e-5 / worst 2.1e-4; tokens per pass 2..8 bit-identical on both; 2048 chosen of 5012 positions match a plain sort exactly.
- `check --at 40000 --n 8 --park 0`: PASS (`check-long.log`). Best token 8/8; tokens per pass 2..8 bit-identical; 2048 chosen of 40008 positions match a plain sort exactly; exercises the adaptive 32/64/128-key search branches.
- `PYROCLAST_PROMPT=exact check --at 300 --n 4 --park 0`: PASS (`check-exact.log`): best token 4/4, tokens per pass 2..8 bit-identical, drawing checks match.
- `same --at 900,5000 --n 200 --park 0`: PASS (`same.log`). Temperatures 0, 0.7 and 1 at both prompts: control and guessed 200/200 identical in all six runs.
- `python3 tools/server_test.py` against `serve --model <model> --draft <draft> --ctx 524288 --reserve 4 --park 8`: PASS, ALL CHECKS PASSED, 44 checks (`server-test.log`). The five picture checks did not run because the server's `/health` response reports `"vision":false` (`server-health.log`, captured on the final binary: no compatible NemoChonk picture reader file was found); the `damaged pictures and links` check ran and passed.

Only gfx1100 (RX 7900 XTX) was run; Windows, RDNA 2 and RDNA 4 were not tested.

The `Warning: Resource leak detected by SharedSignalPool` line at the end of GPU test logs is also present in the upstream baseline log (`tiles-test-base.log`).

## Log files

- `resources.log`: spill/resource notes for the changed kernels.
- `long-text.txt`: fixed benchmark/check input text.
- `bench-base.log`, `bench-opt.log`, `bench-opt-2.log`, `bench-base-2.log`: fixed-text benchmark runs above.
- `tiles-test-base.log`, `tiles-test.log`: kernel microbenchmarks above.
- `spill-test.log`, `kv-test.log`: kernel tests.
- `check.log`, `check-base.log`, `check-fixed-base.log`, `check-fixed-opt.log`, `check-long.log`, `check-exact.log`, `same.log`: model checks.
- `cargo-test.log`: full unit test run on the final binary.
- `probe.log`: final-binary `probe` run.
- `server-test.log`, `server.log`: server test suite and server output against the patched v0.6.5 server.
- `server-health.log`: `/health` response from the final binary showing `"vision":false`.
