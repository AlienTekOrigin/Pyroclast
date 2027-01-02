# NemoChonk prefill: shared decay table and hoisted wide expert epilogues on 0.7.7 (2027-01-02)

Base for this PR: upstream `origin/main` `ef1012b` (v0.7.8). Measurements below were made on `82942e4` (v0.7.7); the diff `82942e4..ef1012b` touches only `CHANGELOG.md`, `Cargo.lock`, `Cargo.toml`, `README.md`, `docs/benchmarks/versions.md`, `src/deepseek/test.rs`, `src/gemma/dense/engine.rs` and `src/muse/engine.rs`, with no kernel or NemoChonk source changes, and `candidate.diff` applies cleanly to `ef1012b`. Only `kernels/nemochonk.cpp` changes; this evidence folder is added. The same patch was measured on 0.7.6 (`../2026-12-31-nemochonk-prefill-58/`, +0.84% vs clean base there; 0.7.6 ABBA re-check in `../2027-01-02-nemochonk-prefill-prs/` was +0.42%, 8/8 paired readings faster).

Measured on 2 January 2027. One Pyroclast process ran at a time, server stopped during gates and benchmark.

## Change

Same as prefill-58, rebased onto 0.7.7 (0.7.7 only moved `v_gemm_q8` from `nemochonk.cpp` into `eyesq8.h`; the patch applies cleanly):

1. **`p_gdp_blocks`: one shared LDS table for the decay exponentials.** The 64 threads build a 16 x 16 table `eg[row][col] = exp(g[row] - g[col])` once (four values per thread), then one barrier; `put_a`, `put_p` and the output row read `eg` instead of calling `__ocml_exp_f32` per tile entry. `exp` operands and output values are unchanged.
2. **`p_expert1_wide`, `p_expert2_wide`: hoisted epilogues.** The lane's base output column is computed once and stored with constant-stride row writes instead of `gemm_out` per-entry address arithmetic. The `t < g.cnt` guards are kept; stored values and layout are the same.

No precision, approximation or expert selection changes; no other kernel changed.

## Setup and environment

- AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB RAM, Ubuntu, Linux 7.0.0-56-generic, Ubuntu clang 21.1.8, rustc/cargo 1.100.0 (`environment.txt`).
- Build: `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 PYROCLAST_KERNELS=<21 variants, all except hy4> CARGO_TARGET_DIR=... cargo build --release --offline` (`build-base.log`, `build-C.log`). Binary SHA-256: base `9512125e...33c9`, candidate `98d480e8...ed4b` (`environment.txt`).
- Local note: bundled clang 21.1.8 cannot compile new 0.7.7 `kernels/hy4.cpp` (`error: branch size exceeds simm16`). All 21 other kernel variants (including all NemoChonk variants) were built. Upstream/CI uses ROCm 10.2 (clang 24). `hy4` is not part of this change.
- Model and draft as in `commands.txt`; fixed text sha256 `5c211268...26b4`; `fixed-5000.ids` sha256 `3884ae13...a1c7`.
- Base binary was built from clean `82942e4` with the same flags.

## Kernel resources and disassembly

`llvm-readelf --notes` of the `.co` files (`nemochonk-notes-{base,cand}.txt`, summary `kernel-notes-disasm.txt`):

| kernel (gfx1100) | base VGPR/spill/private | candidate VGPR/spill/private |
|---|---|---|
| `p_gdp_blocks` | 244/0/0 | 247/0/0 |
| `p_expert1_wide` | 235/0/0 | 234/0/0 |
| `p_expert2_wide` | 255/0/0 | 254/0/0 |

All three have zero spills and zero private bytes. Normalized disassembly on gfx1100 and gfx1201 differs only in these 3 kernels. On gfx1030 those 3 differ in resources and 13 more kernels differ only in the PC-relative constant-addressing addend (`s_add_u32 sN,sN,0xfff...`) shifted by the changed code size; their instruction streams are identical.

## Correctness gates (all pass on 0.7.7 candidate)

- `cargo test --release --offline`: **519 passed, 0 failed, 41 ignored** (`cargo-test.log`).
- GPU tests (`gates-gpu.log`): `tiles-test` PASS; `spill-test` PASS (NemoChonk, Qwen4 f16/nvfp4/q4_0/int8, Muse); `kv-test` PASS; `search-test` PASS (6 lengths); `any-test` PASS.
- `check --at 5000 --n 12 --park 0` (`check.log`): same best token 12/12; identical to the last bit for 2..8 tokens/pass; indexer matches exact sort; sampler/fault/state checks pass.
- `same --at 900 --n 200` (`same.log`): temperatures 0, 0.7 and 1, control 200/200 and guessed 200/200 identical.
- `serve --port 8083,8082` + `tools/server_test.py` (`server.log`, `server-test.log`): **49 ok, 0 FAILED, ALL CHECKS PASSED**, exit 0.
- Logits (`--prefill-cpu-cost 1000 --mode prefill`, 5,000 rows, outputs on real disk, not tmpfs):
  - wide chunk 32768: candidate = base = `b93b9cd517ecd72eab058954bc5a4f61e2ee8e53a346488884a7ff7f1714684f` (byte-identical; also the 0.7.6 value).
  - normal chunk 2048: clean-memory candidate = base = `6f4abacbf4b007faa642afb9758a1d93adcffd1481cd94598c3acb423408aef2` (`logits-sha256.txt`).
  - Note: the first candidate chunk-2048 run ran while old `/tmp` (RAM-backed) dumps still filled RAM: only 41.2 GiB page-locked and 1,728 experts stayed VRAM-only (704 normally). That run gave `46232edb...` (`logits-normal-cand.log`). A clean rerun gave the base hash (`logits-normal-cand-rerun.log`). Chunk 2048 vs 32768 also differs on clean base, from non-expert chunk-boundary numerics.
- Not tested: no independent kernel-level bit test of mixed partial `cnt`; only gfx1100 was run; Windows not tested.

## Interleaved fixed-text ABBA benchmark

Command (same as `commands.txt`): `PYROCLAST_STAMPS=1 <bin> bench ... --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1`.

Two independent ABBA sequences (`ab-order.log`; logs `bench-s1-*.log`, `bench-s2-*.log`; full analysis `analysis.txt`):

| sequence | run | round 1 tok/s | round 2 tok/s | decode tok/s (round 1, 2) |
|---|---|---:|---:|---|
| 1 | base1 | 5023 | 5000 | 209.2, 187.0 |
| 1 | cand1 | 5034 | 5010 | 205.1, 188.3 |
| 1 | cand2 | 5032 | 5006 | 205.9, 187.1 |
| 1 | base2 | 5007 | 4983 | 205.0, 185.9 |
| 2 | base1 | 5009 | 4987 | 205.4, 185.0 |
| 2 | cand1 | 5037 | 5011 | 203.9, 190.0 |
| 2 | cand2 | 5092 | 5073 | 203.0, 187.3 |
| 2 | base2 | 5009 | 4982 | 202.4, 183.3 |

- Sequence 1: base mean 5003.25, candidate 5020.50 (**+17.25, +0.34%**).
- Sequence 2: base mean 4996.75, candidate 5053.25 (**+56.50, +1.13%**).
- Combined (8 readings each): base 5000.00, candidate 5036.88 (**+36.88 tok/s, +0.74%**). Candidate is faster in **8 of 8 paired readings** (deltas +11, +25, +10, +23, +28, +83, +24, +91 tok/s), and in all 4 round means of both sequences.
- Decode: last decode base 185.30 vs candidate 188.18 tok/s (+1.55%); mean decode base 195.40 vs 196.32 (+0.47%). No regression.
- GPU stamps (mean ms per prompt chunk): `linear attention, recurrence` 352.01 -> 345.76 (-6.25 ms, -1.77%); `experts in VRAM` 865.10 -> 848.05 (-17.06, -1.97%); `streamed experts` 795.53 -> 779.29 (-16.24, -2.04%); VRAM+streamed together 1660.63 -> 1627.34 (-33.29 ms, -2.00%). Other stamps are flat (within 1%).
- Same patch on 0.7.6 (separate evidence folder `../2027-01-02-nemochonk-prefill-prs/`): +0.42% combined, 8/8 paired readings faster.

## Pipeline note (RAM / tmpfs)

The previous interrupted run wrote four 5 GB logits dumps into `/tmp`, which is RAM-backed (tmpfs) on this machine, and pushed ~17 GB into RAM. This run wrote logits outputs to `/home/nicky/Desktop/LocalAI/bench-work/logits` on the real disk, one file at a time, and deleted it after hashing (`tmpfs-samples.txt`: tmpfs used stayed at its 3.0 GiB baseline from an unrelated pre-existing `/tmp/opencode`, never rose during gates/bench). After the run, used memory is 4.2 GiB, shared 132 MiB, available 56 GiB; no logits dumps remain in `/tmp` or the disk work folder.

## Files

`candidate.diff`, `environment.txt`, `build-{base,C}.log`, `cargo-test.log`, `gates-gpu.log`, `check.log`, `same.log`, `server.log`, `server-test.log`, `logits-*.log`, `logits-sha256.txt`, `kernel-notes-disasm.txt`, `nemochonk-notes-{base,cand}.txt`, `ab-order.log`, `bench-s*.log`, `analysis.txt`, `tmpfs-samples.txt`, `fixed-5000.ids`, `commands.txt`.
