# NemoChonk decode: longer expert-cache memory default for NemoChonk on 0.7.8 (2027-01-02)

Base for the PR: latest upstream `origin/main` `4f295d6` (0.7.8 plus a Docker docs commit; `src/` is identical to `ef1012b`). The diff is one line in `src/main.rs` plus this evidence folder. The default `--memory` for NemoChonk changes from 160 to 640 tokens; every other model stays at 160, and an explicit `--memory` still overrides it.

Measurements below used a base binary built from 0.7.8 with the open PR #263 patch C (`kernels/nemochonk.cpp`: prefill kernels only; decode kernels unchanged). Both ABBA arms contain C, so the table isolates the one-line default change. The change does not touch prefill: `opt.memory` is read only by the decode service thread and by `drafted()`; `experts()` in the prompt path uses its own fixed 160 constants. Measured prefill difference is run scatter (-0.28% combined, -0.63% / +0.07% per sequence), not an effect of the change.

## Decode bound research (why this pool and this lever)

Stamps on 0.7.7+C with the fixed metric (`--pp 131072 --tg 256 --rounds 1`, `research/A-timeline.log`): decode 204.4 tok/s, 73.4% in VRAM, 74.5 cold expert-token pairs per token, CPU answer 4.24 ms/token, 7.29 tokens/pass, 256 swaps. Timeline: CPU answer sums ~29 ms/pass, inter-layer gap ~32 ms/pass, GPU reads 0.00 experts/layer from RAM and CPU computes 19.92 cold pairs/layer. Decode per pass is bounded by the CPU service of cold (not in VRAM) experts; the GPU waits for CPU replies.

- `--reserve 2` (`C-res2.log`): +4.3% VRAM slots -> cold 74.5 -> 61.7 (-17%), CPU 4.24 -> 3.52 ms (-17%), decode 204.4 -> 236.9 tok/s (+15.9%). Routed GPU time is unchanged (1623 vs 1620 ms/chunk), so miss rate is the lever at fixed reserve 4.
- `--threads 16` (`F-threads16.log`): decode 71.2 tok/s, CPU 13.15 ms; extra unpinned threads break the two-cache-side task ordering. Dead end.
- `--memory` screens (`E-mem640/2048/80`, `H-mem80`): 640 was the only positive point (cold 73.3, CPU 4.19 ms, decode 206.2); 2048 was worse (swaps fall to 76); 80 was worse.
- `DRAFT_LEAVES=true` and swap threshold 1.10+0.004 (`G-draftleaves.log`, `I-thr110.log`): neutral; cold 74.0-74.4 / 84.0-84.2, swaps unchanged.
- AVX2 gemv two-block decode variant: slower in `cargo test --release speed -- --ignored --nocapture` (188.7-250.7 us/expert vs 177.1 baseline), reverted.

Mechanism for the win: with memory 640, the decode heat decay `1 - 1/memory` is 4x slower in the service thread (`src/engine.rs:1888`) and `drafted()` weight `DRAFT_WORTH / memory` is 4x smaller. The prefill heat ranking is retained longer during decode, and draft-head experts displace fewer hot main experts. Result: cold pairs/token 79.14 -> 76.49 (-3.35%), swaps 250 -> 234, CPU 4.404 -> 4.263 ms/token (-3.21%), decode +2.55%.

## Gates (all passed, `gate-order.log`)

- `cargo test --release --offline` (`cargo-test.log`): 519 passed, 0 failed, 41 ignored.
- GPU tests (`gates-gpu.log`): tiles-test, spill-test, kv-test, search-test, any-test all exit 0.
- `check --at 5000 --n 12 --park 0` (`check.log`): same best token 12/12; identical to the last bit for 2..8 tokens/pass; indexer exact sort; sampler/fault/state checks pass.
- `same --at 900 --n 200` (`same.log`): temperatures 0, 0.7 and 1, control 200/200 and guessed 200/200 identical.
- Logits (one dump at a time on real disk in `bench-work/logits`, hashed and deleted; nothing left in `/tmp`):
  - wide chunk 32768: `b93b9cd517ecd72eab058954bc5a4f61e2ee8e53a346488884a7ff7f1714684f` (`logits-wide-sha256.txt`), equal to base.
  - normal chunk 2048: `6f4abacbf4b007faa642afb9758a1d93adcffd1481cd94598c3acb423408aef2` (`logits-normal-sha256.txt`), equal to base.
- `serve --port 8083,8082` + `tools/server_test.py` with `curl -fsS` health wait: **49 ok, 0 FAILED, ALL CHECKS PASSED**, exit 0 (`server.log`, `server-test.log`).

## Interleaved fixed-text ABBA benchmark

Command (`commands.txt`): `PYROCLAST_STAMPS=1 <bin> bench --model ... --draft ... --ctx 524288 --reserve 4 --chunk 32768 --text fixed-text.txt --pp 131072 --tg 256 --rounds 2 --temp 0 --seed 1`. Two sequences, 8 runs, one Pyroclast process at a time.

| seq | run | round 1 tok/s | round 2 tok/s | decode tok/s (r1, r2) | cold/token (r1, r2) |
|---|---|---:|---:|---|---|
| 1 | base1 | 5089 | 5072 | 204.1, 190.0 | 74.5, 84.1 |
| 1 | cand1 | 5028 | 5004 | 208.3, 192.8 | 73.4, 80.0 |
| 1 | cand2 | 5035 | 5008 | 212.5, 196.5 | 72.5, 79.6 |
| 1 | base2 | 5036 | 5006 | 206.9, 188.4 | 74.1, 84.0 |
| 2 | base1 | 5085 | 5068 | 204.9, 187.4 | 74.3, 83.8 |
| 2 | cand1 | 5089 | 5066 | 207.3, 194.5 | 73.3, 80.0 |
| 2 | cand2 | 5030 | 5002 | 207.7, 194.0 | 73.1, 80.0 |
| 2 | base2 | 5024 | 4996 | 203.7, 188.0 | 74.4, 83.9 |

- Sequence 1: decode base 197.35 -> cand 202.53 tok/s (**+2.62%**); cold 79.17 -> 76.38 (-3.54%); CPU 4.388 -> 4.255 ms (-3.02%).
- Sequence 2: decode base 196.00 -> cand 200.88 tok/s (**+2.49%**); cold 79.10 -> 76.60 (-3.16%); CPU 4.420 -> 4.270 ms (-3.39%).
- Combined (8 readings each): decode base **196.68** -> cand **201.70 tok/s (+2.55%)**; cold 79.14 -> 76.49 (-3.35%); CPU 4.404 -> 4.263 ms (-3.21%); VRAM hit 71.7 -> 72.7%.
- Paired decode readings: candidate faster in **8 of 8** pairs (deltas +1.17% to +4.30%; base1/cand1 and base2/cand2 for both rounds of both sequences).
- Prefill: seq 1 base 5050.75 -> cand 5018.75 (-0.63%), seq 2 base 5043.25 -> cand 5046.75 (+0.07%), combined 5047.00 -> 5032.75 (-0.28%), mixed sign; prefill code path is unchanged (see top).

## Pipeline note (RAM / tmpfs)

Logits went to `/home/nicky/Desktop/LocalAI/bench-work/logits` on the real disk, one file at a time, hashed and deleted (`gate-order.log` shows the directory empty after both). `tmpfs-samples.txt` (164 samples): `/tmp` used stayed between 3,157,307,392 and 3,190,349,824 bytes (about 3.0 GiB, the pre-existing `/tmp/opencode` baseline; the small delta is unrelated `/tmp` activity), never rose during gates/benchmark. Idle used memory between gates/runs was 4.7-8.7 GiB of 62 GiB; peak during model load/logits was 55.3 GiB used, 5.4 GiB available (46.2 GiB page-locked by design). Back to 4.8 GiB used, 54.7 GiB available, shared 184 MiB after the benchmark; no logits dumps remain in `/tmp` or on disk.

## Files

`candidate.diff`, `environment.txt`, `commands.txt`, `gates.sh`, `bench.sh`, `analyze.py`, `build-base.log`, `build-cand.log`, `build-thr-screen.log`, `cargo-test.log`, `gates-gpu.log`, `gate-order.log`, `check.log`, `same.log`, `server.log`, `server-test.log`, `logits-{wide,normal}-cand.log`, `logits-{wide,normal}-sha256.txt`, `ab-order.log`, `bench-s*.log`, `analysis.txt`, `tmpfs-samples.txt`, `fixed-5000.ids`, `research/` (decode bound stamps and all screens with `NOTES.txt`).
