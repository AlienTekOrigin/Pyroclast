# Muse Glimmer 1.5 30B INT4: items 8–9 ablation and 131K attention

Measured on 2026-12-26. Baseline: `/tmp/pyroclast-base-item4` (source before item 4; sha256 `4bed8f5be2ae0c48e8dc6ca00e0994b3ab984f9b42032e3bdee472003edffda8`). Full pre-ablation build: items 4–10 (`full`; sha256 `2375cfdedc99b94299666f02fb4f5a9c14dce288aea94f18e3bfa11450da4cf0`). Final retained build: items 4–7 and 10, with items 8 and 9 reverted (`target/release/pyroclast`; sha256 `f3a9bd0bf2caf5596ab5caa452c6eeffc1da81f3ca6f0c667ebe5da9b46de3de`).

Variants: `full` (8 and 9 on), `no8` (item 8 off), `no9` (item 9 off), `no89` (both off), and `base` (before item 4). Item 8 is the temperature-scaled `FLAT`; item 9 is the adaptive guessing/copy policy. Reverting them restores fixed `FLAT = 0.7`, `LEAST = 0.06`, `SURE = 0.9`, `Lookup::guess`, and `Lookup::learn`; the item-9-only `Lookup` fields, methods, and unit test were removed. The `no89` ablation logs came from `/tmp/pyroclast-no89` (sha256 `635a528a7c510047db979e9dd07488488274f2459f277f78896c36125040e230`); the final binary `f3a9bd0b…` adds only the dead item-9 helper cleanup and has the same behavior.

Machine: AMD Radeon RX 7900 XTX (24 GiB), AMD Ryzen 7 3700X (8 cores), 64 GB RAM, Linux 7.0.0-48-generic. Model files: Muse-Glimmer-1.5-30B-INT4-Q4_K, dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K, and Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.

Run order was interleaved for each pass: pass 1 ran `full, no89, no8, no9, base`; pass 2 ran the reverse order. Each build ran CLI bench, then a fresh server on port 8090 and the coding test. One Pyroclast engine ran at a time.

## Standard benchmark (`tools/bench.py`)

Command: `python3 tools/bench.py --base http://127.0.0.1:8090 --rounds 3 --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 7 3700X 8-Core Processor" --ram-gib 64 --out docs/bench-results/2026-12-26-muse-items8-9-ablation`. Temperature 0, 512-token cap; sanity checks 12/12 for all three builds. Each build ran from a fresh server on port 8090.

| Build | Case | Read tok/s | Decode tok/s | TTFT s |
| --- | --- | ---: | ---: | ---: |
| base | short | 314.1 | 109.9 | 0.59 |
| base | prompt-4k | 1,441.3 | 110.7 | 2.66 |
| base | prompt-16k | 1,310.1 | 99.3 | 11.75 |
| full (8+9) | short | 411.7 | 109.8 | 0.41 |
| full (8+9) | prompt-4k | 1,437.8 | 108.1 | 2.67 |
| full (8+9) | prompt-16k | 1,325.4 | 99.5 | 11.61 |
| no89 (final set) | short | 412.2 | 108.3 | 0.43 |
| no89 (final set) | prompt-4k | 1,439.0 | 100.3 | 2.67 |
| no89 (final set) | prompt-16k | 1,327.9 | 112.6 | 11.59 |

Raw runs: `2026-12-26-pyroclast-xtx-150219` (base), `2026-12-26-pyroclast-xtx-150458` (no89), `2026-12-26-pyroclast-xtx-150735` (full). The short case reads a 31-token fresh suffix after 149 cached tokens in both builds. The retained set improves that short read by +31% and TTFT by −27.5%, and 16K read by +1.4% and TTFT by −1.3%; 4K read is flat. Decode rates vary with the accepted text and pass count (for example no89 112.6 vs full 99.5 tok/s at 16K while the order reverses at 4K), so they are noisy; prompt read and TTFT are the useful signals here. Items 8/9 give no standard-benchmark gain over no89.

## CLI benchmark

Command: `bench --model ... --draft ... --lora ... --ctx 16384 --reserve 3 --pp 8192 --tg 384 --rounds 3`. Values below are medians of 6 rounds (2 passes × 3 rounds).

| Variant | Read tok/s | Pass ms | Write tok/s | Tokens/pass | Write vs full |
| --- | ---: | ---: | ---: | ---: | ---: |
| base | 1,427.5 | 33.89 | 159.1 | 5.39 | +3.7% |
| full (8+9) | 1,436.5 | 33.88 | 153.4 | 5.14 | — |
| no8 | 1,433.5 | 34.08 | 150.2 | 5.11 | −2.1% |
| no9 | 1,431.5 | 33.95 | 163.6 | 5.55 | +6.6% |
| no89 | 1,433.0 | 33.95 | 163.4 | 5.55 | +6.5% |

At temperature 0, item 8 has no effect (`no8` matches `full` within run variance; `no9` matches `no89` exactly). Item 9 lowers acceptance and write rate: the full build proposed more guesses with fewer accepted tokens per pass (e.g. round 1 of pass 1: 306 right of 994 guesses, 4.91 tokens/pass) than `no89` (311 right of 825 guesses, 5.25 tokens/pass).

## Coding test

Script: `/tmp/coding_bench.py` (same as `docs/bench-results/2026-12-23-copies/coding.py`, absolute workspace path, port 8090). Settings: temperature 0.6, seed 7, `max_tokens` 3500, `reasoning_effort` low. Two trials per variant; medians below.

| Variant | All six tok/s | small edit | several edits | rewrite a file | full code in chat | new tests | explain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 235.1 | 334.1 | 305.8 | 251.3 | 404.4 | 255.8 | 87.1 |
| full (8+9) | 234.3 | 294.9 | 309.1 | 238.8 | 417.7 | 216.1 | 79.1 |
| no8 | 234.4 | 333.1 | 304.8 | 240.4 | 416.8 | 197.4 | 79.1 |
| no9 | 230.0 | 296.1 | 298.9 | 242.4 | 396.6 | 207.1 | 78.6 |
| no89 | 234.6 | 334.4 | 305.1 | 247.7 | 406.4 | 255.6 | 78.7 |

The coding answers are identical for `full`, `no8`, `no9`, and `no89` (apart from tool-call IDs). `base` differs only in the `explain` answer (828 vs 710 tokens). Item 8 lowers coding rate when item 9 is off (`no9` 230.0 vs `no89` 234.6 tok/s, −1.9%); item 9 gives no gain over `no89` (`full` 234.3 vs 234.6, +0.1%). `no89` vs `base`: CLI read +0.4%, CLI write +2.7%, coding −0.2% (flat), and summed prompt time over the six coding requests fell from 12.28/12.25 s to 11.97/11.87 s.

## Decision

Keep items 4, 5, 6, 7, and 10. Remove items 8 and 9: item 9 hurts temperature-0 write rate and item 8 provides no net end-to-end gain and hurts coding rate when item 9 is disabled. The final source therefore equals `no89`.

Retained-item evidence:

- Item 4 (short-tile `pmul` specialization) is the cached-suffix optimization: the standard short case reads its 31 fresh tokens 31% faster with TTFT down 27.5% in the retained set. The saved item-4-only binary (`/tmp/pyroclast-item4`, CLI/coding pass in `item4-p1-*.log`) is flat on 8K CLI and coding (CLI read 1,432 vs base 1,427.5 tok/s, coding 235.1 vs 235.1 tok/s), confirming it is not an 8K decode gain but a short-chunk gain.
- Item 5 (parking/KV pool and checkpoint byte copy sizes) is a request-switch latency optimization: summed prompt time over the six coding requests fell from 12.28/12.25 s (base) to 11.97/11.87 s (no89), and the prior task measured total switch time 1,689.5 → 1,351.9 ms in the first coding run. It does not change steady-state tok/s.
- Item 6 (`FA_SPLIT 32`) is isolated at 131K below: 1-row decode attention −36.5%, 7-row −6.8%, 16-row flat; prior 8K timeline showed 1-row attention 1.72 → 1.39 ms.
- Item 7 (`InDown` ahead2 and `OUT_PARTS`) is a decode matmul/attention-out split; the prior 8K timeline measured attention out 1.64 → 1.56 ms per pass (small stage gain, within end-to-end noise).
- Item 10 (`dflash.h` `f_conv` vectorization and split) is a draft-kernel gain; the prior 8K timeline measured draft 3.86 → 3.83 ms per pass and prompt draft model 8.0 → 7.9 ms per chunk (small stage gain).

Items 5, 7, and 10 were not rebuilt as single-item-off end-to-end variants in this pass; their attribution is from the prior task's stage measurements and the current switch/prompt timing. The retained set as a whole has clear end-to-end gains versus base on short cached suffix and 16K prompt read/TTFT, and the CLI write gain appears only after removing items 8/9.

## 131K prompt and decode attention

Command: `bench --model ... --draft ... --lora ... --ctx 131072 --reserve 3 --pp 131072 --tg 0 --rounds 1 --timeline 1`. `prepare` filled the context to 131,056 tokens (`ctx − WIDEST`); decode rows report `131056 before`; the prompt chunk of 1,024 tokens reports `130032 before`. Baseline had `FA_SPLIT 16`; final has `FA_SPLIT 32` (item 6). Prompt attention uses the separate `PA_SPLIT 2` path and is unchanged.

| Measurement | Baseline ms | Final ms | Change |
| --- | ---: | ---: | ---: |
| 1-row decode attention | 7.83 | 4.97 | −2.86 ms (−36.5%) |
| 1-row whole pass | 37.2 | 34.8 | −2.4 ms (−6.5%) |
| 7-row decode attention | 13.45 | 12.53 | −0.92 ms (−6.8%) |
| 7-row whole pass | 42.8 | 42.0 | −0.8 ms (−1.9%) |
| 16-row decode attention | 25.41 | 25.51 | +0.10 ms (+0.4%) |
| 16-row whole pass | 56.6 | 56.7 | +0.1 ms (+0.1%) |
| Prompt 1024-token chunk: windows attention | 53.9 | 54.0 | +0.1 ms |
| Prompt 1024-token chunk: whole attention | 1,063.4 | 1,064.6 | +1.2 ms (+0.1%) |
| Prompt 1024-token chunk total | 1,770 | 1,771 | +1 ms |
| Full 131K prompt read | 151.453 s (865 tok/s) | 151.552 s (865 tok/s) | flat |

Item 6 gives its clear long-context benefit on decode attention at low row counts (1 row −36.5%, 7 rows −6.8%). At 16 rows the extra split overhead balances the occupancy gain (flat/slightly slower), and prompt attention is unchanged because it uses `PA_SPLIT 2`.

## Checks

- `check --model ... --draft ... --lora ... --ctx 16384 --reserve 3`: exit 0; 7 positions, mean KL ≤ 0.000001, worst ≤ 0.000002, same best token 12/12; identical by tokens per pass 2–16; branch guesses identical.
- `same --model ... --draft ... --lora ... --ctx 16384 --reserve 3 --at 900,5000 --n 200`: exit 0; control and guessed text 200/200 identical at temperatures 0, 0.7, and 1.0 for both prompts.
- `cargo test --release --offline`: 177 passed, 0 failed, 9 ignored.
- `kernels/muse.cpp` (which includes `kernels/dflash.h`) compiles for `gfx1030`, `gfx1100`, and `gfx1200`; changed/affected kernels report `.vgpr_spill_count: 0` (saved in `kernel-spills.txt`). Existing unrelated vision kernels `v_dot`/`v_val`/`v_mul`/`v_mul_q` still report spills on gfx1030/gfx1100.

Raw logs and JSONs are in this folder: `*-p1-cli.log`, `*-p2-cli.log`, `*-p1-coding.json`, `*-p2-coding.json`, `*-p1-coding.log`, `*-p2-coding.log`, `item4-p1-cli.log`, `item4-p1-coding.json`, `item4-p1-coding.log`, `stdbench-*.log`, `coding_bench.py`, standard-benchmark result folders `2026-12-26-pyroclast-xtx-*`, `long131-base.log`, `long131-base.err`, `long131-final.log`, `long131-final.err`, `final-check.log`, `final-same.log`, `final-tests.log`, and `kernel-spills.txt`.
