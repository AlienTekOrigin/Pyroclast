# Muse Glimmer 1.5 30B INT4: local optimizations and request switching

Measured on 2026-12-26. Machine: AMD Radeon RX 7900 XTX (24 GiB, 303 W cap), AMD Ryzen 7 3700X (8 cores), 64 GB DDR4 2666 MT/s, Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic). One Pyroclast engine ran at a time; the benchmark, coding and attention runs used port 8090. The final server checks used `serve --port 8083,8082` (8082 for health checks).

Model files: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, and `Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.gguf` (rank 16).

Server command used for the benchmark and coding tests:

```sh
serve --port 8090 --ctx 262144 \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.gguf
```

Baseline: source before item 4 (`/tmp/pyroclast-base-item4`, sha256 `4bed8f5be2ae0c48e8dc6ca00e0994b3ab984f9b42032e3bdee472003edffda8`). Retained build: items 4–7 and 10, with items 8 and 9 reverted (`no89` in the ablation runs, sha256 `635a528a7c510047db979e9dd07488488274f2459f277f78896c36125040e230`). Two passes were interleaved in opposite order, and the raw logs are kept in the local benchmark folders described below. These benchmark numbers were measured on the retained pre-0.6.1 build (the raw logs report Pyroclast 0.5.9) before the port to 0.6.1 and the merge with upstream 0.6.2; the Muse kernel and model math are unchanged. The checks below were rerun on the merged 0.6.2 tree (`merge-*.txt`).

## Standard benchmark (`tools/bench.py`)

Command: `python3 tools/bench.py --base http://127.0.0.1:8090 --rounds 3 --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 7 3700X 8-Core Processor" --ram-gib 64 --out docs/bench-results/2026-12-26-muse-items8-9-ablation`. Temperature 0, 512-token cap; sanity checks 12/12 for both builds. Each build ran from a fresh server.

| Build | Case | Read tok/s | Decode tok/s | TTFT s |
| --- | --- | ---: | ---: | ---: |
| baseline | short | 314.1 | 109.9 | 0.59 |
| baseline | prompt-4k | 1,441.3 | 110.7 | 2.66 |
| baseline | prompt-16k | 1,310.1 | 99.3 | 11.75 |
| retained | short | 412.2 | 108.3 | 0.43 |
| retained | prompt-4k | 1,439.0 | 100.3 | 2.67 |
| retained | prompt-16k | 1,327.9 | 112.6 | 11.59 |

The short case reads a 31-token fresh suffix after 149 cached tokens in both builds. The retained set improves that short read by 31% and TTFT by 27.5%, and the 16K read by 1.4% and TTFT by 1.3%; 4K read is flat. Decode rates vary with the accepted text and pass count (for example 112.6 tok/s at 16K against 100.3 at 4K), so they are noisy; prompt read and TTFT are the useful signals here.

Raw runs: `../2026-12-26-muse-items8-9-ablation/2026-12-26-pyroclast-xtx-150219` (baseline), `...-150458` (retained), and `...-150735` (ablation full build, not retained).

## CLI benchmark

Command: `bench --model ... --draft ... --lora ... --ctx 16384 --reserve 3 --pp 8192 --tg 384 --rounds 3`. Values are medians of 6 rounds (2 passes × 3 rounds).

| Variant | Read tok/s | Pass ms | Write tok/s | Tokens/pass |
| --- | ---: | ---: | ---: | ---: |
| baseline | 1,427.5 | 33.89 | 159.1 | 5.39 |
| retained | 1,433.0 | 33.95 | 163.4 | 5.55 |

Retained against baseline: prompt read +0.4%, pass time +0.2% (flat), write +2.7%.

## Coding test

Script: same as `docs/bench-results/2026-12-23-copies/coding.py`, with the workspace path and port 8090. Settings: temperature 0.6, seed 7, `max_tokens` 3500, `reasoning_effort` low; two trials per variant, medians. All six tasks together: baseline 235.1 tok/s, retained 234.6 tok/s (−0.2%, flat). Summed prompt time over the six requests fell from 12.28/12.25 s (baseline) to 11.97/11.87 s (retained). In the first coding run, total switch time fell from 1,689.5 to 1,351.9 ms. The sampled coding answers differ between runs, so treat the rate as noisy.

## 131K prompt and decode attention

Command: `bench --model ... --draft ... --lora ... --ctx 131072 --reserve 3 --pp 131072 --tg 0 --rounds 1 --timeline 1`. Baseline had `FA_SPLIT 16`; retained has `FA_SPLIT 32`. Prompt attention uses the unchanged `PA_SPLIT 2` path.

| Measurement | Baseline ms | Retained ms | Change |
| --- | ---: | ---: | ---: |
| 1-row decode attention | 7.83 | 4.97 | −2.86 ms (−36.5%) |
| 1-row whole pass | 37.2 | 34.8 | −2.4 ms (−6.5%) |
| 7-row decode attention | 13.45 | 12.53 | −0.92 ms (−6.8%) |
| 7-row whole pass | 42.8 | 42.0 | −0.8 ms (−1.9%) |
| 16-row decode attention | 25.41 | 25.51 | +0.10 ms (+0.4%) |
| 16-row whole pass | 56.6 | 56.7 | +0.1 ms (+0.1%) |
| Prompt 1024-token chunk total | 1,770 | 1,771 | +1 ms |
| Full 131K prompt read | 151.453 s (865 tok/s) | 151.552 s (865 tok/s) | flat |

## What is retained

- Short-tile `pmul_body` specialization (`kernels/muse.cpp`): only the 16-token chunks that exist are computed, with the output store matching the active waves. The standard short cached suffix reads 31% faster with TTFT down 27.5%.
- `FA_SPLIT 32` for decode attention: at 131K it cuts 1-row decode attention by 36.5% and 7-row by 6.8%; 16 rows and prompt attention are flat.
- `InDown` two steps ahead and the `out` column split: `out` costs 0.06–0.08 ms less per pass in timeline runs; the retained set also lowers summed prompt time across the six coding requests.
- `WG512` vectorized draft conv/turn and `DSPLIT 32` in `kernels/dflash.h`: the draft model costs about 0.03 ms less per pass at 1–7 rows (the prior 8K timeline measured 3.86 → 3.83 ms), and 0.04 ms more at 16 rows.
- Park and KV pool sizing with 24 GiB `--park` and asynchronous checkpoint copies (`COPIES = 8`): request switches keep both long chats and reduce switch latency; it does not change steady-state tok/s.

Items 8 and 9 (temperature-scaled `FLAT` and adaptive guessing/copy policy) were measured in the same ablation and removed: item 9 lowered temperature-0 write rate and item 8 gave no net end-to-end gain. Raw measurements for both passes, the ablation variants and the reverted items are in `../2026-12-26-muse-items4-10` and `../2026-12-26-muse-items8-9-ablation`.

## Checks (merged with upstream 0.6.2)

- `cargo test --release --offline`: 200 passed, 0 failed, 14 ignored (`merge-cargo-test.txt`).
- Muse `check` with the INT4, draft and LoRA files (`merge-muse-check.txt`): mean KL ≤ 0.000001 and worst KL ≤ 0.000002 at all positions; 12/12 best tokens match. At position 2040, passes of 3, 5, 6, 7, 9–16 tokens match 8 of 12 logits to the last bit with worst KL 5.9e-7; every other position and pass count is bit-identical. Guessed branches are bit-identical to control.
- Muse `same` with the same files (`merge-muse-same.txt`): 200/200 identical control and guessed text at temperatures 0, 0.7 and 1.0 for prompts 900 and 5000.
- NemoChonk Nano 95B MXFP4_MOE with its MTP head (`merge-nemo-check.txt`, `merge-nemo-same.txt`): `check` exit 0 with 7 positions; the largest differences are at position 1 (mean KL 0.000831, worst 0.001868) and position 60 (mean KL 0.000253, worst 0.001044); positions 1500–5000 have mean KL ≤ 0.000242 and worst KL ≤ 0.001588. Best token is 11/12 at position 1 and 12/12 at the other six positions; passes 2–8 are identical to the last bit; the indexer matches a plain sort exactly and the drawing checks match. `same` exit 0 with 200/200 identical control and guessed text at temperatures 0, 0.7 and 1.0 for prompts 900 and 5000.
- `kernels/muse.cpp` (with `kernels/dflash.h`) compiles for gfx1030, gfx1100 and gfx1200 (`merge-spills.txt`). The two kernels added here (`m_lora_a`, `m_lora_b`) have 0 spills on all three chips. The nonzero spill set is the upstream 0.6.2 baseline set, except that this PR removes the baseline `p_mul_k6` spill on gfx1030 (3) and gfx1100 (1); the full list is in `merge-spills.txt`.
- `kernels/sample.h` is shared with the other engines. `s_pick` has `.vgpr_spill_count: 0` in the built gfx1100 Muse, NemoChonk and Qwen4 objects.
- `tools/server_test.py` against `serve --port 8083,8082` with Muse INT4, draft and LoRA (`merge-server-test.txt`): 47 of 48 checks pass. The only failure is the known INT4 `context grows while writing` check (3645 to 4381 tokens; the model repeats the list instead of counting, and full precision prefers that too). The new `a new chat after a long chat does not read the same instructions again` check passes (`read 5453, then 10 tokens`); switching between two long chats reuses 8886 and 8855 of 8887 tokens and is ready in 397 ms.

## Not runtime-tested here

- Only gfx1100 (RX 7900 XTX) was run. gfx1030 and gfx1200 were kernel-compile checked only.
- Qwen4 and DeepSeek model files are not present on this PC. Their shared engine/chat changes compile and pass the unit tests, but no Qwen4 or DeepSeek runtime check was run.
- The NemoChonk and Qwen4 streaming picture readers compile, but no NemoChonk or Qwen4 picture-reader (mmproj) file is present here, so only Muse's existing picture path was exercised by `tools/server_test.py` (`sees a picture` and the following picture checks).
