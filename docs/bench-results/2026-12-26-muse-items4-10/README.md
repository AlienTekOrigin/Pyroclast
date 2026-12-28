# Muse Glimmer 1.5 30B INT4: items 4–10 end-to-end comparison

Measured on 2026-12-26. Baseline: `/tmp/pyroclast-base-item4` (source before item 4; sha256 `4bed8f5be2ae0c48e8dc6ca00e0994b3ab984f9b42032e3bdee472003edffda8`). Current: `target/release/pyroclast` (after items 4–10; sha256 `2375cfdedc99b94299666f02fb4f5a9c14dce288aea94f18e3bfa11450da4cf0`).

Machine: AMD Radeon RX 7900 XTX (24 GiB), AMD Ryzen 7 3700X (8 cores), 64 GB RAM, Linux 7.0.0-48-generic. Model files: Muse-Glimmer-1.5-30B-INT4-Q4_K, dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K, and Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA (rank 16).

Server command used for HTTP tests (one engine at a time, server restarted between builds):

```sh
serve --port 8090 --ctx 262144 \
  --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --lora Muse-Glimmer-1.5-30B-Unbound-rank16-LoRA.gguf
```

Run order:

1. Baseline server: coding trial 1, then `tools/bench.py`; server stopped; CLI bench; server stopped.
2. Current server: coding trial 1, then `tools/bench.py`; server stopped; CLI bench; server stopped.
3. Current server: coding trials 2–3; stopped. Baseline server: coding trials 2–3; stopped.
4. CLI timeline runs for baseline and current; final current server started on port 8090.

## Standard benchmark (`tools/bench.py`)

Command: `python3 tools/bench.py --base http://127.0.0.1:8090 --rounds 3 --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 7 3700X 8-Core Processor" --ram-gib 64 --out docs/bench-results/2026-12-26-muse-items4-10`. Temperature 0, 512-token cap. Sanity checks: 12/12 for both builds.

| Case | Read tok/s baseline → current | Decode tok/s baseline → current | TTFT s baseline → current |
| --- | --- | --- | --- |
| short | 246.0 → 269.0 (+9.3%) | 106.8 → 115.7 (+8.3%) | 0.76 → 0.70 (−8.1%) |
| prompt-4k | 1,439.5 → 1,437.5 (−0.1%) | 109.0 → 100.8 (−7.5%) | 2.67 → 2.67 |
| prompt-16k | 1,319.7 → 1,333.8 (+1.1%) | 108.7 → 107.5 (−1.1%) | 11.66 → 11.54 (−1.1%) |

The short first request read 31 fresh tokens after 149 cached tokens in both builds; its reported prompt time fell from 98.8 to 75.8 ms. Decode rates in this test are noisy because each run uses a fresh random marker and the sampled answers differ in length.

Raw runs: `2026-12-26-pyroclast-xtx-132525` (baseline), `2026-12-26-pyroclast-xtx-133026` (current).

## CLI benchmark

Command: `bench --model ... --draft ... --lora ... --ctx 16384 --reserve 3 --pp 8192 --tg 384 --rounds 3`. Timeline command used `--rounds 1 --timeline 1`.

- Prompt read: 1,426.0 → 1,432.4 tok/s (+0.5%).
- Pass time: 34.00 → 33.97 ms per pass (−0.1%).
- Write: average 184.1 → 181.5 tok/s (−1.4%); tokens per pass [4.91, 8.51, 5.39] → [4.91, 8.51, 5.11].
- 8K timeline: 1-row pass 30.2 → 29.9 ms (attention out 1.64 → 1.56 ms, attention 1.72 → 1.39 ms, draft 3.86 → 3.83 ms); 7-row pass 31.5 → 31.5 ms (attention out 1.63 → 1.56 ms, attention 2.54 → 2.45 ms, draft 4.01 → 3.98 ms); 16-row pass 34.6 → 34.9 ms (attention out 1.68 → 1.62 ms, attention 4.00 → 4.23 ms, draft 4.09 → 4.13 ms).
- Prompt chunk of 1,024 tokens at 7,552 before: 759 → 758 ms. Draft model per chunk: 8.0 → 7.9 ms.

Raw logs: `bench-cli-baseline.log`, `bench-cli-current.log`, `bench-timeline-baseline.log`, `bench-timeline-current.log`.

## Coding test

Script: `/tmp/coding_bench.py`, identical to `docs/bench-results/2026-12-23-copies/coding.py` except `ROOT` is the absolute workspace path and the server port is 8090 instead of 8083. Settings: temperature 0.6, seed 7, `max_tokens` 3500, `reasoning_effort` low. Three runs per build; medians below.

| Task | Baseline tok/s | Current tok/s | Change |
| --- | ---: | ---: | ---: |
| small edit | 334.0 | 293.7 | −12.1% |
| several edits | 305.5 | 308.9 | +1.1% |
| rewrite a file | 250.5 | 238.9 | −4.6% |
| full code in chat | 405.9 | 417.8 | +2.9% |
| new tests | 255.1 | 215.9 | −15.4% |
| explain | 87.1 | 79.1 | −9.2% |
| **all six** | **235.1** (234.8–235.7) | **234.2** (231.8–234.4) | **−0.4%** |

Total switch time in the first run fell from 1,689.5 to 1,351.9 ms (−337.6 ms). The sampled answers vary run to run even within one build: five of six tasks returned a different answer in all six trials, `explain` returned the same answer within each build but differed between builds, and only `full code in chat` matched in all six trials. The `explain` answer was 828 tokens in baseline and 710 in current. Treat the coding rates as noisy.

Raw files, one per trial in run order: `coding-baseline.json`, `coding-baseline2.json`, `coding-baseline3.json`, `coding-current.json`, `coding-current2.json`, `coding-current3.json`.

## Result

Items 4–10 give small stage-level gains: attention out saves 0.06–0.08 ms, 1-row attention saves 0.33 ms at 8K, draft saves 0.03 ms at 1–7 rows (but adds 0.04 ms at 16 rows), switch time saves 0.34 s across the six coding tasks, and the short cached suffix prepares 23 ms faster. End-to-end, these are offset: standard benchmark prompt reading is +9.3% for short, −0.1% for 4K and +1.1% for 16K; CLI 8K reading is +0.5% and pass time is flat; coding median is −0.4% and CLI average write is −1.4%. The CLI round 1 and coding small-edit trial 1 proposed more draft guesses for the same accepted count (994 vs 908 and 285 vs 243), which is consistent with the added guess cost offsetting the kernel savings, though this A/B test does not isolate the cause. The measured end-to-end gain from items 4–10 on these tests is approximately zero.
