# Pyroclast benchmark — 2026-12-25

Protocol `pyroclast-bench-v1` (complete run, 19 s of requests), 2x AMD Radeon RX 7900 XTX, Ryzen 9 9950X, Linux 7.0.0-44-generic. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 10270 of 14336 experts in VRAM at start, context 131,072. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 43 | 544.3 (544.3-544.3) | 205.9 (205.9-205.9) | 0.09 (0.09-0.09) | 1 | 1 |
| prompt-4k | 4095 | 6194.2 (6194.2-6194.2) | 177.7 (177.7-177.7) | 0.73 (0.73-0.73) | 0 | 1 |
| prompt-16k | 16359 | 6899.3 (6899.3-6899.3) | 177.2 (177.2-177.2) | 2.39 (2.39-2.39) | 0 | 1 |

Sanity checks: 12/12 (instruction 4/4, retrieval 4/4, tool_call 4/4).

- `sanity-I1`: pass
- `sanity-I2`: pass
- `sanity-I3`: pass
- `sanity-I4`: pass
- `sanity-R1`: pass
- `sanity-R2`: pass
- `sanity-R3`: pass
- `sanity-R4`: pass
- `sanity-T1`: pass
- `sanity-T2`: pass
- `sanity-T3`: pass
- `sanity-T4`: pass

Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.
