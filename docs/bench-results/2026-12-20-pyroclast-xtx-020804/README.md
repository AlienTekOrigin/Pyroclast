# Pyroclast benchmark — 2026-12-20

Protocol `pyroclast-bench-v1` (complete run, 61 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 9950X3D (16-core), Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4746 of 14336 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 45 | 230.8 (223.5-282.7) | 153.8 (137.1-154.4) | 0.23 (0.17-0.23) | 2 | 3 |
| prompt-4k | 4097 | 3442.3 (3433.6-3473.5) | 146.0 (139.3-147.5) | 1.22 (1.19-1.24) | 0 | 3 |
| prompt-16k | 16361 | 3734.0 (3609.8-3753.2) | 133.8 (126.0-134.4) | 4.41 (4.41-4.58) | 2 | 3 |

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
