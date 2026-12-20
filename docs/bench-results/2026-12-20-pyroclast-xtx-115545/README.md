# Pyroclast benchmark — 2026-12-20

Protocol `pyroclast-bench-v1` (complete run, 65 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4503 of 14336 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 45 | 218.8 (214.3-231.6) | 136.1 (104.0-137.5) | 0.23 (0.23-0.24) | 0 | 3 |
| prompt-4k | 4097 | 3286.8 (3262.7-3307.8) | 129.5 (124.3-134.6) | 1.27 (1.27-1.28) | 0 | 3 |
| prompt-16k | 16361 | 3485.4 (3439.7-3488.0) | 121.3 (117.1-122.1) | 4.73 (4.72-4.78) | 3 | 3 |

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
