# Pyroclast benchmark — 2026-12-20

Protocol `pyroclast-bench-v1` (complete run, 62 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 9950X3D (16-core), Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4735 of 14336 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 43 | 233.4 (230.1-278.1) | 154.0 (141.2-162.1) | 0.20 (0.17-0.22) | 2 | 3 |
| prompt-4k | 4095 | 3466.2 (3464.5-3473.0) | 143.8 (141.1-155.4) | 1.22 (1.22-1.23) | 1 | 3 |
| prompt-16k | 16359 | 3688.5 (3683.3-3701.2) | 138.7 (135.2-139.6) | 4.47 (4.44-4.48) | 2 | 3 |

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
