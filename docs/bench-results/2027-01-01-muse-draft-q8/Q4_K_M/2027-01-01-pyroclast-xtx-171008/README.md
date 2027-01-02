# Pyroclast benchmark — 2027-01-01

Protocol `pyroclast-bench-v1` (complete run, 90 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 5800X3D, Windows 11. Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL`. 0 of 0 experts in VRAM at start, context 369,664. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 179 | 660.8 (560.7-756.2) | 169.5 (169.5-187.6) | 0.28 (0.08-0.31) | 3 | 3 |
| prompt-4k | 3943 | 1555.2 (1554.7-1564.7) | 177.5 (164.4-180.0) | 2.48 (2.46-2.49) | 0 | 3 |
| prompt-16k | 15331 | 1483.2 (1472.4-1500.7) | 162.5 (159.4-175.8) | 10.36 (10.26-10.44) | 0 | 3 |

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
