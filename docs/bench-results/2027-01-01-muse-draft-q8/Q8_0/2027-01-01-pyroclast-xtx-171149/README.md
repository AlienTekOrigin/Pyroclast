# Pyroclast benchmark — 2027-01-01

Protocol `pyroclast-bench-v1` (complete run, 92 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 5800X3D, Windows 11. Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL`. 0 of 0 experts in VRAM at start, context 296,960. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 182 | 657.4 (656.8-755.2) | 168.4 (161.3-171.9) | 0.27 (0.08-0.30) | 3 | 3 |
| prompt-4k | 3946 | 1541.3 (1519.6-1617.7) | 149.5 (148.1-164.3) | 2.51 (2.39-2.52) | 0 | 3 |
| prompt-16k | 15334 | 1533.7 (1480.6-1538.3) | 151.2 (150.6-160.7) | 10.05 (10.02-10.41) | 0 | 3 |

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
