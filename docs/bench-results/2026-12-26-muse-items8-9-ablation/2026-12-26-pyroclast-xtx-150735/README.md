# Pyroclast benchmark — 2026-12-26

Protocol `pyroclast-bench-v1` (complete run, 118 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 3700X 8-Core Processor, Linux 7.0.0-48-generic. Model: `Muse-Glimmer-1.5-30B-INT4-Q4_K`. 0 of 0 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 180 | 411.7 (243.6-474.2) | 109.8 (101.3-112.3) | 0.41 (0.11-0.77) | 3 | 3 |
| prompt-4k | 3944 | 1437.8 (1434.4-1444.9) | 108.1 (105.3-109.2) | 2.67 (2.66-2.68) | 0 | 3 |
| prompt-16k | 15332 | 1325.4 (1322.9-1361.5) | 99.5 (97.3-105.6) | 11.61 (11.30-11.63) | 1 | 3 |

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
