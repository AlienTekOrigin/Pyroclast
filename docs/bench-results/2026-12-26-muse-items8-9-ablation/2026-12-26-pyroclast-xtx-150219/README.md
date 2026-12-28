# Pyroclast benchmark — 2026-12-26

Protocol `pyroclast-bench-v1` (complete run, 121 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 3700X 8-Core Processor, Linux 7.0.0-48-generic. Model: `Muse-Glimmer-1.5-30B-INT4-Q4_K`. 0 of 0 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 180 | 314.1 (232.0-321.3) | 109.9 (100.9-113.1) | 0.59 (0.13-0.81) | 3 | 3 |
| prompt-4k | 3944 | 1441.3 (1434.5-1446.7) | 110.7 (104.0-110.8) | 2.66 (2.66-2.68) | 0 | 3 |
| prompt-16k | 15332 | 1310.1 (1308.8-1364.6) | 99.3 (97.0-102.4) | 11.75 (11.28-11.76) | 3 | 3 |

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
