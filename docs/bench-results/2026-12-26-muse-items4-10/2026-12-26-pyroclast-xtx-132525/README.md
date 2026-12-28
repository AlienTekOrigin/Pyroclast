# Pyroclast benchmark — 2026-12-26

Protocol `pyroclast-bench-v1` (complete run, 116 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 3700X 8-Core Processor, Linux 7.0.0-48-generic. Model: `Muse-Glimmer-1.5-30B-INT4-Q4_K`. 0 of 0 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 180 | 246.0 (235.1-313.8) | 106.8 (104.2-109.5) | 0.76 (0.13-0.80) | 3 | 3 |
| prompt-4k | 3944 | 1439.5 (1436.0-1443.5) | 109.0 (107.8-111.3) | 2.67 (2.66-2.67) | 0 | 3 |
| prompt-16k | 15332 | 1319.7 (1315.0-1322.7) | 108.7 (99.1-110.3) | 11.66 (11.64-11.70) | 0 | 3 |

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
