# Qwen3.8-Flash-Next: benchmarks

[← All models](../BENCHMARKS.md)

The 4-bit file (UD-Q4_K_XL) with its draft head, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM. No other engine has run this file on
this PC yet, so there is no comparison.

<!-- flash-next: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| Math | 88.6 |
| Summary | 87.6 |
| Prose | 85.6 |
| Chat | 83.9 |
| File edit | 78.8 |
| Code | 78.6 |
| JSON | 77.9 |
| Reasoning | 77.0 |
| **Weighted average** | **80.1** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 1,364 |
| 8K tokens | 2,837 |
| 16K tokens | 3,190 |
| 32K tokens | 3,191 |

**Time to the first token:** 495 ms (weighted median).

<!-- end of flash-next -->

## Settings and saved runs

One quick run with version 0.5.7: [settings, checks and raw results](../bench-results/v0.5.7/README.md) · [the model](../MODELS.md#qwen38-flash-next)
