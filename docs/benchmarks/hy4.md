# Hy4.1 Flash: benchmarks

[← All models](../BENCHMARKS.md)

The 2-bit file (IQ2_M) with its draft model, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM. About a quarter of the experts are in graphics memory, the others in RAM, so the speed of the RAM and
of the processor matters.

<!-- hy4: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| Math | 72.7 |
| Summary | 71.5 |
| JSON | 71.2 |
| File edit | 67.9 |
| Code | 64.3 |
| Reasoning | 63.1 |
| Chat | 62.6 |
| Prose | 57.5 |
| **Weighted average** | **65.2** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 1,019 |
| 8K tokens | 2,188 |
| 16K tokens | 2,149 |
| 32K tokens | 2,218 |

**Time to the first token:** 390 ms (weighted median).

<!-- end of hy4 -->

## Settings and saved runs

One quick run with version [0.7.7](../bench-results/v0.7.7/README.md), a context of 131,072 tokens and up to three guesses from the draft model · [the model](../MODELS.md#hy41-flash)
