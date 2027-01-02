# Hy4.1 Flash: benchmarks

[← All models](../BENCHMARKS.md)

The 2-bit file (IQ2_M) with its draft model, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM. About a quarter of the experts are in graphics memory, the others in RAM, so the speed of the RAM and
of the processor matters.

<!-- hy4: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| Math | 69.4 |
| Summary | 66.0 |
| JSON | 65.2 |
| File edit | 63.7 |
| Code | 63.6 |
| Reasoning | 60.7 |
| Chat | 59.6 |
| Prose | 57.6 |
| **Weighted average** | **62.6** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 1,006 |
| 8K tokens | 1,617 |
| 16K tokens | 1,618 |
| 32K tokens | 1,612 |

**Time to the first token:** 479 ms (weighted median).

<!-- end of hy4 -->

## Settings and saved runs

One quick run with version [0.7.7](../bench-results/v0.7.7/README.md), a context of 131,072 tokens and up to three guesses from the draft model · [the model](../MODELS.md#hy41-flash)
