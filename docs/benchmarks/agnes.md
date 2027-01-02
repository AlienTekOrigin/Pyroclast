# Agnes 3.1 Flash: benchmarks

[← All models](../BENCHMARKS.md)

The 2-bit file (IQ2_XXS) with the draft head it brings, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM. All of its experts are in graphics memory. Agnes is built like Qwen4 with 48 layers
instead of 40, so each word takes about a fifth more work.

<!-- agnes: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| File edit | 296.0 |
| JSON | 287.5 |
| Summary | 275.0 |
| Code | 271.8 |
| Math | 270.5 |
| Reasoning | 253.4 |
| Chat | 219.6 |
| Prose | 207.5 |
| **Weighted average** | **263.6** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 5,908 |
| 8K tokens | 6,479 |
| 16K tokens | 6,873 |
| 32K tokens | 6,784 |

**Time to the first token:** 142 ms (weighted median).

<!-- end of agnes -->

[Several agents at once, and what the packed experts bring](../bench-results/v0.8.0/README.md)
