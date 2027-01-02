# DeepSeek V4.1 Flash: benchmarks

[← All models](../BENCHMARKS.md)

The 2-bit file (GSQ-RCO IQ2_XXS) with its draft model, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D, 96 GB of RAM and a WD_BLACK SN850X. The model is larger
than graphics memory and RAM together: a third of its experts and its word table stay on the SSD, so the drive matters. There is no comparison: Avalon
(24 December 2026) does not know this kind of model and stops with "unknown model architecture: 'deepseek41'".

<!-- deepseek: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| Math | 60.5 |
| File edit | 57.0 |
| Summary | 54.6 |
| JSON | 54.0 |
| Code | 52.3 |
| Prose | 49.8 |
| Reasoning | 46.4 |
| Chat | 44.1 |
| **Weighted average** | **51.7** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 637 |
| 8K tokens | 1,532 |
| 16K tokens | 2,105 |
| 32K tokens | 2,700 |

**Time to the first token:** 864 ms (weighted median).

<!-- end of deepseek -->

## Settings and saved runs

One quick run with version [0.7.6](../bench-results/v0.7.6/README.md). Before that [0.5.11: settings, checks and raw results](../bench-results/v0.5.11/README.md) · [the model](../MODELS.md#deepseek-v41-flash)
