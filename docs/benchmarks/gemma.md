# Gemma 4

Measured with BetterBench `--quick` on an RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM, one run per model with Pyroclast [0.7.6](../bench-results/v0.7.6/README.md), one chat. The first run was with [0.7.0](../bench-results/v0.7.0/README.md). [How it is measured](../BENCHMARKS.md)

## 26B-A4B, 4-bit

`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf` with its own draft model. All experts fit on the card.

<!-- gemma-26b-qat: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| JSON | 440.0 |
| Math | 435.4 |
| File edit | 433.8 |
| Code | 417.9 |
| Summary | 408.2 |
| Reasoning | 391.9 |
| Prose | 334.6 |
| Chat | 326.9 |
| **Weighted average** | **404.2** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 6,679 |
| 8K tokens | 7,060 |
| 16K tokens | 6,535 |
| 32K tokens | 5,463 |

**Time to the first token:** 93 ms (weighted median).

<!-- end of gemma-26b-qat -->

## 31B, 4-bit

`gemma-4-31B-it-Q4_K_S.gguf` with its own draft model. A dense model: every word needs nearly the whole file, which is why it writes more slowly than the 26B.

<!-- gemma-31b: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| File edit | 242.5 |
| JSON | 236.2 |
| Math | 208.5 |
| Code | 178.6 |
| Summary | 159.1 |
| Reasoning | 157.4 |
| Chat | 115.3 |
| Prose | 105.1 |
| **Weighted average** | **176.4** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 1,120 |
| 8K tokens | 1,170 |
| 16K tokens | 1,133 |
| 32K tokens | 1,016 |

**Time to the first token:** 203 ms (weighted median).

<!-- end of gemma-31b -->
