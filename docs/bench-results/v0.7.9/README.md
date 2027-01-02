# BetterBench of Pyroclast 0.7.9

Hy4.1 Flash and DeepSeek V4.1 Flash, the two models whose own code changed most, made on 2027-01-02 with a build from the morning before the release. Of what changed for them after that, it lacks the
faster choice of words (#262) and a corrected wait in a kernel of Hy4.1. The other models were not measured again: for them [0.7.6](../v0.7.6/README.md) stands.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run: expect a few percent of difference.

| Model | Writes | First word | Reads 2K | Reads 8K | Reads 16K | Reads 32K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hy4.1 Flash, IQ2_M, 0.7.7 | 62.6 | 479 ms | 1,006 | 1,617 | 1,618 | 1,612 |
| Hy4.1 Flash, IQ2_M, 0.7.9 | **65.2** | **390 ms** | **1,019** | **2,188** | **2,149** | **2,218** |
| DeepSeek V4.1 Flash, GSQ-RCO IQ2_XXS, 0.7.6 | 47.9 | 886 ms | 637 | 1,532 | 2,105 | 2,700 |
| DeepSeek V4.1 Flash, GSQ-RCO IQ2_XXS, 0.7.9 | **51.7** | **864 ms** | not measured again | | | |

**`deepseek-reading.json` is the run of 0.7.6**, so that the charts have a number: `pyroclast bench` read a prompt of 32K tokens as fast as before (about 2,720 tokens per second).

**NemoChonk**, `pyroclast bench` with the same prompt of 32K tokens, two starts of each build in turns, two rounds each: 5,776 to 5,967 tokens per second without #262 and #263, 5,966 to 6,020 with them.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass.
