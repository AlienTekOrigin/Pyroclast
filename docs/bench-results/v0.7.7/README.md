# BetterBench of Pyroclast 0.7.7

Only Hy4.1 Flash, which is new, made on 2027-01-02 with `python tools/version_bench.py` and a build from shortly before the release. For the other models [0.7.6](../v0.7.6/README.md) stands: the code for the
graphics card is the same to the last instruction, except for DeepSeek's prompts and Muse Glimmer's files in Q8_0.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run: expect a few percent of difference.

| Model | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hy4.1 Flash, IQ2_M | 62.6 | 1,006 | 1,617 | 1,618 | 1,612 |

**DeepSeek V4.1 Flash**, `pyroclast bench` with a prompt of 16K tokens: 0.7.6 reads 1,987 tokens per second, 0.7.7 2,043 and 2,030. It writes as fast as before.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass.
