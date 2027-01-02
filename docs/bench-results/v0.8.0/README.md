# BetterBench of Pyroclast 0.8.0

Agnes 3.1 Flash, which is new in this version, made on 2027-01-02. The kernels of the other models did not change, so they were not measured again: [0.7.9](../v0.7.9/README.md) stands for Hy4.1 Flash and DeepSeek,
[0.7.6](../v0.7.6/README.md) for the rest.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run: expect a few percent of difference.

| Model | Writes | First word | Reads 2K | Reads 8K | Reads 16K | Reads 32K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agnes 3.1 Flash, IQ2_XXS | **263.6** | **142 ms** | **5,908** | **6,479** | **6,873** | **6,784** |

By task it writes 296 tokens per second when it edits files, 288 JSON, 275 summaries, 272 code, 271 maths, 253 reasoning, 220 in a chat and 208 prose.

**Several agents at once** (`--slots 6`, a Python class for each, 400 tokens at temperature 0, one run each): one writes 324 tokens per second, two 380 in total, four 431, six 468.

**Experts as tight as in the file**, `pyroclast bench` with 16,000 tokens: 95 to 99 passes per second instead of 89 to 93, all 12,288 experts in VRAM instead of 9,505. Kernels of their own for writing with such experts, same text in turns:
255.3 and 256.0 tokens per second before, 260.9 and 260.9 after in the first round, 313.7 and 313.3 before, 323.5 and 322.2 after in the second. Every word was the same. Reading did not change.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass.