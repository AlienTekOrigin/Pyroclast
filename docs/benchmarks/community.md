# Measured by users

[← All benchmarks](../BENCHMARKS.md)

Speeds that owners of other PCs posted in issues and pull requests, open and closed. Thank you all! Each number links to its report, where you find the details.

[Fastest by model](#fastest-by-model) · [By graphics card](#by-graphics-card) · [Not in Pyroclast yet](#with-code-that-is-not-in-pyroclast-yet) · [Add yours](#add-yours)

<!-- chart: filled in by tools/community.py -->

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/community-dark.svg">
  <img src="../img/community-light.svg" width="880" alt="Fastest speeds reported by users, in tokens per second. Qwen4 35B-A3B: RX 7900 XTX writes 303, reads 8,211; RX 7900 XT writes 221, reads 5,665; RX 9060 XT writes 172, reads 2,185; RX 9070 XT writes 150, reads 2,143; RX 6800 XT writes 110, reads 2,328; RX 6800M writes 66, reads 1,444. NemoChonk Nano 95B: RX 7900 XTX writes 172, reads 4,973; RX 7900 XT writes 143, reads 4,031; RX 9060 XT writes 124; RX 6950 XT writes 99, reads 1,665; RX 9070 XT writes 81, reads 5,063; RX 7800 XT writes 80, reads 2,961; RX 6800 XT writes 73, reads 1,574; RX 6800M writes 59, reads 757. Muse Glimmer 1.5 30B: RX 7900 XTX writes 217, reads 1,543; RX 9070 XT writes 174, reads 1,488; RX 7800 XT writes 126, reads 815; RX 9060 XT writes 117, reads 837; RX 7900 XT writes 102 to 107, reads 1,297; RX 6800 XT writes 61, reads 231. Qwen3.8-Flash-Next: RX 6800 XT writes 38, reads 925.">
</picture>

<!-- end of chart -->

**Read these numbers with care.** Everybody used their own PC, file, version and test, and many ran only once. Newer versions are often faster than the one in the table.
How fast a model writes also depends on the text: code goes faster than a story. For speeds measured the same way, see [the other benchmarks](../BENCHMARKS.md).

- **Writes** is in tokens per second, the median where several rounds were posted. If a test had several prompt lengths, it is the one closest to 8,000 tokens. Two numbers are the lowest and the highest.
- **Reads up to** is the fastest reading speed in the report, also a median where there were several rounds, with the length of that prompt in brackets.
- `bench` and `tune` are Pyroclast's own commands, and [`tools/bench.py`](../../tools/bench.py) asks a running server.

## Fastest by model

<!-- summary: filled in by tools/community.py -->

**Qwen4 35B-A3B**

| Graphics card | Writes, tokens/s | File | Reads up to, tokens/s | File |
| --- | ---: | --- | ---: | --- |
| RX 7900 XTX | **303** | Unbound Q4_K_M, [#153](https://github.com/AlienTekOrigin/Pyroclast/issues/153) | 8,211 (8K) | Unbound Q4_K_M, [#153](https://github.com/AlienTekOrigin/Pyroclast/issues/153) |
| RX 7900 XT | **221** | Unsloth UD-Q3_K_XL, [#29](https://github.com/AlienTekOrigin/Pyroclast/issues/29) | 5,665 (32K) | GSQ-RCO IQ3_XXS, [#37](https://github.com/AlienTekOrigin/Pyroclast/issues/37) |
| RX 9060 XT | **172** | Unsloth UD-Q3_K_XL, [#44](https://github.com/AlienTekOrigin/Pyroclast/issues/44) | 2,185 (8K) | Unsloth UD-Q3_K_XL, [#44](https://github.com/AlienTekOrigin/Pyroclast/issues/44) |
| RX 9070 XT | **150** | Unbound Q4_K_M, [#48](https://github.com/AlienTekOrigin/Pyroclast/issues/48) | 2,143 | Unbound Q4_K_M, [#48](https://github.com/AlienTekOrigin/Pyroclast/issues/48) |
| RX 6800 XT | **110** | Unsloth UD-Q4_K_XL, [#26](https://github.com/AlienTekOrigin/Pyroclast/issues/26) | 2,328 (32K) | Unsloth UD-Q4_K_XL, [#26](https://github.com/AlienTekOrigin/Pyroclast/issues/26) |
| RX 6800M | **66** | QUASAR Q5_K_M, [#125](https://github.com/AlienTekOrigin/Pyroclast/issues/125) | 1,444 (8K) | QUASAR Q5_K_M, [#125](https://github.com/AlienTekOrigin/Pyroclast/issues/125) |

**NemoChonk Nano 95B**

| Graphics card | Writes, tokens/s | File | Reads up to, tokens/s | File |
| --- | ---: | --- | ---: | --- |
| RX 7900 XTX | **172** | UD-Q4_K_XL, [#152](https://github.com/AlienTekOrigin/Pyroclast/issues/152) | 4,973 (66K) | MXFP4, [#25](https://github.com/AlienTekOrigin/Pyroclast/issues/25) |
| RX 7900 XT | **143** | GSQ-RCO IQ3_XXS, [#155](https://github.com/AlienTekOrigin/Pyroclast/issues/155) | 4,031 (16K) | GSQ-RCO IQ3_XXS, [#155](https://github.com/AlienTekOrigin/Pyroclast/issues/155) |
| RX 9060 XT | **124** | IQ3_S, [#101](https://github.com/AlienTekOrigin/Pyroclast/issues/101) |  |  |
| RX 6950 XT | **99** | MXFP4, [#120](https://github.com/AlienTekOrigin/Pyroclast/issues/120) | 1,665 (8K) | MXFP4, [#120](https://github.com/AlienTekOrigin/Pyroclast/issues/120) |
| RX 9070 XT | **81** | MXFP4, [#77](https://github.com/AlienTekOrigin/Pyroclast/issues/77) | 5,063 (15K) | MXFP4, [#77](https://github.com/AlienTekOrigin/Pyroclast/issues/77) |
| RX 7800 XT | **80** | file not named, [#49](https://github.com/AlienTekOrigin/Pyroclast/issues/49) | 2,961 (8K) | file not named, [#49](https://github.com/AlienTekOrigin/Pyroclast/issues/49) |
| RX 6800 XT | **73** | MXFP4, [#26](https://github.com/AlienTekOrigin/Pyroclast/issues/26) | 1,574 (8K) | MXFP4, [#26](https://github.com/AlienTekOrigin/Pyroclast/issues/26) |
| RX 6800M | **59** | GSQ-RCO IQ2_S, [#122](https://github.com/AlienTekOrigin/Pyroclast/issues/122) | 757 (8K) | GSQ-RCO IQ2_S, [#122](https://github.com/AlienTekOrigin/Pyroclast/issues/122) |

**Muse Glimmer 1.5 30B**

| Graphics card | Writes, tokens/s | File | Reads up to, tokens/s | File |
| --- | ---: | --- | ---: | --- |
| RX 7900 XTX | **217** | GSQ-RCO IQ3_S, [#160](https://github.com/AlienTekOrigin/Pyroclast/issues/160) | 1,543 (8K) | GSQ-RCO IQ3_S, [#160](https://github.com/AlienTekOrigin/Pyroclast/issues/160) |
| RX 9070 XT | **174** | GSQ-RCO IQ3_XXS, [#81](https://github.com/AlienTekOrigin/Pyroclast/issues/81) | 1,488 (8K) | GSQ-RCO IQ3_XXS, [#81](https://github.com/AlienTekOrigin/Pyroclast/issues/81) |
| RX 7800 XT | **126** | GSQ-RCO IQ3_XXS, [#41](https://github.com/AlienTekOrigin/Pyroclast/issues/41) | 815 (8K) | GSQ-RCO IQ3_XXS, [#41](https://github.com/AlienTekOrigin/Pyroclast/issues/41) |
| RX 9060 XT | **117** | GSQ-RCO IQ3_S, [#76](https://github.com/AlienTekOrigin/Pyroclast/issues/76) | 837 (8K) | GSQ-RCO IQ3_S, [#76](https://github.com/AlienTekOrigin/Pyroclast/issues/76) |
| RX 7900 XT | **102 to 107** | INT4, [#51](https://github.com/AlienTekOrigin/Pyroclast/issues/51) | 1,297 (4K) | INT4, [#51](https://github.com/AlienTekOrigin/Pyroclast/issues/51) |
| RX 6800 XT | **61** | GSQ-RCO IQ3_XXS, [#70](https://github.com/AlienTekOrigin/Pyroclast/issues/70) | 231 (8K) | GSQ-RCO IQ3_XXS, [#70](https://github.com/AlienTekOrigin/Pyroclast/issues/70) |

**Qwen3.8-Flash-Next**

| Graphics card | Writes, tokens/s | File | Reads up to, tokens/s | File |
| --- | ---: | --- | ---: | --- |
| RX 6800 XT | **38** | GSQ-RCO IQ3_S, [#114](https://github.com/AlienTekOrigin/Pyroclast/issues/114) | 925 (32K) | GSQ-RCO IQ3_S, [#114](https://github.com/AlienTekOrigin/Pyroclast/issues/114) |

<!-- end of summary -->

## By graphics card

Fastest writing first; reports with reading only are at the end.

<!-- cards: filled in by tools/community.py -->

### RX 7900 XTX

24 GB, RDNA 3

**Qwen4 35B-A3B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **303** | 8,211 (8K) | Unbound Q4_K_M | Ryzen 7 9800X3D, 64 GB, Arch Linux | 0.6.4 | `bench` with `--kv int8 --reserve 4.5 --table ram`, middle one of three rounds: 267.6, 302.8 and 334.1 | [#153](https://github.com/AlienTekOrigin/Pyroclast/issues/153), cwtopel |
| **255** | 6,400 (8K) | Unbound Q4_K_M | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.5.12 | own script, three questions, twice each | [#75](https://github.com/AlienTekOrigin/Pyroclast/issues/75), ppkrol |
| **202** | 6,930 (6K) | Unsloth UD-Q4_K_XL | Ryzen 7 5700X, 92 GB, Ubuntu, card at 315 W | 0.2.0 with #15 | `tools/bench.py`. Writes 231 after a short question, 192 after 22K | [#16](https://github.com/AlienTekOrigin/Pyroclast/issues/16), tuukka-miettinen |
| **199 to 329** | 6,990 (32K) | GSQ-RCO IQ3_S | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 220, Polish prose 199, new code 325, JSON 329. All experts on the card, word table on the SSD | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
| **190 to 320** | 6,100 (40K) | GSQ-RCO IQ3_XXS | Ryzen 9 7950X3D, 32 GB, Ubuntu | 0.2.2 with #33, part of 0.4.1 | `bench`, word table on the SSD | [#33](https://github.com/AlienTekOrigin/Pyroclast/issues/33), D4rkTT |
| **187** | 7,213 (8K) | Swift, Q8_K_XL | Ryzen 5 5600, 96 GB DDR4, Ubuntu 26.04 | 0.6.4 | `bench`, middle one of three rounds: 153.5, 186.5 and 191.4 | [#152](https://github.com/AlienTekOrigin/Pyroclast/issues/152), iwzoo |
| **178 to 188** | 6,423 (32K) | Unsloth UD-Q4_K_XL | Xeon E5-2680 v4, Ubuntu | 0.6.3 with `lto = "fat"` | writes 187.9 after 8K, 178.3 after 32K; 186.0 and 178.0 with 0.6.25 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), petzlux |
| **178 to 237** | 6,841 (8K) | Unbound Q4_K_M | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 182, Polish prose 178, new code 192, JSON 237. With #128, part of 0.6.4: 193, 179, 256 and 283 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
| **171 to 245** |  | Unsloth UD-Q6_K_XL | 12 cores with AVX-512, 32 GB, Linux | not named, 24 December | 14 answers: 171 for stories, 245 for a calculator in HTML (medians) | [#50](https://github.com/AlienTekOrigin/Pyroclast/issues/50), FasterFall |
| **167 to 228** | 6,932 (32K) | Unsloth UD-Q4_K_XL, Dynamic v3.5 | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 172, Polish prose 171, new code 167, JSON 228. With #128, part of 0.6.4: 190, 177, 196 and 291 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
| **150 to 180** | 7,000 | Unsloth UD-Q8_K_XL | 12 cores with AVX-512, 32 GB, Linux | not named, 23 December | rough values from use, reading 5,000 to 7,000 | [#42](https://github.com/AlienTekOrigin/Pyroclast/issues/42), FasterFall |
| **97** | 6,314 (22K) | Unsloth UD-Q8_K_XL | Ryzen 7 5700X, 92 GB, Ubuntu, card at 315 W | 0.2.0 with #15 | `tools/bench.py`. Writes 132 after a short question, 94 after 22K | [#16](https://github.com/AlienTekOrigin/Pyroclast/issues/16), tuukka-miettinen |
|  | 7,097 (66K) | Unsloth UD-Q4_K_XL | Ryzen 7 5800X3D, 128 GB, Windows | 0.4.1 with #25, part of 0.5.0 | `bench`. 500,000 tokens: 6,636 | [#25](https://github.com/AlienTekOrigin/Pyroclast/issues/25), noctrex |
|  | 6,633 (8K) | a finetune in NVFP4 | Ryzen 9 7950X3D, 32 GB, Linux | 0.2.0 with #22, part of 0.2.2 | `bench`, without draft head | [#22](https://github.com/AlienTekOrigin/Pyroclast/issues/22), D4rkTT |

**Muse Glimmer 1.5 30B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **217** | 1,543 (8K) | GSQ-RCO IQ3_S | Ryzen 7 9800X3D, 64 GB, Arch Linux | 0.6.8 | `bench --pp 8000 --tg 256 --rounds 3 --guess 5`, middle one of three rounds: 204.0, 217.1 and 277.1 | [#160](https://github.com/AlienTekOrigin/Pyroclast/issues/160), cwtopel |
| **159** | 1,428 (8K) | INT4 | Ryzen 7 3700X, 64 GB DDR4, Ubuntu, card at 303 W | 0.5.9 | `bench` | [#90](https://github.com/AlienTekOrigin/Pyroclast/issues/90), NickyADuck |
| **154** | 582 (262K) | INT4 | Ryzen 9 9950X3D, 96 GB, Windows 11 | 0.5.2 with #40, part of 0.6.2 | `bench`: writes after 40K tokens, reads 262K | [#40](https://github.com/AlienTekOrigin/Pyroclast/issues/40), noctrex |
| **154** | 1,505 (8K) | INT4 | Ryzen AI 9 365, 48 GB, Windows 11, card outside the PC over OCuLink | 0.5.9 writing, 0.6.1 reading | one answer of 822 tokens. A short correction of code: 419. A prompt of 130,010 tokens: reads 954 | [#102](https://github.com/AlienTekOrigin/Pyroclast/issues/102), Cosyurt |
| **96** | 1,327 (2K) | Unbound Q4_K_M | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.5.12 | own script. Part of it probably lay in RAM, [fixed in 0.6.1](https://github.com/AlienTekOrigin/Pyroclast/issues/79) | [#75](https://github.com/AlienTekOrigin/Pyroclast/issues/75), ppkrol |
| **57 to 224** | 1,478 (2K) | Unsloth UD-Q4_K_XL | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 88, Polish prose 57, new code 163, JSON 224 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
| **53 to 176** | 1,473 (2K) | Unbound Q4_K_M | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 67, Polish prose 53, new code 139, JSON 176 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
|  | 1,374 (33K) | UD-Q4_K_XL | Linux, card at 300 W | 0.6.23 | `bench`, one round. Unbound Q4_K_M: 1,347 | [#107](https://github.com/AlienTekOrigin/Pyroclast/issues/107), fritanga |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **172** | 4,770 (8K) | UD-Q4_K_XL | Ryzen 5 5600, 96 GB DDR4, Ubuntu 26.04 | 0.6.4 | `bench`, middle one of three rounds: 141.6, 171.9 and 185.6 | [#152](https://github.com/AlienTekOrigin/Pyroclast/issues/152), iwzoo |
| **172** |  | MXFP4 | Ryzen 9 7900X, 64 GB DDR5, Windows 11 | 25 December with #73, part of 0.6.2 | `tune`, four chats | [#73](https://github.com/AlienTekOrigin/Pyroclast/issues/73), CodeXTF2 |
| **171 to 197** | 3,625 (96K) | UD-Q8_K_XL | 12 cores with AVX-512, 32 GB, Linux | 0.5.3 with a change for long chats | own prompts: answers of 55,037 and 21,347 tokens, part of the experts on the SSD | [#42](https://github.com/AlienTekOrigin/Pyroclast/issues/42), FasterFall |
| **160** | 4,862 (12K) | MXFP4 | Core i5-13500, 64 GB DDR4, Linux | 0.5.3 with own changes | BetterBench `--quick`. [162.6 with 0.6.22](https://github.com/AlienTekOrigin/Pyroclast/issues/99) in one answer of 3,000 tokens | [#47](https://github.com/AlienTekOrigin/Pyroclast/issues/47), KikDaCat |
| **145** | 4,593 (8K) | GSQ-RCO IQ3_S | Ryzen 7 3800X, 64 GB DDR4, Arch Linux in Docker, card at 305 W | 0.6.23 | `bench`. With `tools/bench.py`: writes 106 to 113 | [#104](https://github.com/AlienTekOrigin/Pyroclast/issues/104), Fluorax |
| **143** | 3,613 (4K) | MXFP4 | Ryzen 9 7950X3D, 64 GB DDR5, Windows 11 | before 0.1.0 | `tools/bench.py`. Writes 161 after a short question, 132 after 16K | [#2](https://github.com/AlienTekOrigin/Pyroclast/issues/2), 1RAFAL |
| **138** | 3,322 (16K) | Heretic, MXFP4 | Xeon E5-2698B v3, Linux | not named, 22 December | short question, 4K and 16K. Writes 149 after a short question, 120 after 16K | [#1](https://github.com/AlienTekOrigin/Pyroclast/issues/1), linzziy |
| **130** | 4,869 (16K) | GSQ-RCO IQ3_S | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.5.12 with #82, part of 0.6.2 | `tune`, three rounds: 123, 133 and 130 | [#82](https://github.com/AlienTekOrigin/Pyroclast/issues/82), ppkrol |
| **123** | 4,795 (8K) | Unsloth UD-Q4_K_XL | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.5.12 | own script. A chat of 476,344 tokens: reads 3,956, writes 78 to 98 | [#75](https://github.com/AlienTekOrigin/Pyroclast/issues/75), ppkrol |
| **121** | 4,892 (32K) | CreeJee Heretic, UD-Q4_K_XL | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.5.12 | own script | [#75](https://github.com/AlienTekOrigin/Pyroclast/issues/75), ppkrol |
| **120 to 159** | 4,410 (16K) | Uncensored, MXFP4 | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 144, Polish prose 159, new code 120, JSON 156 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
| **114** | 4,222 (16K) | official MXFP4 | Ryzen 5 7600, 187 GB DDR5, Fedora | 0.2.0 with #14, part of 0.2.2 | `tools/bench.py`. Writes 123 after a short question, 109 after 16K | [#14](https://github.com/AlienTekOrigin/Pyroclast/issues/14), kpolo528491 |
| **112** | 3,589 (16K) | MXFP4 | Ryzen 9 5950X, 128 GB DDR4, Linux | before 0.1.0 | `tools/bench.py`. Writes 127 after a short question, 110 after 16K | [#4](https://github.com/AlienTekOrigin/Pyroclast/issues/4), tanc |
| **110** |  | file not named | DDR4-2666 | not named, 24 December | at 256K. At 512K: 98.7 | [#52](https://github.com/AlienTekOrigin/Pyroclast/issues/52), mimimiflapjack-gif |
| **110 to 145** | 4,356 (16K) | GSQ-RCO IQ3_S | Ryzen 7 5800X3D, 64 GB DDR4, Windows 11 | 0.6.3 | own script, no thinking: English prose 139, Polish prose 144, new code 110, JSON 145 | [#130](https://github.com/AlienTekOrigin/Pyroclast/issues/130), ppkrol |
| **91** | 4,088 (16K) | MXFP4 | Ryzen 7 5700X, 92 GB, Ubuntu, card at 315 W | 0.2.0 with #15 and #17 to #20 | `tools/bench.py`. Writes 118 after a short question, 93 after 16K | [#20](https://github.com/AlienTekOrigin/Pyroclast/issues/20), tuukka-miettinen |
| **19** |  | MXFP4 | Ryzen AI 9 365, 48 GB, Windows 11, card outside the PC over OCuLink | 0.6.1 | one answer of 160 tokens right after the start, limited to 20 GB of RAM, 5,696 experts on the SSD | [#101](https://github.com/AlienTekOrigin/Pyroclast/issues/101), Cosyurt |
|  | 4,973 (66K) | MXFP4 | Ryzen 7 5800X3D, 128 GB, Windows | 0.4.1 with #25, part of 0.5.0 | `bench`. 500,000 tokens: 3,535. 1,000,000 tokens: 2,581 | [#25](https://github.com/AlienTekOrigin/Pyroclast/issues/25), noctrex |
|  | 4,230 (66K) | file not named | Ryzen 9 9950X, Linux, card at PCIe 4.0 x8 | 22 December with #25, part of 0.5.0 | `bench`. 500,000 tokens: 3,086. 1,000,000 tokens: 2,336 | [#25](https://github.com/AlienTekOrigin/Pyroclast/issues/25), iojeda |
|  | 4,157 (4K) | MXFP4 | Ryzen 7 3700X, 64 GB DDR4, Ubuntu, card at 303 W | 0.6.1 with #109, part of 0.6.25 | `bench`, three rounds: 3,293, 4,157 and 4,347 | [#109](https://github.com/AlienTekOrigin/Pyroclast/issues/109), NickyADuck |

### RX 7900 XT

20 GB, RDNA 3

**Qwen4 35B-A3B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **221** | 4,917 (27K) | Unsloth UD-Q3_K_XL | Ryzen 7 7700, 32 GB, Windows 11 | 0.4.0 | own prompts after 8K. In OpenCode: 234 over 9 minutes | [#29](https://github.com/AlienTekOrigin/Pyroclast/issues/29), tanzim-vibecoder |
| **215 to 226** | 5,665 (32K) | GSQ-RCO IQ3_XXS | Ryzen 7 7700, 32 GB, Windows 11 | 0.5.0 | own prompts after 8K. In OpenCode: 234 and 241 | [#37](https://github.com/AlienTekOrigin/Pyroclast/issues/37), tanzim-vibecoder |
| **180** | 4,844 (32K) | Unsloth UD-Q4_K_XL | Ryzen 7 7700, 32 GB, Windows 11 | 0.2.0, branch low-end | own prompts after 8K. With `--kv int8`: writes 184, reads up to 5,413. In OpenCode: 216 | [#29](https://github.com/AlienTekOrigin/Pyroclast/issues/29), tanzim-vibecoder |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **143** | 4,031 (16K) | GSQ-RCO IQ3_XXS | Ryzen 7 9700X, 64 GB DDR5, Debian 13 in Docker | 0.6.5 | `tools/bench.py`, with `--ram 42`. Writes 157 after a short question, 138 after 16K | [#155](https://github.com/AlienTekOrigin/Pyroclast/issues/155), epic0421 |

**Muse Glimmer 1.5 30B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **102 to 107** | 1,297 (4K) | INT4 | Ryzen 7 7700, 32 GB, Windows 11 | 0.5.5 | own prompts after 8K, four settings. After 32K: 71 to 92 | [#51](https://github.com/AlienTekOrigin/Pyroclast/issues/51), tanzim-vibecoder |

### RX 9070 XT

16 GB, RDNA 4

**Muse Glimmer 1.5 30B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **174** | 1,488 (8K) | GSQ-RCO IQ3_XXS | Ryzen 7 9700X, 60 GB, CachyOS | 0.5.12 | `bench` | [#81](https://github.com/AlienTekOrigin/Pyroclast/issues/81), RIMDONT |

**Qwen4 35B-A3B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **150** | 2,143 | Unbound Q4_K_M | 64 GB, Windows 11 | 0.5.4 | own prompts, with `PYROCLAST_LOCK=8` | [#48](https://github.com/AlienTekOrigin/Pyroclast/issues/48), iandelaney |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **81** | 5,063 (15K) | MXFP4 | Ryzen 7 5800X, 78 GB DDR4, Arch Linux | 0.5.12 | `tools/bench.py`. Short answers in an own script: 101. A chat of 605,121 tokens: reads 3,481, writes 58 | [#77](https://github.com/AlienTekOrigin/Pyroclast/issues/77), oblivionisathan-boop |

### RX 7800 XT

16 GB, RDNA 3

**Muse Glimmer 1.5 30B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **126** | 815 (8K) | GSQ-RCO IQ3_XXS | Ryzen 9 9950X, 64 GB, Linux | 0.5.11 | `bench`. After 120,000 tokens: reads 549, writes 124 | [#41](https://github.com/AlienTekOrigin/Pyroclast/issues/41), altanozlu |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **80** | 2,961 (8K) | file not named | Ryzen 9 9950X, 64 GB, Linux | 0.5.4 | `bench` | [#49](https://github.com/AlienTekOrigin/Pyroclast/issues/49), altanozlu |
| **51 to 53** |  | MXFP4 | Xeon W-2135, 62 GB | 0.5.12, branch several-chats | **three answers at once**, each at this speed: 155.5 together | [#69](https://github.com/AlienTekOrigin/Pyroclast/issues/69), TheSivart |

### RX 9060 XT

16 GB, RDNA 4

**Qwen4 35B-A3B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **172** | 2,185 (8K) | Unsloth UD-Q3_K_XL | Core i5-14600KF, 32 GB DDR4, Windows 11 | 0.5.3 | `bench` | [#44](https://github.com/AlienTekOrigin/Pyroclast/issues/44), dsErickOD |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **124** |  | IQ3_S | Windows | 0.6.22 | about this fast in one answer, experts on the SSD | [#101](https://github.com/AlienTekOrigin/Pyroclast/issues/101), ciskje |

**Muse Glimmer 1.5 30B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **117** | 837 (8K) | GSQ-RCO IQ3_S | Core i5-14600KF, 96 GB DDR4, Windows 11 | 0.5.12 | `bench` | [#76](https://github.com/AlienTekOrigin/Pyroclast/issues/76), dsErickOD |

### RX 6950 XT

16 GB, RDNA 2

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **99** | 1,665 (8K) | MXFP4 | Ryzen 7 5800X3D, 64 GB, Debian 13 | 0.6.25 | `bench`, middle one of three rounds | [#120](https://github.com/AlienTekOrigin/Pyroclast/issues/120), boerak |

### RX 6800 XT

16 GB, RDNA 2

**Qwen4 35B-A3B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **110** | 2,328 (32K) | Unsloth UD-Q4_K_XL | Ryzen 7 5800X3D, 96 GB, Windows 10 | 0.2.0, branch rdna2 | `bench`. After 32K: writes 92 | [#26](https://github.com/AlienTekOrigin/Pyroclast/issues/26), maxrightgame |
| **107** | 1,303 | Unsloth UD-IQ4_NL | Ryzen 7 5700X, 64 GB DDR4, Ubuntu | 0.6.3 with `lto = "fat"` | 56 requests of an agent, up to 160,000 tokens long | [#128](https://github.com/AlienTekOrigin/Pyroclast/issues/128), de0rc |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **73** | 1,574 (8K) | MXFP4 | Ryzen 7 5800X3D, 96 GB, Windows 10 | 0.2.0, later on 22 December | `bench` | [#26](https://github.com/AlienTekOrigin/Pyroclast/issues/26), maxrightgame |

**Muse Glimmer 1.5 30B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **61** | 231 (8K) | GSQ-RCO IQ3_XXS | Ryzen 7 5800X3D, 96 GB, Windows 10 | 0.5.11 | `bench`. After 32K: reads 141, writes 39 | [#70](https://github.com/AlienTekOrigin/Pyroclast/issues/70), maxrightgame |

**Qwen3.8-Flash-Next**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **38** | 925 (32K) | GSQ-RCO IQ3_S | Ryzen 7 5800X3D, 96 GB, Windows 10 | 0.6.25 | `bench`, word table on the SSD. After 32K: writes 29 | [#114](https://github.com/AlienTekOrigin/Pyroclast/issues/114), maxrightgame |

### RX 6800M

12 GB, RDNA 2, in laptops

**Qwen4 35B-A3B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **66** | 1,444 (8K) | QUASAR Q5_K_M | Laptop, Ryzen 9 5900HX, 32 GB DDR4, openSUSE Leap 16 | 0.6.25 | `bench`, middle one of three rounds: 57.8, 66.4 and 78.5. Word table on the SSD | [#125](https://github.com/AlienTekOrigin/Pyroclast/issues/125), mamei16 |

**NemoChonk Nano 95B**

| Writes | Reads up to | File | PC | Pyroclast | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- | --- |
| **59** | 757 (8K) | GSQ-RCO IQ2_S | Laptop, Ryzen 9 5900HX, 32 GB DDR4, openSUSE Leap 16 | 0.6.25 | `bench`, middle one of three rounds. On the page, with `--kv k6v4`: reads 15K at 983 | [#122](https://github.com/AlienTekOrigin/Pyroclast/issues/122), mamei16 |

<!-- end of cards -->

## With code that is not in Pyroclast yet

These were measured with changes from pull requests that have not been merged, so you will not get the same with the current version.

| Writes | Reads up to | Model | Card and PC | How it was measured | Report |
| ---: | ---: | --- | --- | --- | --- |
| **87 to 89** | 3,457 (16K) | Qwen3.8-Flash-Next, Swift 1.5, GSQ-RCO IQ3_S | RX 7900 XTX, Ryzen 9 5950X, 125 GB, Linux | `bench` | [#66](https://github.com/AlienTekOrigin/Pyroclast/pull/66), tanc |
| **34 to 46** | 951 (36K) | Qwen3.8-Flash-Next, UD-Q4_K_XL | RX 7900 XTX, 32 GB, part of the experts on the SSD | eight answers to own prompts | [#80](https://github.com/AlienTekOrigin/Pyroclast/pull/80), FasterFall |
| **194** | 822 (8K) | Muse Glimmer 1.5 30B, GSQ-RCO IQ3_S, chat memory in 8 bits | RX 9060 XT | `bench`. Pyroclast has its own `--kv int8` for Muse since 0.6.2 | [#88](https://github.com/AlienTekOrigin/Pyroclast/pull/88), dsErickOD |

## Add yours

Results from any card are welcome, above all from one that is not listed. With no server running:

```sh
pyroclast check --at 3000 --n 12       # are the answers right?
pyroclast bench --pp 8000 --tg 256     # how fast is it?
```

Add `--model` with the name or the file if it is not NemoChonk. Then [open an issue](https://github.com/AlienTekOrigin/Pyroclast/issues/new) with everything they print, your card, processor, RAM and system.
