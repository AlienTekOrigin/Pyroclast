# Why reading slowed down with long prompts, 2026-12-22

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. Model: Qwen4 35B-A3B, 8-bit (`UD-Q8_K_XL`).

## The cause

Every token of Qwen4 looks at the 512 best blocks of four earlier tokens. To find them it has to score all blocks, so this work grows with the length of the
chat. Pyroclast scored them with ordinary instructions and then sorted all scores in several passes.

| Per 16,384 tokens, 131,072 tokens into a chat | Before | Now |
| --- | ---: | ---: |
| Finding the blocks, alone on the graphics card (`search-test`) | 740 ms | 146 ms |

## The fix

The matrix units now score all blocks, with slightly rounded numbers. The rounding error has a known limit, so it is certain which blocks could still be among the best 512:
usually 530 to 600. Only these are scored again with the old arithmetic, and the choice is made from those scores. It is the same as before, down to the last tie.
If too many blocks are too close to call, all are scored the old way.

## Speed

| Prompt | Before | Now | |
| --- | ---: | ---: | ---: |
| 131,072 tokens (`pyroclast bench`, 2 rounds) | 5,951 tok/s | 6,682 tok/s | +12% |

<!-- against avalon -->

## Checks

- `pyroclast search-test`: the old and the new way choose the same blocks for six kinds of made-up data (also equal keys, and queries without any match) at six lengths
  up to 131,070 tokens, and with `--kv int8`, `nvfp4` and `q4_0`.
- `pyroclast same` with prompts of 30,000 and 110,000 tokens at three temperatures: the same texts before and after.
- The limit of the rounding error, checked on the processor in 56 cases: off by 5 steps at most, 36 are allowed for.
- `PYROCLAST_PROMPT_SEARCH=old` brings the old way back, for comparing. RDNA 2 has no matrix units and still uses it.
