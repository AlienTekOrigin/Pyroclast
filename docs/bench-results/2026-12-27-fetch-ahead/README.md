# Reading ahead in the matrix kernels, and experts beside attention

Linux, Ryzen 9 9950X, two RX 7900 XTX (gfx1100), ROCm 10.2, NemoChonk MXFP4, `tools/tp_prefill.py`, port 7990. Median prompt tok/s.

## Two GPUs, before and after all changes of 2026-12-27

Launches in the order old, new, new, old (`final*.pf`). Old is the build before `PYROCLAST_BESIDE`.

| Prompt tokens | old | new | gain of the means |
|---:|---:|---:|---:|
| 1,060 | 4,258 / 4,199 | 4,552 / 4,590 | 8.1% |
| 4,700 | 8,462 / 8,435 | 9,448 / 9,457 | 11.9% |
| 15,120 | 9,072 / 9,035 | 9,993 / 9,993 | 10.4% |
| 34,020 | 8,583 / 8,565 | 9,450 / 9,446 | 10.2% |

The PC has a slower and a faster state, cause unknown: prompts of 1K read at about 4,500 or 6,400 tok/s with the same build. In the
faster one the final build read 15K at 10,134 to 10,154 (`attn4`, `attn6`, `attn7`, `attn10`). Compare only neighbouring launches.

## The changes

- `gemm_ahead` (kernels/gemm.h): the next K step loads into registers while this one is multiplied; the token rows are also spread over the LDS
  banks. Kernels named `*_ahead` are taken instead of their namesakes: dense, shared and attention projections, the GDP projection, the router,
  W2 of the experts. 9,355 to 9,790 tok/s at 15K (`ahead*.pf`, before the router). `PYROCLAST_AHEAD=0` turns it off. Files with other
  formats than Q8_0 and MXFP4 keep most of the old kernels.
- Experts beside attention: up to about 116,000 tokens its scores fit where linear attention has its packed weights, so the experts can run
  meanwhile. 15K: 9,916 to 9,934 without, 10,134 to 10,154 with (`attn5` to `attn10`). `PYROCLAST_BESIDE_ATTENTION=0` turns it off.
- One GPU, `PYROCLAST_AHEAD` 0, 1, 1, 0 at 15K: 5,232, 5,581, 5,583, 5,156 (`one-*.pf` keeps the last launch of each).

## Alone (`shapes.txt`, `tools/gdp-shapes`)

All outputs equal to the last bit. W1 of the experts gained nothing. Skipping the empty rows of half-full expert groups won up to 57% alone and
nothing in the engine, whether in the same kernels (more registers, fewer groups at once) or in launches of their own; removed.

## Checks

`PYROCLAST_CHECK_BESIDE=1`: experts beside the mixers equal those computed alone, to the last bit. `ep-smoke`, 15,000 tokens, last 100 compared
with one GPU of the old build: passed three times, worst KL 0.011, ranks identical. 208 unit tests, all 49 checks of `tools/server_test.py`.
