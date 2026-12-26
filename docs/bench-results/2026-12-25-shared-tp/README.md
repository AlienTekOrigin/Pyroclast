## Shared expert prefill

Ryzen 9 9950X, two RX 7900 XTX, gfx1100 release build. NemoChonk Nano
95B A7B Preview Uncensored MXFP4_MOE with MTP, dense, output and linear
attention TP, 131072 context, 2 GiB reserve. `tools/tp_prefill.py` ran
with fresh servers, changing the prompt prefix, one warmup and three
uncached samples per size. Median prompt tokens/s:

| Tokens | base | splitcheck | finalcheck | base2 |
| ---: | ---: | ---: | ---: | ---: |
| 1060 | 3865 | 3168 | 3737 | 3650 |
| 4700 | 6231 | 6572 | 6583 | 6219 |
| 15120 | 6158 | 6757 | 6780 | 6127 |
| 34020 | 6081 | 6442 | 6353 | 6067 |

The two baseline launches used `PYROCLAST_SHARED_TP=0`. The initial
split started at 1024 tokens; the final build starts at 4096 per chunk.
Each rank processes half the token rows, computing both shared projections
in their original order. Both compute the center row for odd chunks.
The transfer stream exchanges FP16 results while routed experts execute.
The next collective waits for that exchange before publishing its flag.
Decode, MTP and single-GPU processing stay unchanged.

`PYROCLAST_CHECK_SHARED_TP=1` forces the split on chunks of two or more
tokens and recomputes the entire shared FFN for byte comparison. Checks
passed on prompts of 4697, 15119 and 34017 tokens. This checks one layer
at a time. Retrieval errors occurred in both modes; see the raw outputs.
