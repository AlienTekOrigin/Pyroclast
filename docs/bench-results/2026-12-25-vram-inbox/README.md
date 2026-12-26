# VRAM inboxes for the two-rank decode exchanges

Two RX 7900 XTX (gfx1100), Ryzen 9 9950X, NemoChonk Nano 95B A7B MXFP4_MOE with MTP, 131072 context.
`m0` = host memory, `m1` = routed experts only, `m7` = routed experts, dense down projections and vocabulary.
Runs were launched in ABBA order; each value is the median of four 512-token requests after a warmup.
`passes.py` divides decode time by passes, because tokens/s also moves with draft acceptance.

| Runs | Prompt | Host ms/pass | VRAM ms/pass |
|---|---|---:|---:|
| m1 a, b | short | 9.751 / 9.839 | 9.791 / 9.750 |
| m1 a, b | long | 10.807 / 10.901 | 11.192 / 10.778 |
| m7 c, d | short | 9.779 / 9.772 | 9.651 / 9.651 |
| m7 c, d | long | 10.777 / 10.754 | 10.715 / 10.714 |
| m7 e, f | short | 9.781 / 9.783 | 9.635 / 9.662 |
| m7 e, f | long | 10.855 / 10.773 | 10.695 / 10.876 |

Short prompts: about 1.3 % less time per pass in both sets. Long prompts: 0.5 % in c/d, not reproduced in e/f
(ranges overlap; f also drafted more tokens per pass). Routed experts alone: no measurable change.
Runs e/f are the released build (extra acquire fence, `PYROCLAST_TP_INBOX`); a-d preceded it.
One m1 long request took 16 s instead of 2.3 s; cause unproven. It coincided with KFD userptr/SVM restore work.

Correctness: `PYROCLAST_INBOX_CHECK=1` compared every received buffer with the sender's host copy, byte for byte.
`ep-smoke`: ranks bitwise equal, reference KL within tolerance, one waived near-tie. 35 server checks, 103 unit tests.
The delayed-peer test ran only in the synthetic `inbox.hip`, not in the engine.

`evict*.log`: increases of KFD `evicted_ms`. Mostly during model load; brief ones (up to 116 ms) during the server checks.
