# Linear attention split by heads in decode

Two RX 7900 XTX (gfx1100), Ryzen 9 9950X, NemoChonk Nano 95B A7B MXFP4_MOE with MTP, 131072 context, 10270 resident experts.
`m7` = the preceding build's behaviour (VRAM inboxes, linear attention replicated); `m15` = heads split as well.
Launch order m7 m15 m15 m7, twice. Each value: median of four 512-token requests after a warmup.

| Runs c / d / e / f | m7 | m15 |
|---|---:|---:|
| short, ms/pass | 9.639 / 9.663 / 9.665 / 9.672 | 8.443 / 8.446 / 8.454 / 8.463 |
| long, ms/pass | 10.747 / 10.750 / 10.713 / 10.751 | 9.486 / 9.595 / 9.412 / 9.425 |
| short, tok/s | 206.5 / 205.9 / 206.0 / 205.8 | 235.4 / 235.1 / 235.6 / 235.1 |
| long, tok/s | 228.9 / 228.7 / 229.1 / 229.3 | 260.9 / 263.1 / 258.6 / 258.3 |

About 12.5 % less time per pass, 14 % more tokens/s. tok/s also moves with draft acceptance; ms/pass does not.
GPU stamps for 2-token passes: projection 2.5 -> 1.4 ms, new wait + gather 0.3 ms.

Each rank projects and updates 12 of 24 heads and writes its outputs into the peer's inbox from the same kernel; the output
projection runs on the gathered vector on both cards. The recurrent state is made whole after every reply (about 16 MB each way).

Correctness: `m7smoke.txt` and `m15smoke.txt` have identical fingerprints of all decode logits and of the recurrent state, at pass
widths 1 to 8, on both ranks. With `PYROCLAST_INBOX_CHECK=1` the ranks' states were equal after every merge, including a five-turn chat.
103 unit tests, 35 server checks (run on the released binary).
