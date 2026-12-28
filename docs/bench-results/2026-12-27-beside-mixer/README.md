# Experts beside the mixer, and a 256-row W1 layout, on two RX 7900 XTX

Linux, Ryzen 9 9950X, ROCm 10.2, gfx1100, NemoChonk MXFP4, two ranks, `tools/tp_prefill.py`.
Median prompt tok/s of one launch per mode, port 7990, no other work.

| Prompt tokens | `PYROCLAST_BESIDE=0` | 1 (default) | 2 (shared expert too) |
|---:|---:|---:|---:|
| 1,060 | 4,236 | 4,444 | 4,474 |
| 4,700 | 8,495 | 8,830 | 8,718 |
| 15,120 | 9,119 | 9,362 | 9,202 |
| 34,020 | 8,621 | 8,848 | 8,688 |

With 1, the routed experts of a layer whose mixer is linear attention run on a second queue beside it.
They have their own intermediate buffer, and the packed projection no longer borrows theirs. Attention
layers run in a row as before, and so does one GPU. By `PYROCLAST_STAMPS=1` a 15K chunk went from
1,642 to 1,593 ms: 377-388 ms of experts became 111-113 ms plus about 60 ms of waiting for them, but the
linear attention beside them took longer (projection 335 to 385 ms, recurrence 125 to 214 ms).

## Checks

- `PYROCLAST_CHECK_BESIDE=1` recomputes the experts alone after both queues are done: identical to the last
  bit in every layer that ran beside its mixer (14,900 and 15,000 tokens, both ranks).
- `ep-smoke` with 15,000 tokens, the last 100 compared: ranks identical in all runs. The build before this
  change (runs 1, 2; run 2 failed on one close call in decode) and this one (3, 5 off; 4, 6 on) all differ
  from run to run on a prompt this long, so runs cannot be compared bit for bit. The cause is not known.
- 208 unit tests; `tools/server_test.py`: all 49 checks.

## W1 in tiles of 256 rows: no gain here

`tile256-prefill-only.patch` changes the loader and the three prefill readers; decode and the CPU would still
need work. It read prompts correctly (worst KL 0.006 against one GPU). CPU share off for both, launches in the
order current, tiles, tiles, current; 15K prompts: 9,399, 9,324, 9,334, 9,336 tok/s. Experts took 377 ms with the
current layout and 379 ms with tiles. The 16.5-17.8% of `2026-12-26-mx-layout` were for W1 alone, with the
plain 256-row kernel; the engine uses `p_up256_lds` now. Not adopted.
