# Decode: command lists, and the merged router launch on one card

NemoChonk MXFP4 with its draft head, RX 7900 XTX (339 W limit), greedy, 512 tokens per answer, five answers per chat and launch, settings in turns.
Medians of all answers.

| | Chat | Before | After | Time per pass |
|---|---|---:|---:|---:|
| Two cards, `--slots 4` | short | 7.576 ms | 7.455 ms | -1.6% |
| | story | 6.793 ms | 6.654 ms | -2.0% |
| | long | 8.392 ms | 8.177 ms | -2.6% |
| One card, `--slots 1` | short | 12.030 ms, 184.3 tok/s | 11.585 ms, 192.2 tok/s | -3.7% |
| | story | 10.139 ms, 161.9 tok/s | 9.296 ms, 176.3 tok/s | -8.3% |
| | long | 13.146 ms | 12.594 ms | -4.2%, noisy: the texts differ |

Two cards: three launches of the engine per setting, one card: two. On two cards tok/s rose by more than the time per pass explains, because other
texts had more drafted tokens accepted; the time per pass is the fair number. Reading prompts is as fast as before.

What changed:

- **Command lists** (`src/lists.rs`): the launches of a decode pass and of the draft head go to a queue of our own as lists of PM4 commands, not as one
  HIP packet each. `launch-cost.cpp`, 2,000 small steps that depend on each other: 3.09 us per step through AQL packets, 1.58 to 1.66 us in lists. Only for
  NemoChonk, gfx1100 and Linux; `PYROCLAST_LISTS=0` turns them off, `=1` turns them on for other models (not tested). Prompts and copies stay with HIP.
- **One card too** has the router, the choice of experts and the mixer's first projection in one launch (`PYROCLAST_CHAINS=0` turns it off).

What a list has to do:

- Drop the scalar, L0 and L1 caches after every launch. Without that the next one reads old values (`launch-cost.cpp` shows it).
- Set `COMPUTE_PGM_RSRC1.PRIV`. Otherwise RDNA 3 can fault when the driver interrupts the queue (CWSR; hipfire issue 1027).
- Leave `COMPUTE_TMPRING_SIZE` alone: `s_pick`, which has scratch memory, hung after a list had cleared it.

Checks: decode logits byte-identical with and without (two cards 23 tokens, one card 200 tokens, one token per pass); 212 unit tests; 58 checks of
`tools/server_test.py` on two cards. On one card 58 pass and "chats that outgrow the card give way" fails, also in the engine before: no chat was seen
stepping aside. No GPU fault while 10,862 queues were made and removed beside a writing server (whether each one interrupted it was not measured),
nor in ten minutes of long answers and 16K prompts in turns.
