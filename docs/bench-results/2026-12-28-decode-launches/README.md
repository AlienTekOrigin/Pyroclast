# Decode on two cards: fewer launches, half of the shared expert each

NemoChonk MXFP4 with its draft head, two RX 7900 XTX, greedy, up to 600 tokens per answer. Builds in turns (forth, back), each prompt once per
launch. "Before" is `49a95b8`.

| | Chats | Before | After | Time per pass |
|---|---|---:|---:|---:|
| Two cards | 12 short | 237.7 tok/s | 259.3 tok/s | -8.2% +- 0.2 |
| Two cards | 3 long | 229.7 tok/s | 240.2 tok/s | -9.8% +- 2.8 |
| One card | 8 short | 118.1 tok/s | 117.8 tok/s | +0.2% |
| One card | 2 long | 110.5 tok/s | 110.8 tok/s | +0.3% |

Two cards: four launches of each build; one card: two. On the long chats tok/s rose less than the time per pass fell, because fewer
drafted tokens were accepted (2.25 instead of 2.36 tokens per pass; the texts differ). Reading prompts is as fast as before.

What changed, two cards only:

- Each card computes half of the shared expert; the halves travel with the experts' sums. `PYROCLAST_SHARE_HALVES=0` turns it off.
- Four small steps share the launch of the step before them. A launch costs about 3 us however small it is. `PYROCLAST_CHAINS` selects them
  (1 router + choice of experts, 2 experts' sum + flag, 4 merge + projection up, 8 heads + output projection; default 15).

Tried and dropped:

- Loading a row of weights ahead: faster in a standalone test, but 1.7 to 1.9% slower on two cards and about 1% on one (`load-ahead.json`: D has it, E does
  not, F only for 3 to 6 tokens).
- Half of the draft head's words per card: +0.3% +- 0.5 on short chats, +1.3% +- 0.7 on long ones (`draft-halves.json`: `all` has it).

Checks: `ep-smoke` (ranks bitwise equal, worst KL to one card 0.004), 208 unit tests, 49 checks of `tools/server_test.py`. On one card the
decode logits are byte-identical to before; the prefill logits take one of the same two values from run to run in both builds.
