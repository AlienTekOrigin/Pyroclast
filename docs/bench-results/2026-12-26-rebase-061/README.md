# NemoChonk on two GPUs: the 0.5.5 engine (A) against the rebase on 0.6.1 (B)

- `ep-smoke`, 500 tokens, all splits on: decode logits (print cbd5639632b9e64b) and recurrent state are the same bits in A and B, at every width from 1 to 8.
- The first rebase took 8.44 ms per pass instead of 8.29. Two causes: the half-head recurrence read the norm twice (gdp.h), and upstream's more unrolled
  attention loops cost 0.04 to 0.09 ms per pass here at 29 to 18,929 tokens of context (`attention.py`). Both changed; upstream's `d_merge` stays.
- After that, BAAB (`results.json`): B 8.300 and 8.322 ms per pass, A 8.286 and 8.300. Round 1: B 209.1 and 208.9 tok/s, A 208.6 and 207.5.
  Prompt of 22,695 tokens: B 6,285 and 6,263 tok/s, A 6,274 and 6,263. Both find the code in the prompts and read the test picture.
