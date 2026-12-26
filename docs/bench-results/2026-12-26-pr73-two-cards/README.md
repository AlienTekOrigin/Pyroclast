# The three decode changes of PR #73 on two cards

Two RX 7900 XTX, Ryzen 9 9950X, 64 GB RAM, Linux. `nemo-tp.sh` defaults with the MTP draft head, 128K context, low RAM mode 500, 10,262 to 10,270
of 14,336 experts in VRAM. Before: `tp` at 8b1b79d. Greedy, up to 700 tokens per answer.

20 different prompts, each sent once per start of the server, four starts of each build in turns (`ab73b.py`, `ab73b.txt`):

| Build | tok/s | ms per pass | tokens per pass | time per token, by prompt |
| --- | ---: | ---: | ---: | ---: |
| before | 220.7 | 8.629 | 1.904 | |
| attention, reading ahead | 225.8 | 8.527 | 1.926 | -2.22 +- 0.34% |
| and rare words | 236.5 | 8.637 | 2.043 | -6.62 +- 0.73% |

- Attention and reading ahead take 1.23 +- 0.12% off a pass. They do not touch the guesses: the rest of the 2.2% is probably that the texts differ
  between the builds.
- The words learned in one chat help the next, as in ordinary use: the prompts of a start follow each other in one server.
- Only short chats. Not measured: chats of 50,000 tokens and more, and each change of the first two alone in this way.
- Do not quote `ab73.txt`, the first try: it sends every prompt four times, so later replies know the rare words from the first.

Checks: 206 unit tests; `beside-test`; `ep-smoke` (both ranks the same bits at 1 to 8 tokens per pass, KL to one card at most 0.007); `check` and
`same --at 5000` on one card; `tools/server_test.py` on two cards, 49 of 49 twice. No new kernel spills registers.
