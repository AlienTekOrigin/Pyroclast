# Local data share (LDS) tests on gfx1100

Two AMD RX 7900 XTX, Ryzen 9 9950X, gfx1100 release build, NemoChonk
Nano 95B A7B Preview Uncensored MXFP4_MOE, MTP, 131072 context, 2 GiB
reserve and the TP launcher defaults including the 128-row WMMA up tile.

The paired test used a fresh 4697-token warehouse retrieval prompt.
Each CSV row contains K, output width, activation enabled, then GPU
steady-counter ticks for the original, double-buffered, XOR-indexed and
combined layouts. Each mode runs twice on the same input, in rotated
order and reverse order. Timings cover up to 48 visits per shape per
rank. The first visit per shape also compared output bytes to the original.
`paired.txt` includes LLVM metadata and median candidate/original time.

Double buffering alternated two LDS tiles, removing the second barrier
per K step. It doubled LDS allocation and increased time on every shape.
For the MXFP4 768→4096 routed up projection, XOR indexing alone reduced
median time by 2.83% and 3.78% on the two cards. It permutes token rows
within each 16-row block for both LDS stores and loads, preserving the
matrix inputs and accumulation order. Q8 results varied by shape.

## Whole-prompt results

`alternate.txt` and `reverse-alternate.txt` compare only the MXFP4 up
projection layout. Per server launch and size, one warmup per mode
preceded six uncached requests per mode in BAAB or ABBA order. Columns:
request index, mode (0 original, 1 XOR), token count, prompt milliseconds,
tokens/s, answer and system deltas (swap-in pages, swap-out pages, major
faults, memory pressure stall microseconds).

| Order | Tokens | Original median tok/s | XOR median tok/s | Change |
|---|---:|---:|---:|---:|
| BAAB | 4700 | 6483.55 | 6499.60 | +0.25% |
| ABBA | 4700 | 6489.05 | 6499.90 | +0.17% |
| BAAB | 15120 | 6767.20 | 6780.90 | +0.20% |
| ABBA | 15120 | 6766.35 | 6781.60 | +0.23% |

Both modes returned 323 for all measured short prompts. On the longer
prompts, 10/12 original and 8/12 XOR replies returned 323. This small
retrieval sample does not establish a change in model accuracy. The
4697-token diagnostic matched the original expert intermediates and
outputs byte-for-byte. Diagnostic timings include CPU readback and
recomputation and are excluded from the speed comparison.

The release diagnostic compared the new up-projection activations to
the preceding WMMA kernel on every affected batch on both GPUs for 4697
and 15119 tokens. Both matched byte-for-byte. The longer request returned
17 instead of 323 even with the original activations used downstream.
The release suite passed 103 unit tests (5 ignored) and 35 API checks.
