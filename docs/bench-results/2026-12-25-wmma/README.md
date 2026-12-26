# MXFP4 routed expert prefill on gfx1100

Two RX 7900 XTX, Ryzen 9 9950X, NemoChonk Nano 95B A7B Preview
Uncensored MXFP4_MOE with MTP, TP on GPUs 0 and 1, context 131072,
2 GiB reserve, release build for gfx1100. The inputs were uncached
warehouse retrieval prompts of 4697 and 15119 tokens.

`paired.csv` records GPU steady-counter ticks summed over two launches
of each variant on the same resident batch of at least 32 wide groups.
Launch order rotates by layer, then reverses. Only intact records with
eight timings were used; the launcher interleaved some log lines and
duplicated others. The table shows the median per-batch duration ratio
to the corresponding original projection, across 115 and 120 records.
Repeated buffer access can favor warm cache. These are kernel comparisons.

| Kernel | Threads | Output rows | K step | VGPRs | LDS KiB | Rank 0 | Rank 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| up | 256 | 256 | 32 | 231 | 24 | 1 | 1 |
| up128 | 128 | 128 | 32 | 236 | 16 | 1.0034 | 1.0020 |
| up256 | 256 | 128 | 32 | 133 | 16 | 0.9403 | 0.9383 |
| down | 256 | 256 | 64 | 247 | 48 | 1 | 1 |
| down128 | 128 | 128 | 32 | 250 | 16 | 1.0236 | 1.0214 |
| down64 | 128 | 128 | 64 | 254 | 32 | 1.1107 | 1.1113 |
| down256 | 256 | 128 | 32 | 181 | 16 | 1.0602 | 1.0596 |
| down256k64 | 256 | 128 | 64 | 226 | 32 | 1.0890 | 1.0926 |

LLVM code-object metadata showed 18 VGPR spills for down128; all
other variants reported zero. The up256 candidate keeps the same
16×16×16 WMMA operations per output and halves the accumulators per lane.

## End-to-end prefill

`01alternate.txt` and `02alternate.txt` alternate the up projection on a
single loaded TP server per run. For each length, discard one warmup per
mode, then compare six requests per mode in ABBA order (BAAB on repeat).
Each row gives request index, mode (0 original, 1 up256), uncached token
count, milliseconds, tokens/s and answer. Prefixes vary to prevent cache
hits. Some longer prompts returned wrong answers with either kernel.
The separate 4697-token diagnostic compared intermediate activations and
expert outputs byte-for-byte against the original and passed.

| Run | Tokens | Original tok/s | up256 tok/s |
|---|---:|---:|---:|
| 01 | 4700 | 6303.45 | 6331.40 |
| 01 | 15120 | 6722.80 | 6752.50 |
| 02 | 4700 | 6228.40 | 6298.35 |
| 02 | 15120 | 6252.90 | 4440.40 |
| 03 | 4700 | 6249.45 | 6278.60 |
| 03 | 15120 | 6727.00 | 6755.80 |

Run 02 overlapped a release build and had large timing outliers in both
modes. All samples were retained. The cause of the stalls is unconfirmed.
Run 03 repeated BAAB without a concurrent build, longer prompts first.
`03alternate.txt` also records system-wide deltas for swap-in pages,
swap-out pages, major faults and memory pressure stall time (microseconds).
No swap-out occurred in that run. In runs 01 and 03 the median gain
was 0.43–0.47% overall, much smaller than the isolated projection gain.
