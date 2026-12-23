# Muse Glimmer KV spill at 256K tokens

Measured on Windows 11 with an RX 7900 XTX, a Ryzen 9 9950X3D, 24 GB of VRAM and 96 GB of RAM, using Muse Glimmer 1.5 30B INT4 (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) with its draft model.

## Reading speed

`bench --pp 262144 --tg 0 --rounds 1 --chunk 1024 --ctx 262144`, one read-only run each:

| Case | VRAM in all | Time | Reading |
| --- | ---: | ---: | ---: |
| Spill off | 19.53 GiB | 443.232 s | 591 tok/s |
| Spill on (`--kv-spill 3 --kv-window 8`) | 17.13 GiB | 448.005 s | 585 tok/s |

Streaming cost about 1.1% time and 1.0% throughput at 256K while reducing VRAM at startup by 2.40 GiB. The 3 GiB spill holds 59 blocks of 52 MiB; with the 8-block window that covers 274,432 tokens.

## Correctness

`check --ctx 262144 --at 256000 --n 12 --kv-spill 3 --kv-window 8 --chunk 1024` passed at position 256,000: mean KL 0.000000, worst KL 0.000000, same best token 12/12, identical tokens per pass for 2 through 16, and identical branched guesses. Output is in [check.txt](check.txt).

`spill-test` passed for Muse as well as NemoChonk and all four Qwen4 formats.

## Not tried

- Writing/decode throughput at long contexts.
- Parked-chat and picture server tests with streaming enabled.
- RDNA 2, RDNA 4 and Linux builds.
- The Unbound Q4_K_M Muse file.
