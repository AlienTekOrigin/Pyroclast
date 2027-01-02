# Qwen4 35B on an RX 6800 XT, 0.7.6 against the RDNA 2 change, 2027-01-01

PC: RX 6800 XT 16 GB (`gfx1030`, 264 W) in a **PCIe 3.0 x4** slot, Ryzen 7 5700X (8 cores, AVX2), 64 GB DDR4-3600, Ubuntu 26.04, ROCm 10.2. Model: unsloth's Qwen4-35B-A3B-UD-IQ4_NL, unless named. Part of the gain is less traffic
through that slot, so expect less of it at x16: not measured.

## `pyroclast bench`

`bench --ctx 262144 --reserve 1.2 --tg 256 --rounds 3`, the same `--text` for both. Seconds to read the prompt, mean of rounds 2 and 3, in the order 0.7.6, change, change, 0.7.6 (twice up to 8,000 tokens). One and the same program
differs by up to 3% from start to start. Everything that was printed: `bench.txt`.

| Prompt | 0.7.6 | this change | |
| ---: | ---: | ---: | --- |
| 500 | 0.368 s | 0.359 s | no clear difference |
| 1,500 | 0.821 s | 0.774 s | 6% less time |
| 8,000 | 3.50 s | 3.24 s | 7% less |
| 16,384 | 6.97 s | 6.06 s | 13% less |
| 60,000 | 26.42 s | 22.04 s | 17% less |

Two more files of unsloth (Dynamic v3.5) the same way, two starts of each version (`bench-UD-Q4_K_XL.txt`, `bench-UD-Q3_K_XL.txt`). UD-Q3_K_XL keeps the processor in long chunks, since its experts all have one size:

| Prompt | UD-Q4_K_XL, 0.7.6 | this change | | UD-Q3_K_XL, 0.7.6 | this change | |
| ---: | ---: | ---: | --- | ---: | ---: | --- |
| 500 | 0.458 s | 0.449 s | no clear difference | 0.583 s | 0.564 s | 3% less time |
| 8,000 | 3.94 s | 3.65 s | 7% less time | 5.89 s | 5.59 s | 5% less |
| 16,384 | 7.50 s | 6.30 s | 16% less | 9.46 s | 8.84 s | 7% less |
| 60,000 | 28.20 s | 23.54 s | 17% less | 31.29 s | 29.00 s | 7% less |

Writing with UD-IQ4_NL: no clear difference (time a pass, 0.7.6 against the change: 17.9 and 17.9 ms after 500 tokens, 17.9 and 17.6 after 60,000).

## `tools/bench.py`

One server start each, medians of three requests. Raw records and answers: `0.7.6/` and `this-change/`.

| Case | Prompt tokens | Read tok/s, 0.7.6 | this change | Write tok/s, 0.7.6 | this change |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 52 to 54 | 138.3 | 133.3 | 135.1 | 138.4 |
| prompt-4k | 5,550 | 2,113 | 2,223 | 124.0 | 124.9 |
| prompt-16k | 22,195 | 2,384 | 2,804 | 118.4 | 110.5 |

After prompt-16k the change wrote slower here: 2% more time a pass, and fewer guesses right in another text. `pyroclast bench` shows no such loss. Sanity checks: 10 of 12 with both, `I2` and `R4` fail with both.
