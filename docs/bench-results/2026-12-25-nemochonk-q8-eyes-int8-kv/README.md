# NemoChonk: a picture reader in Q8_0, and keys and values in 8 bits (`--kv int8`)

One PC, Linux only: RX 7900 XTX 24 GB, Ryzen 9 7950X3D, 32 GB RAM (30.5 GiB usable), Ubuntu 26.04.1 (Linux 7.0), ROCm 10.1.
Nothing of this was run on Windows or on another card. RDNA 2 and RDNA 4 code was only tried with `--features as-rdna2` and `as-rdna4` on this card.

Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (two files), its draft head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` and the picture
reader `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1.70 GiB). Settings of the PC's owner: `--simd avx512 --reserve 0.5 --park 2 --ssd on --draft ...`,
for the server also `--eyes ...`. With 32 GB of RAM, 2,311 to 2,503 of the rarest experts stay on the SSD. Code: the working tree on top of `2cb102c` (0.5.10).
Only basic checks: no `tools/bench.py`, no BetterBench.

## The picture reader in Q8_0

Until now NemoChonk's picture reader had to be BF16 or F16. A Q8_0 file is now repacked at the start into 8-bit weights and a 16-bit scale per 32 of them, and
stays so on the card. The new kernel `v_gemm_q8` turns the weights into bf16, which is exact for 8-bit integers, sums every block of 32 in its own sum on the
matrix units, and multiplies it by its scale outside them. The inputs are split into two bf16 halves as in `v_gemm`. The patch merger of the Q8_0 file is F32
whose values are all exact in bf16, so it takes the old way.

`eyes-test` ([raw](raw/eyes-test.txt)), largest error against f64 with the file's weights, of the mean size of a result:

| Shape (patches x inputs x outputs) | Q8_0 as it is | Weights rounded to bf16 instead | `v_gemm` against its own exact product |
| --- | ---: | ---: | ---: |
| 300 x 2048 x 1000 | 1.27e-5 | 8.49e-3 | 2.11e-5 |
| 77 x 6144 x 2048 | 1.23e-5 | 7.13e-3 | 6.34e-5 |
| 130 x 2048 x 3072 | 1.20e-5 | 8.30e-3 | 2.29e-5 |

In the server it passed all five picture checks of `tools/server_test.py` ([with `--kv int8`](raw/server-test-int8.txt), [with f16](raw/server-test-f16.txt)).
Asked what `docs/img/live-settings.png` shows (1,131 tokens, read in 1,973 ms), it named the program (as "Pyrocast"), the model and three lines of the page correctly.

## `--kv int8`

The same rounding as Qwen4's `int8` (`src/qwen4/kvq.rs`): per 64 numbers a 16-bit scale, the largest of them divided by 127, and bytes. Per block of 4,096
positions and layer: the keys' bytes, their scales, the values' bytes, their scales, and the indexer's keys in f16 as before. That is 784 instead of 1,280 bytes per
position and attention layer, 1.63 times as many positions in the same memory. The draft head keeps its keys and values in f16.

On a 24 GB card NemoChonk fits a million tokens either way (`--ctx 1048576`, the same at the start with both). What `int8` changes there is how many experts a long
chat pushes off the card: 24.5 instead of 40 MiB per 4,096 positions, 6.1 instead of 10 GiB at a million. Streamed KV (`--kv-spill`) has kernels for it too, in blocks of 16.5 MiB (`spill-test`; not tried with the model).

### What 8 bits cost

Logits against `--kv f16` ([raw](raw/kl.txt)). Text: this branch's `README.md` and `docs/MODELS.md`, the first 6,000 of 11,153 tokens.

| Positions | Mean KL, prompt | Worst | Same most likely token | Mean KL, token by token | Worst | Same most likely token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,000 to 3,099 | 0.00058 | 0.0061 | 100 of 100 | 0.00069 | 0.0068 | 99 of 100 |
| 5,000 to 5,099 | 0.00167 | 0.0150 | 96 of 100 | 0.00134 | 0.0220 | 97 of 100 |
| 5,900 to 5,999 | 0.01323 | 1.2575 | 98 of 100 | 0.01155 | 1.0616 | 99 of 100 |

Most positions differ as little as with Qwen4, whose mean was 0.00022 to 0.00028 ([2026-12-21-nvfp4-kv4](../2026-12-21-nvfp4-kv4/README.md#what-8-and-4-bits-cost)).
The worst position, 5,908, ends a table heading `| --- | --- | ---` that the same table had about 3,000 tokens before with `---:`. f16 copies the `:` (p 0.68),
int8 ends the line (p 0.93). Without it the mean of 5,900 to 5,999 is 0.00066. The two int8 paths, whose kernels are not the same, agree with each other as closely as the
two f16 paths do (mean KL 0.00072 and 0.00083 on these 100 positions) and both end the line there, so this is what 8 bits cost this model, not one kernel going wrong.

### Speed

`kv-test`, 40 tokens and 2,048 chosen positions, four runs ([raw](raw/kv-test.txt), [raw](raw/kv-test-speed.txt)):

| Kernel | f16 | int8 |
| --- | ---: | ---: |
| queries x keys, token by token (`a_dot`) | 0.197 to 0.200 ms | 0.205 to 0.207 ms |
| queries x keys, prompts (`p_dot_tiles`) | 0.071 to 0.072 ms | 0.059 to 0.060 ms |
| values (`a_val`) | 0.078 to 0.091 ms | 0.081 to 0.091 ms |

## Checks

| | |
| --- | --- |
| `kv-test` | passes: what the kernels write is what `kvq.rs` writes (0 bytes differ, decode, prompts and the tokens beside), attention against f64 off by at most 3.75e-7 (with f16 output 2.1e-4), the indexer's 10 kernels give the bits of the f16 ones; Qwen4's part passes too ([raw](raw/kv-test.txt)) |
| `spill-test` | passes for NemoChonk f16 and int8 and the four kinds of Qwen4 ([raw](raw/spill-test.txt)) |
| `check` | identical to the last bit for 2 to 8 tokens per pass at 7 positions, the indexer's choice exact, with `int8` ([raw](raw/check-int8.txt)) and f16 ([raw](raw/check-f16.txt)) |
| `same --at 5000 --n 150` | 150 of 150 identical at temperatures 0, 0.7 and 1, with `int8` ([raw](raw/same-int8.txt)) and f16 ([raw](raw/same-f16.txt)) |
| `tools/server_test.py` | all 49 checks, with Q8_0 eyes and `int8` or f16 |
| `cargo test --release` | 146 passed (`opens_a_bitmap` needs Pillow on the PATH) |
| `--features as-rdna2` | `eyes-test`, `kv-test`, `spill-test`, `tiles-test` pass; `check --kv int8` identical to the last bit ([raw](raw/as-rdna2-check-int8.txt)) |
| `--features as-rdna4` | the same ([raw](raw/as-rdna4-check-int8.txt)) |
| Registers | no new kernel spills, except `p_dot_tiles_i` (26) and `p_dot_tiles_si` (6), whose f16 twins spill more on `main` already (32 and 44) |

### The code of the other kernels

Disassembly of every code object for gfx1100, gfx1201 and gfx1030 against `2cb102c` ([script](raw/compare_disassembly.py)):

- Qwen4 (all seven kinds), Muse, DeepSeek and the probe: every kernel identical.
- NemoChonk, gfx1100 and gfx1201: every kernel that was there is identical; 39 new ones.
- NemoChonk, gfx1030: `p_dot_tiles`, `p_dot_tiles_s`, `p_idx_tiles` and `p_idx_tiles_s` differ only in the distance of their call to `mmul1`, which moved because
  `v_gemm_q8` added `mmul1<true>`; `v_val` only in `s_nop` padding.
