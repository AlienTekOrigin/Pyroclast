# Sampling kernel update on 0.6.5

29 December 2026. Branch on upstream `ef7dcf3` (Pyroclast 0.6.5). `kernels/sample.h` (`s_pick`) now computes the exponentiated probabilities for the 2,048 candidate tokens in parallel before the serial cumulative look-up. The candidate tree, sums and sampled result are the same; only the exponential work moved from one thread to all 256 threads of the workgroup.

Machine: AMD Radeon RX 7900 XTX (24 GiB, gfx1100, RDNA 3), AMD Ryzen 7 3700X (8 cores, AVX2), 64 GB DDR4, Ubuntu 26.04.1 LTS. One Pyroclast process ran at a time. 275 W GPU cap.

- Base 0.6.5 binary SHA-256: `c61ed3946760bf71a114f7594013caca8999e0612b6a50e888efb6842ffeb7ab`.
- Branch binary SHA-256: `c5c16703fbc3db7b2adc6297a50e6a23c681ebc1e95e593c191e45ae77eb8255`.

## Build and unit tests

- `PYROCLAST_ROCM=/tmp/rocm-compat PYROCLAST_CHIPS=gfx1100 cargo build --release --offline`: exit 0, 2 baseline warnings. [build.txt](build.txt)
- `cargo test --release --offline`: **263 passed, 0 failed, 19 ignored**. [cargo-test.txt](cargo-test.txt)

## Speed before and after

Command: `bench --model ...Muse INT4... --draft ... --ctx 16384 --reserve 3 --pp 8192 --tg 384 --rounds 3 --temp 0.7 --seed 1 --text docs/MODELS.md`. The fixed text file is needed because the default bench prompt is this program's own source, and the two builds differ in that source.

| Build | Read tok/s (3 rounds) | Read mean | Pass ms (3 rounds) | Pass ms mean |
| --- | --- | ---: | --- | ---: |
| 0.6.5 base | 1,513 / 1,528 / 1,512 | 1,517.7 | 31.38 / 29.87 / 31.17 | 30.81 |
| Branch | 1,512 / 1,501 / 1,507 | 1,506.7 | 31.56 / 30.36 / 30.94 | 30.95 |

- Read speed is −0.7% and mean pass time is +0.15 ms (+0.5%), within run-to-run noise. The sampling kernel is too small a part of an 8K-token Muse pass for this bench to show a gain.
- With the fixed text, all three rounds sampled the same continuations on both builds: 4.56, 7.51 and 6.38 tokens per pass, with the same right-guess counts (300/1,234, 333/670, 324/852). The earlier apparent continuation difference came from the default prompt changing with `src/engine.rs`, not from sampling.

## Correctness check

`same --model ...Muse INT4... --draft ... --ctx 16384 --reserve 3 --at 5000 --n 150`: exit 0. Control and guessed text are **150/150 identical** at temperatures 0, 0.7 and 1 (text hashes `6a874f3b`, `d4ab05cc`, `532953b4`). [same-sampling.txt](same-sampling.txt)

Logs: [bench-base.txt](bench-base.txt), [bench-sampling.txt](bench-sampling.txt), [same-sampling.txt](same-sampling.txt).
