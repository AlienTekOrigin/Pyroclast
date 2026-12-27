# NemoChonk W1 decode with 256-row MXFP4 tiles

Linux, Ryzen 9 9950X, two RX 7900 XTX 24 GiB (gfx1100) tested separately
with no engine running, ROCm 10.2. The [layout experiment](../2026-12-26-mx-layout/)
found that the 256-row GGUF-nibble layout helped prefill and hurt the original
decode mapping. This experiment keeps those exact packed bytes for both paths.

Median microseconds per launch. The baseline and candidate both use 256
threads per group. `rows0x256` is the original row-major GEMV with 64 rows
per wave; `rows4x256` is the new 4-row-per-wave tiled kernel.

| Expert weights touched per launch | GPU 0 baseline | GPU 0 tiled | GPU 1 baseline | GPU 1 tiled |
|---|---:|---:|---:|---:|
| 128 | 271.443 | 255.293 | 271.351 | 254.985 |
| Same 10 repeatedly | 15.214 | 11.795 | 15.154 | 11.788 |
| 10, rotating through 12 disjoint sets | 25.104 | 23.695 | 25.005 | 23.647 |

With rotating sets, W1 time fell by 5.6% and 5.4%. The fixed set fits in
cache and gives a larger improvement. `t1a0` and `t256a0` in the raw logs
use the earlier 32-thread groups with the original wave mapping on row-major
and tiled data respectively. `rowsRxW` uses R rows per wave and W threads.

## Mapping and checks

`kernels/mx256.h` assigns adjacent lanes to four adjacent output rows.
Each group of four lanes computes three 32-value blocks of the input.
XOR distances 4, 8 and 16 sum the same eight partials in the same order as
the original XOR distances 1, 2 and 4. Each wave covers four rows instead
of 64, so the launch needs 1024 waves per expert instead of 64. The
4-row/256-thread kernel uses 95 VGPRs versus 164 in the matched baseline.
All six wrappers have zero SGPR and VGPR spills.

The input is the same 128 layer-12 W1 matrices from the original SafeTensors
sample, 4096 by 768 each, with seed-42 normal vectors rounded to FP16 and
widened to FP32. Before timing, all outputs were compared bitwise with
the original 32-thread baseline for all 128 experts, the first ten, and
the last ten of the rotation. Eight warmup rounds, then 32 rotating-order
rounds with 24 launches per HIP event sample. The rotating test advances the
weight pointers only. It uses contiguous groups of experts and one synthetic
vector per expert. No routing, activation, W2, CPU fallback, fused attention,
peer transfers or end-to-end model timing. The production engine still uses
row-major W1. Changing it requires matching cache, CPU and fused GPU readers.

## Reproduce

Run the [layout experiment setup](../2026-12-26-mx-layout/) first, retaining
its `$d` directory, sample, loader and code objects. With both cards idle:

```bash
set -eo pipefail
/opt/rocm/llvm/bin/clang++ -c -x hip --offload-device-only --no-gpu-bundle-output \
  --offload-arch=gfx1100 -nogpuinc -nostdinc -O3 -std=c++20 -ffp-contract=fast \
  -fno-math-errno -Ikernels tools/mx-layout/decode.hip -o "$d/decode.co"
/opt/rocm/llvm/bin/llvm-readelf --notes "$d/decode.co"
hipcc -O3 --offload-arch=gfx1100 -DADAPT tools/mx-layout/run.cpp -o "$d/dec"
for gpu in 0 1; do
    "$d/load" "$d/sample.safetensors" | "$d/dec" "$d" "$gpu"
done
```
