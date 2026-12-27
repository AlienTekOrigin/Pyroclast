# MXFP4 expert up projection on gfx1100

Linux, Ryzen 9 9950X, two Radeon RX 7900 XTX 24 GiB tested separately,
ROCm 10.2 (HIP 7.17.26434), no engine running. Standalone HIP microbenchmark;
`tools/bench.py` measures whole models and cannot launch these experimental kernels.

Median microseconds per launch, lower is better. Each pair has its own baseline.

| Operation | GPU 0 baseline | GPU 0 INT8 | GPU 1 baseline | GPU 1 INT8 |
|---|---:|---:|---:|---:|
| Prefill, original layout | 820.627 | 1363.727 | 816.971 | 1312.196 |
| Prefill, transposed block layout for INT8 | 820.764 | 1097.084 | 812.315 | 998.280 |
| Decode | 274.108 | 289.422 | 274.289 | 290.438 |

128 distinct synthetic experts per launch, each 4096 by 768, with 64 input
vectors per expert for prefill and one for decode. Seed 42, uniform MXFP4
codes, E8M0 exponents 119–122, standard normal inputs rounded to FP16 and
also supplied as FP32 for decode. INT8 inputs use max absolute value divided
by 127 per 32 values. Packing and quantization are outside the timing.
The packed variant transposes both weights and activations in units of
32 values within each expert, including scales. It retains the same codes.

The baseline calls Pyroclast's `gemm<MX4>` and `gemv<MX4>` with contiguous
inputs. All paths store FP32 before the nonlinearity. The INT8 WMMA kernel
uses 32 by 32 wave tiles with direct loads; the FP16 kernel stages 64 by 256
tiles in LDS. These results compare implementations, not peak instruction rates.
Six warmup pairs then 20 alternating timed pairs, HIP events, six launches per
prefill sample and 24 per decode sample. Raw output in the adjacent text files.

Each path passed 8192 sampled scalar checks against its own inputs (maximum
absolute error below 0.0001). Relative L2 error across all outputs versus
the unquantized activation baseline was 0.535% for prefill and 0.533% for
decode. This measures projection error only. No downstream quality, CPU,
peer communication, routing or end-to-end inference measurements.

Disassembly confirmed FP16 and IU8 WMMA and signed INT8 dot4. All five
kernels had zero SGPR and VGPR spills. Keep the current engine path.

## Reproduce from the repository root with idle GPUs

```sh
/opt/rocm/llvm/bin/clang++ -c -x hip --offload-device-only --no-gpu-bundle-output \
  --offload-arch=gfx1100 -nogpuinc -nostdinc -O3 -std=c++20 -ffp-contract=fast \
  -fno-math-errno -Ikernels tools/mx-int8/device.hip -o /tmp/opencode/mxi.co
hipcc -O3 --offload-arch=gfx1100 tools/mx-int8/run.cpp -o /tmp/opencode/mxi
/opt/rocm/llvm/bin/llvm-readelf --notes /tmp/opencode/mxi.co
for gpu in 0 1; do
  /tmp/opencode/mxi /tmp/opencode/mxi.co "$gpu"
  /tmp/opencode/mxi /tmp/opencode/mxi.co "$gpu" packed
done
```
