# NemoChonk MXFP4 packing on two RX 7900 XTX cards

Linux, Ryzen 9 9950X, ROCm 10.2, gfx1100, 24 GiB per card. Each card ran
separately with the server stopped. Checkout 983b7c7 with local changes.
This standalone HIP experiment measures the expert up projection (W1).
`tools/bench.py` runs the engine and cannot select these isolated kernels.

Median microseconds per launch, lower is better. See `gpu0.txt` and `gpu1.txt`
for the spread. `t` is the row tile size; `a1` means adjacent nibbles.

| Layout | Prefill 0 | Prefill 1 | Decode 0 | Decode 1 |
|---|---:|---:|---:|---:|
| Current GGUF-derived, t1a0 | 822.9 | 826.0 | 273.2 | 275.3 |
| Original adjacent, t1a1 | 838.1 | 818.5 | 276.3 | 276.4 |
| t4a0 | 763.4 | 740.3 | 281.8 | 280.9 |
| t8a0 | 785.1 | 769.7 | 342.2 | 339.6 |
| t16a0 | 789.4 | 779.2 | 321.9 | 324.3 |
| t32a0 | 723.5 | 719.6 | 404.7 | 403.3 |
| t256a0 | 686.9 | 678.8 | 723.9 | 712.7 |
| t256a1 | 705.0 | 690.5 | 883.9 | 881.1 |

The 256-row GGUF-order tile reduced prefill time by 16.5% and 17.8%, but
decode took 2.65 and 2.59 times as long. A 4-row tile reduced prefill time by
7.2% and 10.4% with a 3.2% and 2.0% decode penalty. Adjacent nibble order
alone showed no consistent advantage. Keep the existing shared layout for now.
The cost of repacking at phase boundaries or keeping extra copies is unmeasured.

## Checkpoint and validation

`tools/mx-layout/sample.py` takes byte ranges from the first Mistral shard
at revision `001e8a39c5a0559a4da5683056bcc5547f0a2a18` and writes a compact
SafeTensors subset with the original tensor payloads. No weights are committed.
`load.rs` uses the project's JSON parser and `open_raw` to read U8 MXFP4
codes and scales directly, including separate tensor offsets. It accepts the
subset or the original first shard. This experimental reader handles only
the first 128 layer-12 experts in file order, not a complete serving model.

Layer 12 is the fourth MoE, GGUF block 7. Every W1 and W2 byte including
scales matched the local Uncensored MXFP4_MOE after nibble rearrangement
(`load.txt`). Read time there covers individual tensor reads and host copies
for the subset, excluding header parsing, GGUF checks and GPU upload. It
is not a startup comparison. The GPU receives W1 from SafeTensors.

The baseline includes unmodified `gemm.h` and `gemv.h`. Other builds change
the MX4 address and unpack operations in temporary copies. All layouts keep
scales separate. Layout index for row r and block b of 32 weights is
`(r / tile * 24 + b) * tile + r % tile` using integer division. GGUF nibbles
pair elements j and j+16. Mistral pairs 2j and 2j+1. For Mistral prefill
we interleave the half values during unpacking; for decode we restore GGUF
order in registers to preserve the reduction order.

Each launch processes 128 different 4096 × 768 matrices. Inputs are synthetic
standard normal, seed 42. Prefill uses 64 FP16 vectors per expert and FP16 WMMA
with FP32 accumulation; decode uses the first vector widened to FP32, one
per expert, with the production GEMV arithmetic. All FP32 outputs before
activation matched bit for bit across layouts. All 16 kernels had zero VGPR
and SGPR spills. Eight warmup rounds, 32 timed rounds with rotating order,
six prefill or 20 decode launches per HIP event sample. Packing, transfers,
routing, sparse W2, speculation and multi-GPU communication are excluded.

## Reproduce from the repository root with idle cards

```bash
set -eo pipefail
d=$(mktemp -d /tmp/opencode/mxl.XXXXXX)
python3 tools/mx-layout/sample.py "$d/sample.safetensors"
rustc --edition=2021 -O tools/mx-layout/load.rs -o "$d/load"
python3 tools/mx-layout/build.py "$d"
hipcc -O3 --offload-arch=gfx1100 tools/mx-layout/run.cpp -o "$d/run"
"$d/load" "$d/sample.safetensors" ../models/NemoChonk*MXFP4_MOE > /dev/null
for gpu in 0 1; do
    "$d/load" "$d/sample.safetensors" | "$d/run" "$d" "$gpu"
done
```
