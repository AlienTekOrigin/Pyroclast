#!/bin/bash
# tools/gdp-shapes/build.sh OUT: builds OUT/device.co and OUT/run and lists registers. Then: OUT/run OUT/device.co GPU [TOKENS]
set -e; cd "$(dirname "$0")/../.."; mkdir -p "$1"
/opt/rocm/llvm/bin/clang++ -c -x hip --offload-device-only --no-gpu-bundle-output --offload-arch=gfx1100 -nogpuinc -nostdinc -O3 -std=c++20 -ffp-contract=fast -fno-math-errno -Ikernels -Itools/gdp-shapes tools/gdp-shapes/device.hip -o "$1/device.co"
hipcc -O2 -std=c++17 -Itools/gdp-shapes tools/gdp-shapes/run.cpp -o "$1/run"
/opt/rocm/llvm/bin/llvm-readelf --notes "$1/device.co" | awk '/group_segment_fixed_size:/{l=$2} /\.name: +s_/{n=$2} /vgpr_count:/{v=$2} /vgpr_spill_count:/{print n, "vgpr", v, "spills", $2, "lds", l}'
