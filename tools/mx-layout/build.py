"""Build isolated copies of the production MX4 paths with alternate addressing."""
import subprocess
import sys
from pathlib import Path

out = Path(sys.argv[1]).resolve()
out.mkdir(exist_ok=True)
src = Path("tools/mx-layout")
gemm = Path("kernels/gemm.h").read_text()
gemv = Path("kernels/gemv.h").read_text()


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("kernel changed: " + old)
    return text.replace(old, new)


# Adjacent nibbles produce even/odd bytes. Interleave to the existing 16+16
# order before applying scales, preserving the exact FP32 accumulation order.
helper = """
DEV void adjacent(u32x4 &v) {
    u32x4 x;
    #pragma unroll
    for(int i=0;i<4;i++){
        u32 a=v[i>>1]>>((i&1)*16), b=v[2+(i>>1)]>>((i&1)*16);
        u32 lo=__builtin_amdgcn_perm(a>>4,a,0x05010400u);
        u32 hi=__builtin_amdgcn_perm(b>>4,b,0x05010400u);
        x[i]=(lo&0x0f0f0f0f)|(hi<<4 & 0xf0f0f0f0);
    }
    v=x;
}
"""
gemv = replace(gemv, '#include "prelude.h"', '#include "prelude.h"\n'+helper)
gemv = replace(gemv, "wv[i] = wp[i];", """{
            if constexpr (FMT==MX4) {
                wv[i]=((const u32x4*)w)[index_mx(row,blk0+i)];
                if constexpr (ADJ) adjacent(wv[i]);
            } else wv[i]=wp[i];
        }""")
gemv = replace(gemv, "s[(i64)row * (K / 32) + blk0 + b]", "s[index_mx(row,blk0+b)]")
start = gemm.index("} else if constexpr (FMT == MX4) {")
end = gemm.index("} else if constexpr (FMT == NV4T)", start)
part = replace(gemm[start:end], "((i64)row * K + k0 + off) >> 5", "index_mx(row,(k0+off)/32)")
part = replace(part, "const int o = (i & 1) * 4;", """
                    if constexpr (ADJ) {
                        e[i]=(f16x8){p0.x,p2.x,p0.y,p2.y,p1.x,p3.x,p1.y,p3.y};
                        continue;
                    }
                    const int o = (i & 1) * 4;""")
(out/"gemm.h").write_text(gemm[:start]+part+gemm[end:])
(out/"gemv.h").write_text(gemv)
for tile, adj in [(1,0),(1,1),(4,0),(8,0),(16,0),(32,0),(256,0),(256,1)]:
    name = f"t{tile}a{adj}"
    cmd = ["/opt/rocm/llvm/bin/clang++","-c","-x","hip","--offload-device-only",
           "--no-gpu-bundle-output","--offload-arch=gfx1100","-nogpuinc","-nostdinc",
           "-O3","-std=c++20","-ffp-contract=fast","-fno-math-errno",f"-DTILE={tile}",
           f"-DADJ={adj}",*([f"-I{out}"] if tile!=1 or adj else []),"-Ikernels",
           str(src/"device.hip"),"-o",str(out/(name+".co"))]
    subprocess.run(cmd,check=True)
    notes = subprocess.check_output(["/opt/rocm/llvm/bin/llvm-readelf","--notes",out/(name+".co")],text=True)
    for line in notes.splitlines():
        if "spill_count:" in line and int(line.split()[-1]):
            raise ValueError(name+line)
        if ".vgpr_count:" in line:
            print(name,line)
