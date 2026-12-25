"""Compares the kernels of two builds, code object by code object: python3 compare_disassembly.py BEFORE/out AFTER/out (the build folders with the .co files)."""
import subprocess, re, sys, glob, os
def kernels(co):
    out = subprocess.run(["/opt/rocm/llvm/bin/llvm-objdump", "-d", "--no-show-raw-insn", co], capture_output=True, text=True).stdout
    funcs, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if m: cur = m.group(1); funcs[cur] = []; continue
        if cur is None or not line.strip(): continue
        ins = line.split("//")[0].strip()
        if ins: funcs[cur].append(re.sub(r"\s+", " ", ins))
    return funcs
base, new = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(base + "/*.co")):
    g = new + "/" + os.path.basename(f)
    a, b = kernels(f), kernels(g)
    common = [k for k in a if k in b]
    diff = [k for k in common if a[k] != b[k]]
    gone = [k for k in a if k not in b]
    print(os.path.basename(f), len(a), "kernels before,", len(b), "after:", len(common) - len(diff), "the same,", "differ:", diff[:10], "gone:", gone[:5], "new:", [k for k in b if k not in a][:40] if "nemochonk" in f else len([k for k in b if k not in a]))
