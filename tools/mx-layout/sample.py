"""Extract the first 128 complete expert records in shard order, preserving bytes."""
import json
import struct
import subprocess
import sys
from pathlib import Path

url = ("https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/"
       "resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/consolidated-00001-of-00004.safetensors")


def fetch(start, size):
    data = subprocess.check_output([
        "curl", "-fsSL", "--retry", "3", "--max-filesize", str(max(8192, size)),
        "--range", f"{start}-{start+size-1}", f"{url}?part={start}-{size}"])
    if len(data) != size:
        raise ValueError("incomplete range")
    return data


size, = struct.unpack("<Q", fetch(0, 8))
if size != 2132120:
    raise ValueError("unexpected header")
header = json.loads(fetch(8, size))
names = sorted((k for k in header if k.startswith("layers.12.experts.")),
               key=lambda k: header[k]["data_offsets"][0])[:512]
subset = {}
start = end = header[names[0]]["data_offsets"][0]
for name in names:
    entry = header[name]
    a, b = entry["data_offsets"]
    if a != end or b <= a:
        raise ValueError("noncontiguous tensors")
    subset[name] = dict(entry, data_offsets=[a-start, b-start])
    end = b
encoded = json.dumps(subset, separators=(",", ":")).encode()
encoded += b" " * (-len(encoded) % 8)
with Path(sys.argv[1]).open("xb") as out:
    out.write(struct.pack("<Q", len(encoded)))
    out.write(encoded)
    step = 32 << 20
    for pos in range(start, end, step):
        out.write(fetch(8+size+pos, min(step, end-pos)))
