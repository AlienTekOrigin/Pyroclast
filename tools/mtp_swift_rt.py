#!/usr/bin/env python3
"""Convert the Swift 1.5 / Qwen3.8-Flash-Next MTP draft head from raw BF16 tensors to a Pyroclast GGUF.

The BF16 checkpoint pieces and their manifest live under
/var/home/tanc/Strata-data/mtp.  This writes the draft head as a separate GGUF with the llama.cpp
names for a block behind the 48 model blocks (blk.48.*), every projection and every routed expert
in Q8_0, and every norm and the shared-expert gate in F32.

The checkpoint's raw RMSNorm weights are Gemma-style (the real multiplier is 1 + w, as Strata's
tools/mtp_rt.py also applies), while the main model's GGUF already stores the multipliers, so 1.0
is added to every norm here.  The routed experts' fused gate_up_proj [E, 1280, 2560] has the gate
in rows 0..639 and up in rows 640..1279 (llama.cpp conversion/qwen.py and Strata tools/mtp_rt.py).

    <python with numpy> tools/mtp_swift_rt.py [--out PATH] [--manifest PATH]

Default output: /var/home/tanc/Strata-data/mtp/mtp-pyroclast-q8_0.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the system python3.15 has no numpy; the uv python3.13 does
    sys.exit("numpy is required; run with a Python that has numpy, e.g. "
             "/home/tanc/.local/share/uv/python/cpython-3.13.1-linux-x86_64-gnu/bin/python3.13")

ROOT = Path("/var/home/tanc/Strata-data/mtp")
DEFAULT_OUT = ROOT / "mtp-pyroclast-q8_0.gguf"
BLOCKS = 48
H, M, E = 2560, 640, 512
WIDE, LOW = 10240, 320
F32, Q8_0 = 0, 8
ALIGN = 32

# IQ4_NL levels are only in the Rust converter; Q8_0 is the ggml reference (max|w| / 127, round half away).

def align(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << 16).view(np.float32)


def q8_rows(x: np.ndarray) -> bytes:
    """Quantize float32 rows (cols a multiple of 32) to Q8_0: f16 d = amax / 127, int8 q."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    cols = x.shape[1]
    assert cols % 32 == 0
    b = x.reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = (amax / np.float32(127.0)).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.zeros_like(df)
    nz = df > 0
    inv[nz] = np.float32(1.0) / df[nz]
    v = b * inv[:, None]
    q = np.sign(v) * np.floor(np.abs(v) + 0.5)
    q = np.clip(q, -127.0, 127.0).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


class TensorOut:
    def __init__(self, name: str, ty: int, dims: list[int]):
        self.name, self.ty, self.dims = name, ty, list(dims)
        n = 1
        for x in self.dims:
            n *= x
        self.weights = n
        if ty == F32:
            self.nbytes = n * 4
        elif ty == Q8_0:
            assert n % 32 == 0, (name, dims)
            self.nbytes = n // 32 * 34
        else:
            raise ValueError(ty)
        self.off = 0


def gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_gguf(out: Path, meta_items: list[tuple[str, int, object]], tensors: list[TensorOut], fill) -> None:
    """meta_items: (key, gguf value type, value). fill(f, tensor) writes tensor data at f.tell()."""
    pos = 0
    for t in tensors:
        t.off = pos
        pos = align(pos + t.nbytes)
    total = pos
    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, len(tensors), len(meta_items))
    for k, vt, v in meta_items:
        hdr += gstr(k) + struct.pack("<I", vt)
        if vt == 8:  # string
            hdr += gstr(str(v))
        elif vt == 4:  # u32
            hdr += struct.pack("<I", int(v))
        elif vt == 5:  # i32
            hdr += struct.pack("<i", int(v))
        else:
            raise ValueError(vt)
    for t in tensors:
        hdr += gstr(t.name) + struct.pack("<I", len(t.dims))
        hdr += struct.pack("<%dQ" % len(t.dims), *t.dims)
        hdr += struct.pack("<IQ", t.ty, t.off)
    base = align(len(hdr))
    with open(out, "wb") as f:
        f.write(hdr)
        f.write(b"\0" * (base - len(hdr)))
        written = 0
        for t in tensors:
            assert f.tell() == base + t.off, (t.name, f.tell() - base, t.off)
            start = f.tell()
            fill(f, t)
            assert f.tell() - start == t.nbytes, (t.name, f.tell() - start, t.nbytes)
            written += t.nbytes
            pad = align(f.tell() - base) - (f.tell() - base)
            f.write(b"\0" * pad)
        assert f.tell() - base == total, (f.tell() - base, total)
    print(f"wrote {out}: {len(tensors)} tensors, data {total} bytes ({total / (1 << 30):.2f} GiB), file {base + total} bytes ({(base + total) / (1 << 30):.2f} GiB)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Write the Swift MTP draft head as a Pyroclast Q8_0 GGUF")
    ap.add_argument("out_pos", nargs="?", default=None, help="output GGUF (default %s)" % DEFAULT_OUT)
    ap.add_argument("--out", default=None, help="output GGUF")
    ap.add_argument("--manifest", default=str(ROOT / "mtp-manifest.json"))
    ap.add_argument("--root", default=str(ROOT), help="directory that manifest file paths are relative to")
    a = ap.parse_args()
    out = Path(a.out or a.out_pos or DEFAULT_OUT)
    root = Path(a.root)
    manifest_path = Path(a.manifest)
    man = json.loads(manifest_path.read_text())
    entries = {t["name"]: t for t in man}

    # 1. verify every input file against the manifest
    checked = 0
    for name, t in entries.items():
        p = root / t["file"]
        if not p.is_file():
            return print(f"missing tensor file {p} for {name}") or 1
        n = p.stat().st_size
        if n != t["bytes"]:
            return print(f"{name}: file has {n} bytes, manifest says {t['bytes']}") or 1
        shape = t["shape"]
        prod = 1
        for x in shape:
            prod *= x
        if t["dtype"] != "BF16" or prod * 2 != t["bytes"]:
            return print(f"{name}: dtype {t['dtype']} shape {shape} does not match {t['bytes']} bytes") or 1
        checked += 1
    print(f"checked {checked} input files against {manifest_path} (lengths and BF16 shapes)")

    def src(name: str):
        t = entries[name]
        return root / t["file"], t["shape"]

    def raw_row_stream(name: str):
        """BF16 tensor straight from its file as (out rows, in columns)."""
        path, shape = src(name)
        assert len(shape) == 2, (name, shape)
        return path, shape[0], shape[1]

    norms = [
        ("blk.48.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"),
        ("blk.48.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
        ("blk.48.hc_attn_norm.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight"),
        ("blk.48.hc_ffn_norm.weight", "mtp.layers.0.mlp_hyper_connection.hc_norm.weight"),
        ("blk.48.attn_q_norm.weight", "mtp.layers.0.self_attn.q_norm.weight"),
        ("blk.48.attn_k_norm.weight", "mtp.layers.0.self_attn.k_norm.weight"),
        ("blk.48.nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight"),
    ]
    f32_gates = [("blk.48.ffn_gate_inp_shexp.weight", "mtp.layers.0.mlp.shared_expert_gate.weight")]
    q8_2d = [
        ("blk.48.hc_attn_down.weight", "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight"),
        ("blk.48.hc_attn_inject.weight", "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"),
        ("blk.48.hc_attn_up.weight", "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight"),
        ("blk.48.hc_ffn_down.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight"),
        ("blk.48.hc_ffn_inject.weight", "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"),
        ("blk.48.hc_ffn_up.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight"),
        ("blk.48.attn_q.weight", "mtp.layers.0.self_attn.q_proj.weight"),
        ("blk.48.attn_k.weight", "mtp.layers.0.self_attn.k_proj.weight"),
        ("blk.48.attn_v.weight", "mtp.layers.0.self_attn.v_proj.weight"),
        ("blk.48.attn_output.weight", "mtp.layers.0.self_attn.o_proj.weight"),
        ("blk.48.ffn_gate_inp.weight", "mtp.layers.0.mlp.gate.weight"),
        ("blk.48.ffn_gate_shexp.weight", "mtp.layers.0.mlp.shared_expert.gate_proj.weight"),
        ("blk.48.ffn_up_shexp.weight", "mtp.layers.0.mlp.shared_expert.up_proj.weight"),
        ("blk.48.ffn_down_shexp.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight"),
        ("blk.48.nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
        ("blk.48.nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
    ]
    eh_name = "blk.48.nextn.eh_proj.weight"
    expert_gate = "blk.48.ffn_gate_exps.weight"
    expert_up = "blk.48.ffn_up_exps.weight"
    expert_down = "blk.48.ffn_down_exps.weight"

    tensors: list[TensorOut] = []
    kinds: dict[str, tuple] = {}

    def add(t: TensorOut, kind: str, info):
        tensors.append(t)
        kinds[t.name] = (kind, info)

    for out_name, in_name in norms:
        path, shape = src(in_name)
        assert len(shape) == 1, (in_name, shape)
        add(TensorOut(out_name, F32, [shape[0]]), "norm", (path, shape[0]))
    for out_name, in_name in f32_gates:
        path, shape = src(in_name)
        assert shape in ([1, H], [H], [H, 1]), (in_name, shape)
        add(TensorOut(out_name, F32, [H]), "f32", (path, H))
    for out_name, in_name in q8_2d:
        path, rows, cols = raw_row_stream(in_name)
        add(TensorOut(out_name, Q8_0, [cols, rows]), "q8_2d", (path, rows, cols))

    # eh_proj: torch cat((fc_embedding, fc_hidden), dim=1) has shape [H, 2H]: GGUF dims [2H, H].
    pe, sh_e = src("mtp.fc_embedding.weight")
    ph, sh_h = src("mtp.fc_hidden.weight")
    assert sh_e == [H, H] and sh_h == [H, H], (sh_e, sh_h)
    add(TensorOut(eh_name, Q8_0, [2 * H, H]), "eh_proj", (pe, ph))
    # routed experts: first 640 rows of the 1280 axis are gate, last 640 are up
    pg, sh_g = src("mtp.layers.0.mlp.experts.gate_up_proj")
    pd, sh_d = src("mtp.layers.0.mlp.experts.down_proj")
    assert sh_g == [E, 2 * M, H] and sh_d == [E, H, M], (sh_g, sh_d)
    add(TensorOut(expert_gate, Q8_0, [H, M, E]), "experts_gu", (pg, 0))
    add(TensorOut(expert_up, Q8_0, [H, M, E]), "experts_gu", (pg, 1))
    add(TensorOut(expert_down, Q8_0, [M, H, E]), "experts_down", (pd,))

    meta = [
        ("general.architecture", 8, "qwen4exp-mtp"),
        ("general.name", 8, "Qwen3.8-Flash-Next MTP (Pyroclast Q8_0)"),
        ("general.alignment", 4, ALIGN),
        ("qwen4exp.block_count", 4, BLOCKS),
        ("qwen4exp.embedding_length", 4, H),
    ]

    def fill(f, t: TensorOut):
        kind, info = kinds[t.name]
        if kind == "norm":
            path, n = info
            u = np.frombuffer(path.read_bytes(), dtype="<u2")
            assert u.size == n, (path, u.size, n)
            v = bf16_to_f32(u) + np.float32(1.0)
            f.write(v.astype("<f4").tobytes())
        elif kind == "f32":
            path, n = info
            u = np.frombuffer(path.read_bytes(), dtype="<u2")
            assert u.size == n, (path, u.size, n)
            f.write(bf16_to_f32(u).astype("<f4").tobytes())
        elif kind == "q8_2d":
            path, rows, cols = info
            cols = int(cols)
            per = max(1, (1 << 23) // cols)  # keep each chunk's float32 form around 32 MiB
            with open(path, "rb") as g:
                done = 0
                while done < rows:
                    r = min(per, rows - done)
                    raw = g.read(r * cols * 2)
                    assert len(raw) == r * cols * 2, (path, done, r)
                    u = np.frombuffer(raw, dtype="<u2").reshape(r, cols)
                    f.write(q8_rows(bf16_to_f32(u)))
                    done += r
        elif kind == "eh_proj":
            pe, ph = info
            per = max(1, (1 << 23) // (2 * H))
            with open(pe, "rb") as fe, open(ph, "rb") as fh:
                done = 0
                while done < H:
                    r = min(per, H - done)
                    re = fe.read(r * H * 2)
                    rh = fh.read(r * H * 2)
                    assert len(re) == r * H * 2 and len(rh) == r * H * 2
                    e = bf16_to_f32(np.frombuffer(re, dtype="<u2").reshape(r, H))
                    h = bf16_to_f32(np.frombuffer(rh, dtype="<u2").reshape(r, H))
                    f.write(q8_rows(np.concatenate((e, h), axis=1)))
                    done += r
        elif kind == "experts_gu":
            path, which = info
            arr = np.memmap(path, dtype="<u2", mode="r", shape=(E, 2 * M, H))
            per = 4  # experts per chunk
            for e0 in range(0, E, per):
                e1 = min(E, e0 + per)
                part = arr[e0:e1, :M, :] if which == 0 else arr[e0:e1, M:, :]
                f.write(q8_rows(bf16_to_f32(np.asarray(part).reshape(-1, H))))
            del arr
        elif kind == "experts_down":
            (path,) = info
            arr = np.memmap(path, dtype="<u2", mode="r", shape=(E, H, M))
            per = 4
            for e0 in range(0, E, per):
                e1 = min(E, e0 + per)
                part = np.asarray(arr[e0:e1]).reshape(-1, M)
                f.write(q8_rows(bf16_to_f32(part)))
            del arr
        else:
            raise AssertionError(kind)

    write_gguf(out, meta, tensors, fill)
    # print a summary of tensor names/types for the log
    for t in tensors:
        print(f"  {t.name:36s} type {t.ty:2d} dims {t.dims} bytes {t.nbytes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
