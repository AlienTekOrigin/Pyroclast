#!/usr/bin/env python3
"""Estimate the VRAM and host-RAM budget for the two-rank NemoChonk EP prototype.

This is a planning tool, not a device query and not a distributed inference test.
The Vram allocator mirrors src/mem.rs: small requests share 64 MiB blocks and
large requests get their own allocation.  The dense and expert sizes are for
NemoChonk Nano 95B-A7B-Preview-Uncensored-MXFP4_MOE with the draft head off.

Examples:
    python3 tools/tp_budget.py
    python3 tools/tp_budget.py --card-gib 24 --free-gib 23.8 --reserve-gib 2
    python3 tools/tp_budget.py --chunk 256 --ctx 131072 --json
"""
import argparse
import json
import math

GIB = 1 << 30
MIB = 1 << 20
H, VOCAB, EXPERTS, MOE = 3072, 262144, 512, 28
VT, ABATCH, KX, I, L, TOPN, TASKS, SUB = 8, 128, 10, 4096, 768, 2048, 16384, 2048
GDIM = 18528
KV_POS = 4096
ALL = (MOE + 1) * EXPERTS  # includes the draft table even when draft loading is off
CONV = 16896 * 3 * 4
SSM = 24 * 64 * 128 * 4
STATE = 32 * (CONV + SSM)

# Measured from the two GGUF shards and the existing Q8_0 loader layout.
DENSE_VRAM = 4_627_994_624
EXPERT_SLOT = 2 * (768 * 4096 // 32 * 17)
OWNED_EXPERTS = MOE * (EXPERTS // 2) * EXPERT_SLOT
EMBED_HOST = VOCAB * 96 * 34


class Vram:
    def __init__(self):
        self.cur = self.left = self.total = 0

    def get(self, n):
        n = (n + 255) // 256 * 256
        if n >= 8 * MIB:
            self.total += n
        else:
            if n > self.left:
                self.cur = 64 * MIB
                self.left = self.cur
                self.total += self.cur
            self.cur += n
            self.left -= n
        return n


def fixed(v):
    requests = [
        2048,
        VT * (KX * I + 12288) * 4,
        ABATCH * 2048 * 4,
        ABATCH * 16,
        ABATCH * 1024,
        VT * 2048,
        VT * VOCAB * 4,
        256,
        VT * 2 * H * 4,
        VT * H * 4,
        VT * H * 4,
        VT * H * 4,
        H * 4,
        KV_POS * 1280,
    ]
    for n in requests:
        v.get(n)


def sized(v, c, ctx):
    sub, abatch = min(c, SUB), min(c, ABATCH)
    dots = abatch * 16 * TOPN * 4
    apart = abatch * 64 * 4096 * 4
    part = max(VT * KX * L * 4, (VT + 1) * ctx * 4) if c <= 8 else max(c * KX * L * 4, 64 * MIB)
    interp = dots + apart if c <= 8 else max((min(c, TASKS // KX + 1) * KX), sub, TASKS, min(TASKS, c * KX)) * I * 2
    if c > 8:
        pairs = min(c, TASKS // KX + 1) * KX
        pairs = max(sub, min(TASKS, pairs))
        pairs = max(pairs, min(TASKS, c * KX))
        interp = max(pairs * I * 2, dots + apart)
    requests = [
        c * 3 * H * 4, c * H * 4,
        c * H * (4 if c <= 8 else 2), c * H * (4 if c <= 8 else 2),
        c * H * (4 if c <= 8 else 2), c * H * (4 if c <= 8 else 2),
        c * EXPERTS * 4, c * L * 4, interp, part,
        sub * GDIM * (4 if c <= 8 else 2), sub * 16896 * 2,
        sub * 4096 * (4 if c <= 8 else 2), sub * 512 * 4,
        sub * 4096 * 4, sub * 16, abatch * TOPN * 4,
        1 << 20, c * KX * 4 + 4096,
    ]
    for n in requests:
        v.get(n)


def engine_vram(c, ctx, states=9):
    v = Vram()
    fixed(v)
    sized(v, c, ctx)
    for _ in range(states):
        v.get(STATE)
    v.get(ALL * 4)
    return v.total


def besides(c, marks=16):
    """Host working memory from engine.rs::besides, plus its fixed reserve."""
    return c * (KX * 17 + L * 6 + L * 4) + 24576 * L * 4 + marks * STATE + (512 << 20)


def gib(n):
    return n / GIB


def calculate(card_gib, free_gib, reserve_gib, chunk, ctx, marks):
    engine = engine_vram(chunk, ctx)
    total = int(card_gib * GIB)
    free = int(free_gib * GIB) if free_gib is not None else None
    reserve = int(reserve_gib * GIB)
    # Engine::new uses the card size minus reserve, not the currently free bytes.
    room = max(0, total - reserve - DENSE_VRAM - engine)
    arena = room & ~((2 * MIB) - 1)
    after_64 = max(0, arena - 64 * EXPERT_SLOT)
    full_kv = 32 * 8 * KV_POS * 1280
    window_kv = 8 * 8 * KV_POS * 128 * 2
    host = OWNED_EXPERTS + EMBED_HOST + besides(chunk, marks)
    return {
        "layout": "replicated dense/shared weights + half of routed experts per rank; draft off",
        "dense_vram_gib": gib(DENSE_VRAM),
        "engine_vram_gib": gib(engine),
        "owned_experts_host_gib": gib(OWNED_EXPERTS),
        "expert_slot_bytes": EXPERT_SLOT,
        "reserve_gib": reserve_gib,
        "arena_gib": gib(arena),
        "arena_after_64_expert_slots_gib": gib(after_64),
        "free_vram_gib": gib(free) if free is not None else None,
        "free_minus_fixed_and_reserve_gib": gib(max(0, free - reserve - DENSE_VRAM - engine)) if free is not None else None,
        "full_context_kv_gib": gib(full_kv),
        "eight_block_window_kv_gib": gib(window_kv),
        "host_per_rank_gib_if_all_owned_experts_are_ram": gib(host),
        "host_two_ranks_gib_if_all_owned_experts_are_ram": gib(2 * host),
        "communication_buffers": "not allocated yet; must be added before distributed model startup",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--card-gib", type=float, default=24.0)
    p.add_argument("--free-gib", type=float, default=None, help="current HIP-free bytes; optional")
    p.add_argument("--reserve-gib", type=float, default=2.0)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--ctx", type=int, default=131072)
    p.add_argument("--marks", type=int, default=16)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    if min(a.card_gib, a.reserve_gib, a.chunk, a.ctx, a.marks) < 0 or a.chunk < 256:
        p.error("card/reserve/marks must be non-negative and chunk must be at least 256")
    result = calculate(a.card_gib, a.free_gib, a.reserve_gib, a.chunk, a.ctx, a.marks)
    if a.json:
        print(json.dumps(result, indent=2))
        return
    print(result["layout"])
    for key in (
        "dense_vram_gib", "engine_vram_gib", "owned_experts_host_gib",
        "arena_gib", "arena_after_64_expert_slots_gib", "free_vram_gib",
        "free_minus_fixed_and_reserve_gib", "full_context_kv_gib",
        "eight_block_window_kv_gib", "host_per_rank_gib_if_all_owned_experts_are_ram",
        "host_two_ranks_gib_if_all_owned_experts_are_ram",
    ):
        if result[key] is not None:
            print(f"  {key}: {result[key]:.6f} GiB")
    print(f"  expert slot: {result['expert_slot_bytes']} bytes")
    print(f"  {result['communication_buffers']}")
    print("  Estimate only: no model is loaded and no distributed inference is validated.")


if __name__ == "__main__":
    main()
