// Where NemoChonk's keys and values lie, and how the attention reads and writes them. KV lives at the top end of the expert arena in blocks
// of 4096 positions growing downwards; each block holds, for each of the 8 attention layers, K (256 elements), V (256) and the indexer
// key (128 x f16) per position.
//
// K and V are f16. With -DKV4 (--kv nvfp4), a set of kernels of its own, they have 4.5 bits per element: a key, and just so a value, has 128
// bytes of elements, then 16 scales, as in src/qwen4/kvq.rs (`put_key`): eight elements lie in four bytes, byte j holding elements j and
// j + 4 (upper half). What the f16 KV would hold is rounded once, and all kernels read the same numbers, which are exactly f16. The
// indexer's keys, which choose the positions a token looks at, stay f16.
#pragma once
#define KV_POS 4096u
#ifdef KV4
#include "nv4.h"
typedef u8 KvEl;
#define KV_ROW 144u                                        // KvEl per key or value
DEV f16x8 kv_eight(const KvEl* row, int u) {               // elements 8u .. 8u + 7
    const u32 w = ((const u32*)row)[u];
    const f16 s = (f16)ue4m3(row[AD / 2 + (u >> 1)]);
    return __builtin_shufflevector(nv4_four(w, false) * s, nv4_four(w, true) * s, 0, 1, 2, 3, 4, 5, 6, 7);
}
DEV f16 kv_el(const KvEl* row, int e) { return kv_eight(row, e >> 3)[e & 7]; }
// Columns 16j .. 16j + 15 as the matrix units want them; `half`: which eight of them this lane has on RDNA 4.
DEV Operand kv_operand(const KvEl* row, int j, int half) {
#if RDNA4
    return kv_eight(row, 2 * j + half);
#else
    return __builtin_shufflevector(kv_eight(row, 2 * j), kv_eight(row, 2 * j + 1), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#endif
}
// Thread l of 256 has element l.
DEV void kv_put(KvEl* row, int l, f32 v) {
    const Code4 c = nv4_code((f32)(f16)v);
    if ((l & 4) == 0) row[(l >> 3) * 4 + (l & 3)] = (u8)c.byte;
    if ((l & 15) == 0) row[AD / 2 + (l >> 4)] = (u8)c.scale;
}
#else
typedef f16 KvEl;
#define KV_ROW AD
#define kv_eight(row, u) *(const f16x8*)((row) + (u) * 8)
#define kv_el(row, e) (row)[e]
#endif
#define KV_LAYER (KV_POS * (2u * (u32)sizeof(KvEl) * KV_ROW + 2u * ID))
#define KV_BLOCK (8ull * KV_LAYER)
