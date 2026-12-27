// Experimental NemoChonk W1 for 256-row MXFP4 tiles, gfx1100.
// Each 256-row tile stores 24 consecutive slabs of 256 16-byte blocks.
// Scales follow the same order in a separate byte array. A wave handles
// R consecutive rows; the caller supplies the wave number within the expert.
#pragma once
#include "gemv.h"

DEV f32 mx256_dot(u32x4 v, const f32* xb) {
    f32 d = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 q = v[i];
        const u32 lo = mx_hi(q, q << 4), hi = mx_hi(q >> 4, q);
        const f16x2 a = pair_lo(lo), c = pair_hi(lo), e = pair_lo(hi), f = pair_hi(hi);
        d += (f32)a.x * xb[i * 4] + (f32)a.y * xb[i * 4 + 1];
        d += (f32)c.x * xb[i * 4 + 2] + (f32)c.y * xb[i * 4 + 3];
        d += (f32)e.x * xb[i * 4 + 16] + (f32)e.y * xb[i * 4 + 17];
        d += (f32)f.x * xb[i * 4 + 18] + (f32)f.y * xb[i * 4 + 19];
    }
    return d;
}

template<int R, class Store>
DEV void mx256_up(const u8* w, const u8* s, const f32* x, int wave, Store store) {
    static_assert(R % 4 == 0 && 256 % R == 0);
    const int lane = tid() & 31, k = lane / 4 * 3;
    const int row = wave * R + lane % 4;
    const int z = (row / 256 * 24 + k) * 256 + row % 256;
    f32 xr[96];
#pragma unroll
    for (int i = 0; i < 24; ++i) {
        const f32x4 f = ((const f32x4*)(x + k * 32))[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) xr[4 * i + j] = f[j];
    }
#pragma unroll 1
    for (int r = 0; r < R; r += 4) {
        f32 acc = 0;
#pragma unroll
        for (int b = 0; b < 3; ++b) {
            const int at = z + r + 256 * b;
            acc += mx256_dot(((const u32x4*)w)[at], xr + b * 32) * (0.5f * e8m0(s[at]));
        }
        // Transpose the 4 rows x 8 partial sums across the wave. XORs 4,
        // 8 and 16 reproduce the 1, 2 and 4 tree of gemv<MX4,8,3,...>.
        acc += as_f32(xmask<4>(as_u32(acc)));
        acc += as_f32(xmask<8>(as_u32(acc)));
        acc += as_f32(swap16(as_u32(acc)));
        if (k == 0) store(row + r, acc);
    }
}
