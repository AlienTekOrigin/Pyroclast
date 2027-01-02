// Products with the weights of a Q8_0 file as they are, for the picture readers of NemoChonk, Muse and Hy4.1.
#pragma once
#include "eyes.h"
// v_gemm for a reader in Q8_0: the weights as whole numbers, which bf16 holds exactly, and their scales, one per 32 columns of a row,
// as they lie in the file: [K / 32][N]. Each block of 32 columns is summed on its own and times its scales outside the matrix unit, so
// the products are those of the file's weights, nothing rounded but the sums in f32. The inputs are split in two as in v_gemm; both
// halves meet the weights in one go, as in v_mul. Eight waves of 64 patches x 32 rows: two sums of 4 x 2 blocks fit into the registers.
struct VGemmQ8Args {
    const i8* w; const f16* s; const f32* x; f32* add; f32* y; i32 T, K, N, gelu;
#ifdef EYES_BIAS
    const f32* bias; i32 ystride, ycol;                    // a row of y has `ystride` numbers, those of this matrix begin at `ycol`
#endif
};
KERNEL WG(256) void v_gemm_q8(VGemmQ8Args a) {
    LDS f16x8 x[2][4][128], w[4][128];                     // [half][8 columns][patch], [8 columns][row]
    LDS f32 sc[128];
    typedef u16 u16x8 __attribute__((ext_vector_type(8)));
    const int t0 = gid() * 128, r0 = gidy() * 128, l = tid(), wave = l >> 5, n = l & 15, tw = (wave & 1) * 64, rw = (wave >> 1) * 32;
    Acc<4, 2> c, b; c.t0 = tw; c.n0 = rw;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) c.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < a.K; k0 += 32) {
#pragma unroll
        for (int q = l; q < 512; q += 256) {
            const int t = q >> 2, part = q & 3;
            u16x8 hi = {0, 0, 0, 0, 0, 0, 0, 0}, lo = hi;
            if (t0 + t < a.T) {
                const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + t) * a.K + k0 + part * 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) { hi[i] = to_bf16(v[i]); lo[i] = to_bf16(v[i] - as_f32((u32)hi[i] << 16)); }
            }
            x[0][part][t] = __builtin_bit_cast(f16x8, hi);
            x[1][part][t] = __builtin_bit_cast(f16x8, lo);
        }
        {
            const int r = l >> 1, half = l & 1;
            u16x8 e0 = {0, 0, 0, 0, 0, 0, 0, 0}, e1 = e0;
            if (r0 + r < a.N) {
                const u32x4 v = *(const u32x4*)(a.w + (i64)(r0 + r) * a.K + k0 + half * 16);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const u16 h = (u16)(as_u32((f32)(i8)(v[i >> 2] >> ((i & 3) * 8))) >> 16);   // -128 .. 127: 8 digits, exact
                    if (i < 8) e0[i] = h; else e1[i - 8] = h;
                }
            }
            w[half * 2][r] = __builtin_bit_cast(f16x8, e0);
            w[half * 2 + 1][r] = __builtin_bit_cast(f16x8, e1);
        }
        if (l < 128) sc[l] = r0 + l < a.N ? (f32)a.s[(i64)(k0 >> 5) * a.N + r0 + l] : 0.0f;
        barrier();
        if (t0 + tw < a.T) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 2; ++i) b.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                auto get = [&](const f16x8 (&m)[4][128], int row) {
#if RDNA4
                    return m[st * 2 + ((l >> 4) & 1)][row];
#else
                    Operand o; o.lo = m[st * 2][row]; o.hi = m[st * 2 + 1][row]; return o;
#endif
                };
                Operand fb[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) fb[i] = get(w, rw + i * 16 + n);
#pragma unroll
                for (int half = 1; half >= 0; --half)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const Operand fa = get(x[half], tw + j * 16 + n);
#pragma unroll
                        for (int i = 0; i < 2; ++i) b.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb[i]), b.c[j][i]);
                    }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const f32 s = sc[rw + i * 16 + n];             // a lane's results all belong to weight row n of their block
#pragma unroll
                for (int j = 0; j < 4; ++j) c.c[j][i] += b.c[j][i] * s;
            }
        }
        barrier();
    }
    gemm_out(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= a.N) return;
#ifdef EYES_BIAS
        const i64 i = (i64)(t0 + t) * a.ystride + a.ycol + r0 + r;
        v += a.bias[r0 + r];
#else
        const i64 i = (i64)(t0 + t) * a.N + r0 + r;
#endif
        if (a.gelu) v *= 0.5f * __ocml_erfc_f32(v * -0.70710678118654752f);
        if (a.add) a.add[i] += v; else a.y[i] = v;
    });
}
