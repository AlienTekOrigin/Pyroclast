// One row of `mulv` (mulv.h), which includes this twice, so that the loop without AHEAD stays what it was: 32 weights of row q, block `blk` of p,
// times those of the inputs xr; the lanes' sum goes to `part`.
f32 acc[T];
#pragma unroll
for (int t = 0; t < T; ++t) acc[t] = 0;
if constexpr (FMT == Q8) {
    const u32x4* wp = (const u32x4*)(p.w + blk * 32);
    const u32x4 w0 = wp[0], w1 = wp[1];
    const f32 sc = (f32)((const f16*)p.s)[blk];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const u32 v = i < 4 ? w0[i & 3] : w1[i & 3];
        const f32 q0 = (f32)(i32)(i8)v, q1 = (f32)(i32)(i8)(v >> 8), q2 = (f32)(i32)(i8)(v >> 16), q3 = (f32)((i32)v >> 24);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const f32* xb = xr[t] + i * 4;
            acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] *= sc;
} else if constexpr (FMT == K6) {
    const u32x4 v = ((const u32x4*)p.w)[blk];
    const u32x2 e = ((const u32x2*)p.ext)[blk];
    const KScale k = kq_scale<6>(((const u16*)p.s)[blk], ((const f16x2*)p.sup)[blk >> 3]);
    f32 d[T][2];
#pragma unroll
    for (int t = 0; t < T; ++t) d[t][0] = d[t][1] = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 c = kq_codes<6>(v[i], e.x, e.y, i, h);
            const f32 q0 = (f32)(c & 255), q1 = (f32)(c >> 8 & 255), q2 = (f32)(c >> 16 & 255), q3 = (f32)(c >> 24);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const f32* xb = xr[t] + h * 16 + i * 4;
                d[t][h] += q0 * xb[0]; d[t][h] += q1 * xb[1]; d[t][h] += q2 * xb[2]; d[t][h] += q3 * xb[3];
            }
        }
#pragma unroll
    for (int t = 0; t < T; ++t)
        if constexpr (AHEAD) acc[t] = __builtin_fmaf(d[t][1] - 32.0f * xsum[t][1], k.a1, (d[t][0] - 32.0f * xsum[t][0]) * k.a0); // rounds the product that the compiler rounds in the other loop
        else acc[t] = (d[t][0] - 32.0f * xsum[t][0]) * k.a0 + (d[t][1] - 32.0f * xsum[t][1]) * k.a1;
} else if constexpr (FMT == KR4 || FMT == KR5) {
    constexpr int BITS = FMT == KR4 ? 4 : 5;
    const u32x4 v = ((const u32x4*)p.w)[blk];
    u32 e0 = 0;
    if constexpr (BITS == 5) e0 = ((const u32*)p.ext)[blk];
    const KScale k = kq_scale<BITS>(((const u16*)p.s)[blk], ((const f16x2*)p.sup)[blk >> 3]);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 c = kq_codes<BITS>(v[i], e0, 0, i, h);
            const f32 q0 = (f32)(c & 255), q1 = (f32)(c >> 8 & 255), q2 = (f32)(c >> 16 & 255), q3 = (f32)(c >> 24);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const f32* xb = xr[t] + h * 16 + i * 4;
                acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
            }
        }
#pragma unroll
    for (int t = 0; t < T; ++t)
        if constexpr (AHEAD) acc[t] = __builtin_fmaf(acc[t], k.a0, -((xsum[t][0] + xsum[t][1]) * k.c0));
        else acc[t] = acc[t] * k.a0 - (xsum[t][0] + xsum[t][1]) * k.c0;
} else if constexpr (FMT == XR4) {
    const u32x4 v = ((const u32x4*)p.w)[blk];
    const f32 sc = (f32)((const f16x2*)p.sup)[blk >> 3].x * (f32)(i32)(i8)((const u16*)p.s)[blk];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const u32 c = kq_codes<14>(v[i], 0, 0, i, h) ^ 0x80808080u; // the numbers themselves: without the 128
            const f32 q0 = (f32)(i32)(i8)c, q1 = (f32)(i32)(i8)(c >> 8), q2 = (f32)(i32)(i8)(c >> 16), q3 = (f32)((i32)c >> 24);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const f32* xb = xr[t] + h * 16 + i * 4;
                acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
            }
        }
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] *= sc;
} else if constexpr (FMT == BF16P) {
    const u32x4* wp = (const u32x4*)(p.w + blk * 64);
    u32x4 u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = wp[i];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 16; ++i) { const u32 v = u[i >> 2][i & 3]; acc[t] += as_f32(v << 16) * xr[t][i * 2]; acc[t] += as_f32(v & 0xFFFF0000u) * xr[t][i * 2 + 1]; }
} else {
    const f16x8* wp = (const f16x8*)((const f16*)p.w + blk * 32);
    f16x8 u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) u[i] = wp[i];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 32; ++i) acc[t] += (f32)u[i >> 3][i & 7] * xr[t][i];
}
#pragma unroll
for (int t = 0; t < T; ++t) { const f32 v = lane_sum<LPR>(acc[t]); if (sub == 0) part[wave][q][t] = v; }
