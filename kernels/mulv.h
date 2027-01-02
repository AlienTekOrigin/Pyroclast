// Matrix times vector for passes of a few tokens that share one read of the weights: Qwen4's and DeepSeek's dense matrices.
#pragma once
#include "gemv.h"

// ================================================================ decode: matrix times vector
// LPR lanes x NW waves share a row, 32 weights per lane, RW row-steps per group; T tokens share one read of the weights.
// `at(q)`: row q of the group as {weights, scales}. `fin(sum)`: what to do with the results sum(q, t).
struct Row { const u8* w; const u8* s; const u8* sup; const u8* ext; }; // the last two: K6 only
// What a lane reads of a row, fetched: 32 weights and what scales them. `held`: the same as a Row, of which it is block 0.
template <int FMT> struct RowRaw { u32x4 w[FMT == Q8 ? 2 : FMT == BF16P || FMT == F16P ? 4 : 1]; u32x2 ext; f16x2 sup; u16 s; };
template <int FMT> DEV void row_load(const Row& p, int blk, RowRaw<FMT>& m) {
    constexpr int N = sizeof(m.w) / sizeof(u32x4);
#pragma unroll
    for (int i = 0; i < N; ++i) m.w[i] = ((const u32x4*)p.w)[blk * N + i];
    if constexpr (N < 4) m.s = ((const u16*)p.s)[blk];
    if constexpr (N == 1) m.sup = ((const f16x2*)p.sup)[blk >> 3];
    if constexpr (FMT == K6) m.ext = ((const u32x2*)p.ext)[blk];
    if constexpr (FMT == KR5) m.ext.x = ((const u32*)p.ext)[blk];
}
template <int FMT> DEV Row held(const RowRaw<FMT>& m) { return {(const u8*)m.w, (const u8*)&m.s, (const u8*)&m.sup, (const u8*)&m.ext}; }
// Whether the next row is asked for while one is worked on, see `by_rows`: with few rows a group RDNA 2 waits for every row otherwise. With 6
// tokens a pass two rows are more than the registers hold. A file that wants it defines ROWS_AHEAD.
#ifdef ROWS_AHEAD
template <int T, int RW> constexpr bool rows_ahead = RW % 2 == 0 && T < 6;
#else
template <int T, int RW> constexpr bool rows_ahead = false;
#endif
template <int FMT, int T, int LPR, int NW, int RW, bool AHEAD = rows_ahead<T, RW>, class At, class Fin>
DEV void mulv(const f32* x, int stride, At at, Fin fin) {
    constexpr int PER = 32 / LPR;
    LDS f32 part[NW][RW * PER][T];
    const int l = tid(), lane = l & 31, wave = NW > 1 ? l >> 5 : 0, sub = lane & (LPR - 1), blk = wave * LPR + sub;
    f32 xr[T][32];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = ((const f32x4*)(x + (i64)t * stride + blk * 32))[i];
            xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
    f32 xsum[T][2];
    if constexpr (FMT == K6 || FMT == KR4 || FMT == KR5)
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                xsum[t][h] = 0;
#pragma unroll
                for (int i = 0; i < 16; ++i) xsum[t][h] += xr[t][h * 16 + i];
            }
    if constexpr (AHEAD) {
        by_rows<true, RW, RowRaw<FMT>>([&](int r, RowRaw<FMT>& m) { row_load<FMT>(at(r * PER + lane / LPR), blk, m); }, [] {}, [&](int r, const RowRaw<FMT>& m) {
            const int q = r * PER + lane / LPR, blk = 0;
            const Row p = held(m);
#include "mulv_row.h"
        });
    } else
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const int q = r * PER + lane / LPR;
        const Row p = at(q);
#include "mulv_row.h"
    }
    barrier();
    fin([&](int q, int t) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        return v;
    });
}

// A matrix whose rows lie one after the other in a K format (fmt = its bits: 4, 5, 6) or in IQ4_XS (fmt = 0), as in kq.rs: files with
// experts in i-quants have their large projections so. a.w = all of its n rows, results lie `rows` values apart.
struct MulKArgs { const u8* w; const f32* x; f32* y; i32 rows, n, fmt; };
template <int FMT, int T, int NW> DEV void mulk(const MulKArgs& a) {
    constexpr int K = NW * 1024;
    const i64 r0 = (i64)gid() * 4;
    const KParts p = kq_parts(a.w, (i64)a.n * K);
    mulv<FMT, T, 32, NW, 4>(a.x, K, [&](int q) { const i64 r = r0 + q; return Row{p.low + r * (K / 2), (const u8*)p.sc + r * (K / 16), p.sup + r * (K / 64), (const u8*)p.ext + r * (FMT == K6 ? K / 4 : K / 8)}; }, [&](auto sum) {
#pragma unroll
        for (int j = tid(); j < 4 * T; j += NW * 32) a.y[(i64)(j % T) * a.rows + r0 + j / T] = sum(j / T, j % T);
    });
}
