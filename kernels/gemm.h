// Matrix times matrix on the matrix units, for prompts.
#pragma once
#include "gemv.h"
#ifdef RAW
#include "raw.h"
#endif
#ifdef ANY
#include "any.h"
#endif

// ================================================================ prefill GEMM on the WMMA units
// Each wave computes P*16 tokens x Q*16 weight rows in registers; TW x NW waves share one staged tile of KS columns in LDS.
// The matrix unit does 70 T mult-adds/s, fetching operands from LDS is what limits it: big register tiles reuse each fetch.
// How operands and results lie in the lanes differs between RDNA 3 and RDNA 4: see `mmul` in prelude.h, also for RDNA 2.
// Indexed [8 columns][row], so that the lanes of a wave read adjacent 16-byte pieces: no LDS bank conflicts.
template <int T, int N, int KS> struct Tile { f16x8 x[KS / 8][T]; f16x8 w[KS / 8][N]; };
// The sums of a wave, and the first token and row in the tile that they belong to.
template <int P, int Q> struct Acc { f32x8 c[P][Q]; int t0, n0; };
// Which of a tile's TW blocks of tokens a wave takes. The waves of a group go to four SIMDs in turn. With eight waves and two blocks each
// SIMD gets one wave of either block: where the second one is empty, which is common with experts, all four work and not two of them.
template <int TW, int NW> DEV int wave_block(int wave) { return TW == 2 && NW == 4 ? (wave ^ (wave >> 2)) & 1 : wave % TW; }

// Two of four bytes as f16: a byte b below the high byte 0x64 is the number 1024 + b. Exact, two weights at a time.
DEV f16x2 i8_pair(u32 b, u32 which) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, which)) - (f16)1152; }
// MX4C is unpacked by lanes that write rows 4 apart, in several slabs of 8 columns at once. In the same place of every slab those would all lie
// in a few banks of the LDS and wait for each other; so each slab has its rows in another order.
template <int FMT> DEV int row_at(int r, int slab) { return FMT == MX4C ? r ^ (slab & 3) : r; }
// A format as a value, for functions that are called with one.
template <int F> struct FormatOf { static constexpr int FMT = F; };
// What a step of KS columns needs, from memory into the tile: the inputs, and the weights as f16. By NT lanes, this one is number l.
// `at_row`: which row, counted from row0, is number r of the tile (formats that lie row by row).
struct SameRow { __attribute__((device, always_inline)) int operator()(int r) const { return r; } };
template <int FMT, int NT, int TT, int NN, int KS, class XRow, class RowAt>
DEV void gemm_fill(Tile<TT, NN, KS>& m, const int l, const u8* w, const u8* s, int K, int row0, int rows, int cnt, int k0, XRow xrow, RowAt at_row) {
    static_assert(KS % 32 == 0); // the formats are unpacked 32 columns at a time
    // Rows past the end read the last one instead: nobody stores their results, and without a branch the reads of a lane go out together (#198).
    const auto there [[maybe_unused]] = [&](int row) { return row < rows ? row : rows - 1; };
    {
        // The inputs of the whole tile. If a lane's pieces lie in one token row (the usual case), the row is
        // addressed once and the pieces follow each other with constant offsets: one address, no spills.
        constexpr int KQ = KS / 8, XIT = TT * KQ / NT;
        if constexpr (TT * KQ % NT == 0 && XIT <= KQ && KQ % XIT == 0) {
            const int q0 = l * XIT, t = q0 / KQ, off0 = (q0 % KQ) * 8;
            if (cnt >= TT) {
                f16x8 vs[XIT];
                if constexpr (FMT == BF16P) {
#pragma unroll
                    for (int i = 0; i < XIT; ++i) vs[i] = xrow(t, k0 + off0 + i * 8);
                } else {
                    const f16* xr = xrow(t);
#pragma unroll
                    for (int i = 0; i < XIT; ++i) vs[i] = *(const f16x8*)(xr + k0 + off0 + i * 8);
                }
#pragma unroll
                for (int i = 0; i < XIT; ++i) m.x[off0 / 8 + i][t] = vs[i];
            } else {
                f16x8 vs[XIT];
#pragma unroll
                for (int i = 0; i < XIT; ++i) vs[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (t < cnt) {
                    if constexpr (FMT == BF16P) {
#pragma unroll
                        for (int i = 0; i < XIT; ++i) vs[i] = xrow(t, k0 + off0 + i * 8);
                    } else {
                        const f16* xr = xrow(t);
#pragma unroll
                        for (int i = 0; i < XIT; ++i) vs[i] = *(const f16x8*)(xr + k0 + off0 + i * 8);
                    }
                }
#pragma unroll
                for (int i = 0; i < XIT; ++i) m.x[off0 / 8 + i][t] = vs[i];
            }
        } else {
#pragma unroll
            for (int q = l; q < TT * KQ; q += NT) {
                const int t = q / KQ, off = (q % KQ) * 8;
                f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (t < cnt) {
                    if constexpr (FMT == BF16P) v = xrow(t, k0 + off);
                    else v = *(const f16x8*)(xrow(t) + k0 + off);
                }
                m.x[off / 8][t] = v;
            }
        }
    }
    if constexpr (FMT == Q8 || FMT == Q8T) {
#pragma unroll
        for (int q = l; q < NN * (KS / 16); q += NT) {
            const int r = q / (KS / 16), off = (q % (KS / 16)) * 16, row = there(row0 + r);
            f16x8 lo, hi;
            // Q8T: all that one step needs lies in one piece. Fetched from many rows instead, it took twice as long.
            const i64 at = FMT == Q8T ? (i64)row0 * K + (i64)k0 * NN + r * KS + off : (i64)row * K + k0 + off;
            const u32x4 v = *(const u32x4*)(w + at);
            const f16 sc = ((const f16*)s)[at >> 5];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 b = v[i] ^ 0x80808080u;  // weight + 128
                const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                f16x8& d = i < 2 ? lo : hi;
                const int o = (i & 1) * 4;
                d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
            }
            m.w[off / 8][r] = lo;
            m.w[off / 8 + 1][r] = hi;
        }
    } else if constexpr (FMT == K4T || FMT == K5T || FMT == K6T || FMT == I3T || FMT == I4T || FMT == K8T || FMT == K40T || FMT == K51T) { // whole tiles, laid out as for Q8T; s: the upper bits, if they lie apart
        constexpr int BITS = FMT == K4T ? 4 : FMT == K5T ? 5 : FMT == K6T ? 6 : FMT == I3T ? 3 : FMT == K8T ? 8 : FMT == K40T ? 40 : FMT == K51T ? 51 : 14;
        KParts p = kq_parts(w, (i64)rows * K);
        if (s) p.ext = (const u32*)s;
        if constexpr (BITS == 51) p = q51_parts(w, (i64)rows * K);
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
            const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
            const u32x4 v = ((const u32x4*)p.low)[b];
            KScale k;
            if constexpr (BITS == 51) k = kq_scale<BITS>(p.sc[b], (f16x2){((const f16*)p.sup)[b], 0});
            else k = kq_scale<BITS>(p.sc[b], ((const f16x2*)p.sup)[(i64)(row0 + r) * (K / 256) + ((k0 + off) >> 8)]);
            u32 e0 = 0, e1 = 0;
            if constexpr (BITS == 5 || BITS == 51) e0 = p.ext[b];
            if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b]; e0 = e.x; e1 = e.y; }
            u32x4 up = {0, 0, 0, 0};
            if constexpr (BITS == 8) up = ((const u32x4*)p.ext)[b];
            // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight, rounded to f16 once
            const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
            f16x8 e[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    u32 c = kq_codes<BITS>(v[i], BITS == 8 ? up[i] : e0, e1, i, h);
                    if constexpr (BITS == 8) c ^= 0x80808080u;     // weight + 128
                    const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                    const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                    f16x8& d = e[h * 2 + (i >> 1)];
                    const int at = (i & 1) * 4;
                    d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
    } else if constexpr (FMT == KR4 || FMT == KR5 || FMT == K6 || FMT == XR4) { // rows one after the other, in a K format or IQ4_XS
        constexpr int BITS = FMT == KR5 ? 5 : FMT == K6 ? 6 : FMT == XR4 ? 14 : 4;
        const KParts p = kq_parts(w, (i64)rows * K);
        if constexpr (NN * (KS / 16) == NT) {          // 16 of the 32 weights a lane: the words 2P, 2P + 1, both halves of the block
#pragma unroll
            for (int q = l; q < NN * (KS / 16); q += NT) {
                const int r = q / (KS / 16), t = q % (KS / 16), bcol = t >> 1, hf = t & 1, row = there(row0 + at_row(r));
                f16x8 e[2];
                const i64 b = ((i64)row * K + k0 + bcol * 32) >> 5;
                const u32x2 v = ((const u32x2*)p.low)[b * 2 + hf];
                const f16x2 sup = ((const f16x2*)p.sup)[b >> 3];
                const KScale k = kq_scale<BITS>(p.sc[b], sup);
                u32 e0 = 0, e1 = 0;
                if constexpr (BITS == 5) e0 = p.ext[b];
                if constexpr (BITS == 6) { const u32x2 x = ((const u32x2*)p.ext)[b]; e0 = x.x; e1 = x.y; }
                const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int wd = 0; wd < 2; ++wd) {
                        const u32 vv = wd ? v.y : v.x;
                        const u32 c = kq_codes<BITS>(vv, e0, e1, 2 * hf + wd, h);
                        const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                        const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                        f16x8& d = e[h];
                        const int at = wd * 4;
                        d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                    }
                m.w[bcol * 4 + hf][r] = e[0];
                m.w[bcol * 4 + 2 + hf][r] = e[1];
            }
        } else {
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = there(row0 + at_row(r));
            f16x8 e[4];
            const i64 b = ((i64)row * K + k0 + off) >> 5;
            const u32x4 v = ((const u32x4*)p.low)[b];
            const f16x2 sup = ((const f16x2*)p.sup)[b >> 3];
            const KScale k = kq_scale<BITS>(p.sc[b], sup);
            u32 e0 = 0, e1 = 0;
            if constexpr (BITS == 5) e0 = p.ext[b];
            if constexpr (BITS == 6) { const u32x2 x = ((const u32x2*)p.ext)[b]; e0 = x.x; e1 = x.y; }
            // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight, rounded to f16 once
            const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const u32 c = kq_codes<BITS>(v[i], e0, e1, i, h);
                    const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                    const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                    f16x8& d = e[h * 2 + (i >> 1)];
                    const int at = (i & 1) * 4;
                    d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
        }
#ifdef IQ
    } else if constexpr (FMT == IQ8T || FMT == IQ4T || FMT == IQ4XT) { // whole tiles, laid out as for Q8T: see iq_bytes
        constexpr int FORM = FMT == IQ8T ? 0 : FMT == IQ4T ? 1 : 2;
        const IqParts p = iq_parts(w, (i64)rows * K);
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
            const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
            const u32 meta = p.meta[b];
            const IqBlock g = iq_bytes<FORM>(p.idx[b], p.sgn[b], meta);
            const f32 unit = p.unit[(i64)(row0 + r) * (K / 256) + ((k0 + off) >> 8)];
            const f32 a0 = unit * iq_scale(meta, 0), a1 = unit * iq_scale(meta, 1);
            f16x8 e[4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                const u32 c = g.w[j] ^ 0x80808080u;
                const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                const f32 a = j < 4 ? a0 : a1, o = -1152.0f * a;
                f16x8& d = e[j >> 1];
                const int at = (j & 1) * 4;
                d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
#endif
#ifdef RAW
    } else if constexpr (FMT == RAW0 || FMT == RAW1 || FMT == RAW2 || FMT >= RAW3) { // as in the file, row after row: see raw.h
        constexpr int FORM = FMT >= RAW3 ? FMT - RAW3 + 3 : FMT - RAW0;
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = there(row0 + at_row(r)), c = (k0 + off) >> 5;
            f16x8 e[4];
            const Raw g = raw_block<FORM, true>(w + ((i64)row * (K / 256) + (c >> 3)) * raw_bytes(FORM), c & 7);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                const u32 b = FORM < 7 ? g.g.w[j] : g.g.w[j] ^ 0x80808080u;
                const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04030402u));
#ifdef MORE
                const f32 a = g.s[j >> 2], o = -1152.0f * a - g.o[j >> 2];
#else
                const f32 a = g.s[j >> 2], o = -1152.0f * a;
#endif
                f16x8& d = e[j >> 1];
                const int at = (j & 1) * 4;
                d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
#endif
#ifdef ANY
    } else if constexpr (FMT == ANYT) {                // `at_row`: an AnyRows of any.h. A wave's rows are all of one matrix
        if constexpr (NN * (KS / 16) == NT) {           // half a 32-weight block a lane, all lanes busy
            any_pick<RowAt::wide>(__builtin_amdgcn_readfirstlane(at_row.f(l / (KS / 16))), [&](auto F) {
#pragma unroll
                for (int q = l; q < NN * (KS / 16); q += NT) {
                    const int r = q / (KS / 16), t = q % (KS / 16), bcol = t >> 1, hf = t & 1;
                    f16x8 e[2];
                    e[0] = e[1] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                    at_row.template fill_half<decltype(F)::f>(r, k0 + bcol * 32, hf, e);
                    m.w[bcol * 4 + hf][r] = e[0];
                    m.w[bcol * 4 + 2 + hf][r] = e[1];
                }
            });
        } else {
        any_pick<RowAt::wide>(__builtin_amdgcn_readfirstlane(at_row.f(l / (KS / 32))), [&](auto F) {
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                at_row.template fill<decltype(F)::f>(r, k0 + off, e);
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
        });
        }
    } else if constexpr (FMT == ANYC) {                // `at_row`: an XCols of anyx.h, for matrices that lie column by column
        at_row.template fill<NT, NN, KS>(m, w, k0, row0);
    } else if constexpr (FMT == ANYP) {                // `at_row`: an AnyTile of anyn.h, whose rows may be of several matrices
#pragma unroll 1
        for (int i = at_row.a; i <= at_row.b; ++i) {
            const auto part = i == at_row.a ? at_row.one : at_row.all->p[i];
            const AnyRows<false, false> of{{part.w, part.f}, {part.w, part.f}, part.rows, K, row0 - part.from};
            any_pick<true>(part.f, [&](auto F) {
#pragma unroll
                for (int q = l; q < NN * (KS / 32); q += NT) {
                    const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = there(row0 + r);
                    if (row < part.from || row >= part.from + part.rows) continue;
                    f16x8 e[4];
                    if constexpr (decltype(F)::f == A_Q80) { // as for Q8
                        const i64 at = (i64)(row - part.from) * K + k0 + off;
                        const u32x4* v = (const u32x4*)(part.w + at);
                        const f16 sc = ((const f16*)(part.w + (i64)part.rows * K))[at >> 5];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const u32 b = v[i >> 2][i & 3] ^ 0x80808080u;
                            const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                            f16x8& d = e[i >> 1];
                            const int o = (i & 1) * 4;
                            d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
                        }
                    } else
                    of.template fill<decltype(F)::f>(r, k0 + off, e);
#pragma unroll
                    for (int j = 0; j < 4; ++j) m.w[off / 8 + j][r] = e[j];
                }
            });
        }
#endif
#ifdef MIXED
#ifdef IQ
    } else if constexpr (FMT == COL4_X || FMT == COL4_S) { // s: the codebook, in the group's own memory
        col4_tile<FMT == COL4_S, NT, NN>(m, w, (const u32x2*)s, row0, rows, k0, l);
#endif
    } else if constexpr (FMT >= MIXED) {               // any of formats.h, row after row; w: the whole matrix of `rows` rows
        constexpr int F = FMT - MIXED;
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = there(row0 + at_row(r));
            f16x8 e[4];
            const i64 b = ((i64)row * K + k0 + off) >> 5;
            MixRaw x;
            mix_load<F, false>(x, w, (i64)rows * K, b, b >> 3, 0, 0);
            const MixScale c = mix_scale<F>(x);
#pragma unroll
            for (int j = 0; j < 4; ++j) {          // one multiply-add gives the weight, rounded to f16 once
                f16x2 v[4];
                mix_eight<F, false>(x, c.signs, j >> 1, j & 1, v, FarBook<F>());
                const f32 a = c.a[j >> 1], o = -c.c[j >> 1];
#pragma unroll
                for (int i = 0; i < 4; ++i) { e[j][i * 2] = (f16)((f32)v[i].x * a + o); e[j][i * 2 + 1] = (f16)((f32)v[i].y * a + o); }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
#endif
    } else if constexpr (FMT == BFW) {                 // bf16 weights, times 16: f16 then holds all but the tiniest exactly
#pragma unroll
        for (int q = l; q < NN * (KS / 8); q += NT) {
            const int r = q / (KS / 8), off = (q % (KS / 8)) * 8, row = there(row0 + at_row(r));
            f16x8 v;
            const u32x4 b = *(const u32x4*)((const u16*)w + (i64)row * K + k0 + off);
#pragma unroll
            for (int i = 0; i < 4; ++i) { const u32 x = b[i]; v[i * 2] = (f16)(as_f32(x << 16) * 16.0f); v[i * 2 + 1] = (f16)(as_f32(x & 0xFFFF0000u) * 16.0f); }
            m.w[off / 8][r] = v;
        }
    } else if constexpr (FMT == MX4) {
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = there(row0 + r);
            const i64 b = ((i64)row * K + k0 + off) >> 5;
            const u32x4 v = ((const u32x4*)w)[b];
            const f16 sc = (f16)(0.5f * e8m0(s[b]));
            f16x8 e[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 lo = mx_hi(v[i], v[i] << 4), hi = mx_hi(v[i] >> 4, v[i]);
                const f16x2 p0 = pair_lo(lo) * sc, p1 = pair_hi(lo) * sc, p2 = pair_lo(hi) * sc, p3 = pair_hi(hi) * sc;
                const int o = (i & 1) * 4;
                f16x8& d = e[i >> 1];
                f16x8& g = e[2 + (i >> 1)];
                d[o] = p0.x; d[o + 1] = p0.y; d[o + 2] = p1.x; d[o + 3] = p1.y;
                g[o] = p2.x; g[o + 1] = p2.y; g[o + 2] = p3.x; g[o + 3] = p3.y;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
    } else if constexpr (FMT == NV4T) {                // whole tiles, laid out as for Q8T; weights times scales are exact in f16
        const u16* scp = (const u16*)(w + (i64)rows * K / 2);
#pragma unroll
        for (int q = l; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
            const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
            const u32x4 v = ((const u32x4*)w)[b];
            const u32 s2 = scp[b];
            const f16 s0 = (f16)ue4m3(s2 & 255), s1 = (f16)ue4m3(s2 >> 8);
            f16x8 e[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 lo = mx_hi(v[i], v[i] << 4), hi = mx_hi(v[i] >> 4, v[i]);
                const f16x2 p0 = pair_lo(lo) * s0, p1 = pair_hi(lo) * s0, p2 = pair_lo(hi) * s1, p3 = pair_hi(hi) * s1;
                const int o = (i & 1) * 4;
                f16x8& d = e[i >> 1];
                f16x8& g = e[2 + (i >> 1)];
                d[o] = p0.x; d[o + 1] = p0.y; d[o + 2] = p1.x; d[o + 3] = p1.y;
                g[o] = p2.x; g[o + 1] = p2.y; g[o + 2] = p3.x; g[o + 3] = p3.y;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
        }
    } else if constexpr (FMT == MX4C) {                // whole tiles of 128 rows only; a lane turns 8 columns x 8 rows
#pragma unroll
        for (int q = l; q < NN / 16 * (KS / 8) * 2; q += NT) {
            const int hw = q & 1, qq = q >> 1;
            const int cg = qq % (KS / 8), bg = qq / (KS / 8), piece = row0 / 128 + (bg >> 3), at = (bg & 7) * 8, c0 = k0 + cg * 8;
            const u32x4 sv = *(const u32x4*)(s + (i64)piece * (K / 32 * 128) + (c0 >> 5) * 128 + at * 2);
            f16x8 e[8];
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const u32 v = *(const u32*)(w + (i64)piece * (K * 64) + (c0 + c) * 64 + at + hw * 4);
                const u32 lo = mx_hi(v, v << 4), hi = mx_hi(v >> 4, v);
                const f16x2 p0 = pair_lo(lo), p1 = pair_hi(lo), p2 = pair_lo(hi), p3 = pair_hi(hi);
                e[0][c] = p0.x; e[1][c] = p0.y; e[2][c] = p1.x; e[3][c] = p1.y;
                e[4][c] = p2.x; e[5][c] = p2.y; e[6][c] = p3.x; e[7][c] = p3.y;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32 byte = sv[hw * 2 + (j >> 1)] >> ((j & 1) * 8);
                const f16 sc0 = (f16)(0.5f * e8m0((u8)byte));
                const f16 sc1 = (f16)(0.5f * e8m0((u8)(byte >> 16)));
                m.w[cg][row_at<FMT>((bg >> 3) * 128 + at + hw * 4 + j, cg)] = e[j] * sc0;
                m.w[cg][row_at<FMT>((bg >> 3) * 128 + at + hw * 4 + j + 64, cg)] = e[j + 4] * sc1;
            }
        }
    } else {
#pragma unroll
        for (int q = l; q < NN * (KS / 8); q += NT) {
            const int r = q / (KS / 8), off = (q % (KS / 8)) * 8, row = there(row0 + r);
            const f16x8 v = *(const f16x8*)((const f16*)w + (i64)row * K + k0 + off);
            m.w[off / 8][r] = v;
        }
    }
}
// The products of a step: P x Q blocks of 16 x 16, from token t0 and row n0 of the tile on.
// `FEW`: tiles are often far from full, so a wave leaves out every 16 tokens that are not there. The numbers are the same.
// Waves that multiply go before those that fetch and unpack. Measured with MX4C, 3 to 7% faster; with MX4 it made no difference. (From
// seb-v/fp32_sgemm_amd, which puts calculating before the LDS.)
template <int FMT, int PRIORITY> DEV void priority() { if constexpr (FMT == MX4C) __builtin_amdgcn_s_setprio(PRIORITY); }
template <int FMT, bool FEW, int TT, int NN, int KS, int P, int Q>
DEV void gemm_step(const Tile<TT, NN, KS>& m, const int l, int t0, int n0, int cnt, Acc<P, Q>& acc) {
    priority<FMT, 3>();
    const int n = l & 15, lead [[maybe_unused]] = mm_lead(l, n);
    if constexpr (FEW) {
        static_assert(FMT != BF16P);
        const int live = __builtin_amdgcn_readfirstlane(cnt - t0);
        if (live > 0)
        // MX4C's four steps otherwise pin 256 VGPR; two keep it spill-free, other formats keep full KS / 16.
#pragma clang loop unroll_count(FMT == MX4C ? 2 : KS / 16)
        for (int st = 0; st < KS / 16; ++st) {
            Operand fb[Q];
#if RDNA4
            const int half = (l >> 4) & 1;             // a lane needs only its 8 of the 16 columns
#endif
#pragma unroll
            for (int i = 0; i < Q; ++i) {
#if RDNA4
                fb[i] = m.w[st * 2 + half][row_at<FMT>(n0 + i * 16 + n, st * 2 + half)];
#else
                fb[i].lo = m.w[st * 2][row_at<FMT>(n0 + i * 16 + n, st * 2)];
                fb[i].hi = m.w[st * 2 + 1][row_at<FMT>(n0 + i * 16 + n, st * 2 + 1)];
#endif
            }
#pragma unroll
            for (int j = 0; j < P; ++j)
                if (live > j * 16) {
                    Operand fa;
#if RDNA4
                    fa = m.x[st * 2 + half][t0 + j * 16 + n];
#else
                    const int at = t0 + j * 16 + lead;
                    fa.lo = m.x[st * 2][at];
                    fa.hi = m.x[st * 2 + 1][at];
#endif
#if RDNA2
                    mmuls_led<Q>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[Q])fb, acc.c[j]);
#else
#pragma unroll
                    for (int i = 0; i < Q; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
#endif
                }
        }
    } else
    if (t0 < cnt)
#pragma unroll
    for (int st = 0; st < KS / 16; ++st) {
        // The weights stay in registers for all P token blocks; the tokens are fetched one block at a time,
        // so that not P + Q operands are live at once (fewer registers, no spills). Not on RDNA 2: there a product is many ordinary
        // instructions, which every fetch in between may hold up, and nothing spills either way (#200).
#if RDNA2
        Operand fa[P];
#pragma unroll
        for (int j = 0; j < P; ++j) {
            const int at = t0 + j * 16 + (FMT == BF16P ? n : lead);
            fa[j].lo = m.x[st * 2][at];
            fa[j].hi = m.x[st * 2 + 1][at];
        }
#endif
        Operand fb[Q];
#if RDNA4
        const int half = (l >> 4) & 1;                 // a lane needs only its 8 of the 16 columns
#pragma unroll
        for (int i = 0; i < Q; ++i) fb[i] = m.w[st * 2 + half][row_at<FMT>(n0 + i * 16 + n, st * 2 + half)];
#else
#pragma unroll
        for (int i = 0; i < Q; ++i) {
            fb[i].lo = m.w[st * 2][row_at<FMT>(n0 + i * 16 + n, st * 2)];
            fb[i].hi = m.w[st * 2 + 1][row_at<FMT>(n0 + i * 16 + n, st * 2 + 1)];
        }
#endif
#if RDNA2
#pragma unroll
        for (int j = 0; j < P; ++j) {
            if constexpr (FMT == BF16P) mmuls<true, Q>(__builtin_bit_cast(Row16, fa[j]), (const Row16 (&)[Q])fb, acc.c[j]);
            else mmuls_led<Q>(__builtin_bit_cast(Row16, fa[j]), (const Row16 (&)[Q])fb, acc.c[j]);
        }
#else
#pragma unroll
        for (int j = 0; j < P; ++j) {
            Operand fa;
#if RDNA4
            fa = m.x[st * 2 + half][t0 + j * 16 + n];
#else
            const int at = t0 + j * 16 + (FMT == BF16P ? n : lead);
            fa.lo = m.x[st * 2][at];
            fa.hi = m.x[st * 2 + 1][at];
#endif
#pragma unroll
            for (int i = 0; i < Q; ++i) {
                if constexpr (FMT == BF16P) acc.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb[i]), acc.c[j][i]);
                else acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
            }
        }
#endif
    }
}
template <int P, int Q> DEV void gemm_begin(Acc<P, Q>& acc, int t0, int n0) {
    acc.t0 = t0; acc.n0 = n0;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
}
// `len`: columns to multiply, if not all K.
template <int FMT, int TW, int NW, int P, int Q, int KS, bool FEW = false, class XRow, class RowAt = SameRow>
DEV void gemm(Tile<TW * P * 16, NW * Q * 16, KS>& m, const u8* w, const u8* s, int K, int row0, int rows, int cnt, XRow xrow, Acc<P, Q>& acc, int len = 0, RowAt at_row = {}) {
    const int l = tid(), wave = l >> 5, t0 = wave_block<TW, NW>(wave) * P * 16, n0 = (wave / TW) * Q * 16;
    gemm_begin(acc, t0, n0);
#pragma unroll 1
    for (int k0 = 0; k0 < (len ? len : K); k0 += KS) {
        gemm_fill<FMT, TW * NW * 32>(m, l, w, s, K, row0, rows, cnt, k0, xrow, at_row);
        barrier();
        gemm_step<FMT, FEW>(m, l, t0, n0, cnt, acc);
        priority<FMT, 0>();
        barrier();
    }
}
// The same numbers from a group of twice as many waves with two roles: the first half multiplies one tile, the second half unpacks the next
// one meanwhile, so that nobody waits for memory (the idea is leisenx111's, #198). Only the first half has results: see `multiplies`.
DEV bool multiplies(int threads) { return __builtin_amdgcn_readfirstlane(tid()) < threads; }
template <int FMT, int TW, int NW, int P, int Q, int KS, bool FEW = false, class XRow, class RowAt = SameRow>
DEV void gemm_roles(Tile<TW * P * 16, NW * Q * 16, KS> (&m)[2], const u8* w, const u8* s, int K, int row0, int rows, int cnt, XRow xrow, Acc<P, Q>& acc, RowAt at_row = {}, int len = 0) {
    constexpr int NT = TW * NW * 32;
    if (!len) len = K;
    const bool mul = multiplies(NT);
    const int l = tid() % NT, wave = l >> 5, t0 = wave_block<TW, NW>(wave) * P * 16, n0 = (wave / TW) * Q * 16;
    gemm_begin(acc, t0, n0);
    if (!mul) gemm_fill<FMT, NT>(m[0], l, w, s, K, row0, rows, cnt, 0, xrow, at_row);
    barrier();
#pragma unroll 1
    for (int k0 = 0; k0 < len; k0 += KS) {
        const int at = (k0 / KS) & 1;
        if (mul) gemm_step<FMT, FEW>(m[at], l, t0, n0, cnt, acc);
        else if (k0 + KS < len) gemm_fill<FMT, NT>(m[at ^ 1], l, w, s, K, row0, rows, cnt, k0 + KS, xrow, at_row);
        barrier();
    }
}
#if defined(__GFX11__) && !RDNA4 && !RDNA2
// RDNA 3: as `gemm`, with the same numbers, but the next K step is on its way from memory into registers while this one is multiplied,
// so the waves do not stand still for it. That takes 25 to 40 more registers: too many make them spill. Q8, Q8T, MX4 and F16P only.
// SKIP: a wave leaves out its rows of 16 tokens that are past `cnt`; their results are then zeros. For tiles that are often not full.
template <int FMT, int TW, int NW, int P, int Q, int KS, bool SWIZZLE = false, bool SKIP = false, class XRow = void>
DEV void gemm_ahead(Tile<TW * P * 16, NW * Q * 16, KS>& m, const u8* w, const u8* s, int K, int row0, int rows, int cnt, XRow xrow, Acc<P, Q>& acc) {
    static_assert(FMT == Q8 || FMT == Q8T || FMT == MX4 || FMT == F16P);
    static_assert(!SWIZZLE || KS == 32);
    constexpr bool BYTES = FMT == Q8 || FMT == Q8T, PLAIN = FMT == F16P;
    constexpr int NT = TW * NW * 32, TT = TW * P * 16, NN = NW * Q * 16;
    constexpr int XN = TT * (KS / 8), WN = NN * (KS / (PLAIN ? 8 : 32)); // pieces of a step
    constexpr int NX = (XN + NT - 1) / NT, NB = (WN + NT - 1) / NT;                      // and of a lane
    auto xr = [](int t, int slab) { return SWIZZLE ? t ^ (slab * 2) : t; };
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = wave_block<TW, NW>(wave) * P * 16, n0 = (wave / TW) * Q * 16;
    acc.t0 = t0; acc.n0 = n0;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f16x8 xs[NX];
    u32x4 ws[NB][BYTES ? 2 : 1];
    f16 sc[NB];
    auto read = [&](int k0) {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int q = l + i * NT, t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            xs[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
            if (q < XN && t < cnt) xs[i] = *(const f16x8*)(xrow(t) + k0 + off);
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int q = l + i * NT;
            if constexpr (PLAIN) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8;
                ws[i][0] = (u32x4){0, 0, 0, 0};
                if (q < WN && row0 + r < rows) ws[i][0] = *(const u32x4*)((const f16*)w + (i64)(row0 + r) * K + k0 + off);
            } else {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
#pragma unroll
                for (int h = 0; h < (BYTES ? 2 : 1); ++h) ws[i][h] = (u32x4){0, 0, 0, 0};
                sc[i] = 0;
                if (q < WN && row0 + r < rows) {
                    const i64 at = FMT == Q8T ? (i64)row0 * K + (i64)k0 * NN + r * KS + off : (i64)(row0 + r) * K + k0 + off;
                    if constexpr (BYTES) {
                        ws[i][0] = *(const u32x4*)(w + at); ws[i][1] = *(const u32x4*)(w + at + 16);
                        sc[i] = ((const f16*)s)[at >> 5];
                    } else {
                        ws[i][0] = ((const u32x4*)w)[at >> 5];
                        sc[i] = (f16)(0.5f * e8m0(s[at >> 5]));
                    }
                }
            }
        }
    };
    // the same in all lanes of a wave, which the compiler cannot see
    const int full = SKIP ? (int)__builtin_amdgcn_readfirstlane((cnt - t0 + 15) >> 4) : P;
    read(0);
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KS) {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int q = l + i * NT, slab = q % (KS / 8);
            if (q < XN) m.x[slab][xr(q / (KS / 8), slab)] = xs[i];
        }
#pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int q = l + i * NT;
            if constexpr (PLAIN) {
                if (q < WN) m.w[q % (KS / 8)][q / (KS / 8)] = __builtin_bit_cast(f16x8, ws[i][0]);
            } else {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                f16x8 e[4];
                if constexpr (BYTES) {
#pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        const u32 b = ws[i][v >> 2][v & 3] ^ 0x80808080u; // weight + 128
                        const f16x2 p = i8_pair(b, 0x04010400u) * sc[i], u = i8_pair(b, 0x04030402u) * sc[i];
                        f16x8& d = e[v >> 1];
                        const int o = (v & 1) * 4;
                        d[o] = p.x; d[o + 1] = p.y; d[o + 2] = u.x; d[o + 3] = u.y;
                    }
                } else {
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const u32 lo = mx_hi(ws[i][0][v], ws[i][0][v] << 4), hi = mx_hi(ws[i][0][v] >> 4, ws[i][0][v]);
                        const f16x2 p0 = pair_lo(lo) * sc[i], p1 = pair_hi(lo) * sc[i], p2 = pair_lo(hi) * sc[i], p3 = pair_hi(hi) * sc[i];
                        const int o = (v & 1) * 4;
                        f16x8& d = e[v >> 1];
                        f16x8& g = e[2 + (v >> 1)];
                        d[o] = p0.x; d[o + 1] = p0.y; d[o + 2] = p1.x; d[o + 3] = p1.y;
                        g[o] = p2.x; g[o + 1] = p2.y; g[o + 2] = p3.x; g[o + 3] = p3.y;
                    }
                }
                if (q < WN)
#pragma unroll
                    for (int j = 0; j < 4; ++j) m.w[off / 8 + j][r] = e[j];
            }
        }
        if (k0 + KS < K) read(k0 + KS);
        barrier();
        if (t0 < cnt)
#pragma unroll
        for (int st = 0; st < KS / 16; ++st) {
            Operand fa[P], fb[Q];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                if (SKIP && j >= full) continue;
                fa[j].lo = m.x[st * 2][xr(t0 + j * 16 + n, st * 2)];
                fa[j].hi = m.x[st * 2 + 1][xr(t0 + j * 16 + n, st * 2 + 1)];
            }
#pragma unroll
            for (int i = 0; i < Q; ++i) {
                fb[i].lo = m.w[st * 2][n0 + i * 16 + n];
                fb[i].hi = m.w[st * 2 + 1][n0 + i * 16 + n];
            }
#pragma unroll
            for (int j = 0; j < P; ++j)
                if (!SKIP || j < full)
#pragma unroll
                for (int i = 0; i < Q; ++i) acc.c[j][i] = mmul(fa[j], fb[i], acc.c[j][i]);
        }
        barrier();
    }
}
#endif
// Calls store(token in tile, weight row in tile, value) for every result of this lane.
template <int P, int Q, class Store> DEV void gemm_out(const Acc<P, Q>& acc, Store store) {
    const int n = tid() & 31;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token(acc.t0 + j * 16, n, q), acc.n0 + i * 16 + (n & 15), acc.c[j][i][q]);
}

// The groups that run side by side should share what they read: neighbours go along the tokens, or with `rows` along the weight rows
// (`rows_first` in hip.rs). The numbers are the same either way.
struct GemmArgs { const u8* w; const u8* s; const f16* x; f16* y; i32 T, K, N, rows; };
template <int FMT, bool ACT, int TW, int NW, int P, int Q, int KS, bool AHEAD = false> DEV void dense_gemm(const GemmArgs& a) {
    LDS Tile<TW * P * 16, NW * Q * 16, KS> m;
    const int t0 = (a.rows ? gidy() : gid()) * TW * P * 16, r0 = (a.rows ? gid() : gidy()) * NW * Q * 16;
    Acc<P, Q> c;
    const auto xrow = [&](int t) { return a.x + (i64)(t0 + t) * a.K; };
#if defined(__GFX11__) && !RDNA4 && !RDNA2
    if constexpr (AHEAD) gemm_ahead<FMT, TW, NW, P, Q, KS, true>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, xrow, c);
    else
#endif
    gemm<FMT, TW, NW, P, Q, KS>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, xrow, c);
    gemm_out(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.N + r0 + r] = (f16)(ACT ? act(v) : v);
    });
}

#ifdef RAW
// ---- ported from the pre-0.7.5 warp-specialized kernels
// and the old plain gemm (with FULL / XD, dropped in the 0.7.5 rewrite)
template <int FMT, int TW, int NW, int P, int Q, int KS, bool FEW = false, bool FULL = false, bool XD = false, class XRow, class RowAt = SameRow>
DEV void gemm_o(Tile<TW * P * 16, NW * Q * 16, KS>& m, const u8* w, const u8* s, int K, int row0, int rows, int cnt, XRow xrow, Acc<P, Q>& acc, int len = 0, RowAt at_row = {}) {
    constexpr int NT = TW * NW * 32, TT = TW * P * 16, NN = NW * Q * 16;
    constexpr bool XDF = XD && !RDNA4;   // X straight from global: the RDNA4 consumer form still reads the tile
    const int l = tid(), wave = l >> 5, n = l & 15, lead [[maybe_unused]] = mm_lead(l, n);
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    acc.t0 = t0; acc.n0 = n0;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < (len ? len : K); k0 += KS) {
        if constexpr (!XDF) {
            // The inputs of the whole tile. If a lane's pieces lie in one token row (the usual case), the row is
            // addressed once and the pieces follow each other with constant offsets: one address, no spills.
            constexpr int KQ = KS / 8, XIT = TT * KQ / NT;
            if constexpr (TT * KQ % NT == 0 && XIT <= KQ && KQ % XIT == 0) {
                const int q0 = l * XIT, t = q0 / KQ, off0 = (q0 % KQ) * 8;
                if (cnt >= TT) {
                    f16x8 vs[XIT];
                    if constexpr (FMT == BF16P) {
#pragma unroll
                        for (int i = 0; i < XIT; ++i) vs[i] = xrow(t, k0 + off0 + i * 8);
                    } else {
                        const f16* xr = xrow(t);
#pragma unroll
                        for (int i = 0; i < XIT; ++i) vs[i] = *(const f16x8*)(xr + k0 + off0 + i * 8);
                    }
#pragma unroll
                    for (int i = 0; i < XIT; ++i) m.x[off0 / 8 + i][t] = vs[i];
                } else {
                    f16x8 vs[XIT];
#pragma unroll
                    for (int i = 0; i < XIT; ++i) vs[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                    if (t < cnt) {
                        if constexpr (FMT == BF16P) {
#pragma unroll
                            for (int i = 0; i < XIT; ++i) vs[i] = xrow(t, k0 + off0 + i * 8);
                        } else {
                            const f16* xr = xrow(t);
#pragma unroll
                            for (int i = 0; i < XIT; ++i) vs[i] = *(const f16x8*)(xr + k0 + off0 + i * 8);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < XIT; ++i) m.x[off0 / 8 + i][t] = vs[i];
                }
            } else {
#pragma unroll
                for (int q = l; q < TT * KQ; q += NT) {
                    const int t = q / KQ, off = (q % KQ) * 8;
                    f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (t < cnt) {
                        if constexpr (FMT == BF16P) v = xrow(t, k0 + off);
                        else v = *(const f16x8*)(xrow(t) + k0 + off);
                    }
                    m.x[off / 8][t] = v;
                }
            }
        }
        if constexpr (FMT == Q8 || FMT == Q8T) {
#pragma unroll
            for (int q = l; q < NN * (KS / 16); q += NT) {
                const int r = q / (KS / 16), off = (q % (KS / 16)) * 16, row = row0 + r;
                f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
                if (row < rows) {
                    // Q8T: all that one step needs lies in one piece. Fetched from many rows instead, it took twice as long.
                    const i64 at = FMT == Q8T ? (i64)row0 * K + (i64)k0 * NN + r * KS + off : (i64)row * K + k0 + off;
                    const u32x4 v = *(const u32x4*)(w + at);
                    const f16 sc = ((const f16*)s)[at >> 5];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 b = v[i] ^ 0x80808080u;  // weight + 128
                        const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                        f16x8& d = i < 2 ? lo : hi;
                        const int o = (i & 1) * 4;
                        d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
                    }
                }
                m.w[off / 8][r] = lo;
                m.w[off / 8 + 1][r] = hi;
            }
        } else if constexpr (FMT == K4T || FMT == K5T || FMT == K6T || FMT == I3T || FMT == I4T || FMT == K8T || FMT == K40T || FMT == K51T) { // whole tiles, laid out as for Q8T; s: the upper bits, if they lie apart
            constexpr int BITS = FMT == K4T ? 4 : FMT == K5T ? 5 : FMT == K6T ? 6 : FMT == I3T ? 3 : FMT == K8T ? 8 : FMT == K40T ? 40 : FMT == K51T ? 51 : 14;
            KParts p = kq_parts(w, (i64)rows * K);
            if (s) p.ext = (const u32*)s;
            if constexpr (BITS == 51) p = q51_parts(w, (i64)rows * K);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
                const u32x4 v = ((const u32x4*)p.low)[b];
                KScale k;
                if constexpr (BITS == 51) k = kq_scale<BITS>(p.sc[b], (f16x2){((const f16*)p.sup)[b], 0});
                else k = kq_scale<BITS>(p.sc[b], ((const f16x2*)p.sup)[(i64)(row0 + r) * (K / 256) + ((k0 + off) >> 8)]);
                u32 e0 = 0, e1 = 0;
                if constexpr (BITS == 5 || BITS == 51) e0 = p.ext[b];
                if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b]; e0 = e.x; e1 = e.y; }
                u32x4 up = {0, 0, 0, 0};
                if constexpr (BITS == 8) up = ((const u32x4*)p.ext)[b];
                // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight, rounded to f16 once
                const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        u32 c = kq_codes<BITS>(v[i], BITS == 8 ? up[i] : e0, e1, i, h);
                        if constexpr (BITS == 8) c ^= 0x80808080u;     // weight + 128
                        const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                        const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                        f16x8& d = e[h * 2 + (i >> 1)];
                        const int at = (i & 1) * 4;
                        d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                    }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
        } else if constexpr (FMT == KR4 || FMT == KR5 || FMT == K6 || FMT == XR4) { // rows one after the other, in a K format or IQ4_XS
            constexpr int BITS = FMT == KR5 ? 5 : FMT == K6 ? 6 : FMT == XR4 ? 14 : 4;
            const KParts p = kq_parts(w, (i64)rows * K);
            if constexpr (NN * (KS / 16) == NT) {          // 16 of the 32 weights a lane: the words 2P, 2P + 1, both halves of the block
#pragma unroll
                for (int q = l; q < NN * (KS / 16); q += NT) {
                    const int r = q / (KS / 16), t = q % (KS / 16), bcol = t >> 1, hf = t & 1;
                    const int rowr = row0 + at_row(r), row = FULL || rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                    f16x8 e[2];
                    {
                        const i64 b = ((i64)row * K + k0 + bcol * 32) >> 5;
                        const u32x2 v = ((const u32x2*)p.low)[b * 2 + hf];
                        const f16x2 sup = ((const f16x2*)p.sup)[b >> 3];
                        const KScale k = kq_scale<BITS>(p.sc[b], sup);
                        u32 e0 = 0, e1 = 0;
                        if constexpr (BITS == 5) e0 = p.ext[b];
                        if constexpr (BITS == 6) { const u32x2 x = ((const u32x2*)p.ext)[b]; e0 = x.x; e1 = x.y; }
                        const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int wd = 0; wd < 2; ++wd) {
                                const u32 vv = wd ? v.y : v.x;
                                const u32 c = kq_codes<BITS>(vv, e0, e1, 2 * hf + wd, h);
                                const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                                const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                                f16x8& d = e[h];
                                const int at = wd * 4;
                                d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                            }
                    }
                    m.w[bcol * 4 + hf][r] = e[0];
                    m.w[bcol * 4 + 2 + hf][r] = e[1];
                }
            } else {
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const int rowr = row0 + at_row(r), row = FULL || rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                f16x8 e[4];
                const auto fill = [&] {
                    const i64 b = ((i64)row * K + k0 + off) >> 5;
                    const u32x4 v = ((const u32x4*)p.low)[b];
                    const f16x2 sup = ((const f16x2*)p.sup)[b >> 3];
                    const KScale k = kq_scale<BITS>(p.sc[b], sup);
                    u32 e0 = 0, e1 = 0;
                    if constexpr (BITS == 5) e0 = p.ext[b];
                    if constexpr (BITS == 6) { const u32x2 x = ((const u32x2*)p.ext)[b]; e0 = x.x; e1 = x.y; }
                    // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight, rounded to f16 once
                    const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const u32 c = kq_codes<BITS>(v[i], e0, e1, i, h);
                            const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                            const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                            f16x8& d = e[h * 2 + (i >> 1)];
                            const int at = (i & 1) * 4;
                            d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                        }
                };
                fill();
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
            }
#ifdef IQ
        } else if constexpr (FMT == IQ8T || FMT == IQ4T || FMT == IQ4XT) { // whole tiles, laid out as for Q8T: see iq_bytes
            constexpr int FORM = FMT == IQ8T ? 0 : FMT == IQ4T ? 1 : 2;
            const IqParts p = iq_parts(w, (i64)rows * K);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
                const u32 meta = p.meta[b];
                const IqBlock g = iq_bytes<FORM>(p.idx[b], p.sgn[b], meta);
                const f32 unit = p.unit[(i64)(row0 + r) * (K / 256) + ((k0 + off) >> 8)];
                const f32 a0 = unit * iq_scale(meta, 0), a1 = unit * iq_scale(meta, 1);
                f16x8 e[4];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                    const u32 c = g.w[j] ^ 0x80808080u;
                    const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                    const f32 a = j < 4 ? a0 : a1, o = -1152.0f * a;
                    f16x8& d = e[j >> 1];
                    const int at = (j & 1) * 4;
                    d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#endif
#ifdef RAW
        } else if constexpr (FMT == RAW0 || FMT == RAW1 || FMT == RAW2 || FMT >= RAW3) { // as in the file, row after row: see raw.h
            constexpr int FORM = FMT >= RAW3 ? FMT - RAW3 + 3 : FMT - RAW0;
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, c = (k0 + off) >> 5;
                const int rowr = row0 + at_row(r), row = FULL || rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                f16x8 e[4];
                const auto fill = [&] {
                    const Raw g = raw_block<FORM, true>(w + ((i64)row * (K / 256) + (c >> 3)) * raw_bytes(FORM), c & 7);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                        const u32 b = FORM < 7 ? g.g.w[j] : g.g.w[j] ^ 0x80808080u;
                        const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04030402u));
#ifdef MORE
                        const f32 a = g.s[j >> 2], o = -1152.0f * a - g.o[j >> 2];
#else
                        const f32 a = g.s[j >> 2], o = -1152.0f * a;
#endif
                        f16x8& d = e[j >> 1];
                        const int at = (j & 1) * 4;
                        d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                    }
                };
                fill();
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#endif
#ifdef ANY
        } else if constexpr (FMT == ANYT) {                // `at_row`: an AnyRows of any.h. A wave's rows are all of one matrix
            if constexpr (NN * (KS / 16) == NT) {           // half a 32-weight block a lane, all lanes busy
                any_pick<RowAt::wide>(__builtin_amdgcn_readfirstlane(at_row.f(l / (KS / 16))), [&](auto F) {
#pragma unroll
                    for (int q = l; q < NN * (KS / 16); q += NT) {
                        const int r = q / (KS / 16), t = q % (KS / 16), bcol = t >> 1, hf = t & 1;
                        f16x8 e[2];
                        at_row.template fill_half<decltype(F)::f, FULL>(r, k0 + bcol * 32, hf, e);
                        m.w[bcol * 4 + hf][r] = e[0];
                        m.w[bcol * 4 + 2 + hf][r] = e[1];
                    }
                });
            } else {
            any_pick<RowAt::wide>(__builtin_amdgcn_readfirstlane(at_row.f(l / (KS / 32))), [&](auto F) {
#pragma unroll
                for (int q = l; q < NN * (KS / 32); q += NT) {
                    const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                    f16x8 e[4];
                    at_row.template fill<decltype(F)::f, FULL>(r, k0 + off, e);
#pragma unroll
                    for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
                }
            });
            }
        } else if constexpr (FMT == ANYC) {                // `at_row`: an XCols of anyx.h, for matrices that lie column by column
            at_row.template fill<NT, NN, KS>(m, w, k0, row0);
        } else if constexpr (FMT == ANYP) {                // `at_row`: an AnyTile of anyn.h, whose rows may be of several matrices
#pragma unroll 1
            for (int i = at_row.a; i <= at_row.b; ++i) {
                const auto part = i == at_row.a ? at_row.one : at_row.all->p[i];
                const AnyRows<false, false> of{{part.w, part.f}, {part.w, part.f}, part.rows, K, row0 - part.from};
                any_pick<true>(part.f, [&](auto F) {
#pragma unroll
                    for (int q = l; q < NN * (KS / 32); q += NT) {
                        const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + r;
                        if (row < part.from || row >= part.from + part.rows) continue;
                        f16x8 e[4];
                        if constexpr (decltype(F)::f == A_Q80) { // as for Q8
                            const i64 at = (i64)(row - part.from) * K + k0 + off;
                            const u32x4* v = (const u32x4*)(part.w + at);
                            const f16 sc = ((const f16*)(part.w + (i64)part.rows * K))[at >> 5];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const u32 b = v[i >> 2][i & 3] ^ 0x80808080u;
                                const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                                f16x8& d = e[i >> 1];
                                const int o = (i & 1) * 4;
                                d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
                            }
                        } else
                        of.template fill<decltype(F)::f>(r, k0 + off, e);
#pragma unroll
                        for (int j = 0; j < 4; ++j) m.w[off / 8 + j][r] = e[j];
                    }
                });
            }
#endif
#ifdef MIXED
        } else if constexpr (FMT >= MIXED) {               // any of formats.h, row after row; w: the whole matrix of `rows` rows
            constexpr int F = FMT - MIXED;
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + at_row(r);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows) {
                    const i64 b = ((i64)row * K + k0 + off) >> 5;
                    MixRaw x;
                    mix_load<F, false>(x, w, (i64)rows * K, b, b >> 3, 0, 0);
                    const MixScale c = mix_scale<F>(x);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {          // one multiply-add gives the weight, rounded to f16 once
                        f16x2 v[4];
                        mix_eight<F, false>(x, c.signs, j >> 1, j & 1, v, FarBook<F>());
                        const f32 a = c.a[j >> 1], o = -c.c[j >> 1];
#pragma unroll
                        for (int i = 0; i < 4; ++i) { e[j][i * 2] = (f16)((f32)v[i].x * a + o); e[j][i * 2 + 1] = (f16)((f32)v[i].y * a + o); }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#endif
        } else if constexpr (FMT == BFW) {                 // bf16 weights, times 16: f16 then holds all but the tiniest exactly
#pragma unroll
            for (int q = l; q < NN * (KS / 8); q += NT) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8;
                const int rowr = row0 + at_row(r), row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                f16x8 v;
                {
                    const u32x4 b = *(const u32x4*)((const u16*)w + (i64)row * K + k0 + off);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { const u32 x = b[i]; v[i * 2] = (f16)(as_f32(x << 16) * 16.0f); v[i * 2 + 1] = (f16)(as_f32(x & 0xFFFF0000u) * 16.0f); }
                }
                m.w[off / 8][r] = v;
            }
        } else if constexpr (FMT == MX4) {
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + r;
                const i64 b = ((i64)row * K + k0 + off) >> 5;
                const u32x4 v = ((const u32x4*)w)[b];
                const f16 sc = (f16)(0.5f * e8m0(s[b]));
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 lo = mx_hi(v[i], v[i] << 4), hi = mx_hi(v[i] >> 4, v[i]);
                    const f16x2 p0 = pair_lo(lo) * sc, p1 = pair_hi(lo) * sc, p2 = pair_lo(hi) * sc, p3 = pair_hi(hi) * sc;
                    const int o = (i & 1) * 4;
                    f16x8& d = e[i >> 1];
                    f16x8& g = e[2 + (i >> 1)];
                    d[o] = p0.x; d[o + 1] = p0.y; d[o + 2] = p1.x; d[o + 3] = p1.y;
                    g[o] = p2.x; g[o + 1] = p2.y; g[o + 2] = p3.x; g[o + 3] = p3.y;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
        } else if constexpr (FMT == NV4T) {                // whole tiles, laid out as for Q8T; weights times scales are exact in f16
            const u16* scp = (const u16*)(w + (i64)rows * K / 2);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
                const u32x4 v = ((const u32x4*)w)[b];
                const u32 s2 = scp[b];
                const f16 s0 = (f16)ue4m3(s2 & 255), s1 = (f16)ue4m3(s2 >> 8);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 lo = mx_hi(v[i], v[i] << 4), hi = mx_hi(v[i] >> 4, v[i]);
                    const f16x2 p0 = pair_lo(lo) * s0, p1 = pair_hi(lo) * s0, p2 = pair_lo(hi) * s1, p3 = pair_hi(hi) * s1;
                    const int o = (i & 1) * 4;
                    f16x8& d = e[i >> 1];
                    f16x8& g = e[2 + (i >> 1)];
                    d[o] = p0.x; d[o + 1] = p0.y; d[o + 2] = p1.x; d[o + 3] = p1.y;
                    g[o] = p2.x; g[o + 1] = p2.y; g[o + 2] = p3.x; g[o + 3] = p3.y;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
        } else if constexpr (FMT == MX4C) {                // a lane turns 8 columns x 16 rows; whole tiles of 128 rows only
#pragma unroll
            for (int q = l; q < NN / 16 * (KS / 8); q += NT) {
                const int cg = q % (KS / 8), bg = q / (KS / 8), piece = row0 / 128 + (bg >> 3), at = (bg & 7) * 8, c0 = k0 + cg * 8;
                const u32x4 sv = *(const u32x4*)(s + (i64)piece * (K / 32 * 128) + (c0 >> 5) * 128 + at * 2);
                u32x2 v[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) v[c] = *(const u32x2*)(w + (i64)piece * (K * 64) + (c0 + c) * 64 + at);
                f16x8 e[16];
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const u32 lo = mx_hi(v[c][h], v[c][h] << 4), hi = mx_hi(v[c][h] >> 4, v[c][h]);
                        const f16x2 p0 = pair_lo(lo), p1 = pair_hi(lo), p2 = pair_lo(hi), p3 = pair_hi(hi);
                        e[h * 4][c] = p0.x; e[h * 4 + 1][c] = p0.y; e[h * 4 + 2][c] = p1.x; e[h * 4 + 3][c] = p1.y;
                        e[8 + h * 4][c] = p2.x; e[9 + h * 4][c] = p2.y; e[10 + h * 4][c] = p3.x; e[11 + h * 4][c] = p3.y;
                    }
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const f16 sc = (f16)(0.5f * e8m0((u8)(sv[(i & 7) >> 1] >> ((i & 1) * 8 + (i >> 3) * 16))));
                    m.w[cg][(bg >> 3) * 128 + at + (i & 7) + (i >> 3) * 64] = e[i] * sc;
                }
            }
        } else {
#pragma unroll
            for (int q = l; q < NN * (KS / 8); q += NT) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8;
                const int rowr = row0 + r, row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                const f16x8 v = *(const f16x8*)((const f16*)w + (i64)row * K + k0 + off);
                m.w[off / 8][r] = v;
            }
        }
        barrier();
        if constexpr (FEW) {
            static_assert(FMT != BF16P);
            const int live = __builtin_amdgcn_readfirstlane(cnt - t0);
            if (live > 0)
#pragma unroll
            for (int st = 0; st < KS / 16; ++st) {
                Operand fb[Q];
#if RDNA4
                const int half = (l >> 4) & 1;             // a lane needs only its 8 of the 16 columns
#endif
#pragma unroll
                for (int i = 0; i < Q; ++i) {
#if RDNA4
                    fb[i] = m.w[st * 2 + half][n0 + i * 16 + n];
#else
                    fb[i].lo = m.w[st * 2][n0 + i * 16 + n];
                    fb[i].hi = m.w[st * 2 + 1][n0 + i * 16 + n];
#endif
                }
#pragma unroll
                for (int j = 0; j < P; ++j)
                    if (live > j * 16) {
                        Operand fa;
#if RDNA4
                        fa = m.x[st * 2 + half][t0 + j * 16 + n];
#else
                        if constexpr (XDF && FMT != BF16P) {
                            const int tr = t0 + j * 16 + lead;
                            const f16* xr = xrow(tr < cnt ? tr : cnt - 1);
                            fa.lo = *(const f16x8*)(xr + k0 + st * 16);
                            fa.hi = *(const f16x8*)(xr + k0 + st * 16 + 8);
                        } else {
                            const int at = t0 + j * 16 + lead;
                            fa.lo = m.x[st * 2][at];
                            fa.hi = m.x[st * 2 + 1][at];
                        }
#endif
#if RDNA2
                        mmuls_led<Q>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[Q])fb, acc.c[j]);
#else
#pragma unroll
                        for (int i = 0; i < Q; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
#endif
                    }
            }
        } else
        if (t0 < cnt)
#pragma unroll
        for (int st = 0; st < KS / 16; ++st) {
            // The weights stay in registers for all P token blocks; the tokens are fetched one block at a time,
            // so that not P + Q operands are live at once (fewer registers, no spills).
            Operand fb[Q];
#if RDNA4
            const int half = (l >> 4) & 1;                 // a lane needs only its 8 of the 16 columns
#pragma unroll
            for (int i = 0; i < Q; ++i) fb[i] = m.w[st * 2 + half][n0 + i * 16 + n];
#else
#pragma unroll
            for (int i = 0; i < Q; ++i) {
                fb[i].lo = m.w[st * 2][n0 + i * 16 + n];
                fb[i].hi = m.w[st * 2 + 1][n0 + i * 16 + n];
            }
#endif
#pragma unroll
            for (int j = 0; j < P; ++j) {
                Operand fa;
#if RDNA4
                fa = m.x[st * 2 + half][t0 + j * 16 + n];
#else
                if constexpr (XDF && FMT != BF16P) {
                    const int tr = t0 + j * 16 + lead;
                    const f16* xr = xrow(tr < cnt ? tr : cnt - 1);   // dead rows: the garbage lands only in unstored C rows
                    fa.lo = *(const f16x8*)(xr + k0 + st * 16);
                    fa.hi = *(const f16x8*)(xr + k0 + st * 16 + 8);
                } else {
                    const int at = t0 + j * 16 + (FMT == BF16P ? n : lead);
                    fa.lo = m.x[st * 2][at];
                    fa.hi = m.x[st * 2 + 1][at];
                }
#endif
#if RDNA2
                if constexpr (FMT == BF16P) mmuls<true, Q>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[Q])fb, acc.c[j]);
                else mmuls_led<Q>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[Q])fb, acc.c[j]);
#else
#pragma unroll
                for (int i = 0; i < Q; ++i) {
                    if constexpr (FMT == BF16P) acc.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb[i]), acc.c[j][i]);
                    else acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
                }
#endif
            }
        }
        barrier();
    }
}
// ---- ported from the pre-0.7.5 warp-specialized kernels (leisenx111 lineage, 88b9dc0) for A/B ----
// The experts' matrix multiply with waves of two roles: four waves unpack the next 64 columns (the tokens and the weights)
// into one buffer of the tile while four waves multiply the other buffer, so that no wave waits on the other's memory.
// TW=2, NW=2, P=Q=4, KS=64: a group does 128 tokens x 128 rows; the groups of `gemm` stay the same. Full rows.
template <int FMT, class XRow, class RowAt = SameRow>
DEV void gemm_expert_o(Tile<128, 128, 64> (&m)[2], const u8* w, const u8* s, int K, int row0, i64 rows, int cnt, XRow xrow, Acc<4, 4>& acc, RowAt at_row = {}) {
    constexpr int TW = 2, NW = 2, P = 4, Q = 4, KS = 64, NT = 128, TT = 128, NN = 128;
    constexpr int FORM = FMT >= RAW3 ? FMT - RAW3 + 3 : FMT - RAW0;
    const int l = tid(), prod = __builtin_amdgcn_readfirstlane(l >> 7);   // the whole wave has one role
    const int pl = l & 127, wave = pl >> 5, n = pl & 15, lead [[maybe_unused]] = mm_lead(pl, n);
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    acc.t0 = t0; acc.n0 = n0;
    if (prod == 0) {
#pragma unroll
        for (int j = 0; j < P; ++j)
#pragma unroll
            for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    }
    auto fill = [&](Tile<128, 128, 64>& tile, int k0) {
        // the tokens of the tile, one row a lane, 64 columns each
        {
            const int t = pl;
            f16x8 vs[8];
            if (cnt >= TT) {
                const f16* xr = xrow(t);
#pragma unroll
                for (int i = 0; i < 8; ++i) vs[i] = *(const f16x8*)(xr + k0 + i * 8);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) vs[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (t < cnt) {
                    const f16* xr = xrow(t);
#pragma unroll
                    for (int i = 0; i < 8; ++i) vs[i] = *(const f16x8*)(xr + k0 + i * 8);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) tile.x[i][t] = vs[i];
        }
        // the weights: two blocks of 32 a lane, as gemm's RAW branch
#pragma unroll
        for (int q = pl; q < NN * (KS / 32); q += NT) {
            const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, c = (k0 + off) >> 5;
            const int rowr = row0 + at_row(r), row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
            f16x8 e[4];
            const Raw g = raw_block<FORM, true>(w + ((i64)row * (K / 256) + (c >> 3)) * raw_bytes(FORM), c & 7);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                const u32 b = FORM < 7 ? g.g.w[j] : g.g.w[j] ^ 0x80808080u;
                const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04030402u));
#ifdef MORE
                const f32 a = g.s[j >> 2], o = -1152.0f * a - g.o[j >> 2];
#else
                const f32 a = g.s[j >> 2], o = -1152.0f * a;
#endif
                f16x8& d = e[j >> 1];
                const int at = (j & 1) * 4;
                d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) tile.w[off / 8 + i][r] = e[i];
        }
    };
    if (prod) fill(m[0], 0);
    barrier();
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KS) {
        Tile<128, 128, 64>& tile = m[(k0 / KS) & 1];
        if (prod == 0) {
            if (t0 < cnt)
#pragma unroll
            for (int st = 0; st < KS / 16; ++st) {
                Operand fb[Q];
#if RDNA4
                const int half = (pl >> 4) & 1;            // a lane needs only its 8 of the 16 columns
#pragma unroll
                for (int i = 0; i < Q; ++i) fb[i] = tile.w[st * 2 + half][n0 + i * 16 + n];
#else
#pragma unroll
                for (int i = 0; i < Q; ++i) {
                    fb[i].lo = tile.w[st * 2][n0 + i * 16 + n];
                    fb[i].hi = tile.w[st * 2 + 1][n0 + i * 16 + n];
                }
#endif
#pragma unroll
                for (int j = 0; j < P; ++j) {
                    if (t0 + j * 16 >= cnt) continue;   // the group's tail: those tokens are not there, the WMMA would multiply zeros
                    Operand fa;
#if RDNA4
                    fa = tile.x[st * 2 + half][t0 + j * 16 + n];
#else
                    const int at = t0 + j * 16 + lead;
                    fa.lo = tile.x[st * 2][at];
                    fa.hi = tile.x[st * 2 + 1][at];
#endif
#if RDNA2
                    mmuls_led<Q>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[Q])fb, acc.c[j]);
#else
#pragma unroll
                    for (int i = 0; i < Q; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
#endif
                }
            }
        } else if (k0 + KS < K) {
            fill(m[(k0 / KS + 1) & 1], k0 + KS);
        }
        barrier();
    }
}
// The same roles as `gemm_expert`, for the formats of `pmul` and `pouta`: Q8, a K format or IQ4_XS, bf16, or any of the
// common ones (`at_row` an AnyRows). TW=2, NW=2, P=Q=4, KS=64: a group does 128 tokens x 128 rows.
template <int FMT, class XRow, class RowAt = SameRow>
DEV void gemm_spec_o(Tile<128, 128, 64> (&m)[2], const u8* w, const u8* s, int K, int row0, i64 rows, int cnt, XRow xrow, Acc<4, 4>& acc, RowAt at_row = {}) {
    constexpr int TW = 2, NW = 2, P = 4, Q = 4, KS = 64, NT = 128, TT = 128, NN = 128;
    const int l = tid(), prod = __builtin_amdgcn_readfirstlane(l >> 7);   // the whole wave has one role
    const int pl = l & 127, wave = pl >> 5, n = pl & 15, lead [[maybe_unused]] = mm_lead(pl, n);
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    acc.t0 = t0; acc.n0 = n0;
    if (prod == 0) {
#pragma unroll
        for (int j = 0; j < P; ++j)
#pragma unroll
            for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    }
    auto fill = [&](Tile<128, 128, 64>& tile, int k0) {
        {
            const int t = pl;
            f16x8 vs[8];
            if (cnt >= TT) {
                const f16* xr = xrow(t);
#pragma unroll
                for (int i = 0; i < 8; ++i) vs[i] = *(const f16x8*)(xr + k0 + i * 8);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) vs[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (t < cnt) {
                    const f16* xr = xrow(t);
#pragma unroll
                    for (int i = 0; i < 8; ++i) vs[i] = *(const f16x8*)(xr + k0 + i * 8);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) tile.x[i][t] = vs[i];
        }
        if constexpr (FMT == Q8) {
#pragma unroll
            for (int q = pl; q < NN * (KS / 16); q += NT) {
                const int r = q / (KS / 16), off = (q % (KS / 16)) * 16, rowr = row0 + r, row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                f16x8 lo, hi;
                {
                    const i64 at = (i64)row * K + k0 + off;
                    const u32x4 v = *(const u32x4*)(w + at);
                    const f16 sc = ((const f16*)s)[at >> 5];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 b = v[i] ^ 0x80808080u;  // weight + 128
                        const f16x2 p = i8_pair(b, 0x04010400u) * sc, q2 = i8_pair(b, 0x04030402u) * sc;
                        f16x8& d = i < 2 ? lo : hi;
                        const int o = (i & 1) * 4;
                        d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q2.x; d[o + 3] = q2.y;
                    }
                }
                tile.w[off / 8][r] = lo;
                tile.w[off / 8 + 1][r] = hi;
            }
        } else if constexpr (FMT == KR4 || FMT == KR5 || FMT == K6 || FMT == XR4) {
            constexpr int BITS = FMT == KR5 ? 5 : FMT == K6 ? 6 : FMT == XR4 ? 14 : 4;
            const KParts p = kq_parts(w, (i64)rows * K);
#pragma unroll 1              // one block a step: the two unrolled ones push the pointers into scratch
            for (int q = pl; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const int rowr = row0 + at_row(r), row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                f16x8 e[4];
                {
                    const i64 b = ((i64)row * K + k0 + off) >> 5;
                    const u32x4 v = ((const u32x4*)p.low)[b];
                    const f16x2 sup = ((const f16x2*)p.sup)[b >> 3];
                    const KScale k = kq_scale<BITS>(p.sc[b], sup);
                    u32 e0 = 0, e1 = 0;
                    if constexpr (BITS == 5) e0 = p.ext[b];
                    if constexpr (BITS == 6) { const u32x2 x2 = ((const u32x2*)p.ext)[b]; e0 = x2.x; e1 = x2.y; }
                    const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const u32 c2 = kq_codes<BITS>(v[i], e0, e1, i, h);
                            const f16x2 x2 = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c2, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c2, 0x04030402u));
                            const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                            f16x8& d = e[h * 2 + (i >> 1)];
                            const int at = (i & 1) * 4;
                            d[at] = (f16)((f32)x2.x * a + o); d[at + 1] = (f16)((f32)x2.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                        }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) tile.w[off / 8 + i][r] = e[i];
            }
        } else if constexpr (FMT == BFW) {
#pragma unroll
            for (int q = pl; q < NN * (KS / 8); q += NT) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8;
                const int rowr = row0 + at_row(r), row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                f16x8 v;
                {
                    const u32x4 b = *(const u32x4*)((const u16*)w + (i64)row * K + k0 + off);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { const u32 x2 = b[i]; v[i * 2] = (f16)(as_f32(x2 << 16) * 16.0f); v[i * 2 + 1] = (f16)(as_f32(x2 & 0xFFFF0000u) * 16.0f); }
                }
                tile.w[off / 8][r] = v;
            }
#ifdef ANY
        } else if constexpr (FMT == ANYT) {
            any_pick<RowAt::wide>(__builtin_amdgcn_readfirstlane(at_row.f(pl / (KS / 32))), [&](auto F) {
#pragma unroll
                for (int q = pl; q < NN * (KS / 32); q += NT) {
                    const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                    f16x8 e[4];
                    at_row.template fill<decltype(F)::f>(r, k0 + off, e);
#pragma unroll
                    for (int i = 0; i < 4; ++i) tile.w[off / 8 + i][r] = e[i];
                }
            });
#endif
        } else {
#pragma unroll
            for (int q = pl; q < NN * (KS / 8); q += NT) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8;
                const int rowr = row0 + r, row = rowr < rows ? rowr : rows > 0 ? rows - 1 : 0;
                tile.w[off / 8][r] = *(const f16x8*)((const f16*)w + (i64)row * K + k0 + off);
            }
        }
    };
    if (prod) fill(m[0], 0);
    barrier();
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KS) {
        Tile<128, 128, 64>& tile = m[(k0 / KS) & 1];
        if (prod == 0) {
            if (t0 < cnt)
#pragma unroll
            for (int st = 0; st < KS / 16; ++st) {
                Operand fb[Q];
#if RDNA4
                const int half = (pl >> 4) & 1;
#pragma unroll
                for (int i = 0; i < Q; ++i) fb[i] = tile.w[st * 2 + half][n0 + i * 16 + n];
#else
#pragma unroll
                for (int i = 0; i < Q; ++i) {
                    fb[i].lo = tile.w[st * 2][n0 + i * 16 + n];
                    fb[i].hi = tile.w[st * 2 + 1][n0 + i * 16 + n];
                }
#endif
#pragma unroll
                for (int j = 0; j < P; ++j) {
                    Operand fa;
#if RDNA4
                    fa = tile.x[st * 2 + half][t0 + j * 16 + n];
#else
                    const int at = t0 + j * 16 + lead;
                    fa.lo = tile.x[st * 2][at];
                    fa.hi = tile.x[st * 2 + 1][at];
#endif
#if RDNA2
                    mmuls_led<Q>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[Q])fb, acc.c[j]);
#else
#pragma unroll
                    for (int i = 0; i < Q; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
#endif
                }
            }
        } else if (k0 + KS < K) {
            fill(m[(k0 / KS + 1) & 1], k0 + KS);
        }
        barrier();
    }
}
#endif
