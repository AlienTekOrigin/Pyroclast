// NemoChonk's files with experts in i-quants (GSQ-RCO: every layer and every matrix has a format of its own, 1.75 to 4.5 bits per weight).
// How a block of 32 weights lies is in formats.h, for Muse Glimmer too; here the rows of a matrix follow each other. src/nemochonk/iq.rs has
// the same for the processor. Nothing is rounded.
//
// An expert is its first matrix, then its second. Their formats are the lower 12 bits of the arena's address, first | second << 6, as for the
// files of anyx.h: i-quants are their number in GGUF files + 32, 39 is MXFP4, which the draft head's experts have. A slot's number counts pages
// of 4096 bytes. In the kernels built with MORE an expert's matrices may also be in Q2_K to Q6_K, Q8_0 and IQ4_XS, by their numbers + 32 too, and
// those of prompts in MXFP4: for the many files that have a few layers so, beside others in i-quants.
//
// Large matrices may have parts of several formats. `w` and `s` of a launch: without bit 62 of s, weights and scales in Q8_0. With bits 62 and
// 63, w is the only part's address, and s has its rows (from bit 8 on) and format. With bit 62 alone, the rest of s is the address of a list.
#pragma once
#include "formats.h"
#define MIXED 100                                          // `gemm` with a format of formats.h: this and its number
#include "col4.h"
#include "gemm.h"

// Rows for each lane's place in a group, for a large matrix read by whole rows. These formats are so small that with 4 rows a group of RDNA 2
// fetched more bytes of the inputs than of the weights. `few_rows` in src/nemochonk/graph.rs, and `second_size` for X2_ROWS.
#define FEW_RW (RDNA2 ? 16 : 4)

struct MatPart { const u8* w; i32 from, rows, f, pad; };    // Part and Parts in src/nemochonk/model.rs
struct MatParts { MatPart p[6]; i32 n, pad; };
DEV bool iq_mixed(const u8* s) { return (u64)s >> 62 != 0; }
DEV MatPart iq_part(const u8* w, const u8* s, int row) {    // whose rows `row` is one of
    if ((i64)s < 0) return {w, 0, (i32)((u64)s >> 8 & 0xFFFFFF), (i32)((u64)s & 255), 0};
    const MatParts& a = *(const MatParts*)((u64)s & ~(3ull << 62));
    int i = 0;
#pragma unroll 1
    while (i + 1 < a.n && row >= a.p[i + 1].from) ++i;
    // The same in the whole group, which the compiler cannot know of numbers from a list. Kept for each lane instead, they took p_gemm 59 more
    // registers, and with fewer waves side by side it was up to 12% slower, with Q8_0 too.
    const MatPart p = a.p[i];
    const u64 at = (u64)p.w;
    return {(const u8*)((u64)(u32)same((int)(at >> 32)) << 32 | (u32)same((int)at)), same(p.from), same(p.rows), same(p.f), 0};
}
template <class Do> DEV void iq_pick(int fmt, Do f) {
    switch (fmt) {
        case F_Q8: f(Mix<F_Q8>()); break;
        case F_Q4K: f(Mix<F_Q4K>()); break;
        case F_IQ4XS: f(Mix<F_IQ4XS>()); break;
        case F_IQ3S: f(Mix<F_IQ3S>()); break;
        case F_IQ3XXS: f(Mix<F_IQ3XXS>()); break;
        case F_IQ2S: f(Mix<F_IQ2S>()); break;
        case F_IQ2XS: f(Mix<F_IQ2XS>()); break;
        case F_IQ2XXS: f(Mix<F_IQ2XXS>()); break;
        default: f(Mix<F_IQ1>());
    }
}

// ================================================================ rows of blocks, and codebooks in the group's own memory
// Both are what RDNA 2 needs to read these formats at the speed of its memory: the constants turn them off for the others.
constexpr bool ROW_AHEAD = RDNA2;
constexpr int X_BOOK = RDNA2 ? 8192 : 0;                   // bytes of the codebooks for experts
// Loads come back in the order they were asked for, so a look into a codebook in the card's memory would wait for the row that is on its way,
// and the largest books do not fit into the first cache beside the inputs. So a group copies the book it needs to its own memory: BYTES of it
// for all formats and matrices of a kernel. Those of the formats with 2 bits lie there as bytes, 8 weights in 8.
template <int F> constexpr bool BOOK_2BIT = F == F_IQ2S || F == F_IQ2XS || F == F_IQ2XXS;
template <int F> constexpr int NEAR_SIZE = BOOK_2BIT<F> ? BOOK_SIZE<F> / 2 : BOOK_SIZE<F>;
template <int F, int BYTES> constexpr bool NEAR = NEAR_SIZE<F> > 0 && NEAR_SIZE<F> <= BYTES;
template <int BYTES> DEV auto& near_words() { LDS u32x4 words[BYTES / 16]; return words; }
template <int BYTES> struct NearBook { template <class T> __attribute__((device, always_inline)) T at(u32 i) const { return *(const T*)((const u8*)near_words<BYTES>() + i); } };
// The whole group calls it: it ends with a barrier.
template <int F, int BYTES, int THREADS> DEV void book_near() {
    if constexpr (NEAR<F, BYTES>) {
        auto& words = near_words<BYTES>();
#pragma unroll
        for (u32 i = tid(); i < NEAR_SIZE<F> / 16; i += THREADS) {
            if constexpr (BOOK_2BIT<F>) {                  // two of the book's rows: 8, 25 or 43 for each 2 bits
                const u32 two = mix_at<u32>((const u8*)GRID2 + BOOK_AT<F> / 8, i * 4);
                u32x4 v;
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = __builtin_amdgcn_perm(0u, 0x002B1908u, mix_two(two >> j * 8 & 255u));
                words[i] = v;
            } else words[i] = mix_at<u32x4>(all_books<F>() + BOOK_AT<F>, i * 16);
        }
        barrier();
    }
}
// `mix_eight` with the group's book, if BYTES hold it.
template <int F, int BYTES> DEV void iq_eight(const MixRaw& r, u32 signs, int h, int half, f16x2* w) {
    if constexpr (!NEAR<F, BYTES>) mix_eight<F, false>(r, signs, h, half, w, FarBook<F>());
    else if constexpr (!BOOK_2BIT<F>) mix_eight<F, false>(r, signs, h, half, w, NearBook<BYTES>());
    else {
        u32 at = r.a[0] >> half * 8 >> h * 16 & 255u;
        if constexpr (F == F_IQ2XS) at += (r.a[1] << half * 4 >> (28 - h * 8) & 1u) * 256u;
        if constexpr (F == F_IQ2S) at += (r.c >> half * 2 >> h * 4 & 3u) * 256u;
        const u32x2 e = NearBook<BYTES>().template at<u32x2>(at * 8);
        const u32 mine = signs << half * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {                      // a byte below 0x80 after 0x64 is the f16 number 1024 + it
            const f16x2 v = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, e[k >> 1], k & 1 ? 0x04030402u : 0x04010400u)) - (f16)1024;
            w[k] = __builtin_bit_cast(f16x2, __builtin_bit_cast(u32, v) | (mine << (h * 8 + k) & 0x80008000u));
        }
    }
}

// ================================================================ large matrices, writing
// As `gemvt`, with the same shapes and the same order of additions for every T.
// The shared expert's second matrix (NW = 4) shares its kernel with the experts', which have use for the room.
template <int NW> constexpr int FEW_BOOK = RDNA2 && NW == 3 ? 4096 : 0;
template <int F, int T, int LPR, int RW, int NW> DEV void mix_rows(const u8* w, i64 n, const f32* x, int first, f32 (&part)[NW][RW * (32 / LPR)][T], int l) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW, B = T <= 5 ? T : 4;   // 6 would not fit into the registers
    const int lane = l & 31, wave = l >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
        f32 xr[B][32], sum[B][2];                          // sum: of the inputs that each scale meets
#pragma unroll
        for (int t = 0; t < B; ++t) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32x4 v = ((const f32x4*)(x + (t0 + t < T ? t0 + t : T - 1) * K + blk * 32))[i];
                xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
            }
            if constexpr (MIX_LOW<F>) {
                sum[t][0] = sum[t][1] = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) sum[t][i >> 4] += xr[t][i];
            }
        }
        by_rows<ROW_AHEAD, RW, MixRaw>([&](int r, MixRaw& m) {
            const i64 at = (i64)(first + r * PER + lane / LPR) * (K / 32) + blk;
            mix_load<F, false, !RDNA2 && (T <= 5)>(m, w, n, at, at >> 3, 0, 0);
        }, [&] { if (t0 == 0) book_near<F, FEW_BOOK<NW>, NW * 32>(); }, [&](int r, const MixRaw& m) {
            const MixScale c = mix_scale<F>(m);
            f32 d[B][2];
#pragma unroll
            for (int t = 0; t < B; ++t) d[t][0] = d[t][1] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f16x2 v[4];
                iq_eight<F, FEW_BOOK<NW>>(m, c.signs, j >> 1, j & 1, v);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const f32 a = (f32)v[i].x, b = (f32)v[i].y;
#pragma unroll
                    for (int t = 0; t < B; ++t) { d[t][j >> 1] += a * xr[t][j * 8 + i * 2]; d[t][j >> 1] += b * xr[t][j * 8 + i * 2 + 1]; }
                }
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                f32 v = __builtin_fmaf(d[t][0], c.a[0], d[t][1] * c.a[1]);          // as `iq_gemv`: the order is not left to the compiler
                if constexpr (MIX_LOW<F>) v -= __builtin_fmaf(sum[t][0], c.c[0], sum[t][1] * c.c[1]);
                v = lane_sum<LPR>(v);
                if (sub == 0 && t0 + t < T) part[wave][r * PER + lane / LPR][t0 + t] = v;
            }
        });
    }
}
// `part` and `l` as in `gemvt_in`.
template <int T, int LPR, int RW, int NW, bool ACT, class Store>
DEV void gemvt_iq_in(f32 (&part)[NW][RW * (32 / LPR)][T], int l, const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    if (!iq_mixed(s)) { gemvt_in<Q8, T, LPR, RW, NW, ACT, true>(part, l, w, s, x, group, rows, store); return; }
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW;
    const int first = group * RW * PER;
    const MatPart m = iq_part(w, s, first);
    const bool some = first < m.from + m.rows;             // the rows after them only keep the layout
    if (some) iq_pick(m.f, [&](auto f) { mix_rows<decltype(f)::FMT, T, LPR, RW, NW>(m.w, (i64)m.rows * K, x, first - m.from, part, l); });
    barrier();                                             // of the whole group, which may have work of others
    if (!some) return;
#pragma unroll
    for (int j = l; j < RW * PER * T; j += NW * 32) {
        const int t = j % T, q = j / T, row = first + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (row < rows) store(t, row, ACT ? act(v) : v);
    }
}
template <int T, int LPR, int RW, int NW, bool ACT, class Store> DEV void gemvt_iq(const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    LDS f32 part[NW][RW * (32 / LPR)][T];
    gemvt_iq_in<T, LPR, RW, NW, ACT>(part, tid(), w, s, x, group, rows, store);
}
// ================================================================ large matrices, prompts
// 256 tokens x 128 rows per group: to unpack these formats takes long, so more tokens share it. One tile for Q8 and for them: a group gets
// memory for all that its kernel declares, and with two tiles only half as many groups ran side by side. Parts begin at multiples of 128 rows.
template <bool ACT> DEV void dense_iq(const GemmArgs& a) {
    constexpr int TW = 4, KS = 32, TT = TW * 64;
    LDS Tile<TT, 128, KS> m;
    const int t0 = (a.rows ? gidy() : gid()) * TT, r0 = (a.rows ? gid() : gidy()) * 128;
    auto x = [&](int t) { return a.x + (i64)(t0 + t) * a.K; };
    Acc<4, 4> c;
    if (iq_mixed(a.s)) {
        const MatPart p = iq_part(a.w, a.s, r0);
        iq_pick(p.f, [&](auto f) { gemm<MIXED + decltype(f)::FMT, TW, 2, 4, 4, KS>(m, p.w, 0, a.K, r0 - p.from, p.rows, a.T - t0, x, c); });
    } else gemm<Q8, TW, 2, 4, 4, KS>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, x, c);
    gemm_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.N + r0 + r] = (f16)(ACT ? act(v) : v); });
}

// ================================================================ experts
DEV int x_kind(const u8* arena) { return (int)((u64)arena & 4095); }
DEV const u8* x_slot(const u8* arena, i32 slot) { return (const u8*)((u64)arena & ~4095ull) + (u64)(u32)slot * 4096; }
DEV bool x_mx(int f) { return f == 39; }
template <class Do> DEV void x_pick(int f, Do run) {
    switch (f - 32) {
        case F_IQ1: run(Mix<F_IQ1>()); break;
        case F_IQ2XXS: run(Mix<F_IQ2XXS>()); break;
        case F_IQ2XS: run(Mix<F_IQ2XS>()); break;
        case F_IQ2S: run(Mix<F_IQ2S>()); break;
        case F_IQ3XXS: run(Mix<F_IQ3XXS>()); break;
#ifdef MORE
        case F_Q2K: run(Mix<F_Q2K>()); break;
        case F_Q3K: run(Mix<F_Q3K>()); break;
        case F_Q4K: run(Mix<F_Q4K>()); break;
        case F_Q5K: run(Mix<F_Q5K>()); break;
        case F_Q6K: run(Mix<F_Q6K>()); break;
        case F_Q8: run(Mix<F_Q8>()); break;
        case F_IQ4XS: run(Mix<F_IQ4XS>()); break;
#endif
        default: run(Mix<F_IQ3S>());
    }
}
DEV u64 x_size(int f) {
    if (x_mx(f)) return W_NIB + W_SCL;
    u64 n = 0;
    x_pick(f, [&](auto f_) { constexpr int F = decltype(f_)::FMT; n = (u64)(I * L / 32) * (MIX_A<F> + MIX_B<F> + MIX_C<F>) + (u64)(I * L / 256) * MIX_S<F>; });
    return n;
}
template <int NW, int N> DEV auto& row_parts() { LDS f32 part[NW][N]; return part; }   // one place for all formats
// Rows row0 .. of a matrix in i-quants with kb blocks of 32 columns, times x: LPR lanes work on a row, each on BPL blocks, and NW waves share it
// (with NW = 1 every wave has rows of its own). RW steps. store(row, value).
// n: weights of the whole matrix. AHEAD: see `by_rows`. BOOK: bytes of `near_words`, which hold the codebook already if it fits.
template <int F, int LPR, int BPL, int NW, int RW, bool AHEAD = false, int BOOK = 0, class Store> DEV void iq_gemv(const u8* w, i64 n, int kb, const f32* x, int row0, int wave, Store store) {
    constexpr int PER = 32 / LPR;
    constexpr bool PAIRS = LPR == 16;                      // they add up as 8 lanes with twice the blocks do
    const int lane = tid() & 31, sub = lane & (LPR - 1), blk0 = ((NW > 1 ? wave : 0) * LPR + sub) * BPL;
    f32x4 xv[BPL * 8];
#pragma unroll
    for (int i = 0; i < BPL * 8; ++i) xv[i] = ((const f32x4*)(x + blk0 * 32))[i];
    f32 xs[BPL][2];                                        // sum of the inputs that each scale meets
    if constexpr (MIX_LOW<F>)
#pragma unroll
        for (int b = 0; b < BPL; ++b)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                xs[b][h] = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) { const f32x4 y = xv[b * 8 + h * 4 + i]; xs[b][h] += (y.x + y.y) + (y.z + y.w); }
            }
    auto& part = row_parts<NW, RW * PER>();
    struct Blocks { MixRaw b[BPL]; };
    by_rows<AHEAD, RW, Blocks>([&](int r, Blocks& o) {
        const i64 at = (i64)(row0 + r * PER + lane / LPR) * kb + blk0;
#pragma unroll
        for (int b = 0; b < BPL; ++b) mix_load<F, false>(o.b[b], w, n, at + b, (at + b) >> 3, 0, 0);
    }, [] {}, [&](int r, const Blocks& o) {
        const int q = r * PER + lane / LPR;
        const MixRaw* m = o.b;
        MixScale c[BPL];
        f32 d[BPL][2];
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            c[b] = mix_scale<F>(m[b]);
            d[b][0] = d[b][1] = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                f16x2 e[4];
                iq_eight<F, BOOK>(m[b], c[b].signs, j >> 1, j & 1, e);
                const f32x4 y = xv[b * 8 + j * 2], z = xv[b * 8 + j * 2 + 1];
                f32& s = d[b][j >> 1];
                s += (f32)e[0].x * y.x; s += (f32)e[0].y * y.y; s += (f32)e[1].x * y.z; s += (f32)e[1].y * y.w;
                s += (f32)e[2].x * z.x; s += (f32)e[2].y * z.y; s += (f32)e[3].x * z.z; s += (f32)e[3].y * z.w;
            }
        }
        // The same additions in the same order with 8 and 16 lanes. Which product is rounded alone is not left to the compiler: kernels that share
        // rows must agree. It is the one that 0.7.1 had: another one in Q6_K, and in Q2_K where two lanes share a row.
        auto add = [&](f32 v) {
#pragma unroll
            for (int b = 0; b < BPL; ++b) {
                constexpr int A = F == F_Q6K, C = PAIRS && F == F_Q2K;
                if constexpr (MIX_TWO<F>) v += __builtin_fmaf(d[b][A], c[b].a[A], d[b][!A] * c[b].a[!A]); else v = __builtin_fmaf(d[b][0] + d[b][1], c[b].a[0], v);
                if constexpr (MIX_LOW<F>) v -= __builtin_fmaf(xs[b][C], c[b].c[C], xs[b][!C] * c[b].c[!C]);
            }
            return v;
        };
        f32 v = add(0);
        if constexpr (PAIRS) {                             // the second lane of a pair goes on where the first one stopped
            v = add(as_f32(xmask<1>(as_u32(v))));
            v += as_f32(xmask<2>(as_u32(v))); v += as_f32(xmask<4>(as_u32(v))); v += as_f32(xmask<8>(as_u32(v)));
        } else v = lane_sum<LPR>(v);
        if constexpr (NW > 1) { if (sub == PAIRS) part[wave][q] = v; } else if (sub == PAIRS) store(row0 + q, v);
    });
    if constexpr (NW > 1) {
        barrier();
#pragma unroll
        for (int q = tid(); q < RW * PER; q += NW * 32) {
            f32 v = 0;
#pragma unroll
            for (int i = 0; i < NW; ++i) v += part[i][q];
            store(row0 + q, v);
        }
    }
}
// One row of a large matrix, whose `k` columns are 96 for each lane of a wave.
template <class Store> DEV void row_iq(const u8* w, const u8* s, const f32* x, int k, int row, int rows, Store store) {
    if (!iq_mixed(s)) { gemv<Q8, 32, 3, 1, 1, false>(w, s, x, row, rows, store); return; }
    const MatPart m = iq_part(w, s, row);
    iq_pick(m.f, [&](auto f) { iq_gemv<decltype(f)::FMT, 32, 3, 1, 1>(m.w, (i64)m.rows * k, k / 32, x, row - m.from, 0, store); });
}
// Rows unit * 64 .. + 64 of a first matrix: one wave. GROUP: threads of a group whose waves all have rows of the same expert, or 0.
template <int GROUP = 0, class Store> DEV void x_rows(const u8* w, int f, const f32* x, int unit, Store store) {
    if (x_mx(f)) { gemv<MX4, 8, 3, 16, 1, true>(w, w + W_NIB, x, unit, I, store); return; }
    x_pick(f, [&](auto f_) {
        constexpr int F = decltype(f_)::FMT, BOOK = GROUP ? X_BOOK : 0;
        if constexpr (BOOK > 0) book_near<F, BOOK, GROUP>();
        iq_gemv<F, 8, 3, 1, 16, (BOOK > 0), BOOK>(w, I * L, L / 32, x, unit * 64, 0, [&](int r, f32 v) { store(r, act(v)); });
    });
}
// Rows q * X2_ROWS .. + X2_ROWS of a second matrix in i-quants. An index stands for 4 or 8 columns, so none can be left out where the input is zero.
constexpr int X2_RW = RDNA2 ? 16 : 8, X2_LPR = 16, X2_ROWS = X2_RW * 32 / X2_LPR, X_SECOND = L / X2_ROWS;   // rows per group, groups per expert
template <class Store> DEV void x_whole(const u8* w, int f, const f32* x, int q, Store store) {
    x_pick(f, [&](auto f_) {
        constexpr int F = decltype(f_)::FMT;
        book_near<F, X_BOOK, 128>();
        iq_gemv<F, X2_LPR, 32 / X2_LPR, 4, X2_RW, ROW_AHEAD, X_BOOK>(w, I * L, I / 32, x, q * X2_ROWS, tid() >> 5, store);
    });
}
// The two halves of an expert for a prompt: TW * 64 tokens x 256 rows. Prompts have no use for the draft head, so without MORE none is MXFP4.
template <int TW, class M, class XRow> DEV void x_expert1(M& m, const u8* expert, int kind, int r0, int cnt, XRow xrow, Acc<4, 4>& c) {
#ifdef MORE
    if (x_mx(kind & 63)) { gemm<MX4, TW, 4, 4, 4, 32>(m, expert, expert + W_NIB, L, r0, I, cnt, xrow, c); return; }
#endif
    x_pick(kind & 63, [&](auto f) { gemm<MIXED + decltype(f)::FMT, TW, 4, 4, 4, 32>(m, expert, 0, L, r0, I, cnt, xrow, c); });
}
template <int TW, class M, class XRow> DEV void x_expert2(M& m, const u8* expert, int kind, int r0, int cnt, XRow xrow, Acc<4, 4>& c, u32x2 (&book)[512]) {
    const u8* w = expert + x_size(kind & 63);
    const int f2 = (kind >> 6) - 32;
    if (f2 == F_IQ3XXS || f2 == F_IQ3S) {
        const bool is_s = f2 == F_IQ3S;
        if (is_s) col4_book<true, TW * 128>(book); else col4_book<false, TW * 128>(book);
        if (is_s) gemm<COL4_S, TW, 4, 4, 4, 64>(m, w, (const u8*)book, I, r0, L, cnt, xrow, c);
        else gemm<COL4_X, TW, 4, 4, 4, 64>(m, w, (const u8*)book, I, r0, L, cnt, xrow, c);
        return;
    }
#ifdef MORE
    if (x_mx(kind >> 6)) { gemm<MX4C, TW, 4, 4, 4, 64>(m, w, w + W_NIB, I, r0, L, cnt, xrow, c); return; }
#endif
    x_pick(kind >> 6, [&](auto f) { gemm<MIXED + decltype(f)::FMT, TW, 4, 4, 4, 64>(m, w, 0, I, r0, L, cnt, xrow, c); });
}
