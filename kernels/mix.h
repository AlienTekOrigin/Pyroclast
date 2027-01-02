// Muse Glimmer from files in which every matrix may have another format (GSQ-RCO and other "dynamic" files of 2 to 6 bits per weight).
// One kernel serves all formats: it looks once which one its matrix has. src/muse/mixed.rs puts the file's numbers in this order and
// has the same arithmetic for the processor; nothing is rounded there.
// How the formats lie: see formats.h.
#pragma once
#include "formats.h"
#ifdef MIX_FEW                                             // only formats without a codebook, and only what passes of up to 8 tokens need
#define BOOKS 1
#else
#define BOOKS 1024
#endif
#ifndef MIX_ACT
#define MIX_ACT silu                                       // what the gate of a feed-forward goes through
#endif

// Up to three matrices one under the other. y: [part][16 tokens][stride]; `limit`: the real rows of all of them.
#ifndef MIX_SUMS
struct FormatArgs { FormatMat m[3]; const f16* x; f32* y; i32 T, K, stride, limit; f32 scale; i32 parts, bend, pad; };
template <int F> constexpr bool MIX_GIVEN = false;
#else
// Q4_K and Q5_K take something off every weight, for which a product needs the sums of 32 inputs each. Working them out in every group anew was
// a fifth of the time of a pass of more than 8 tokens. So they are there already: whoever writes the inputs writes their sums, sx [block of 32][16 tokens],
// and `d_sums` where nobody did. `sums`: where those of a feed-forward's middle go, or 0.
struct FormatArgs { FormatMat m[3]; const f16* x; f32* y; i32 T, K, stride, limit; f32 scale; i32 parts, bend, pad; const f32* sx; f32* sums; };
template <int F> constexpr bool MIX_GIVEN = (F == F_Q4K || F == F_Q5K) && !RDNA2 && !RDNA4;
#endif

// ================================================================ passes of up to 16 tokens
// As `mul16`: weights as the whole numbers of the file, their scales on the FP32 sums; 8 waves share the columns.
#ifndef MIX_WAVES
#define MIX_WAVES 8
#define MIX_Q (RDNA2 ? 4 : 2)                          // MIX_ROWS in src/muse/engine.rs
#endif
// Steps that a wave holds: one is worked on, the others are on their way from memory. They take turns in the same registers, as moving a
// value from one to another would mean waiting for it.
#ifndef MIX_RING
#define MIX_RING(bits) 2
#endif
template <int F> constexpr int MIX_SLOTS = MIX_RING((MIX_A<F> + MIX_B<F> + MIX_C<F> + MIX_S<F> / 8.0f) / 4.0f);
// For the compiler: loads above stay above. It would put those of the next step to where their values are used, and the wait with them.
#define STAY __atomic_signal_fence(__ATOMIC_ACQ_REL)

// The matrix units take a row of 16 columns from two lanes, l and l + 16, each of which must hold all of it (RDNA 3) or its 8 (RDNA 4). So a
// lane makes 8 weights and takes the other 8 from its partner. The columns have to stand in the same order in both halves of a wave: they
// are summed in that order, and a token's sums must not depend on the half that works them out.
template <int F, class Books> DEV Operand mix_operand(const MixRaw& r, u32 signs, int h, int half, const Books& books) {
    f16x2 p[FA_OP / 2];
    mix_eight<F, true>(r, signs, h, half, p, books);
#if FA_OP == 16
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 own = __builtin_bit_cast(u32, p[i]), its = __builtin_amdgcn_permlanex16(0u, own, 0x76543210u, 0xFEDCBA98u, true, false);
        p[i] = __builtin_bit_cast(f16x2, half ? its : own);
        p[4 + i] = __builtin_bit_cast(f16x2, half ? own : its);
    }
#endif
    return __builtin_bit_cast(Operand, p);
}
// The format's codebook in the group's own memory. A wave gets its loads in the order it asked for them: a look into a codebook in the card's
// memory, though it lies in the caches, would wait for all the weights that are on their way.
struct Book {
    u32x4 (&e)[BOOKS];
    template <class T> __attribute__((device, always_inline)) T at(u32 i) const { return *(const T*)((const u8*)e + i); }
};
// EIGHTS > 0: each half of a wave works out the same 8 tokens, for 16 rows of its own, and then the next 8 with the same weights. Nothing has
// to be swapped, and a pass of up to 8 tokens takes half the products; the same sums in the same order. Not on RDNA 4, whose halves need
// each other: 0.
template <int F, class Books> DEV Operand whole_operand(const MixRaw& r, u32 signs, int h, const Books& books) {
    f16x2 p[8];
    mix_eight<F, false>(r, signs, h, 0, p, books);
    mix_eight<F, false>(r, signs, h, 1, p + 4, books);
    Operand o;
    __builtin_memcpy(&o, p, sizeof o);
    return o;
}
// Passes of up to 8 tokens keep 8 sums a row on RDNA 2, not 16: a group then takes 32 KB of its pair of units' 128 KB, not 48, and a third one fits.
template <int EIGHTS> constexpr int ACROSS = RDNA2 && EIGHTS == 1 ? 8 : 16;
#ifndef WIDE_EIGHTS
#define WIDE_EIGHTS (RDNA4 ? 0 : 2)
#endif
template <int F, int EIGHTS> DEV Operand mix_part(const MixRaw& r, u32 signs, int h, int half, const Book& book) {
    if constexpr (EIGHTS > 0) return whole_operand<F>(r, signs, h, book); else return mix_operand<F>(r, signs, h, half, book);
}
#ifdef MIX_SUMS
template <bool A, class X, class Y> struct Either { typedef X T; };
template <class X, class Y> struct Either<false, X, Y> { typedef Y T; };
#endif
template <int F, int ROWS16, int EIGHTS> DEV void mix16(const u8* w, i64 N, const FormatArgs& a, int row0, f32 (&part)[MIX_WAVES][ROWS16 * 16][ACROSS<EIGHTS>], u32x4 (&words)[BOOKS]) {
    constexpr bool NARROW = EIGHTS > 0;
    constexpr int EACH = NARROW ? 32 : 16, Q = ROWS16 * 16 / EACH, G = NARROW ? EIGHTS : 1;   // rows that a product gives; products with the same weights
    const Book book{words};
    const int l = tid(), n = l & 31, r = n & (EACH - 1), token = NARROW ? mm_lead(n, n & 15) >> 1 : n & 15, half = NARROW ? 0 : n >> 4, c = same(l >> 5);
    const int steps = a.K / 32 / MIX_WAVES / a.parts, s0 = (gidy() * MIX_WAVES + c) * steps, end = s0 + steps;
    const i64 tile = (i64)(row0 >> 7) * (a.K >> 5) * 128 + (row0 & 127), sup = (i64)(row0 >> 7) * (a.K >> 8) * 128 + (row0 & 127);
    const u8* x = (const u8*)a.x;
    u32 mine[G];
#pragma unroll
    for (int g = 0; g < G; ++g) mine[g] = (u32)((token + g * 8 < a.T ? token + g * 8 : a.T - 1) * a.K + (FA_OP == 8 ? half * 8 : 0)) * 2;   // rows past the last token: any numbers do
    constexpr int RING = MIX_SLOTS<F>;
#ifdef MIX_SUMS
    struct Sums { f32x8 of[G]; };
    struct Nothing {};
    struct Step { Operand x[G][2]; MixRaw raw[Q]; typename Either<MIX_GIVEN<F>, Sums, Nothing>::T sums; };
#else
    struct Step { Operand x[G][2]; MixRaw raw[Q]; };
#endif
    auto load = [&](int s, Step& o) {
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const u8* from = x + (i64)(s * 32 + i * 16) * 2;
#if FA_OP == 16
                o.x[g][i].lo = mix_at<f16x8>(from, mine[g]); o.x[g][i].hi = mix_at<f16x8>(from + 16, mine[g]);
#else
                o.x[g][i] = mix_at<Operand>(from, mine[g]);
#endif
            }
#pragma unroll
        for (int q = 0; q < Q; ++q) mix_load<F, !NARROW>(o.raw[q], w, N, tile + (i64)s * 128 + q * EACH, sup + (i64)(s >> 3) * 128 + q * EACH, (u32)r, half);
#ifdef MIX_SUMS
        if constexpr (MIX_GIVEN<F>)                        // the same for the whole wave: they go into scalar registers
#pragma unroll
            for (int g = 0; g < G; ++g) o.sums.of[g] = *(const __attribute__((address_space(4))) f32x8*)(a.sx + s * 16 + g * 8);
#endif
        STAY;
    };
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 acc[G][Q];
#pragma unroll
    for (int i = 0; i < G * Q; ++i) acc[i / Q][i % Q] = none;
    Operand ones;
#pragma unroll
    for (int i = 0; i < FA_OP; ++i) ones[i] = (f16)1;
    Step ring[RING];
#pragma unroll
    for (int i = 0; i < RING; ++i) load(s0 + i < end ? s0 + i : end - 1, ring[i]);
    if constexpr (BOOK_SIZE<F>) {
#pragma unroll
        for (u32 i = 0; i < BOOK_SIZE<F> / 16; i += MIX_WAVES * 32) if (l + i < BOOK_SIZE<F> / 16) words[l + i] = mix_at<u32x4>(all_books<F>() + BOOK_AT<F>, (l + i) * 16);
        barrier();
    }
    auto mm = [](Operand t, Operand w, f32x8 c) __attribute__((always_inline)) { if constexpr (NARROW) return mmul_led(t, w, c); else return mmul(t, w, c); };
    auto work = [&](const Step& now) {
        f32x8 sum0[G], sum1[G];                            // of the inputs
#ifdef MIX_SUMS
        if constexpr (MIX_GIVEN<F>)
#pragma unroll
            for (int g = 0; g < G; ++g) sum0[g] = now.sums.of[g];
#endif
        if constexpr (MIX_LOW<F> && !MIX_GIVEN<F>)
#pragma unroll
            for (int g = 0; g < G; ++g) {
#if RDNA2
                f32 v = row_sum(now.x[g][0], 0);           // a lane sums its own row; what the products with ones give, in their order
                if constexpr (MIX_TWO<F>) { sum0[g] = of_rows(v); sum1[g] = of_rows(row_sum(now.x[g][1], 0)); } else sum0[g] = of_rows(row_sum(now.x[g][1], v));
#else
                sum0[g] = mmul(now.x[g][0], ones, none);
                if constexpr (MIX_TWO<F>) sum1[g] = mmul(now.x[g][1], ones, none); else sum0[g] = mmul(now.x[g][1], ones, sum0[g]);
#endif
            }
#pragma unroll
        for (int q = 0; q < Q; ++q) {
            const MixScale v = mix_scale<F>(now.raw[q]);
            const Operand w0 = mix_part<F, EIGHTS>(now.raw[q], v.signs, 0, half, book), w1 = mix_part<F, EIGHTS>(now.raw[q], v.signs, 1, half, book);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                f32x8& to = acc[g][q];
                const f32x8 u = mm(now.x[g][0], w0, none);
                if constexpr (MIX_TWO<F>) {
                    to += u * v.a[0];
                    to += mm(now.x[g][1], w1, none) * v.a[1];
                    if constexpr (MIX_LOW<F>) { to -= sum0[g] * v.c[0]; to -= sum1[g] * v.c[1]; }
                } else {
                    to += mm(now.x[g][1], w1, u) * v.a[0];
                    if constexpr (MIX_LOW<F>) to -= sum0[g] * v.c[0];
                }
            }
        }
    };
#pragma unroll 1
    for (int s = s0; s < end;) {
#pragma unroll
        for (int i = 0; i < RING; ++i, ++s) {
            if (s >= end) break;
            work(ring[i]);
            load(s + RING < end ? s + RING : end - 1, ring[i]);
        }
    }
#pragma unroll
    for (int q = 0; q < G * Q; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) part[c][q % Q * EACH + r][NARROW ? q / Q * 8 + i : mm_token(0, n, i)] = acc[q / Q][q % Q][i];
}
template <int Q, int W> DEV f32 mix_sum(const f32 (&part)[MIX_WAVES][Q * 16][W], int row, int t) {
    f32 v = part[0][row][t];
#pragma unroll
    for (int c = 1; c < MIX_WAVES; ++c) v += part[c][row][t];
    return v;
}
template <int EIGHTS> DEV void mix_pass(const FormatArgs& a) {
    constexpr int W = ACROSS<EIGHTS>, LOG = W == 8 ? 3 : 4;
    LDS f32 part[MIX_WAVES][MIX_Q * 16][W];
    LDS u32x4 book[BOOKS];
    const int first = same(gid()) * MIX_Q * 16;
    int row = first;
    FormatMat m = a.m[0];
    if (row >= m.rows) { row -= m.rows; m = a.m[1]; if (row >= m.rows) { row -= m.rows; m = a.m[2]; } }
    with_format(m.fmt, [&](auto f) { mix16<decltype(f)::FMT, MIX_Q, EIGHTS>(m.w, (i64)m.rows * a.K, a, row, part, book); });
    barrier();
#pragma unroll
    for (int j = tid(); j < MIX_Q * 16 * W; j += MIX_WAVES * 32) {
        const int t = j & (W - 1), r = j >> LOG;
        const f32 v = mix_sum<MIX_Q, W>(part, r, t) * a.scale;
        if (t < a.T && first + r < a.limit) a.y[(i64)(gidy() * 16 + t) * a.stride + first + r] = a.bend ? bend(v) : v;
    }
}
// MIX_ACT(gate) * up as the next input. m: gate, up.
template <int EIGHTS> DEV void mix_pass_ffn(const FormatArgs& a) {
    constexpr int W = ACROSS<EIGHTS>, LOG = W == 8 ? 3 : 4;
    LDS f32 part[MIX_WAVES][MIX_Q * 16][W];
    LDS u32x4 book[BOOKS];
    const int first = same(gid()) * MIX_Q * 16;
    constexpr int MINE = (MIX_Q * 16 * W + MIX_WAVES * 32 - 1) / (MIX_WAVES * 32);
    f32 gate[MINE];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        with_format(a.m[k].fmt, [&](auto f) { mix16<decltype(f)::FMT, MIX_Q, EIGHTS>(a.m[k].w, (i64)a.m[k].rows * a.K, a, first, part, book); });
        barrier();
#pragma unroll
        for (int e = 0; e < MINE; ++e) {
            const int j = tid() + e * MIX_WAVES * 32, t = j & (W - 1), r = j >> LOG;
            if (j >= MIX_Q * 16 * W) break;
            const f32 v = mix_sum<MIX_Q, W>(part, r, t);
            if (k == 0) gate[e] = v;
#ifdef MIX_SUMS
            else {
                const f16 o = (f16)(MIX_ACT(gate[e]) * v * MID);
                if (t < a.T) ((f16*)a.y)[(i64)t * a.stride + first + r] = o;
                gate[e] = (f32)o;
            }
#else
            else if (t < a.T) ((f16*)a.y)[(i64)t * a.stride + first + r] = (f16)(MIX_ACT(gate[e]) * v * MID);
#endif
        }
        if (k == 0) barrier();
    }
#ifdef MIX_SUMS
    if constexpr (!RDNA2 && !RDNA4) if (a.sums) {              // the group's 32 rows are one block
        static_assert(MIX_Q == 2 && MIX_WAVES == 8);
        const int l = tid(), t = l & 15;
        const f32 two = gate[0] + gate[1], v = two + as_f32(swap16(as_u32(two)));
        barrier();
        if ((l & 31) < 16) part[l >> 5][0][t] = v;
        barrier();
        if (l < 16) a.sums[(i64)(first >> 5) * 16 + t] = mix_sum<MIX_Q, W>(part, 0, t);
    }
#endif
}
#ifdef MIX_SUMS
struct SumsArgs { const f16* x; f32* sx; i32 K, pad; };
KERNEL WG(256) void d_sums(SumsArgs a) {
    const int t = gid(), l = tid();
#pragma unroll 1
    for (int b = l >> 3; b < a.K >> 5; b += 32) {
        const f16x4 v = *(const f16x4*)(a.x + (i64)t * a.K + b * 32 + (l & 7) * 4);
        const f32 s = lane_sum<8>((f32)v.x + (f32)v.y + (f32)v.z + (f32)v.w);
        if ((l & 7) == 0) a.sx[b * 16 + t] = s;
    }
}
#endif
#ifndef MIX_FEW
KERNEL WG(MIX_WAVES * 32) void d_mix(FormatArgs a) { mix_pass<WIDE_EIGHTS>(a); }
KERNEL WG(MIX_WAVES * 32) void d_mix_ffn(FormatArgs a) { mix_pass_ffn<WIDE_EIGHTS>(a); }
#endif
KERNEL WG(MIX_WAVES * 32) void d_mix8(FormatArgs a) { mix_pass<RDNA4 ? 0 : 1>(a); }
KERNEL WG(MIX_WAVES * 32) void d_mix8_ffn(FormatArgs a) { mix_pass_ffn<RDNA4 ? 0 : 1>(a); }

#ifndef MIX_FEW
// ================================================================ prompts
// As `pmul`, but a wave asks for the format of its rows' matrix. `which(wave)`: matrix and first row of a wave's 32 rows of the tile.
// 227 registers: below 241 a sixth wave fits on a SIMD of an RX 7900. Fetching a step ahead, as there, gains nothing more here.
template <class Which, class Out> DEV void mix_pmul(const FormatArgs& a, int t0, Which which, Out out) {
    LDS Tile<128, 128, 32> m;
    const int l = tid(), wave = same(l >> 5), n = l & 15, lead [[maybe_unused]] = mm_lead(l, n), K = a.K, cnt = a.T - t0;
    const int tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    int row = 0;
    const FormatMat mat = which(wave, row);
    const i64 N = (i64)mat.rows * K, tile = (i64)(row >> 7) * (K >> 5) * 128 + (row & 127), sup = (i64)(row >> 7) * (K >> 8) * 128 + (row & 127);
    Acc<4, 4> acc; acc.t0 = tw; acc.n0 = rw;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {                      // a lane fetches 8 columns of 4 tokens and 32 of one row
            const int q = l + i * 128, t = q >> 2, off = (q & 3) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) v = *(const f16x8*)(a.x + (i64)(t0 + t) * K + k0 + off);
            m.x[q & 3][t] = v;
        }
        with_format(mat.fmt, [&](auto f) {                 // everything about a block stays in the branch of its format: fewer registers
            u32 me = (u32)(l & 31);
            __asm__ volatile("" : "+v"(me));               // or the addresses for all formats are worked out before the loop
            MixRaw r;
            mix_load<decltype(f)::FMT, false>(r, mat.w, N, tile + (i64)(k0 >> 5) * 128, sup + (i64)(k0 >> 8) * 128, me, 0);
            const MixScale b = mix_scale<decltype(f)::FMT>(r);
            f16x2 w[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) mix_eight<decltype(f)::FMT, false>(r, b.signs, j >> 1, j & 1, w + j * 4, FarBook<decltype(f)::FMT>());
#pragma unroll
            for (int j = 0; j < 4; ++j) {                  // one multiply-add gives the weight, rounded to f16 once
                const f32 s = b.a[j >> 1], o = -b.c[j >> 1];
                f16x8 e;
#pragma unroll
                for (int i = 0; i < 4; ++i) { e[i * 2] = (f16)((f32)w[j * 4 + i].x * s + o); e[i * 2 + 1] = (f16)((f32)w[j * 4 + i].y * s + o); }
                m.w[j][l] = e;
            }
        });
        barrier();
        if (tw < cnt)
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            Operand fb[4];
#if RDNA4
            const int half = (l >> 4) & 1;                 // a lane needs only its 8 of the 16 columns
#pragma unroll
            for (int j = 0; j < 4; ++j) fb[j] = m.w[st * 2 + half][rw + j * 16 + n];
#else
#pragma unroll
            for (int j = 0; j < 4; ++j) { fb[j].lo = m.w[st * 2][rw + j * 16 + n]; fb[j].hi = m.w[st * 2 + 1][rw + j * 16 + n]; }
#endif
#pragma unroll
            for (int j = 0; j < 4; ++j) if (!RDNA2 || tw + j * 16 < cnt) {   // the last group of a prompt may have fewer tokens; without matrix units skipping them is worth the branch
                Operand fa;
#if RDNA4
                fa = m.x[st * 2 + half][tw + j * 16 + n];
#else
                const int at = tw + j * 16 + lead;
                fa.lo = m.x[st * 2][at]; fa.hi = m.x[st * 2 + 1][at];
#endif
#if RDNA2
                mmuls_led<4>(__builtin_bit_cast(Row16, fa), (const Row16 (&)[4])fb, acc.c[j]);
#else
#pragma unroll
                for (int i = 0; i < 4; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
#endif
            }
        }
        barrier();
    }
    out(acc);
}
KERNEL WG(128) W8 void p_mix(FormatArgs a) {
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * 128;   // see `launch_mul`
    mix_pmul(a, t0, [&](int wave, int& row) { int i = 0; row = r0; while (i < 2 && row >= a.m[i].rows) row -= a.m[i++].rows; row += wave * 32; return a.m[i]; }, [&](const Acc<4, 4>& c) {
        gemm_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.limit) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v * a.scale; });
    });
}
// A tile has 32 rows of gate, 32 of up, and so on.
KERNEL WG(128) W8 void p_mix_ffn(FormatArgs a) {
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * 64;
    mix_pmul(a, t0, [&](int wave, int& row) { row = r0 + (wave >> 1) * 32; return a.m[wave & 1]; }, [&](const Acc<4, 4>& c) {
        const int l = tid(), wave = l >> 5, n = l & 31, at = r0 + (wave >> 1) * 32 + (n & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const i64 t = t0 + mm_token((wave & 1) * 64 + j * 16, n, i);
                    if (t < a.T) ((f16*)a.y)[t * a.stride + at + q * 16] = (f16)(MIX_ACT(c.c[j][q][i]) * c.c[j][q + 2][i] * MID);
                }
    });
}
#ifdef MIX_TALL
#if RDNA4
// The same with 256 rows and eight waves, for RDNA 4: `x` is fetched once for twice as many rows, and the next step's inputs are on their way while
// this one multiplies. Its matrix units are twice as fast for each compute unit, so that fetching and unpacking hold a prompt up more than on RDNA 3.
// 192 registers: then eight waves fit on a SIMD. On an RX 9060 XT 13% faster than groups of 128 rows, with the same numbers. Tried there without
// gain: 256 tokens a group with 128 or 256 rows, the weights fetched ahead too, a loop for each format, the codebooks of two bits in 2 KB.
// Every matrix has a multiple of 256 rows.
template <class Which, class Out> DEV void mix_pmul_tall(const FormatArgs& a, int t0, Which which, Out out) {
    LDS MuseTile<128, 256, 32> m;
    const int l = tid(), wave = same(l >> 5), n = l & 15, half = (l >> 4) & 1, K = a.K, cnt = a.T - t0;
    const int tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    int row = 0;
    const FormatMat mat = which(wave, row);
    const i64 N = (i64)mat.rows * K, tile = (i64)(row >> 7) * (K >> 5) * 128 + (row & 127), sup = (i64)(row >> 7) * (K >> 8) * 128 + (row & 127);
    Acc<4, 4> acc; acc.t0 = tw; acc.n0 = rw;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f16x8 v[2];                                            // a lane fetches 8 columns of 2 tokens and 32 of one row
    auto inputs = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = l + i * 256, t = q >> 2, off = (q & 3) * 8;
            v[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) v[i] = *(const f16x8*)(a.x + (i64)(t0 + t) * K + k0 + off);
        }
    };
    inputs(0);
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int q = l + i * 256; m.x[q & 3][q >> 2] = v[i]; }
        with_format(mat.fmt, [&](auto f) {                 // see `mix_pmul`
            constexpr int F = decltype(f)::FMT;
            u32 me = (u32)(l & 31);
            __asm__ volatile("" : "+v"(me));
            MixRaw r;
            mix_load<F, false>(r, mat.w, N, tile + (i64)(k0 >> 5) * 128, sup + (i64)(k0 >> 8) * 128, me, 0);
            const MixScale b = mix_scale<F>(r);
            f16x2 w[16];
#pragma unroll
            for (int j = 0; j < 4; ++j) mix_eight<F, false>(r, b.signs, j >> 1, j & 1, w + j * 4, FarBook<F>());
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const f32 s = b.a[j >> 1], o = -b.c[j >> 1];
                f16x8 e;
#pragma unroll
                for (int i = 0; i < 4; ++i) { e[i * 2] = (f16)((f32)w[j * 4 + i].x * s + o); e[i * 2 + 1] = (f16)((f32)w[j * 4 + i].y * s + o); }
                m.w[j][l] = e;
            }
        });
        barrier();
        if (k0 + 32 < K) inputs(k0 + 32);
        if (tw < cnt)
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            Operand fb[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) fb[j] = m.w[st * 2 + half][rw + j * 16 + n];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const Operand fa = m.x[st * 2 + half][tw + j * 16 + n];
#pragma unroll
                for (int i = 0; i < 4; ++i) acc.c[j][i] = mmul(fa, fb[i], acc.c[j][i]);
            }
        }
        barrier();
    }
    out(acc);
}
KERNEL WG(256) W8 void p_mix_tall(FormatArgs a) {
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * 256;
    mix_pmul_tall(a, t0, [&](int wave, int& row) { int i = 0; row = r0; while (i < 2 && row >= a.m[i].rows) row -= a.m[i++].rows; row += wave * 32; return a.m[i]; }, [&](const Acc<4, 4>& c) {
        gemm_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.limit) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v * a.scale; });
    });
}
KERNEL WG(256) W8 void p_mix_ffn_tall(FormatArgs a) {
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * 128;
    mix_pmul_tall(a, t0, [&](int wave, int& row) { row = r0 + (wave >> 1) * 32; return a.m[wave & 1]; }, [&](const Acc<4, 4>& c) {
        const int l = tid(), wave = l >> 5, n = l & 31, at = r0 + (wave >> 1) * 32 + (n & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const i64 t = t0 + mm_token((wave & 1) * 64 + j * 16, n, i);
                    if (t < a.T) ((f16*)a.y)[t * a.stride + at + q * 16] = (f16)(MIX_ACT(c.c[j][q][i]) * c.c[j][q + 2][i] * MID);
                }
    });
}
#else // the engine does not call them
KERNEL WG(128) void p_mix_tall(FormatArgs a) {}
KERNEL WG(128) void p_mix_ffn_tall(FormatArgs a) {}
#endif
#endif
#endif
#ifndef MIX_NO_WORDS
// Tokens from a table in RAM in any of the formats, normed unless `plain`. The table has the four parts of a matrix, but row by row.
struct EmbedMixArgs { const u8* table; const u32* ids; f32* h; i32 plain, fmt, rows; };
KERNEL WG(256) void m_embed_mix(EmbedMixArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid();
    f32 v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0;
    if (l < LANES) with_format(a.fmt, [&](auto f) {
        constexpr int F = decltype(f)::FMT;
        const i64 b = (i64)a.ids[t] * LANES + l;
        MixRaw o;
        mix_load<F, false>(o, a.table, (i64)a.rows * WIDE, b, b >> 3, 0, 0);
        const MixScale s = mix_scale<F>(o);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            f16x2 w[4];
            mix_eight<F, false>(o, s.signs, e >> 1, e & 1, w, FarBook<F>());
#pragma unroll
            for (int i = 0; i < 8; ++i) v[e * 8 + i] = s.a[e >> 1] * (f32)w[i >> 1][i & 1] - s.c[e >> 1];
        }
    });
    f32 k = rsqrt(mean_square(r, [&](int i) { return v[i]; }) + 1e-5f);
    if (a.plain) k = 1;
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.h[(i64)t * WIDE + l * 32 + i] = v[i] * k;
}
// Tokens from a BF16 table in RAM, normed unless `plain`.
KERNEL WG(256) void m_embed_bf16(EmbedArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid();
    f32 v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0;
    if (l < LANES) {
        const u32* b = (const u32*)a.table + ((i64)a.ids[t] * LANES + l) * 16;
#pragma unroll
        for (int i = 0; i < 16; ++i) { const u32 q = b[i]; v[i * 2] = as_f32(q << 16); v[i * 2 + 1] = as_f32(q & 0xFFFF0000u); }
    }
    f32 k = rsqrt(mean_square(r, [&](int i) { return v[i]; }) + 1e-5f);
    if (a.plain) k = 1;
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.h[(i64)t * WIDE + l * 32 + i] = v[i] * k;
}
#endif
