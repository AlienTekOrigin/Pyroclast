// The DFlash 2 draft model of Muse Glimmer: guesses the next 15 tokens at once. Included by muse.cpp, whose parts it uses.
//
// It looks at what the big model had in mind at five of its blocks (`tap` of m_turn): f_prep keeps keys and values made from that
// for the last tokens. A block of 16 tokens, the last real one and 15 blanks, then goes through five layers, sees those keys and all
// of itself, and gives 16 candidates for every place (f_top, f_pick) and how well each follows each of the place before (f_score).
// Nothing here can change the text, only how often a guess is right.
#pragma once

#define BLOCK 16
#define DKEYS 8                                            // heads of keys and values, each for 4 heads of queries
#define CONVS (WIDE / 16)                                  // groups of 16 columns that share a factor
#define PICKS 16

KERNEL WG(128) void f_mul(MulArgs a) { mul_all<Z4T, InQ8>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InDown::GROUP) void f_mul_wide(MulArgs a) { mul_all<Z4T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InPair::GROUP) void f_ffn(MulArgs a) { ffn<Z4T>(a); }
KERNEL WG(128) void f_mul_k4(MulArgs a) { mul_all<K4T, InQ8>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InDown::GROUP) void f_mul_wide_k4(MulArgs a) { mul_all<K4T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InPair::GROUP) void f_ffn_k4(MulArgs a) { ffn<K4T>(a); }
// Q8_0; its narrow matrices take d_mul_q8.
KERNEL WG(InDown::GROUP) void f_mul_wide_q8(MulArgs a) { mul_all<Q8T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InPair::GROUP) void f_ffn_q8(MulArgs a) { ffn<Q8T>(a); }
// The big model's head without its bend.
KERNEL WG(256) void f_head(MulArgs a) { mul_all<Q8T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = v * a.scale; }); }
KERNEL WG(256) void f_head_k4(MulArgs a) { mul_all<K4T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = v * a.scale; }); }
// BF16 matrices of the draft model: a convolution projection or the selector's hidden gate.
// Register-direct (no LDS staging or barriers in the K-loop): 16 waves share K over 16 rows.
struct Bf16Args { const u16* w; const f16* x; f32* y; i32 T, K, N, stride; f32 scale; };
DEV u16 bf16_round(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }
KERNEL WG(512) void f_mul_bf16(Bf16Args a) {
    LDS f32 red[16][16][16];
    const int l = tid(), wave = l >> 5, n = l & 31, r = n & 15, r0 = gid() * 16;
    const f16* xp = a.x + (i64)(mm_lead(n, r) < a.T ? mm_lead(n, r) : a.T - 1) * a.K + fa_col(n, 0);
    const u16* wp = a.w + (i64)(r0 + r < a.N ? r0 + r : a.N - 1) * a.K + fa_col(n, 0);
    typedef u16 u16_op __attribute__((ext_vector_type(FA_OP)));
    f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int steps = a.K >> 4;
    Operand xv0 = wave < steps ? *(const Operand*)(xp + wave * 16) : (Operand){};
    OperandB wv0 = wave < steps ? *(const OperandB*)(wp + wave * 16) : (OperandB){};
#pragma unroll 1
    for (int s = wave; s < steps; s += 16) {
        const Operand xv = xv0;
        const OperandB wv = wv0;
        const int nxt = s + 16;
        if (nxt < steps) {
            xv0 = *(const Operand*)(xp + nxt * 16);
            wv0 = *(const OperandB*)(wp + nxt * 16);
        }
#if RDNA2                                                  // one exact product each, where matrix units need the input in two BF16 parts
        const u16_op wb = __builtin_bit_cast(u16_op, wv);
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) fmas_of((f32)xv[j], as_f32((u32)wb[j] << 16), acc);
#else
        u16_op hi, lo;
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const f32 f = (f32)xv[j];
            hi[j] = bf16_round(f);
            lo[j] = (u16)(as_u32(f - as_f32((u32)hi[j] << 16)) >> 16); // f16 residual fits exactly in bf16
        }
        acc = mmul_b(__builtin_bit_cast(OperandB, lo), wv, acc);
        acc = mmul_b(__builtin_bit_cast(OperandB, hi), wv, acc);
#endif
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][mm_token(0, n, i)][r] = acc[i];
    barrier();
    if (l < 256) {
        const int t = l >> 4, row = l & 15;
        if (t < a.T && r0 + row < a.N) {
            f32 v = red[0][t][row];
#pragma unroll
            for (int c = 1; c < 16; ++c) v += red[c][t][row];
            a.y[(i64)t * a.stride + r0 + row] = v * a.scale;
        }
    }
}

// Every token mixed with the one before it: o[t] = (dyn[t][0] + base[0]) x[t] + (dyn[t][1] + base[1]) x[t - 1], by columns.
// dyn: [token][side][tap][CONVS], base: [side][tap][WIDE]. Coalesced f16x4/f32x4 layout (8 lanes per 32-element block).
struct ConvArgs { const f16* x; const f32* dyn; const f32* base; f16* o; f32* sx; };
KERNEL WG(256) void f_conv(ConvArgs a) {
    const int t = gid(), l = tid(), b0 = l >> 3, sub = l & 7, some = b0 < 16 ? 7 : 6;
    const int off0 = b0 * 32 + sub * 4;
    const f32* dyn = a.dyn + (i64)t * 4 * CONVS;
    const f16x4* x0 = (const f16x4*)(a.x + (i64)t * WIDE + off0);
    const f32x4* b0p = (const f32x4*)(a.base + off0);
    f16x4* op = (f16x4*)(a.o + (i64)t * WIDE + off0);
    f32x4 v[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) {
        const int c = (j * 32 + b0) * 2 + (sub >> 2);
        const f16x4 xv = x0[j * 256];
        const f32x4 d0 = b0p[j * 256] + dyn[c];
        v[j] = (f32x4){(f32)xv.x * d0.x, (f32)xv.y * d0.y, (f32)xv.z * d0.z, (f32)xv.w * d0.w};
    }
    if (t > 0) {
        const f16x4* x1 = (const f16x4*)(a.x + (i64)(t - 1) * WIDE + off0);
        const f32x4* b1p = (const f32x4*)(a.base + WIDE + off0);
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) {
            const int c = (j * 32 + b0) * 2 + (sub >> 2);
            const f16x4 pv = x1[j * 256];
            const f32x4 d1 = b1p[j * 256] + dyn[CONVS + c];
            v[j] += (f32x4){(f32)pv.x * d1.x, (f32)pv.y * d1.y, (f32)pv.z * d1.z, (f32)pv.w * d1.w};
        }
    }
    f16x4 ov[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) { ov[j] = (f16x4){(f16)v[j].x, (f16)v[j].y, (f16)v[j].z, (f16)v[j].w}; op[j * 256] = ov[j]; }
    if (a.sx) {
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) {
            const f32 s = lane_sum<8>((f32)ov[j].x + (f32)ov[j].y + (f32)ov[j].z + (f32)ov[j].w);
            if (sub == 0) a.sx[(j * 32 + b0) * 16 + slot_of(t)] = s;
        }
    }
}
// h += y mixed in the same way (the other side); x = norm(h) * wx. y may be in parts, see mul16.
struct MixArgs { const f32* y; const f32* dyn; const f32* base; f32* h; const f32* wx; f16* x; f32* sx; i32 parts; };
KERNEL WG(256) void f_turn(MixArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid(), w = l >> 5, b0 = l >> 3, sub = l & 7, some = b0 < 16 ? 7 : 6;
    const int off0 = b0 * 32 + sub * 4;
    const f32* dyn = a.dyn + ((i64)t * 4 + 2) * CONVS;
    f32x4* hp = (f32x4*)(a.h + (i64)t * WIDE + off0);
    const f32x4* b2 = (const f32x4*)(a.base + 2 * WIDE + off0);
    const f32x4* y0p = (const f32x4*)(a.y + (i64)t * WIDE + off0);
    f32x4 y[7], h[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) y[j] = y0p[j * 256];
#pragma unroll 1
    for (int p = 1; p < a.parts; ++p)
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) y[j] += y0p[(i64)p * 4 * WIDE + j * 256];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) {
        const int c = (j * 32 + b0) * 2 + (sub >> 2);
        h[j] = hp[j * 256] + (b2[j * 256] + dyn[c]) * y[j];
    }
    if (t > 0) {
        const f32x4* b3 = (const f32x4*)(a.base + 3 * WIDE + off0);
        const f32x4* y1p = (const f32x4*)(a.y + (i64)(t - 1) * WIDE + off0);
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) y[j] = y1p[j * 256];
#pragma unroll 1
        for (int p = 1; p < a.parts; ++p)
#pragma unroll
            for (int j = 0; j < 7; ++j) if (j < some) y[j] += y1p[(i64)p * 4 * WIDE + j * 256];
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) {
            const int c = (j * 32 + b0) * 2 + (sub >> 2);
            h[j] += (b3[j * 256] + dyn[CONVS + c]) * y[j];
        }
    }
    f32 s = 0;
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) {
        hp[j * 256] = h[j];
        s += h[j].x * h[j].x + h[j].y * h[j].y + h[j].z * h[j].z + h[j].w * h[j].w;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[w] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += r[i];
    const f32 k = rsqrt(s * (1.0f / WIDE) + 1e-5f);
    const f32x4* wx = (const f32x4*)(a.wx + off0);
    f16x4* xp = (f16x4*)(a.x + (i64)t * WIDE + off0);
    f16x4 ov[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) {
        const f32x4 v = h[j] * k * wx[j * 256];
        ov[j] = (f16x4){(f16)v.x, (f16)v.y, (f16)v.z, (f16)v.w};
        xp[j * 256] = ov[j];
    }
    if (a.sx) {
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) {
            const f32 bs = lane_sum<8>((f32)ov[j].x + (f32)ov[j].y + (f32)ov[j].z + (f32)ov[j].w);
            if (sub == 0) a.sx[(j * 32 + b0) * 16 + slot_of(t)] = bs;
        }
    }
}

// y: [token][stride], `heads` heads of queries (32, or 0: tokens that are only remembered), then keys, then values. The ring is laid
// out as for a_prep. Pairs (i, i + 64) are turned.
struct LookArgs { const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f16* q; f32* part; f32* dots; f16* x; f32* sx; i32 pos, from, ring, stride, heads, tree; u8 depth[16]; };
KERNEL WG(128) void f_prep(LookArgs a) {
    LDS f32 r[4], v[HD];
    const int g = gid(), t = gidy(), d = tid(), key = g - a.heads, pos = a.pos + (a.tree ? a.depth[t] : t), slot = (a.pos + t) % a.ring;
    const f32* y = a.y + (i64)t * a.stride;
    const f32 x = y[g * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + 1e-5f);
    f32 o = x * k * (key < 0 ? a.wq : a.wk)[d];
    v[d] = o;
    barrier();
    const double turn = (double)pos * a.turns[d & 63];
    const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
    const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
    o = d >= 64 ? v[d - 64] * sn + o * cs : o * cs - v[d + 64] * sn;
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = (f16)o; return; }
    a.k[((i64)slot * DKEYS + key) * HD + d] = (f16)o;
    a.v[(((i64)(slot >> 2) * DKEYS + key) * HD + d) * 4 + (slot & 3)] = (f16)y[(g + DKEYS) * HD + d];
}

// The whole block looks at positions `from` (a multiple of 16) .. pos + BLOCK. One workgroup per key head and DSPLIT-th of the keys,
// one wave per head of queries, with the block's 16 queries as one operand. Softmax on the fly as in a_flash.
#define DSPLIT 12
KERNEL WG(128) void f_attn(LookArgs a) {
    const int kh = gid() % DKEYS, sp = gid() / DKEYS, l = tid(), n = l & 31, r = n & 15, half = n >> 4, head = kh * 4 + (l >> 5);
    const int end = a.pos + BLOCK, span = ((end - a.from + DSPLIT - 1) / DSPLIT + 15) & ~15, k0 = a.from + sp * span, nk = end < k0 + span ? end : k0 + span;
    Operand qo[HD / 16];
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) qo[s] = *(const Operand*)(a.q + ((i64)r * HEADS + head) * HD + s * 16 + fa_col(n, 0));
    f32x8 acc[HD / 16];
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) acc[s] = none;
    f32 m = -3.4e38f, sum = 0;
#pragma unroll 1
    for (int i0 = k0; i0 < nk; i0 += 16) {
        const int s0 = i0 % a.ring, kp = i0 + mm_lead(n, r) < nk ? s0 + mm_lead(n, r) : s0;   // `ring` is a multiple of 16
        const f16* kr = a.k + ((i64)kp * DKEYS + kh) * HD + fa_col(n, 0);
        f32x8 sc = none;
#pragma unroll
        for (int s = 0; s < HD / 16; ++s) sc = mmul_led(*(const Operand*)(kr + s * 16), qo[s], sc);
        f32 mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] = i0 + fa_row(n, i) < nk ? sc[i] * 0.08838834764831845f : -3.4e38f; mx = __builtin_fmaxf(mx, sc[i]); }
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx), alpha = chance(m - mn);
        f32 ps = 0;
        f16x8 pv;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const f32 p = chance(sc[i] - mn); ps += p; pv[i] = (f16)(p * 16384.0f); }
        sum = sum * alpha + ps + as_f32(swap16(as_u32(ps)));
        m = mn;
#if RDNA2
        const Operand po = __builtin_bit_cast(Operand, lead(__builtin_bit_cast(Row16, turned(pv))));
#else
        const Operand po = turned(pv);
#endif
        f32 al[8];
        bool same = true;
#pragma unroll
        for (int i = 0; i < 8; ++i) {                      // of the query in result place i
#if RDNA4
            const f32 u = lane_f32(alpha, i), w = lane_f32(alpha, 8 + i);
#else
            const f32 u = lane_f32(alpha, 2 * i), w = lane_f32(alpha, 2 * i + 1);
#endif
            al[i] = half ? w : u;
            same = same && al[i] == 1.0f;
        }
        if (!same)
#pragma unroll
            for (int s = 0; s < HD / 16; ++s)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[s][i] *= al[i];
        const bool tail = i0 + 16 > nk;
        f16x4 v4[HD / 16][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
            const int c = fa_col(n, q4 * 4);
            const f16* vp = a.v + (((i64)(((tail && i0 + c >= nk) ? s0 : s0 + c) >> 2) * DKEYS + kh) * HD + r) * 4;
#pragma unroll
            for (int s = 0; s < HD / 16; ++s) v4[s][q4] = *(const f16x4*)(vp + s * 16 * 4);
        }
        if (tail)
#pragma unroll
            for (int s = 0; s < HD / 16; ++s)
#pragma unroll
                for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
                    const int valid = nk - (i0 + fa_col(n, q4 * 4));
#pragma unroll
                    for (int k = 0; k < 4; ++k) if (k >= valid) v4[s][q4][k] = (f16)0;
                }
#pragma unroll
        for (int s = 0; s < HD / 16; ++s) acc[s] = mmul_led(po, __builtin_bit_cast(Operand, v4[s]), acc[s]);
    }
    const i64 at = ((i64)sp * HEADS + head) * BLOCK;
    if (half == 0) { a.dots[(at + r) * 2] = m; a.dots[(at + r) * 2 + 1] = sum; }
#pragma unroll
    for (int s = 0; s < HD / 16; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.part[(at + fa_row(n, i)) * HD + s * 16 + r] = acc[s][i];
}
KERNEL WG(128) void f_join(LookArgs a) {
    const int h = gid(), t = gidy(), d = tid();
    f32 mx = -3.4e38f, sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < DSPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[((s * HEADS + h) * BLOCK + t) * 2]);
#pragma unroll
    for (int s = 0; s < DSPLIT; ++s) {
        const i64 at = (s * HEADS + h) * BLOCK + t;
        const f32 w = chance(a.dots[at * 2] - mx);
        sum += w * a.dots[at * 2 + 1];
        o += w * a.part[at * HD + d];
    }
    const f16 ov = (f16)(o * (1.0f / 16384.0f) / sum);
    a.x[((i64)t * HEADS + h) * HD + d] = ov;
    if (a.sx) {
        const f32 bs = lane_sum<32>((f32)ov);
        if ((d & 31) == 0) a.sx[(h * 4 + (d >> 5)) * 16 + slot_of(t)] = bs;
    }
}

// ================================================================ the candidates
// A score and its token as one number: higher scores first, of equal ones the lower token.
DEV u64 key_of(f32 v, u32 id) { const u32 u = as_u32(v); return (u64)(u ^ ((u32)((i32)u >> 31) | 0x80000000u)) << 32 | (u32)~id; }
DEV f32 key_score(u64 k) { const u32 u = (u32)(k >> 32); return as_f32(u & 0x80000000u ? u ^ 0x80000000u : ~u); }
DEV u64 max_of(u64 a, u32 hi, u32 lo) { const u64 b = (u64)hi << 32 | lo; return a > b ? a : b; }
template <int M> DEV u64 max_with(u64 k) { return max_of(k, xmask<M>((u32)(k >> 32)), xmask<M>((u32)k)); }
// The 16 highest of what the 256 lanes hold, one after the other: store(place, key), called by all lanes.
template <int N, class F> DEV void best16(u64 (&r)[2][8], const u64 (&k)[N], F store) {
    u64 cur = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) if (k[i] > cur) cur = k[i];
#pragma unroll 1
    for (int j = 0; j < PICKS; ++j) {
        u64 m = max_with<8>(max_with<4>(max_with<2>(max_with<1>(cur))));
        m = max_of(m, swap16((u32)(m >> 32)), swap16((u32)m));
        if ((tid() & 31) == 0) r[j & 1][tid() >> 5] = m;
        barrier();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[j & 1][i] > m) m = r[j & 1][i];
        store(j, m);
        if (cur == m) {                                    // keys are unique (low bits are ~id): only the winning lane re-scans
            cur = 0;
#pragma unroll
            for (int i = 0; i < N; ++i) if (k[i] < m && k[i] > cur) cur = k[i];
        }
    }
}
// Place t of the block is launch row t - 1. seg: [place][SEGS][16]; cand, unary: [place][16]; gate: [place][256].
// prev, next: 256 numbers of 4 bits per token, blocks of 32 as [token][8] x 16 bytes, then all their scales. In RAM.
// host_*: [place][16] and [place][16 of the place before][16].
#define SEGS ((VOCAB + 8191) / 8192)
struct PickArgs { const f32* logits; u64* seg; u32* cand; f32* unary; const f32* gate; const u8* prev; const u8* next; const u32* ids; u32* host_ids; f32* host_scores; };
KERNEL WG(256) void f_top(PickArgs a) {
    LDS u64 r[2][8];
    const int g = gid(), t = gidy() + 1, l = tid(), base = g * 8192 + l * 4;
    const f32* v = a.logits + (i64)t * VOCAB_ROW;
    u64 k[32];
    if (g * 8192 + 8192 <= VOCAB) {
        f32x4 vs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) vs[i] = *(const f32x4*)(v + base + i * 1024);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int id = base + i * 1024;
            k[i * 4] = key_of(vs[i].x, id); k[i * 4 + 1] = key_of(vs[i].y, id + 1);
            k[i * 4 + 2] = key_of(vs[i].z, id + 2); k[i * 4 + 3] = key_of(vs[i].w, id + 3);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) { const int id = g * 8192 + i * 256 + l; k[i] = id < VOCAB ? key_of(v[id], id) : 0; }
    }
    best16(r, k, [&](int j, u64 m) { if (l == 0) a.seg[(t * SEGS + g) * PICKS + j] = m; });
}
KERNEL WG(256) void f_pick(PickArgs a) {
    LDS u64 r[2][8];
    const int t = gid() + 1, l = tid();
    u64 k[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) k[i] = i * 256 + l < SEGS * PICKS ? a.seg[t * SEGS * PICKS + i * 256 + l] : 0;
    best16(r, k, [&](int j, u64 m) { if (l == 0) { a.cand[t * PICKS + j] = ~(u32)m; a.unary[t * PICKS + j] = key_score(m); } });
}
KERNEL WG(256) void f_score(PickArgs a) {
    LDS f32 m[2 * PICKS][256 + 1];
    const int t = gid() + 1, l = tid(), row = l >> 3, b = l & 7, i = l >> 4, j = l & 15;
    // 32 tokens' rows, one block of 32 numbers per lane: the candidates here, then those one place before
    const bool before = row >= PICKS;
    const u32 id = !before ? a.cand[t * PICKS + row] : t == 1 ? a.ids[0] : a.cand[(t - 1) * PICKS + row - PICKS];
    const u8* w = before ? a.prev : a.next;
    const i64 at = (i64)id * 8 + b;
    const u32x4 q = ((const u32x4*)w)[at];
    const f32 sc = (f32)((const f16*)(w + (i64)VOCAB * 128))[at];
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const f32 v = (f32)((i32)(q[(c & 15) >> 2] >> ((c & 3) * 8 + (c >> 4) * 4) & 15) - 8) * sc;
        m[row][b * 32 + c] = before ? v * a.gate[(i64)t * 256 + b * 32 + c] : v;
    }
    barrier();
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < 256; ++c) s += m[j][c] * m[PICKS + i][c];
    a.host_scores[t * 256 + l] = s + a.unary[t * PICKS + j];
    if (l < PICKS) a.host_ids[t * PICKS + l] = a.cand[t * PICKS + l];
}
// f_score with tables in Q8_0: blocks of 32 as [token][8] x 32 bytes, then all their scales.
KERNEL WG(256) void f_score_q8(PickArgs a) {
    LDS f32 m[2 * PICKS][256 + 1];
    const int t = gid() + 1, l = tid(), row = l >> 3, b = l & 7, i = l >> 4, j = l & 15;
    const bool before = row >= PICKS;
    const u32 id = !before ? a.cand[t * PICKS + row] : t == 1 ? a.ids[0] : a.cand[(t - 1) * PICKS + row - PICKS];
    const u8* w = before ? a.prev : a.next;
    const i64 at = (i64)id * 8 + b;
    const u32x4 q[2] = {((const u32x4*)w)[at * 2], ((const u32x4*)w)[at * 2 + 1]};
    const f32 sc = (f32)((const f16*)(w + (i64)VOCAB * 256))[at];
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const f32 v = (f32)((i32)(q[c >> 4][(c & 15) >> 2] << (24 - (c & 3) * 8)) >> 24) * sc;
        m[row][b * 32 + c] = before ? v * a.gate[(i64)t * 256 + b * 32 + c] : v;
    }
    barrier();
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < 256; ++c) s += m[j][c] * m[PICKS + i][c];
    a.host_scores[t * 256 + l] = s + a.unary[t * PICKS + j];
    if (l < PICKS) a.host_ids[t * PICKS + l] = a.cand[t * PICKS + l];
}
// f_score with the two selector tables of the INT4 draft model: 256 BF16 numbers per token, block of 32 per lane.
KERNEL WG(256) void f_score_bf16(PickArgs a) {
    LDS f32 m[2 * PICKS][256 + 1];
    const int t = gid() + 1, l = tid(), row = l >> 3, b = l & 7, i = l >> 4, j = l & 15;
    const bool before = row >= PICKS;
    const u32 id = !before ? a.cand[t * PICKS + row] : t == 1 ? a.ids[0] : a.cand[(t - 1) * PICKS + row - PICKS];
    const u16* w = (const u16*)(before ? a.prev : a.next);
    const u32x4* wp = (const u32x4*)(w + (i64)id * 256 + b * 32);
    u32x4 raw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) raw[q] = wp[q];
    const f32x4* gp = (const f32x4*)(a.gate + (i64)t * 256 + b * 32);
    f32* mp = m[row] + b * 32;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const u32x4 r = raw[q];
        f32x4 v0 = {as_f32(r.x << 16), as_f32(r.x & 0xFFFF0000u), as_f32(r.y << 16), as_f32(r.y & 0xFFFF0000u)};
        f32x4 v1 = {as_f32(r.z << 16), as_f32(r.z & 0xFFFF0000u), as_f32(r.w << 16), as_f32(r.w & 0xFFFF0000u)};
        if (before) { v0 *= gp[q * 2]; v1 *= gp[q * 2 + 1]; }
        mp[q * 8] = v0.x; mp[q * 8 + 1] = v0.y; mp[q * 8 + 2] = v0.z; mp[q * 8 + 3] = v0.w;
        mp[q * 8 + 4] = v1.x; mp[q * 8 + 5] = v1.y; mp[q * 8 + 6] = v1.z; mp[q * 8 + 7] = v1.w;
    }
    barrier();
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < 256; ++c) s += m[j][c] * m[PICKS + i][c];
    a.host_scores[t * 256 + l] = s + a.unary[t * PICKS + j];
    if (l < PICKS) a.host_ids[t * PICKS + l] = a.cand[t * PICKS + l];
}
