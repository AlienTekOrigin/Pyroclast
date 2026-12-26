// The DFlash 2 draft model of Qwen3.8-Flash-Next: guesses the next 7 tokens at once. Included by qwen4.cpp for NEXT; dflash.h is
// the one of Muse Glimmer, from which the attention and the choice of candidates come.
//
// It looks at what the big model had in mind at five of its blocks (y_tap): y_prep keeps keys and values made from that for the last
// tokens. A block of 8 tokens, the last real one and 7 blanks, then goes through five layers, sees those keys and all of itself, and
// gives 16 candidates for every place (y_top, y_pick) and how well each follows each of the place before (y_score).
// Nothing here can change the text, only how often a guess is right. Both ranks run it on the same bits and guess the same.
#pragma once

#define YB 16                                              // tokens of a block as the buffers lie: whole operands; the rest are zeros
#define YHEADS 32
#define YKEYS 8                                            // heads of keys and values, each for 4 heads of queries
#define YD 128
#define YG (H / 16)                                        // groups of 16 columns that share a factor
#define YTAPS 5
#define YPICKS 16
#define YEPS 1e-6f

extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);
DEV f32 y_lane(f32 v, int lane) { return as_f32(__builtin_amdgcn_readlane(as_u32(v), lane)); }

// A matrix of 8 bits for up to 16 tokens per group: y = W x. The weights lie in tiles of 256 rows, 32 columns after the other.
struct YMulArgs { const u8* w; const u8* s; const f16* x; f32* y; i32 T, K, N, stride; f32 scale; };
KERNEL WG(128) void y_mul(YMulArgs a) {
    LDS Tile<16, 256, 32> m;
    const int r0 = gid() * 256, t0 = gidy() * 16;
    Acc<1, 4> c;
    gemm<Q8T, 1, 4, 1, 4, 32>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    gemm_out<1, 1, 4>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v * a.scale; });
}
// The same for up to 16 tokens in all, cut by columns too: a group waits for memory once per 32 columns, so only many groups at once keep
// it busy. part: [part][token][N]; y_sum adds the parts.
struct YPartArgs { const u8* w; const u8* s; const f16* x; f32* part; f32* y; i32 T, K, N, len, parts; f32 scale; };
KERNEL WG(128) void y_part(YPartArgs a) {
    LDS Tile<16, 256, 32> m;
    const int r0 = gid() * 256, p = gidy(), c0 = p * a.len;
    Acc<1, 4> c;
    gemm<Q8T, 1, 4, 1, 4, 32>(m, a.w + (i64)c0 * 256, a.s + (i64)c0 * 16, a.K, r0, a.N, a.T, [&](int t) { return a.x + (i64)t * a.K + c0; }, c, a.len);
    f32* y = a.part + (i64)p * a.T * a.N;
    gemm_out<1, 1, 4>(c, [&](int t, int r, f32 v) { if (t < a.T && r0 + r < a.N) y[(i64)t * a.N + r0 + r] = v; });
}
KERNEL WG(256) void y_sum(YPartArgs a) {
    const int at = gidy() * a.N + gid() * 256 + tid();
    if (gid() * 256 + tid() >= a.N) return;
    f32 s = 0;
#pragma unroll 1
    for (int p = 0; p < a.parts; ++p) s += a.part[(i64)p * a.T * a.N + at];
    a.y[at] = s * a.scale;
}
// The mean of the four streams, small enough for f16: the size is normalized away. o: [token][YTAPS][H].
struct YTapArgs { const f32* st; f16* o; i32 which; };
KERNEL WG(H / 16) void y_tap(YTapArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.st + (i64)t * WIDE + l * 16;
    f16* o = a.o + ((i64)t * YTAPS + a.which) * H + l * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = (f16)((x[i] + x[H + i] + x[2 * H + i] + x[3 * H + i]) * (0.25f / 16.0f));
}
// The words' vectors as d_embed reads them.
struct YEmbedArgs { const u8* table; const u32* ids; f32* h; };
KERNEL WG(H / 32) void y_embed(YEmbedArgs a) {
    const int t = gid(), b = tid();
    const u8* blk = a.table + ((u64)a.ids[t] * (H / 32) + b) * WORD32;
    const f32 sc = (f32) * (const f16*)blk;
    f32* h = a.h + (i64)t * H + b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const u16 q = ((const u16*)(blk + 2))[i]; h[i * 2] = (f32)(i32)(i8)q * sc; h[i * 2 + 1] = (f32)(i32)(i8)(q >> 8) * sc; }
}
// Every token mixed with the one before it: o[t] = (dyn[t][0] + base[0]) x[t] + (dyn[t][1] + base[1]) x[t - 1], by columns.
// dyn: [token][side][tap][YG], base: [side][tap][H].
struct YConvArgs { const f16* x; const f32* dyn; const f32* base; f16* o; };
KERNEL WG(H / 16) void y_conv(YConvArgs a) {
    const int t = gid(), l = tid();
    const f32 d0 = a.dyn[(i64)t * 4 * YG + l], d1 = a.dyn[(i64)t * 4 * YG + YG + l];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int at = l * 16 + i;
        f32 v = (d0 + a.base[at]) * (f32)a.x[(i64)t * H + at];
        if (t > 0) v += (d1 + a.base[H + at]) * (f32)a.x[(i64)(t - 1) * H + at];
        a.o[(i64)t * H + at] = (f16)v;
    }
}
// h += y mixed in the same way (the other side), if there is a y; x = norm(h) * wx, also as f32 if there is an xf.
struct YTurnArgs { const f32* y; const f32* dyn; const f32* base; f32* h; const f32* wx; f16* x; f32* xf; };
KERNEL WG(H / 16) void y_turn(YTurnArgs a) {
    LDS f32 r[YG / 32];
    const int t = gid(), l = tid();
    f32 h[16], s = 0;
    f32* to = a.h + (i64)t * H + l * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) h[i] = to[i];
    if (a.y) {
        const f32 d0 = a.dyn[((i64)t * 4 + 2) * YG + l], d1 = a.dyn[((i64)t * 4 + 3) * YG + l];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int at = l * 16 + i;
            h[i] += (d0 + a.base[2 * H + at]) * a.y[(i64)t * H + at];
            if (t > 0) h[i] += (d1 + a.base[3 * H + at]) * a.y[(i64)(t - 1) * H + at];
            to[i] = h[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) s += h[i] * h[i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < YG / 32; ++i) s += r[i];
    const f32 k = rsqrt(s * (1.0f / H) + YEPS);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const f32 v = h[i] * k * a.wx[l * 16 + i];
        a.x[(i64)t * H + l * 16 + i] = (f16)v;
        if (a.xf) a.xf[(i64)t * H + l * 16 + i] = v;
    }
}
// o = silu(gate) * up / 16. y: [token][gate, up][n]
struct YGateArgs { const f32* y; f16* o; i32 n; };
KERNEL WG(256) void y_gate(YGateArgs a) {
    const int t = gidy(), at = gid() * 256 + tid();
    if (at < a.n) { const f32* y = a.y + (i64)t * 2 * a.n; a.o[(i64)t * a.n + at] = (f16)(silu(y[at]) * y[a.n + at] * 0.0625f); }
}

// y: [token][stride], `heads` heads of queries (32, or 0: tokens that are only remembered), then keys, then values. Pairs (i, i + 64)
// are turned. k: [slot][head][128]; v: [slot / 4][head][128][slot % 4]; `ring` is a multiple of 16.
struct YLookArgs { const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f16* q; f32* part; f32* dots; f16* x; i32 pos, from, end, ring, stride, heads; };
KERNEL WG(128) void y_prep(YLookArgs a) {
    LDS f32 r[4], v[YD];
    const int g = gid(), t = gidy(), d = tid(), key = g - a.heads, pos = a.pos + t, slot = pos % a.ring;
    const f32* y = a.y + (i64)t * a.stride;
    const f32 x = y[g * YD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / YD) + YEPS);
    f32 o = x * k * (key < 0 ? a.wq : a.wk)[d];
    v[d] = o;
    barrier();
    const double turn = (double)pos * a.turns[d & 63];
    const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
    const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
    o = d >= 64 ? v[d - 64] * sn + o * cs : o * cs - v[d + 64] * sn;
    if (key < 0) { a.q[((i64)t * YHEADS + g) * YD + d] = (f16)o; return; }
    a.k[((i64)slot * YKEYS + key) * YD + d] = (f16)o;
    a.v[(((i64)(slot >> 2) * YKEYS + key) * YD + d) * 4 + (slot & 3)] = (f16)y[(g + YKEYS) * YD + d];
}
// The whole block looks at positions `from` (a multiple of 16) .. end. One workgroup per key head and eighth of the keys, one wave per
// head of queries, with the block's queries as one operand. Softmax on the fly as in f_attn.
#define YSPLIT 8
KERNEL WG(128) void y_attn(YLookArgs a) {
    const int kh = gid() % YKEYS, sp = gid() / YKEYS, l = tid(), n = l & 31, r = n & 15, half = n >> 4, head = kh * 4 + (l >> 5);
    const int end = a.end, span = ((end - a.from + YSPLIT - 1) / YSPLIT + 15) & ~15, k0 = a.from + sp * span, nk = end < k0 + span ? end : k0 + span;
    Operand qo[YD / 16];
#pragma unroll
    for (int s = 0; s < YD / 16; ++s) qo[s] = *(const Operand*)(a.q + ((i64)r * YHEADS + head) * YD + s * 16 + fa_col(n, 0));
    f32x8 acc[YD / 16];
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < YD / 16; ++s) acc[s] = none;
    f32 m = -3.4e38f, sum = 0;
#pragma unroll 1
    for (int i0 = k0; i0 < nk; i0 += 16) {
        const int s0 = i0 % a.ring, kp = i0 + r < nk ? s0 + r : s0;
        const f16* kr = a.k + ((i64)kp * YKEYS + kh) * YD + fa_col(n, 0);
        f32x8 sc = none;
#pragma unroll
        for (int s = 0; s < YD / 16; ++s) sc = mmul(*(const Operand*)(kr + s * 16), qo[s], sc);
        f32 mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] = i0 + fa_row(n, i) < nk ? sc[i] * 0.08838834764831845f : -3.4e38f; mx = __builtin_fmaxf(mx, sc[i]); }
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx), alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16x8 pv;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const f32 p = __ocml_exp_f32(sc[i] - mn); ps += p; pv[i] = (f16)(p * 16384.0f); }
        sum = sum * alpha + ps + as_f32(swap16(as_u32(ps)));
        m = mn;
        const Operand po = turned(pv);
        // of the query in result place i
        f32 al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if RDNA4
            const f32 u = y_lane(alpha, i), w = y_lane(alpha, 8 + i);
#else
            const f32 u = y_lane(alpha, 2 * i), w = y_lane(alpha, 2 * i + 1);
#endif
            al[i] = half ? w : u;
        }
#pragma unroll
        for (int s = 0; s < YD / 16; ++s) {
            f16x4 v4[FA_OP / 4];
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
                const int c = fa_col(n, q4 * 4), valid = nk - (i0 + c);
                v4[q4] = *(const f16x4*)(a.v + (((i64)((valid > 0 ? s0 + c : s0) >> 2) * YKEYS + kh) * YD + s * 16 + r) * 4);
#pragma unroll
                for (int k = 0; k < 4; ++k) if (k >= valid) v4[q4][k] = (f16)0;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][i] *= al[i];
            acc[s] = mmul(po, __builtin_bit_cast(Operand, v4), acc[s]);
        }
    }
    const i64 at = ((i64)sp * YHEADS + head) * YB;
    if (half == 0) { a.dots[(at + r) * 2] = m; a.dots[(at + r) * 2 + 1] = sum; }
#pragma unroll
    for (int s = 0; s < YD / 16; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.part[(at + fa_row(n, i)) * YD + s * 16 + r] = acc[s][i];
}
KERNEL WG(128) void y_join(YLookArgs a) {
    const int h = gid(), t = gidy(), d = tid();
    f32 mx = -3.4e38f, sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < YSPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[((s * YHEADS + h) * YB + t) * 2]);
#pragma unroll
    for (int s = 0; s < YSPLIT; ++s) {
        const i64 at = (s * YHEADS + h) * YB + t;
        const f32 w = __ocml_exp_f32(a.dots[at * 2] - mx);
        sum += w * a.dots[at * 2 + 1];
        o += w * a.part[at * YD + d];
    }
    a.x[((i64)t * YHEADS + h) * YD + d] = (f16)(o * (1.0f / 16384.0f) / sum);
}

// ================================================================ the candidates
// A score and its token as one number: higher scores first, of equal ones the lower token.
DEV u64 y_key(f32 v, u32 id) { const u32 u = as_u32(v); return (u64)(u ^ ((u32)((i32)u >> 31) | 0x80000000u)) << 32 | (u32)~id; }
DEV f32 y_value(u64 k) { const u32 u = (u32)(k >> 32); return as_f32(u & 0x80000000u ? u ^ 0x80000000u : ~u); }
DEV u64 y_max(u64 a, u32 hi, u32 lo) { const u64 b = (u64)hi << 32 | lo; return a > b ? a : b; }
template <int M> DEV u64 y_max_with(u64 k) { return y_max(k, xmask<M>((u32)(k >> 32)), xmask<M>((u32)k)); }
// The 16 highest of what the 256 lanes hold, one after the other: store(place, key), called by all lanes.
template <int N, class F> DEV void y_best(u64 (&r)[2][8], const u64 (&k)[N], F store) {
    u64 last = ~0ull;
#pragma unroll 1
    for (int j = 0; j < YPICKS; ++j) {
        u64 m = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) if (k[i] < last && k[i] > m) m = k[i];
        m = y_max_with<8>(y_max_with<4>(y_max_with<2>(y_max_with<1>(m))));
        m = y_max(m, swap16((u32)(m >> 32)), swap16((u32)m));
        if ((tid() & 31) == 0) r[j & 1][tid() >> 5] = m;
        barrier();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[j & 1][i] > m) m = r[j & 1][i];
        store(j, m);
        last = m;
    }
}
// Place t of the guess (0 is the first guessed token). logits: [place][n], n a multiple of 8192; seg: [place][n / 8192][16];
// cand, unary: [place][16]; gate: [place][256]. prev, next: 256 bytes per token; prev_s, next_s: 8 factors per token. In RAM.
// host_ids: [place][16], host_scores: [place][16 of the place before][16].
struct YPickArgs { const f32* logits; u64* seg; u32* cand; f32* unary; const f32* gate; const u8* prev; const f16* prev_s; const u8* next; const f16* next_s; const u32* ids; u32* host_ids; f32* host_scores; i32 n; };
KERNEL WG(256) void y_top(YPickArgs a) {
    LDS u64 r[2][8];
    const int g = gid(), t = gidy(), l = tid();
    const f32* v = a.logits + (i64)t * a.n + g * 8192;
    u64 k[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) k[i] = y_key(v[i * 256 + l], g * 8192 + i * 256 + l);
    y_best(r, k, [&](int j, u64 m) { if (l == 0) a.seg[(t * (a.n / 8192) + g) * YPICKS + j] = m; });
}
KERNEL WG(256) void y_pick(YPickArgs a) {
    LDS u64 r[2][8];
    const int t = gid(), l = tid(), all = a.n / 8192 * YPICKS;
    u64 k[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) k[i] = i * 256 + l < all ? a.seg[t * all + i * 256 + l] : 0;
    y_best(r, k, [&](int j, u64 m) { if (l == 0) { a.cand[t * YPICKS + j] = ~(u32)m; a.unary[t * YPICKS + j] = y_value(m); } });
}
KERNEL WG(256) void y_score(YPickArgs a) {
    LDS f32 m[2 * YPICKS][256];
    const int t = gid(), l = tid(), row = l >> 3, b = l & 7, i = l >> 4, j = l & 15;
    // 32 tokens' rows, one block of 32 numbers per lane: the candidates here, then those one place before
    const bool before = row >= YPICKS;
    const u32 id = !before ? a.cand[t * YPICKS + row] : t == 0 ? a.ids[0] : a.cand[(t - 1) * YPICKS + row - YPICKS];
    const u32x4* w = (const u32x4*)((before ? a.prev : a.next) + (i64)id * 256 + b * 32);
    const u32x4 w0 = w[0], w1 = w[1];
    const f32 sc = (f32)(before ? a.prev_s : a.next_s)[(i64)id * 8 + b];
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const u32 q = (c < 16 ? w0 : w1)[(c & 15) >> 2];
        const f32 v = (f32)(i32)(i8)(q >> ((c & 3) * 8)) * sc;
        m[row][b * 32 + c] = before ? v * a.gate[(i64)t * 256 + b * 32 + c] : v;
    }
    barrier();
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < 256; ++c) s += m[j][c] * m[YPICKS + i][c];
    a.host_scores[t * 256 + l] = s + a.unary[t * YPICKS + j];
    if (l < YPICKS) a.host_ids[t * YPICKS + l] = a.cand[t * YPICKS + l];
}
