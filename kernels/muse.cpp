// Pyroclast GPU kernels for Muse Glimmer 1.5 30B on RDNA 3 and RDNA 4 (wave32): a dense model, all of it in VRAM.
//
// d_*: a pass over 1 to 16 tokens. One matrix operand has 16 rows, so 16 tokens cost hardly more than one: the time goes into
//      reading the weights. They are multiplied as the whole numbers of the file, their scales are applied to the FP32 sums.
//      A token's result does not depend on its neighbours or on how many there are.
// p_*: prompts, many tokens, weights as f16 (gemm.h). The rest is the same for both, FP32.
//
// Weights lie in tiles of 128 rows, a tile in steps of 32 columns: what a group needs for a step is one piece of memory. It is the
// layout `gemm` calls Q8T, K4T and K6T with 128 rows and steps of 32.
#include "gemm.h"
#include "tiles.h"
#include "sample.h"

#define WIDE 6656
#define HEADS 32
#define KEYH 2                                             // heads of keys and values, each for 16 heads of queries
#define HD 128
#define VOCAB 202048
#define MID 0.0625f                                        // the middle of the feed-forward goes through f16 this much smaller
#define QKGV (HEADS * HD * 2 + KEYH * HD * 2)              // rows of queries, gates, keys, values: one matrix

// Where the sum of a token's 32 inputs lies: [step][16], so that a result lane of the matrix units finds its 8 tokens together.
#if RDNA4
DEV int slot_of(int t) { return t; }
#else
DEV int slot_of(int t) { return (t & 1) * 8 + (t >> 1); }
#endif

// ================================================================ passes: matrix times up to 16 tokens
struct MulArgs { const u8* w; const u8* s; const f16* x; const f32* sx; f32* y; f32* sy; i32 T, K, N, stride; f32 scale; i32 parts; };
#define Z4T 77                                             // 4 bits less 8, times a scale for each 32 (Q4_0): the draft model
template <int FMT> constexpr int BITS_OF = FMT == K4T || FMT == Z4T ? 4 : FMT == K6T ? 6 : 8;

// Weights 16 h + fa_col(n, 0 ..) of a block of 32 as whole numbers, exact in f16: q (8 bits), q - 8 (4 bits), q - 32 (6 bits).
template <int FMT> DEV Operand whole_numbers(const u32x4* v, u32x2 e, int h, int n) {
    f16x2 p[FA_OP / 2];
#pragma unroll
    for (int i = 0; i < FA_OP / 4; ++i) {
        const int k = FA_OP == 8 ? i + (n >> 4) * 2 : i;
        u32 c;
        f16 off;
        if constexpr (FMT == Q8T) { c = v[h][k] ^ 0x80808080u; off = (f16)1152; }
        else { c = kq_codes<BITS_OF<FMT>>(v[0][k], e.x, e.y, k, h != 0); off = FMT != K6T ? (f16)1032 : (f16)1056; }
        p[2 * i] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - off;
        p[2 * i + 1] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - off;
    }
    return __builtin_bit_cast(Operand, p);
}
// What a lane reads for one step of 32 columns: its token's inputs and its row of each of Q groups of 16 rows.
template <int FMT, int Q> struct Step { Operand x[2]; u32x4 v[Q][FMT == Q8T ? 2 : 1]; u32 sc[Q]; f16x2 sup[Q]; u32x2 e[Q]; f32x8 sx; };

// NC waves share the columns, NR waves the 128 rows of a group. Leaves the shares of the sums in `part`: [share][row][token].
// AHEAD: steps on their way while one is worked on. Few rows need many shares and much ahead, or too little is read at a time.
template <int C, int R, int Q, int AHEAD> struct Shape { static constexpr int MC = C, MR = R, MQ = Q, ROWS = R * Q * 16, DEEP = AHEAD; typedef f32 Parts[C][ROWS][16]; };
// The columns can also be cut into `parts` for as many groups (second dimension of the launch): a matrix of few rows makes too few
// groups for all compute units. Each part leaves its own result, 16 tokens apart; m_turn adds them.
template <int FMT, class S> DEV void mul16(const MulArgs& a, typename S::Parts& part) {
    constexpr int MC = S::MC, MQ = S::MQ, MROWS = S::ROWS, DEEP = S::DEEP;
    const int l = tid(), n = l & 31, r = n & 15, wave = l >> 5, c = wave % MC, h = wave / MC;
    const int steps = a.K / 32 / MC / (a.parts > 1 ? a.parts : 1), s0 = (gidy() * MC + c) * steps, row = gid() * MROWS + h * MQ * 16 + r;
    const i64 tile = (i64)(row >> 7) * (a.K >> 5) * 128 + (row & 127);
    const KParts p = kq_parts(a.w, (i64)a.N * a.K);
    const f16* x = a.x + (i64)(r < a.T ? r : a.T - 1) * a.K + fa_col(n, 0);   // rows past the last token: any numbers do
    auto load = [&](int s, Step<FMT, MQ>& o) {
        const i64 b = tile + (i64)s * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) o.x[i] = *(const Operand*)(x + s * 32 + i * 16);
        if constexpr (FMT == K4T) o.sx = *(const f32x8*)(a.sx + s * 16 + (n >> 4) * 8);
#pragma unroll
        for (int q = 0; q < MQ; ++q) {
            const i64 at = b + q * 16;
            if constexpr (FMT == Q8T) {
                o.v[q][0] = ((const u32x4*)a.w)[at * 2]; o.v[q][1] = ((const u32x4*)a.w)[at * 2 + 1];
                o.sc[q] = ((const u16*)a.s)[at];
            } else if constexpr (FMT == Z4T) {
                o.v[q][0] = ((const u32x4*)a.w)[at];
                o.sc[q] = ((const u16*)a.s)[at];
            } else {
                o.v[q][0] = ((const u32x4*)p.low)[at];
                o.sc[q] = p.sc[at];
                o.sup[q] = ((const f16x2*)p.sup)[(i64)(row + q * 16) * (a.K >> 8) + (s >> 3)];
                if constexpr (FMT == K6T) o.e[q] = ((const u32x2*)p.ext)[at];
            }
        }
    };
    f32x8 acc[MQ];
#pragma unroll
    for (int q = 0; q < MQ; ++q) acc[q] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
    Step<FMT, MQ> line[DEEP + 1];
    Step<FMT, MQ>& now = line[0];
#pragma unroll
    for (int i = 0; i < DEEP; ++i) load(i < steps ? s0 + i : s0 + steps - 1, line[i]);
#pragma unroll 1
    for (int s = s0; s < s0 + steps; ++s) {
        load(s + DEEP < s0 + steps ? s + DEEP : s0 + steps - 1, line[DEEP]);
#pragma unroll
        for (int q = 0; q < MQ; ++q) {
            const Operand w0 = whole_numbers<FMT>(now.v[q], now.e[q], 0, n), w1 = whole_numbers<FMT>(now.v[q], now.e[q], 1, n);
            f32x8 u = mmul(now.x[0], w0, none);
            if constexpr (FMT == K6T) {                    // a scale for each 16 weights
                const KScale k = kq_scale<6>(now.sc[q], now.sup[q]);
                acc[q] += u * k.a0;
                acc[q] += mmul(now.x[1], w1, none) * k.a1;
            } else {
                u = mmul(now.x[1], w1, u);
                if constexpr (FMT == K4T) {                // weight = a q - c = a (q - 8) - (c - 8 a)
                    const KScale k = kq_scale<4>(now.sc[q], now.sup[q]);
                    acc[q] += u * k.a0;
                    acc[q] -= now.sx * (k.c0 - 8.0f * k.a0);
                } else acc[q] += u * (f32)__builtin_bit_cast(f16, (u16)now.sc[q]);
            }
        }
#pragma unroll
        for (int i = 0; i < DEEP; ++i) line[i] = line[i + 1];
    }
#pragma unroll
    for (int q = 0; q < MQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) part[c][(h * MQ + q) * 16 + r][mm_token(0, n, i)] = acc[q][i];
    barrier();
}
template <class S> DEV f32 whole_sum(const typename S::Parts& part, int row, int t) {
    f32 v = part[0][row][t];
#pragma unroll
    for (int c = 1; c < S::MC; ++c) v += part[c][row][t];
    return v;
}
template <int FMT, class S, class Out> DEV void mul_all(const MulArgs& a, Out out) {
    LDS typename S::Parts part;
    mul16<FMT, S>(a, part);
    const int row0 = gid() * S::ROWS;
#pragma unroll
    for (int j = tid(); j < S::ROWS * 16; j += S::MC * S::MR * 32) {
        const int t = j & 15, r = j >> 4;
        const f32 v = whole_sum<S>(part, r, t);
        if (t < a.T && row0 + r < a.stride) out(t, row0 + r, v);
    }
}
// Measured on an RX 7900 XTX with the model's weights, for each kind of matrix. The steps (K / 32) must divide by shares times parts.
typedef Shape<4, 1, 2, 3> InQ8;                            // 128 lanes, 32 rows a group
typedef Shape<16, 1, 2, 1> InDown;                         // 512 lanes, 32 rows; 3 parts
typedef Shape<16, 1, 4, 1> InPair;                         // 512 lanes, 64 rows
typedef Shape<4, 2, 4, 1> InHead;                          // 256 lanes, 128 rows
// y: [part][16 tokens][stride], `stride` being also the number of real rows.
KERNEL WG(128) void d_mul_q8(MulArgs a) { mul_all<Q8T, InQ8>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(512) void d_mul_k4(MulArgs a) { mul_all<K4T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(512) void d_mul_k6(MulArgs a) { mul_all<K6T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
// The output head; its scores are bent into -20 .. 20.
DEV f32 bend(f32 v) { return 20.0f * __ocml_tanh_f32(v * (1.0f / 20.0f)); }
KERNEL WG(256) void d_head(MulArgs a) { mul_all<Q8T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = bend(v * a.scale); }); }
// Gate and up together: 32 rows of one, 32 of the other, and so on. silu(gate) * up goes on as the next input, with its sums.
template <int FMT> DEV void ffn(const MulArgs& a) {
    LDS InPair::Parts part;
    mul16<FMT, InPair>(a, part);
    const int l = tid(), n = l & 31, at = gid() * 32;
#pragma unroll
    for (int t = l >> 5; t < 16; t += 16) {
        const f32 g = whole_sum<InPair>(part, n, t), u = whole_sum<InPair>(part, 32 + n, t);
        const f16 v = (f16)(silu(g) * u * MID);
        const f32 sum = lane_sum<32>((f32)v);
        if (t < a.T) {
            ((f16*)a.y)[(i64)t * a.stride + at + n] = v;
            if (n == 0 && a.sy) a.sy[(at >> 5) * 16 + slot_of(t)] = sum;
        }
    }
}
KERNEL WG(512) void d_ffn1(MulArgs a) { ffn<K4T>(a); }

// ================================================================ prompts: matrix times many tokens
template <int FMT, class Out> DEV void pmul(const MulArgs& a, Out out) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gid() * 128, r0 = gidy() * 128;
    Acc<4, 4> c;
    gemm<FMT, 2, 2, 4, 4, 32>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    out(t0, r0, c);
}
template <int FMT> DEV void pmul_plain(const MulArgs& a) {
    pmul<FMT>(a, [&](int t0, int r0, const Acc<4, 4>& c) {
        gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.stride) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v * a.scale; });
    });
}
KERNEL WG(128) void p_mul_q8(MulArgs a) { pmul_plain<Q8T>(a); }
KERNEL WG(128) void p_mul_k4(MulArgs a) { pmul_plain<K4T>(a); }
KERNEL WG(128) void p_mul_k6(MulArgs a) { pmul_plain<K6T>(a); }
KERNEL WG(128) void p_ffn1(MulArgs a) {
    pmul<K4T>(a, [&](int t0, int r0, const Acc<4, 4>& c) {
        const int l = tid(), wave = l >> 5, n = l & 31, at = r0 / 2 + (wave >> 1) * 32 + (n & 15);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int q = 0; q < 2; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const i64 t = t0 + mm_token((wave & 1) * 64 + j * 16, n, i);
                    if (t < a.T) ((f16*)a.y)[t * a.stride + at + q * 16] = (f16)(silu(c.c[j][q][i]) * c.c[j][q + 2][i] * MID);
                }
    });
}

// ================================================================ the stream between the blocks
// Lane l has the 32 values from l * 32 on; the last lanes have none. The root mean square of all of them.
#define LANES (WIDE / 32)
template <class F> DEV f32 mean_square(f32 (&r)[8], F f) {
    const int l = tid();
    f32 s = 0;
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) { const f32 v = f(i); s += v * v; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += r[i];
    barrier();
    return s * (1.0f / WIDE);
}
// Tokens from the Q8_0 table in RAM, normed unless `plain`.
struct EmbedArgs { const u8* table; const u32* ids; f32* h; i32 plain; };
KERNEL WG(256) void m_embed(EmbedArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid();
    f32 v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0;
    if (l < LANES) {
        const u8* b = a.table + ((i64)a.ids[t] * LANES + l) * 34;
        const f32 sc = (f32) * (const f16*)b;
#pragma unroll
        for (int i = 0; i < 16; ++i) { const u16 q = ((const u16*)(b + 2))[i]; v[i * 2] = (f32)(i32)(i8)q * sc; v[i * 2 + 1] = (f32)(i32)(i8)(q >> 8) * sc; }
    }
    f32 k = rsqrt(mean_square(r, [&](int i) { return v[i]; }) + 1e-5f);
    if (a.plain) k = 1;
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.h[(i64)t * WIDE + l * 32 + i] = v[i] * k;
}
// Ends one half of a block and begins the next: h += norm(y) * wy; x = norm(h) * wx, with the sums of x for `mul16` (sx may be 0).
// y may be 0. `tap`: a copy of h for the draft model, whose input is TAPS of them side by side, or 0.
#define TAPS 5
struct TurnArgs { const f32* y; const f32* wy; f32* h; const f32* wx; f16* x; f32* sx; f16* tap; i32 parts; };
KERNEL WG(256) void m_turn(TurnArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid(), at = l * 32;
    f32* hp = a.h + (i64)t * WIDE + at;
    f32 h[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) h[i] = l < LANES ? hp[i] : 0.0f;
    if (a.y) {
        const f32* yp = a.y + (i64)t * WIDE + at;
        f32 y[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) y[i] = l < LANES ? yp[i] : 0.0f;
        if (l < LANES)
#pragma unroll 1
            for (int p = 1; p < a.parts; ++p)
#pragma unroll
                for (int i = 0; i < 32; ++i) y[i] += yp[(i64)p * 16 * WIDE + i];
        const f32 k = rsqrt(mean_square(r, [&](int i) { return y[i]; }) + 1e-8f);
        if (l < LANES)
#pragma unroll
            for (int i = 0; i < 32; ++i) { h[i] += y[i] * k * a.wy[at + i]; hp[i] = h[i]; }
    }
    if (a.tap && l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.tap[(i64)t * TAPS * WIDE + at + i] = (f16)h[i];
    if (!a.wx) return;
    const f32 k = rsqrt(mean_square(r, [&](int i) { return h[i]; }) + 1e-5f);
    if (l >= LANES) return;
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) { const f16 v = (f16)(h[i] * k * a.wx[at + i]); a.x[(i64)t * WIDE + at + i] = v; s += (f32)v; }
    if (a.sx) a.sx[l * 16 + slot_of(t)] = s;
}

// ================================================================ attention
// y: [token][QKGV], rows in the order queries, gates, keys, values. Keys and values are kept as f16, by position modulo `ring`:
// k [slot][key head][HD], v [slot / 4][key head][HD][slot % 4]. `turns`: turns per position of each pair, or 0 for layers without.
struct AttnArgs { const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f32* q; f32* part; f32* dots; f16* x; f32* sx; i32 pos, window, ring; };
extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);
KERNEL WG(128) void a_prep(AttnArgs a) {
    LDS f32 r[4], v[HD];
    const int g = gid(), t = gidy(), d = tid(), key = g - HEADS, pos = a.pos + t, slot = pos % a.ring;
    const f32* y = a.y + (i64)t * QKGV;
    const f32 x = y[key < 0 ? g * HD + d : 2 * HEADS * HD + key * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + 1e-5f);
    f32 o = x * k * (key < 0 ? a.wq : a.wk)[d];
    if (a.turns) {                                         // turns the pairs (2i, 2i + 1)
        v[d] = o;
        barrier();
        const double turn = (double)pos * a.turns[d >> 1];
        const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
        const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
        o = d & 1 ? v[d - 1] * sn + o * cs : o * cs - v[d + 1] * sn;
    }
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = o; return; }
    a.k[((i64)slot * KEYH + key) * HD + d] = (f16)o;
    a.v[(((i64)(slot >> 2) * KEYH + key) * HD + d) * 4 + (slot & 3)] = (f16)y[(2 * HEADS + KEYH + key) * HD + d];
}

// One workgroup per token, 8 of its heads and eighth of the keys, 16 keys at a time, softmax on the fly: `flash` of qwen4.cpp,
// where the comments are, for this model's sizes and with a window. a_sum joins the eighths.
DEV f32 lane_f32(f32 v, int lane) { return as_f32(__builtin_amdgcn_readlane(as_u32(v), lane)); }
#define FA_SPLIT 8
#define FA_W 2
#define FA_S (HD / FA_W / 16)
KERNEL WG(32 * FA_W) void a_flash(AttnArgs a) {
    LDS f32 ex[2][FA_W][32][8];
    const int g = gid() & 3, sp = gid() >> 2, t = gidy(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const int pos = a.pos + t, lo = pos + 1 > a.window ? pos + 1 - a.window : 0, base = lo & ~15, all = pos + 1 - base;
    const int span = ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = base + sp * span, nk = pos + 1 < k0 + span ? pos + 1 : k0 + span;
    const int d0 = w * (HD / FA_W);
    const i64 at = ((i64)t * FA_SPLIT + sp) * HEADS + g * 8;
    const f32* q = a.q + ((i64)t * HEADS + g * 8 + (r & 7)) * HD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));
#endif
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e) * 0.08838834764831845f;   // 1 / sqrt(HD)
    Operand qo[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const f32 v = q[s * 16 + fa_col(n, j)] * up;
            const f16 hi = (f16)v;
            qo[s][j] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
    f32x8 acc[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s) acc[s] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f32 m = -3.4e38f, sum = 0;
    // The slots of a step: key row r is position i0 + r; value group q4 starts at position i0 + fa_col(n, 4 q4). Past the end: i0.
    auto where = [&](int i0, u32& kp, u32 (&gp)[FA_OP / 4]) {
        const u32 s0 = (u32)i0 % (u32)a.ring;              // `ring` is a multiple of 16: a step never runs over its end
        kp = i0 + r < nk ? s0 + r : s0;
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = i0 + fa_col(n, q4 * 4) < nk ? s0 + fa_col(n, q4 * 4) : s0;
    };
    u32 kp = 0, gp[FA_OP / 4];
#pragma unroll
    for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = 0;
    if (k0 < nk) where(k0, kp, gp);
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        const f16* kr = a.k + ((i64)kp * KEYH + (g >> 1)) * HD + d0 + fa_col(n, 0);
        Operand ko[FA_S];
#pragma unroll
        for (int s = 0; s < FA_S; ++s) ko[s] = *(const Operand*)(kr + s * 16);
        const f16* vg[FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) vg[q4] = a.v + (((i64)(gp[q4] >> 2) * KEYH + (g >> 1)) * HD + d0 + r) * 4;
        where(i0 + 16 < nk ? i0 + 16 : i0, kp, gp);
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul(ko[s], qo[s], sc);
        f16x4 v4[FA_S][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) v4[s2][q4] = *(const f16x4*)(vg[q4] + s2 * 16 * 4);
        f32* mine = ex[st & 1][w][n];
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] *= down; mine[i] = sc[i]; }
        barrier();
        f32 s[8], mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 h = ex[st & 1][0][n][i];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][n][i];
            s[i] = h + as_f32(xmask<8>(as_u32(h)));
        }
        const bool tail = i0 + 16 > nk;
        if (tail || i0 < lo)
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk || i0 + fa_row(n, i) < lo) s[i] = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16 pv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = __ocml_exp_f32(s[i] - mn);
            ps += p;
            const f32 v = p * 16384.0f;
            const f16 hi = (f16)v;
            pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = sum * alpha + ps;
        m = mn;
        Operand po;
#if RDNA4
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = pv[j];
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f16 o = __builtin_bit_cast(f16, (u16)swap16(__builtin_bit_cast(u16, pv[i])));
            po[2 * i] = half ? o : pv[i];
            po[2 * i + 1] = half ? pv[i] : o;
        }
#endif
        f32 al[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) al[h] = lane_f32(alpha, h);
        bool same = true;
#pragma unroll
        for (int h = 0; h < 8; ++h) same = same && al[h] == 1.0f;
        if (!same)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if RDNA4
                    acc[s2][i] *= al[i];
#else
                    acc[s2][i] *= half ? al[(2 * i + 1) & 7] : al[(2 * i) & 7];
#endif
                }
        if (tail)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2)
#pragma unroll
                for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
                    const int valid = nk - (i0 + fa_col(n, q4 * 4));
#pragma unroll
                    for (int k = 0; k < 4; ++k) if (k >= valid) v4[s2][q4][k] = (f16)0;
                }
#pragma unroll
        for (int s2 = 0; s2 < FA_S; ++s2) acc[s2] = mmul(po, __builtin_bit_cast(Operand, v4[s2]), acc[s2]);
    }
    if (w == 0 && n < 8) { a.dots[(at + n) * 2] = m; a.dots[(at + n) * 2 + 1] = sum; }
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if RDNA4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 o = acc[s2][i] + as_f32(swap16(as_u32(acc[s2][i])));
            if (half == 0) a.part[(at + i) * HD + d] = o;
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) a.part[(at + 2 * i + half) * HD + d] = acc[s2][i] + acc[s2][i + 4];
#endif
    }
}
// The eighths weighed by their maxima, divided by the sum, times the gate. One workgroup per head and token.
KERNEL WG(128) void a_sum(AttnArgs a) {
    const int h = gid(), t = gidy(), d = tid();
    const i64 at = (i64)t * FA_SPLIT * HEADS + h;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < FA_SPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[(at + s * HEADS) * 2]);
    f32 sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < FA_SPLIT; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[(at + s * HEADS) * 2] - mx);
        sum += w * a.dots[(at + s * HEADS) * 2 + 1];
        o += w * a.part[(at + s * HEADS) * HD + d];
    }
    const f16 v = (f16)(o * (1.0f / 16384.0f) / sum * sigmoid(a.y[(i64)t * QKGV + (HEADS + h) * HD + d]));
    a.x[((i64)t * HEADS + h) * HD + d] = v;
    if (!a.sx) return;
    const f32 all = lane_sum<32>((f32)v);
    if ((d & 31) == 0) a.sx[(h * 4 + (d >> 5)) * 16 + slot_of(t)] = all;
}

#include "dflash.h"
