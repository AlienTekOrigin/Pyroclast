// Pyroclast GPU kernels for DeepSeek V4.1 Flash on RDNA 2, 3 and 4 (wave32).
//
// Decode kernels (d_*) run 1 to 6 tokens, FP32 throughout, and are queued whole tokens ahead of the GPU. Prompt kernels (p_*) take
// thousands: large matrices on the matrix units with FP16 inputs, everything else as in decode.
//
// The model rounds four things on purpose, in training as well: the keys of its window and the attention's result (FP8), the keys that
// reach further back and the numbers that search among them (FP4). Those are part of the model and are done here to the bit; that its
// makers' own code also rounds the input of every matrix to FP8 only saves them time, so here it is not done.
#define IQ
#define RAW
#include "gemm.h"
#include "sample.h"
#include "tiles.h"
#define ROWS_AHEAD                                         // see mulv.h
#include "mulv.h"

static constexpr int H = 5120, STREAMS = 4, WIDE = 20480, MIXES = 24;
static constexpr int HEADS = 64, HD = 512, ROT = 64, QR = 1280;   // attention: heads, their width, how much of it turns with the position, the squeezed query
static constexpr int WIN = 128;                                              // the window
static constexpr int PICKS = 512, BLOCKS2 = 2048;                            // positions further back that a token attends to; blocks of 8 that later layers may choose from
static constexpr int IH = 32, ID = 128;                                      // the search: heads, width
static constexpr int EXPERTS = 384, KX = 6, XM = 2304;
static constexpr f32 EPS = 1e-20f;
extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);

// ================================================================ rounding that belongs to the model
// To the nearest number of 4 bits exponent and 3 bits mantissa (E4M3), ties to even; |x| <= 448.
DEV f32 e4m3(f32 x) {
    const u32 e = as_u32(x) >> 23 & 255u, k = e > 121u ? e : 121u;            // below 2^-6 the steps stay the same
    const f32 ulp = as_f32((k - 3u) << 23);
    return __builtin_rintf(x * as_f32((257u - k) << 23)) * ulp;            // times 1 / ulp, which is exact: ulp is a power of two
}
DEV f32 clampf(f32 x, f32 m) { return x < -m ? -m : x > m ? m : x; }
// The smallest power of two that is not below x > 0.
DEV f32 pow2_up(f32 x) { const u32 u = as_u32(x); return as_f32(((u >> 23) + ((u & 0x7FFFFFu) != 0)) << 23); }
DEV f32 absmax(f32 a, f32 x) { const f32 v = __builtin_fabsf(x); return v > a ? v : a; }
template <int MASK> DEV f32 other_max(f32 v) { const f32 o = as_f32(xmask<MASK>(as_u32(v))); return o > v ? o : v; }
// FP8 with one power of two for 32 values, whose largest size is amax.
DEV f32 fp8_step(f32 amax) { return pow2_up((amax > 1e-4f ? amax : 1e-4f) / 448.0f); }
DEV f32 fp8(f32 x, f32 s) { return e4m3(clampf(x * as_f32(0x7F000000u - as_u32(s)), 448.0f)) * s; }   // s: a power of two, so 1 / s is exact
// FP4: the sizes 0, 0.5, 1, 1.5, 2, 3, 4, 6 as codes 0 to 7, bit 3 is the sign; ties to even.
DEV u32 fp4_code(f32 x) {
    const f32 a = __builtin_fabsf(x);
    const u32 c = a < 2.0f ? (u32)__builtin_rintf(a * 2.0f) : a < 4.0f ? (u32)__builtin_rintf(a) + 2u : a < 6.0f ? (u32)__builtin_rintf(a * 0.5f) + 4u : 7u;
    return c | (as_u32(x) >> 31) << 3;
}
// Twice the value of four codes (one per byte of c, the sign in bit 3) as signed bytes.
DEV u32 fp4_bytes(u32 c) {
    const u32 s = c & 0x07070707u, v = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, s);
    const u32 neg = (c & (s + 0x07070707u)) >> 3 & 0x01010101u;              // not for a zero: its carry would reach the next byte
    return (v ^ ((neg << 8) - neg)) + neg;
}
// The size of four FP4 codes' scale: E4M3 without a sign.
DEV f32 e4m3_value(u32 b) {
    const u32 a = b & 127u;
    const f32 hi = as_f32((a << 20) + 0x3C000000u), lo = (f32)a * (1.0f / 512.0f);
    return a < 8u ? lo : hi;
}
DEV u32 e4m3_code(f32 v) { return v < 0.015625f ? (u32)(v * 512.0f) : (as_u32(v) - 0x3C000000u) >> 20; }

// The sums over the 32 lanes of 32 numbers at once: lane i gets that of v[i]. 31 moves instead of 160.
DEV f32 sums32(f32 (&v)[32]) {
    const u32 l = tid() & 31u;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const f32 a = v[i], b = v[16 + i]; v[i] = (l & 16 ? b : a) + as_f32(swap16(as_u32(l & 16 ? a : b))); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { const f32 a = v[i], b = v[8 + i]; v[i] = (l & 8 ? b : a) + as_f32(xmask<8>(as_u32(l & 8 ? a : b))); }
#pragma unroll
    for (int i = 0; i < 4; ++i) { const f32 a = v[i], b = v[4 + i]; v[i] = (l & 4 ? b : a) + as_f32(xmask<4>(as_u32(l & 4 ? a : b))); }
#pragma unroll
    for (int i = 0; i < 2; ++i) { const f32 a = v[i], b = v[2 + i]; v[i] = (l & 2 ? b : a) + as_f32(xmask<2>(as_u32(l & 2 ? a : b))); }
    const f32 a = v[0], b = v[1];
    return (l & 1 ? b : a) + as_f32(xmask<1>(as_u32(l & 1 ? a : b)));
}
DEV f32 lane_f32(f32 v, int lane) { return as_f32(__builtin_amdgcn_readlane(as_u32(v), lane)); }

// How far pair i turns at a position; `turns` in turns per position.
struct Turn { f32 c, s; };
DEV Turn turn_of(const double* turns, int i, int pos) {
    const double turn = (double)pos * turns[i];
    const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
    return {__ocml_cos_f32(angle), __ocml_sin_f32(angle)};
}
DEV void rotate(f32& a, f32& b, Turn t) { const f32 x = a * t.c - b * t.s, y = a * t.s + b * t.c; a = x; b = y; }

#ifdef MORE
// These kernels, built once more, are for all files but the first one. There a matrix, the words and the rows of the table may have any
// of the common formats. A matrix' address is a multiple of 256: if it does not have a usual format for its place, the lower bits have the
// number of its format, and it lies as any.h wants it. The words' address and that of the table's results have the format in the same way.
static constexpr int ALL_WORDS = 129280, A_F8 = 43;
DEV bool is_tagged(const void* w) { return ((u64)w & 255u) != 0; }
DEV AnyM tagged(const u8* w) { const int f = (int)((u64)w & 255u); return {w - f, f}; }
// Calls mul(format, weights, rows, at_row) for such a matrix, and undoes the factor of bf16.
template <bool TWO, class RowAt, class Mul> DEV void any_matrix(const u8* w, int K, int r0, i64 rows, Acc<4, 4>& c, RowAt at, Mul mul) {
    const AnyM a = tagged(w);
    if (a.f == A_BF16) {
        mul(FormatOf<BFW>{}, a.w, (int)(TWO ? 2 * rows : rows), at);
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) c.c[j][i] = c.c[j][i] * 0.0625f;
        return;
    }
    const AnyM b = {TWO ? a.w + any_size(a.f, rows * K) : a.w, a.f};
    mul(FormatOf<ANYT>{}, a.w, (int)rows, AnyRows<TWO, false>{a, b, rows, K, r0});
}
// `gemm` with such a matrix of `rows` rows, with TWO with gate and up, which lie one after the other. bf16 keeps its smallest numbers.
// With two tiles in `m` it is `gemm_roles`.
template <bool TWO, int TW, int NW, class RowAt, int KS, class XRow> DEV void gemm_any(Tile<TW * 64, NW * 64, KS>& m, const u8* w, int K, int r0, i64 rows, int cnt, XRow x, Acc<4, 4>& c, RowAt at) {
    any_matrix<TWO>(w, K, r0, rows, c, at, [&](auto f, const u8* w, int rows, auto at) { gemm<decltype(f)::FMT, TW, NW, 4, 4, KS>(m, w, 0, K, r0, rows, cnt, x, c, 0, at); });
}
template <bool TWO, int TW, int NW, class RowAt, int KS, class XRow> DEV void gemm_any(Tile<TW * 64, NW * 64, KS> (&m)[2], const u8* w, int K, int r0, i64 rows, int cnt, XRow x, Acc<4, 4>& c, RowAt at) {
    any_matrix<TWO>(w, K, r0, rows, c, at, [&](auto f, const u8* w, int rows, auto at) { gemm_roles<decltype(f)::FMT, TW, NW, 4, 4, KS>(m, w, 0, K, r0, rows, cnt, x, c, at); });
}
#endif

// ================================================================ the four residual streams
// A token's words: from the page-locked Q8_0 table in host memory (34 bytes per 32 values). They enter all four streams alike.
struct EmbedArgs { const u8* table; const u32* ids; f32* u; };
KERNEL WG(160) void d_embed(EmbedArgs a) {
    const int t = gid(), b = tid();
#ifdef MORE
    if (is_tagged(a.table)) {
        const AnyWord w = any_word(a.table, a.ids[t], b, ALL_WORDS, H);
#pragma unroll
        for (int i = 0; i < 32; ++i) a.u[(i64)t * H + b * 32 + i] = w.v[i];
        return;
    }
#endif
    const u16* blk = (const u16*)(a.table + ((u64)a.ids[t] * (H / 32) + b) * 34);
    const f32 sc = (f32) * (const f16*)blk;
    f32* u = a.u + (i64)t * H + b * 32;
    u16 q[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = blk[1 + i];
#pragma unroll
    for (int i = 0; i < 16; ++i) { u[i * 2] = (f32)(i32)(i8)q[i] * sc; u[i * 2 + 1] = (f32)(i32)(i8)(q[i] >> 8) * sc; }
}
// Every half layer (attention or experts) looks at the streams once and gets from it, by `fn`: how much of each stream the half layer
// AFTER it takes in, how much of its own result each stream takes, and how the streams mix. mix[t] = in[4], out[4], from [4] to [4].
// First of two launches: applies the last half layer's result, and sums what the next one's numbers are made of, 256 columns per group.
#define PARTS (H / 256)
struct WideArgs { f32* st; const f32* u; const f32* mix; const f32* fn; f32* x; f32* part; i32 how, t; }; // how: 0 = apply u; 1 = u is a word, the streams begin; 2 = the streams are up to date
// Column h of token t, whose numbers `fn` are in w; its share of the sums goes to v.
template <class Mix> DEV void wide(const WideArgs& a, int t, int h, const f32 (&w)[MIXES][STREAMS], Mix mx, f32 (&v)[32]) {
    f32* st = a.st + (i64)t * WIDE + h;
    f32 s[STREAMS], m[MIXES], u = 0;
    if (a.how != 1)
#pragma unroll
        for (int j = 0; j < STREAMS; ++j) s[j] = st[j * H];
    if (a.how != 2) u = a.u[(i64)t * H + h];
#pragma unroll
    for (int r = 0; r < MIXES; ++r) m[r] = mx[r];
    if (a.how == 1)
#pragma unroll
        for (int j = 0; j < STREAMS; ++j) st[j * H] = s[j] = u;
    else if (a.how == 0) {
        f32 n[STREAMS];
#pragma unroll
        for (int k = 0; k < STREAMS; ++k) n[k] = m[4 + k] * u + (m[8 + k] * s[0] + m[12 + k] * s[1]) + (m[16 + k] * s[2] + m[20 + k] * s[3]);
#pragma unroll
        for (int k = 0; k < STREAMS; ++k) st[k * H] = s[k] = n[k];
    }
    const f32 x = a.how == 1 ? u : (m[0] * s[0] + m[1] * s[1]) + (m[2] * s[2] + m[3] * s[3]);
    if (a.x) a.x[(i64)t * H + h] = x;
#pragma unroll
    for (int r = 0; r < 32; ++r) v[r] = 0;
    if (a.fn)
#pragma unroll
        for (int r = 0; r < MIXES; ++r) v[r] = (w[r][0] * s[0] + w[r][1] * s[1]) + (w[r][2] * s[2] + w[r][3] * s[3]);
    v[24] = (s[0] * s[0] + s[1] * s[1]) + (s[2] * s[2] + s[3] * s[3]);
    v[25] = x * x;
}
DEV void wide_fn(const WideArgs& a, int h, f32 (&w)[MIXES][STREAMS]) {
    if (a.fn)
#pragma unroll
        for (int r = 0; r < MIXES; ++r)
#pragma unroll
            for (int j = 0; j < STREAMS; ++j) w[r][j] = a.fn[(i64)r * WIDE + j * H + h];
}
KERNEL WG(256) void d_wide(WideArgs a) {
    LDS f32 sums[8][32];
    const int l = tid(), t = gidy(), h = gid() * 256 + l;
    f32 w[MIXES][STREAMS], v[32];
    wide_fn(a, h, w);
    wide(a, t, h, w, a.mix + t * MIXES, v);
    if (!a.part) return;
    sums[l >> 5][l & 31] = sums32(v);
    barrier();
    if (l >= 32) return;
    f32 z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) z += sums[i][l];
    a.part[((i64)t * PARTS + gid()) * 32 + l] = z;
}
// What no kernel writes while this one runs can be read once per wave instead of once per lane.
typedef const u32 __attribute__((address_space(4))) once_u32;
typedef const f32 __attribute__((address_space(4))) once_f32;
// The same for up to 16 of a prompt's tokens per group: `fn` is by far the most of what is read, and stays in registers here.
KERNEL WG(256) void p_wide(WideArgs a) {
    constexpr int TT = 16;
    LDS f32 sums[TT][8][32];
    const int l = tid(), t0 = gidy() * TT, h = gid() * 256 + l;
    f32 w[MIXES][STREAMS];
    wide_fn(a, h, w);
#pragma unroll 1
    for (int i = 0; i < TT && t0 + i < a.t; ++i) {
        f32 v[32];
        wide(a, t0 + i, h, w, (once_f32*)(u64)(a.mix + (t0 + i) * MIXES), v);
        sums[i][l >> 5][l & 31] = sums32(v);
    }
    barrier();
#pragma unroll
    for (int q = l; q < TT * 32; q += 256) {
        const int t = t0 + (q >> 5);
        if (t >= a.t) continue;
        f32 z = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) z += sums[q >> 5][i][q & 31];
        a.part[((i64)t * PARTS + gid()) * 32 + (q & 31)] = z;
    }
}
// Second launch, one group per token: the numbers for the next half layer, and its input, normalized.
struct FinArgs { const f32* part; const f32* scale; const f32* base; f32* mix; f32* x; const f32* norm; void* y; };
template <class Y> DEV void fin(const FinArgs& a) {
    LDS f32 all[32];
    const int l = tid(), t = gid();
    f32 x[PARTS], n[PARTS];
#pragma unroll
    for (int i = 0; i < PARTS; ++i) { x[i] = a.x[(i64)t * H + i * 256 + l]; n[i] = a.norm[i * 256 + l]; }
    if (l < 32) {
        f32 p[PARTS], z = 0;
#pragma unroll
        for (int i = 0; i < PARTS; ++i) p[i] = a.part[((i64)t * PARTS + i) * 32 + l];
#pragma unroll
        for (int i = 0; i < PARTS; ++i) z += p[i];
        all[l] = z;
    }
    barrier();
    const f32 rx = rsqrt(all[25] * (1.0f / H) + EPS);
#pragma unroll
    for (int i = 0; i < PARTS; ++i) ((Y*)a.y)[(i64)t * H + i * 256 + l] = (Y)(x[i] * rx * n[i]);
    if (l >= 32 || !a.scale) return;
    // lanes 0 to 15: from stream lane / 4 to stream lane % 4; 16 to 19: in; 20 to 23: out
    const int r = l < 16 ? 8 + l : l < 24 ? l - 16 : 0;
    const f32 v = all[r] * rsqrt(all[24] * (1.0f / WIDE) + EPS) * a.scale[l < 16 ? 2 : l < 20 ? 0 : 1] + a.base[r];
    f32 c = v;
    c = other_max<1>(c); c = other_max<2>(c);
    c = __ocml_exp_f32(v - c);
    c = c / lane_sum<4>(c) + 1e-6f;
    auto down = [&](f32 q) { q += as_f32(xmask<4>(as_u32(q))); q += as_f32(xmask<8>(as_u32(q))); return q; };
    c = c / (down(c) + 1e-6f);
#pragma unroll 1
    for (int i = 0; i < 19; ++i) { c = c / (lane_sum<4>(c) + 1e-6f); c = c / (down(c) + 1e-6f); }
    if (l < 16) a.mix[t * MIXES + r] = c;
    else if (l < 24) a.mix[t * MIXES + r] = l < 20 ? sigmoid(v) + 1e-6f : 2.0f * sigmoid(v);
}
KERNEL WG(256) void d_fin(FinArgs a) { fin<f32>(a); }
KERNEL WG(256) void p_fin(FinArgs a) { fin<f16>(a); }

// The table of word groups: kv = four keys, one for each stream, and one value. How well a stream fits its key says how much of the
// value it takes. `on`: tokens of pictures take nothing. The last half layer's result is applied here (how as for d_wide).
struct EngramArgs { f32* st; const f32* u; const f32* mix; const f32* kv; const f32* gate; const u32* on; i32 how, pad; };
KERNEL WG(256) void d_engram(EngramArgs a) {
    LDS f32 sums[8][32];
    const int l = tid(), t = gid();
    f32* st = a.st + (i64)t * WIDE;
    const f32* kv = a.kv + (i64)t * 5 * H;
    const f32* mx = a.mix + t * MIXES;
    f32 s[STREAMS][PARTS], u[PARTS], m[MIXES];
#pragma unroll
    for (int j = 0; j < STREAMS; ++j)
#pragma unroll
        for (int i = 0; i < PARTS; ++i) s[j][i] = st[j * H + i * 256 + l];
    if (a.how == 0) {
#pragma unroll
        for (int i = 0; i < PARTS; ++i) u[i] = a.u[(i64)t * H + i * 256 + l];
#pragma unroll
        for (int r = 0; r < MIXES; ++r) m[r] = mx[r];
#pragma unroll
        for (int i = 0; i < PARTS; ++i) {
            f32 n[STREAMS];
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) n[k] = m[4 + k] * u[i] + (m[8 + k] * s[0][i] + m[12 + k] * s[1][i]) + (m[16 + k] * s[2][i] + m[20 + k] * s[3][i]);
#pragma unroll
            for (int k = 0; k < STREAMS; ++k) s[k][i] = n[k];
        }
    }
    f32 v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0;
#pragma unroll
    for (int j = 0; j < STREAMS; ++j) {
        f32 k[PARTS], g[PARTS], d = 0, hh = 0, kk = 0;
#pragma unroll
        for (int i = 0; i < PARTS; ++i) { k[i] = kv[j * H + i * 256 + l]; g[i] = a.gate[j * H + i * 256 + l]; }
#pragma unroll
        for (int i = 0; i < PARTS; ++i) { d += s[j][i] * g[i] * k[i]; hh += s[j][i] * s[j][i]; kk += k[i] * k[i]; }
        v[j] = d; v[4 + j] = hh; v[8 + j] = kk;
    }
    sums[l >> 5][l & 31] = sums32(v);
    barrier();
    f32 z[12];
#pragma unroll
    for (int r = 0; r < 12; ++r) {
        z[r] = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) z[r] += sums[i][r];
    }
    f32 x[PARTS];
#pragma unroll
    for (int i = 0; i < PARTS; ++i) x[i] = kv[4 * H + i * 256 + l];
    const bool on = !a.on || a.on[t];
#pragma unroll
    for (int j = 0; j < STREAMS; ++j) {
        const f32 d = z[j] * (rsqrt(z[4 + j] * (1.0f / H) + EPS) * rsqrt(z[8 + j] * (1.0f / H) + EPS)) * 0.013975424859373686f; // 5120^-0.5
        const f32 b = __builtin_fabsf(d), r = __builtin_sqrtf(b > 1e-6f ? b : 1e-6f), g = on ? sigmoid(d < 0 ? -r : r) : 0.0f;
#pragma unroll
        for (int i = 0; i < PARTS; ++i) st[j * H + i * 256 + l] = s[j][i] + g * x[i];
    }
}
// 24 rows of that table as the file has them (IQ4_NL: 18 bytes per 32 numbers), one after the other, from host memory.
struct NearArgs { const u8* rows; void* y; };
DEV f32 nl(u32 c) { c &= 15; return (f32)(i32)(i8)((c < 8 ? 0xF6EADDCFBFAD9881ull : 0x7159453526190D01ull) >> ((c & 7) * 8)); }
#ifdef MORE
// Bytes of a row, 256 numbers.
DEV constexpr int near_size(int f) { return f == A_Q5K || f == A_Q50 ? 176 : f == A_Q6K ? 210 : f == A_F8 ? 256 : f == A_Q80 ? 272 : f == A_F16 || f == A_BF16 ? 512 : f == A_Q41 ? 160 : f == A_Q51 ? 192 : f == A_Q2K ? 84 : f == A_Q3K ? 110 : 144; }
// Numbers 32c .. 32c + 31 of the row at p, in any format that a table may have.
DEV void near_any(const u8* p, int f, int c, f32 (&y)[32]) {
    if (f == A_F8) {
        const u16* q = (const u16*)(p + c * 32);
        u16 v[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = q[i];
#pragma unroll
        for (int i = 0; i < 32; ++i) { const u32 b = (u32)v[i >> 1] >> (i & 1) * 8 & 255u; const f32 z = e4m3_value(b); y[i] = b & 128u ? -z : z; }
        return;
    }
    if (f == A_Q2K || f == A_Q3K) {
        const Raw r = f == A_Q2K ? raw_block<7>(p, c) : raw_block<8>(p, c);
#pragma unroll
        for (int i = 0; i < 32; ++i) y[i] = __builtin_fmaf((f32)(i32)(i8)(r.g.w[i >> 2] >> (i & 3) * 8), r.s[i >> 4], -r.o[i >> 4]);
        return;
    }
    if (f == A_Q4K || f == A_Q5K || f == A_Q6K) {                            // as in the file: see `read` in src/qwen4/kq.rs
        const bool six = f == A_Q6K;
        const u16* lo = (const u16*)(p + (six ? (c >> 2) * 64 + (c & 1) * 32 : (f == A_Q5K ? 48 : 16) + (c >> 1) * 32));
        const u16* up = (const u16*)(p + (six ? 128 + (c >> 2) * 32 : 16));
        const int s0 = six ? (c >> 1 & 1) * 4 : (c & 1) * 4, s1 = six ? (c & 3) * 2 : c, m1 = six ? 3 : f == A_Q5K ? 1 : 0;
        u16 l[16], h[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) { l[i] = lo[i]; h[i] = up[i]; }
        f32 a0, a1, o;
        if (six) {
            const f32 d = (f32) * (const f16*)(p + 208);
            const u32 sc = *(const u16*)(p + 192 + c * 2);
            a0 = d * (f32)(i32)(i8)sc; a1 = d * (f32)(i32)(i8)(sc >> 8); o = 0;
        } else {
            const u8* s = p + 4;
            const int j = c & 3;
            const u32 x = s[j], z = s[j + 4], w = s[j + 8];
            const u32 sc = c < 4 ? x & 63u : (w & 15u) | x >> 6 << 4, low = c < 4 ? z & 63u : w >> 4 | z >> 6 << 4;
            a0 = a1 = (f32)((const f16*)p)[0] * (f32)sc; o = (f32)((const f16*)p)[1] * (f32)low;
        }
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int q = (int)((u32)l[i >> 1] >> (i & 1) * 8 >> s0 & 15u) + ((int)((u32)h[i >> 1] >> (i & 1) * 8 >> s1) & m1) * 16 - (six ? 32 : 0);
            y[i] = __builtin_fmaf((f32)q, i < 16 ? a0 : a1, -o);
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) { const f32x4 v = any_table(p, f, c * 32 + i * 4); y[i * 4] = v.x; y[i * 4 + 1] = v.y; y[i * 4 + 2] = v.z; y[i * 4 + 3] = v.w; }
}
#endif
template <class Y> DEV void near_rows(const NearArgs& a) {
    const int t = gid(), b = tid();
#ifdef MORE
    if (const int f = (int)((u64)a.y & 255u)) {
        f32 v[32];
        near_any(a.rows + ((i64)t * 24 + (b >> 3)) * near_size(f), f, b & 7, v);
        Y* y = (Y*)((u8*)a.y - f) + (i64)t * 6144 + b * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) y[i] = (Y)v[i];
        return;
    }
#endif
    const u16* p = (const u16*)(a.rows + ((i64)t * 192 + b) * 18);
    const f32 sc = (f32) * (const f16*)p;
    u16 q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = p[1 + i];
    Y* y = (Y*)a.y + (i64)t * 6144 + b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u32 c = (u32)q[i >> 1] >> (i & 1) * 8;
        y[i] = (Y)(nl(c) * sc); y[16 + i] = (Y)(nl(c >> 4) * sc);
    }
}
KERNEL WG(192) void d_near(NearArgs a) { near_rows<f32>(a); }
KERNEL WG(192) void p_near(NearArgs a) { near_rows<f16>(a); }

// ================================================================ matrices
#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6)
// Rows of a matrix that lie one after the other: 8 bits with their scales behind all of them, bf16 as in the file, or Q5_K (see kq.rs).
// Results lie `stride` numbers apart per token and begin at `at`.
struct Part { const u8* w; i32 n, at; };
template <int FMT, int K> DEV Row part_row(const u8* w, i64 n, i64 r) {
    if constexpr (FMT == Q8) return Row{w + r * K, w + n * K + r * (K / 16)};
    else if constexpr (FMT == BF16P) return Row{w + r * K * 2, 0};
    else { const KParts p = kq_parts(w, n * K); return Row{p.low + r * (K / 2), (const u8*)p.sc + r * (K / 16), p.sup + r * (K / 64), (const u8*)p.ext + r * (K / 8)}; }
}
// What attention needs of its input: the squeezed query and the window's key (8 bits), then the rows that only some layers have (bf16):
// the compressor's and the search's weights.
struct InArgs { Part a, b; const f32* x; f32* y; i32 stride, pad; };
template <int FMT, int T, int K, int LPR, int NW, int RW> DEV void part_mul(const Part& p, int g, const f32* x, f32* y, i64 stride) {
    constexpr int PER = 32 / LPR, R = RW * PER;
    const i64 r0 = (i64)g * R;
    mulv<FMT, T, LPR, NW, RW>(x, K, [&](int q) { const i64 r = r0 + q; return part_row<FMT, K>(p.w, p.n, r < p.n ? r : p.n - 1); }, [&](auto sum) {
#pragma unroll
        for (int j = tid(); j < R * T; j += NW * 32) if (r0 + j / T < p.n) y[(i64)(j % T) * stride + p.at + r0 + j / T] = sum(j / T, j % T);
    });
}
#ifdef MORE
template <int T, int K, int LPR, int NW> DEV void any_mul(const Part& p, int g, const f32* x, f32* y, i64 stride) {
    constexpr int R = 4 * (32 / LPR);                                        // the matrices' rows are a multiple of this
    const AnyM m = tagged(p.w);
    const i64 r0 = (i64)g * R;
    mulv_any<T, LPR, NW, 4, false>(x, K, m, m, p.n, r0, [&](auto sum) {
#pragma unroll
        for (int j = tid(); j < R * T; j += NW * 32) y[(i64)(j % T) * stride + p.at + r0 + j / T] = sum(j / T, j % T);
    });
}
#endif
template <int T> DEV void in(const InArgs& a) {
    const int g = gid(), n = (a.a.n + 3) / 4;
#ifdef MORE
    if (is_tagged(g < n ? a.a.w : a.b.w)) { any_mul<T, H, 32, 5>(g < n ? a.a : a.b, g < n ? g : g - n, a.x, a.y, a.stride); return; }
#endif
    if (g < n) part_mul<Q8, T, H, 32, 5, 4>(a.a, g, a.x, a.y, a.stride);
    else part_mul<BF16P, T, H, 32, 5, 4>(a.b, g - n, a.x, a.y, a.stride);
}
// The query of attention (Q5_K) and that of the search (bf16) from the squeezed one.
template <int T> DEV void qb(const InArgs& a) {
    const int g = gid(), n = (a.a.n + 15) / 16;
#ifdef MORE
    if (is_tagged(g < n ? a.a.w : a.b.w)) { any_mul<T, QR, 8, 5>(g < n ? a.a : a.b, g < n ? g : g - n, a.x, a.y, a.stride); return; }
#endif
    if (g < n) part_mul<KR5, T, QR, 8, 5, 4>(a.a, g, a.x, a.y, a.stride);
    else part_mul<BF16P, T, QR, 8, 5, 4>(a.b, g - n, a.x, a.y, a.stride);
}
// Attention's result, squeezed: eight times 1024 rows, each for the eighth of the heads.
struct MulArgs { const u8* w; const f32* x; f32* y; i32 n, stride; };
template <int T> DEV void outa(const MulArgs& a) {
    const i64 r0 = (i64)gid() * 4;
#ifdef MORE
    if (is_tagged(a.w)) {
        const AnyM m = tagged(a.w);
        mulv_any<T, 32, 4, 4, false>(a.x + (r0 >> 10) * 4096, HEADS * HD, m, m, a.n, r0, [&](auto sum) {
            const int j = tid();
            if (j < 4 * T) a.y[(i64)(j % T) * a.stride + r0 + j / T] = sum(j / T, j % T);
        });
        return;
    }
#endif
    mulv<KR5, T, 32, 4, 4>(a.x + (r0 >> 10) * 4096, HEADS * HD, [&](int q) { return part_row<KR5, 4096>(a.w, a.n, r0 + q); }, [&](auto sum) {
        const int j = tid();
        if (j < 4 * T) a.y[(i64)(j % T) * a.stride + r0 + j / T] = sum(j / T, j % T);
    });
}
template <int T, int NW> DEV void rows5(const MulArgs& a) {
    constexpr int K = NW * 1024;
    const i64 r0 = (i64)gid() * 4;
#ifdef MORE
    if (is_tagged(a.w)) {
        const AnyM m = tagged(a.w);
        mulv_any<T, 32, NW, 4, false>(a.x, K, m, m, a.n, r0, [&](auto sum) {
            const int j = tid();
            if (j < 4 * T) a.y[(i64)(j % T) * a.stride + r0 + j / T] = sum(j / T, j % T);
        });
        return;
    }
#endif
    mulv<KR5, T, 32, NW, 4>(a.x, K, [&](int q) { return part_row<KR5, K>(a.w, a.n, r0 + q); }, [&](auto sum) {
        const int j = tid();
        if (j < 4 * T) a.y[(i64)(j % T) * a.stride + r0 + j / T] = sum(j / T, j % T);
    });
}
// The experts' gate (bf16), then the first layer of the expert that every token uses: gate and up side by side (Q5_K).
DEV f32 meet(f32 g, f32 u) { return silu(g < 10.0f ? g : 10.0f) * clampf(u, 10.0f); }
struct GateArgs { const u8* gate; const u8* w; const f32* x; f32* logits; f32* mid; };
template <int T> DEV void gates(const GateArgs& a) {
    const int g = gid();
#ifdef MORE
    if (g < EXPERTS / 4 && is_tagged(a.gate)) { any_mul<T, H, 32, 5>(Part{a.gate, EXPERTS, 0}, g, a.x, a.logits, EXPERTS); return; }
    if (g >= EXPERTS / 4 && is_tagged(a.w)) {                                // gate and up are two matrices, one after the other
        const AnyM m = tagged(a.w), up = {m.w + any_size(m.f, (i64)XM * H), m.f};
        const i64 r0 = (i64)(g - EXPERTS / 4) * 2;
        mulv_any<T, 32, 5, 4, true>(a.x, H, m, up, XM, r0, [&](auto sum) {
            const int j = tid();
            if (j < 2 * T) a.mid[(i64)(j % T) * XM + r0 + j / T] = meet(sum(j / T, j % T), sum(j / T + 2, j % T));
        });
        return;
    }
#endif
    if (g < EXPERTS / 4) { part_mul<BF16P, T, H, 32, 5, 4>(Part{a.gate, EXPERTS, 0}, g, a.x, a.logits, EXPERTS); return; }
    const i64 r0 = (i64)(g - EXPERTS / 4) * 2;
    mulv<KR5, T, 32, 5, 4>(a.x, H, [&](int q) { return part_row<KR5, H>(a.w, 2 * XM, (q & 1 ? XM : 0) + r0 + (q >> 1)); }, [&](auto sum) {
        const int j = tid();
        if (j < 2 * T) a.mid[(i64)(j % T) * XM + r0 + j / T] = meet(sum(j / T * 2, j % T), sum(j / T * 2 + 1, j % T));
    });
}
#define MULS(T)                                                            \
    KERNEL WG(160) void d_in_t##T(InArgs a) { in<T>(a); }                  \
    KERNEL WG(160) void d_qb_t##T(InArgs a) { qb<T>(a); }                  \
    KERNEL WG(128) void d_outa_t##T(MulArgs a) { outa<T>(a); }             \
    KERNEL WG(256) void d_mul_8192_t##T(MulArgs a) { rows5<T, 8>(a); }     \
    KERNEL WG(160) void d_mul_5120_t##T(MulArgs a) { rows5<T, 5>(a); }     \
    KERNEL WG(192) void d_mul_6144_t##T(MulArgs a) { rows5<T, 6>(a); }     \
    KERNEL WG(160) void d_gates_t##T(GateArgs a) { gates<T>(a); }
PER_T(MULS)
// The same for prompts: x is f16, results lie `stride` numbers apart per token. `rows`: see GemmArgs.
struct PMulArgs { const u8* w; const f16* x; f32* y; i32 T, K, N, stride, rows, pad; };
// Columns that the waves with two roles take at a time. With all formats in one kernel 64 would not leave enough registers.
#ifdef MORE
static constexpr int ROLE_COLUMNS = 32;
#else
static constexpr int ROLE_COLUMNS = 64;
#endif
// TW x 64 tokens and NW x 64 rows a group. ROLES: half of the waves unpack while the others multiply: `gemm_roles`.
template <int FMT, int TW, int NW, bool ROLES, class XRow, class Store> DEV void pmul_tile(const PMulArgs& a, const u8* s, int K, int r0, int cnt, XRow x, Store store) {
    Acc<4, 4> c;
    if constexpr (ROLES) {
        LDS Tile<TW * 64, NW * 64, ROLE_COLUMNS> m[2];
#ifdef MORE
        if (is_tagged(a.w)) gemm_any<false, TW, NW>(m, a.w, K, r0, a.N, cnt, x, c, SameRow{}); else
#endif
        gemm_roles<FMT, TW, NW, 4, 4, ROLE_COLUMNS>(m, a.w, s, K, r0, a.N, cnt, x, c);
        if (multiplies(TW * NW * 32)) gemm_out(c, store);
    } else {
        LDS Tile<TW * 64, NW * 64, 64> m;
#ifdef MORE
        if (is_tagged(a.w)) gemm_any<false, TW, NW>(m, a.w, K, r0, a.N, cnt, x, c, SameRow{}); else
#endif
        gemm<FMT, TW, NW, 4, 4, 64>(m, a.w, s, K, r0, a.N, cnt, x, c);
        gemm_out(c, store);
    }
}
template <int FMT, int TW, int NW, bool ROLES> DEV void pmul(const PMulArgs& a, const u8* s, f32 scale) {
    const int t0 = (a.rows ? gidy() : gid()) * TW * 64, r0 = (a.rows ? gid() : gidy()) * NW * 64;
#ifdef MORE
    if (is_tagged(a.w)) scale = 1.0f;
#endif
    pmul_tile<FMT, TW, NW, ROLES>(a, s, a.K, r0, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; },
        [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v * scale; });
}
KERNEL WG(256) void p_mul_q8(PMulArgs a) { pmul<Q8, 2, 2, true>(a, a.w + (i64)a.N * a.K, 1.0f); }
KERNEL WG(256) void p_mul_b(PMulArgs a) { pmul<BFW, 2, 2, true>(a, 0, 0.0625f); }
KERNEL WG(256) void p_mul_k(PMulArgs a) { pmul<KR5, 4, 2, false>(a, 0, 1.0f); }
KERNEL WG(256) void p_outa(PMulArgs a) {      // y is f16 here
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    const f16* xb = a.x + (r0 >> 10) * 4096;
    pmul_tile<KR5, 2, 2, true>(a, 0, 4096, r0, a.T - t0, [&](int t) { return xb + (i64)(t0 + t) * (HEADS * HD); },
        [&](int t, int r, f32 v) { if (t0 + t < a.T) ((f16*)a.y)[(i64)(t0 + t) * a.stride + r0 + r] = (f16)v; });
}

// ================================================================ keys
// A block of 4096 positions of context: the keys of the four layers that keep some, 2048 of the first three each (one for two
// positions) and 4096 of the last. Of each layer first all keys (512 x 4 bits, lane i's 16 numbers in bytes 8i .. 8i + 7: byte j has
// numbers j and j + 8), then their scales (one byte for 16 numbers), then the keys to search in (128 x 4 bits, byte j has numbers j
// and j + 32 of every 64), then the scales of those (one byte for 32 numbers, the exponent of a power of two).
#define KEY_BYTES (256 + 32 + 64 + 4)
#define KV_BLOCK (10240ll * KEY_BYTES)
struct Keys { const u8* end; i32 src; };                                     // blocks lie one before the other: the first ends at `end`
DEV int per_block(int src) { return src < 3 ? 2048 : 4096; }
struct KeyAt { u8* key; u8* scale; u8* find; u8* fscale; };
DEV KeyAt key_at(const u8* end, int src, int j) {
    const int n = per_block(src), b = j / n, i = j - b * n;
    u8* p = (u8*)end - (i64)(b + 1) * KV_BLOCK + (i64)src * 2048 * KEY_BYTES;
    return {p + i * 256, p + n * 256 + i * 32, p + n * 288 + i * 64, p + n * 352 + i * 4};
}
// Normalizes the squeezed query and the window's key, turns the key and puts it, rounded, into the ring. One group per token.
// `ring`, `pring`: positions in the rings of the window's keys and of what pairs are made of, less one.
struct PrepArgs { const f32* y; const f32* qn; const f32* kn; const double* turns; void* qr; f16* win; f32* pairs; i32 pos, stride, ring, pring; };
template <class Q> DEV void prep(const PrepArgs& a) {
    LDS f32 sums[8][2];
    const int l = tid(), t = gid(), pos = a.pos + t;
    const f32* y = a.y + (i64)t * a.stride;
    f32 q[5], k[2], sq = 0, sk = 0;
#pragma unroll
    for (int i = 0; i < 5; ++i) { q[i] = y[i * 256 + l]; sq += q[i] * q[i]; }
#pragma unroll
    for (int i = 0; i < 2; ++i) { k[i] = y[QR + l * 2 + i]; sk += k[i] * k[i]; }
    sq = lane_sum<32>(sq); sk = lane_sum<32>(sk);
    if ((l & 31) == 0) { sums[l >> 5][0] = sq; sums[l >> 5][1] = sk; }
    barrier();
    sq = sk = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { sq += sums[i][0]; sk += sums[i][1]; }
    sq = rsqrt(sq * (1.0f / QR) + EPS); sk = rsqrt(sk * (1.0f / HD) + EPS);
    if (a.qr)
#pragma unroll
        for (int i = 0; i < 5; ++i) ((Q*)a.qr)[(i64)t * QR + i * 256 + l] = (Q)(q[i] * sq * a.qn[i * 256 + l]);
#pragma unroll
    for (int i = 0; i < 2; ++i) k[i] *= sk * a.kn[l * 2 + i];
    if (l >= (HD - ROT) / 2) rotate(k[0], k[1], turn_of(a.turns, l - (HD - ROT) / 2, pos));
    f32 m = absmax(absmax(0.0f, k[0]), k[1]);
    m = other_max<1>(m); m = other_max<2>(m); m = other_max<4>(m); m = other_max<8>(m);
    const f32 s = fp8_step(m);
#pragma unroll
    for (int i = 0; i < 2; ++i) a.win[(i64)(pos & a.ring) * HD + l * 2 + i] = (f16)fp8(k[i], s);
    if (a.pairs) {                                         // what the compressor makes one key of, once the pair is complete
#pragma unroll
        for (int i = 0; i < 4; ++i) a.pairs[(i64)(pos & a.pring) * 1024 + i * 256 + l] = y[QR + HD + i * 256 + l];
    }
}
KERNEL WG(256) void d_prep(PrepArgs a) { prep<f32>(a); }
KERNEL WG(256) void p_prep(PrepArgs a) { prep<f16>(a); }
// Positions from pos on, `words` words each, from one ring to another.
struct RingArgs { const u32* from; u32* to; i32 fring, tring, pos, words; };
KERNEL WG(256) void p_ring(RingArgs a) {
    const int p = a.pos + gid(), i = gidy() * 256 + tid();
    a.to[(i64)(p & a.tring) * a.words + i] = a.from[(i64)(p & a.fring) * a.words + i];
}
// A key that stays: from one position or from a pair, and the key to find it by. Group g makes key a.first + g. `find` is bf16.
struct LatentArgs { const f32* y; const f32* pairs; const f32* norm; const u8* find; const f32* fnorm; const double* turns; const u8* end; i32 src, first, pos, stride, pring, pad; };
KERNEL WG(256) void d_latent(LatentArgs a) {
    LDS f32 sums[8], v[HD], f[ID];
    const int l = tid(), j = a.first + gid();
    const bool pair = a.src < 3;
    const int at = pair ? j * 2 : j;                       // it stands for the first of its positions
    f32 k[2], s = 0;
    if (pair) {
        const f32* p0 = a.pairs + (i64)(at & a.pring) * 1024 + l * 2;
        const f32* p1 = a.pairs + (i64)((at + 1) & a.pring) * 1024 + l * 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const f32 x0 = p0[i], x1 = p1[i], g0 = p0[HD + i], g1 = p1[HD + i], m = g0 > g1 ? g0 : g1;
            const f32 e0 = __ocml_exp_f32(g0 - m), e1 = __ocml_exp_f32(g1 - m), z = e0 + e1;
            k[i] = x0 * (e0 / z) + x1 * (e1 / z);
        }
    } else {
        const f32* y = a.y + (i64)(j - a.pos) * a.stride + QR + HD;
#pragma unroll
        for (int i = 0; i < 2; ++i) k[i] = y[l * 2 + i];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) s += k[i] * k[i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s * (1.0f / HD) + EPS);
#pragma unroll
    for (int i = 0; i < 2; ++i) v[l * 2 + i] = k[i] = k[i] * s * a.norm[l * 2 + i];
    barrier();
    const KeyAt to = key_at(a.end, a.src, j);
    // the key to find it by, before the turn: 128 numbers, half a row per thread
    {
        const u32* w = (const u32*)a.find + (l >> 1) * (HD / 2) + (l & 1) * 128;
        f32 d = 0;
#ifdef MORE
        if (is_tagged(a.find)) {                           // f32, if it was neither
            const f32* w = (const f32*)tagged(a.find).w + (l >> 1) * HD + (l & 1) * 256;
#pragma unroll 1
            for (int b = 0; b < 256; b += 16) {
                f32 q[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) q[i] = w[b + i];
#pragma unroll
                for (int i = 0; i < 16; ++i) d += q[i] * v[(l & 1) * 256 + b + i];
            }
        } else
#endif
#pragma unroll 1
        for (int b = 0; b < 128; b += 16) {
            u32 q[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) q[i] = w[b + i];
#pragma unroll
            for (int i = 0; i < 16; ++i) { const int c = (l & 1) * 256 + (b + i) * 2; d += as_f32(q[i] << 16) * v[c]; d += as_f32(q[i] & 0xFFFF0000u) * v[c + 1]; }
        }
        d = lane_sum<2>(d);
        if ((l & 1) == 0) f[l >> 1] = d;
        const f32 z = lane_sum<32>(l & 1 ? 0.0f : d * d);
        barrier();
        if ((l & 31) == 0) sums[l >> 5] = z;
        barrier();
        s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += sums[i];
        s = rsqrt(s * (1.0f / ID) + EPS);
        if (l < 128) {                                     // lane pairs hold 32 numbers here as well: thread l number l
            f32 o = f[l] * s * a.fnorm[l];
            f[l] = o;
        }
        barrier();
        if (l < 128) {
            f32 p = f[l & ~1], q = f[l | 1];
            if (l >= 64) rotate(p, q, turn_of(a.turns, (l - 64) >> 1, at));
            const f32 o = l & 1 ? q : p;
            f32 m = __builtin_fabsf(o);
            m = other_max<1>(m); m = other_max<2>(m); m = other_max<4>(m); m = other_max<8>(m);
            { const f32 b = as_f32(swap16(as_u32(m))); m = b > m ? b : m; }
            const f32 st = pow2_up((m > 7.0523e-38f ? m : 7.0523e-38f) / 6.0f);
            const u32 c = fp4_code(clampf(o / st, 6.0f));
            if ((l & 31) == 0) to.fscale[l >> 5] = (u8)(as_u32(st) >> 23);
            f[l] = as_f32(c);
        }
        barrier();
        if (l < 64) { const int b = (l & 32) * 2 + (l & 31); to.find[l] = (u8)(as_u32(f[b]) | as_u32(f[b + 32]) << 4); }
    }
    // the key itself: turned, then 4 bits and a scale of one byte for 16 numbers
    if (l >= (HD - ROT) / 2) rotate(k[0], k[1], turn_of(a.turns, l - (HD - ROT) / 2, at));
    f32 m = absmax(absmax(0.0f, k[0]), k[1]);
    m = other_max<1>(m); m = other_max<2>(m); m = other_max<4>(m);
    const f32 st = e4m3((m > 0.01171875f ? m : 0.01171875f) / 6.0f);
#pragma unroll
    for (int i = 0; i < 2; ++i) v[l * 2 + i] = as_f32(fp4_code(clampf(k[i] / st, 6.0f)));
    if ((l & 7) == 0) to.scale[l >> 3] = (u8)e4m3_code(st);
    barrier();
    const int b = (l >> 3) * 16 + (l & 7);
    to.key[l] = (u8)(as_u32(v[b]) | as_u32(v[b + 8]) << 4);
}

// ================================================================ the search among the keys that stay
// The query of the search: turned and rounded to 4 bits, as bytes with twice the value; per head four scales (already halved for both
// sides' doubling) and the head's weight.
struct FindQ { u32 q[IH][ID / 4]; f32 s[IH][4]; f32 w[IH]; f32 pad[32]; };   // 4896 bytes
struct FindArgs { const f32* q; const f32* w; const double* turns; FindQ* out; i32 pos, stride, wstride, pad; };
KERNEL WG(256) void d_find_q(FindArgs a) {
    const int l = tid(), t = gid(), h = l >> 3, sub = l & 7;
    FindQ* o = a.out + t;
    f32 v[16], m = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = a.q[(i64)t * a.stride + h * ID + sub * 16 + i];
    if (sub >= 4)
#pragma unroll
        for (int i = 0; i < 8; ++i) rotate(v[i * 2], v[i * 2 + 1], turn_of(a.turns, (sub - 4) * 8 + i, a.pos + t));
#pragma unroll
    for (int i = 0; i < 16; ++i) m = absmax(m, v[i]);
    m = other_max<1>(m);
    const f32 st = pow2_up((m > 7.0523e-38f ? m : 7.0523e-38f) / 6.0f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const u32 c = fp4_code(clampf(v[i * 4] / st, 6.0f)) | fp4_code(clampf(v[i * 4 + 1] / st, 6.0f)) << 8 | fp4_code(clampf(v[i * 4 + 2] / st, 6.0f)) << 16 | fp4_code(clampf(v[i * 4 + 3] / st, 6.0f)) << 24;
        o->q[h][sub * 4 + i] = fp4_bytes(c);
    }
    if ((sub & 1) == 0) o->s[h][sub >> 1] = st * 0.25f;
    if (sub == 0) o->w[h] = a.w[(i64)t * a.wstride + h] * 0.015625f;          // 128^-0.5 * 32^-0.5
}

DEV i32 dot4(u32 a, u32 b, i32 c) {                         // four products of signed bytes
#if defined(__GFX10__)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#endif
}
// Scores 256 keys per group: the sum over the heads of (query x key, if positive) x the head's weight. The products are whole numbers.
// Token t sees n = (n0 + t) / div keys. With `blocks` only the keys of those blocks of 8 are scored, and lie one after the other.
struct ScoreArgs { const u8* end; const FindQ* q; const i32* blocks; f32* score; i32 src, n0, div, stride; };
KERNEL WG(64) void d_score(ScoreArgs a) {
    constexpr int ROWS = 4;                                // of 32 keys, per wave
    const int l = tid() & 31, t = gidy(), n = (a.n0 + t) / a.div, first = gid() * 256 + (tid() >> 5) * ROWS * 32 + l;
    const int nb = (n + 7) / 8 < BLOCKS2 ? (n + 7) / 8 : BLOCKS2;
    u32 b[ROWS][ID / 4]; f32 z[ROWS][4], sum[ROWS]; bool ok[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int c = first + r * 32;
        int j = c;
        if (a.blocks) { const int g = c >> 3; j = g < nb ? a.blocks[(i64)t * BLOCKS2 + g] * 8 + (c & 7) : n; }
        ok[r] = j < n;
        const KeyAt k = key_at(a.end, a.src, ok[r] ? j : 0);
        const u32 e = *(const u32*)k.fscale;
#pragma unroll
        for (int g = 0; g < 4; ++g) z[r][g] = as_f32((e >> g * 8 & 255u) << 23);
        u32x4 v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = ((const u32x4*)k.find)[i];
#pragma unroll
        for (int i = 0; i < 16; ++i) { const u32 x = v[i >> 2][i & 3]; const int to = (i >> 3) * 16 + (i & 7); b[r][to] = fp4_bytes(x & 0x0F0F0F0Fu); b[r][to + 8] = fp4_bytes(x >> 4 & 0x0F0F0F0Fu); }
        sum[r] = 0;
    }
    const FindQ* fq = a.q + t;
#pragma unroll 1
    for (int h = 0; h < IH; ++h) {
        once_u32* q = (once_u32*)(u64)fq->q[h];
        once_f32* s = (once_f32*)(u64)fq->s[h];
        const f32 w = *(once_f32*)(u64)(fq->w + h);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            f32 d = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                i32 p = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) p = dot4(b[r][g * 8 + i], q[g * 8 + i], p);
                d += (f32)p * (z[r][g] * s[g]);
            }
            sum[r] += (d > 0.0f ? d : 0.0f) * w;
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) if (first + r * 32 < a.stride) a.score[(i64)t * a.stride + first + r * 32] = ok[r] ? sum[r] : -__builtin_inff();
}
// The best score of every 8 keys; the newest block always counts as the best.
KERNEL WG(256) void d_blocks(ScoreArgs a) {                 // score + T * stride: where the results go, stride / 8 rounded up apart
    const int b = gid() * 256 + tid(), t = gidy(), n = (a.n0 + t) / a.div, nb = (a.stride + 7) / 8;
    if (b >= nb) return;
    f32 m = -__builtin_inff();
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int j = b * 8 + i; const f32 v = j < n ? a.score[(i64)t * a.stride + j] : -__builtin_inff(); m = v > m ? v : m; }
    ((f32*)a.blocks)[(i64)t * nb + b] = b == (n - 1) >> 3 ? __builtin_inff() : m;
}
// The best 512 keys, and the best 2048 blocks, of rows of n = (n0 + t * inc) / level values: one group per token.
KERNEL WG(256) void k_row(TopArgs a) { top_row<PICKS>(a.v + (i64)gid() * a.stride, a.out + (i64)gid() * PICKS, (a.n0 + (int)gid() * a.inc) / a.level); }
KERNEL WG(256) void b_row(TopArgs a) { top_row<BLOCKS2>(a.v + (i64)gid() * a.stride, a.out + (i64)gid() * BLOCKS2, (a.n0 + (int)gid() * a.inc) / a.level); }
TOP(k, PICKS, 1)                                            // the same in eight launches, for very long rows: with one key per position,
TOP(p, PICKS, 2)                                            // with one for two positions,
TOP(b, BLOCKS2, 8)                                          // and for blocks

// ================================================================ attention
struct AttnArgs { const f32* q; const f16* win; const u8* end; const i32* list; const i32* blocks; const f32* sink; const double* turns; void* o; i32 src, pos, n0, div, stride, ring; };
// What a lane holds of a key as it lies in memory: 16 f16 of a window's key; of a kept one 16 x 4 bits and their scale.
struct NearKey { u32 w[8]; };
struct KeptKey { u32x2 w; u32 sc; };
DEV f32 scale_of(const NearKey&) { return 1.0f; }
DEV f32 scale_of(const KeptKey& k) { return 0.5f * e4m3_value(k.sc); }
DEV f16x2 pair_of(const NearKey& k, int j) { const u32 x = k.w[j]; return __builtin_bit_cast(f16x2, x); }
DEV f16x2 pair_of(const KeptKey& k, int j) {                // byte i has numbers i and i + 8
    const u32 q = j & 2 ? k.w.y : k.w.x, v = j < 4 ? mx_hi(q, q << 4) : mx_hi(q >> 4, q);
    return j & 1 ? pair_hi(v) : pair_lo(v);
}
DEV void touch(const void* p) { const u32 x = *(const u32*)p; __asm__ volatile("" : : "v"(x)); }   // has it fetched, without needing it
// Every head of a token looks at the last 128 positions and at up to 512 keys further back; a key is its own value. One group does HN
// heads: wave 0 has the window, the others 128 of the kept keys each, and a lane has 16 of the 512 columns.
// A pass has few tokens, so a SIMD has one or two waves and nothing hides what they wait for. Hence: the keys of the next rounds are on
// their way while one is multiplied, and the sums of a round grow side by side, as each waits some cycles for its own last step.
// NEW > 0: the guesser's, whose tokens all see the same 128 + NEW positions of the ring from n0 on, the last NEW of them being these tokens.
template <class O, int NEW = 0, int HN = 4> DEV void attn(const AttnArgs& a) {
    constexpr int WAVES = NEW ? 4 : 5, AT = 32 / HN, PART = 4;      // keys a round, keys at a time
    LDS f32 sc[WAVES][128 * HN], best[WAVES][HN], sums[WAVES][HN], out[WAVES][HN][HD];
    LDS Turn angle[32];
    LDS u32x2 place[NEW ? 1 : PICKS];                      // where the kept keys and their scales are, in bytes from `base`
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gidy(), h0 = gid() * HN, pos = a.pos + t, mine = lane & (HN - 1);
    const int n = a.src < 0 ? 0 : (a.n0 + t) / a.div, cnt = n < PICKS ? n : PICKS;
    const bool chosen = a.list && n > PICKS;               // it sees more keys than it may use
    const u8* base = a.end - (1ll << 31);
    if (!NEW && cnt > 0)
#pragma unroll 1
        for (int c = l; c < cnt; c += WAVES * 32) {
            int at = chosen ? a.list[(i64)t * PICKS + c] : c;
            if (chosen && a.blocks) at = a.blocks[(i64)t * BLOCKS2 + (at >> 3)] * 8 + (at & 7);
            const KeyAt k = key_at(a.end, a.src, at);
            place[c] = (u32x2){(u32)(k.key - base), (u32)(k.scale - base)};
            if ((c & (HEADS / HN - 1)) == gid()) { touch(k.key); touch(k.key + 128); touch(k.scale); }
        }
    // Every cache line is fetched once, by one lane of one group, while the query is made ready: the rounds then find all keys nearby.
    if (!NEW && l < WIN / (HEADS / HN) * 8) touch(a.win + (i64)((pos - (WIN - 1) + gid() + (l >> 3) * (HEADS / HN)) & a.ring) * HD + (l & 7) * 64);
    if (l < 32) angle[l] = turn_of(a.turns, l, pos);
    f32 q[HN][16];
#pragma unroll
    for (int h = 0; h < HN; ++h)
#pragma unroll
        for (int i = 0; i < 4; ++i) { const f32x4 v = ((const f32x4*)(a.q + (i64)t * a.stride + (h0 + h) * HD + lane * 16))[i]; q[h][i * 4] = v.x; q[h][i * 4 + 1] = v.y; q[h][i * 4 + 2] = v.z; q[h][i * 4 + 3] = v.w; }
    barrier();
    Turn turn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) turn[i] = lane >= 28 ? angle[(lane - 28) * 8 + i] : Turn{1.0f, 0.0f};
#pragma unroll
    for (int h = 0; h < HN; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) rotate(q[h][i * 2], q[h][i * 2 + 1], turn[i]);
    // part p of this wave's 128 keys
    auto load_near = [&](int p, NearKey (&k)[PART]) {
#pragma unroll
        for (int i = 0; i < PART; ++i) {
            const u32x4* w = (const u32x4*)(a.win + (i64)(((NEW ? a.n0 + wave * WIN : pos - (WIN - 1)) + p * PART + i) & a.ring) * HD + lane * 16);
            const u32x4 x = w[0], y = w[1];
#pragma unroll
            for (int j = 0; j < 4; ++j) { k[i].w[j] = x[j]; k[i].w[4 + j] = y[j]; }
        }
        __atomic_signal_fence(__ATOMIC_ACQ_REL);           // the loads begin before the arithmetic that follows
    };
    auto load_kept = [&](int p, KeptKey (&k)[PART]) {
#pragma unroll
        for (int i = 0; i < PART; ++i) {
            const int c = (wave - 1) * 128 + p * PART + i;
            const u32x2 at = place[NEW ? 0 : c < cnt ? c : 0];
            k[i].w = *(const u32x2*)(base + (u64)(at.x + lane * 8)); k[i].sc = base[(u64)(at.y + lane)];
        }
        __atomic_signal_fence(__ATOMIC_ACQ_REL);
    };
    const int full = wave == 0 ? WIN : NEW ? (wave == 1 ? NEW : 0) : cnt - (wave - 1) * 128 < 0 ? 0 : cnt - (wave - 1) * 128 < 128 ? cnt - (wave - 1) * 128 : 128;
    // Calls f(part, its keys) for all keys. Two parts take turns in the same registers: one is multiplied, the next is on its way. Not unrolled any
    // further: a launch finds none of its code in the cache, 128 bytes of it take as long to come as 50 to 80 instructions, and a pass
    // with few tokens goes through a loop only some times.
    auto rounds = [&]<class K>(auto&& load, auto&& f) {
        const int parts = (full + AT - 1) / AT * (AT / PART);
        if (!parts) return;                                // without kept keys there is no place to load from
        K k[2][PART];
        load(0, k[0]);
#pragma unroll 1
        for (int p = 0; p < parts; p += 2)
#pragma unroll
            for (int i = 0; i < 2; ++i) { load(p + i + 1, k[1 - i]); f(p + i, k[i]); }
    };
    auto all = [&](auto&& f) { if (NEW || wave == 0) rounds.template operator()<NearKey>(load_near, f); else if (!NEW) rounds.template operator()<KeptKey>(load_kept, f); };
    f32 m = -3.4e38f, v[32];
    all([&](int p, auto& k) {
        const int b = p / (AT / PART);
        f32 d[PART][HN];
#pragma unroll
        for (int i = 0; i < PART; ++i)
#pragma unroll
            for (int h = 0; h < HN; ++h) d[i][h] = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            f16x2 x[PART];
#pragma unroll
            for (int i = 0; i < PART; ++i) x[i] = pair_of(k[i], j);
#pragma unroll
            for (int i = 0; i < PART; ++i)
#pragma unroll
                for (int h = 0; h < HN; ++h) d[i][h] += (f32)x[i].x * q[h][j * 2];
#pragma unroll
            for (int i = 0; i < PART; ++i)
#pragma unroll
                for (int h = 0; h < HN; ++h) d[i][h] += (f32)x[i].y * q[h][j * 2 + 1];
        }
#pragma unroll
        for (int i = 0; i < 32 - PART * HN; ++i) v[i] = v[i + PART * HN];
#pragma unroll
        for (int i = 0; i < PART; ++i)
#pragma unroll
            for (int h = 0; h < HN; ++h) v[32 - PART * HN + i * HN + h] = d[i][h] * scale_of(k[i]);
        if ((p + 1) % (AT / PART)) return;
        const int c = b * AT + lane / HN;
        const bool there = NEW ? a.n0 + wave * WIN + c >= 0 && c < full : wave == 0 ? pos - (WIN - 1) + c >= 0 : c < full;
        const f32 s = sums32(v) * 0.04419417382415922f;    // 512^-0.5
        const f32 o = there ? s : -__builtin_inff();
        sc[wave][b * 32 + lane] = o;
        m = o > m ? o : m;
    });
    if (HN == 2) m = other_max<2>(m);
    m = other_max<4>(m); m = other_max<8>(m);
    { const f32 o = as_f32(swap16(as_u32(m))); m = o > m ? o : m; }
    if (lane < HN) best[wave][lane] = m;
    barrier();
    const f32 sink = a.sink[h0 + mine];
    m = sink;
#pragma unroll
    for (int w = 0; w < WAVES; ++w) m = best[w][mine] > m ? best[w][mine] : m;
#pragma unroll 1
    for (int b = 0; b * AT < full; ++b) sc[wave][b * 32 + lane] = __ocml_exp_f32(sc[wave][b * 32 + lane] - m);
    __atomic_signal_fence(__ATOMIC_ACQ_REL);
    f32 z = 0;                                             // added in the same order for every HN
#pragma unroll 1
    for (int b = 0; b * 8 < full; ++b) z += sc[wave][(b * 8 + (lane >> 2)) * HN + mine];
    z += as_f32(xmask<4>(as_u32(z))); z += as_f32(xmask<8>(as_u32(z))); z += as_f32(swap16(as_u32(z)));
    if (lane < HN) sums[wave][lane] = z;
    barrier();
    z = __ocml_exp_f32(sink - m);
#pragma unroll
    for (int w = 0; w < WAVES; ++w) z += sums[w][mine];
    z = 1.0f / z;
    f32 o[HN][16], w = 0;
#pragma unroll
    for (int h = 0; h < HN; ++h)
#pragma unroll
        for (int i = 0; i < 16; ++i) o[h][i] = 0;
    all([&](int p, auto& k) {
        const int part = p % (AT / PART);
        if (!part) w = sc[wave][p * PART * HN + lane] * z;
#pragma unroll
        for (int i = 0; i < PART; ++i) {
            const f32 s = scale_of(k[i]);
            f32 f[HN];
#pragma unroll
            for (int h = 0; h < HN; ++h) f[h] = lane_f32(w, (part * PART + i) * HN + h) * s;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const f16x2 x = pair_of(k[i], j);
#pragma unroll
                for (int h = 0; h < HN; ++h) { o[h][j * 2] += f[h] * (f32)x.x; o[h][j * 2 + 1] += f[h] * (f32)x.y; }
            }
        }
    });
#pragma unroll
    for (int h = 0; h < HN; ++h)
#pragma unroll
        for (int i = 0; i < 16; ++i) out[wave][h][lane * 16 + i] = o[h][i];
    barrier();
    if (wave >= HN) return;
    f32 r[16], top = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) r[i] = out[0][wave][lane * 16 + i];
#pragma unroll
    for (int w = 1; w < WAVES; ++w)                        // the shares one after the other: the same order every time
#pragma unroll
        for (int i = 0; i < 16; ++i) r[i] += out[w][wave][lane * 16 + i];
#pragma unroll
    for (int i = 0; i < 8; ++i) rotate(r[i * 2], r[i * 2 + 1], Turn{turn[i].c, -turn[i].s});
#pragma unroll
    for (int i = 0; i < 16; ++i) top = absmax(top, r[i]);
    const f32 st = fp8_step(other_max<1>(top));
#pragma unroll
    for (int i = 0; i < 16; ++i) ((O*)a.o)[((i64)t * HEADS + h0 + wave) * HD + lane * 16 + i] = (O)fp8(r[i], st);
}
KERNEL WG(160) void d_attn(AttnArgs a) { attn<f32, 0, 2>(a); }               // few tokens: two heads a group set more of the card to work
KERNEL WG(160) void p_attn(AttnArgs a) { attn<f16>(a); }

// The same for prompts on the matrix units of RDNA 3 and 4. A group does 16 heads, so that a key is unpacked for 16 heads at once: wave w has the
// keys 64 w .. + 64 of the 128 in the window and the 512 kept ones, in four rows of 16. Queries and chances are split into two f16 parts
// each, whose products are summed in f32: nothing is lost by the f16. 4 groups per token.
// On RDNA 4 a lane holds 8 of an operand's 16 columns (see `mmul`): columns 8 half .. + 8 of row r. Its results are keys (heads) 8 half + i.
KERNEL WG(320) void p_attn_mm(AttnArgs a) {
#if !RDNA2
    constexpr int WAVES = 10, SEGS = HD / 16;
    LDS union { f16x16 q[SEGS][2][16]; f32 out[16][HD]; } big;                // queries: [16 columns][8 heads][row]; later the results
    LDS f32 best[WAVES][16], down[16];
    alignas(32) LDS f16 scales[WAVES][4][16];
    alignas(32) LDS u32 e4m3x2[256];
    struct Row { u32 w[8]; };
    const int l = tid(), n = l & 31, w = l >> 5, r = n & 15, half = n >> 4, t = gidy(), h0 = gid() * 16, pos = a.pos + t;
    const int kept = a.src < 0 ? 0 : (a.n0 + t) / a.div, cnt = kept < PICKS ? kept : PICKS;
    const bool chosen = a.list && kept > PICKS, window = w < 2;
    const int first = window ? w * 64 : w * 64 - WIN, have = window ? 64 : cnt - first < 0 ? 0 : cnt - first < 64 ? cnt - first : 64;
    Turn turn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) turn[i] = Turn{1.0f, 0.0f};
    if (w < 8 && n >= 28)
#pragma unroll
        for (int i = 0; i < 8; ++i) turn[i] = turn_of(a.turns, (n - 28) * 8 + i, pos);
    // waves 0 .. 7: two heads each, a lane has 16 columns
    if (w < 8)
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int h = w * 2 + k;
            const f32* from = a.q + (i64)t * a.stride + (h0 + h) * HD + n * 16;
            f32 q[16], m = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { const f32x4 v = ((const f32x4*)from)[i]; q[i * 4] = v.x; q[i * 4 + 1] = v.y; q[i * 4 + 2] = v.z; q[i * 4 + 3] = v.w; }
#pragma unroll
            for (int i = 0; i < 8; ++i) rotate(q[i * 2], q[i * 2 + 1], turn[i]);
#pragma unroll
            for (int i = 0; i < 16; ++i) m = absmax(m, q[i]);
            m = other_max<1>(m); m = other_max<2>(m); m = other_max<4>(m); m = other_max<8>(m);
            { const f32 o = as_f32(swap16(as_u32(m))); m = o > m ? o : m; }
            int e = m > 0 ? 15 - ((int)(as_u32(m) >> 23 & 255u) - 126) : 0;   // the largest value lies below 2^15
            e = e < -100 ? -100 : e > 100 ? 100 : e;
            const f32 up = as_f32((u32)(127 + e) << 23);
            if (n == 0) down[h] = as_f32((u32)(127 - e) << 23) * 0.04419417382415922f; // 512^-0.5
            f16x16 hi, lo;
#pragma unroll
            for (int i = 0; i < 16; ++i) { const f32 v = q[i] * up; const f16 x = (f16)v; hi[i] = x; lo[i] = (f16)(v - (f32)x); }
            big.q[n][h >> 3][h & 7] = hi;
            big.q[n][h >> 3][(h & 7) + 8] = lo;
        }
    if (l < 256) { const f16x2 z2 = (f16x2){(f16)(0.5f * e4m3_value(l)), (f16)(0.5f * e4m3_value(l))}; e4m3x2[l] = __builtin_bit_cast(u32, z2); }
    barrier();
    // where the keys of this lane's four rows are
    const f16* near[4]; KeyAt far[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int c = first + m * 16 + r;
        if (window) { near[m] = a.win + (i64)((pos - (WIN - 1) + c) & a.ring) * HD; continue; }
        int at = c < cnt ? chosen ? a.list[(i64)t * PICKS + c] : c : 0;
        if (chosen && a.blocks) at = a.blocks[(i64)t * BLOCKS2 + (at >> 3)] * 8 + (at & 7);
        far[m] = key_at(a.end, a.src < 0 ? 0 : a.src, at);
    }
#if !RDNA4
    auto unpack = [&](u32 w0, u32 w1, auto&& scale) {                         // number j of 16: byte j & 7, its upper half from 8 on
        const u32 v[4] = {mx_hi(w0, w0 << 4), mx_hi(w1, w1 << 4), mx_hi(w0 >> 4, w0), mx_hi(w1 >> 4, w1)};
        Row o;
#pragma unroll
        for (int i = 0; i < 4; ++i) { o.w[i * 2] = __builtin_bit_cast(u32, (f16x2)(pair_lo(v[i]) * scale(i * 2))); o.w[i * 2 + 1] = __builtin_bit_cast(u32, (f16x2)(pair_hi(v[i]) * scale(i * 2 + 1))); }
        return __builtin_bit_cast(f16x16, o);
    };
#else
    struct Half { u32 w[4]; };
    // 8 numbers from the lower half of each byte
    auto unpack8 = [&](u32 w0, u32 w1, auto&& scale) {
        const u32 v[2] = {mx_hi(w0, w0 << 4), mx_hi(w1, w1 << 4)};
        Half o;
#pragma unroll
        for (int i = 0; i < 2; ++i) { o.w[i * 2] = __builtin_bit_cast(u32, (f16x2)(pair_lo(v[i]) * scale(i * 2))); o.w[i * 2 + 1] = __builtin_bit_cast(u32, (f16x2)(pair_hi(v[i]) * scale(i * 2 + 1))); }
        return __builtin_bit_cast(f16x8, o);
    };
#endif
    f32x8 sc[4][2];
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
        for (int o = 0; o < 2; ++o) sc[m][o] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    if (have > 0)
#pragma unroll 2
        for (int s = 0; s < SEGS; ++s) {
#if RDNA4
            const f16x8 q0 = ((const f16x8*)&big.q[s][0][r])[half], q1 = ((const f16x8*)&big.q[s][1][r])[half];
#else
            const f16x16 q0 = big.q[s][0][r], q1 = big.q[s][1][r];
#endif
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                Operand k;
                if (window) k = ((const Operand*)(near[m] + s * 16))[RDNA4 ? half : 0];
                else {
                    const u32x2 v = ((const u32x2*)far[m].key)[s];
                    const f16x2 zs = __builtin_bit_cast(f16x2, e4m3x2[far[m].scale[s]]);
#if RDNA4
                    k = unpack8(half ? v.x >> 4 : v.x, half ? v.y >> 4 : v.y, [&](int) { return zs; });
#else
                    k = unpack(v.x, v.y, [&](int) { return zs; });
#endif
                }
                sc[m][0] = mmul(k, q0, sc[m][0]); sc[m][1] = mmul(k, q1, sc[m][1]);
            }
        }
    // component i of a result: key 2 i + half of the 16 (RDNA 4: 8 half + i), head r & 7 of the 8; the two parts of the query lie 8 lanes apart
    f32 top[2];
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const f32 z = down[o * 8 + (r & 7)];
        f32 mx = -3.4e38f;
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = mm_token(m * 16, n, i);
                const f32 v = (sc[m][o][i] + as_f32(xmask<8>(as_u32(sc[m][o][i])))) * z;
                sc[m][o][i] = c < have && (!window || pos - (WIN - 1) + first + c >= 0) ? v : -__builtin_inff();
                mx = __builtin_fmaxf(mx, sc[m][o][i]);
            }
        top[o] = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        if (n < 8) best[w][o * 8 + n] = top[o];
    }
    barrier();
    f32 sink[2];
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        const int h = o * 8 + (r & 7);
        sink[o] = a.sink[h0 + h];
        top[o] = sink[o];
#pragma unroll
        for (int v = 0; v < WAVES; ++v) top[o] = __builtin_fmaxf(top[o], best[v][h]);
    }
    barrier();
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        f32 z = 0;
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) { sc[m][o][i] = __ocml_exp_f32(sc[m][o][i] - top[o]); z += sc[m][o][i]; }
        z += as_f32(swap16(as_u32(z)));
        if (n < 8) best[w][o * 8 + n] = z;
    }
    barrier();
    Operand p[4][2];                                                         // chances: rows are heads, first their upper parts; columns keys
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        f32 z = __ocml_exp_f32(sink[o] - top[o]);
#pragma unroll
        for (int v = 0; v < WAVES; ++v) z += best[v][o * 8 + (r & 7)];
        z = 16384.0f / z;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            f16 part[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { const f32 v = sc[m][o][i] * z; const f16 hi = (f16)v; part[i] = r < 8 ? hi : (f16)(v - (f32)hi); }
#if RDNA4
            Half x;
#pragma unroll
            for (int i = 0; i < 4; ++i) x.w[i] = __builtin_bit_cast(u32, (f16x2){part[i * 2], part[i * 2 + 1]});
            p[m][o] = __builtin_bit_cast(f16x8, x);
#else
            Row x;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 own = __builtin_bit_cast(u32, (f16x2){part[i * 2], part[i * 2 + 1]}), its = swap16(own), even = half ? its : own, odd = half ? own : its;
                x.w[i * 2] = __builtin_amdgcn_perm(odd, even, 0x05040100u);
                x.w[i * 2 + 1] = __builtin_amdgcn_perm(odd, even, 0x07060302u);
            }
            p[m][o] = __builtin_bit_cast(f16x16, x);
#endif
        }
    }
    barrier();
#pragma unroll 1
    for (int i = l; i < 16 * HD; i += 320) ((f32*)big.out)[i] = 0;
    barrier();
    // 16 x 16 values, a key per lane, become a column per lane: bit b of the lane and of the place change roles, for each of the four bits
    const u32 two = r & 2 ? 0x03020706u : 0x05040100u, one = r & 1 ? 0x03070105u : 0x06020400u; // which bytes of [the other's, one's own]
    const bool b2 = r & 4, b3 = r & 8;
    const u32 nib_m = b3 ? 0xF0F0F0F0u : 0x0F0F0F0Fu, nib_r = b3 ? 4u : 28u;
    const u32 tr_take = 0x07060504u, tr_keep = 0x03020100u;
    const u32 tr3 = b3 ? tr_take : tr_keep, tr2 = b2 ? tr_take : tr_keep, tr1 = (r & 2) ? tr_take : tr_keep;
    auto pair16 = [&](u32 v) { return __builtin_amdgcn_perm(xmask<2>(v), v, two); };
#if RDNA4
    // Here a lane needs column r of the keys 8 half .. + 8 only: it starts from key 8 half + (r & 7) and columns 8 b3 .. + 8, and bits 0 to 2 change roles.
    if (window)
#pragma unroll
        for (int m = 0; m < 4; ++m) near[m] = a.win + (i64)((pos - (WIN - 1) + first + m * 16 + 8 * half + (r & 7)) & a.ring) * HD + (b3 ? 8 : 0);
#endif
    // Three steps per barrier: with s = (j + 3 w) mod 32, 3 (w' - w) = 1 or 2 mod 32 needs |w' - w| >= 10,
    // so the three steps write disjoint cells; no two waves touch the same cell and each cell sees its additions
    // in the same order.
    auto pv_step = [&](int j) {
        const int s = (j + 3 * w) & (SEGS - 1);
        if (have > 0) {
            f32x8 o0 = (f32x8){0, 0, 0, 0, 0, 0, 0, 0}, o1 = o0;
            u32x2 v[4];
            if (!window) {
#pragma unroll
                for (int m = 0; m < 4; ++m) { v[m] = ((const u32x2*)far[m].key)[s]; scales[w][m][r] = __builtin_bit_cast(f16, (u16)e4m3x2[far[m].scale[s]]); }
                __atomic_signal_fence(__ATOMIC_ACQ_REL);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                Operand k;
#if RDNA4
                if (window) {
                    const u32x4 y = *(const u32x4*)(near[m] + s * 16);
                    Half x = {{y.x, y.y, y.z, y.w}};
#pragma unroll
                    for (int i = 0; i < 2; ++i) { const u32 o = xmask<4>(b2 ? x.w[i] : x.w[i + 2]); x.w[i] = b2 ? o : x.w[i]; x.w[i + 2] = b2 ? x.w[i + 2] : o; }
#pragma unroll
                    for (int i = 0; i < 4; i += 2) { const bool b1 = r & 2; const u32 o = xmask<2>(b1 ? x.w[i] : x.w[i + 1]); x.w[i] = b1 ? o : x.w[i]; x.w[i + 1] = b1 ? x.w[i + 1] : o; }
#pragma unroll
                    for (int i = 0; i < 4; ++i) x.w[i] = __builtin_amdgcn_perm(xmask<1>(x.w[i]), x.w[i], r & 1 ? 0x03020706u : 0x05040100u);
                    k = __builtin_bit_cast(f16x8, x);
                } else {
                    u32 x = v[m].x, y = v[m].y;
                    const u32 ox = xmask<8>(x), oy = xmask<8>(y), M = 0x0F0F0F0Fu;
                    const bool own = b3 == (half != 0);
                    x = own ? x : ox; y = own ? y : oy;
                    x = (b3 ? x >> 4 : x) & M; y = (b3 ? y >> 4 : y) & M;
                    {
                        const u32 s2 = b2 ? tr_take : tr_keep, xo = x, yo = y;
                        x = __builtin_amdgcn_perm(xmask<4>(yo), xo, s2);
                        y = __builtin_amdgcn_perm(xmask<4>(xo), yo, s2 ^ 0x04040404u);
                    }
                    x = pair16(x); y = pair16(y);
                    x = __builtin_amdgcn_perm(xmask<1>(x), x, one); y = __builtin_amdgcn_perm(xmask<1>(y), y, one);
                    const u32x4 z0 = ((const u32x4*)scales[w][m])[half];
                    const Half zs = {{z0.x, z0.y, z0.z, z0.w}};
                    k = unpack8(x, y, [&](int i) { const u32 q = zs.w[i]; return __builtin_bit_cast(f16x2, q); });
                }
#else
                if (window) {
                    const u32x4 y0 = ((const u32x4*)(near[m] + s * 16))[0], y1 = ((const u32x4*)(near[m] + s * 16))[1];
                    Row x = {{y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w}};   // a bit cast from f16x16 would repeat the first two
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 a = x.w[i], b = x.w[4 + i];
                        x.w[i] = __builtin_amdgcn_perm(xmask<8>(b), a, tr3);
                        x.w[4 + i] = __builtin_amdgcn_perm(xmask<8>(a), b, tr3 ^ 0x04040404u);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) if (!(i & 2)) {
                        const u32 a = x.w[i], b = x.w[i + 2];
                        x.w[i] = __builtin_amdgcn_perm(xmask<4>(b), a, tr2);
                        x.w[i + 2] = __builtin_amdgcn_perm(xmask<4>(a), b, tr2 ^ 0x04040404u);
                    }
#pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        const u32 a = x.w[i], b = x.w[i + 1];
                        x.w[i] = __builtin_amdgcn_perm(xmask<2>(b), a, tr1);
                        x.w[i + 1] = __builtin_amdgcn_perm(xmask<2>(a), b, tr1 ^ 0x04040404u);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) x.w[i] = __builtin_amdgcn_perm(xmask<1>(x.w[i]), x.w[i], r & 1 ? 0x03020706u : 0x05040100u);
                    k = __builtin_bit_cast(f16x16, x);
                } else {
                    u32 x = v[m].x, y = v[m].y;
                    const u32 ox = xmask<8>(x), oy = xmask<8>(y), mn = ~nib_m;
                    u32 rx, ry;
                    __asm__("v_alignbit_b32 %0, %1, %1, %2" : "=v"(rx) : "v"(ox), "v"(nib_r));
                    __asm__("v_alignbit_b32 %0, %1, %1, %2" : "=v"(ry) : "v"(oy), "v"(nib_r));
                    x = (x & nib_m) | (rx & mn);
                    y = (y & nib_m) | (ry & mn);
                    {
                        const u32 s2 = b2 ? tr_take : tr_keep, xo = x, yo = y;
                        x = __builtin_amdgcn_perm(xmask<4>(yo), xo, s2);
                        y = __builtin_amdgcn_perm(xmask<4>(xo), yo, s2 ^ 0x04040404u);
                    }
                    x = pair16(x); y = pair16(y);
                    x = __builtin_amdgcn_perm(xmask<1>(x), x, one); y = __builtin_amdgcn_perm(xmask<1>(y), y, one);
                    const u32x4 z0 = ((const u32x4*)scales[w][m])[0], z1 = ((const u32x4*)scales[w][m])[1];
                    const Row zs = {{z0.x, z0.y, z0.z, z0.w, z1.x, z1.y, z1.z, z1.w}};
                    k = unpack(x, y, [&](int i) { const u32 q = zs.w[i]; return __builtin_bit_cast(f16x2, q); });
                }
#endif
                o0 = mmul(p[m][0], k, o0); o1 = mmul(p[m][1], k, o1);
            }
#if RDNA4
#pragma unroll
            for (int i = 0; i < 4; ++i) {                                    // head 4 half + i, column r; the other half of the wave has the other part
                const f32 u0 = half ? o0[i + 4] : o0[i], g0 = half ? o0[i] : o0[i + 4], u1 = half ? o1[i + 4] : o1[i], g1 = half ? o1[i] : o1[i + 4];
                big.out[4 * half + i][s * 16 + r] += u0 + as_f32(swap16(as_u32(g0)));
                big.out[8 + 4 * half + i][s * 16 + r] += u1 + as_f32(swap16(as_u32(g1)));
            }
#else
#pragma unroll
            for (int i = 0; i < 4; ++i) {                                    // head 2 i + half, column r
                big.out[2 * i + half][s * 16 + r] += o0[i] + o0[i + 4];
                big.out[8 + 2 * i + half][s * 16 + r] += o1[i] + o1[i + 4];
            }
#endif
        }
    };
#pragma unroll 1
    for (int j = 0; j < SEGS; j += 3) {
        pv_step(j);
        if (j + 1 < SEGS) pv_step(j + 1);
        if (j + 2 < SEGS) pv_step(j + 2);
        barrier();
    }
    if (w >= 8) return;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int h = w * 2 + k;
        f32 v[16], m = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = big.out[h][n * 16 + i] * (1.0f / 16384.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) rotate(v[i * 2], v[i * 2 + 1], Turn{turn[i].c, -turn[i].s});
#pragma unroll
        for (int i = 0; i < 16; ++i) m = absmax(m, v[i]);
        const f32 st = fp8_step(other_max<1>(m));
#pragma unroll
        for (int i = 0; i < 16; ++i) ((f16*)a.o)[((i64)t * HEADS + h0 + h) * HD + n * 16 + i] = (f16)fp8(v[i], st);
    }
#endif
}

// ================================================================ experts
// What the GPU tells the CPU about the experts of one layer and token (coherent host memory), and the same for the expert kernels.
struct Mail { volatile u32 seq; u32 n_cold; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 x[H]; };
struct Route { u32 n_cold; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };
#define MAIL 24576
// The best 6 of 384 by score + bias, ties to the lower number; their weights are their shares of the scores, times 1.5. One wave.
template <int ALL, int KEEP> DEV void choose_of(const f32* logits, const f32* bias, u32* ids, f32* wts) {
    constexpr int N = ALL / 32;
    const int lane = tid() & 31;
    f32 key[N], sc[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { sc[j] = __builtin_sqrtf(softplus(logits[lane + j * 32])); key[j] = sc[j] + bias[lane + j * 32]; }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KEEP; ++k) {
        f32 bk = key[0], bs = sc[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < N; ++j) if (key[j] > bk) { bk = key[j]; bs = sc[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi, u32 os) { const f32 o = as_f32(ok); if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; bs = as_f32(os); } };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi), xmask<1>(as_u32(bs)));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi), xmask<2>(as_u32(bs)));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi), xmask<4>(as_u32(bs)));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi), xmask<8>(as_u32(bs)));
        merge(swap16(as_u32(bk)), swap16(bi), swap16(as_u32(bs)));
        ids[k] = bi; wts[k] = bs; sum += bs;
#pragma unroll
        for (int j = 0; j < N; ++j) if (bi == (u32)(lane + j * 32)) key[j] = -__builtin_inff();
    }
    const f32 inv = 1.5f / (sum + 1e-20f);
#pragma unroll
    for (int k = 0; k < KEEP; ++k) wts[k] *= inv;
}
DEV void choose(const f32* logits, const f32* bias, u32* ids, f32* wts) { choose_of<EXPERTS, KX>(logits, bias, ids, wts); }
struct RouteArgs { const f32* logits; const f32* bias; const f32* x; const i32* table; Route* route; u8* mail; u32 seq, batch; };
KERNEL WG(32) void d_route(RouteArgs a) {
    const int lane = tid(), t = gid();
    const f32* x = a.x + (i64)t * H;
    Mail* mail = (Mail*)(a.mail + t * MAIL);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX]; i32 slots[KX];
    choose(a.logits + t * EXPERTS, a.bias, ids, wts);
    u32 cold = 0;
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = a.table[ids[k]]; cold += slots[k] < 0; }
    if (cold)
#pragma unroll 1
        for (int b = 0; b < H; b += 32 * 32) {
            f32 v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = x[b + lane + i * 32];
#pragma unroll
            for (int i = 0; i < 32; ++i) mail->x[b + lane + i * 32] = v[i];
        }
    if (lane < KX) {
        u32 id = 0; f32 wt = 0; i32 sl = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == lane) { id = ids[k]; wt = wts[k]; sl = slots[k]; }
        route->ids[lane] = mail->ids[lane] = id;
        route->wts[lane] = mail->wts[lane] = wt;
        route->slots[lane] = mail->slots[lane] = sl;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}

// A guess at the experts of the next layer, whose gate has seen the streams as they are before this layer's experts: the best ten, and how
// far each lies above the line between the sixth and the seventh, in standard deviations. Only for what is read early: it must never
// decide who calculates, because the running average depends on what came before and GPU and CPU round differently.
#define LOOK 10
#define HINT 20992
struct Hint { volatile u32 seq; u32 ids[LOOK]; f32 above[LOOK]; };
static_assert(sizeof(Mail) <= HINT && HINT + sizeof(Hint) <= MAIL);
// `logits`: this layer's, `was`: what the guess before took them for, `diff`: the usual difference, a running average. `now` and `next` are
// the same for the layer to come, `bias` is what its gate adds.
struct LookArgs { const f32* logits; const f32* was; f32* diff; const f32* now; const f32* next; const f32* bias; u8* mail; u32 seq; f32 rate; };
KERNEL WG(32) void d_look(LookArgs a) {
    constexpr int N = EXPERTS / 32;
    const int lane = tid(), t = gid();
    const f32* now = a.now + t * EXPERTS;
    Hint* hint = (Hint*)(a.mail + t * MAIL + HINT);
    f32 key[N], sum = 0, sq = 0, best[LOOK];
    u32 ids[LOOK];
#pragma unroll
    for (int j = 0; j < N; ++j) { key[j] = __builtin_sqrtf(softplus(now[lane + j * 32] + a.next[lane + j * 32])) + a.bias[lane + j * 32]; sum += key[j]; sq += key[j] * key[j]; }
    if (t == 0 && a.was)
#pragma unroll
        for (int j = 0; j < N; ++j) { const int e = lane + j * 32; a.diff[e] += a.rate * (a.logits[e] - a.was[e] - a.diff[e]); }
    const f32 mean = lane_sum<32>(sum) / EXPERTS, var = lane_sum<32>(sq) / EXPERTS - mean * mean;
#pragma unroll 1
    for (int k = 0; k < LOOK; ++k) {
        f32 bk = key[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < N; ++j) if (key[j] > bk) { bk = key[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi) { const f32 o = as_f32(ok); if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; } };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi));
        merge(swap16(as_u32(bk)), swap16(bi));
        ids[k] = bi; best[k] = bk;
#pragma unroll
        for (int j = 0; j < N; ++j) if (bi == (u32)(lane + j * 32)) key[j] = -__builtin_inff();
    }
    const f32 line = (best[KX - 1] + best[KX]) * 0.5f, per = 1.0f / __builtin_sqrtf(var + 1e-20f);
    if (lane < LOOK) {
        u32 id = 0; f32 b = 0;
#pragma unroll
        for (int k = 0; k < LOOK; ++k) if (k == lane) { id = ids[k]; b = best[k]; }
        hint->ids[lane] = id;
        hint->above[lane] = (b - line) * per;
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&hint->seq, a.seq);
}

// An expert is the file's own bytes, in VRAM as on the SSD: gate, up, down, row after row, in blocks of 256 weights that begin at any
// even address: see raw.h.
DEV constexpr i64 raw_size(int form) { return (i64)H * XM / 256 * raw_bytes(form); }
// Rows at(q) of such a matrix times x, LPR lanes x NW waves per row, RW steps per group; then fin(sum) with the results sum(q).
template <int FORM, int LPR, int NW, int RW, class At, class Fin> DEV void rawv(const f32* x, At at, Fin fin) {
    constexpr int PER = 32 / LPR;
    LDS f32 part[NW][RW * PER];
    const int l = tid(), lane = l & 31, wave = l >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
    f32x4 xv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = ((const f32x4*)(x + blk * 32))[i];
#ifdef MORE
    f32 xs[2] = {0, 0};
    if constexpr (FORM == 7)
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
#endif
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const int q = r * PER + lane / LPR;
        const Raw b = raw_block<FORM>(at(q) + (blk >> 3) * raw_bytes(FORM), blk & 7);
        f32 d[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 w = b.g.w[j];
            d[j >> 2] += (f32)(i32)(i8)w * xv[j].x; d[j >> 2] += (f32)(i32)(i8)(w >> 8) * xv[j].y; d[j >> 2] += (f32)(i32)(i8)(w >> 16) * xv[j].z; d[j >> 2] += (f32)((i32)w >> 24) * xv[j].w;
        }
#ifdef MORE
        f32 all = d[0] * b.s[0] + d[1] * b.s[1];
        if constexpr (FORM == 7) all -= xs[0] * b.o[0] + xs[1] * b.o[1];
        const f32 v = lane_sum<LPR>(all);
#else
        const f32 v = lane_sum<LPR>(d[0] * b.s[0] + d[1] * b.s[1]);
#endif
        if (sub == 0) part[wave][q] = v;
    }
    barrier();
    fin([&](int q) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q];
        return v;
    });
}
// The experts in VRAM that the tokens chose. `kind`: the form of gate and up, and FORMS times that of down. See raw::ALL in Rust.
#ifdef MORE
#define FORMS 11
#define EVERY_FORM(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8) M(9) M(10)
#else
#define FORMS 3
#endif
struct FfnArgs { const u8* arena; const Route* route; const f32* x; f32* y; const u8* w; const f32* mid; f32* u; i64 slot; i32 kind, t; };
template <int FORM> DEV void ffn1(const FfnArgs& a) {
    const int g = gid(), e = g / (XM / 2), r0 = g % (XM / 2) * 2, t = e / KX;
    const i32 slot = a.route[t].slots[e % KX];
    if (slot < 0) return;
    const u8* p = a.arena + slot * a.slot;
    rawv<FORM, 32, 5, 4>(a.x + (i64)t * H, [&](int q) { return p + (q & 1) * raw_size(FORM) + (i64)(r0 + (q >> 1)) * (H / 256 * raw_bytes(FORM)); }, [&](auto sum) {
        const int j = tid();
        if (j < 2) a.y[(i64)e * XM + r0 + j] = meet(sum(j * 2), sum(j * 2 + 1));
    });
}
KERNEL WG(160) void d_ffn1(FfnArgs a) {
#ifdef MORE
#define ONE(F) case F: ffn1<F>(a); break;
    switch (a.kind % FORMS) { EVERY_FORM(ONE) }
#undef ONE
#else
    switch (a.kind % 3) { case 0: ffn1<0>(a); break; case 1: ffn1<1>(a); break; default: ffn1<2>(a); }
#endif
}
// Their second layers, 16 rows per group, and the same of the expert that every token uses (w, mid, u; Q5_K).
template <int FORM> DEV void ffn2(const FfnArgs& a, int g) {
    const int e = g / (H / 16), r0 = g % (H / 16) * 16, t = e / KX;
    const i32 slot = a.route[t].slots[e % KX];
    if (slot < 0) return;
    const u8* p = a.arena + slot * a.slot + 2 * raw_size(a.kind % FORMS);
    rawv<FORM, 8, 9, 4>(a.x + (i64)e * XM, [&](int q) { return p + (i64)(r0 + q) * (XM / 256 * raw_bytes(FORM)); }, [&](auto sum) {
        const int j = tid();
        if (j < 16) a.y[(i64)e * H + r0 + j] = sum(j);
    });
}
KERNEL WG(288) void d_ffn2(FfnArgs a) {
    int g = gid();
    if (g < a.t * (H / 16)) {
        const i64 r0 = (i64)(g % (H / 16)) * 16;
        const int t = g / (H / 16);
#ifdef MORE
        if (is_tagged(a.w)) {
            const AnyM m = tagged(a.w);
            mulv_any<1, 8, 9, 4, false>(a.mid + (i64)t * XM, XM, m, m, H, r0, [&](auto sum) {
                const int j = tid();
                if (j < 16) a.u[(i64)t * H + r0 + j] = sum(j, 0);
            });
            return;
        }
#endif
        mulv<KR5, 1, 8, 9, 4>(a.mid + (i64)t * XM, XM, [&](int q) { return part_row<KR5, XM>(a.w, H, r0 + q); }, [&](auto sum) {
            const int j = tid();
            if (j < 16) a.u[(i64)t * H + r0 + j] = sum(j, 0);
        });
        return;
    }
    g -= a.t * (H / 16);
#ifdef MORE
#define ONE(F) case F: ffn2<F>(a, g); break;
    switch (a.kind / FORMS) { EVERY_FORM(ONE) }
#undef ONE
#else
    switch (a.kind / 3) { case 0: ffn2<0>(a, g); break; case 1: ffn2<1>(a, g); break; default: ffn2<2>(a, g); }
#endif
}
// All experts of a token together. If some are not in VRAM, the GPU waits here for the CPU's sum; nothing else ever waits for the host.
struct MergeArgs { const Route* route; const f32* part; const volatile u32* flag; const f32* cpu; f32* u; u32 seq, pad; };
KERNEL WG(256) void d_merge(MergeArgs a) {
    const int l = tid(), t = gid();
    const Route* route = a.route + t;
    const bool cold = route->n_cold != 0 && a.flag;
    if (cold) {
        if (l == 0) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
        barrier();
    }
    const f32* part = a.part + (i64)t * KX * H;
    f32 v[PARTS], u[PARTS], w[KX]; bool on[KX];
#pragma unroll
    for (int i = 0; i < PARTS; ++i) v[i] = 0;
    if (cold)
#pragma unroll
        for (int i = 0; i < PARTS; ++i) v[i] = a.cpu[(i64)t * H + i * 256 + l];
#pragma unroll
    for (int k = 0; k < KX; ++k) { on[k] = route->slots[k] >= 0; w[k] = route->wts[k]; }
#pragma unroll
    for (int i = 0; i < PARTS; ++i) u[i] = a.u[(i64)t * H + i * 256 + l];
#pragma unroll
    for (int k = 0; k < KX; ++k) if (on[k]) {
        f32 q[PARTS];
#pragma unroll
        for (int i = 0; i < PARTS; ++i) q[i] = part[(i64)k * H + i * 256 + l];
#pragma unroll
        for (int i = 0; i < PARTS; ++i) v[i] += w[k] * q[i];
    }
#pragma unroll
    for (int i = 0; i < PARTS; ++i) a.u[(i64)t * H + i * 256 + l] = v[i] + u[i];
}

// ---------------------------------------------------------------- the same for a prompt
struct PRouteArgs { const f32* logits; const f32* bias; u32* ids; f32* wts; };
KERNEL WG(32) void p_route(PRouteArgs a) {
    const int t = gid(), lane = tid();
    u32 ids[KX]; f32 wts[KX];
    choose(a.logits + (i64)t * EXPERTS, a.bias, ids, wts);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < KX; ++k) { a.ids[t * KX + k] = ids[k]; a.wts[t * KX + k] = wts[k]; }
}
// A wave's four blocks of 16 rows are two of gate and the same two of up. Row r of the tile, for groups of 128 (two waves) or 256 rows:
struct GateUp { __attribute__((device, always_inline)) int operator()(int r) const { return (r >> 6) * 32 + (r & 31) + (r >> 5 & 1) * XM; } };
template <class Store> DEV void meet_out(const Acc<4, 4>& c, Store store) {
    const int n = tid() & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token(c.t0 + j * 16, n, q), c.n0 / 2 + i * 16 + (n & 15), meet(c.c[j][i][q], c.c[j][i + 2][q]));
}
// The expert that every token uses, first half: y [T][XM]. `shared_tokens` in model.rs knows the tokens of a group. With all formats in
// one kernel there are not enough registers for two roles.
struct PSharedArgs { const u8* w; const f16* x; f16* y; i32 T, pad; };
KERNEL WG(256) void p_shared1(PSharedArgs a) {
#ifdef MORE
    constexpr int TOKENS = 256;
    LDS Tile<TOKENS, 128, 32> m;
#else
    constexpr int TOKENS = 128;
    LDS Tile<TOKENS, 128, ROLE_COLUMNS> m[2];
#endif
    const int g = gid(), t0 = gidy() * TOKENS;
    Acc<4, 4> c;
    const auto x = [&](int t) { return a.x + (i64)(t0 + t) * H; };
#ifdef MORE
    if (is_tagged(a.w)) gemm_any<true, 4, 2>(m, a.w, H, g * 64, XM, a.T - t0, x, c, GateUp{});
    else gemm<KR5, 4, 2, 4, 4, 32>(m, a.w, 0, H, g * 64, 2 * XM, a.T - t0, x, c, 0, GateUp{});
#else
    gemm_roles<KR5, 2, 2, 4, 4, ROLE_COLUMNS>(m, a.w, 0, H, g * 64, 2 * XM, a.T - t0, x, c, GateUp{});
    if (multiplies(128))
#endif
    meet_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * XM + g * 64 + r] = (f16)v; });
}
// Routed experts: up to 128 tokens of one expert per group. task = token * 6 + rank.
struct Group { const u8* expert; u32 off; u32 cnt; };
struct ExpertArgs { const Group* groups; const u32* tasks; const f16* x; f16* inter; f16* part; i32 kind, pad; };
// Calls mul(format) with the raw format number `f` of an expert's matrix.
template <class Mul> DEV void raw_pick(int f, Mul mul) {
#ifdef MORE
#define ONE(F) case F: mul(FormatOf<(F < 3 ? RAW0 + F : RAW3 + F - 3)>{}); break;
    switch (f) { EVERY_FORM(ONE) }
#undef ONE
#else
    switch (f) { case 0: mul(FormatOf<RAW0>{}); break; case 1: mul(FormatOf<RAW1>{}); break; default: mul(FormatOf<RAW2>{}); }
#endif
}
#define FEW_ROWS (!RDNA2)                   // most groups are not full: see gemm.h. On RDNA 2 it would take hundreds of registers too many
KERNEL WG(256) void p_expert1(ExpertArgs a) {
    const Group g = a.groups[gidy()];
    const int y = gid();
    Acc<4, 4> c;
    LDS Tile<128, 256, 32, 2> m;
    LDS u32 token[128];
    if (tid() < g.cnt) token[tid()] = a.tasks[g.off + tid()] / KX;
    barrier();
    raw_pick(a.kind % FORMS, [&](auto f) { gemm<decltype(f)::FMT, 2, 4, 4, 4, 32, FEW_ROWS>(m, g.expert, 0, H, y * 128, 2 * XM, g.cnt, [&](int t) { return a.x + (i64)token[t] * H; }, c, 0, GateUp{}); });
    meet_out(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * XM + y * 128 + r] = (f16)v; });
}
KERNEL WG(256) void p_expert2(ExpertArgs a) {
    LDS Tile<128, 256, 32, 2> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
    const u8* w = g.expert + 2 * raw_size(a.kind % FORMS);
    raw_pick(a.kind / FORMS, [&](auto f) { gemm<decltype(f)::FMT, 2, 4, 4, 4, 32, FEW_ROWS>(m, w, 0, XM, r0, H, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * XM; }, c); });
    gemm_out(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * H + r0 + r] = (f16)v; });
}
// Adds a token's experts to u, which has the one that all use: those of the GPU by their weights, then the CPU's sum of its own.
struct PMergeArgs { const f32* wts; const u8* on; const f16* part; const f32* cpu; f32* u; };
KERNEL WG(256) void p_merge(PMergeArgs a) {
    const int l = tid(), t = gid();
    f32 v[PARTS];
    bool on[KX], all = true;
#pragma unroll
    for (int k = 0; k < KX; ++k) { on[k] = a.on[t * KX + k] != 0; all &= on[k]; }
#pragma unroll
    for (int i = 0; i < PARTS; ++i) v[i] = 0;
    if (a.cpu && !all)
#pragma unroll
        for (int i = 0; i < PARTS; ++i) v[i] = a.cpu[(i64)t * H + i * 256 + l];
#pragma unroll
    for (int k = 0; k < KX; ++k) if (on[k]) {
        const f32 w = a.wts[t * KX + k];
#pragma unroll
        for (int i = 0; i < PARTS; ++i) v[i] += w * (f32)a.part[((i64)t * KX + k) * H + i * 256 + l];
    }
#pragma unroll
    for (int i = 0; i < PARTS; ++i) a.u[(i64)t * H + i * 256 + l] += v[i];
}

// ================================================================ the guesser
#include "deepguess.h"

// ================================================================ picture reader
#include "deepeyes.h"
