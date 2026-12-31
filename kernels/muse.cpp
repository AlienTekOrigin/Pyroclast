// Pyroclast GPU kernels for Muse Glimmer 1.5 30B on RDNA 2, 3 and 4 (wave32): a dense model, all of it in VRAM.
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

// 4-bit weights q as the f16 numbers q * 2^-24, the smallest there are: no subtraction, fewer registers. It needs matrix units that do not
// take such numbers for 0. RDNA 3 passes `check` with it. On RDNA 2 and 4 nobody has run it yet: they subtract 8 as before.
#if RDNA2 || RDNA4
constexpr bool TINY = false;
#else
constexpr bool TINY = true;
#endif
// Weights 16 h + fa_col(n, 0 ..) of a block of 32 as whole numbers, exact in f16: q (8 bits), q - 8 or TINY q (4 bits), q - 32 (6 bits).
template <int FMT> DEV Operand whole_numbers(const u32x4* v, u32x2 e, int h, int n) {
    f16x2 p[FA_OP / 2];
#pragma unroll
    for (int i = 0; i < FA_OP / 4; ++i) {
        const int k = FA_OP == 8 ? i + (n >> 4) * 2 : i;
        u32 c;
        f16 off;
        if constexpr (FMT == Q8T) { c = v[h][k] ^ 0x80808080u; off = (f16)1152; }
        else { c = kq_codes<BITS_OF<FMT>>(v[0][k], e.x, e.y, k, h != 0); off = FMT != K6T ? (f16)1032 : (f16)1056; }
        if constexpr (FMT == K4T && TINY) {
            p[2 * i] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, c, 0x04010400u));
            p[2 * i + 1] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, c, 0x04030402u));
        } else {
            p[2 * i] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - off;
            p[2 * i + 1] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - off;
        }
    }
    return __builtin_bit_cast(Operand, p);
}
// Where the scales of 256 weights lie: like the weights, 128 rows side by side.
DEV i64 sup_at(int K, int row, int c) { return ((i64)(row >> 7) * (K >> 8) + c) * 128 + (row & 127); }
// What a lane reads for one step of 32 columns: its token's inputs and its row of each of Q groups of 16 rows.
template <int FMT, int Q> struct Step { Operand x[2]; u32x4 v[Q][FMT == Q8T ? 2 : 1]; u32 sc[Q]; f16x2 sup[Q]; u32x2 e[Q]; f32x8 sx; };

// NC waves share the columns, NR waves the 128 rows of a group. Leaves the shares of the sums in `part`: [share][token][row].
// AHEAD: steps on their way while one is worked on. Few rows need many shares and much ahead, or too little is read at a time.
template <int C, int R, int Q, int AHEAD> struct Shape { static constexpr int MC = C, MR = R, MQ = Q, ROWS = R * Q * 16, DEEP = AHEAD, GROUP = C * R * 32; typedef f32 Parts[C][16][ROWS]; };
// The columns can also be cut into `parts` for as many groups (second dimension of the launch): a matrix of few rows makes too few
// groups for all compute units. Each part leaves its own result, 16 tokens apart; m_turn adds them.
template <int FMT, class S> DEV void mul16(const MulArgs& a, typename S::Parts& part) {
    constexpr int MC = S::MC, MQ = S::MQ, MROWS = S::ROWS, DEEP = S::DEEP;
    const int l = tid(), n = l & 31, r = n & 15, wave = l >> 5, c = wave % MC, h = wave / MC;
    const int steps = a.K / 32 / MC / (a.parts > 1 ? a.parts : 1), s0 = (gidy() * MC + c) * steps, row = gid() * MROWS + h * MQ * 16 + r;
    const i64 tile = (i64)(row >> 7) * (a.K >> 5) * 128 + (row & 127);
    const KParts p = kq_parts(a.w, (i64)a.N * a.K);
    const int lead = mm_lead(n, r);
    const f16* x = a.x + (i64)(lead < a.T ? lead : a.T - 1) * a.K + fa_col(n, 0);   // rows past the last token: any numbers do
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
                o.sup[q] = ((const f16x2*)p.sup)[sup_at(a.K, row + q * 16, s >> 3)];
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
            f32x8 u = mmul_led(now.x[0], w0, none);
            if constexpr (FMT == K6T) {                    // a scale for each 16 weights
                const KScale k = kq_scale<6>(now.sc[q], now.sup[q]);
                acc[q] += u * k.a0;
                acc[q] += mmul_led(now.x[1], w1, none) * k.a1;
            } else {
                u = mmul_led(now.x[1], w1, u);
                if constexpr (FMT == K4T) {                // weight = a q - c = a (q - 8) - (c - 8 a)
                    const KScale k = kq_scale<4>(now.sc[q], now.sup[q]);
                    acc[q] += u * (TINY ? k.a0 * 16777216.0f : k.a0); // 2^24: exact
                    acc[q] -= now.sx * (TINY ? k.c0 : k.c0 - 8.0f * k.a0);
                } else acc[q] += u * (f32)__builtin_bit_cast(f16, (u16)now.sc[q]);
            }
        }
#pragma unroll
        for (int i = 0; i < DEEP; ++i) line[i] = line[i + 1];
    }
#pragma unroll
    for (int q = 0; q < MQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) part[c][mm_token(0, n, i)][(h * MQ + q) * 16 + r] = acc[q][i];
    barrier();
}
template <class S> DEV f32 whole_sum(const typename S::Parts& part, int row, int t) {
    f32 v = part[0][t][row];
#pragma unroll
    for (int c = 1; c < S::MC; ++c) v += part[c][t][row];
    return v;
}
template <int FMT, class S, class Out> DEV void mul_all(const MulArgs& a, Out out) {
    LDS typename S::Parts part;
    mul16<FMT, S>(a, part);
    const int row0 = gid() * S::ROWS;
#pragma unroll
    for (int j = tid(); j < S::ROWS * 16; j += S::MC * S::MR * 32) {
        const int r = j % S::ROWS, t = j / S::ROWS;
        if (t < a.T && row0 + r < a.stride) out(t, row0 + r, whole_sum<S>(part, r, t));
    }
}
// Measured on an RX 7900 XTX with the model's weights, for each kind of matrix. The steps (K / 32) must divide by shares times parts.
typedef Shape<4, 1, 2, 3> InQ8;                            // 128 lanes, 32 rows a group
#if RDNA2                                                  // `q4_shapes` in src/muse/engine.rs
typedef Shape<8, 1, 4, 2> InDown;                          // 256 lanes, 64 rows
typedef InDown InPair;
#else
typedef Shape<16, 1, 2, 2> InDown;                         // 512 lanes, 32 rows; 3 parts
typedef Shape<16, 1, 4, 1> InPair;                         // 512 lanes, 64 rows
#endif
typedef Shape<4, 2, 4, 1> InHead;                          // 256 lanes, 128 rows
// y: [part][16 tokens][stride], `stride` being also the number of real rows.
KERNEL WG(128) void d_mul_q8(MulArgs a) { mul_all<Q8T, InQ8>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InDown::GROUP) void d_mul_k4(MulArgs a) { mul_all<K4T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InPair::GROUP) void d_mul_k4_p(MulArgs a) { mul_all<K4T, InPair>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(InDown::GROUP) void d_mul_k6(MulArgs a) { mul_all<K6T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
// The output head; its scores are bent into -20 .. 20.
DEV f32 bend(f32 v) { return 20.0f * __ocml_tanh_f32(v * (1.0f / 20.0f)); }
KERNEL WG(256) void d_head(MulArgs a) { mul_all<Q8T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = bend(v * a.scale); }); }
KERNEL WG(256) void d_head_k4(MulArgs a) { mul_all<K4T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = bend(v * a.scale); }); }
// Gate and up together: 32 rows of one, 32 of the other, and so on. silu(gate) * up goes on as the next input, with its sums.
template <int FMT> DEV void ffn(const MulArgs& a) {
    LDS InPair::Parts part;
    mul16<FMT, InPair>(a, part);
#if RDNA2
    const int l = tid(), n = l & 31;
#pragma unroll
    for (int j = l >> 5; j < InPair::ROWS / 4; j += InPair::GROUP / 32) {
        const int t = j & 15, p = j >> 4, at = (gid() * (InPair::ROWS / 64) + p) * 32;
        if (t >= a.T) continue;
        const f32 g = whole_sum<InPair>(part, p * 64 + n, t), u = whole_sum<InPair>(part, p * 64 + 32 + n, t);
#else
    const int l = tid(), n = l & 31, at = gid() * 32;
#pragma unroll
    for (int t = l >> 5; t < 16; t += 16) {
        if (t >= a.T) continue;
        const f32 g = whole_sum<InPair>(part, n, t), u = whole_sum<InPair>(part, 32 + n, t);
#endif
        const f16 v = (f16)(silu(g) * u * MID);
        const f32 sum = lane_sum<32>((f32)v);
        ((f16*)a.y)[(i64)t * a.stride + at + n] = v;
        if (n == 0 && a.sy) a.sy[(at >> 5) * 16 + slot_of(t)] = sum;
    }
}
KERNEL WG(InPair::GROUP) void d_ffn1(MulArgs a) { ffn<K4T>(a); }

// ================================================================ prompts: matrix times many tokens
// A workgroup takes 128 tokens x 128 rows, a tile of the weights, 32 columns at a time: a lane turns one block of 32 weights into f16,
// four waves share the operands. As `gemm`, but for the way to the weights: 5 to 10% faster, with the same results to the last bit.
// Or 256 rows and eight waves (ROWS), the kernels named _tall: the inputs are fetched for twice as many rows, which leaves the card more of its
// power for the products. For long prompts, as short ones make too few such groups.
// The next step's numbers are fetched into registers while this one multiplies: 2% faster. The products then run at 46 to 50 T multiply-adds/s;
// a loop of nothing but products of such numbers reaches 60 on an RX 7900 XTX, held back by its power limit.
// Tried without gain: 256 tokens or 512 rows a group, smaller groups, 64 columns at a time, inputs laid out in tiles, whole numbers as weights
// with the scales applied to the sums.
struct Coded { u32x4 a, b; u16 sc; f16x2 sup; u32 e0, e1; };
template <int FMT> DEV Coded coded(const u8* w, const u8* s, const KParts& p, int K, int row, int col) {
    const i64 b = (i64)(row >> 7) * (K >> 5) * 128 + (i64)(col >> 5) * 128 + (row & 127);
    Coded c;
    if constexpr (FMT == Q8T) { c.a = ((const u32x4*)w)[b * 2]; c.b = ((const u32x4*)w)[b * 2 + 1]; c.sc = ((const u16*)s)[b]; }
    else if constexpr (FMT == Z4T) { c.a = ((const u32x4*)w)[b]; c.sc = ((const u16*)s)[b]; c.e0 = c.e1 = 0; }
    else {
        constexpr int BITS = FMT == K4T ? 4 : 6;
        c.a = ((const u32x4*)p.low)[b];
        c.sc = p.sc[b];
        c.sup = ((const f16x2*)p.sup)[sup_at(K, row, col >> 8)];
        c.e0 = c.e1 = 0;
        if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b]; c.e0 = e.x; c.e1 = e.y; }
    }
    return c;
}
template <int FMT> DEV void decoded(const Coded& c, f16x8 (&e)[4]) {
    if constexpr (FMT == Q8T) {
        const f16 sc = __builtin_bit_cast(f16, c.sc);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u32 b = (i < 4 ? c.a[i] : c.b[i - 4]) ^ 0x80808080u;
            const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
            f16x8& d = e[i >> 1];
            const int o = (i & 1) * 4;
            d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
        }
    } else {
        constexpr int BITS = BITS_OF<FMT>;
        KScale k;
        if constexpr (FMT == Z4T) { const f32 sc = (f32)__builtin_bit_cast(f16, c.sc); k = {sc, sc, 8.0f * sc, 8.0f * sc}; }
        else k = kq_scale<BITS>(c.sc, c.sup);
        const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u32 q = kq_codes<BITS>(c.a[i], c.e0, c.e1, i, h);
                const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, q, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, q, 0x04030402u));
                const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                f16x8& d = e[h * 2 + (i >> 1)];
                const int at = (i & 1) * 4;
                d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
            }
    }
}
template <int T, int N, int KS> struct MuseTile { f16x8 x[KS / 8][T + 2]; f16x8 w[KS / 8][N]; };
template <int FMT, int ROWS, int N, class Out> DEV void pmul_body(const MulArgs& a, MuseTile<128, ROWS, 32>& m, int t0, int r0, int cnt, Out out) {
    const int l = tid(), wave = l >> 5, n = l & 15, lead = mm_lead(l, n), K = a.K;
    const int tw = (wave & 1) * 64, rw = (wave >> 1) * 64; // the first token and row of this wave
    const KParts parts = kq_parts(a.w, (i64)a.N * K);
    Acc<N, 4> acc;
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f16x8 v[512 / ROWS]; Coded c;                          // a lane fetches 8 columns of a few tokens and 32 of one row
    auto inputs = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 512 / ROWS; ++i) {
            const int q = l + i * ROWS, t = q >> 2, off = (q & 3) * 8;
            v[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) v[i] = *(const f16x8*)(a.x + (i64)(t0 + t) * K + k0 + off);
        }
    };
    auto weights = [&](int k0) __attribute__((always_inline)) { c = coded<FMT>(a.w, a.s, parts, K, r0 + l, k0); };
    inputs(0);
    weights(0);
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 512 / ROWS; ++i) { const int q = l + i * ROWS; m.x[q & 3][q >> 2] = v[i]; }
        f16x8 e[4];
        decoded<FMT>(c, e);
#pragma unroll
        for (int j = 0; j < 4; ++j) m.w[j][l] = e[j];
        barrier();
        // the next step's numbers are on their way while this one multiplies
        if (k0 + 32 < K) { inputs(k0 + 32); weights(k0 + 32); }
        if (tw < cnt)
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            Operand fb[4];
#if RDNA4
            const int half = (l >> 4) & 1;                 // a lane needs only its 8 of the 16 columns
#endif
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int at = rw + i * 16 + n;
#if RDNA4
                fb[i] = m.w[st * 2 + half][at];
#else
                fb[i].lo = m.w[st * 2][at]; fb[i].hi = m.w[st * 2 + 1][at];
#endif
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {                  // the inputs one after the other: fewer registers
                const int at = tw + j * 16 + lead;
                Operand fa;
#if RDNA4
                fa = m.x[st * 2 + half][at];
#else
                fa.lo = m.x[st * 2][at]; fa.hi = m.x[st * 2 + 1][at];
#endif
#pragma unroll
                for (int i = 0; i < 4; ++i) acc.c[j][i] = mmul_led(fa, fb[i], acc.c[j][i]);
            }
        }
        barrier();
    }
    out(t0, r0, acc);
}
// SHORT: for prompts of up to 48 tokens, as when a chat goes on with a short question. Only the pieces of 16 tokens that exist are
// worked out, which more than halves the time. Kernels of their own, so that nothing changes for long prompts.
template <int FMT, int ROWS, bool SHORT = false, class Out> DEV void pmul(const MulArgs& a, Out out) {
    LDS MuseTile<128, ROWS, 32> m;
    const int t0 = (a.parts > 1 ? gidy() : gid()) * 128, r0 = (a.parts > 1 ? gid() : gidy()) * ROWS, cnt = a.T - t0; // see `launch_mul`
    if constexpr (!SHORT) pmul_body<FMT, ROWS, 4>(a, m, t0, r0, cnt, out);
    else if (cnt <= 16) pmul_body<FMT, ROWS, 1>(a, m, t0, r0, cnt, out);
    else if (cnt <= 32) pmul_body<FMT, ROWS, 2>(a, m, t0, r0, cnt, out);
    else pmul_body<FMT, ROWS, 3>(a, m, t0, r0, cnt, out);
}
// The output follows the 64-token waves of `pmul_body`, including its inactive second token wave.
template <int P, int Q, class Store> DEV void pmul_out(const Acc<P, Q>& c, Store store) {
    const int l = tid(), wave = l >> 5, n = l & 31;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token((wave & 1) * 64 + j * 16, n, q), (wave >> 1) * 64 + i * 16 + (n & 15), c.c[j][i][q]);
}
template <int FMT, int ROWS, bool SHORT = false> DEV void pmul_plain(const MulArgs& a) {
    pmul<FMT, ROWS, SHORT>(a, [&](int t0, int r0, const auto& c) {
        pmul_out(c, [&](int t, int r, f32 v) { if (t0 + t < a.T && r0 + r < a.stride) a.y[(i64)(t0 + t) * a.stride + r0 + r] = v * a.scale; });
    });
}
KERNEL WG(128) void p_mul_q8(MulArgs a) { pmul_plain<Q8T, 128>(a); }
KERNEL WG(128) void p_mul_k4(MulArgs a) { pmul_plain<K4T, 128>(a); }
KERNEL WG(128) void p_mul_k6(MulArgs a) { pmul_plain<K6T, 128>(a); }
KERNEL WG(128) void p_mul_z4(MulArgs a) { pmul_plain<Z4T, 128>(a); }        // the draft model's intake
KERNEL WG(128) void p_mul_q8_short(MulArgs a) { pmul_plain<Q8T, 128, true>(a); }
KERNEL WG(128) void p_mul_k4_short(MulArgs a) { pmul_plain<K4T, 128, true>(a); }
KERNEL WG(128) void p_mul_k6_short(MulArgs a) { pmul_plain<K6T, 128, true>(a); }
KERNEL WG(256) void p_mul_q8_tall(MulArgs a) { pmul_plain<Q8T, 256>(a); }
KERNEL WG(256) void p_mul_k4_tall(MulArgs a) { pmul_plain<K4T, 256>(a); }
KERNEL WG(256) void p_mul_k6_tall(MulArgs a) { pmul_plain<K6T, 256>(a); }
template <int P> DEV void ffn1_out(const MulArgs& a, int t0, int r0, const Acc<P, 4>& c) {
    const int l = tid(), wave = l >> 5, n = l & 31, at = r0 / 2 + (wave >> 1) * 32 + (n & 15);
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const i64 t = t0 + mm_token((wave & 1) * 64 + j * 16, n, i);
                if (t < a.T) ((f16*)a.y)[t * a.stride + at + q * 16] = (f16)(silu(c.c[j][q][i]) * c.c[j][q + 2][i] * MID);
            }
}
template <int ROWS, bool SHORT = false> DEV void pmul_ffn(const MulArgs& a) {
    pmul<K4T, ROWS, SHORT>(a, [&](int t0, int r0, const auto& c) { ffn1_out(a, t0, r0, c); });
}
KERNEL WG(128) void p_ffn1(MulArgs a) { pmul_ffn<128>(a); }
KERNEL WG(128) void p_ffn1_short(MulArgs a) { pmul_ffn<128, true>(a); }
KERNEL WG(256) void p_ffn1_tall(MulArgs a) { pmul_ffn<256>(a); }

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
// Tokens from the Q4_K table in RAM, normed unless `plain`.
KERNEL WG(256) void m_embed_k4(EmbedArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid();
    f32 v[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0;
    if (l < LANES) {
        const int sup = l >> 3, c = l & 7;
        const u8* b = a.table + (i64)a.ids[t] * (WIDE / 256 * 144) + sup * 144;
        const f32 d = (f32) * (const f16*)b, mn = (f32) * (const f16*)(b + 2);
        const u8* s = b + 4;
        u32 sc6, low6;
        if (c < 4) { sc6 = s[c] & 63; low6 = s[c + 4] & 63; }
        else { const int j = c - 4; sc6 = (s[j + 8] & 15) | ((u32)(s[j] >> 6) << 4); low6 = (s[j + 8] >> 4) | ((u32)(s[j + 4] >> 6) << 4); }
        const f32 a0 = d * (f32)sc6, o0 = mn * (f32)low6;
        const u8* qs = b + 16 + (c >> 1) * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const u32 q = (c & 1) ? (qs[i] >> 4) : (qs[i] & 15);
            v[i] = a0 * (f32)q - o0;
        }
    }
    f32 k = rsqrt(mean_square(r, [&](int i) { return v[i]; }) + 1e-5f);
    if (a.plain) k = 1;
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.h[(i64)t * WIDE + l * 32 + i] = v[i] * k;
}
// Block sums of up to 16 f16 rows: what the K4T decode kernels need for the low part of Q4_K weights.
// 8 lanes per 32-element block (f16x4 each) for 100% coalesced loads.
struct SumsArgs { const f16* x; f32* sx; i32 K; };
KERNEL WG(256) void m_sums(SumsArgs a) {
    const int t = gid(), l = tid(), sub = l & 7, blocks = a.K >> 5;
    for (int b = l >> 3; b < blocks; b += 32) {
        const f16x4 v = *(const f16x4*)(a.x + (i64)t * a.K + b * 32 + sub * 4);
        const f32 s = lane_sum<8>((f32)v.x + (f32)v.y + (f32)v.z + (f32)v.w);
        if (sub == 0) a.sx[b * 16 + slot_of(t)] = s;
    }
}
// Ends one half of a block and begins the next: h += norm(y) * wy; x = norm(h) * wx, with the sums of x for `mul16` (sx may be 0).
// y may be 0. `tap`: a copy of h for the draft model, whose input is TAPS of them side by side, or 0.
// Coalesced layout: 8 lanes per 32-element block (f32x4 each), 32 blocks per step across 256 threads (208 = 6 * 32 + 16).
#define TAPS 5
struct TurnArgs { const f32* y; const f32* wy; f32* h; const f32* wx; f16* x; f32* sx; f16* tap; i32 parts; };
KERNEL WG(256) void m_turn(TurnArgs a) {
    LDS f32 r[2][8];
    const int t = gid(), l = tid(), w = l >> 5, b0 = l >> 3, sub = l & 7, some = b0 < 16 ? 7 : 6;
    const int off0 = b0 * 32 + sub * 4;
    auto rms = [&](const f32x4 (&v)[7], int slot) {
        f32 s = 0;
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) s += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
        s = lane_sum<32>(s);
        if ((l & 31) == 0) r[slot][w] = s;
        barrier();
        s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) s += r[slot][i];
        return s * (1.0f / WIDE);
    };
    f32x4* hp = (f32x4*)(a.h + (i64)t * WIDE + off0);
    f32x4 h[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) h[j] = hp[j * 256];
    if (a.y) {
        const f32x4 *yp = (const f32x4*)(a.y + (i64)t * WIDE + off0), *wy = (const f32x4*)(a.wy + off0);
        f32x4 y[7];
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) y[j] = yp[j * 256];
#pragma unroll 1
        for (int p = 1; p < a.parts; ++p)
#pragma unroll
            for (int j = 0; j < 7; ++j) if (j < some) y[j] += yp[(i64)p * 4 * WIDE + j * 256];
        const f32 k = rsqrt(rms(y, 0) + 1e-8f);
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) { h[j] += y[j] * k * wy[j * 256]; hp[j * 256] = h[j]; }
    }
    auto small = [](f32x4 v) { return (f16x4){(f16)v.x, (f16)v.y, (f16)v.z, (f16)v.w}; };
    if (a.tap) {
        f16x4* tp = (f16x4*)(a.tap + (i64)t * TAPS * WIDE + off0);
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) tp[j * 256] = small(h[j]);
    }
    if (!a.wx) return;
    const f32 k = rsqrt(rms(h, 1) + 1e-5f);
    const f32x4* wx = (const f32x4*)(a.wx + off0);
    f16x4* xp = (f16x4*)(a.x + (i64)t * WIDE + off0);
    f16x4 ov[7];
#pragma unroll
    for (int j = 0; j < 7; ++j) if (j < some) { ov[j] = small(h[j] * k * wx[j * 256]); xp[j * 256] = ov[j]; }
    if (a.sx) {
#pragma unroll
        for (int j = 0; j < 7; ++j) if (j < some) {
            const f32 s = lane_sum<8>((f32)ov[j].x + (f32)ov[j].y + (f32)ov[j].z + (f32)ov[j].w);
            if (sub == 0) a.sx[(j * 32 + b0) * 16 + slot_of(t)] = s;
        }
    }
}

// The same for prompts. A lane has pieces of 4 values 128 apart, so that a wave reads and writes whole lines: three times as fast.
KERNEL WG(224) void p_turn(TurnArgs a) {
    LDS f32 r[2][7];
    const int t = gid(), l = tid(), w = l >> 5, at = w * 1024 + (l & 31) * 4, some = w < 6 ? 8 : 4;
    f32x4* hp = (f32x4*)(a.h + (i64)t * WIDE + at);
    auto rms = [&](const f32x4 (&v)[8], int slot) {
        f32 s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < some) s += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
        s = lane_sum<32>(s);
        if ((l & 31) == 0) r[slot][w] = s;
        barrier();
        s = 0;
#pragma unroll
        for (int i = 0; i < 7; ++i) s += r[slot][i];
        return s * (1.0f / WIDE);
    };
    f32x4 h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j < some) h[j] = hp[j * 32];
    if (a.y) {
        const f32x4 *yp = (const f32x4*)(a.y + (i64)t * WIDE + at), *wy = (const f32x4*)(a.wy + at);
        f32x4 y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < some) y[j] = yp[j * 32];
        const f32 k = rsqrt(rms(y, 0) + 1e-8f);
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < some) { h[j] += y[j] * k * wy[j * 32]; hp[j * 32] = h[j]; }
    }
    auto small = [](f32x4 v) { return (f16x4){(f16)v.x, (f16)v.y, (f16)v.z, (f16)v.w}; };
    if (a.tap)
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j < some) ((f16x4*)(a.tap + (i64)t * TAPS * WIDE + at))[j * 32] = small(h[j]);
    if (!a.wx) return;
    const f32 k = rsqrt(rms(h, 1) + 1e-5f);
    const f32x4* wx = (const f32x4*)(a.wx + at);
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j < some) ((f16x4*)(a.x + (i64)t * WIDE + at))[j * 32] = small(h[j] * k * wx[j * 32]);
}

#include "kvq.h"
// ================================================================ attention
// y: [token][QKGV], rows in the order queries, gates, keys, values. Keys and values are kept as f16, by position modulo `ring`:
// k [slot][key head][HD], v [slot / 4][key head][HD][slot % 4]. `turns`: turns per position of each pair, or 0 for layers without.
// Guesses can branch: a pass is then a tree of tokens, and each sees only those it follows. depth: a token's place after the first;
// way: which token of the pass is the one it follows at each depth, 4 bits each. The keys of token t lie in the slot of pos + t until
// m_move has put the ones that came true in order. Every key goes through the arithmetic where it would without branches: same bits.
struct Tree { u64 way[16]; u8 depth[16]; i32 on, pad; };
struct AttnArgs { const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f32* q; f32* part; f32* dots; f16* x; f32* sx; i32 pos, window, ring, T; Tree tree; };
extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);
KERNEL WG(128) void a_prep(AttnArgs a) {
    LDS f32 r[4];
    const int g = gid(), t = gidy(), d = tid(), key = g - HEADS, pos = a.pos + (a.tree.on ? a.tree.depth[t] : t), slot = (a.pos + t) % a.ring;
    const f32* y = a.y + (i64)t * QKGV;
    const f32 x = y[key < 0 ? g * HD + d : 2 * HEADS * HD + key * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + 1e-5f);
    f32 o = x * k * (key < 0 ? a.wq : a.wk)[d];
    if (a.turns) {                                         // turns the pairs (2i, 2i + 1) via DPP (0 LDS, 0 barrier)
        f32 pair = as_f32(xmask<1>(as_u32(o)));
        __asm__ volatile("" : "+v"(pair));               // keeps the exchange out of a branch, where half of the lanes would be off
        const double turn = (double)pos * a.turns[d >> 1];
        const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
        const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
        o = d & 1 ? pair * sn + o * cs : o * cs - pair * sn;
    }
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = o; return; }
    a.k[((i64)slot * KEYH + key) * HD + d] = (f16)o;
    a.v[(((i64)(slot >> 2) * KEYH + key) * HD + d) * 4 + (slot & 3)] = (f16)y[(2 * HEADS + KEYH + key) * HD + d];
}

// a_prep for keys and values with fewer bits, in layers without `turns`.
template <int KV> DEV void prep_less(const AttnArgs& a) {
    LDS f32 r[4], v[HD];
    const int g = gid(), t = gidy(), d = tid(), key = g - HEADS, slot = (a.pos + t) % a.ring;
    const f32* y = a.y + (i64)t * QKGV;
    const f32 x = y[key < 0 ? g * HD + d : 2 * HEADS * HD + key * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + 1e-5f);
    const f32 o = hadamard(key < 0 ? x * k * a.wq[d] : (f32)(f16)(x * k * a.wk[d]), v);
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = o * (1.0f / 16.0f); return; }       // 1/16 and 1/8: together 1/128
    kq_put_key<K_BITS<KV>>((u8*)qk_rec<KV>(a.k, slot, key), d, kq_code<K_BITS<KV>>(o * (1.0f / 8.0f)));
    const f32 u = hadamard((f32)(f16)y[(2 * HEADS + KEYH + key) * HD + d], v);
    kq_put_value<V_BITS<KV>>((u8*)qv_rec<KV>(a.v, slot, key), d, slot & 3, kq_code<V_BITS<KV>>(u * (1.0f / 8.0f)));
}

// One workgroup per token, 8 of its heads and eighth of the keys, 16 keys at a time, softmax on the fly: `flash` of qwen4.cpp,
// where the comments are, for this model's sizes and with a window. a_sum joins the eighths.
// Both kinds of kernels must round alike, so nothing here is left to the compiler. chance(x) = e^x for x <= 0: what it is off by, |x| e^x
// of a unit in the last place of 1, is less than the sum of all chances is rounded by.
DEV f32 chance(f32 x) { return __builtin_amdgcn_exp2f(x * 1.4426950408889634f); }
DEV f32 whole_score(f32 parts, f32 down) {
#pragma clang fp contract(off)
    return parts * down;
}
DEV f32 lane_f32(f32 v, int lane) { return as_f32(__builtin_amdgcn_readlane(as_u32(v), lane)); }
#define FA_SPLIT 8
// A lane's part of a wave's N operands, from one head of a key; d0: the wave's first element.
// RDNA 2 multiplies keys of 8 bits as they are, four in an instruction. The query is a whole number of 16 bits, in two parts of 8: its rounding is
// 1/65000 of the head's largest element, far below that of the keys.
[[maybe_unused]] constexpr f32 WHOLE_MOST = 32600.0f;                       // the upper part of a larger one would not fit
// Switched off: it is faster, but it rounds more than the kernels of the other cards do.
template <int KV> constexpr bool WHOLE_KEYS = false;
// There, chances are one f16 instead of two, half the products, but for steps with one above ONE_MOST of the largest so far: 1/4096 of a large chance
// shows in values that are much larger than the others.
[[maybe_unused]] constexpr f32 ONE_MOST = 0.125f;
template <bool ONE> struct Heads { typedef f32x8 Sums; };
template <> struct Heads<true> { typedef f32x4 Sums; };
template <int KV> using Sums = typename Heads<WHOLE_KEYS<KV>>::Sums;
// Four elements of a query, times `up`: their upper parts (lanes 0 .. 7) or their lower ones.
DEV u32 whole_query(const f32* q, f32 up, bool upper) {
    u32 o = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const i32 x = (i32)__builtin_rintf(q[j] * up);
        o |= (u32)((upper ? (x + 128) >> 8 : x) & 255) << (8 * j);
    }
    return o;
}
#if RDNA2
// Scores of a step's 8 positions from N operands of keys; `d`: the keys' scale in each of the 8 lanes that lend them.
template <int N> DEV f32x8 whole_dots(const u32 (&k)[N][4], const u32 (&q)[N][4], f32x8 d) {
    i32 c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < N; ++s)
#pragma unroll
        for (int i = 0; i < 4; ++i) dots4_of(k[s][i], q[s][i], c);
    f32x8 o;
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = (f32)c[i] * d[i];
    return o;
}
#endif
template <int KV, int N> DEV void keys_of(const u8* rec, int d0, int half, Operand* ko) {
    constexpr int B = K_BITS<KV>;
#pragma unroll
    for (int s = 0; s < N; ++s) {
        u32 w[KQ_WORDS<B>];
        kq_fetch<B>(rec, d0 / 16 + s, half, w);
        ko[s] = kq_operand<B>(w, half, kq_scale<B>(rec, d0 / 16 + s));
    }
}
// In the layers without a window all tokens of a pass share the keys and values they fetch. The keys are cut at multiples of `unit`, wherever the pass
// begins: a_long does the whole units before it for 4 tokens at a time and for each token the rest, with the same steps, so
// a token's result has the same bits whatever else is in its pass. `window` holds the unit there.
DEV int far_units(const AttnArgs& a) { return a.pos / a.window; }
DEV int all_units(const AttnArgs& a) { return (a.pos + a.T - 1) / a.window + 1; }
// WHO: a kernel that calls it with a number of its own gets a copy of its own, so that the others keep their instructions.
template <int FA_W, bool NEAR, int KV = KV_F16, int WHO = 0> DEV void one_token(const AttnArgs& a, int group, int t, f32 (&ex)[2][FA_W][8][32], i32 pos0 = -1, i64 kv_off = 0) {
    constexpr int FA_S = HD / FA_W / 16;
    const int g = group & 3, sp = group >> 2, l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const bool tree = a.tree.on;
    const u64 way = tree ? a.tree.way[t] : 0;
    const int apos = pos0 >= 0 ? pos0 : a.pos;
    const f16* const ak = a.k + kv_off;
    const f16* const av = a.v + kv_off;
    const int pos = apos + (tree ? a.tree.depth[t] : t), lo = NEAR || pos + 1 <= a.window ? 0 : pos + 1 - a.window, base = lo & ~15, all = pos + 1 - base;
    const int span = NEAR ? a.window : ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = NEAR ? (far_units(a) + sp) * span : base + sp * span, nk = pos + 1 < k0 + span ? pos + 1 : k0 + span;
    const int d0 = w * (HD / FA_W);
    const i64 at = (NEAR ? (i64)t * all_units(a) + far_units(a) + sp : (i64)t * FA_SPLIT + sp) * HEADS + g * 8;
    const f32* q = a.q + ((i64)t * HEADS + g * 8 + (r & 7)) * HD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));
#endif
    ex[0][w][0][n] = big;                                  // one exponent for the whole head: its waves' sums are added as they are
    barrier();
#pragma unroll
    for (int v = 0; v < FA_W; ++v) big = __builtin_fmaxf(big, ex[0][v][0][n]);
    barrier();
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
#if RDNA2
    const f32 up = WHOLE_KEYS<KV> ? big > 0 ? WHOLE_MOST / big : 0 : two_pow(e), down = (WHOLE_KEYS<KV> ? big / WHOLE_MOST : two_pow(-e)) * 0.08838834764831845f;
    u32 qi[FA_S][4];                                       // the query for WHOLE_KEYS
    if constexpr (WHOLE_KEYS<KV>)
#pragma unroll
        for (int s = 0; s < FA_S; ++s)
#pragma unroll
            for (int j = 0; j < 4; ++j) qi[s][j] = whole_query(q + s * 16 + j * 4, up, r < 8);
#else
    const f32 up = two_pow(e), down = two_pow(-e) * 0.08838834764831845f;   // 1 / sqrt(HD)
#endif
    Operand qo[FA_S];
    if constexpr (!WHOLE_KEYS<KV>)
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const f32 v = q[s * 16 + fa_col(n, j)] * up;
            const f16 hi = (f16)v;
            qo[s][j] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
    Sums<KV> acc[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s) acc[s] = 0;
    f32 m = -3.4e38f, sum = 0;
    // The slots of a step: key row `mm_lead` is position i0 + that; value group q4 starts at position i0 + fa_col(n, 4 q4). Past the end: i0.
    auto where = [&](int i0, u32& kp, u32 (&gp)[FA_OP / 4]) {
        const u32 s0 = (u32)i0 % (u32)a.ring;              // `ring` is a multiple of 16: a step never runs over its end
        kp = i0 + mm_lead(n, r) < nk ? s0 + mm_lead(n, r) : s0;
        if (tree && i0 + mm_lead(n, r) > apos && i0 + mm_lead(n, r) < nk) kp = (u32)(apos + (int)(way >> ((i0 + mm_lead(n, r) - apos) * 4) & 15)) % (u32)a.ring;
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = i0 + fa_col(n, q4 * 4) < nk ? s0 + fa_col(n, q4 * 4) : s0;
    };
    u32 kp = 0, gp[FA_OP / 4];
#pragma unroll
    for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = 0;
    if (k0 < nk) where(k0, kp, gp);
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        Operand ko[FA_S];
#if RDNA2
        u32 kw[FA_S][4]; f32 ks[FA_S];
        if constexpr (WHOLE_KEYS<KV>) {
            const u8* rec = qk_rec<KV>(ak, kp, g >> 1);
#pragma unroll
            for (int s = 0; s < FA_S; ++s) { kq_fetch<K_BITS<KV>>(rec, d0 / 16 + s, half, kw[s]); ks[s] = (f32)kq_scale<K_BITS<KV>>(rec, d0 / 16 + s); }
        } else
#endif
        if constexpr (KV == KV_F16) {
            const f16* kr = ak + ((i64)kp * KEYH + (g >> 1)) * HD + d0 + fa_col(n, 0);
#pragma unroll
            for (int s = 0; s < FA_S; ++s) ko[s] = *(const Operand*)(kr + s * 16);
        } else keys_of<KV, FA_S>(qk_rec<KV>(ak, kp, g >> 1), d0, half, ko);
        const f16* vg[FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) vg[q4] = KV == KV_F16 ? av + (((i64)(gp[q4] >> 2) * KEYH + (g >> 1)) * HD + d0 + r) * 4 : (const f16*)qv_rec<KV>(av, gp[q4], g >> 1);
        where(i0 + 16 < nk ? i0 + 16 : i0, kp, gp);
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#if RDNA2
        if constexpr (WHOLE_KEYS<KV>) {
#pragma unroll
            for (int j = 0; j < FA_S * 4; ++j) kw[j / 4][j % 4] ^= 0x80808080u;
#pragma unroll
            for (int s = 0; s < FA_S; s += 2) sc += whole_dots<2>(*(const u32(*)[2][4])kw[s], *(const u32(*)[2][4])qi[s], of_rows(ks[s]) * (r < 8 ? 256.0f : 1.0f));   // 32 elements share a scale
        } else
#endif
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul_led(ko[s], qo[s], sc);
        f16x4 v4[FA_S][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) if constexpr (KV == KV_F16) v4[s2][q4] = *(const f16x4*)(vg[q4] + s2 * 16 * 4); else v4[s2][q4] = kq_values<KV>((const u8*)vg[q4], d0 + r + s2 * 16);
        if (tree && i0 + 16 > apos + 1)                   // values of this pass, one by one
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = i0 + fa_col(n, q4 * 4) + k;
                    if (i <= apos || i >= nk) continue;
                    const u32 z = (u32)(apos + (int)(way >> ((i - apos) * 4) & 15)) % (u32)a.ring;
                    const f16* one = av + (((i64)(z >> 2) * KEYH + (g >> 1)) * HD + d0 + r) * 4 + (z & 3);
#pragma unroll
                    for (int s2 = 0; s2 < FA_S; ++s2) if constexpr (KV == KV_F16) v4[s2][q4][k] = one[s2 * 16 * 4]; else v4[s2][q4][k] = kq_values<KV>(qv_rec<KV>(av, z, g >> 1), d0 + r + s2 * 16)[z & 3];
                }
#pragma unroll
        for (int i = 0; i < 8; ++i) ex[st & 1][w][i][n] = sc[i];
        barrier();
        f32 s[8], mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 h = ex[st & 1][0][i][n];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][i][n];
            s[i] = whole_score(h + as_f32(xmask<8>(as_u32(h))), down);
        }
        const bool tail = i0 + 16 > nk;
        if (tail || i0 < lo)
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk || i0 + fa_row(n, i) < lo) s[i] = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = chance(m - mn);
        f32 ps = 0;
#if RDNA2
        f32 most = 0;                                      // the largest chance of the step
#endif
        f16 pv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = chance(s[i] - mn);
            ps += p;
#if RDNA2
            most = __builtin_fmaxf(most, p);
#endif
            const f32 v = p * 16384.0f;
            const f16 hi = (f16)v;
            pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = __builtin_fmaf(sum, alpha, ps);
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
#if RDNA2
        po = __builtin_bit_cast(Operand, ::lead(__builtin_bit_cast(Row16, po)));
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
                for (int i = 0; i < (WHOLE_KEYS<KV> ? 4 : 8); ++i) {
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
        for (int s2 = 0; s2 < FA_S; ++s2) acc[s2] = mmul_led(po, __builtin_bit_cast(Operand, v4[s2]), acc[s2]);
#if RDNA2
        if constexpr (WHOLE_KEYS<KV>) if (__builtin_amdgcn_ballot_w32(most > ONE_MOST) != 0)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) acc[s2] = mmul_led<4>(po, __builtin_bit_cast(Operand, v4[s2]), acc[s2]);
#endif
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
        for (int i = 0; i < 4; ++i) if constexpr (WHOLE_KEYS<KV>) a.part[(at + 2 * i + half) * HD + d] = acc[s2][i]; else a.part[(at + 2 * i + half) * HD + d] = acc[s2][i] + acc[s2][i + 4];
#endif
    }
}
KERNEL WG(64) void a_flash(AttnArgs a) { LDS f32 ex[2][2][8][32]; one_token<2, false>(a, gid(), gidy(), ex); }
// The eighths weighed by their maxima, divided by the sum, times the gate. One workgroup per head and token.
template <bool BACK = false> DEV __attribute__((always_inline)) void join(const AttnArgs& a, const int PARTS) {  // BACK: turns the result back, see kvq.h
    const int h = gid(), t = gidy(), d = tid();
    const i64 at = (i64)t * PARTS * HEADS + h;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < PARTS; ++s) mx = __builtin_fmaxf(mx, a.dots[(at + s * HEADS) * 2]);
    f32 sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < PARTS; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[(at + s * HEADS) * 2] - mx);
        sum += w * a.dots[(at + s * HEADS) * 2 + 1];
        o += w * a.part[(at + s * HEADS) * HD + d];
    }
    f16 v;
    if constexpr (BACK) { LDS f32 turn[HD]; v = (f16)(hadamard(o * (1.0f / 16384.0f) / sum, turn) * (1.0f / 16.0f) * sigmoid(a.y[(i64)t * QKGV + (HEADS + h) * HD + d])); }
    else v = (f16)(o * (1.0f / 16384.0f) / sum * sigmoid(a.y[(i64)t * QKGV + (HEADS + h) * HD + d]));
    a.x[((i64)t * HEADS + h) * HD + d] = v;
    if (!a.sx) return;
    const f32 all = lane_sum<32>((f32)v);
    if ((d & 31) == 0) a.sx[(h * 4 + (d >> 5)) * 16 + slot_of(t)] = all;
}
KERNEL WG(128) void a_sum(AttnArgs a) { join(a, FA_SPLIT); }
KERNEL WG(128) void a_long_sum(AttnArgs a) { join(a, all_units(a)); }
// After a pass with branches: keys and values of the n tokens that came true go where they belong, token way[i] to place i.
// A lane has one column of all of them and reads before it writes. One workgroup per 256 columns of a block's keys.
struct Kept { f16* k; f16* v; i32 ring, width, from, pad; };
struct MoveArgs { const Kept* kept; u64 way; i32 pos, n; };
KERNEL WG(256) void m_move(MoveArgs a) {
    const Kept h = a.kept[gid()];
    const int e = h.from + tid();
    f16 k[16], v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) if (i < a.n) {
        const int s = (a.pos + (int)(a.way >> (i * 4) & 15)) % h.ring;
        k[i] = h.k[(i64)s * h.width + e]; v[i] = h.v[((i64)(s >> 2) * h.width + e) * 4 + (s & 3)];
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) if (i < a.n) {
        const int s = (a.pos + i) % h.ring;
        h.k[(i64)s * h.width + e] = k[i]; h.v[((i64)(s >> 2) * h.width + e) * 4 + (s & 3)] = v[i];
    }
}

// The same for keys and values with fewer bits; one workgroup per layer.
template <int KV> DEV void move_less(const MoveArgs& a) {
    constexpr int KW = KEYH * KQ_REC<K_BITS<KV>> / 4, CB = KQ_CODES<V_BITS<KV>>;               // words of a slot's keys; bytes of a value head's codes
    const Kept h = a.kept[gid()];
    const int l = tid();
    u32 k[16]; u8 v[16]; f16 s[16];
    auto code = [&](int slot) { return (u8*)qv_rec<KV>(h.v, slot, l / CB) + l % CB * 4 + (slot & 3); };
    auto scale = [&](int slot) { return (f16*)(qv_rec<KV>(h.v, slot, l >> 2) + 4 * CB) + (l & 3) * 4 + (slot & 3); };
#pragma unroll
    for (int i = 0; i < 16; ++i) if (i < a.n) {
        const int z = (a.pos + (int)(a.way >> (i * 4) & 15)) % h.ring;
        if (l < KW) k[i] = ((const u32*)qk_rec<KV>(h.k, z, 0))[l];
        if (l < KEYH * CB) v[i] = *code(z);
        if (l < KEYH * 4) s[i] = *scale(z);
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) if (i < a.n) {
        const int z = (a.pos + i) % h.ring;
        if (l < KW) ((u32*)qk_rec<KV>(h.k, z, 0))[l] = k[i];
        if (l < KEYH * CB) *code(z) = v[i];
        if (l < KEYH * 4) *scale(z) = s[i];
    }
}

// a_flash for prompts: 4 neighbouring tokens share the keys and values they fetch, 4 waves the columns of a head. A wave has its 32
// columns of all four tokens; the scores of token w, the sum of what the waves found, are turned into chances by wave w alone.
// Queries and chances are in two parts, as there, so nothing is lost to f16.
#define PA_SPLIT 2                                         // PROMPT_PARTS in src/muse/engine.rs
#define PA 4
#define PA_S (HD / PA / 16)
struct FarStep { Operand k[PA_S]; f16x4 v[PA_S][FA_OP / 4]; };
// The same as it lies in memory: it is unpacked when its turn comes, so that nothing waits for it before. A wave's 32 columns share a scale.
template <int KV> struct FarLess { u32 k[PA_S][KQ_WORDS<K_BITS<KV>>], v[PA_S][FA_OP / 4]; f16 ks; f16x4 vs[FA_OP / 4]; };
template <> struct FarLess<KV_F16> : FarStep {};
template <int KV> DEV void unpack(const FarLess<KV>& o, int d0, int r, int half, FarStep& to) {
#pragma unroll
    for (int s = 0; s < PA_S; ++s) {
        if constexpr (!WHOLE_KEYS<KV>) to.k[s] = kq_operand<K_BITS<KV>>(o.k[s], half, o.ks);
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) to.v[s][q4] = kq_four<V_BITS<KV>>(o.v[s][q4], d0 + r + s * 16, o.vs[q4]);
    }
}
#if RDNA2
typedef f32x8 Scores[PA][PA][32];                          // [token][wave][lane]
#else
typedef f32x4 Scores[2][PA][PA][32];                       // [half][token][wave][lane]
#endif
#if RDNA2
// The chances of a step for token w, from what the waves found: its four lanes a head take four neighbouring positions each, with both parts of the
// query and of the chance. Shared by p_attn and its twin for --kv-spill, so that both add up in the same order. Returns whether a fade is not 1, and
// in bit 1 whether a chance is above ONE_MOST. CUT: positions outside lo .. top have no chance.
template <bool CUT, int C> DEV u32 four_chances(Scores& ex, Operand (&chances)[PA][C], f32 (&fades)[PA][2][4], int w, int n, int i0, int lo, int top, f32 down, f32& m, f32& sum) {
    const int head = n & 7, quarter = n >> 3;
    typedef f32 f32x2 __attribute__((ext_vector_type(2)));
    const f32x2* part = (const f32x2*)&ex[w][0][head] + quarter;
    f32x2 half_of[2][2];                                   // [part of the query][even or odd positions]
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            half_of[b][o] = part[(o * 16 + b * 8) * 4];
#pragma unroll
            for (int v = 1; v < PA; ++v) half_of[b][o] += part[(v * 32 + o * 16 + b * 8) * 4];
        }
    f32 s[4], mx = -3.4e38f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] = whole_score(half_of[0][i & 1][i >> 1] + half_of[1][i & 1][i >> 1], down);
        if (CUT && (i0 + quarter * 4 + i < lo || i0 + quarter * 4 + i > top)) s[i] = -__builtin_inff();  // no chance, even if there is no other
        mx = __builtin_fmaxf(mx, s[i]);
    }
    mx = __builtin_fmaxf(mx, as_f32(xmask<8>(as_u32(mx))));
    mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
    const f32 mn = __builtin_fmaxf(m, mx), alpha = chance(m - mn);
    f32 of[4], most = 0;                                   // most: the largest chance of the lane
    f16x4 upper, lower;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const f32 p = chance(s[i] - mn), v = p * 16384.0f;
        of[i] = p;
        most = __builtin_fmaxf(most, p);
        upper[i] = (f16)v;
        lower[i] = (f16)(v - (f32)upper[i]);
    }
    // Added in the order of `one_token`: the even positions one after another, the odd ones too, then both. A pass that begins before a multiple of
    // `unit` and one that begins there share that unit's keys between the two kernels otherwise, and must give the same bits.
    f32 ps = 0;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        f32 c = of[o] + of[o + 2];                         // right in quarter 0, then in one more with each turn
#pragma unroll
        for (int q = 1; q < 4; ++q) {
            const f32 before = as_f32(xmask<8>(q == 2 ? swap16(as_u32(c)) : as_u32(c)));
            if (quarter == q) c = before + of[o] + of[o + 2];
        }
        const f32 last = as_f32(xmask<8>(as_u32(c)));
        if (quarter == 2) c = last;
        const f32 other = as_f32(swap16(as_u32(c)));
        ps += quarter < 2 ? other : c;
    }
    sum = __builtin_fmaf(sum, alpha, ps);
    m = mn;
    if (n < 8) fades[w][n & 1][n >> 1] = alpha;
    ((f16x4*)&chances[w][head])[quarter] = upper;
    ((f16x4*)&chances[w][head + 8])[quarter] = lower;
    const u32 fade = __builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0, large = __builtin_amdgcn_ballot_w32(most > ONE_MOST) != 0;
    return fade | large << 1;
}
#endif
template <bool FAR, int KV = KV_F16> DEV void four_tokens(const AttnArgs& a, int group, int fours, Scores& ex) {
#if RDNA4
    LDS Operand chances[PA][32];
#elif RDNA2
    LDS Operand chances[PA][16];
#else
    LDS f16x8 chances[2][PA][16];
#endif
    alignas(16) LDS u32 fading[PA];                        // is any of the token's fades not 1?
    alignas(16) LDS f32 fades[PA][2][4];                   // [token][odd heads]; no vectors: their parts come from different lanes
    const int g = group & 3, sp = group >> 2, t0 = fours * PA, l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;  // mm_lead(n, r): the row of keys and of chances that the lane brings to a product
    const int end = a.pos + (t0 + PA < a.T ? t0 + PA : a.T);  // past the last token's position
    auto low = [&](int p) { return p + 1 > a.window ? p + 1 - a.window : 0; };
    const int base = low(a.pos + t0) & ~15, span = ((end - base + PA_SPLIT - 1) / PA_SPLIT + 15) & ~15, k0 = FAR ? sp * a.window : base + sp * span, nk = FAR ? k0 + a.window : end < k0 + span ? end : k0 + span;
    const int mine = a.pos + t0 + w, lo = low(mine), top = t0 + w < a.T ? mine : -1;  // the keys token w may see: lo .. top
    const int d0 = w * (HD / PA);
    f32 down[PA], big[PA];
#if RDNA2
    f32x8 (&exps)[PA][32] = ex[0];
#else
    f32x4 (&exps)[PA][32] = ex[0][0];
#endif
    Operand qo[PA][PA_S];
#if RDNA2
    u32 qi[PA][PA_S][4];                                   // the queries for WHOLE_KEYS
#endif
    auto query = [&](int m) { return a.q + ((i64)(t0 + m < a.T ? t0 + m : t0) * HEADS + g * 8 + (r & 7)) * HD + d0; };
#pragma unroll
    for (int m = 0; m < PA; ++m) {
        const f32* q = query(m);
        big[m] = 0;
#pragma unroll
        for (int s = 0; s < PA_S; ++s)
#pragma unroll
            for (int j = 0; j < FA_OP; ++j) big[m] = __builtin_fmaxf(big[m], __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
        big[m] = __builtin_fmaxf(big[m], as_f32(swap16(as_u32(big[m]))));
#endif
        exps[w][n][m] = big[m];                            // one exponent for the whole head: its waves' sums are added as they are
    }
    barrier();
#pragma unroll
    for (int m = 0; m < PA; ++m)
#pragma unroll
        for (int v = 0; v < PA; ++v) big[m] = __builtin_fmaxf(big[m], exps[v][n][m]);
    barrier();
#pragma unroll
    for (int m = 0; m < PA; ++m) {
        const f32* q = query(m);
#if RDNA2
        if constexpr (WHOLE_KEYS<KV>) {
            const f32 up = big[m] > 0 ? WHOLE_MOST / big[m] : 0;
            down[m] = big[m] * (0.08838834764831845f / WHOLE_MOST);
#pragma unroll
            for (int s = 0; s < PA_S; ++s)
#pragma unroll
                for (int j = 0; j < 4; ++j) qi[m][s][j] = whole_query(q + s * 16 + j * 4, up, r < 8);
            continue;
        }
#endif
        const int ex2 = (int)((as_u32(big[m]) >> 23) & 255) - 126;
        int e = big[m] > 0 ? 15 - ex2 : 0;
        e = e < -100 ? -100 : e > 100 ? 100 : e;
        const f32 up = two_pow(e);
        down[m] = two_pow(-e) * 0.08838834764831845f;      // 1 / sqrt(HD)
#pragma unroll
        for (int s = 0; s < PA_S; ++s)
#pragma unroll
            for (int j = 0; j < FA_OP; ++j) {
                const f32 v = q[s * 16 + fa_col(n, j)] * up;
                const f16 hi = (f16)v;
                qo[m][s][j] = r < 8 ? hi : (f16)(v - (f32)hi);
            }
    }
    Sums<KV> acc[PA][PA_S];
#pragma unroll
    for (int m = 0; m < PA; ++m)
#pragma unroll
        for (int s = 0; s < PA_S; ++s) acc[m][s] = 0;
    f32 m = -3.4e38f, sum = 0;                             // of token w's heads
    const int seen = t0 + PA < a.T ? PA : a.T - t0;        // tokens there are
    // Two steps' keys and values: one is worked on, the other on its way. Key row `mm_lead` of a step is its position of that number, value group q4 its
    // positions fa_col(n, 4 q4) and the 3 after.
    FarLess<KV> line[2];
    const u32 per = KEYH * HD * 2, mine_k = ((g >> 1) * HD + d0 + fa_col(n, 0)) * 2, mine_v = ((g >> 1) * HD + d0 + r) * 8;
    auto ahead = [&](int i0, FarLess<KV>& o) {
        const u32 s0 = FAR ? (u32)i0 : (u32)i0 % (u32)a.ring;  // `ring` is a multiple of 16: a step never runs over its end
        if constexpr (KV != KV_F16) {
            const bool whole = FAR || i0 + 16 <= nk;
            const u8* rec = qk_rec<KV>(a.k, s0 + (whole || i0 + mm_lead(n, r) < nk ? mm_lead(n, r) : 0), g >> 1);
#pragma unroll
            for (int s = 0; s < PA_S; ++s) kq_fetch<K_BITS<KV>>(rec, d0 / 16 + s, half, o.k[s]);
            o.ks = kq_scale<K_BITS<KV>>(rec, d0 / 16);
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
                const int first = fa_col(n, q4 * 4);
                const u8* vr = qv_rec<KV>(a.v, s0 + (whole || i0 + first < nk ? first : 0), g >> 1);
#pragma unroll
                for (int s = 0; s < PA_S; ++s) o.v[s][q4] = kq_vword<V_BITS<KV>>(vr, d0 + r + s * 16);
                o.vs[q4] = kq_vscales<V_BITS<KV>>(vr, d0);
            }
            __atomic_signal_fence(__ATOMIC_ACQ_REL);
            return;
        } else {
        const char *kb = (const char*)a.k + (i64)s0 * per, *vb = (const char*)a.v + (i64)s0 * per;
        const bool whole = FAR || i0 + 16 <= nk;           // slots nobody has written yet are not read
        const u32 kp = (whole || i0 + mm_lead(n, r) < nk ? mm_lead(n, r) : 0) * per + mine_k;
#pragma unroll
        for (int s = 0; s < PA_S; ++s) o.k[s] = *(const Operand*)(kb + kp + s * 32);
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
            const int first = fa_col(n, q4 * 4);
            const u32 vp = (whole || i0 + first < nk ? first : 0) * per + mine_v;
#pragma unroll
            for (int s = 0; s < PA_S; ++s) o.v[s][q4] = *(const f16x4*)(vb + vp + s * 128);
        }
        __atomic_signal_fence(__ATOMIC_ACQ_REL);           // else the compiler moves the loads to where they are used
        }
    };
    auto steps = [&](int i0, FarStep& o, const FarLess<KV>& raw) __attribute__((always_inline)) {
#if RDNA2
        u32 kw[PA_S][4]; f32x8 kd;
        if constexpr (WHOLE_KEYS<KV>) {
#pragma unroll
            for (int j = 0; j < PA_S * 4; ++j) kw[j / 4][j % 4] = raw.k[j / 4][j % 4] ^ 0x80808080u;
            kd = of_rows((f32)raw.ks) * (r < 8 ? 256.0f : 1.0f);
        }
#endif
#pragma unroll
        for (int t = 0; t < PA; ++t) if (t < seen) {
            f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#if RDNA2
            if constexpr (WHOLE_KEYS<KV>) sc = whole_dots<PA_S>(kw, qi[t], kd); else
#endif
#pragma unroll
            for (int s = 0; s < PA_S; ++s) sc = mmul_led(o.k[s], qo[t][s], sc);
#if RDNA2
            ex[t][w][n] = sc;
#else
            ex[0][t][w][n] = sc.lo;
            ex[1][t][w][n] = sc.hi;
#endif
        }
        barrier();
#if RDNA2
        if (w < seen) {
            const u32 told = four_chances<!FAR>(ex, chances, fades, w, n, i0, lo, top, down[w], m, sum);
            if (n == 0) fading[w] = told;
        }
#else
        if (w < seen) {
            f32x4 s0 = ex[0][w][0][n], s1 = ex[1][w][0][n];
#pragma unroll
            for (int v = 1; v < PA; ++v) { s0 += ex[0][w][v][n]; s1 += ex[1][w][v][n]; }
            f32x8 s; s.lo = s0; s.hi = s1;
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = whole_score(s[i] + as_f32(xmask<8>(as_u32(s[i]))), down[w]);  // the two parts of the query
            if (!FAR && (i0 < lo || i0 + 15 > top))
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) < lo || i0 + fa_row(n, i) > top) s[i] = -__builtin_inff();  // no chance, even if there is no other
            f32 mx = -3.4e38f;
#pragma unroll
            for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
            mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
            const f32 mn = __builtin_fmaxf(m, mx), alpha = chance(m - mn);
            f32 ps = 0;
            f16 pv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32 p = chance(s[i] - mn);
                ps += p;
                const f32 v = p * 16384.0f;
                const f16 hi = (f16)v;
                pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
            }
            ps = ps + as_f32(swap16(as_u32(ps)));
            sum = __builtin_fmaf(sum, alpha, ps);
            m = mn;
            if (n < 8) fades[w][n & 1][n >> 1] = alpha;
            const u32 fade = __builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0;
            if (n == 0) fading[w] = fade;
            Operand to;
#if RDNA4
#pragma unroll
            for (int j = 0; j < 8; ++j) to[j] = pv[j];
            chances[w][n] = to;
#else
#pragma unroll
            for (int i = 0; i < 8; i += 2) {               // lanes 0 .. 15 write; the columns of the others lie between theirs
                const u32 own = __builtin_bit_cast(u32, (f16x2){pv[i], pv[i + 1]}), its = swap16(own);
                const f16x2 x = __builtin_bit_cast(f16x2, own), y = __builtin_bit_cast(f16x2, its);
                to[2 * i] = x.x; to[2 * i + 1] = y.x; to[2 * i + 2] = x.y; to[2 * i + 3] = y.y;
            }
            if (!half) { chances[0][w][r] = to.lo; chances[1][w][r] = to.hi; }
#endif
        }
#endif
        barrier();
        const u32x4 f4 = *(const u32x4*)fading;
#if RDNA2
        const bool fade = __builtin_amdgcn_ballot_w32(((f4.x | f4.y | f4.z | f4.w) & 1) != 0) != 0;
#else
        const bool fade = __builtin_amdgcn_ballot_w32((f4.x | f4.y | f4.z | f4.w) != 0) != 0;
#endif
        if (!FAR && i0 + 16 > nk)
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
                for (int k = 0; k < 4; ++k) if (i0 + fa_col(n, q4 * 4) + k >= nk)
#pragma unroll
                    for (int s = 0; s < PA_S; ++s) o.v[s][q4][k] = (f16)0;
#pragma unroll
        for (int t = 0; t < PA; ++t) if (t < seen) {
#if RDNA4
            if (fade) {
                const f32x4 e = *(const f32x4*)fades[t][0], o = *(const f32x4*)fades[t][1];
#pragma unroll
                for (int s = 0; s < PA_S; ++s) acc[t][s] *= (f32x8){e.x, o.x, e.y, o.y, e.z, o.z, e.w, o.w};
            }
            const Operand po = chances[t][n];
#else
            if (fade) {
                const f32x4 f = *(const f32x4*)fades[t][half];            // component i of a result is head (2 i + half) % 8
#pragma unroll
                for (int s = 0; s < PA_S; ++s) if constexpr (WHOLE_KEYS<KV>) acc[t][s] *= f; else acc[t][s] *= (f32x8){f.x, f.y, f.z, f.w, f.x, f.y, f.z, f.w};
            }
#if RDNA2
            const Operand po = chances[t][mm_lead(n, r)];
#else
            Operand po; po.lo = chances[0][t][r]; po.hi = chances[1][t][r];
#endif
#endif
#pragma unroll
            for (int s = 0; s < PA_S; ++s) acc[t][s] = mmul_led(po, __builtin_bit_cast(Operand, o.v[s]), acc[t][s]);
#if RDNA2
            if constexpr (WHOLE_KEYS<KV>) if (__builtin_amdgcn_ballot_w32((f4[t] & 2) != 0) != 0)
#pragma unroll
                for (int s = 0; s < PA_S; ++s) acc[t][s] = mmul_led<4>(po, __builtin_bit_cast(Operand, o.v[s]), acc[t][s]);
#endif
        }
    };
    auto work = [&](int i0, FarLess<KV>& o) __attribute__((always_inline)) {
        if constexpr (KV == KV_F16) steps(i0, o, o);
        else { FarStep open; unpack<KV>(o, d0, r, half, open); steps(i0, open, o); }
    };
    if (l < PA) fading[l] = 0;
    if (k0 < nk) ahead(k0, line[0]);
#pragma unroll 1
    for (int i0 = k0; i0 < nk; i0 += 32) {
        if (i0 + 16 < nk) ahead(i0 + 16, line[1]);
        work(i0, line[0]);
        if (i0 + 16 >= nk) break;
        if (i0 + 32 < nk) ahead(i0 + 32, line[0]);
        work(i0 + 16, line[1]);
    }
    const int parts = FAR ? all_units(a) : PA_SPLIT;
    auto at = [&](int t) { return ((i64)(t0 + t) * parts + sp) * HEADS + g * 8; };
    if (n < 8 && t0 + w < a.T) { a.dots[(at(w) + n) * 2] = m; a.dots[(at(w) + n) * 2 + 1] = sum; }
#pragma unroll
    for (int t = 0; t < PA; ++t) if (t0 + t < a.T)
#pragma unroll
        for (int s = 0; s < PA_S; ++s) {
            const int d = d0 + s * 16 + r;
#if RDNA4
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32 o = acc[t][s][i] + as_f32(swap16(as_u32(acc[t][s][i])));
                if (half == 0) a.part[(at(t) + i) * HD + d] = o;
            }
#else
#pragma unroll
            for (int i = 0; i < 4; ++i) if constexpr (WHOLE_KEYS<KV>) a.part[(at(t) + 2 * i + half) * HD + d] = acc[t][s][i]; else a.part[(at(t) + 2 * i + half) * HD + d] = acc[t][s][i] + acc[t][s][i + 4];
#endif
        }
}
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__)) && !RDNA4 && !RDNA2
#define ATTN_W6 __attribute__((amdgpu_waves_per_eu(6, 6)))
#else
#define ATTN_W6
#endif
KERNEL WG(32 * PA) ATTN_W6 void p_attn(AttnArgs a) { LDS Scores ex; four_tokens<false>(a, gid(), gidy(), ex); }
// Both kinds of groups in one launch, so that none waits for the last of the others.
#define KIND KV_F16
#define KERNEL_OF(N, NAME, ARGS) KERNEL WG(N) ATTN_W6 void NAME(ARGS a)
#include "musefar.h"
#undef KERNEL_OF
#undef KIND
KERNEL WG(128) void p_sum(AttnArgs a) { join(a, PA_SPLIT); }

// ================================================================ LoRA adapters (rank 16, attn_output and ffn_down)
// A is [K/16][16][16] in 16 x 16 blocks (see src/muse/lora.rs), B is [N][16] row by row in f16; Z is [T][16] in f16.
constexpr int LORA_TILE = 16;
struct LoraAArgs { const f16* x; const f16* a; f16* z; i32 T, K; };
struct LoraBArgs { const f16* z; const f16* b; f32* y; f32 scale; i32 T, N, stride; };
DEV Operand lora_zero() {
#if RDNA4
    return (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
#else
    return (f16x16){0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
#endif
}
DEV f32x8 lora_zero8() { return (f32x8){0, 0, 0, 0, 0, 0, 0, 0}; }
// One operand tile: lane n holds row n % 16 and columns k0 + fa_col(n, 0) .. + FA_OP.
DEV Operand lora_load(const f16* mat, i64 stride, int row, int k0) {
    const int n = tid() & 31;
    const f16* p = mat + (i64)row * stride + k0 + fa_col(n, 0);
#if RDNA4
    return *(const f16x8*)p;
#else
    Operand o;
    o.lo = *(const f16x8*)p;
    o.hi = *(const f16x8*)(p + 8);
    return o;
#endif
}
// Z = X A^T: up to 16 tokens per workgroup, the 16 rows of A are the rank. Four waves split K.
KERNEL WG(128) void m_lora_a(LoraAArgs a) {
    LDS f32 part[4][32][8];
    const int l = tid(), wave = l >> 5, n = l & 31, row = n & 15;
    const int t0 = gid() * 16;
    const int steps = a.K >> 4, per = (steps + 3) >> 2;
    const int from = wave * per, to = from + per < steps ? from + per : steps;
    const int xrow = t0 + row < a.T ? t0 + row : a.T - 1;
    f32x8 acc = lora_zero8();
    auto load = [&](int s, Operand& fx, Operand& fa) {
        fx = lora_load(a.x, a.K, xrow, s * 16);
        fa = lora_load(a.a, LORA_TILE, row, s * LORA_TILE * LORA_TILE);
    };
    int s = from;
    for (; s + 7 < to; s += 8) {
        Operand fx[8], fa[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) load(s + u, fx[u], fa[u]);
#pragma unroll
        for (int u = 0; u < 8; ++u) acc = mmul(fx[u], fa[u], acc);
    }
    for (; s < to; ++s) {
        Operand fx, fa;
        load(s, fx, fa);
        acc = mmul(fx, fa, acc);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) part[wave][n][i] = acc[i];
    barrier();
    if (wave == 0)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 v = part[0][n][i] + part[1][n][i] + part[2][n][i] + part[3][n][i];
            const int t = mm_token(t0, n, i);
            if (t < a.T) a.z[(i64)t * 16 + row] = (f16)v;
        }
}
// Y += scale Z B^T: one wave for 16 tokens and 16 output rows.
KERNEL WG(128) void m_lora_b(LoraBArgs a) {
    const int l = tid(), wave = l >> 5, n = l & 31, row = n & 15;
    const int tile = gid() * 4 + wave, t0 = gidy() * 16;
    const bool ok = tile * 16 < a.N;
    const int out_row = tile * 16 + row, tt = t0 + row;
    const Operand fz = tt < a.T ? lora_load(a.z, 16, tt, 0) : lora_zero();
    const Operand fb = (ok && out_row < a.N) ? lora_load(a.b, 16, out_row, 0) : lora_zero();
    const f32x8 acc = mmul(fz, fb, lora_zero8());
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = mm_token(t0, n, i);
        if (t < a.T && ok && out_row < a.N) a.y[(i64)t * a.stride + out_row] += acc[i] * a.scale;
    }
}

// ================================================================ streamed full-context KV
// Separate twins of a_flash and p_attn: the window ring holds the newest blocks, `old` holds the older blocks
// (a staging buffer for prompts and writing). Existing kernels and AttnArgs stay untouched.
#define M_KV_POS 4096u
#define M_KV_K_BYTES (M_KV_POS * KEYH * HD * 2u)
#define M_KV_BLOCK_BYTES (2u * M_KV_K_BYTES)
struct AttnArgsS {
    const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f32* q; f32* part; f32* dots; f16* x; f32* sx;
    i32 pos, window, ring, T; Tree tree;
    const u8* old; u32 first_pos; u32 pad;
};
DEV const f16* streamed_k(const AttnArgsS& a, u32 pos, int keyhead) {
    if (pos < a.first_pos) {
        const u32 blk = pos / M_KV_POS, off = pos % M_KV_POS;
        return (const f16*)(a.old + (u64)blk * M_KV_BLOCK_BYTES) + ((u64)off * KEYH + keyhead) * HD;
    }
    const u32 slot = pos & ((u32)a.ring - 1);
    return a.k + ((u64)slot * KEYH + keyhead) * HD;
}
// The same with fewer bits: a key's head, and that of the values of its four positions.
template <int KV> constexpr u64 LESS_K_BYTES = (u64)M_KV_POS * KEYH * KQ_REC<K_BITS<KV>>;
template <int KV> constexpr u64 LESS_BLOCK = LESS_K_BYTES<KV> + (u64)M_KV_POS * KEYH * KQ_REC<V_BITS<KV>>;
template <int KV> DEV const u8* streamed_rec(const AttnArgsS& a, u32 pos, int keyhead, bool value) {
    const bool far = pos < a.first_pos;
    const u8* block = a.old + (u64)(pos / M_KV_POS) * LESS_BLOCK<KV>;
    const u32 slot = far ? pos % M_KV_POS : pos & ((u32)a.ring - 1);
    if (value) return qv_rec<KV>(far ? block + LESS_K_BYTES<KV> : (const u8*)a.v, slot, keyhead);
    return qk_rec<KV>(far ? block : (const u8*)a.k, slot, keyhead);
}
DEV const f16* streamed_v(const AttnArgsS& a, u32 pos, int keyhead, int d) {
    if (pos < a.first_pos) {
        const u32 blk = pos / M_KV_POS, off = pos % M_KV_POS;
        return (const f16*)(a.old + (u64)blk * M_KV_BLOCK_BYTES + M_KV_K_BYTES) + (((u64)(off >> 2) * KEYH + keyhead) * HD + d) * 4;
    }
    const u32 slot = pos & ((u32)a.ring - 1);
    return a.v + (((u64)(slot >> 2) * KEYH + keyhead) * HD + d) * 4;
}



#define KIND KV_F16
#define KERNEL_OF(N, NAME, ARGS) KERNEL WG(N) void NAME(ARGS a)
#include "musespill.h"
#undef KERNEL_OF
#undef KIND

// ================================================================ keys and values with fewer bits: the kernels for each kind
#define LESS(NAME, KV) \
    KERNEL WG(128) void a_prep_##NAME(AttnArgs a) { prep_less<KV>(a); } \
    KERNEL WG(32 * PA) void p_attn_##NAME(AttnArgs a) { LDS Scores ex; four_tokens<false, KV>(a, gid(), gidy(), ex); } \
    KERNEL WG(256) void m_move_##NAME(MoveArgs a) { move_less<KV>(a); }
LESS(i8, KV_I8)
#define KIND KV_I8
#define KERNEL_OF(N, NAME, ARGS) KERNEL WG(N) void NAME##_i8(ARGS a)
#include "musefar.h"
#include "musespill.h"
#undef KERNEL_OF
#undef KIND
LESS(k6, KV_K6V4)
#define KIND KV_K6V4
#define KERNEL_OF(N, NAME, ARGS) KERNEL WG(N) void NAME##_k6(ARGS a)
#include "musefar.h"
#include "musespill.h"
#undef KERNEL_OF
#undef KIND
LESS(q4, KV_Q4)
#define KIND KV_Q4
#define KERNEL_OF(N, NAME, ARGS) KERNEL WG(N) void NAME##_q4(ARGS a)
#include "musefar.h"
#include "musespill.h"
#undef KERNEL_OF
#undef KIND
KERNEL WG(128) void a_sum_back(AttnArgs a) { join<true>(a, FA_SPLIT); }
KERNEL WG(128) void a_long_sum_back(AttnArgs a) { join<true>(a, all_units(a)); }
KERNEL WG(128) void p_sum_back(AttnArgs a) { join<true>(a, PA_SPLIT); }

#include "musejoint.h"
#include "dflash.h"
#define MIX_TALL                                           // also groups of 256 rows for prompts, on RDNA 4
#include "mix.h"
#include "museeyes.h"
