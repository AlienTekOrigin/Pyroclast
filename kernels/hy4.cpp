// Pyroclast GPU kernels for Hy4.1 flash (hy_v4_flash) on RDNA 2, 3 and 4 (wave32).
//
// Decode kernels (d_*) run one token at a time, FP32 throughout, and are queued ahead of the GPU.
// Norms, hyper-connections, Engram, routing, Q8 projections, Q4_K/Q6_K routed experts and the BF16 head are here.
// Attention and the pooled indexer follow in the same file.
#include "gemv.h"
#include "any.h"
#define CLAMP 10.0f
#include "gemm.h"
#undef CLAMP
#include "sample.h"

static constexpr int H = 3072, STREAMS = 4, WIDE = STREAMS * H, VOCAB = 120832;
static constexpr int LAT = 1536, XM = 1536;              // routed expert input/output latent and middle width
static constexpr int EXPERTS = 512, KX = 16;
static constexpr int E_HEADS = 16, E_ROW = 96, E_DIM = E_HEADS * E_ROW;
static constexpr int QR = 1024, KVR = 512, ROT = 64, NOPE = 192, KEY_MLA = 256, KEY_LEN = KVR + ROT, VAL_MLA = 256;
static constexpr int HEADS_SWA = 64, HEADS_SPARSE = 32, SWA_WINDOW = 512, SWA_RING = 16384;
static constexpr int INDEXER_HEADS = 16, INDEXER_KEY = 128, KPOOL = 4, TOP_K_CELLS = 2048, IDX_ROW = 2 * INDEXER_KEY;
static constexpr f32 NORM_EPS = 1e-5f, HC_EPS = 1e-6f, HC_MAG = 2.0f, ENGRAM_EPS = 1.1920929e-7f;
static constexpr f32 NORM_CLAMP = 6.103515625e-5f, EXPERT_SCALE = 3.998f, CLAMP = 10.0f;

// The SWA score buffer in global memory crosses waves: release stores, synchronize, then invalidate L1.
DEV void barrier_global() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "global");
}

// ================================================================ what a chat leaves behind
// It lies in blocks of KV_POS positions, each below the one before. From its lowest address on a block has the latent keys of all layers and of
// the guesser that some files have, then the indexer's rows of the sparse layers and the guesser, then their pooled keys; see graph.rs.
// `base` is where a layer's part of the first block begins.
constexpr u32 KV_POS = 4096, POOL_POS = KV_POS / KPOOL;
constexpr i64 KV_BLOCK = (i64)KV_POS * (43 * KEY_LEN * 2 + 13 * IDX_ROW * 2) + (i64)POOL_POS * 13 * INDEXER_KEY * 4;
DEV f16* kv_row(const u8* base, u32 pos) { return (f16*)(base - (i64)(pos / KV_POS) * KV_BLOCK + (i64)(pos % KV_POS) * KEY_LEN * 2); }
DEV f16* idx_row(const u8* base, u32 pos) { return (f16*)(base - (i64)(pos / KV_POS) * KV_BLOCK + (i64)(pos % KV_POS) * IDX_ROW * 2); }
DEV const f32* pool_key(const f32* base, u32 pool) { return (const f32*)((const u8*)base - (i64)(pool / POOL_POS) * KV_BLOCK) + (i64)(pool % POOL_POS) * INDEXER_KEY; }

// ================================================================ norms and hyper-connections
// These work in a single group per token, whose loops would wait for the memory once per 256 numbers. So they ask for four times as many at
// once. The order of the sums stays that of one row after the other, and so do the bits.
DEV f32 squares(const f32* x, int l, int n) {
    f32 ss = 0;
#pragma unroll 1
    for (int i = l; i < n; i += 1024) {
        f32 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = i + j * 256 < n ? x[i + j * 256] : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) ss += v[j] * v[j];
    }
    return ss;
}
struct RmsArgs { const f32* x; const f32* w; f32* y; i32 n, rows; f32 eps; };
KERNEL WG(256) void d_rms_norm(RmsArgs a) {
    LDS f32 sums[8];
    const int t = gid(), l = tid();
    if (t >= a.rows) return;
    const f32* x = a.x + (i64)t * a.n;
    f32* y = a.y + (i64)t * a.n;
    const f32 ss = lane_sum<32>(squares(x, l, a.n));
    if ((l & 31) == 0) sums[l >> 5] = ss;
    barrier();
    f32 tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const f32 r = rsqrt(tot / (f32)a.n + a.eps);
#pragma unroll 1
    for (int i = l; i < a.n; i += 1024) {
        f32 v[4], w[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { const int e = i + j * 256; const bool in = e < a.n; v[j] = in ? x[e] : 0.0f; w[j] = in && a.w ? a.w[e] : 1.0f; }
#pragma unroll
        for (int j = 0; j < 4; ++j) if (i + j * 256 < a.n) y[i + j * 256] = v[j] * r * w[j];
    }
}

// post norm of a half layer's result, added to the four streams (hc_post with the identity comb).
struct SandwichArgs { const f32* x; const f32* w; f32* st; const f32* post; i32 n, t; };
KERNEL WG(256) void d_sandwich(SandwichArgs a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    if (t >= a.t) return;
    const f32* x = a.x + (i64)t * a.n;
    f32* st = a.st + (i64)t * WIDE;
    const f32 ss = lane_sum<32>(squares(x, l, a.n));
    if ((l & 31) == 0) sums[l >> 5] = ss;
    barrier();
    f32 tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const f32 r = rsqrt(tot / (f32)a.n + NORM_EPS);
    for (int i = l; i < a.n; i += 256) {
        const f32 v = x[i] * r * a.w[i];
#pragma unroll
        for (int j = 0; j < STREAMS; ++j) st[j * a.n + i] += v * a.post[j];
    }
}

// hc_pre: cur = sum_j h_j * pre_j; mix = [pre(4), post(4)]. `fn` is 8 rows of WIDE.
struct IhcPreArgs { const f32* h; const f32* fn; const f32* scale; const f32* base; f32* cur; f32* mix; i32 n, t; };
KERNEL WG(256) void d_ihc_pre(IhcPreArgs a) {
    LDS f32 red[9][8];
    LDS f32 tot[9];
    LDS f32 pre[4], post[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    const f32* h = a.h + (i64)t * WIDE;
    f32 m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    f32 ss = 0;
    static_assert(H % 1024 == 0);
#pragma unroll 1
    for (int i = l; i < H; i += 1024) {
        f32 s[4][4], w[4][8][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int e = c * H + i + j * 256;
                s[j][c] = h[e];
#pragma unroll
                for (int r = 0; r < 8; ++r) w[j][r][c] = a.fn[(i64)r * WIDE + e];
            }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ss += (s[j][0] * s[j][0] + s[j][1] * s[j][1]) + (s[j][2] * s[j][2] + s[j][3] * s[j][3]);
#pragma unroll
            for (int r = 0; r < 8; ++r) m[r] += (w[j][r][0] * s[j][0] + w[j][r][1] * s[j][1]) + (w[j][r][2] * s[j][2] + w[j][r][3] * s[j][3]);
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const f32 z = lane_sum<32>(m[r]);
        if (lane == 0) red[r][wave] = z;
    }
    ss = lane_sum<32>(ss);
    if (lane == 0) red[8][wave] = ss;
    barrier();
    if (l < 9) {
        f32 z = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) z += red[l][w];
        tot[l] = z;
    }
    barrier();
    if (l < 8) {
        const f32 r = rsqrt(tot[8] / (f32)WIDE + NORM_EPS);
        const f32 s = sigmoid(tot[l] * r * a.scale[l < 4 ? 0 : 1] + a.base[l]);
        if (l < 4) { pre[l] = s + HC_EPS; a.mix[(i64)t * 8 + l] = pre[l]; }
        else { post[l - 4] = s * HC_MAG + HC_EPS; a.mix[(i64)t * 8 + l] = post[l - 4]; }
    }
    barrier();
    f32* cur = a.cur + (i64)t * a.n;
#pragma unroll 1
    for (int i = l; i < H; i += 1024) {
        f32 s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) s[j][c] = h[c * H + i + j * 256];
#pragma unroll
        for (int j = 0; j < 4; ++j) cur[i + j * 256] = (s[j][0] * pre[0] + s[j][1] * pre[1]) + (s[j][2] * pre[2] + s[j][3] * pre[3]);
    }
}

struct IhcPostArgs { f32* st; const f32* cur; const f32* post; i32 n, t; };
KERNEL WG(256) void d_ihc_post(IhcPostArgs a) {
    const int l = tid(), t = gid();
    if (t >= a.t) return;
    f32* st = a.st + (i64)t * WIDE;
    const f32* cur = a.cur + (i64)t * a.n;
    const f32 p0 = a.post[0], p1 = a.post[1], p2 = a.post[2], p3 = a.post[3];
    for (int i = l; i < a.n; i += 256) {
        const f32 c = cur[i];
        st[i] += c * p0; st[a.n + i] += c * p1; st[2 * a.n + i] += c * p2; st[3 * a.n + i] += c * p3;
    }
}

// hc_head: 4 mixes, one output stream. `fn` is 4 rows of WIDE.
struct IhcHeadArgs { const f32* h; const f32* fn; const f32* scale; const f32* base; f32* y; i32 n, t; };
KERNEL WG(256) void d_ihc_head(IhcHeadArgs a) {
    LDS f32 red[5][8];
    LDS f32 tot[5];
    LDS f32 pre[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    const f32* h = a.h + (i64)t * WIDE;
    f32 m[4] = {0, 0, 0, 0};
    f32 ss = 0;
    for (int i = l; i < a.n; i += 256) {
        const f32 s0 = h[i], s1 = h[a.n + i], s2 = h[2 * a.n + i], s3 = h[3 * a.n + i];
        ss += (s0 * s0 + s1 * s1) + (s2 * s2 + s3 * s3);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const f32* wr = a.fn + (i64)r * WIDE + i;
            m[r] += (wr[0] * s0 + wr[a.n] * s1) + (wr[2 * a.n] * s2 + wr[3 * a.n] * s3);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const f32 z = lane_sum<32>(m[r]);
        if (lane == 0) red[r][wave] = z;
    }
    ss = lane_sum<32>(ss);
    if (lane == 0) red[4][wave] = ss;
    barrier();
    if (l < 5) {
        f32 z = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) z += red[l][w];
        tot[l] = z;
    }
    barrier();
    if (l < 4) {
        const f32 r = rsqrt(tot[4] / (f32)WIDE + NORM_EPS);
        pre[l] = sigmoid(tot[l] * r * a.scale[0] + a.base[l]) + HC_EPS;
    }
    barrier();
    f32* y = a.y + (i64)t * a.n;
    for (int i = l; i < a.n; i += 256) {
        y[i] = (h[i] * pre[0] + h[a.n + i] * pre[1]) + (h[2 * a.n + i] * pre[2] + h[3 * a.n + i] * pre[3]);
    }
}

// ================================================================ Engram
// One F8 E4M3 byte: subnormals below 2^-6 use the same steps, and a sign bit turns the result negative (including -0).
DEV f32 e4m3(u32 b) {
    const u32 a = b & 127;
    const f32 v = a < 8 ? (f32)a * (1.0f / 512.0f) : as_f32((a << 20) + 0x3C000000u);
    return b & 128 ? -v : v;
}

// The numbers of IQ4_NL, each signed byte.
DEV f32 iq4nl_n(u32 c) {
    const u32 q = c & 15;
    return (f32)(i32)(i8)((q < 8 ? 0xF6EADDCFBFAD9881ull : 0x7159453526190D01ull) >> ((q & 7) * 8));
}
// Number i of a row of the table, whose format has the number `kind` in GGUF files.
enum { T_MXFP4 = 39, T_F8 = 43 };
DEV f32 engram_val(const u8* r, int i, i32 kind) {
    if (kind == T_F8) return e4m3(r[i]);
    const int b = i / 32, j = i - b * 32;
    if (kind == A_IQ4NL) {
        const u8 q = r[b * 18 + 2 + (j & 15)];
        return (f32)*(const f16*)(r + b * 18) * iq4nl_n(j & 16 ? q >> 4 : q & 15);
    }
    if (kind == T_MXFP4) { // half of 2^(e - 127) times 0, 1, 2, 3, 4, 6, 8, 12 and their negatives
        const u32 e = r[b * 17], two = r[b * 17 + 1 + (j & 15)], q = j & 16 ? two >> 4 : two & 15u;
        const f32 v = (f32)(u32)(0x0C08060403020100ull >> ((q & 7) * 8) & 255u) * (e > 1 ? as_f32((e - 1) << 23) : 0.0f);
        return q & 8 ? -v : v;
    }
    return any_table(r, kind, i & ~3)[i & 3];
}
// The layer's 16 columns x 96 rows, decoded, RMS-normalized per head (eps 1.1920929e-7), scaled by lookup_norm and valid.
// kind 0: F8 (96 bytes per column); kind 1: IQ4_NL (54 bytes per column, 3 blocks of 32).
struct EngramNormArgs { const u8* rows; const f32* norm; const f32* valid; f32* y; i32 t, row_stride, row_bytes, kind; };
KERNEL WG(256) void d_engram_norm(EngramNormArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    const u8* src = a.rows + (i64)t * a.row_stride;
    f32* dst = a.y + (i64)t * E_DIM;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int c = wave * 2 + cc;
        const u8* r = src + c * a.row_bytes;
        const int i = lane * 3;
        const f32 v0 = engram_val(r, i, a.kind), v1 = engram_val(r, i + 1, a.kind), v2 = engram_val(r, i + 2, a.kind);
        const f32 ss = lane_sum<32>(v0 * v0 + v1 * v1 + v2 * v2);
        const f32 rr = rsqrt(ss * (1.0f / E_ROW) + ENGRAM_EPS);
        const f32 m = a.valid[(i64)t * E_HEADS + c];
        f32* o = dst + c * E_ROW + i;
        const f32* w = a.norm + c * E_ROW + i;
        o[0] = v0 * rr * w[0] * m; o[1] = v1 * rr * w[1] * m; o[2] = v2 * rr * w[2] * m;
    }
}

// Apply one layer's Engram delta to the four streams: kv holds 5*H values (4 keys, 1 value) with bias added.
struct EngramDeltaArgs { f32* st; const f32* kv; const f32* gate; const f32* pre_gamma; const f32* hc_scale; const f32* valid; i32 t; };
KERNEL WG(256) void d_engram_delta(EngramDeltaArgs a) {
    LDS f32 red[3][8];
    LDS f32 tot[13];
    LDS f32 gates[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.t) return;
    f32* st = a.st + (i64)t * WIDE;
    const f32* kv = a.kv + (i64)t * 5 * H;
#pragma unroll 1
    for (int j = 0; j < STREAMS; ++j) {
        const f32* x = st + j * H;
        const f32* k = kv + j * H;
        const f32* g = a.gate + j * H;
        f32 xx = 0, kk = 0, dot = 0;
        for (int i = l; i < H; i += 256) {
            const f32 v = x[i], q = k[i];
            xx += v * v; kk += q * q; dot += v * g[i] * q;
        }
        xx = lane_sum<32>(xx); kk = lane_sum<32>(kk); dot = lane_sum<32>(dot);
        if (lane == 0) { red[0][wave] = xx; red[1][wave] = kk; red[2][wave] = dot; }
        barrier();
        if (l < 3) {
            f32 z = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) z += red[l][w];
            tot[j * 3 + l] = z;
        }
        barrier();
    }
    {
        const f32* value = kv + STREAMS * H;
        f32 vv = 0;
        for (int i = l; i < H; i += 256) { const f32 v = value[i]; vv += v * v; }
        vv = lane_sum<32>(vv);
        if (lane == 0) red[0][wave] = vv;
        barrier();
        if (l == 0) {
            f32 z = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) z += red[0][w];
            tot[12] = z;
        }
        barrier();
    }
    if (l < 4) {
        const f32 xr = rsqrt(tot[l * 3] * (1.0f / H) + ENGRAM_EPS);
        const f32 kr = rsqrt(tot[l * 3 + 1] * (1.0f / H) + ENGRAM_EPS);
        const f32 d = tot[l * 3 + 2] * xr * kr * (1.0f / __builtin_sqrtf((f32)H));
        const f32 ad = __builtin_fabsf(d);
        const f32 mag = __builtin_sqrtf(ad > 1e-6f ? ad : 1e-6f);
        gates[l] = sigmoid(d < 0.0f ? -mag : mag);
    }
    barrier();
    f32 any = 0;
#pragma unroll
    for (int c = 0; c < E_HEADS; ++c) { const f32 m = a.valid[(i64)t * E_HEADS + c]; if (m > 0.0f) any = 1.0f; }
    const f32 vr = rsqrt(tot[12] * (1.0f / H) + ENGRAM_EPS);
    const f32* value = kv + STREAMS * H;
    for (int i = l; i < H; i += 256) {
        const f32 signal = value[i] * vr * a.pre_gamma[i];
#pragma unroll
        for (int j = 0; j < STREAMS; ++j) st[j * H + i] += any * signal * (gates[j] + a.hc_scale[j * H + i]);
    }
}

// ================================================================ routing
struct Route { u32 ids[KX]; f32 wts[KX]; };
struct RouteArgs { const f32* logits; const f32* bias; Route* route; i32 t; };
KERNEL WG(32) void d_route(RouteArgs a) {
    LDS u32 selid[KX];
    LDS f32 selp[KX];
    const int lane = tid(), t = gid();
    if (t >= a.t) return;
    const f32* logits = a.logits + (i64)t * EXPERTS;
    f32 p[16], key[16];
    u32 used = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        p[j] = sigmoid(logits[e]);
        key[j] = p[j] + a.bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bv = -__builtin_inff();
        u32 bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((used & (1u << j)) == 0) {
                const u32 id = (u32)(lane + j * 32);
                const f32 v = key[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
        }
        auto merge = [&](f32 ov, u32 oi) { if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } };
        merge(as_f32(xmask<1>(as_u32(bv))), xmask<1>(bi));
        merge(as_f32(xmask<2>(as_u32(bv))), xmask<2>(bi));
        merge(as_f32(xmask<4>(as_u32(bv))), xmask<4>(bi));
        merge(as_f32(xmask<8>(as_u32(bv))), xmask<8>(bi));
        merge(as_f32(swap16(as_u32(bv))), swap16(bi));
        if (bi == 0xFFFFFFFFu) bi = 0; // all logits NaN: pick something inside the table rather than reading out of bounds
#pragma unroll
        for (int j = 0; j < 16; ++j) if (bi == (u32)(lane + j * 32)) used |= 1u << j;
        const f32 ps = sigmoid(logits[bi]);
        if (lane == 0) { selid[k] = bi; selp[k] = ps; }
        sum += ps;
    }
    barrier();
    const f32 denom = sum > NORM_CLAMP ? sum : NORM_CLAMP;
    if (lane < KX) {
        a.route[t].ids[lane] = selid[lane];
        a.route[t].wts[lane] = selp[lane] / denom * EXPERT_SCALE;
    }
}

// ================================================================ Q8 matrices
// Row-major Q8_0: [rows][k] int8, then [rows][k/16] bytes of f16 scales (one per 32 weights).
struct Q8Args { const u8* w; const u8* s; const f32* x; f32* y; i32 k, rows; f32 scale; const f32* bias; };
DEV f32 dot4_q8(u32 q, f32x4 xv) {
    f32 d = (f32)(i32)(i8)(q & 255) * xv.x;
    d = __builtin_fmaf((f32)(i32)(i8)((q >> 8) & 255), xv.y, d);
    d = __builtin_fmaf((f32)(i32)(i8)((q >> 16) & 255), xv.z, d);
    return __builtin_fmaf((f32)(i32)(i8)((q >> 24)), xv.w, d);
}
DEV f32x4 q8_weights(u32 q) {
    return (f32x4){(f32)(i32)(i8)(q & 255), (f32)(i32)(i8)((q >> 8) & 255),
                   (f32)(i32)(i8)((q >> 16) & 255), (f32)(i32)(i8)(q >> 24)};
}
DEV f32 dot4_q8w(f32x4 w, f32x4 xv) {
    f32 d = w.x * xv.x;
    d = __builtin_fmaf(w.y, xv.y, d);
    d = __builtin_fmaf(w.z, xv.z, d);
    return __builtin_fmaf(w.w, xv.w, d);
}
DEV f32 q8_warp(const u8* w, const u8* s, const f32* x, int k, int lane) {
    const int nb = k / 32, sub = lane & 7, first = lane >> 3;
    const f16* sc = (const f16*)s;
    f32 acc = 0;
#pragma unroll 4
    for (int b = first; b < nb; b += 4) {
        const int at = b * 32 + sub * 4;
        const u32 q = *(const u32*)(w + at);
        const f32x4 xv = *(const f32x4*)(x + at);
        acc = __builtin_fmaf(dot4_q8(q, xv), (f32)sc[b], acc);
    }
    return lane_sum<32>(acc);
}
KERNEL WG(256) void d_q8(Q8Args a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const f32 v = q8_warp(a.w + (i64)row * a.k, a.s + (i64)row * (a.k / 16), a.x, a.k, lane);
    if (lane == 0) {
        f32 y = v * a.scale;
        if (a.bias) y += a.bias[row];
        a.y[row] = y;
    }
}
struct Q8VecArgs { const u8* w; const u8* s; const f32* x; f32* y; };
KERNEL WG(256) void d_routed_down(Q8VecArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= LAT) return;
    const f32 v = q8_warp(a.w + (i64)row * H, a.s + (i64)row * (H / 16), a.x, H, lane);
    if (lane == 0) a.y[row] = v;
}
KERNEL WG(256) void d_routed_up(Q8VecArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= H) return;
    const f32 v = q8_warp(a.w + (i64)row * LAT, a.s + (i64)row * (LAT / 16), a.x, LAT, lane);
    if (lane == 0) a.y[row] = v;
}
// Shared expert and dense layer 0: two Q8 matrices' rows, unclamped silu(gate)*up.
struct Q8GluArgs { const u8* gw; const u8* gs; const u8* uw; const u8* us; const f32* x; f32* mid; i32 k, rows; };
KERNEL WG(256) void d_q8_glu(Q8GluArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const u8* gw = a.gw + (i64)row * a.k;
    const u8* uw = a.uw + (i64)row * a.k;
    const f16* gs = (const f16*)(a.gs + (i64)row * (a.k / 16));
    const f16* us = (const f16*)(a.us + (i64)row * (a.k / 16));
    const int nb = a.k / 32, sub = lane & 7, first = lane >> 3;
    f32 g = 0, u = 0;
    for (int b = first; b < nb; b += 4) {
        const int at = b * 32 + sub * 4;
        const u32 gq = *(const u32*)(gw + at), uq = *(const u32*)(uw + at);
        const f32x4 xv = *(const f32x4*)(a.x + at);
        g = __builtin_fmaf(dot4_q8(gq, xv), (f32)gs[b], g);
        u = __builtin_fmaf(dot4_q8(uq, xv), (f32)us[b], u);
    }
    g = lane_sum<32>(g); u = lane_sum<32>(u);
    if (lane == 0) a.mid[row] = silu(g) * u;
}
struct EngramKvArgs { const u8* w; const u8* s; const f32* r; const f32* bias; f32* kv; };
KERNEL WG(256) void d_engram_kv(EngramKvArgs a) {
    Q8Args b = {a.w, a.s, a.r, a.kv, E_DIM, 5 * H, 1.0f, a.bias};
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int row = gid() * 8 + wave;
    if (row >= b.rows) return;
    const f32 v = q8_warp(b.w + (i64)row * b.k, b.s + (i64)row * (b.k / 16), b.x, b.k, lane);
    if (lane == 0) a.kv[row] = v + a.bias[row];
}

// ================================================================ routed K-quant experts (Q4_K/Q5_K/IQ4_XS gate/up, Q4_K/Q5_K/Q6_K/IQ4_XS down)
static constexpr i64 X1 = 2 * (i64)XM * LAT;
static constexpr i64 X2 = (i64)LAT * XM;
static constexpr i64 XN = (i64)XM * LAT; // one matrix of a routed expert in the generic any.rs layout
DEV AnyM any_gate_m(const u8* p, int kind) { return {p + any_size(kind >> 10, XN), kind & 31}; }
DEV AnyM any_up_m(const u8* p, int kind) { return {p + any_size(kind >> 10, XN) + any_size(kind & 31, XN), (kind >> 5) & 31}; }
DEV AnyM any_down_m(const u8* p, int kind) { return {p, kind >> 10}; }
DEV constexpr u32 kq_size(u32 bits, u32 n) { return n / 2 + n / 16 + n / 64 + n / 8 * (bits - 4); }
DEV constexpr u32 kq_bytes(u32 bits, u32 n) { return kq_size(bits == 14 ? 4 : bits, n); }
DEV constexpr i64 up_offset(int kind) { return (i64)kq_bytes((u32)(kind & 255), (u32)X2); }

// A matrix of N weights in a K format or IQ4_XS, tiled as src/qwen4/model.rs lays experts out. `ext` is unused (no mixed formats here).
template <int BITS, int K, int NW, i64 N, class Fin> DEV void tilek(const u8* w, const f32* x, int r0, f32 (&part)[NW][64], Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    static_assert(STEPS * 64 <= 256);
    KParts p = kq_parts(w, N);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f16x2 sup[4];
    f32 acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < 4; ++r) sup[r] = ((const f16x2*)p.sup)[(r0 + r * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4];
        u32 sc[4], e0[4], e1[4];
        f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = ((const u32x4*)p.low)[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = p.sc[b + r * 32];
            if constexpr (BITS == 5) e0[r] = p.ext[b + r * 32];
            if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b + r * 32]; e0[r] = e.x; e1[r] = e.y; }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        f32 xs[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            f32 d[2] = {0, 0};
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 q = kq_codes<BITS>(v[r][i], e0[r], e1[r], i, h);
                    const f32x4 y = xv[h * 4 + i];
                    d[h] = kq_dot4(d[h], q, y);
                }
            const KScale ks = kq_scale<BITS>(sc[r], sup[r]);
            if constexpr (BITS == 6) acc[r] += (d[0] - 32.0f * xs[0]) * ks.a0 + (d[1] - 32.0f * xs[1]) * ks.a1;
            else acc[r] += (d[0] + d[1]) * ks.a0 - (xs[0] + xs[1]) * ks.c0;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][r * 16 + row] = v; }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}

template <int K, i64 N, class Fin> DEV void tile_any(const u8* w, const f32* x, int r0, int bits, Fin fin) {
    LDS f32 part[K / 256][64];
    if (bits == 4) tilek<4, K, K / 256, N>(w, x, r0, part, fin);
    else if (bits == 5) tilek<5, K, K / 256, N>(w, x, r0, part, fin);
    else if (bits == 6) tilek<6, K, K / 256, N>(w, x, r0, part, fin);
    else tilek<14, K, K / 256, N>(w, x, r0, part, fin);
}

// Two tokens of one expert share the weight read and unpacking; each token keeps the exact order of tilek.
template <int BITS, int K, int NW, i64 N, class Fin> DEV void tilek2(const u8* w, const f32* xa, const f32* xb, int r0, f32 (&part)[2][NW][64], Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    static_assert(STEPS * 64 <= 256);
    KParts p = kq_parts(w, N);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f16x2 sup[4];
    f32 acc[2][4] = {};
#pragma unroll
    for (int r = 0; r < 4; ++r) sup[r] = ((const f16x2*)p.sup)[(r0 + r * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        u32x4 v[4];
        u32 sc[4], e0[4], e1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = ((const u32x4*)p.low)[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = p.sc[b + r * 32];
            if constexpr (BITS == 5) e0[r] = p.ext[b + r * 32];
            if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b + r * 32]; e0[r] = e.x; e1[r] = e.y; }
        }
        KScale ks[4]; u32 qv[4][4][2];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            ks[r] = kq_scale<BITS>(sc[r], sup[r]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) qv[r][i][h] = kq_codes<BITS>(v[r][i], e0[r], e1[r], i, h);
        }
        const auto one = [&](const f32* x, f32 (&a)[4]) {
            const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
            f32x4 xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = xp[i];
            f32 xs[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                f32 d[2] = {0, 0};
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 q = qv[r][i][h];
                        const f32x4 y = xv[h * 4 + i];
                        d[h] = kq_dot4(d[h], q, y);
                    }
                if constexpr (BITS == 6) a[r] += (d[0] - 32.0f * xs[0]) * ks[r].a0 + (d[1] - 32.0f * xs[1]) * ks[r].a1;
                else a[r] += (d[0] + d[1]) * ks[r].a0 - (xs[0] + xs[1]) * ks[r].c0;
            }
        };
        one(xa, acc[0]);
        one(xb, acc[1]);
    }
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[t][r]); if (sub == 0) part[t][wave][r * 16 + row] = v; }
    barrier();
    fin([&](int t, int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[t][i][r];
        return v;
    });
}

template <int K, i64 N, class Fin> DEV void tile_any2(const u8* w, const f32* xa, const f32* xb, int r0, int bits, Fin fin) {
    LDS f32 part[2][K / 256][64];
    if (bits == 4) tilek2<4, K, K / 256, N>(w, xa, xb, r0, part, fin);
    else if (bits == 5) tilek2<5, K, K / 256, N>(w, xa, xb, r0, part, fin);
    else if (bits == 6) tilek2<6, K, K / 256, N>(w, xa, xb, r0, part, fin);
    else tilek2<14, K, K / 256, N>(w, xa, xb, r0, part, fin);
}

// Four tokens of one expert share the weight read and unpacking; each token keeps the exact order of tilek.
// Up to eight tokens of one expert share the weight read and unpacking; each token keeps the exact order of tilek.
template <int BITS, int K, int NW, i64 N, int TOK, class XAt, class Fin> DEV void tilek4(const u8* w, XAt xat, int r0, f32 (&accbuf)[TOK][4][192], Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    static_assert(STEPS * 64 <= 256);
    KParts p = kq_parts(w, N);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f16x2 sup[4];
#pragma unroll
    for (int t = 0; t < TOK; ++t) { accbuf[t][0][l] = 0; accbuf[t][1][l] = 0; accbuf[t][2][l] = 0; accbuf[t][3][l] = 0; }
#pragma unroll
    for (int r = 0; r < 4; ++r) sup[r] = ((const f16x2*)p.sup)[(r0 + r * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        u32x4 v[4];
        u32 sc[4], e0[4], e1[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = ((const u32x4*)p.low)[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = p.sc[b + r * 32];
            if constexpr (BITS == 5) e0[r] = p.ext[b + r * 32];
            if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b + r * 32]; e0[r] = e.x; e1[r] = e.y; }
        }
        KScale ks[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) ks[r] = kq_scale<BITS>(sc[r], sup[r]);
#pragma unroll 1
        for (int t = 0; t < TOK; ++t) {
            const f32* x = xat(t);
            f32 a[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = accbuf[t][r][l];
            const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
            f32x4 xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = xp[i];
            f32 xs[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                f32 d[2] = {0, 0};
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 q = kq_codes<BITS>(v[r][i], e0[r], e1[r], i, h);
                        const f32x4 y = xv[h * 4 + i];
                        d[h] = kq_dot4(d[h], q, y);
                    }
                if constexpr (BITS == 6) a[r] += (d[0] - 32.0f * xs[0]) * ks[r].a0 + (d[1] - 32.0f * xs[1]) * ks[r].a1;
                else a[r] += (d[0] + d[1]) * ks[r].a0 - (xs[0] + xs[1]) * ks[r].c0;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) accbuf[t][r][l] = a[r];
        }
    }
    f32 out[TOK][4];
#pragma unroll
    for (int t = 0; t < TOK; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) out[t][r] = lane_sum<2>(accbuf[t][r][l]);
    barrier();
    f32* part = &accbuf[0][0][0];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < TOK; ++t)
#pragma unroll
            for (int r = 0; r < 4; ++r) part[(t * NW + wave) * 64 + r * 16 + row] = out[t][r];
    }
    barrier();
    fin([&](int t, int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[(t * NW + i) * 64 + r];
        return v;
    });
    barrier();
}

template <int K, i64 N, int TOK, class XAt, class Fin> DEV void tile_any4(const u8* w, XAt xat, int r0, int bits, Fin fin) {
    LDS f32 scratch[TOK][4][192];
    if (bits == 4) tilek4<4, K, K / 256, N, TOK>(w, xat, r0, scratch, fin);
    else if (bits == 5) tilek4<5, K, K / 256, N, TOK>(w, xat, r0, scratch, fin);
    else if (bits == 6) tilek4<6, K, K / 256, N, TOK>(w, xat, r0, scratch, fin);
    else tilek4<14, K, K / 256, N, TOK>(w, xat, r0, scratch, fin);
}

struct Expert1Args { const u8* w; const f32* x; f32* mid; i32 kind; };
KERNEL WG(192) void d_expert1(Expert1Args a) {
    const int grp = gid(), l = tid();
    const u8* w = a.w + up_offset(a.kind);
    const auto out = [&](auto sum) {
        if (l < 32) {
            f32 g = sum(l);
            f32 u = sum(32 + l);
            g = g < CLAMP ? g : CLAMP;
            u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
            a.mid[grp * 32 + l] = silu(g) * u;
        }
    };
    tile_any<LAT, X1>(w, a.x, grp * 64, a.kind >> 8, out);
}

struct Expert2Args { const u8* w; const f32* mid; f32* y; i32 kind; };
KERNEL WG(192) void d_expert2(Expert2Args a) {
    const int grp = gid(), l = tid();
    const auto out = [&](auto sum) { if (l < 64) a.y[grp * 64 + l] = sum(l); };
    tile_any<XM, X2>(a.w, a.mid, grp * 64, a.kind & 255, out);
}

// KX routed experts in one launch: w[k] is the slot address of expert k, 0 skips it.
struct Experts1Args { const u8* w[KX]; const f32* x; f32* mid; i32 kind; };
KERNEL WG(192) void d_experts1(Experts1Args a) {
    const int k = gidy(), grp = gid(), l = tid();
    const u8* w0 = a.w[k];
    if (!w0) return;
    const u8* w = w0 + up_offset(a.kind);
    f32* mid = a.mid + k * XM;
    const auto out = [&](auto sum) {
        if (l < 32) {
            f32 g = sum(l), u = sum(32 + l);
            g = g < CLAMP ? g : CLAMP;
            u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
            mid[grp * 32 + l] = silu(g) * u;
        }
    };
    tile_any<LAT, X1>(w, a.x, grp * 64, a.kind >> 8, out);
}
struct Experts2Args { const u8* w[KX]; const f32* mid; f32* y; i32 kind; };
KERNEL WG(192) void d_experts2(Experts2Args a) {
    const int k = gidy(), grp = gid(), l = tid();
    const u8* w = a.w[k];
    if (!w) return;
    const f32* mid = a.mid + k * XM;
    f32* y = a.y + k * LAT;
    const auto out = [&](auto sum) { if (l < 64) y[grp * 64 + l] = sum(l); };
    tile_any<XM, X2>(w, mid, grp * 64, a.kind & 255, out);
}

// Prompt chunks: one expert over its tokens of the chunk, up to VT of them.
static constexpr int P_VT = 16;
struct PExperts1Args { const u8* w; const f32* x; f32* mid; i32 kind, n; i32 toks[P_VT]; };
KERNEL WG(192) void p_experts1(PExperts1Args a) {
    const int grp = gid(), l = tid();
    const u8* w = a.w + up_offset(a.kind);
    for (int j = 0; j < a.n; ++j) {
        const f32* x = a.x + (i64)a.toks[j] * LAT;
        f32* mid = a.mid + (i64)j * XM;
        const auto out = [&](auto sum) {
            if (l < 32) {
                f32 g = sum(l), u = sum(32 + l);
                g = g < CLAMP ? g : CLAMP;
                u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
                mid[grp * 32 + l] = silu(g) * u;
            }
        };
        tile_any<LAT, X1>(w, x, grp * 64, a.kind >> 8, out);
    }
}
struct PExperts2Args { const u8* w; const f32* mid; f32* y; i32 kind, n; i32 dst[P_VT]; };
KERNEL WG(192) void p_experts2(PExperts2Args a) {
    const int grp = gid(), l = tid();
    for (int j = 0; j < a.n; ++j) {
        const f32* mid = a.mid + (i64)j * XM;
        f32* y = a.y + (i64)a.dst[j] * LAT;
        const auto out = [&](auto sum) { if (l < 64) y[grp * 64 + l] = sum(l); };
        tile_any<XM, X2>(a.w, mid, grp * 64, a.kind & 255, out);
    }
}

// Grouped prompt experts: one grid covers many experts of a layer, each with its own token list.
struct PGroupDesc { const u8* w; u32 off, cnt; };
struct PGroups1Args { const PGroupDesc* groups; const i32* toks; const f32* x; f32* mid; i32 kind; };
KERNEL WG(192) void p_groups1(PGroups1Args a) {
    const PGroupDesc g = a.groups[gidy()];
    const int grp = gid(), l = tid();
    const u8* w = g.w + up_offset(a.kind);
    for (u32 j = 0; j < g.cnt; ++j) {
        const u32 p = g.off + j;
        const f32* x = a.x + (i64)a.toks[p] * LAT;
        f32* mid = a.mid + (i64)p * XM;
        const auto out = [&](auto sum) {
            if (l < 32) {
                f32 gv = sum(l), uv = sum(32 + l);
                gv = gv < CLAMP ? gv : CLAMP;
                uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                mid[grp * 32 + l] = silu(gv) * uv;
            }
        };
        tile_any<LAT, X1>(w, x, grp * 64, a.kind >> 8, out);
    }
}
struct PGroups2Args { const PGroupDesc* groups; const i32* dsts; const f32* mid; f32* y; i32 kind; };
KERNEL WG(192) void p_groups2(PGroups2Args a) {
    const PGroupDesc g = a.groups[gidy()];
    const int grp = gid(), l = tid();
    for (u32 j = 0; j < g.cnt; ++j) {
        const u32 p = g.off + j;
        const f32* mid = a.mid + (i64)p * XM;
        f32* y = a.y + (i64)a.dsts[p] * LAT;
        const auto out = [&](auto sum) { if (l < 64) y[grp * 64 + l] = sum(l); };
        tile_any<XM, X2>(g.w, mid, grp * 64, a.kind & 255, out);
    }
}

struct MixExpertArgs { const f32* gpu; const f32* cpu; const f32* wts; f32* y; i32 rows, wt_stride; u32 masks[P_VT]; };
KERNEL WG(256) void d_mix(MixExpertArgs a) {
    const int i = gid() * 256 + tid(), t = gidy();
    if (i >= LAT || t >= a.rows) return;
    const f32* w = a.wts + (i64)t * a.wt_stride;
    const u32 mask = a.masks[t];
    const f32* gp = a.gpu + (i64)t * KX * LAT;
    const f32* cp = a.cpu + (i64)t * KX * LAT;
    f32 acc = 0.0f;
#pragma unroll
    for (int k = 0; k < KX; ++k) {
        const f32* src = (mask >> k & 1u) ? gp : cp;
        acc += w[k] * src[(i64)k * LAT + i];
    }
    a.y[(i64)t * LAT + i] = acc;
}

// ================================================================ shared engine protocol
// Matches src/engine.rs `Mail`, `Group` and `Route`; the shared service computes cold experts.
static constexpr i32 XI = LAT;
static constexpr i32 XO = LAT;
static constexpr u32 MAIL = 8192;
static constexpr u32 ROUTE = 4 + KX * 12;
static constexpr i32 FROM_RAM = 1 << 30;
// Where the expert with this slot number lies: in the card's cache or in the computer's memory.
template <class A> DEV const u8* expert_weights(const A& a, i32 slot) {
    return (slot & FROM_RAM ? a.ram : a.arena) + (i64)(slot & ~FROM_RAM) * 4096;
}
struct RouteS { u32 n_cold; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };
struct MailH { volatile u32 seq; u32 n_cold; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 lat[XI]; };
struct RouteSharedArgs { const f32* logits; const f32* bias; const f32* x; const i32* table; u8* route; u8* mail; u32 seq, batch; };
KERNEL WG(32) void d_route_shared(RouteSharedArgs a) {
    LDS u32 selid[KX];
    LDS f32 selp[KX];
    const int lane = tid(), t = gid();
    const f32* logits = a.logits + (i64)t * EXPERTS;
    f32 p[16], key[16];
    u32 used = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        p[j] = sigmoid(logits[e]);
        key[j] = p[j] + a.bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bv = -__builtin_inff();
        u32 bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((used & (1u << j)) == 0) {
                const u32 id = (u32)(lane + j * 32);
                const f32 v = key[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
        }
        auto merge = [&](f32 ov, u32 oi) { if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } };
        merge(as_f32(xmask<1>(as_u32(bv))), xmask<1>(bi));
        merge(as_f32(xmask<2>(as_u32(bv))), xmask<2>(bi));
        merge(as_f32(xmask<4>(as_u32(bv))), xmask<4>(bi));
        merge(as_f32(xmask<8>(as_u32(bv))), xmask<8>(bi));
        merge(as_f32(swap16(as_u32(bv))), swap16(bi));
        if (bi == 0xFFFFFFFFu) bi = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) if (bi == (u32)(lane + j * 32)) used |= 1u << j;
        const f32 ps = sigmoid(logits[bi]);
        if (lane == 0) { selid[k] = bi; selp[k] = ps; }
        sum += ps;
    }
    barrier();
    const f32 denom = sum > NORM_CLAMP ? sum : NORM_CLAMP;
    RouteS* route = (RouteS*)(a.route + (i64)t * ROUTE);
    MailH* mail = (MailH*)(a.mail + (i64)t * MAIL);
    u32 cold = 0;
#pragma unroll
    for (int k = 0; k < KX; ++k) {
        const u32 id = selid[k];
        const i32 slot = a.table[id];
        if (lane == k) { route->ids[k] = id; route->wts[k] = selp[k] / denom * EXPERT_SCALE; route->slots[k] = slot; }
        cold += slot < 0;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    if (lane < KX) { mail->ids[lane] = selid[lane]; mail->wts[lane] = selp[lane] / denom * EXPERT_SCALE; mail->slots[lane] = a.table[selid[lane]]; }
    if (cold) {
        const f32* x = a.x + (i64)t * XI;
        static_assert(XI % 512 == 0);
#pragma unroll 1
        for (int i = lane; i < XI; i += 512) {
            f32 v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = x[i + j * 32];
#pragma unroll
            for (int j = 0; j < 16; ++j) mail->lat[i + j * 32] = v[j];
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}
// A guess at the experts of the next layer, whose router has seen the streams as they are before this layer's experts: as many as a token
// takes, and how far each lies above the line between the last that is taken and the first that is not, in standard deviations. Only for
// what is read early: nothing is calculated with it. `logits`: this layer's, `was`: what the guess before took them for, `bias`: the usual
// difference, a running average. `now` and `next` are the same for the layer to come, `fixed` is what its router adds to every expert.
constexpr u32 HINT = 6400;
constexpr u32 NAMED = 2 * KX;
struct Hint { volatile u32 seq; u32 ids[NAMED]; f32 above[NAMED]; };
static_assert(sizeof(MailH) <= HINT && HINT + sizeof(Hint) <= MAIL);
struct LookArgs { const f32* logits; const f32* was; f32* bias; const f32* now; const f32* next; const f32* fixed; u8* mail; u32 seq; f32 rate; };
KERNEL WG(32) void d_look(LookArgs a) {
    LDS u32 ids[NAMED];
    LDS f32 best[NAMED];
    constexpr int N = EXPERTS / 32;
    const int lane = tid(), t = gid();
    const f32* now = a.now + (i64)t * EXPERTS;
    f32 key[N], sum = 0, sq = 0, last = 0, line = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) { const int e = lane + j * 32; key[j] = sigmoid(now[e] + a.next[e]) + a.fixed[e]; sum += key[j]; sq += key[j] * key[j]; }
    if (t == 0 && a.was)
#pragma unroll
        for (int j = 0; j < N; ++j) { const int e = lane + j * 32; a.bias[e] += a.rate * (a.logits[e] - a.was[e] - a.bias[e]); }
    const f32 mean = lane_sum<32>(sum) / EXPERTS, var = lane_sum<32>(sq) / EXPERTS - mean * mean;
#pragma unroll 1
    for (int k = 0; k < NAMED; ++k) {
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
        if (lane == 0) { ids[k] = bi; best[k] = bk; }
        if (k == KX) line = (last + bk) * 0.5f;
        last = bk;
#pragma unroll
        for (int j = 0; j < N; ++j) if (bi == (u32)(lane + j * 32)) key[j] = -__builtin_inff();
    }
    barrier();
    const f32 per = 1.0f / __builtin_sqrtf(var + 1e-20f);
    Hint* hint = (Hint*)(a.mail + (i64)t * MAIL + HINT);
    static_assert(NAMED <= 32);
    if (lane < NAMED) { hint->ids[lane] = ids[lane]; hint->above[lane] = (best[lane] - line) * per; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&hint->seq, a.seq);
}
struct ExpertsShared1Args { const u8* arena; const u8* ram; const u8* route; const f32* x; f32* mid; i32 kind; };
KERNEL WG(192) void d_experts_shared1(ExpertsShared1Args a) {
    const int y = gidy(), k = y % KX, t = y / KX, grp = gid(), l = tid();
    const RouteS* route = (const RouteS*)(a.route + (i64)t * ROUTE);
    const i32 slot = route->slots[k];
    if (slot < 0) return;
    const u8* w = expert_weights(a, slot);
    w += up_offset(a.kind);
    const f32* x = a.x + (i64)t * LAT;
    f32* mid = a.mid + (i64)(t * KX + k) * XM;
    const auto out = [&](auto sum) {
        if (l < 32) {
            f32 g = sum(l), u = sum(32 + l);
            g = g < CLAMP ? g : CLAMP;
            u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
            mid[grp * 32 + l] = silu(g) * u;
        }
    };
    tile_any<LAT, X1>(w, x, grp * 64, a.kind >> 8, out);
}
struct ExpertsShared2Args { const u8* arena; const u8* ram; const u8* route; const f32* mid; f32* y; i32 kind; };
KERNEL WG(192) void d_experts_shared2(ExpertsShared2Args a) {
    const int y = gidy(), k = y % KX, t = y / KX, grp = gid(), l = tid();
    const RouteS* route = (const RouteS*)(a.route + (i64)t * ROUTE);
    const i32 slot = route->slots[k];
    if (slot < 0) return;
    const u8* w = expert_weights(a, slot);
    const f32* mid = a.mid + (i64)(t * KX + k) * XM;
    f32* out = a.y + (i64)(t * KX + k) * LAT;
    const auto fin = [&](auto sum) { if (l < 64) out[grp * 64 + l] = sum(l); };
    tile_any<XM, X2>(w, mid, grp * 64, a.kind & 255, fin);
}

// Format-agnostic expert kernels: the same arguments as the legacy ones, with `kind` an any::kind pack of gate/up/down formats.
KERNEL WG(192) void d_experts_shared1_any(ExpertsShared1Args a) {
    const int y = gidy(), k = y % KX, t = y / KX, grp = gid(), l = tid();
    const RouteS* route = (const RouteS*)(a.route + (i64)t * ROUTE);
    const i32 slot = route->slots[k];
    if (slot < 0) return;
    const u8* w = expert_weights(a, slot);
    const f32* x = a.x + (i64)t * LAT;
    f32* mid = a.mid + (i64)(t * KX + k) * XM;
    const auto out = [&](auto sum) {
        if (l < 32) {
            f32 g = sum(l), u = sum(32 + l);
            g = g < CLAMP ? g : CLAMP;
            u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
            mid[grp * 32 + l] = silu(g) * u;
        }
    };
    tile_any<LAT, LAT / 256, XN, true>(any_gate_m(w, a.kind), any_up_m(w, a.kind), x, grp * 32, out);
}
KERNEL WG(192) void d_experts_shared2_any(ExpertsShared2Args a) {
    const int y = gidy(), k = y % KX, t = y / KX, grp = gid(), l = tid();
    const RouteS* route = (const RouteS*)(a.route + (i64)t * ROUTE);
    const i32 slot = route->slots[k];
    if (slot < 0) return;
    const u8* w = expert_weights(a, slot);
    const f32* mid = a.mid + (i64)(t * KX + k) * XM;
    f32* out = a.y + (i64)(t * KX + k) * LAT;
    const auto fin = [&](auto sum) { if (l < 64) out[grp * 64 + l] = sum(l); };
    const AnyM down = any_down_m(w, a.kind);
    tile_any<XM, XM / 256, XN, false>(down, down, mid, grp * 64, fin);
}
// Waits until the processor has answered, `flag` at `seq`. If it does not within 1.25 seconds by the card's clock of 100 MHz (a little more than
// fetch::PATIENCE), the numbers have to become NaN, which ends the answer with an error: a card that waits for two makes Windows restart its driver,
// which can take the PC down. So only the first wait takes that long: `lost`, for the whole answer, tells all others not to begin. True: no answer.
DEV bool no_answer(const volatile u32* flag, u32 seq, volatile u32* lost, unsigned long long from) {
    bool first = true;
    while ((i32)(host_load(flag) - seq) < 0) {
        if (first && lost && host_load(lost)) return true;
        first = false;
        __builtin_amdgcn_s_sleep(1);
        if (__builtin_readsteadycounter() - from > 125000000ull) { if (lost) host_store(lost, 1); return true; }
    }
    return false;
}
struct MergeSharedArgs { const u8* route; const f32* gpu; const f32* cpu; const volatile u32* flag; f32* y; u32 seq, batch; volatile u32* lost; };
KERNEL WG(256) void d_merge_shared(MergeSharedArgs a) {
    const int i = gid() * 256 + tid(), t = gidy();
    const RouteS* r = (const RouteS*)(a.route + (i64)t * ROUTE);
    if (r->n_cold != 0 && a.flag) {
        LDS bool late;
        if (tid() == 0) late = no_answer(a.flag, a.seq, a.lost, __builtin_readsteadycounter());
        barrier();
        if (late) { if (i < LAT) a.y[(i64)t * LAT + i] = __builtin_nanf(""); return; }
    }
    if (i >= LAT) return;
    f32 acc = r->n_cold != 0 && a.cpu ? a.cpu[(i64)t * XI + i] : 0.0f;
    const f32* gp = a.gpu + (i64)t * KX * LAT;
#pragma unroll
    for (int k = 0; k < KX; ++k) if (r->slots[k] >= 0) acc += r->wts[k] * gp[(i64)k * LAT + i];
    a.y[(i64)t * LAT + i] = acc;
}
struct RouteShareArgs { const f32* logits; const f32* bias; const f32* x; const i32* table; u8* route; u8* mail; u32 seq, batch; f32 cpu, gpu, begin; };
KERNEL WG(32) void d_route_share(RouteShareArgs a) {
    LDS u32 selid[KX];
    LDS f32 selp[KX];
    const int lane = tid(), t = gid();
    const f32* logits = a.logits + (i64)t * EXPERTS;
    f32 p[16], key[16];
    u32 used = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        p[j] = sigmoid(logits[e]);
        key[j] = p[j] + a.bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bv = -__builtin_inff();
        u32 bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((used & (1u << j)) == 0) {
                const u32 id = (u32)(lane + j * 32);
                const f32 v = key[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
        }
        auto merge = [&](f32 ov, u32 oi) { if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } };
        merge(as_f32(xmask<1>(as_u32(bv))), xmask<1>(bi));
        merge(as_f32(xmask<2>(as_u32(bv))), xmask<2>(bi));
        merge(as_f32(xmask<4>(as_u32(bv))), xmask<4>(bi));
        merge(as_f32(xmask<8>(as_u32(bv))), xmask<8>(bi));
        merge(as_f32(swap16(as_u32(bv))), swap16(bi));
        if (bi == 0xFFFFFFFFu) bi = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) if (bi == (u32)(lane + j * 32)) used |= 1u << j;
        const f32 ps = sigmoid(logits[bi]);
        if (lane == 0) { selid[k] = bi; selp[k] = ps; }
        sum += ps;
    }
    barrier();
    const f32 denom = sum > NORM_CLAMP ? sum : NORM_CLAMP;
    i32 slots[KX];
    u32 cold = 0, can = 0;
#pragma unroll
    for (int k = 0; k < KX; ++k) {
        slots[k] = a.table[selid[k]];
        cold += slots[k] < 0;
        can += slots[k] < -1;
    }
    u32 take = 0;
#pragma unroll
    for (int k = 0; k < KX; ++k) if (take < can && a.begin + a.gpu * (f32)(take + 1) <= a.cpu * (f32)(cold - take)) ++take;
    cold -= take;
#pragma unroll
    for (int k = 0; k < KX; ++k) if (take && slots[k] < -1) { slots[k] = FROM_RAM | (-2 - slots[k]); --take; }
    RouteS* route = (RouteS*)(a.route + (i64)t * ROUTE);
    MailH* mail = (MailH*)(a.mail + (i64)t * MAIL);
#pragma unroll
    for (int k = 0; k < KX; ++k) {
        const f32 w = selp[k] / denom * EXPERT_SCALE;
        if (lane == k) { route->ids[k] = selid[k]; route->wts[k] = w; route->slots[k] = slots[k]; }
        if (lane == k) { mail->ids[k] = selid[k]; mail->wts[k] = w; mail->slots[k] = slots[k]; }
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    if (cold) {
        const f32* x = a.x + (i64)t * XI;
        static_assert(XI % 512 == 0);
#pragma unroll 1
        for (int i = lane; i < XI; i += 512) {
            f32 v[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) v[j] = x[i + j * 32];
#pragma unroll
            for (int j = 0; j < 16; ++j) mail->lat[i + j * 32] = v[j];
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}
struct PRouteSArgs { const f32* logits; const f32* bias; u32* ids; f32* wts; };
KERNEL WG(32) void p_route_shared(PRouteSArgs a) {
    LDS u32 selid[KX];
    LDS f32 selp[KX];
    const int lane = tid(), t = gid();
    const f32* logits = a.logits + (i64)t * EXPERTS;
    f32 p[16], key[16];
    u32 used = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        p[j] = sigmoid(logits[e]);
        key[j] = p[j] + a.bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bv = -__builtin_inff();
        u32 bi = 0xFFFFFFFFu;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((used & (1u << j)) == 0) {
                const u32 id = (u32)(lane + j * 32);
                const f32 v = key[j];
                if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
            }
        }
        auto merge = [&](f32 ov, u32 oi) { if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; } };
        merge(as_f32(xmask<1>(as_u32(bv))), xmask<1>(bi));
        merge(as_f32(xmask<2>(as_u32(bv))), xmask<2>(bi));
        merge(as_f32(xmask<4>(as_u32(bv))), xmask<4>(bi));
        merge(as_f32(xmask<8>(as_u32(bv))), xmask<8>(bi));
        merge(as_f32(swap16(as_u32(bv))), swap16(bi));
        if (bi == 0xFFFFFFFFu) bi = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) if (bi == (u32)(lane + j * 32)) used |= 1u << j;
        const f32 ps = sigmoid(logits[bi]);
        if (lane == 0) { selid[k] = bi; selp[k] = ps; }
        sum += ps;
    }
    barrier();
    const f32 denom = sum > NORM_CLAMP ? sum : NORM_CLAMP;
    if (lane < KX) { a.ids[(i64)t * KX + lane] = selid[lane]; a.wts[(i64)t * KX + lane] = selp[lane] / denom * EXPERT_SCALE; }
}
struct SGroup { const u8* expert; u32 off, cnt; };
// The exact scalar kernels below keep f32 rows; the matrix-unit kernels (PGroupsW*) store them as f16, see expert_sums.
struct PGroupsS1Args { const SGroup* groups; const u32* tasks; const f32* x; f32* mid; i32 kind; };
struct PGroupsS2Args { const SGroup* groups; const u32* tasks; const f32* mid; f32* part; i32 kind; };
struct PGroupsW1Args { const SGroup* groups; const u32* tasks; const f16* x; f16* mid; i32 kind; };
// Adds a filled tile to the sums of this wave: its tokens times its rows of weights, 16 columns at a time.
template <int TT, int NN, int KS, int P, int Q> DEV void tile_sums(const Tile<TT, NN, KS>& m, Acc<P, Q>& c) {
    const int n = tid() & 15;
#pragma unroll
    for (int st = 0; st < KS / 16; ++st) {
        Operand fa[P], fb[Q];
#if RDNA4
        const int half = (tid() >> 4) & 1;
#pragma unroll
        for (int j = 0; j < P; ++j) fa[j] = m.x[st * 2 + half][c.t0 + j * 16 + n];
#pragma unroll
        for (int i = 0; i < Q; ++i) fb[i] = m.w[st * 2 + half][c.n0 + i * 16 + n];
#else
#pragma unroll
        for (int j = 0; j < P; ++j) { fa[j].lo = m.x[st * 2][c.t0 + j * 16 + n]; fa[j].hi = m.x[st * 2 + 1][c.t0 + j * 16 + n]; }
#pragma unroll
        for (int i = 0; i < Q; ++i) { fb[i].lo = m.w[st * 2][c.n0 + i * 16 + n]; fb[i].hi = m.w[st * 2 + 1][c.n0 + i * 16 + n]; }
#endif
#if RDNA2
#pragma unroll
        for (int j = 0; j < P; ++j) mmuls<false, Q>(__builtin_bit_cast(Row16, fa[j]), (const Row16 (&)[Q])fb, c.c[j]);
#else
#pragma unroll
        for (int j = 0; j < P; ++j)
#pragma unroll
            for (int i = 0; i < Q; ++i) c.c[j][i] = mmul(fa[j], fb[i], c.c[j][i]);
#endif
    }
}

struct PGroupsW2Args { const SGroup* groups; const u32* tasks; const f16* mid; f32* part; i32 kind; };
// Matrix-unit prompt experts for the legacy K/IQ formats. Groups hold up to 128 tokens; 64 tokens share one weight tile.
template <int F> DEV void groups_s1_wmma_fmt(const PGroupsS1Args& a, const SGroup& g, int grp, Tile<64, 64, 32>& m, f32 (&res)[64][64]) {
    constexpr int TT = 64, NN = 64, KS = 32, TW = 2, NW = 2, P = 2, Q = 2;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const int NT = TW * NW * 32;
    const u8* w = g.expert + up_offset(a.kind);
    AnyRows<false, true> rr{{w, F}, {w, F}, 2 * XM, LAT, grp * 64};
    for (int chunk = 0; chunk < (int)g.cnt; chunk += TT) {
        const int rem = (int)g.cnt - chunk < TT ? (int)g.cnt - chunk : TT;
        Acc<P, Q> c;
        gemm_begin(c, t0, n0);
#pragma unroll 1
        for (int k0 = 0; k0 < LAT; k0 += KS) {
#pragma unroll
            for (int q = l; q < TT * (KS / 8); q += NT) {
                const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
                f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (t < rem) {
                    const u32 task = a.tasks[g.off + chunk + t];
                    const f32* xp = a.x + (i64)(task / KX) * LAT + k0 + off;
                    v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
                }
                m.x[off / 8][t] = v;
            }
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                rr.template fill<F>(r, k0 + off, e);
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
            barrier();
            if (t0 < rem) {
                tile_sums(m, c);
            }
            barrier();
        }
        gemm_out(c, [&](int t, int r, f32 v) { res[t][r] = v; });
        barrier();
        for (int idx = l; idx < rem * 32; idx += 128) {
            const int t = idx / 32, ot = idx % 32;
            f32 gv = res[t][ot], uv = res[t][32 + ot];
            gv = gv < CLAMP ? gv : CLAMP;
            uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
            a.mid[(i64)(g.off + chunk + t) * XM + grp * 32 + ot] = silu(gv) * uv;
        }
        barrier();
    }
}

template <int F> DEV void groups_s2_wmma_fmt(const PGroupsS2Args& a, const SGroup& g, int grp, Tile<64, 64, 32>& m) {
    constexpr int TT = 64, NN = 64, KS = 32, TW = 2, NW = 2, P = 2, Q = 2;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const int NT = TW * NW * 32;
    AnyRows<false, true> rr{{g.expert, F}, {g.expert, F}, LAT, XM, grp * 64};
    for (int chunk = 0; chunk < (int)g.cnt; chunk += TT) {
        const int rem = (int)g.cnt - chunk < TT ? (int)g.cnt - chunk : TT;
        Acc<P, Q> c;
        gemm_begin(c, t0, n0);
#pragma unroll 1
        for (int k0 = 0; k0 < XM; k0 += KS) {
#pragma unroll
            for (int q = l; q < TT * (KS / 8); q += NT) {
                const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
                f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (t < rem) {
                    const f32* xp = a.mid + (i64)(g.off + chunk + t) * XM + k0 + off;
                    v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
                }
                m.x[off / 8][t] = v;
            }
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                rr.template fill<F>(r, k0 + off, e);
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
            barrier();
            if (t0 < rem) {
                tile_sums(m, c);
            }
            barrier();
        }
        gemm_out(c, [&](int t, int r, f32 v) {
            if (t < rem) {
                const u32 task = a.tasks[g.off + chunk + t];
                a.part[(i64)task * LAT + grp * 64 + r] = v;
            }
        });
        barrier();
    }
}

// The products of an expert: 128 tokens (`cnt` of them there) times 256 rows of weights, 32 columns at a time. A lane brings one row, number `row` of
// matrix `w` with `rows` rows of K columns, and eight numbers each of two tokens: number t of the 128 lies at `token(t)`. Addresses are worked out once
// and not for every step: that saves the 20 registers that keep a fourth group from a WGP.
template <bool TIGHTS = false, class Token> DEV void expert_sums(Tile<128, 256, 32, 2>& m, AnyM w, i64 rows, int K, i64 row, int cnt, Token token, Acc<4, 4>& c) {
    const int l = tid(), wave = l >> 5;
    gemm_begin(c, wave_block<2, 4>(wave) * 64, (wave >> 1) * 64);
    const int t = l >> 2, off = l & 3;
    const f16* x[2] = {token(t < cnt ? t : 0) + off * 8, token(t + 64 < cnt ? t + 64 : 0) + off * 8};
    const auto run = [&](auto format) __attribute__((always_inline)) {
        constexpr int F = decltype(format)::f;
        const i64 n = rows * K, from = (row >> 8) * 256 * K + (row & 255) * 64;
        const u8 *sc = w.w + any_sc_at<F>(n), *sup = w.w + any_sup_at<F>(n), *ext = w.w + any_ext_at<F>(n);
#pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += 32) {
            const i64 at = (from + (k0 >> 6) * 16384 + (k0 & 63)) >> 5;
            const f16x8 a = *(const f16x8*)(x[0] + k0), b = *(const f16x8*)(x[1] + k0);
            const u32x4 low = any_low<F>(w.w, n, at), up = any_ext<F>(ext + at * any_extra(F));
            const u32 s = any_scales<F>(low, up, sc, sup, at);
            const f16x2 d = any_two<F>(sup, row * (K / 256) + (k0 >> 8));
            f16x8 e[4];
            any_fill<F>(low, up, s, d, e);
            m.x[off][t] = a; m.x[off][t + 64] = b;
#pragma unroll
            for (int i = 0; i < 4; ++i) m.w[i][l] = e[i];
            barrier();
            gemm_step<ANYT, !RDNA2, 4>(m, l, c.t0, c.n0, cnt, c);
            barrier();
        }
    };
    const int f = __builtin_amdgcn_readfirstlane(w.f);
    if constexpr (TIGHTS) any_pick_tight(f, run); else any_pick(f, run);
}
// A prompt's numbers as f16, rounded once for all that read them.
struct PHalfArgs { const f32* x; f16* y; i32 n; };
KERNEL WG(256) void p_half(PHalfArgs a) {
    const int i = (gid() * 256 + tid()) * 8;
    if (i < a.n) { const f32x8 v = *(const f32x8*)(a.x + i); *(f16x8*)(a.y + i) = {(f16)v[0], (f16)v[1], (f16)v[2], (f16)v[3], (f16)v[4], (f16)v[5], (f16)v[6], (f16)v[7]}; }
}

// Tile K depth of the prompt's attention value kernel: 64 (48 KB, one workgroup per CU) or 32 (24 KB, two per CU).
static constexpr int KS_ATTN_V = 32;

template <int TW, class Store> DEV void pair_out_clamp(const Acc<4, 4>& c, Store store) {
    const int l = tid(), wave = l >> 5, n = l & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                f32 g = c.c[j][i][q], u = c.c[j][i + 2][q];
                g = g < CLAMP ? g : CLAMP;
                u = u < -CLAMP ? -CLAMP : (u > CLAMP ? CLAMP : u);
                store(mm_token(c.t0 + j * 16, n, q), (wave / TW) * 32 + i * 16 + (n & 15), silu(g) * u);
            }
}

KERNEL WG(256) void p_groups_s1_wmma(PGroupsW1Args a) {
    LDS Tile<128, 256, 32, 2> m;
    LDS u32 tok[128];
    const SGroup g = a.groups[gidy()];
    const int y = gid();
    if (tid() < 128) tok[tid()] = tid() < (int)g.cnt ? a.tasks[g.off + tid()] / KX : 0;
    barrier();
    const u8* w = g.expert + up_offset(a.kind);
    const int bits = (a.kind >> 8) & 255;
    const int fmt = bits == 4 ? A_Q4K : bits == 5 ? A_Q5K : bits == 6 ? A_Q6K : A_IQ4XS;
    Acc<4, 4> c;
    expert_sums(m, AnyM{w, fmt}, 2 * XM, LAT, y * 256 + tid(), g.cnt, [&](int t) { return a.x + (i64)tok[t] * LAT; }, c);
    pair_out_clamp<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.mid[(i64)(g.off + t) * XM + y * 128 + r] = v; });
}

template <bool TIGHTS> DEV void groups_s1_any(const PGroupsW1Args& a) {
    LDS Tile<128, 256, 32, 2> m;
    LDS u32 tok[128];
    const SGroup g = a.groups[gidy()];
    const int y = gid();
    if (tid() < 128) tok[tid()] = tid() < (int)g.cnt ? a.tasks[g.off + tid()] / KX : 0;
    barrier();
    const int l = tid();
    Acc<4, 4> c; // of every 64 rows 32 are the gate's and 32 the same of up
    expert_sums<TIGHTS>(m, l >> 5 & 1 ? any_up_m(g.expert, a.kind) : any_gate_m(g.expert, a.kind), XM, LAT, y * 128 + (l >> 6) * 32 + (l & 31), g.cnt, [&](int t) { return a.x + (i64)tok[t] * LAT; }, c);
    pair_out_clamp<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.mid[(i64)(g.off + t) * XM + y * 128 + r] = v; });
}
KERNEL WG(256) void p_groups_s1_any_wmma(PGroupsW1Args a) { groups_s1_any<false>(a); }
KERNEL WG(256) void p_groups_s1_tight_wmma(PGroupsW1Args a) { groups_s1_any<true>(a); }

KERNEL WG(256) void p_groups_s2_wmma(PGroupsW2Args a) {
    LDS Tile<128, 256, 32, 2> m;
    const SGroup g = a.groups[gidy()];
    const int y = gid();
    const int bits = a.kind & 255;
    const int fmt = bits == 4 ? A_Q4K : bits == 5 ? A_Q5K : bits == 6 ? A_Q6K : A_IQ4XS;
    Acc<4, 4> c;
    expert_sums(m, AnyM{g.expert, fmt}, LAT, XM, y * 256 + tid(), g.cnt, [&](int t) { return a.mid + (i64)(g.off + t) * XM; }, c);
    gemm_out(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * LAT + y * 256 + r] = v; });
}

template <bool TIGHTS> DEV void groups_s2_any(const PGroupsW2Args& a) {
    LDS Tile<128, 256, 32, 2> m;
    const SGroup g = a.groups[gidy()];
    const int y = gid();
    Acc<4, 4> c;
    expert_sums<TIGHTS>(m, any_down_m(g.expert, a.kind), LAT, XM, y * 256 + tid(), g.cnt, [&](int t) { return a.mid + (i64)(g.off + t) * XM; }, c);
    gemm_out(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * LAT + y * 256 + r] = v; });
}
KERNEL WG(256) void p_groups_s2_any_wmma(PGroupsW2Args a) { groups_s2_any<false>(a); }
KERNEL WG(256) void p_groups_s2_tight_wmma(PGroupsW2Args a) { groups_s2_any<true>(a); }

KERNEL WG(192) void p_groups_s1(PGroupsS1Args a) {
    const SGroup g = a.groups[gidy()];
    const int grp = gid(), l = tid();
    const u8* w = g.expert + up_offset(a.kind);
    u32 j = 0;
    for (; j + 7 < g.cnt; j += 8) {
        const u32 p0 = g.off + j;
        tile_any4<LAT, X1, 8>(w, [&](int u) { return a.x + (i64)(a.tasks[p0 + u] / KX) * LAT; }, grp * 64, a.kind >> 8, [&](auto v) {
            if (l < 32) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const u32 p = p0 + u;
                    f32 gv = v(u, l), uv = v(u, 32 + l);
                    gv = gv < CLAMP ? gv : CLAMP;
                    uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                    a.mid[(i64)p * XM + grp * 32 + l] = silu(gv) * uv;
                }
            }
        });
    }
    if (j + 3 < g.cnt) {
        const u32 p0 = g.off + j;
        tile_any4<LAT, X1, 4>(w, [&](int u) { return a.x + (i64)(a.tasks[p0 + u] / KX) * LAT; }, grp * 64, a.kind >> 8, [&](auto v) {
            if (l < 32) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const u32 p = p0 + u;
                    f32 gv = v(u, l), uv = v(u, 32 + l);
                    gv = gv < CLAMP ? gv : CLAMP;
                    uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                    a.mid[(i64)p * XM + grp * 32 + l] = silu(gv) * uv;
                }
            }
        });
        j += 4;
    }
    if (j + 1 < g.cnt) {
        const u32 p0 = g.off + j, p1 = p0 + 1;
        const f32* xa = a.x + (i64)(a.tasks[p0] / KX) * LAT;
        const f32* xb = a.x + (i64)(a.tasks[p1] / KX) * LAT;
        tile_any2<LAT, X1>(w, xa, xb, grp * 64, a.kind >> 8, [&](auto v) {
            if (l < 32) {
                for (int u = 0; u < 2; ++u) {
                    const u32 p = u ? p1 : p0;
                    f32 gv = v(u, l), uv = v(u, 32 + l);
                    gv = gv < CLAMP ? gv : CLAMP;
                    uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                    a.mid[(i64)p * XM + grp * 32 + l] = silu(gv) * uv;
                }
            }
        });
        j += 2;
    }
    for (; j < g.cnt; ++j) {
        const u32 p = g.off + j;
        const int t = a.tasks[p] / KX;
        const f32* x = a.x + (i64)t * LAT;
        f32* mid = a.mid + (i64)p * XM;
        const auto out = [&](auto sum) {
            if (l < 32) {
                f32 gv = sum(l), uv = sum(32 + l);
                gv = gv < CLAMP ? gv : CLAMP;
                uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                mid[grp * 32 + l] = silu(gv) * uv;
            }
        };
        tile_any<LAT, X1>(w, x, grp * 64, a.kind >> 8, out);
    }
}
KERNEL WG(192) void p_groups_s2(PGroupsS2Args a) {
    const SGroup g = a.groups[gidy()];
    const int grp = gid(), l = tid();
    u32 j = 0;
    for (; j + 7 < g.cnt; j += 8) {
        const u32 p0 = g.off + j;
        tile_any4<XM, X2, 8>(g.expert, [&](int u) { return a.mid + (i64)(p0 + u) * XM; }, grp * 64, a.kind & 255, [&](auto v) {
            if (l < 64) {
#pragma unroll
                for (int u = 0; u < 8; ++u) a.part[(i64)a.tasks[p0 + u] * LAT + grp * 64 + l] = v(u, l);
            }
        });
    }
    if (j + 3 < g.cnt) {
        const u32 p0 = g.off + j;
        tile_any4<XM, X2, 4>(g.expert, [&](int u) { return a.mid + (i64)(p0 + u) * XM; }, grp * 64, a.kind & 255, [&](auto v) {
            if (l < 64) {
#pragma unroll
                for (int u = 0; u < 4; ++u) a.part[(i64)a.tasks[p0 + u] * LAT + grp * 64 + l] = v(u, l);
            }
        });
        j += 4;
    }
    if (j + 1 < g.cnt) {
        const u32 p0 = g.off + j, p1 = p0 + 1;
        const f32* ma = a.mid + (i64)p0 * XM;
        const f32* mb = a.mid + (i64)p1 * XM;
        const u32 t0 = a.tasks[p0], t1 = a.tasks[p1];
        tile_any2<XM, X2>(g.expert, ma, mb, grp * 64, a.kind & 255, [&](auto v) {
            if (l < 64) { a.part[(i64)t0 * LAT + grp * 64 + l] = v(0, l); a.part[(i64)t1 * LAT + grp * 64 + l] = v(1, l); }
        });
        j += 2;
    }
    for (; j < g.cnt; ++j) {
        const u32 p = g.off + j;
        const f32* mid = a.mid + (i64)p * XM;
        const u32 task = a.tasks[p];
        f32* y = a.part + (i64)task * LAT;
        const auto out = [&](auto sum) { if (l < 64) y[grp * 64 + l] = sum(l); };
        tile_any<XM, X2>(g.expert, mid, grp * 64, a.kind & 255, out);
    }
}
template <int FA, int FB, int K, int NW, i64 N, int TOK, int ROWS, bool TWO, class XAt>
DEV void tile_rows_multi(const u8* a, const u8* b, XAt xat, int r0, int first, f32 (&part)[TOK][NW][64], f32 (&accbuf)[TOK][4][192]) {
    constexpr int STEPS = K / 64 / NW, PER = TWO ? ROWS / 2 : ROWS;
    static_assert(STEPS * 64 <= 256);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64, high = (int)any_tile(N / K, r0);
    f16x2 sup[4];
#pragma unroll
    for (int t = 0; t < TOK; ++t) { accbuf[t][0][l] = 0; accbuf[t][1][l] = 0; accbuf[t][2][l] = 0; accbuf[t][3][l] = 0; }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int s = (r0 + r % PER * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8);
        sup[r] = r < PER ? any_two<FA>(a + any_sup_at<FA>(N), s) : any_two<FB>(b + any_sup_at<FB>(N), s);
    }
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int at = (tile + st * high * 64) / 32 + row * 2 + sub;
        u32x4 v[4], up[4]; u32 sc[4];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) v[r] = r < PER ? any_low<FA>(a, N, at + r % PER * 32) : any_low<FB>(b, N, at + r % PER * 32);
        any_more_of<FA, 0, PER, N>(a, at, v, up, sc);
        if constexpr (TWO) any_more_of<FB, PER, PER, N>(b, at, v, up, sc);
#pragma unroll 1
        for (int t = 0; t < TOK; ++t) {
            const f32* x = xat(t);
            f32 acc_t[4];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc_t[r] = accbuf[t][r][l];
            const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
            f32x4 xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = xp[i];
            f32 xs[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
            any_add<FA, 0, PER>(v, up, sc, sup, xv, xs, acc_t);
            if constexpr (TWO) any_add<FB, PER, PER>(v, up, sc, sup, xv, xs, acc_t);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) accbuf[t][r][l] = acc_t[r];
        }
    }
#pragma unroll 1
    for (int t = 0; t < TOK; ++t) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) { const f32 val = lane_sum<2>(accbuf[t][r][l]); if (sub == 0) part[t][wave][(first + r) * 16 + row] = val; }
    }
}

#define HY4_ANY_MULTI_TWO(A, B) case A | B << 5: tile_rows_multi<A, B, K, NW, N, TOK, 4, true>(a.w, b.w, xat, r0, 0, part, accbuf); break;
template <int TOK, int K, int NW, i64 N, bool TWO, class XAt, class Fin>
DEV void tile_any_multi(AnyM a, AnyM b, XAt xat, int r0, Fin fin) {
    LDS f32 part[TOK][NW][64];
    LDS f32 accbuf[TOK][4][192];
    if constexpr (!TWO) any_pick(a.f, [&](auto F) { tile_rows_multi<decltype(F)::f, decltype(F)::f, K, NW, N, TOK, 4, false>(a.w, a.w, xat, r0, 0, part, accbuf); });
    else if (a.f == b.f) any_pick(a.f, [&](auto F) { tile_rows_multi<decltype(F)::f, decltype(F)::f, K, NW, N, TOK, 4, true>(a.w, b.w, xat, r0, 0, part, accbuf); });
    else switch (a.f | b.f << 5) {
        ANY_PAIRS(HY4_ANY_MULTI_TWO)
        default:
#pragma unroll 1
            for (int i = 0; i < 2; ++i) any_pick(i ? b.f : a.f, [&](auto F) { tile_rows_multi<decltype(F)::f, decltype(F)::f, K, NW, N, TOK, 2, false>(i ? b.w : a.w, i ? b.w : a.w, xat, r0, i * 2, part, accbuf); });
    }
    barrier();
    fin([&](int t, int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[t][i][r];
        return v;
    });
    barrier();
}
#undef HY4_ANY_MULTI_TWO

KERNEL WG(192) void p_groups_s1_any(PGroupsS1Args a) {
    const SGroup g = a.groups[gidy()];
    const int grp = gid(), l = tid();
    const AnyM gate = any_gate_m(g.expert, a.kind), up = any_up_m(g.expert, a.kind);
    u32 j = 0;
    for (; j + 7 < g.cnt; j += 8) {
        const u32 p0 = g.off + j;
        tile_any_multi<8, LAT, LAT / 256, XN, true>(gate, up, [&](int u) { return a.x + (i64)(a.tasks[p0 + u] / KX) * LAT; }, grp * 32, [&](auto v) {
            if (l < 32) {
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const u32 p = p0 + u;
                    f32 gv = v(u, l), uv = v(u, 32 + l);
                    gv = gv < CLAMP ? gv : CLAMP;
                    uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                    a.mid[(i64)p * XM + grp * 32 + l] = silu(gv) * uv;
                }
            }
        });
    }
    if (j + 3 < g.cnt) {
        const u32 p0 = g.off + j;
        tile_any_multi<4, LAT, LAT / 256, XN, true>(gate, up, [&](int u) { return a.x + (i64)(a.tasks[p0 + u] / KX) * LAT; }, grp * 32, [&](auto v) {
            if (l < 32) {
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const u32 p = p0 + u;
                    f32 gv = v(u, l), uv = v(u, 32 + l);
                    gv = gv < CLAMP ? gv : CLAMP;
                    uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                    a.mid[(i64)p * XM + grp * 32 + l] = silu(gv) * uv;
                }
            }
        });
        j += 4;
    }
    for (; j < g.cnt; ++j) {
        const u32 p = g.off + j;
        const f32* x = a.x + (i64)(a.tasks[p] / KX) * LAT;
        f32* mid = a.mid + (i64)p * XM;
        const auto out = [&](auto sum) {
            if (l < 32) {
                f32 gv = sum(l), uv = sum(32 + l);
                gv = gv < CLAMP ? gv : CLAMP;
                uv = uv < -CLAMP ? -CLAMP : (uv > CLAMP ? CLAMP : uv);
                mid[grp * 32 + l] = silu(gv) * uv;
            }
        };
        tile_any<LAT, LAT / 256, XN, true>(gate, up, x, grp * 32, out);
    }
}
KERNEL WG(192) void p_groups_s2_any(PGroupsS2Args a) {
    const SGroup g = a.groups[gidy()];
    const int grp = gid(), l = tid();
    const AnyM down = any_down_m(g.expert, a.kind);
    u32 j = 0;
    for (; j + 7 < g.cnt; j += 8) {
        const u32 p0 = g.off + j;
        tile_any_multi<8, XM, XM / 256, XN, false>(down, down, [&](int u) { return a.mid + (i64)(p0 + u) * XM; }, grp * 64, [&](auto v) {
            if (l < 64) {
#pragma unroll
                for (int u = 0; u < 8; ++u) a.part[(i64)a.tasks[p0 + u] * LAT + grp * 64 + l] = v(u, l);
            }
        });
    }
    if (j + 3 < g.cnt) {
        const u32 p0 = g.off + j;
        tile_any_multi<4, XM, XM / 256, XN, false>(down, down, [&](int u) { return a.mid + (i64)(p0 + u) * XM; }, grp * 64, [&](auto v) {
            if (l < 64) {
#pragma unroll
                for (int u = 0; u < 4; ++u) a.part[(i64)a.tasks[p0 + u] * LAT + grp * 64 + l] = v(u, l);
            }
        });
        j += 4;
    }
    for (; j < g.cnt; ++j) {
        const u32 p = g.off + j;
        const f32* mid = a.mid + (i64)p * XM;
        f32* y = a.part + (i64)a.tasks[p] * LAT;
        const auto out = [&](auto sum) { if (l < 64) y[grp * 64 + l] = sum(l); };
        tile_any<XM, XM / 256, XN, false>(down, down, mid, grp * 64, out);
    }
}
struct PMergeSArgs { const f32* wts; const u8* on; const f32* part; const f32* cpu; f32* y; };
KERNEL WG(256) void p_merge_shared(PMergeSArgs a) {
    const int i = gid() * 256 + tid(), t = gidy();
    if (i >= LAT) return;
    const f32* w = a.wts + (i64)t * KX;
    const u8* on = a.on + (i64)t * KX;
    bool all = true;
#pragma unroll
    for (int k = 0; k < KX; ++k) all &= on[k] != 0;
    f32 acc = a.cpu && !all ? a.cpu[(i64)t * XI + i] : 0.0f;
#pragma unroll
    for (int k = 0; k < KX; ++k) if (on[k]) acc += w[k] * a.part[(i64)(t * KX + k) * LAT + i];
    a.y[(i64)t * LAT + i] = acc;
}

// ================================================================ BF16 output head
struct HeadArgs { const u16* w; const f32* x; f32* y; i32 k, rows; f32 scale; };
DEV f32 dot4_bf16(u32x2 p, f32x4 xv) {
    const f32 a0 = as_f32((p.x & 0xFFFFu) << 16), a1 = as_f32((p.x >> 16) << 16);
    const f32 a2 = as_f32((p.y & 0xFFFFu) << 16), a3 = as_f32((p.y >> 16) << 16);
    return a0 * xv.x + a1 * xv.y + a2 * xv.z + a3 * xv.w;
}
// Where a row begins to be read: waves that start at the same moment and all read the same columns would ask only a few of the card's memory
// channels. So every row has a beginning of its own and goes round.
DEV int row_from(int row, int n) { return (row & 7) * (n >> 3); }
DEV int step_of(int i, int from, int n) { const int e = i + from; return i < n ? (e < n ? e : e - n) : 0; }
// Rows of the head times up to four inputs, four rows per wave, with the next loads on their way while this is added up. The same order for any T.
constexpr int HEAD_ROWS = 4;
template <int T> DEV void head_rows(const u16* w, const f32* x, f32* y, i32 k, i32 rows, i64 stride, f32 scale) {
    constexpr int N = T == 1 ? 8 : 4;
    const int l = tid(), lane = l & 31, n = k / 128, first = (gid() * 8 + (l >> 5)) * HEAD_ROWS;
#pragma unroll 1
    for (int row = first; row < first + HEAD_ROWS && row < rows; ++row) {
        const u32x2* wr = (const u32x2*)(w + (i64)row * k);
        const int from = row_from(row, n);
        f32 acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] = 0;
#pragma unroll 1
        for (int i = 0; i < n; i += N) {
            u32x2 q[N]; f32x4 v[T][N];
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const int e = step_of(i + c, from, n) * 32 + lane;
                q[c] = wr[e];
#pragma unroll
                for (int t = 0; t < T; ++t) v[t][c] = ((const f32x4*)(x + (i64)t * k))[e];
            }
#pragma unroll
            for (int c = 0; c < N; ++c)
#pragma unroll
                for (int t = 0; t < T; ++t) acc[t] += i + c < n ? dot4_bf16(q[c], v[t][c]) : 0.0f;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) { const f32 v = lane_sum<32>(acc[t]); if (lane == 0) y[t * stride + row] = v * scale; }
    }
}
KERNEL WG(256) void d_head_bf16(HeadArgs a) { head_rows<1>(a.w, a.x, a.y, a.k, a.rows, 0, a.scale); }

// ================================================================ RoPE, MLA preparation and attention
extern "C" __attribute__((device)) float __ocml_sin_f32(float);
extern "C" __attribute__((device)) float __ocml_cos_f32(float);

static constexpr f32 KQ_SCALE = 1.0f / 16.0f;

// RoPE frequencies come from turns[i] = base^(-2 i / ROT), prepared on the host.
struct Turn { f32 c, s; };
DEV Turn turn_at(const double* turns, int pair, i32 pos) {
    const double t = (double)pos * turns[pair];
    const f32 angle = (f32)(t - __builtin_floor(t)) * 6.283185307179586f;
    return {__ocml_cos_f32(angle), __ocml_sin_f32(angle)};
}
DEV void rot_pair(f32& a, f32& b, Turn t) { const f32 x = a * t.c - b * t.s, y = a * t.s + b * t.c; a = x; b = y; }
DEV i32 rope_pos(const i32* p, int v, i32 fallback) { return p ? p[(i64)v * 3] : fallback; }
DEV i32 mrope_pos_sel(const i32* p, int v, i32 p0, i32 p1, i32 p2, int pair) {
    const int sec = pair % 32;
    if (sec % 3 == 1 && sec < 30) return p ? p[(i64)v * 3 + 1] : p1;
    if (sec % 3 == 2 && sec < 30) return p ? p[(i64)v * 3 + 2] : p2;
    return p ? p[(i64)v * 3] : p0;
}

// Rotate the trailing `rot` (64) values of n vectors of `stride` floats, at element `off`.
// Text mode keeps consecutive pairs; M-RoPE converts interleaved pairs to NeoX halves (out[i], out[32+i]).
struct RopeArgs { f32* x; const double* turns; const i32* pos; i32 p0, p1, p2, n, stride, off, mrope; };
KERNEL WG(32) void d_rope(RopeArgs a) {
    LDS f32 t0[32], t1[32];
    const int lane = tid(), v = gid();
    if (v >= a.n) return;
    f32* x = a.x + (i64)v * a.stride + a.off;
    const f32 a0 = x[lane * 2], a1 = x[lane * 2 + 1];
    Turn tr;
    if (a.mrope) {
        const int sec = lane;
        const i32 pos = mrope_pos_sel(a.pos, v, a.p0, a.p1, a.p2, sec);
        tr = turn_at(a.turns, lane, pos);
    } else {
        tr = turn_at(a.turns, lane, rope_pos(a.pos, v, a.p0));
    }
    const f32 r0 = a0 * tr.c - a1 * tr.s, r1 = a0 * tr.s + a1 * tr.c;
    if (a.mrope) {
        t0[lane] = r0; t1[lane] = r1;
        barrier();
        x[lane] = t0[lane]; x[32 + lane] = t1[lane];
    } else {
        x[lane * 2] = r0; x[lane * 2 + 1] = r1;
    }
}

// kv_a_mqa raw [n * 576] -> RMSNorm first 512 with weight, rope tail k_pe, write f16 n * 576 cache rows.
struct MlaKvArgs { const f32* raw; const f32* norm; u8* out; const double* turns; const i32* pos; i32 p0, p1, p2, n, mrope; };
KERNEL WG(256) void d_mla_kv(MlaKvArgs a) {
    LDS f32 sums[8];
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gid();
    if (t >= a.n) return;
    const f32* raw = a.raw + (i64)t * KEY_LEN;
    f16* out = (f16*)(a.out + (i64)t * KEY_LEN * 2);
    f32 ss = 0;
    for (int i = l; i < KVR; i += 256) { const f32 v = raw[i]; ss += v * v; }
    ss = lane_sum<32>(ss);
    if (lane == 0) sums[wave] = ss;
    barrier();
    f32 tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const f32 r = rsqrt(tot * (1.0f / KVR) + NORM_EPS);
    for (int i = l; i < KVR; i += 256) out[i] = (f16)(raw[i] * r * a.norm[i]);
    if (l < 32) {
        const f32 a0 = raw[KVR + l * 2], a1 = raw[KVR + l * 2 + 1];
        Turn tr;
        if (a.mrope) {
            const i32 pos = mrope_pos_sel(a.pos, t, a.p0, a.p1, a.p2, l);
            tr = turn_at(a.turns, l, pos);
        } else {
            tr = turn_at(a.turns, l, rope_pos(a.pos, t, a.p0));
        }
        const f32 r0 = a0 * tr.c - a1 * tr.s, r1 = a0 * tr.s + a1 * tr.c;
        if (a.mrope) { out[KVR + l] = (f16)r0; out[KVR + 32 + l] = (f16)r1; }
        else { out[KVR + l * 2] = (f16)r0; out[KVR + l * 2 + 1] = (f16)r1; }
    }
}

// q_b raw [heads * 256] with roped q_pe; absorb q_nope (192) through tiled attn_k_b (512 rows) -> [heads * 576].
DEV f32 tiled_q8_row(const u8* w, const u8* s, int row, int k, const f32* x, int lane) {
    const int kb = k / 32;
    const f16* sc = (const f16*)s;
    f32 acc = 0;
    for (int c = 0; c < kb; ++c) {
        const int q = (row / 256) * 256 * kb + (c / 2) * 512 + (row % 256) * 2 + (c % 2);
        acc = __builtin_fmaf((f32)(i32)(i8)w[q * 32 + lane] * x[c * 32 + lane], (f32)sc[q], acc);
    }
    return lane_sum<32>(acc);
}
// The same order for tiled matrices held as raw BF16/F16 values per head.
// T_F32: what a file has in another format than 8 or 16 bits and what those cannot hold exactly.
static constexpr int T_F32 = 255;
DEV constexpr i64 tiled_bytes(int fmt) { return fmt == T_F32 ? 4 : 2; }
DEV f32 tiled_row_fmt(const u8* w, const u8* s, int row, int k, const f32* x, int lane, int fmt) {
    if (!fmt) return tiled_q8_row(w, s, row, k, x, lane);
    const u8* rp = w + (i64)row * k * tiled_bytes(fmt);
    f32 acc = 0;
    if (fmt == T_F32) { const f32* p = (const f32*)rp; for (int i = lane; i < k; i += 32) acc += p[i] * x[i]; }
    else if (fmt == A_F16) { const f16* p = (const f16*)rp; for (int i = lane; i < k; i += 32) acc += (f32)p[i] * x[i]; }
    else { const u16* p = (const u16*)rp; for (int i = lane; i < k; i += 32) acc += as_f32((u32)p[i] << 16) * x[i]; }
    return lane_sum<32>(acc);
}
struct AbsorbArgs { const f32* qraw; f32* qcur; const u8* kw; const u8* ks; i32 heads; };
KERNEL WG(256) void d_absorb_q(AbsorbArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, grp = gid();
    const int per = KVR / 8, head = grp / per, rg = grp % per;
    if (head >= a.heads) return;
    const int row = rg * 8 + wave;
    const f32* qr = a.qraw + (i64)head * KEY_MLA;
    const u8* kw = a.kw + (i64)head * KVR * NOPE;
    const u8* ks = a.ks + (i64)head * (KVR * NOPE / 16);
    const f32 v = tiled_q8_row(kw, ks, row, NOPE, qr, lane);
    if (lane == 0) a.qcur[(i64)head * KEY_LEN + row] = v;
    if (rg == 0 && l < ROT) a.qcur[(i64)head * KEY_LEN + KVR + l] = qr[NOPE + l];
}

struct GateArgs { f32* a; const f32* g; i32 n; };
KERNEL WG(256) void d_gate_mul(GateArgs a) {
    const int i = gid() * 256 + tid();
    if (i < a.n) a.a[i] *= sigmoid(a.g[i]);
}

DEV f32 warp_max(f32 v) {
    f32 o;
    o = as_f32(xmask<1>(as_u32(v))); v = v > o ? v : o;
    o = as_f32(xmask<2>(as_u32(v))); v = v > o ? v : o;
    o = as_f32(xmask<4>(as_u32(v))); v = v > o ? v : o;
    o = as_f32(xmask<8>(as_u32(v))); v = v > o ? v : o;
    o = as_f32(swap16(as_u32(v))); v = v > o ? v : o;
    return v;
}
DEV f32 block_max(f32 v, f32* red, int lane, int wave) {
    v = warp_max(v);
    if (lane == 0) red[wave] = v;
    barrier();
    f32 m = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) if (red[i] > m) m = red[i];
    barrier();
    return m;
}
DEV f32 block_sum(f32 v, f32* red, int lane, int wave) {
    v = lane_sum<32>(v);
    if (lane == 0) red[wave] = v;
    barrier();
    f32 s = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) s += red[i];
    barrier();
    return s;
}

// SWA attention: 64 heads, latent f16 [576] ring rows, sinks, then per-head attn_v_b (tiled Q8 [256][512]).
// `d_attn_swa_ref` keeps one f32 score per window token for each head in the work buffer, which crosses waves, so its two
// hand-offs use workgroup fences as well as s_barrier; hy4-test compares the kernel in use with it bit for bit.
struct AttnSwaArgs { const f32* q; const u8* ring; const f32* sinks; const u8* vw; const u8* vs; f32* out; f32* work; i32 pos, start; };
KERNEL WG(256) void d_attn_swa_ref(AttnSwaArgs a) {
    LDS f32 ql[KEY_LEN];
    LDS f32 lat[KVR];
    LDS f32 red[8];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid();
    if (head >= HEADS_SWA) return;
    const f32* qh = a.q + (i64)head * KEY_LEN;
    for (int i = l; i < KEY_LEN; i += 256) ql[i] = qh[i];
    barrier();
    const int n = a.pos - a.start + 1;
    f32* logits = a.work + (i64)head * SWA_RING;
    for (int i = wave; i < n; i += 8) {
        const int slot = a.start + i;
        const f16* key = kv_row(a.ring, slot);
        f32 acc = 0;
        for (int k = lane; k < KEY_LEN; k += 32) acc = __builtin_fmaf(ql[k], (f32)key[k], acc);
        acc = lane_sum<32>(acc) * KQ_SCALE;
        if (lane == 0) logits[i] = acc;
    }
    barrier_global();
    f32 mx = -__builtin_inff();
    for (int i = l; i < n; i += 256) { const f32 v = logits[i]; if (v > mx) mx = v; }
    mx = block_max(mx, red, lane, wave);
    const f32 sk = a.sinks[head];
    if (sk > mx) mx = sk;
    f32 ss = 0;
    for (int i = l; i < n; i += 256) { const f32 w = __ocml_exp_f32(logits[i] - mx); logits[i] = w; ss += w; }
    barrier_global();
    ss = block_sum(ss, red, lane, wave) + __ocml_exp_f32(sk - mx);
    barrier();
    const f32 invz = 1.0f / ss;
    for (int half = 0; half < 2; ++half) {
        const int d = l + half * 256;
        f32 acc = 0;
        for (int i = 0; i < n; ++i) {
            const int slot = a.start + i;
            const f16* row = kv_row(a.ring, slot);
            acc = __builtin_fmaf(logits[i] * invz, (f32)row[d], acc);
        }
        lat[d] = acc;
    }
    barrier();
    const u8* vw = a.vw + (i64)head * VAL_MLA * KVR;
    const u8* vs = a.vs + (i64)head * (VAL_MLA * KVR / 16);
    for (int row = wave; row < VAL_MLA; row += 8) {
        const f32 v = tiled_q8_row(vw, vs, row, KVR, lat, lane);
        if (lane == 0) a.out[(i64)head * VAL_MLA + row] = v;
    }
}

// Eight rows per wave, G times, of a matrix in tiles of 256 rows: a lane has 16 columns of a row. x(c): columns 4c to 4c + 3.
template <int K, int G, class X> DEV void tiled_rows(const u8* w, const u8* s, int row0, X x, f32 (&out)[G]) {
    constexpr int KB = K / 32, PAIRS = K / 64, STEP = 3 + (K > 256);
    const int lane = tid() & 31, part = lane & 3;
    const f16* sc = (const f16*)s;
#pragma unroll
    for (int g = 0; g < G; ++g) out[g] = 0;
#pragma unroll 1
    for (int p0 = 0; p0 < PAIRS; p0 += STEP) {
        u32x4 q[STEP][G];
        f32 f[STEP][G];
        f32x4 v[STEP][4];
#pragma unroll
        for (int i = 0; i < STEP; ++i) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int row = row0 + g * 8, b = (row >> 8) * 256 * KB + (p0 + i) * 512 + (row & 255) * 2;
                q[i][g] = ((const u32x4*)(w + b * 32))[lane];
                f[i][g] = (f32)sc[b + (lane >> 1)];
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) v[i][c] = x((p0 + i) * 16 + part * 4 + c);
        }
#pragma unroll
        for (int i = 0; i < STEP; ++i)
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const f32 d = (dot4_q8(q[i][g].x, v[i][0]) + dot4_q8(q[i][g].y, v[i][1])) + (dot4_q8(q[i][g].z, v[i][2]) + dot4_q8(q[i][g].w, v[i][3]));
                out[g] = __builtin_fmaf(d, f[i][g], out[g]);
            }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) out[g] = lane_sum<4>(out[g]);
}

// One head of latent attention in a workgroup of 1024 threads: `lat` becomes the mean of the values of n rows of the cache, weighted by how well
// their keys fit the query `qh`, with a sink; then come the head's rows of attn_v_b. cell(i) names the row, or NO_CELL. Nearly all the time goes
// by with waiting for memory, so 32 waves ask for different rows, a thread takes eight numbers of a row at once, and many rows are under way.
constexpr u32 NO_CELL = 0xFFFFFFFFu;
// TEAM threads of a workgroup, of which several may do this side by side. Without `out` nothing is written; `gate`: what the output is gated by.
template <int TEAM, int CELLS> struct HeadLds { f32x4 lat[KVR / 4]; f32 logits[CELLS], part[TEAM / 64][KVR], red[TEAM / 32]; };
template <int TEAM, int CELLS, class C> DEV void mla_head(HeadLds<TEAM, CELLS>& s, const f32* qh, const u8* cache, int n, f32 sink, const u8* vw, const u8* vs, u32 vfmt, f32* out, const f32* gate, C cell) {
    constexpr int WAVES = TEAM / 32, PARTIES = TEAM / (KVR / 8);  // a party of 64 threads adds up every PARTIES-th row
    const int l = tid() % TEAM, lane = l & 31, wave = l >> 5;
    const auto row = [&](u32 c) { return kv_row(cache, c == NO_CELL ? 0 : c); };
    constexpr int KEYS = 4, VALS = 8;
    static_assert(KVR == 512 && KEY_LEN == KVR + 64);
    f32 q[18];
#pragma unroll
    for (int j = 0; j < 8; ++j) { q[j] = qh[lane * 8 + j]; q[8 + j] = qh[256 + lane * 8 + j]; }
    q[16] = qh[KVR + lane * 2]; q[17] = qh[KVR + lane * 2 + 1];
#pragma unroll 1
    for (int i = wave; i < n; i += WAVES * KEYS) {
        u32 at[KEYS];
        f16x8 k0[KEYS], k1[KEYS];
        f16x2 k2[KEYS];
#pragma unroll
        for (int j = 0; j < KEYS; ++j) {
            at[j] = i + j * WAVES < n ? cell(i + j * WAVES) : NO_CELL;
            const f16* r = row(at[j]);
            k0[j] = ((const f16x8*)r)[lane]; k1[j] = ((const f16x8*)r)[32 + lane]; k2[j] = ((const f16x2*)(r + KVR))[lane];
        }
#pragma unroll
        for (int j = 0; j < KEYS; ++j) {
            f32 acc = q[16] * (f32)k2[j].x + q[17] * (f32)k2[j].y;
#pragma unroll
            for (int c = 0; c < 8; ++c) acc = __builtin_fmaf(q[8 + c], (f32)k1[j][c], __builtin_fmaf(q[c], (f32)k0[j][c], acc));
            acc = lane_sum<32>(acc) * KQ_SCALE;
            if (lane == 0 && i + j * WAVES < n) s.logits[i + j * WAVES] = at[j] == NO_CELL ? -__builtin_inff() : acc;
        }
    }
    barrier();
    f32 mx = -__builtin_inff();
    for (int i = l; i < n; i += TEAM) { const f32 v = s.logits[i]; if (v > mx) mx = v; }
    mx = warp_max(mx);
    if (lane == 0) s.red[wave] = mx;
    barrier();
    mx = sink;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) { const f32 v = s.red[i]; if (v > mx) mx = v; }
    barrier();
    f32 sum = 0;
    for (int i = l; i < n; i += TEAM) { const f32 w = __ocml_exp_f32(s.logits[i] - mx); s.logits[i] = w; sum += w; }
    sum = lane_sum<32>(sum);
    if (lane == 0) s.red[wave] = sum;
    barrier();
    sum = __ocml_exp_f32(sink - mx);
#pragma unroll
    for (int i = 0; i < WAVES; ++i) sum += s.red[i];
    const f32 inv = 1.0f / sum;
    const int piece = l & 63, party = l >> 6;
    f32 acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int i = party; i < n; i += PARTIES * VALS) {
        f16x8 v[VALS];
        f32 w[VALS];
#pragma unroll
        for (int j = 0; j < VALS; ++j) {
            const int at = i + j * PARTIES;
            const bool in = at < n;
            w[j] = in ? s.logits[at] * inv : 0.0f; // 0 where there is no cell
            v[j] = ((const f16x8*)row(in ? cell(at) : NO_CELL))[piece];
        }
#pragma unroll
        for (int j = 0; j < VALS; ++j)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[c] = __builtin_fmaf(w[j], (f32)v[j][c], acc[c]);
    }
#pragma unroll
    for (int c = 0; c < 8; ++c) s.part[party][piece * 8 + c] = acc[c];
    barrier();
    if (l < KVR) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < PARTIES; ++i) v += s.part[i][l];
        ((f32*)s.lat)[l] = v;
    }
    barrier();
    const auto put = [&](int r, f32 v) { if (out) out[r] = gate ? v * sigmoid(gate[r]) : v; };
    if (!vfmt) {
        constexpr int G = VAL_MLA / 8 / WAVES;
        f32 v[G];
        tiled_rows<KVR, G>(vw, vs, wave * 8 * G, [&](int c) { return s.lat[c]; }, v);
#pragma unroll
        for (int g = 0; g < G; ++g) if ((lane & 3) == 0) put((wave * G + g) * 8 + (lane >> 2), v[g]);
        return;
    }
    for (int r = wave; r < VAL_MLA; r += WAVES) {
        const f32 v = tiled_row_fmt(vw, vs, r, KVR, (const f32*)s.lat, lane, vfmt);
        if (lane == 0) put(r, v);
    }
}
// Window attention: the last rows of the chat.
KERNEL WG(1024) void d_attn_swa(AttnSwaArgs a) {
    LDS HeadLds<1024, SWA_WINDOW> s;
    const int head = gid(), n = a.pos - a.start + 1;
    if (head >= HEADS_SWA || n > SWA_WINDOW) return;
    mla_head<1024>(s, a.q + (i64)head * KEY_LEN, a.ring, n, a.sinks[head], a.vw + (i64)head * VAL_MLA * KVR, a.vs + (i64)head * (VAL_MLA * KVR / 16), 0, a.out + (i64)head * VAL_MLA, nullptr, [&](int i) { return (u32)(a.start + i); });
}

// Sparse attention: 32 heads, selected cells (u32; 0xFFFFFFFF skips), sparse f16 cache [ctx][576], sinks and attn_v_b.
struct AttnSparseArgs { const f32* q; const u8* cache; const u32* cells; const f32* sinks; const u8* vw; const u8* vs; f32* out; i32 n_cells; };
KERNEL WG(1024) void d_attn_sparse(AttnSparseArgs a) {
    LDS HeadLds<1024, TOP_K_CELLS> s;
    LDS u32 cells[TOP_K_CELLS];
    const int head = gid();
    if (head >= HEADS_SPARSE) return;
    for (int i = tid(); i < a.n_cells; i += 1024) cells[i] = a.cells[i];
    barrier();
    mla_head<1024>(s, a.q + (i64)head * KEY_LEN, a.cache, a.n_cells, a.sinks[head], a.vw + (i64)head * VAL_MLA * KVR, a.vs + (i64)head * (VAL_MLA * KVR / 16), 0, a.out + (i64)head * VAL_MLA, nullptr, [&](int i) { return cells[i]; });
}

// ================================================================ pooled lightning indexer
// Cache write: comp_value and comp_gate are Q8 or F32 [128][128]; out is 256 f16: value[128], gate[128].
DEV f32 idx_store(const f32* vf, const u8* w, const u8* s, const f32* x, int r, int lane) {
    if (vf) {
        const f32* row = vf + (i64)r * INDEXER_KEY;
        f32 acc = 0;
        for (int i = lane; i < INDEXER_KEY; i += 32) acc += row[i] * x[i];
        return lane_sum<32>(acc);
    }
    return q8_warp(w + r * INDEXER_KEY, s + r * (INDEXER_KEY / 16), x, INDEXER_KEY, lane);
}
struct IdxStoreArgs { const f32* ik; const u8* vw; const u8* vs; const u8* gw; const u8* gs; const f32* vf; const f32* gf; u8* out; };
KERNEL WG(256) void d_indexer_store(IdxStoreArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= IDX_ROW) return;
    const bool gate = row >= INDEXER_KEY;
    const int r = gate ? row - INDEXER_KEY : row;
    const f32 v = idx_store(gate ? a.gf : a.vf, gate ? a.gw : a.vw, gate ? a.gs : a.vs, a.ik, r, lane);
    if (lane == 0) ((f16*)a.out)[row] = (f16)v;
}

// Pool builder: groups of 4 cells, per-channel softmax over gate + APE, weighted sum of values -> raw f32 [n][128].
struct IdxPoolArgs { const u8* cache; const u32* cells; const f32* ape; f32* out; i32 n; };
KERNEL WG(256) void d_indexer_pool(IdxPoolArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5, p = gid() * 8 + wave;
    if (p >= a.n) return;
    const u32* cells = a.cells + (i64)p * KPOOL;
    const u32 c0 = cells[0], c1 = cells[1], c2 = cells[2], c3 = cells[3];
    const f16* r0 = idx_row(a.cache, c0);
    const f16* r1 = idx_row(a.cache, c1);
    const f16* r2 = idx_row(a.cache, c2);
    const f16* r3 = idx_row(a.cache, c3);
    f32* out = a.out + (i64)p * INDEXER_KEY;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int c = lane + q * 32;
        const f32 l0 = (f32)r0[INDEXER_KEY + c] + a.ape[INDEXER_KEY * 0 + c];
        const f32 l1 = (f32)r1[INDEXER_KEY + c] + a.ape[INDEXER_KEY * 1 + c];
        const f32 l2 = (f32)r2[INDEXER_KEY + c] + a.ape[INDEXER_KEY * 2 + c];
        const f32 l3 = (f32)r3[INDEXER_KEY + c] + a.ape[INDEXER_KEY * 3 + c];
        f32 mx = l0 > l1 ? l0 : l1; mx = l2 > mx ? l2 : mx; mx = l3 > mx ? l3 : mx;
        const f32 e0 = __ocml_exp_f32(l0 - mx), e1 = __ocml_exp_f32(l1 - mx), e2 = __ocml_exp_f32(l2 - mx), e3 = __ocml_exp_f32(l3 - mx);
        const f32 z = (e0 + e1) + (e2 + e3);
        const f32 v0 = (f32)r0[c], v1 = (f32)r1[c], v2 = (f32)r2[c], v3 = (f32)r3[c];
        out[c] = ((e0 * v0 + e1 * v1) + (e2 * v2 + e3 * v3)) / z;
    }
}

// Pooled key RMSNorm over 128 values per pool.
struct PoolNormArgs { const f32* x; const f32* w; f32* y; i32 n; };
KERNEL WG(256) void d_pool_norm(PoolNormArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5, p = gid() * 8 + wave;
    if (p >= a.n) return;
    const f32* x = a.x + (i64)p * INDEXER_KEY;
    f32* y = a.y + (i64)p * INDEXER_KEY;
    const f32 v0 = x[lane], v1 = x[lane + 32], v2 = x[lane + 64], v3 = x[lane + 96];
    f32 ss = lane_sum<32>((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3));
    const f32 r = rsqrt(ss * (1.0f / INDEXER_KEY) + NORM_EPS);
    y[lane] = v0 * r * a.w[lane]; y[lane + 32] = v1 * r * a.w[lane + 32];
    y[lane + 64] = v2 * r * a.w[lane + 64]; y[lane + 96] = v3 * r * a.w[lane + 96];
}

struct IdxWArgs { const f32* w; const f32* x; f32* out; f32 scale; };
KERNEL WG(256) void d_indexer_weights(IdxWArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5;
    for (int r = wave; r < INDEXER_HEADS; r += 8) {
        const f32* wr = a.w + (i64)r * H;
        f32 acc = 0;
        for (int i = lane; i < H; i += 32) acc += wr[i] * a.x[i];
        acc = lane_sum<32>(acc);
        if (lane == 0) a.out[r] = acc * a.scale;
    }
}

struct IdxScoreArgs { const f32* q; const f32* keys; const f32* w; const f32* mask; f32* out; i32 n, pos0, T, stride; };
KERNEL WG(256) void d_indexer_score(IdxScoreArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5, p = gid() * 8 + wave, t = gidy();
    if (p >= a.n || t >= a.T) return;
    if (p >= (a.pos0 + t) / KPOOL) return;
    const f32* q = a.q + (i64)t * INDEXER_HEADS * INDEXER_KEY;
    const f32* w = a.w + (i64)t * INDEXER_HEADS;
    f32* out = a.out + (i64)t * a.stride;
    const f32* k = pool_key(a.keys, p);
    f32 acc = 0;
#pragma unroll
    for (int h = 0; h < INDEXER_HEADS; ++h) {
        const f32* qh = q + h * INDEXER_KEY;
        f32 d = 0;
        for (int i = lane; i < INDEXER_KEY; i += 32) d += qh[i] * k[i];
        d = lane_sum<32>(d);
        if (d < 0.0f) d = 0.0f;
        acc += d * w[h];
    }
    f32 s = acc;
    if (a.mask) s += a.mask[p];
    if (lane == 0) out[p] = s;
}

DEV u32 warp_before(u32& sum) {
    const int lane = tid() & 31;
    u32 pre = 0, o;
    o = xmask<1>(sum); if (lane & 1) pre += o; sum += o;
    o = xmask<2>(sum); if (lane & 2) pre += o; sum += o;
    o = xmask<4>(sum); if (lane & 4) pre += o; sum += o;
    o = xmask<8>(sum); if (lane & 8) pre += o; sum += o;
    o = swap16(sum); if (lane & 16) pre += o; sum += o;
    return pre;
}
DEV u32 score_key(f32 f) {
    if (!(f > -__builtin_inff())) return 0;
    const u32 u = as_u32(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Select the top 511 pools by score (ties to the lower pool index), expand to cells, append the deduplicated tail pool.
// Scores <= -inf are masked: they become sentinel cells 0xffffffff, and unused pool slots are sentinels too.
struct TopkArgs { const f32* scores; const u32* pools; const u32* tail; u32* out; i32 n, pos0, T, stride; };
struct PickLds { u32 hb[2048], sel[2], c[32][2], selp[512]; };
template <int TEAM, class Tail> DEV void pick_pools(PickLds& s_, const f32* scores, const u32* pools, Tail tail, int n, u32* out) {
    u32 (&hb)[2048] = s_.hb; u32 (&sel)[2] = s_.sel; u32 (&c)[32][2] = s_.c; u32 (&selp)[512] = s_.selp;
    const int l = tid();
    constexpr int N = 511;
    if (n <= N) {
        for (int i = l; i < N; i += TEAM) {
            if (i < n) { const u32 k = score_key(scores[i]); selp[i] = k ? (u32)i : 0xFFFFFFFFu; }
            else selp[i] = 0xFFFFFFFFu;
        }
    } else {
        const int run = ((n + TEAM - 1) / TEAM + 15) & ~15;
        const int i0 = l * run, i1 = i0 + run < n ? i0 + run : n;
        u32 pre = 0, rem = N;
#pragma unroll 1
        for (int level = 0; level < 3; ++level) {
#pragma unroll
            for (int i = l; i < 2048; i += TEAM) hb[i] = 0;
            barrier();
            const int sh = level == 0 ? 21 : level == 1 ? 10 : 0;
            const u32 mask = level == 0 ? 0u : ~0u << (level == 1 ? 21 : 10);
            const u32 dm = level == 2 ? 1023 : 2047;
#pragma unroll 1
            for (int i = i0; i < i1; i += 16) {
                u32 k[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) k[j] = score_key(scores[i + j < n ? i + j : n - 1]);
#pragma unroll
                for (int j = 0; j < 16; ++j) if (i + j < n && (k[j] & mask) == pre) __atomic_fetch_add(&hb[(k[j] >> sh) & dm], 1u, __ATOMIC_RELAXED);
            }
            barrier();
            if (l < 32) {
                u32 s = 0;
#pragma unroll
                for (int i = 0; i < 64; ++i) s += hb[2047 - l * 64 - i];
                u32 all = s;
                const u32 p = warp_before(all);
                if (p < rem && p + s >= rem) { sel[0] = l; sel[1] = rem - p; }
            }
            barrier();
            const u32 first = 2047 - sel[0] * 64, r = sel[1];
            barrier();
            if (l < 32) {
                const u32 b0 = hb[first - 2 * l], b1 = hb[first - 2 * l - 1];
                u32 all = b0 + b1;
                const u32 p = warp_before(all);
                if (p < r && p + b0 >= r) { sel[0] = first - 2 * l; sel[1] = r - p; }
                else if (p + b0 < r && p + b0 + b1 >= r) { sel[0] = first - 2 * l - 1; sel[1] = r - p - b0; }
            }
            barrier();
            pre |= sel[0] << sh; rem = sel[1];
            barrier();
        }
        u32 gt = 0, eq = 0;
#pragma unroll 1
        for (int i = i0; i < i1; ++i) {
            const u32 k = score_key(scores[i]);
            gt += k > pre; eq += k == pre;
        }
        u32 gw = gt, ew = eq;
        const u32 gp = warp_before(gw), ep = warp_before(ew);
        if ((l & 31) == 0) { c[l >> 5][0] = gw; c[l >> 5][1] = ew; }
        barrier();
        u32 g = gp, e = ep;
#pragma unroll
        for (int w = 0; w < TEAM / 32; ++w) if (w < (l >> 5)) { g += c[w][0]; e += c[w][1]; }
        if (gt | eq)
#pragma unroll 1
            for (int i = i0; i < i1; ++i) {
                const u32 k = score_key(scores[i]);
                if (k > pre) { selp[g + (e < rem ? e : rem)] = (u32)i; ++g; }
                else if (k == pre) {
                    if (e < rem) selp[g + e] = pre == 0 ? 0xFFFFFFFFu : (u32)i;
                    ++e;
                }
            }
    }
    barrier();
    for (int s = l; s < N; s += TEAM) {
        const u32 p = selp[s];
        u32* o = out + (i64)s * 4;
        if (p == 0xFFFFFFFFu) { o[0] = o[1] = o[2] = o[3] = 0xFFFFFFFFu; }
        else { const u32* pc = pools + (i64)p * 4; o[0] = pc[0]; o[1] = pc[1]; o[2] = pc[2]; o[3] = pc[3]; }
    }
    if (l == 0) {
        u32 uniq[4];
        int cnt = 0;
        for (int j = 0; j < 4; ++j) {
            const u32 v = tail(j);
            bool dup = false;
            for (int q = 0; q < cnt; ++q) if (uniq[q] == v) dup = true;
            if (!dup) uniq[cnt++] = v;
        }
        for (int j = 0; j < 4; ++j) out[N * 4 + j] = j < cnt ? uniq[j] : 0xFFFFFFFFu;
    }
}
KERNEL WG(256) void d_indexer_topk(TopkArgs a) {
    LDS PickLds s;
    const int t = gidy(), vis = (a.pos0 + t) / KPOOL;
    if (t < a.T) pick_pools<256>(s, a.scores + (i64)t * a.stride, a.pools, [&](int i) { return a.tail[(i64)t * 4 + i]; }, a.n < vis ? a.n : vis, a.out + (i64)t * TOP_K_CELLS);
}

// ================================================================ token embedding and small engine helpers
struct Put3Args { i32* y; i32 v[3]; };
KERNEL WG(1) void d_put3(Put3Args a) { a.y[0] = a.v[0]; a.y[1] = a.v[1]; a.y[2] = a.v[2]; }
// Q8_0 token table row [H] into all four residual streams.
struct EmbedArgs { const u8* table; f32* y; u32 row; };
KERNEL WG(128) void d_embed(EmbedArgs a) {
    const int b = tid();
    if (b >= H / 32) return;
    const u8* blk = a.table + (i64)a.row * ((H / 32) * 34) + b * 34;
    const f32 sc = (f32)*(const f16*)blk;
    const u16* qp = (const u16*)(blk + 2);
    const int base = b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u16 w = qp[i];
        const f32 v0 = (f32)(i32)(i8)(w & 255) * sc;
        const f32 v1 = (f32)(i32)(i8)(w >> 8) * sc;
        const int j = base + i * 2;
        a.y[j] = v0; a.y[H + j] = v0; a.y[2 * H + j] = v0; a.y[3 * H + j] = v0;
        a.y[j + 1] = v1; a.y[H + j + 1] = v1; a.y[2 * H + j + 1] = v1; a.y[3 * H + j + 1] = v1;
    }
}

// Batched token embedding: one workgroup per token row, the per-element math of d_embed.
struct PEmbedArgs { const u8* table; const u32* ids; f32* y; i32 t; };
KERNEL WG(128) void p_embed(PEmbedArgs a) {
    const int b = tid(), row = gid();
    if (b >= H / 32 || row >= a.t) return;
    const u8* blk = a.table + (i64)a.ids[row] * ((H / 32) * 34) + b * 34;
    const f32 sc = (f32)*(const f16*)blk;
    const u16* qp = (const u16*)(blk + 2);
    const int base = b * 32;
    f32* y = a.y + (i64)row * WIDE;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u16 w = qp[i];
        const f32 v0 = (f32)(i32)(i8)(w & 255) * sc;
        const f32 v1 = (f32)(i32)(i8)(w >> 8) * sc;
        const int j = base + i * 2;
        y[j] = v0; y[H + j] = v0; y[2 * H + j] = v0; y[3 * H + j] = v0;
        y[j + 1] = v1; y[H + j + 1] = v1; y[2 * H + j + 1] = v1; y[3 * H + j + 1] = v1;
    }
}

struct F32RowsArgs { const f32* w; const f32* x; f32* y; i32 k, rows; };
KERNEL WG(256) void d_f32_rows(F32RowsArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const f32* wr = a.w + (i64)row * a.k;
    f32 acc = 0;
#pragma unroll 8
    for (int i = lane; i < a.k; i += 32) acc = __builtin_fmaf(wr[i], a.x[i], acc);
    acc = lane_sum<32>(acc);
    if (lane == 0) a.y[row] = acc;
}

struct AddArgs { f32* a; const f32* b; i32 n; };
KERNEL WG(256) void d_add(AddArgs a) {
    const int i = gid() * 256 + tid();
    if (i < a.n) a.a[i] += a.b[i];
}

// ================================================================ prompt chunks (2 to 128 tokens)
// Each token keeps the accumulation order of its decode kernel, so prompt and decode logits agree bit for bit.
// Eight tokens share a weight read; four rows share each activation load and keep the exact block order.
constexpr int PT = 32, QPT = 8, Q8R = 4;
struct P8Args { const u8* w; const u8* s; const f32* x; f32* y; const f32* bias; i32 k, rows, T; f32 scale; };
KERNEL WG(256) void p_q8(P8Args a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int t0 = gidy() * QPT;
    if (t0 >= a.T) return;
    const int ntok = a.T - t0 < QPT ? a.T - t0 : QPT;
    const int r0 = gid() * (8 * Q8R) + wave * Q8R;
    if (r0 >= a.rows) return;
    const int nb = a.k / 32, sub = lane & 7, first = lane >> 3;
    bool valid[Q8R];
    const u8* wrow[Q8R];
    const f16* srow[Q8R];
#pragma unroll
    for (int rr = 0; rr < Q8R; ++rr) {
        const int row = r0 + rr < a.rows ? r0 + rr : 0;
        valid[rr] = r0 + rr < a.rows;
        wrow[rr] = a.w + (i64)row * a.k;
        srow[rr] = (const f16*)(a.s + (i64)row * (a.k / 16));
    }
    f32 acc[Q8R][QPT] = {};
    for (int b = first; b < nb; b += 4) {
        const int at = b * 32 + sub * 4;
        f32x4 q[Q8R]; f32 sc[Q8R];
#pragma unroll
        for (int rr = 0; rr < Q8R; ++rr) {
            q[rr] = q8_weights(*(const u32*)(wrow[rr] + at));
            sc[rr] = (f32)srow[rr][b];
        }
        f32x4 xv[QPT];
#pragma unroll
        for (int r = 0; r < QPT; ++r) {
            const int ti = t0 + r < a.T ? t0 + r : a.T - 1;
            xv[r] = *(const f32x4*)(a.x + (i64)ti * a.k + at);
        }
        f32 d[Q8R][QPT];
#pragma unroll
        for (int rr = 0; rr < Q8R; ++rr)
#pragma unroll
            for (int r = 0; r < QPT; ++r) d[rr][r] = q[rr].x * xv[r].x;
#pragma unroll
        for (int rr = 0; rr < Q8R; ++rr)
#pragma unroll
            for (int r = 0; r < QPT; ++r) d[rr][r] = __builtin_fmaf(q[rr].y, xv[r].y, d[rr][r]);
#pragma unroll
        for (int rr = 0; rr < Q8R; ++rr)
#pragma unroll
            for (int r = 0; r < QPT; ++r) d[rr][r] = __builtin_fmaf(q[rr].z, xv[r].z, d[rr][r]);
#pragma unroll
        for (int rr = 0; rr < Q8R; ++rr)
#pragma unroll
            for (int r = 0; r < QPT; ++r) d[rr][r] = __builtin_fmaf(q[rr].w, xv[r].w, d[rr][r]);
#pragma unroll
        for (int rr = 0; rr < Q8R; ++rr)
#pragma unroll
            for (int r = 0; r < QPT; ++r) acc[rr][r] = __builtin_fmaf(d[rr][r], sc[rr], acc[rr][r]);
    }
#pragma unroll
    for (int rr = 0; rr < Q8R; ++rr) {
#pragma unroll
        for (int r = 0; r < QPT; ++r) {
            const f32 v = lane_sum<32>(acc[rr][r]);
            if (lane == 0 && valid[rr] && r < ntok) {
                f32 y = v * a.scale;
                if (a.bias) y += a.bias[r0 + rr];
                a.y[(i64)(t0 + r) * a.rows + r0 + rr] = y;
            }
        }
    }
}

// Prompt Q8 projections on the matrix units. Weights and activations are
// converted to f16 for the unit; results accumulate in f32 and are written f32.
// A group does 128 tokens and 256 rows, 32 columns a step. The next step's numbers are on their way while this one multiplies.
template <int T, int N> struct WideTile { f16x8 x[4][T + 2]; f16x8 w[4][N]; };
struct Q8Piece { u32x4 a, b; f16 sc; };
DEV Q8Piece q8_piece(const u8* w, const u8* s, int k, int row, int k0) {
    const i64 at = (i64)row * k + k0;
    return {((const u32x4*)(w + at))[0], ((const u32x4*)(w + at))[1], ((const f16*)s)[at >> 5]};
}
DEV void q8_opened(const Q8Piece& c, f16x8 (&e)[4]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const u32 b = (i < 4 ? c.a[i] : c.b[i - 4]) ^ 0x80808080u;
        const f16x2 p = i8_pair(b, 0x04010400u) * c.sc, q = i8_pair(b, 0x04030402u) * c.sc;
        f16x8& d = e[i >> 1];
        const int o = (i & 1) * 4;
        d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
    }
}
DEV f16x8 to_f16x8(const f32* x) { const f32x8 v = *(const f32x8*)x; return {(f16)v[0], (f16)v[1], (f16)v[2], (f16)v[3], (f16)v[4], (f16)v[5], (f16)v[6], (f16)v[7]}; }
/// One wave's share of a step: 64 tokens from `tw`, 64 rows from `rw`.
template <class Tile> DEV void wide_sums(const Tile& m, Acc<4, 4>& acc, int tw, int rw, int l, int n, int lead) {
#pragma unroll
    for (int st = 0; st < 2; ++st) {
        Operand fb[4];
#if RDNA4
        const int half = (l >> 4) & 1;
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
        for (int j = 0; j < 4; ++j) {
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
}
KERNEL WG(256) void p_q8_wmma(P8Args a) {
    LDS WideTile<128, 256> m;
    const int l = tid(), wave = l >> 5, n = l & 15, lead = mm_lead(l, n), K = a.k;
    const int t0 = gid() * 128, r0 = gidy() * 256, cnt = a.T - t0, tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    if (cnt <= 0 || r0 >= a.rows) return;
    Acc<4, 4> acc;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    const int row = r0 + l < a.rows ? r0 + l : a.rows - 1;
    f16x8 v[2]; Q8Piece c;
    auto fetch = [&](int k0) __attribute__((always_inline)) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = l + i * 256, t = q >> 2, off = (q & 3) * 8;
            v[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) v[i] = to_f16x8(a.x + (i64)(t0 + t) * K + k0 + off);
        }
        c = q8_piece(a.w, a.s, K, row, k0);
    };
    fetch(0);
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int q = l + i * 256; m.x[q & 3][q >> 2] = v[i]; }
        f16x8 e[4];
        q8_opened(c, e);
#pragma unroll
        for (int j = 0; j < 4; ++j) m.w[j][l] = e[j];
        barrier();
        if (k0 + 32 < K) fetch(k0 + 32);
        if (tw < cnt) wide_sums(m, acc, tw, rw, l, n, lead);
        barrier();
    }
    const int ln = l & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int tg = t0 + mm_token(tw + j * 16, ln, q), rg = r0 + rw + i * 16 + n;
                if (tg < a.T && rg < a.rows) {
                    f32 y = acc.c[j][i][q] * a.scale;
                    if (a.bias) y += a.bias[rg];
                    a.y[(i64)tg * a.rows + rg] = y;
                }
            }
}
struct P8GluArgs { const u8* gw; const u8* gs; const u8* uw; const u8* us; const f32* x; f32* mid; i32 k, rows, T; };
KERNEL WG(256) void p_q8_glu(P8GluArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const int nb = a.k / 32, sub = lane & 7, first = lane >> 3;
    const u8* gwr = a.gw + (i64)row * a.k;
    const u8* uwr = a.uw + (i64)row * a.k;
    const f16* gsr = (const f16*)(a.gs + (i64)row * (a.k / 16));
    const f16* usr = (const f16*)(a.us + (i64)row * (a.k / 16));
    const int full = a.T / PT;
    for (int ch = 0; ch < full; ++ch) {
        const int t0 = ch * PT;
        f32 g[PT] = {}, u[PT] = {};
        for (int b = first; b < nb; b += 4) {
            const int at = b * 32 + sub * 4;
            const f32x4 gw = q8_weights(*(const u32*)(gwr + at)), uw = q8_weights(*(const u32*)(uwr + at));
            const f32 gsv = (f32)gsr[b], usv = (f32)usr[b];
#pragma unroll
            for (int r = 0; r < PT; ++r) {
                const f32x4 xv = *(const f32x4*)(a.x + (i64)(t0 + r) * a.k + at);
                g[r] = __builtin_fmaf(dot4_q8w(gw, xv), gsv, g[r]);
                u[r] = __builtin_fmaf(dot4_q8w(uw, xv), usv, u[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < PT; ++r) {
            const f32 gg = lane_sum<32>(g[r]), uu = lane_sum<32>(u[r]);
            if (lane == 0) a.mid[(i64)(t0 + r) * a.rows + row] = silu(gg) * uu;
        }
    }
    const int t0 = full * PT, n = a.T - t0;
    if (n > 0) {
        f32 g[PT] = {}, u[PT] = {};
        for (int b = first; b < nb; b += 4) {
            const int at = b * 32 + sub * 4;
            const f32x4 gw = q8_weights(*(const u32*)(gwr + at)), uw = q8_weights(*(const u32*)(uwr + at));
            const f32 gsv = (f32)gsr[b], usv = (f32)usr[b];
#pragma unroll
            for (int r = 0; r < PT; ++r) if (r < n) {
                const f32x4 xv = *(const f32x4*)(a.x + (i64)(t0 + r) * a.k + at);
                g[r] = __builtin_fmaf(dot4_q8w(gw, xv), gsv, g[r]);
                u[r] = __builtin_fmaf(dot4_q8w(uw, xv), usv, u[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < PT; ++r) if (r < n) {
            const f32 gg = lane_sum<32>(g[r]), uu = lane_sum<32>(u[r]);
            if (lane == 0) a.mid[(i64)(t0 + r) * a.rows + row] = silu(gg) * uu;
        }
    }
}

// The up half of a GLU projection on the matrix units; gate is already in mid from p_q8_wmma.
KERNEL WG(128) void p_q8_glu_up_wmma(P8GluArgs a) {
    constexpr int TW = 2, NW = 2, P = 4, Q = 4, KS = 32;
    constexpr int TT = TW * P * 16, NN = NW * Q * 16, NT = TW * NW * 32;
    const int tile_t = gid() * TT, tile_r = gidy() * NN;
    if (tile_t >= a.T || tile_r >= a.rows) return;
    LDS Tile<TT, NN, KS> m;
    Acc<P, Q> c;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const int cnt = a.T - tile_t;
    gemm_begin(c, t0, n0);
#pragma unroll 1
    for (int k0 = 0; k0 < a.k; k0 += KS) {
#pragma unroll
        for (int q = l; q < TT * (KS / 8); q += NT) {
            const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) {
                const f32* xp = a.x + (i64)(tile_t + t) * a.k + k0 + off;
                v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
            }
            m.x[off / 8][t] = v;
        }
#pragma unroll
        for (int q = l; q < NN * (KS / 16); q += NT) {
            const int r = q / (KS / 16), off = (q % (KS / 16)) * 16, row = tile_r + r;
            f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
            if (row < a.rows) {
                const i64 at = (i64)row * a.k + k0 + off;
                const u32x4 v = *(const u32x4*)(a.uw + at);
                const f16 sc = ((const f16*)a.us)[at >> 5];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 b = v[i] ^ 0x80808080u;
                    const f16x2 p = i8_pair(b, 0x04010400u) * sc, qq = i8_pair(b, 0x04030402u) * sc;
                    f16x8& d = i < 2 ? lo : hi;
                    const int o = (i & 1) * 4;
                    d[o] = p.x; d[o + 1] = p.y; d[o + 2] = qq.x; d[o + 3] = qq.y;
                }
            }
            m.w[off / 8][r] = lo;
            m.w[off / 8 + 1][r] = hi;
        }
        barrier();
        if (t0 < cnt) {
            tile_sums(m, c);
        }
        barrier();
    }
    gemm_out(c, [&](int t, int r, f32 v) {
        const int tg = tile_t + t, rg = tile_r + r;
        if (tg < a.T && rg < a.rows) {
            const i64 at = (i64)tg * a.rows + rg;
            a.mid[at] = silu(a.mid[at]) * v;
        }
    });
}

// Gate and up of a GLU projection in one 128 x 256 tile: in each 64-row block the first 32 rows come from the gate matrix and the
// next 32 from the up matrix for the same output rows (the pair layout of pair_out_clamp, without its clamp: shared and dense
// FFNs are unclamped). Each row keeps the K order of p_q8_wmma / p_q8_glu_up_wmma, so the bits match the two-pass result.
KERNEL WG(256) void p_q8_glu_wmma(P8GluArgs a) {
    constexpr int TW = 2, NW = 4, P = 4, Q = 4, KS = 32;
    constexpr int TT = TW * P * 16, NN = NW * Q * 16, NT = TW * NW * 32;
    const int tile_t = gid() * TT, tile_r = gidy() * 128;
    if (tile_t >= a.T || tile_r >= a.rows) return;
    LDS Tile<TT, NN, KS> m;
    Acc<P, Q> c;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const int cnt = a.T - tile_t;
    gemm_begin(c, t0, n0);
#pragma unroll 1
    for (int k0 = 0; k0 < a.k; k0 += KS) {
#pragma unroll
        for (int q = l; q < TT * (KS / 8); q += NT) {
            const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) {
                const f32* xp = a.x + (i64)(tile_t + t) * a.k + k0 + off;
                v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
            }
            m.x[off / 8][t] = v;
        }
#pragma unroll
        for (int q = l; q < NN * (KS / 16); q += NT) {
            const int r = q / (KS / 16), off = (q % (KS / 16)) * 16;
            const int g = r >> 6, sub = r & 63;
            const bool up = sub >= 32;
            const int row = tile_r + g * 32 + (sub & 31);
            f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
            if (row < a.rows) {
                const u8* w = up ? a.uw : a.gw;
                const u8* s = up ? a.us : a.gs;
                const i64 at = (i64)row * a.k + k0 + off;
                const u32x4 v = *(const u32x4*)(w + at);
                const f16 sc = ((const f16*)s)[at >> 5];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 b = v[i] ^ 0x80808080u;
                    const f16x2 p = i8_pair(b, 0x04010400u) * sc, qq = i8_pair(b, 0x04030402u) * sc;
                    f16x8& d = i < 2 ? lo : hi;
                    const int o = (i & 1) * 4;
                    d[o] = p.x; d[o + 1] = p.y; d[o + 2] = qq.x; d[o + 3] = qq.y;
                }
            }
            m.w[off / 8][r] = lo;
            m.w[off / 8 + 1][r] = hi;
        }
        barrier();
        if (t0 < cnt) {
            tile_sums(m, c);
        }
        barrier();
    }
    {
        const int lane = l & 31;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const f32 g = c.c[j][i][q], u = c.c[j][i + 2][q];
                    const int tt = mm_token((wave % TW) * 64 + j * 16, lane, q);
                    const int rr = (wave / TW) * 32 + i * 16 + (lane & 15);
                    if (tile_t + tt < a.T && tile_r + rr < a.rows) a.mid[(i64)(tile_t + tt) * a.rows + tile_r + rr] = silu(g) * u;
                }
    }
}

// ================================================================ format-agnostic dense projections
// One output row per warp; a token chunk of up to 16 shares each weight block, and each token keeps the same block order for every
// chunk size, so decode and prompt logits stay bit-identical. Matrix formats are the shared any.h/any.rs formats plus BF16/F16.
struct PAnyArgs { const u8* w; const f32* x; f32* y; const f32* bias; u32 fmt; i32 k, rows, T, stride; f32 scale; };
template <int F>
DEV void any_row_acc(const u8* w, int rows, int k, int row, const f32* x, int t0, int cnt, f32 (&acc)[16], int lane) {
    constexpr bool wide = F == A_F16 || F == A_BF16;
    const int sub = lane & 7, first = lane >> 3, nb = k / 32;
    const i64 n = (i64)rows * k;
    const u8* sc = w + n / 2;
    const u8* sup = sc + n / 16;
    const u8* ext = sup + any_third(F, n);
    const int extra = any_extra(F);
    for (int b = first; b < nb; b += 4) {
        const int col = b * 32 + sub * 4;
        f32 q0, q1, q2, q3, al = 1.0f, be = 0.0f;
        if constexpr (wide) {
            const u8* rp = w + ((i64)row * k + col) * 2;
            if constexpr (F == A_F16) {
                const f16* p = (const f16*)rp;
                q0 = (f32)p[0]; q1 = (f32)p[1]; q2 = (f32)p[2]; q3 = (f32)p[3];
            } else {
                const u16* p = (const u16*)rp;
                q0 = as_f32((u32)p[0] << 16); q1 = as_f32((u32)p[1] << 16);
                q2 = as_f32((u32)p[2] << 16); q3 = as_f32((u32)p[3] << 16);
            }
        } else {
            const i64 at = (i64)row * (k / 32) + b;
            const u32x4 v = ((const u32x4*)w)[at];
            const u32x4 up = any_ext<F>(ext + at * extra);
            const u32 q = any_q<F>(v, up, sub);
            q0 = any_num<F>(q, 0); q1 = any_num<F>(q, 1); q2 = any_num<F>(q, 2); q3 = any_num<F>(q, 3);
            f16x2 d = {0, 0};
            if constexpr (!(F == A_Q80 || F == A_Q40 || F == A_Q50)) {
                const int kb8 = k / 256;
                if (kb8 > 0) d = ((const f16x2*)sup)[(i64)row * kb8 + (b >> 3)];
            }
            const KScale ks = any_ks<F>(any_sc<F>(sc, sup, at), d);
            al = sub < 4 ? ks.a0 : ks.a1;
            be = F == A_Q80 ? 0.0f : (sub < 4 ? ks.c0 : ks.c1);
        }
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r < cnt) {
            const f32x4 xv = *(const f32x4*)(x + (i64)(t0 + r) * k + col);
            const f32 dot = q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
            if constexpr (wide) acc[r] += dot;
            else acc[r] += dot * al - ((xv.x + xv.y) + (xv.z + xv.w)) * be;
        }
    }
}
KERNEL WG(256) void p_any(PAnyArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const int full = a.T / 16;
    for (int ch = 0; ch <= full; ++ch) {
        const int t0 = ch * 16, cnt = ch < full ? 16 : a.T - t0;
        if (cnt <= 0) break;
        f32 acc[16] = {};
        any_pick<true>(a.fmt, [&](auto F_) { any_row_acc<decltype(F_)::f>(a.w, a.rows, a.k, row, a.x, t0, cnt, acc, lane); });
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r < cnt) {
            const f32 v = lane_sum<32>(acc[r]);
            if (lane == 0) {
                f32 y = v * a.scale;
                if (a.bias) y += a.bias[row];
                a.y[(i64)(t0 + r) * a.stride + row] = y;
            }
        }
    }
}
struct PAnyGluArgs { const u8* gw; const u8* uw; const f32* x; f32* mid; u32 gfmt, ufmt; i32 k, rows, T; };
KERNEL WG(256) void p_any_glu(PAnyGluArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const int full = a.T / 16;
    for (int ch = 0; ch <= full; ++ch) {
        const int t0 = ch * 16, cnt = ch < full ? 16 : a.T - t0;
        if (cnt <= 0) break;
        f32 g[16] = {}, u[16] = {};
        any_pick<true>(a.gfmt, [&](auto F_) { any_row_acc<decltype(F_)::f>(a.gw, a.rows, a.k, row, a.x, t0, cnt, g, lane); });
        any_pick<true>(a.ufmt, [&](auto F_) { any_row_acc<decltype(F_)::f>(a.uw, a.rows, a.k, row, a.x, t0, cnt, u, lane); });
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r < cnt) {
            const f32 gg = lane_sum<32>(g[r]), uu = lane_sum<32>(u[r]);
            if (lane == 0) a.mid[(i64)(t0 + r) * a.rows + row] = silu(gg) * uu;
        }
    }
}
struct HeadAnyArgs { const u8* w; const f32* x; f32* y; u32 fmt; i32 k, rows; f32 scale; };
KERNEL WG(256) void d_head_any(HeadAnyArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= a.rows) return;
    f32 acc[16] = {};
    any_pick<true>(a.fmt, [&](auto F_) { any_row_acc<decltype(F_)::f>(a.w, a.rows, a.k, row, a.x, 0, 1, acc, lane); });
    const f32 v = lane_sum<32>(acc[0]);
    if (lane == 0) a.y[row] = v * a.scale;
}
struct PHeadAnyArgs { const u8* w; const f32* x; f32* y; u32 fmt; i32 k, rows, T; f32 scale; i32 stride; };
KERNEL WG(256) void p_head_any(PHeadAnyArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave;
    if (row >= a.rows) return;
    const int full = a.T / 16;
    for (int ch = 0; ch <= full; ++ch) {
        const int t0 = ch * 16, cnt = ch < full ? 16 : a.T - t0;
        if (cnt <= 0) break;
        f32 acc[16] = {};
        any_pick<true>(a.fmt, [&](auto F_) { any_row_acc<decltype(F_)::f>(a.w, a.rows, a.k, row, a.x, t0, cnt, acc, lane); });
#pragma unroll
        for (int r = 0; r < 16; ++r) if (r < cnt) {
            const f32 v = lane_sum<32>(acc[r]);
            if (lane == 0) a.y[(i64)(t0 + r) * a.stride + row] = v * a.scale;
        }
    }
}
struct EmbedAnyArgs { const u8* table; f32* y; u32 row, fmt; };
KERNEL WG(128) void d_embed_any(EmbedAnyArgs a) {
    const int b = tid();
    if (b >= H / 32) return;
    const int col = b * 32;
    f32 vals[32];
    any_pick<true>(a.fmt, [&](auto F_) {
        constexpr int F = decltype(F_)::f;
        constexpr bool wide = F == A_F16 || F == A_BF16;
        if constexpr (wide) {
            const u8* rp = a.table + ((i64)a.row * H + col) * 2;
            if constexpr (F == A_F16) { const f16* p = (const f16*)rp; for (int i = 0; i < 32; ++i) vals[i] = (f32)p[i]; }
            else { const u16* p = (const u16*)rp; for (int i = 0; i < 32; ++i) vals[i] = as_f32((u32)p[i] << 16); }
        } else {
            const i64 n = (i64)VOCAB * H;
            const u8* sc = a.table + n / 2;
            const u8* sup = sc + n / 16;
            const u8* ext = sup + any_third(F, n);
            const i64 at = (i64)a.row * (H / 32) + b;
            const u32x4 v = ((const u32x4*)a.table)[at];
            const u32x4 up = any_ext<F>(ext + at * any_extra(F));
            f16x2 d = {0, 0};
            if constexpr (!(F == A_Q80 || F == A_Q40 || F == A_Q50)) d = ((const f16x2*)sup)[(i64)a.row * (H / 256) + (b >> 3)];
            const KScale ks = any_ks<F>(any_sc<F>(sc, sup, at), d);
            for (int i = 0; i < 8; ++i) {
                const u32 q = any_q<F>(v, up, i);
                const f32 al = i < 4 ? ks.a0 : ks.a1;
                const f32 be = F == A_Q80 ? 0.0f : (i < 4 ? ks.c0 : ks.c1);
                for (int j = 0; j < 4; ++j) vals[i * 4 + j] = any_num<F>(q, j) * al - be;
            }
        }
    });
    for (int i = 0; i < 32; ++i) {
        const f32 v = vals[i];
        const int j = col + i;
        a.y[j] = v; a.y[H + j] = v; a.y[2 * H + j] = v; a.y[3 * H + j] = v;
    }
}

constexpr int P32R = 4, P32T = 16;
struct PF32Args { const f32* w; const f32* x; f32* y; i32 k, rows, T; };
KERNEL WG(256) void p_f32_rows(PF32Args a) {
    const int l = tid(), wave = l >> 5, lane = l & 31;
    const int t0 = gidy() * P32T;
    if (t0 >= a.T) return;
    const int ntok = a.T - t0 < P32T ? a.T - t0 : P32T;
    const int r0 = gid() * (8 * P32R) + wave * P32R;
    if (r0 >= a.rows) return;
    bool valid[P32R];
    const f32* wr[P32R];
#pragma unroll
    for (int r = 0; r < P32R; ++r) {
        const int row = r0 + r < a.rows ? r0 + r : 0;
        valid[r] = r0 + r < a.rows;
        wr[r] = a.w + (i64)row * a.k;
    }
    f32 acc[P32R][P32T] = {};
    for (int i = lane; i < a.k; i += 32) {
        f32 wv[P32R], xv[P32T];
#pragma unroll
        for (int r = 0; r < P32R; ++r) wv[r] = wr[r][i];
#pragma unroll
        for (int t = 0; t < P32T; ++t) {
            const int ti = t0 + t < a.T ? t0 + t : a.T - 1;
            xv[t] = a.x[(i64)ti * a.k + i];
        }
#pragma unroll
        for (int r = 0; r < P32R; ++r)
#pragma unroll
            for (int t = 0; t < P32T; ++t) acc[r][t] = __builtin_fmaf(wv[r], xv[t], acc[r][t]);
    }
#pragma unroll
    for (int r = 0; r < P32R; ++r)
#pragma unroll
        for (int t = 0; t < P32T; ++t) {
            const f32 v = lane_sum<32>(acc[r][t]);
            if (lane == 0 && valid[r] && t < ntok) a.y[(i64)(t0 + t) * a.rows + r0 + r] = v;
        }
}

KERNEL WG(128) void p_f32_rows_wmma(PF32Args a) {
    constexpr int TW = 2, NW = 2, P = 4, Q = 4, KS = 32;
    constexpr int TT = TW * P * 16, NN = NW * Q * 16, NT = TW * NW * 32;
    const int tile_t = gid() * TT, tile_r = gidy() * NN;
    if (tile_t >= a.T || tile_r >= a.rows) return;
    LDS Tile<TT, NN, KS> m;
    Acc<P, Q> c;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const int cnt = a.T - tile_t;
    gemm_begin(c, t0, n0);
#pragma unroll 1
    for (int k0 = 0; k0 < a.k; k0 += KS) {
#pragma unroll
        for (int q = l; q < TT * (KS / 8); q += NT) {
            const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) {
                const f32* xp = a.x + (i64)(tile_t + t) * a.k + k0 + off;
                v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
            }
            m.x[off / 8][t] = v;
        }
#pragma unroll
        for (int q = l; q < NN * (KS / 8); q += NT) {
            const int r = q / (KS / 8), off = (q % (KS / 8)) * 8, row = tile_r + r;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (row < a.rows) {
                const f32* wp = a.w + (i64)row * a.k + k0 + off;
                v = {(f16)wp[0], (f16)wp[1], (f16)wp[2], (f16)wp[3], (f16)wp[4], (f16)wp[5], (f16)wp[6], (f16)wp[7]};
            }
            m.w[off / 8][r] = v;
        }
        barrier();
        if (t0 < cnt) {
            tile_sums(m, c);
        }
        barrier();
    }
    gemm_out(c, [&](int t, int r, f32 v) {
        const int tg = tile_t + t, rg = tile_r + r;
        if (tg < a.T && rg < a.rows) a.y[(i64)tg * a.rows + rg] = v;
    });
}

struct PIhcPostArgs { f32* st; const f32* cur; const f32* mix; i32 n, t; };
KERNEL WG(256) void p_ihc_post(PIhcPostArgs a) {
    const int l = tid(), t = gid();
    if (t >= a.t) return;
    f32* st = a.st + (i64)t * WIDE;
    const f32* cur = a.cur + (i64)t * a.n;
    const f32* post = a.mix + (i64)t * 8 + 4;
    const f32 p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
    for (int i = l; i < a.n; i += 256) {
        const f32 c = cur[i];
        st[i] += c * p0; st[a.n + i] += c * p1; st[2 * a.n + i] += c * p2; st[3 * a.n + i] += c * p3;
    }
}

struct PSandwichArgs { const f32* x; const f32* w; f32* st; const f32* mix; i32 n, t; };
KERNEL WG(256) void p_sandwich(PSandwichArgs a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    if (t >= a.t) return;
    const f32* x = a.x + (i64)t * a.n;
    f32* st = a.st + (i64)t * WIDE;
    const f32* post = a.mix + (i64)t * 8 + 4;
    const f32 ss = lane_sum<32>(squares(x, l, a.n));
    if ((l & 31) == 0) sums[l >> 5] = ss;
    barrier();
    f32 tot = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sums[i];
    const f32 r = rsqrt(tot / (f32)a.n + NORM_EPS);
    const f32 p0 = post[0], p1 = post[1], p2 = post[2], p3 = post[3];
#pragma unroll 1
    for (int i = l; i < H; i += 1024) {
        f32 v[4], w[4], s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = i + j * 256;
            v[j] = x[e]; w[j] = a.w[e];
#pragma unroll
            for (int c = 0; c < 4; ++c) s[j][c] = st[c * H + e];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int e = i + j * 256;
            const f32 y = v[j] * r * w[j];
            st[e] = s[j][0] + y * p0; st[H + e] = s[j][1] + y * p1; st[2 * H + e] = s[j][2] + y * p2; st[3 * H + e] = s[j][3] + y * p3;
        }
    }
}

struct PRopeArgs { f32* x; const double* turns; const i32* pos; i32 p0, p1, p2, n, stride, off, mrope, T; };
KERNEL WG(32) void p_rope(PRopeArgs a) {
    LDS f32 t0[32], t1[32];
    const int lane = tid(), t = gid();
    if (t >= a.T) return;
    Turn tr;
    if (a.mrope) {
        const int sec = lane;
        const i32 ps = sec % 3 == 1 && sec < 30 ? (a.pos ? a.pos[(i64)t * 3 + 1] : a.p1)
                     : sec % 3 == 2 && sec < 30 ? (a.pos ? a.pos[(i64)t * 3 + 2] : a.p2)
                     : (a.pos ? a.pos[(i64)t * 3] : a.p0);
        tr = turn_at(a.turns, lane, ps);
    } else {
        tr = turn_at(a.turns, lane, a.pos ? a.pos[(i64)t * 3] : a.p0 + t);
    }
    for (int v = 0; v < a.n; ++v) {
        f32* x = a.x + (i64)(t * a.n + v) * a.stride + a.off;
        const f32 a0 = x[lane * 2], a1 = x[lane * 2 + 1];
        // Explicit fused form: the batched kernel gives the same bits as d_rope whatever the loop unrolling.
        const f32 r0 = __builtin_fmaf(a0, tr.c, -(a1 * tr.s));
        const f32 r1 = __builtin_fmaf(a1, tr.c, a0 * tr.s);
        if (a.mrope) {
            t0[lane] = r0; t1[lane] = r1;
            barrier();
            x[lane] = t0[lane]; x[32 + lane] = t1[lane];
            barrier();
        } else {
            x[lane * 2] = r0; x[lane * 2 + 1] = r1;
        }
    }
}

struct PAbsorbArgs { const f32* qraw; f32* qcur; const u8* kw; const u8* ks; i32 heads, T; };
KERNEL WG(256) void p_absorb_q(PAbsorbArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, grp = gid();
    const int t0 = gidy() * 4;
    if (t0 >= a.T) return;
    const int per = KVR / 8, head = grp / per, rg = grp % per;
    if (head >= a.heads) return;
    const int nu = a.T - t0 < 4 ? a.T - t0 : 4;
    const int row = rg * 8 + wave;
    const f32* qp[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) qp[u] = a.qraw + ((i64)(t0 + (u < nu ? u : 0)) * a.heads + head) * KEY_MLA;
    const u8* kw = a.kw + (i64)head * KVR * NOPE;
    const u8* ks = a.ks + (i64)head * (KVR * NOPE / 16);
    const f16* sc = (const f16*)ks;
    const int kb = NOPE / 32;
    f32 acc[4] = {};
#pragma unroll 1
    for (int c = 0; c < kb; ++c) {
        const int q = (row / 256) * 256 * kb + (c / 2) * 512 + (row % 256) * 2 + (c % 2);
        const f32 wv = (f32)(i32)(i8)kw[q * 32 + lane];
        const f32 sv = (f32)sc[q];
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[u] = __builtin_fmaf(wv * qp[u][c * 32 + lane], sv, acc[u]);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) if (u < nu) {
        const int t = t0 + u;
        const f32 v = lane_sum<32>(acc[u]);
        if (lane == 0) a.qcur[((i64)t * a.heads + head) * KEY_LEN + row] = v;
        if (rg == 0 && l < ROT) a.qcur[((i64)t * a.heads + head) * KEY_LEN + KVR + l] = qp[u][NOPE + l];
    }
}

// Prompt Q8 absorb: per head K_b is a 512 x 192 tiled Q8 matrix; 128 tokens x 256 rows per workgroup.
KERNEL WG(256) void p_absorb_q_wmma(PAbsorbArgs a) {
    constexpr int TW = 2, NW = 4, P = 4, Q = 4, KS = 64;
    constexpr int TT = TW * P * 16, NN = NW * Q * 16, NT = TW * NW * 32;
    LDS Tile<TT, NN, KS> m;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int rblocks = KVR / NN;
    const int head = gid() / rblocks, row0 = (gid() % rblocks) * NN;
    if (head >= a.heads) return;
    const int t0 = gidy() * TT, cnt = a.T - t0 < TT ? a.T - t0 : TT;
    if (cnt <= 0) return;
    const int tloc = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const u8* w = a.kw + (i64)head * KVR * NOPE;
    const u8* s = a.ks + (i64)head * (KVR * NOPE / 16);
    Acc<4, 4> c;
    gemm_begin(c, tloc, n0);
#pragma unroll 1
    for (int k0 = 0; k0 < NOPE; k0 += KS) {
#pragma unroll
        for (int q = l; q < TT * (KS / 8); q += NT) {
            const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) {
                const f32* xp = a.qraw + ((i64)(t0 + t) * a.heads + head) * KEY_MLA + k0 + off;
                v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
            }
            m.x[off / 8][t] = v;
        }
#pragma unroll
        for (int q = l; q < NN * (KS / 16); q += NT) {
            const int r = q / (KS / 16), off = (q % (KS / 16)) * 16;
            const i64 at = (i64)row0 * NOPE + (i64)k0 * NN + r * KS + off;
            const u32x4 v = *(const u32x4*)(w + at);
            const f16 sc = ((const f16*)s)[at >> 5];
            f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 b = v[i] ^ 0x80808080u;
                const f16x2 p = i8_pair(b, 0x04010400u) * sc, qq = i8_pair(b, 0x04030402u) * sc;
                f16x8& d = i < 2 ? lo : hi;
                const int o = (i & 1) * 4;
                d[o] = p.x; d[o + 1] = p.y; d[o + 2] = qq.x; d[o + 3] = qq.y;
            }
            m.w[off / 8][r] = lo;
            m.w[off / 8 + 1][r] = hi;
        }
        barrier();
        if (tloc < cnt) {
            tile_sums(m, c);
        }
        barrier();
    }
    gemm_out(c, [&](int t, int r, f32 v) {
        if (t < cnt) a.qcur[((i64)(t0 + t) * a.heads + head) * KEY_LEN + row0 + r] = v;
    });
    for (int i = l; i < cnt * ROT; i += NT) {
        const int t = i / ROT, k = i % ROT;
        a.qcur[((i64)(t0 + t) * a.heads + head) * KEY_LEN + KVR + k] = a.qraw[((i64)(t0 + t) * a.heads + head) * KEY_MLA + NOPE + k];
    }
}

struct PKvStoreArgs { const u8* src; u8* dst; i32 pos0, n, slots; };
KERNEL WG(256) void p_kv_store(PKvStoreArgs a) {
    const i64 total = (i64)a.n * KEY_LEN, i = (i64)gid() * 256 + tid();
    if (i >= total) return;
    const int t = (int)(i / KEY_LEN), c = (int)(i % KEY_LEN);
    ((u16*)kv_row(a.dst, a.slots ? ((a.pos0 + t) & (a.slots - 1)) : (a.pos0 + t)))[c] = ((const u16*)a.src)[i];
}

struct PAttnSwaArgs { const f32* q; const u8* ring; const u8* fresh; const f32* sinks; const u8* vw; const u8* vs; f32* out; f32* work; const i32* starts; i32 pos0, T; };
template <bool LAT> DEV void attn_swa_t(PAttnSwaArgs a) {
    LDS f32 ql[4][KEY_LEN];
    LDS f32 logits[4][SWA_WINDOW];
    LDS f32 lat[4][KVR];
    LDS f32 invz[4];
    LDS f32 red[8];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid() * 4, t = gidy();
    if (head + 3 >= HEADS_SWA || t >= a.T) return;
    const i32 pos = a.pos0 + t;
    const i32 start = a.starts[t];
    const int n = pos - start + 1;
    if (n > SWA_WINDOW) return;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const f32* qh = a.q + ((i64)t * HEADS_SWA + head + h) * KEY_LEN;
        for (int i = l; i < KEY_LEN; i += 256) ql[h][i] = qh[i];
    }
    barrier();
    for (int i = wave; i < n; i += 8) {
        const int qp = start + i;
        const f16* key = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                      : kv_row(a.ring, qp);
        f32 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (int k = lane; k < KEY_LEN; k += 32) {
            const f32 kv = (f32)key[k];
            acc0 = __builtin_fmaf(ql[0][k], kv, acc0);
            acc1 = __builtin_fmaf(ql[1][k], kv, acc1);
            acc2 = __builtin_fmaf(ql[2][k], kv, acc2);
            acc3 = __builtin_fmaf(ql[3][k], kv, acc3);
        }
        acc0 = lane_sum<32>(acc0) * KQ_SCALE; acc1 = lane_sum<32>(acc1) * KQ_SCALE;
        acc2 = lane_sum<32>(acc2) * KQ_SCALE; acc3 = lane_sum<32>(acc3) * KQ_SCALE;
        if (lane == 0) { logits[0][i] = acc0; logits[1][i] = acc1; logits[2][i] = acc2; logits[3][i] = acc3; }
    }
    barrier();
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        f32* lg = logits[h];
        f32 mx = -__builtin_inff();
        for (int i = l; i < n; i += 256) { const f32 v = lg[i]; if (v > mx) mx = v; }
        mx = block_max(mx, red, lane, wave);
        const f32 sk = a.sinks[head + h];
        if (sk > mx) mx = sk;
        f32 ss = 0;
        for (int i = l; i < n; i += 256) { const f32 w = __ocml_exp_f32(lg[i] - mx); lg[i] = w; ss += w; }
        ss = block_sum(ss, red, lane, wave) + __ocml_exp_f32(sk - mx);
        if (l == 0) invz[h] = ss > 0.0f ? 1.0f / ss : 0.0f;
        barrier();
    }
    {
        f32 s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0;
        for (int i = 0; i < n; ++i) {
            const int qp = start + i;
            const f16* row = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                          : kv_row(a.ring, qp);
            const f32 r0 = (f32)row[l], r1 = (f32)row[l + 256];
            const f32 w0 = logits[0][i] * invz[0], w1 = logits[1][i] * invz[1];
            const f32 w2 = logits[2][i] * invz[2], w3 = logits[3][i] * invz[3];
            s00 = __builtin_fmaf(w0, r0, s00); s01 = __builtin_fmaf(w0, r1, s01);
            s10 = __builtin_fmaf(w1, r0, s10); s11 = __builtin_fmaf(w1, r1, s11);
            s20 = __builtin_fmaf(w2, r0, s20); s21 = __builtin_fmaf(w2, r1, s21);
            s30 = __builtin_fmaf(w3, r0, s30); s31 = __builtin_fmaf(w3, r1, s31);
        }
        if constexpr (LAT) {
            f32* qout = const_cast<f32*>(a.q) + ((i64)t * HEADS_SWA + head) * KEY_LEN;
            qout[l] = s00; qout[l + 256] = s01; qout[KEY_LEN + l] = s10; qout[KEY_LEN + l + 256] = s11;
            qout[2 * KEY_LEN + l] = s20; qout[2 * KEY_LEN + l + 256] = s21; qout[3 * KEY_LEN + l] = s30; qout[3 * KEY_LEN + l + 256] = s31;
        } else {
            lat[0][l] = s00; lat[0][l + 256] = s01; lat[1][l] = s10; lat[1][l + 256] = s11;
            lat[2][l] = s20; lat[2][l + 256] = s21; lat[3][l] = s30; lat[3][l + 256] = s31;
        }
    }
    if constexpr (!LAT) {
        barrier();
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            const u8* vw = a.vw + (i64)(head + h) * VAL_MLA * KVR;
            const u8* vs = a.vs + (i64)(head + h) * (VAL_MLA * KVR / 16);
            for (int row = wave; row < VAL_MLA; row += 8) {
                const f32 v = tiled_q8_row(vw, vs, row, KVR, lat[h], lane);
                if (lane == 0) a.out[((i64)t * HEADS_SWA + head + h) * VAL_MLA + row] = v;
            }
        }
    }
}
KERNEL WG(256) void p_attn_swa(PAttnSwaArgs a) { attn_swa_t<false>(a); }

struct PAttnSparseArgs { const f32* q; const u8* cache; const u32* cells; const f32* sinks; const u8* vw; const u8* vs; f32* out; i32 n_cells, pos0, T; };
template <bool LAT> DEV void attn_sparse_t(PAttnSparseArgs a) {
    LDS f32 ql[KEY_LEN];
    LDS f32 logits[TOP_K_CELLS];
    LDS f32 lat[KVR];
    LDS f32 red[8];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid(), t = gidy();
    if (head >= HEADS_SPARSE || t >= a.T) return;
    const int nc = a.n_cells;
    const f32* qh = a.q + ((i64)t * HEADS_SPARSE + head) * KEY_LEN;
    for (int i = l; i < KEY_LEN; i += 256) ql[i] = qh[i];
    barrier();
    const u32* cells = a.cells + (i64)t * nc;
    for (int c = wave; c < nc; c += 16) {
        const int c1 = c + 8;
        const u32 cell0 = cells[c];
        const u32 cell1 = c1 < nc ? cells[c1] : 0xFFFFFFFFu;
        if (cell0 != 0xFFFFFFFFu && cell1 != 0xFFFFFFFFu) {
            const f16* key0 = kv_row(a.cache, cell0);
            const f16* key1 = kv_row(a.cache, cell1);
            f32 acc0 = 0, acc1 = 0;
            for (int k = lane; k < KEY_LEN; k += 32) {
                acc0 = __builtin_fmaf(ql[k], (f32)key0[k], acc0);
                acc1 = __builtin_fmaf(ql[k], (f32)key1[k], acc1);
            }
            acc0 = lane_sum<32>(acc0) * KQ_SCALE;
            acc1 = lane_sum<32>(acc1) * KQ_SCALE;
            if (lane == 0) { logits[c] = acc0; logits[c1] = acc1; }
        } else {
            if (cell0 == 0xFFFFFFFFu) { if (lane == 0) logits[c] = -__builtin_inff(); }
            else {
                const f16* key = kv_row(a.cache, cell0);
                f32 acc = 0;
                for (int k = lane; k < KEY_LEN; k += 32) acc = __builtin_fmaf(ql[k], (f32)key[k], acc);
                acc = lane_sum<32>(acc) * KQ_SCALE;
                if (lane == 0) logits[c] = acc;
            }
            if (c1 < nc) {
                if (cell1 == 0xFFFFFFFFu) { if (lane == 0) logits[c1] = -__builtin_inff(); }
                else {
                    const f16* key = kv_row(a.cache, cell1);
                    f32 acc = 0;
                    for (int k = lane; k < KEY_LEN; k += 32) acc = __builtin_fmaf(ql[k], (f32)key[k], acc);
                    acc = lane_sum<32>(acc) * KQ_SCALE;
                    if (lane == 0) logits[c1] = acc;
                }
            }
        }
    }
    barrier();
    f32 mx = -__builtin_inff();
    for (int c = l; c < nc; c += 256) { const f32 v = logits[c]; if (v > mx) mx = v; }
    mx = block_max(mx, red, lane, wave);
    const f32 sk = a.sinks[head];
    if (sk > mx) mx = sk;
    f32 ss = 0;
    for (int c = l; c < nc; c += 256) { const f32 w = __ocml_exp_f32(logits[c] - mx); logits[c] = w; ss += w; }
    ss = block_sum(ss, red, lane, wave) + __ocml_exp_f32(sk - mx);
    barrier();
    const f32 invz = ss > 0.0f ? 1.0f / ss : 0.0f;
    {
        f32 acc0 = 0, acc1 = 0;
        for (int c = 0; c < nc; ++c) {
            const u32 cell = cells[c];
            if (cell == 0xFFFFFFFFu) continue;
            const f16* row = kv_row(a.cache, cell);
            const f32 w = logits[c] * invz;
            acc0 = __builtin_fmaf(w, (f32)row[l], acc0);
            acc1 = __builtin_fmaf(w, (f32)row[l + 256], acc1);
        }
        lat[l] = acc0;
        lat[l + 256] = acc1;
    }
    barrier();
    if constexpr (LAT) {
        f32* qout = const_cast<f32*>(a.q) + ((i64)t * HEADS_SPARSE + head) * KEY_LEN;
        for (int i = l; i < KVR; i += 256) qout[i] = lat[i];
    } else {
        const u8* vw = a.vw + (i64)head * VAL_MLA * KVR;
        const u8* vs = a.vs + (i64)head * (VAL_MLA * KVR / 16);
        for (int row = wave; row < VAL_MLA; row += 8) {
            const f32 v = tiled_q8_row(vw, vs, row, KVR, lat, lane);
            if (lane == 0) a.out[((i64)t * HEADS_SPARSE + head) * VAL_MLA + row] = v;
        }
    }
}
KERNEL WG(256) void p_attn_sparse(PAttnSparseArgs a) { attn_sparse_t<false>(a); }

// Matrix-unit SWA core: NH heads per workgroup (8 in production, 16 kept for the bit-identity test), 16 keys per wave tile.
template <int NH> DEV void attn_swa_wmma_t(PAttnSwaArgs a) {
    LDS f16 qf[NH][KEY_LEN];
    LDS f32 logits[NH][SWA_WINDOW];
    LDS f32 invz[NH];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid() * NH, t = gidy();
    if (head + NH - 1 >= HEADS_SWA || t >= a.T) return;
    const i32 pos = a.pos0 + t, start = a.starts[t];
    const int n = pos - start + 1;
    if (n > SWA_WINDOW) return;
    for (int i = l; i < NH * KEY_LEN; i += 256) {
        const int h = i / KEY_LEN, k = i % KEY_LEN;
        qf[h][k] = (f16)a.q[((i64)t * HEADS_SWA + head + h) * KEY_LEN + k];
    }
    barrier();
    const int ntiles = (n + 15) >> 4;
#pragma unroll 1
    for (int kt = wave; kt < ntiles; kt += 8) {
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int k = 0; k < KEY_LEN; k += 16) {
          #if RDNA4
            const Operand zero = {};
            const int ar = lane & 15, khalf = (lane >> 4) & 1;
            const int ars = ar < NH ? ar : 0;
            Operand fa = ar < NH ? *(const Operand*)(&qf[ars][k + khalf * 8]) : zero;
            const int ki = kt * 16 + ar, qp = start + ki;
            Operand fb = zero;
            if (ki < n) {
                const f16* key = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                              : kv_row(a.ring, qp);
                fb = *(const Operand*)(key + k + khalf * 8);
            }
            acc = mmul(fa, fb, acc);
          #else
            const Operand zero = {};
            const int ar = lane & 15;
            const int ars = ar < NH ? ar : 0;
            Operand fa = ar < NH ? *(const Operand*)(&qf[ars][k]) : zero;
            const int ki = kt * 16 + ar, qp = start + ki;
            Operand fb = zero;
            if (ki < n) {
                const f16* key = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                              : kv_row(a.ring, qp);
                fb = *(const Operand*)(key + k);
            }
            acc = mmul(fa, fb, acc);
          #endif
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          #if RDNA4
            const int hh = 8 * (lane >> 4) + i;
          #else
            const int hh = 2 * i + (lane >> 4);
          #endif
            const int ki = kt * 16 + (lane & 15);
            if (hh < NH && ki < n) logits[hh][ki] = acc[i] * KQ_SCALE;
        }
    }
    barrier();
    {
        for (int h = wave; h < NH; h += 8) {
            f32* lg = logits[h];
            f32 mx = -__builtin_inff();
            for (int i = lane; i < n; i += 32) { const f32 v = lg[i]; if (v > mx) mx = v; }
            mx = warp_max(mx);
            const f32 sk = a.sinks[head + h];
            if (sk > mx) mx = sk;
            f32 ss = 0;
            for (int i = lane; i < n; i += 32) { const f32 w = __ocml_exp_f32(lg[i] - mx); lg[i] = w; ss += w; }
            ss = lane_sum<32>(ss) + __ocml_exp_f32(sk - mx);
            if (lane == 0) invz[h] = ss > 0.0f ? 1.0f / ss : 0.0f;
        }
    }
    barrier();
    {
        f32 s0[NH] = {}, s1[NH] = {};
        for (int i = 0; i < n; ++i) {
            const int qp = start + i;
            const f16* row = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                          : kv_row(a.ring, qp);
            const f32 r0 = (f32)row[l], r1 = (f32)row[l + 256];
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                const f32 w = logits[h][i] * invz[h];
                s0[h] = __builtin_fmaf(w, r0, s0[h]); s1[h] = __builtin_fmaf(w, r1, s1[h]);
            }
        }
        f32* qout = const_cast<f32*>(a.q) + ((i64)t * HEADS_SWA + head) * KEY_LEN;
#pragma unroll
        for (int h = 0; h < NH; ++h) { qout[h * KEY_LEN + l] = s0[h]; qout[h * KEY_LEN + l + 256] = s1[h]; }
    }
}
// What p_attn_swa_wide is compared with.
KERNEL WG(256) void p_attn_swa_wmma(PAttnSwaArgs a) { attn_swa_wmma_t<8>(a); }

// Matrix-unit sparse attention core: 4 heads per workgroup, 16 selected cells per wave tile.
// BOUNDED: the QK loop runs only the tiles over the first n * 4 cells and the last tile (the tail pool), with
// n = min(n_cells, (pos0 + t) / KPOOL); the cells in between are sentinels in the selected list, so skipping them changes no bit.
template <bool BOUNDED> DEV void attn_sparse_wmma_t(PAttnSparseArgs a) {
    LDS f16 qf[4][KEY_LEN];
    LDS f32 logits[4][TOP_K_CELLS];
    LDS f32 invz[4];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid() * 4, t = gidy();
    if (head + 3 >= HEADS_SPARSE || t >= a.T) return;
    const int nc = a.n_cells;
    const u32* cells = a.cells + (i64)t * nc;
    for (int i = l; i < 4 * KEY_LEN; i += 256) {
        const int h = i / KEY_LEN, k = i % KEY_LEN;
        qf[h][k] = (f16)a.q[((i64)t * HEADS_SPARSE + head + h) * KEY_LEN + k];
    }
    barrier();
    const int ntiles = (nc + 15) >> 4;
    const int vis = (a.pos0 + t) / KPOOL;
    const int nsel = nc < vis ? nc : vis;
    const int pool_cells = nsel * KPOOL < nc ? nsel * KPOOL : nc;
    const int pool_tiles = (pool_cells + 15) >> 4;
    const int tail0 = nc >= KPOOL ? nc - KPOOL : nc;
#pragma unroll 1
    for (int kt = wave; kt < ntiles; kt += 8) {
        if (BOUNDED && kt >= pool_tiles && kt != ntiles - 1) continue;
        f32x8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int k = 0; k < KEY_LEN; k += 16) {
          #if RDNA4
            const Operand zero = {};
            const int ar = lane & 15, khalf = (lane >> 4) & 1;
            Operand fa = ar < 4 ? *(const Operand*)(&qf[ar][k + khalf * 8]) : zero;
            const int ci = kt * 16 + ar;
            Operand fb = zero;
            if (ci < nc) {
                const u32 cell = cells[ci];
                if (cell != 0xFFFFFFFFu) {
                    const f16* key = kv_row(a.cache, cell);
                    fb = *(const Operand*)(key + k + khalf * 8);
                }
            }
            acc = mmul(fa, fb, acc);
          #else
            const Operand zero = {};
            const int ar = lane & 15;
            Operand fa = ar < 4 ? *(const Operand*)(&qf[ar][k]) : zero;
            const int ci = kt * 16 + ar;
            Operand fb = zero;
            if (ci < nc) {
                const u32 cell = cells[ci];
                if (cell != 0xFFFFFFFFu) {
                    const f16* key = kv_row(a.cache, cell);
                    fb = *(const Operand*)(key + k);
                }
            }
            acc = mmul(fa, fb, acc);
          #endif
        }
        const int ci = kt * 16 + (lane & 15);
        if (ci < nc) {
            const bool live = cells[ci] != 0xFFFFFFFFu;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              #if RDNA4
                const int hh = 8 * (lane >> 4) + i;
              #else
                const int hh = 2 * i + (lane >> 4);
              #endif
                if (hh < 4) logits[hh][ci] = live ? acc[i] * KQ_SCALE : -__builtin_inff();
            }
        }
    }
    barrier();
    if (wave < 4) {
        const int h = wave;
        f32* lg = logits[h];
        f32 mx = -__builtin_inff();
        for (int c = lane; c < nc; c += 32) { if (BOUNDED && c >= pool_cells && c < tail0) continue; const f32 v = lg[c]; if (v > mx) mx = v; }
        mx = warp_max(mx);
        const f32 sk = a.sinks[head + h];
        if (sk > mx) mx = sk;
        f32 ss = 0;
        for (int c = lane; c < nc; c += 32) { if (BOUNDED && c >= pool_cells && c < tail0) continue; const f32 w = __ocml_exp_f32(lg[c] - mx); lg[c] = w; ss += w; }
        ss = lane_sum<32>(ss) + __ocml_exp_f32(sk - mx);
        if (lane == 0) invz[h] = ss > 0.0f ? 1.0f / ss : 0.0f;
    }
    barrier();
    f32 s00 = 0, s01 = 0, s10 = 0, s11 = 0, s20 = 0, s21 = 0, s30 = 0, s31 = 0;
    for (int c = 0; c < nc; ++c) {
        const u32 cell = cells[c];
        if (cell == 0xFFFFFFFFu) continue;
        const f16* row = kv_row(a.cache, cell);
        const f32 r0 = (f32)row[l], r1 = (f32)row[l + 256];
        const f32 w0 = logits[0][c] * invz[0], w1 = logits[1][c] * invz[1];
        const f32 w2 = logits[2][c] * invz[2], w3 = logits[3][c] * invz[3];
        s00 = __builtin_fmaf(w0, r0, s00); s01 = __builtin_fmaf(w0, r1, s01);
        s10 = __builtin_fmaf(w1, r0, s10); s11 = __builtin_fmaf(w1, r1, s11);
        s20 = __builtin_fmaf(w2, r0, s20); s21 = __builtin_fmaf(w2, r1, s21);
        s30 = __builtin_fmaf(w3, r0, s30); s31 = __builtin_fmaf(w3, r1, s31);
    }
    f32* qout = const_cast<f32*>(a.q) + ((i64)t * HEADS_SPARSE + head) * KEY_LEN;
    qout[l] = s00; qout[l + 256] = s01; qout[KEY_LEN + l] = s10; qout[KEY_LEN + l + 256] = s11;
    qout[2 * KEY_LEN + l] = s20; qout[2 * KEY_LEN + l + 256] = s21; qout[3 * KEY_LEN + l] = s30; qout[3 * KEY_LEN + l + 256] = s31;
}
// What p_attn_sparse_wide is compared with.
KERNEL WG(256) void p_attn_sparse_wmma(PAttnSparseArgs a) { attn_sparse_wmma_t<true>(a); }

#include "hy4read.h"

struct PVProjArgs { const f32* lat; const u8* vw; const u8* vs; f32* out; i32 heads, T; };
KERNEL WG(256) void p_attn_v_wmma(PVProjArgs a) {
    constexpr int TW = 2, NW = 4, P = 4, Q = 4, KS = KS_ATTN_V;
    constexpr int TT = TW * P * 16, NN = NW * Q * 16, NT = TW * NW * 32;
    LDS Tile<TT, NN, KS> m;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int head = gid(), t0 = gidy() * TT;
    if (head >= a.heads) return;
    const int cnt = a.T - t0 < TT ? a.T - t0 : TT;
    if (cnt <= 0) return;
    const int tloc = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    const u8* w = a.vw + (i64)head * VAL_MLA * KVR;
    const u8* s = a.vs + (i64)head * (VAL_MLA * KVR / 16);
    Acc<4, 4> c;
    gemm_begin(c, tloc, n0);
#pragma unroll 1
    for (int k0 = 0; k0 < KVR; k0 += KS) {
#pragma unroll
        for (int q = l; q < TT * (KS / 8); q += NT) {
            const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) {
                const f32* xp = a.lat + ((i64)(t0 + t) * a.heads + head) * KEY_LEN + k0 + off;
                v = {(f16)xp[0], (f16)xp[1], (f16)xp[2], (f16)xp[3], (f16)xp[4], (f16)xp[5], (f16)xp[6], (f16)xp[7]};
            }
            m.x[off / 8][t] = v;
        }
#pragma unroll
        for (int q = l; q < NN * (KS / 16); q += NT) {
            const int r = q / (KS / 16), off = (q % (KS / 16)) * 16;
            // The tiled Q8 layout holds 256-row x 64-column tiles whatever the tile K depth (KS) is.
            const i64 at = (i64)(k0 / 64) * (NN * 64) + (i64)r * 64 + (k0 % 64) + off;
            const u32x4 v = *(const u32x4*)(w + at);
            const f16 sc = ((const f16*)s)[at >> 5];
            f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 b = v[i] ^ 0x80808080u;
                const f16x2 p = i8_pair(b, 0x04010400u) * sc, qq = i8_pair(b, 0x04030402u) * sc;
                f16x8& d = i < 2 ? lo : hi;
                const int o = (i & 1) * 4;
                d[o] = p.x; d[o + 1] = p.y; d[o + 2] = qq.x; d[o + 3] = qq.y;
            }
            m.w[off / 8][r] = lo;
            m.w[off / 8 + 1][r] = hi;
        }
        barrier();
        if (tloc < cnt) {
            tile_sums(m, c);
        }
        barrier();
    }
    gemm_out(c, [&](int t, int r, f32 v) {
        if (t < cnt) a.out[((i64)(t0 + t) * a.heads + head) * VAL_MLA + r] = v;
    });
}

// Format-agnostic attention kernels: used only when the tiled k_b/v_b is raw BF16/F16 instead of the Q8_0 layout.
struct PAbsorbAnyArgs { const f32* qraw; f32* qcur; const u8* kw; const u8* ks; i32 heads, T; u32 kfmt; };
KERNEL WG(256) void p_absorb_q_any(PAbsorbAnyArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, grp = gid(), t = gidy();
    const int per = KVR / 8, head = grp / per, rg = grp % per;
    if (head >= a.heads || t >= a.T) return;
    const int row = rg * 8 + wave;
    const f32* qr = a.qraw + ((i64)t * a.heads + head) * KEY_MLA;
    const u8* kw = a.kw + (i64)head * KVR * NOPE * tiled_bytes(a.kfmt);
    const f32 v = tiled_row_fmt(kw, 0, row, NOPE, qr, lane, a.kfmt);
    if (lane == 0) a.qcur[((i64)t * a.heads + head) * KEY_LEN + row] = v;
    if (rg == 0 && l < ROT) a.qcur[((i64)t * a.heads + head) * KEY_LEN + KVR + l] = qr[NOPE + l];
}
struct PAttnSwaAnyArgs { const f32* q; const u8* ring; const u8* fresh; const f32* sinks; const u8* vw; const u8* vs; f32* out; f32* work; const i32* starts; i32 pos0, T; u32 vfmt; };
KERNEL WG(256) void p_attn_swa_any(PAttnSwaAnyArgs a) {
    LDS f32 ql0[KEY_LEN], ql1[KEY_LEN];
    LDS f32 lat[KVR];
    LDS f32 logits0[SWA_WINDOW], logits1[SWA_WINDOW];
    LDS f32 red[8];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid() * 2, t = gidy();
    if (head + 1 >= HEADS_SWA || t >= a.T) return;
    const i32 pos = a.pos0 + t;
    const i32 start = a.starts[t];
    const int n = pos - start + 1;
    if (n > SWA_WINDOW) return;
    const f32* q0 = a.q + ((i64)t * HEADS_SWA + head) * KEY_LEN;
    const f32* q1 = q0 + KEY_LEN;
    for (int i = l; i < KEY_LEN; i += 256) { ql0[i] = q0[i]; ql1[i] = q1[i]; }
    barrier();
    for (int i = wave; i < n; i += 8) {
        const int qp = start + i;
        const f16* key = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                      : kv_row(a.ring, qp);
        f32 acc0 = 0, acc1 = 0;
        for (int k = lane; k < KEY_LEN; k += 32) {
            const f32 kv = (f32)key[k];
            acc0 += ql0[k] * kv;
            acc1 += ql1[k] * kv;
        }
        acc0 = lane_sum<32>(acc0) * KQ_SCALE;
        acc1 = lane_sum<32>(acc1) * KQ_SCALE;
        if (lane == 0) { logits0[i] = acc0; logits1[i] = acc1; }
    }
    barrier();
    auto softmax = [&](f32* logits, int h) {
        f32 mx = -__builtin_inff();
        for (int i = l; i < n; i += 256) { const f32 v = logits[i]; if (v > mx) mx = v; }
        mx = block_max(mx, red, lane, wave);
        const f32 sk = a.sinks[h];
        if (sk > mx) mx = sk;
        f32 ss = 0;
        for (int i = l; i < n; i += 256) { const f32 w = __ocml_exp_f32(logits[i] - mx); logits[i] = w; ss += w; }
        ss = block_sum(ss, red, lane, wave) + __ocml_exp_f32(sk - mx);
        barrier();
        const f32 invz = 1.0f / ss;
        for (int half = 0; half < 2; ++half) {
            const int d = l + half * 256;
            f32 acc = 0;
            for (int i = 0; i < n; ++i) {
                const int qp = start + i;
                const f16* row = qp >= a.pos0 ? (const f16*)(a.fresh + (i64)(qp - a.pos0) * KEY_LEN * 2)
                                              : kv_row(a.ring, qp);
                acc += logits[i] * invz * (f32)row[d];
            }
            lat[d] = acc;
        }
        barrier();
        const u8* vw = a.vw + (i64)h * VAL_MLA * KVR * tiled_bytes(a.vfmt);
        for (int row = wave; row < VAL_MLA; row += 8) {
            const f32 v = tiled_row_fmt(vw, 0, row, KVR, lat, lane, a.vfmt);
            if (lane == 0) a.out[((i64)t * HEADS_SWA + h) * VAL_MLA + row] = v;
        }
        barrier();
    };
    softmax(logits0, head);
    softmax(logits1, head + 1);
}
struct PAttnSparseAnyArgs { const f32* q; const u8* cache; const u32* cells; const f32* sinks; const u8* vw; const u8* vs; f32* out; i32 n_cells, T; u32 vfmt; };
KERNEL WG(256) void p_attn_sparse_any(PAttnSparseAnyArgs a) {
    LDS f32 ql[KEY_LEN];
    LDS f32 logits[TOP_K_CELLS];
    LDS f32 lat[KVR];
    LDS f32 red[8];
    const int l = tid(), lane = l & 31, wave = l >> 5, head = gid(), t = gidy();
    if (head >= HEADS_SPARSE || t >= a.T) return;
    const int nc = a.n_cells;
    const f32* qh = a.q + ((i64)t * HEADS_SPARSE + head) * KEY_LEN;
    for (int i = l; i < KEY_LEN; i += 256) ql[i] = qh[i];
    barrier();
    const u32* cells = a.cells + (i64)t * nc;
    for (int c = wave; c < nc; c += 8) {
        const u32 cell = cells[c];
        if (cell == 0xFFFFFFFFu) { if (lane == 0) logits[c] = -__builtin_inff(); continue; }
        const f16* key = kv_row(a.cache, cell);
        f32 acc = 0;
        for (int k = lane; k < KEY_LEN; k += 32) acc += ql[k] * (f32)key[k];
        acc = lane_sum<32>(acc) * KQ_SCALE;
        if (lane == 0) logits[c] = acc;
    }
    barrier();
    f32 mx = -__builtin_inff();
    for (int c = l; c < nc; c += 256) { const f32 v = logits[c]; if (v > mx) mx = v; }
    mx = block_max(mx, red, lane, wave);
    const f32 sk = a.sinks[head];
    if (sk > mx) mx = sk;
    f32 ss = 0;
    for (int c = l; c < nc; c += 256) { const f32 w = __ocml_exp_f32(logits[c] - mx); logits[c] = w; ss += w; }
    ss = block_sum(ss, red, lane, wave) + __ocml_exp_f32(sk - mx);
    barrier();
    const f32 invz = ss > 0.0f ? 1.0f / ss : 0.0f;
    for (int half = 0; half < 2; ++half) {
        const int d = l + half * 256;
        f32 acc = 0;
        for (int c = 0; c < nc; ++c) {
            const u32 cell = cells[c];
            if (cell == 0xFFFFFFFFu) continue;
            const f16* row = kv_row(a.cache, cell);
            acc += logits[c] * invz * (f32)row[d];
        }
        lat[d] = acc;
    }
    barrier();
    const u8* vw = a.vw + (i64)head * VAL_MLA * KVR * tiled_bytes(a.vfmt);
    for (int row = wave; row < VAL_MLA; row += 8) {
        const f32 v = tiled_row_fmt(vw, 0, row, KVR, lat, lane, a.vfmt);
        if (lane == 0) a.out[((i64)t * HEADS_SPARSE + head) * VAL_MLA + row] = v;
    }
}
struct PIdxStoreArgs { const f32* ik; const u8* vw; const u8* vs; const u8* gw; const u8* gs; const f32* vf; const f32* gf; u8* out; i32 pos0, T; };
KERNEL WG(256) void p_indexer_store(PIdxStoreArgs a) {
    const int l = tid(), wave = l >> 5, lane = l & 31, row = gid() * 8 + wave, t = gidy();
    if (row >= IDX_ROW || t >= a.T) return;
    const bool gate = row >= INDEXER_KEY;
    const int r = gate ? row - INDEXER_KEY : row;
    const f32 v = idx_store(gate ? a.gf : a.vf, gate ? a.gw : a.vw, gate ? a.gs : a.vs, a.ik + (i64)t * INDEXER_KEY, r, lane);
    if (lane == 0) idx_row(a.out, a.pos0 + t)[row] = (f16)v;
}

struct PIdxWArgs { const f32* w; const f32* x; f32* out; f32 scale; i32 T; };
KERNEL WG(256) void p_indexer_weights(PIdxWArgs a) {
    const int l = tid(), lane = l & 31, wave = l >> 5, t = gidy();
    if (t >= a.T) return;
    const f32* x = a.x + (i64)t * H;
    f32* out = a.out + (i64)t * INDEXER_HEADS;
    for (int r = wave; r < INDEXER_HEADS; r += 8) {
        const f32* wr = a.w + (i64)r * H;
        f32 acc = 0;
        for (int i = lane; i < H; i += 32) acc += wr[i] * x[i];
        acc = lane_sum<32>(acc);
        if (lane == 0) out[r] = acc * a.scale;
    }
}

struct PHeadArgs { const u16* w; const f32* x; f32* y; i32 k, rows, T; f32 scale; i32 stride; };
KERNEL WG(256) void p_head_bf16(PHeadArgs a) {
#pragma unroll 1
    for (int t = 0; t < a.T; t += 4) {
        const f32* x = a.x + (i64)t * a.k;
        f32* y = a.y + (i64)t * a.stride;
        switch (a.T - t) {
            case 1: head_rows<1>(a.w, x, y, a.k, a.rows, a.stride, a.scale); break;
            case 2: head_rows<2>(a.w, x, y, a.k, a.rows, a.stride, a.scale); break;
            case 3: head_rows<3>(a.w, x, y, a.k, a.rows, a.stride, a.scale); break;
            default: head_rows<4>(a.w, x, y, a.k, a.rows, a.stride, a.scale);
        }
    }
}

// ================================================================ Hy4.1 flash DFly2.1 drafter
// One token embedding row of the target's table as f32 (0 is the fast Q8_0 layout, otherwise any.h).
struct DraftEmbedArgs { const u8* table; const u32* ids; f32* y; i32 T; u32 fmt; };
KERNEL WG(128) void d_draft_embed(DraftEmbedArgs a) {
    const int t = gid(), b = tid();
    if (t >= a.T || b >= H / 32) return;
    const u32 row = a.ids[t];
    const int col = b * 32;
    f32 vals[32];
    if (a.fmt == 0) {
        const u8* blk = a.table + (i64)row * ((H / 32) * 34) + (i64)b * 34;
        const f32 sc = (f32)*(const f16*)blk;
        const u16* qp = (const u16*)(blk + 2);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u16 w = qp[i];
            vals[i * 2] = (f32)(i32)(i8)(w & 255) * sc;
            vals[i * 2 + 1] = (f32)(i32)(i8)(w >> 8) * sc;
        }
    } else {
        any_pick<true>(a.fmt, [&](auto F_) {
            constexpr int F = decltype(F_)::f;
            constexpr bool wide = F == A_F16 || F == A_BF16;
            if constexpr (wide) {
                const u8* rp = a.table + ((i64)row * H + col) * 2;
                if constexpr (F == A_F16) { const f16* p = (const f16*)rp; for (int i = 0; i < 32; ++i) vals[i] = (f32)p[i]; }
                else { const u16* p = (const u16*)rp; for (int i = 0; i < 32; ++i) vals[i] = as_f32((u32)p[i] << 16); }
            } else {
                const i64 n = (i64)VOCAB * H;
                const u8* sc = a.table + n / 2;
                const u8* sup = sc + n / 16;
                const u8* ext = sup + any_third(F, n);
                const i64 at = (i64)row * (H / 32) + b;
                const u32x4 v = ((const u32x4*)a.table)[at];
                const u32x4 up = any_ext<F>(ext + at * any_extra(F));
                f16x2 d = {0, 0};
                if constexpr (!(F == A_Q80 || F == A_Q40 || F == A_Q50)) d = ((const f16x2*)sup)[(i64)row * (H / 256) + (b >> 3)];
                const KScale ks = any_ks<F>(any_sc<F>(sc, sup, at), d);
                for (int i = 0; i < 8; ++i) {
                    const u32 q = any_q<F>(v, up, i);
                    const f32 al = i < 4 ? ks.a0 : ks.a1;
                    const f32 be = F == A_Q80 ? 0.0f : (i < 4 ? ks.c0 : ks.c1);
                    for (int j = 0; j < 4; ++j) vals[i * 4 + j] = any_num<F>(q, j) * al - be;
                }
            }
        });
    }
    f32* y = a.y + (i64)t * H + col;
#pragma unroll
    for (int i = 0; i < 32; ++i) y[i] = vals[i];
}

// Draft sparse MLA: the target layer's cached latent rows as context (history cells) plus the draft
// block's own rows, which lie at positions pos..pos+t in the same target cache.
constexpr int DFLY_CELLS = TOP_K_CELLS + 16;
struct DFlyAttnArgs { const f32* q; const u8* cache; const u32* cells; const f32* sinks; const u8* vw; const u8* vs; f32* out; i32 n_hist, pos, T; u32 vfmt; };
DEV void dfly_attn(const DFlyAttnArgs& a, HeadLds<1024, DFLY_CELLS>& s, u32* cells, const u8* vw, const u8* vs, u32 vfmt) {
    const int head = gid(), t = gidy(), nh = a.n_hist < TOP_K_CELLS ? a.n_hist : TOP_K_CELLS, n = nh + t + 1;
    if (head >= HEADS_SPARSE || t >= a.T) return;
    for (int i = tid(); i < n; i += 1024) { const u32 c = i < nh ? a.cells[i] : (u32)(a.pos + (i - nh)); cells[i] = i < nh && c >= (u32)a.pos ? NO_CELL : c; }
    barrier();
    mla_head<1024>(s, a.q + ((i64)t * HEADS_SPARSE + head) * KEY_LEN, a.cache, n, a.sinks[head], vw, vs, vfmt, a.out + ((i64)t * HEADS_SPARSE + head) * VAL_MLA, nullptr, [&](int i) { return cells[i]; });
}
KERNEL WG(1024) void p_dfly_attn(DFlyAttnArgs a) {
    LDS HeadLds<1024, DFLY_CELLS> s;
    LDS u32 cells[DFLY_CELLS];
    dfly_attn(a, s, cells, a.vw + (i64)gid() * VAL_MLA * KVR, a.vs + (i64)gid() * (VAL_MLA * KVR / 16), 0);
}
// The same for raw BF16/F16 tiled attn_v_b.
KERNEL WG(1024) void p_dfly_attn_any(DFlyAttnArgs a) {
    LDS HeadLds<1024, DFLY_CELLS> s;
    LDS u32 cells[DFLY_CELLS];
    dfly_attn(a, s, cells, a.vw + (i64)gid() * VAL_MLA * KVR * tiled_bytes(a.vfmt), 0, a.vfmt);
}
// Adds gate*fused to slot 0 and gate1/gate2*fused to slots 1 and 2 of the draft block.
struct DFlyFuseArgs { f32* h; const f32* fused; const f32* gate; const f32* gate1; const f32* gate2; i32 q; };
KERNEL WG(256) void d_dfly_fuse(DFlyFuseArgs a) {
    for (int i = tid(); i < H; i += 256) {
        const f32 v = a.fused[i];
        a.h[i] += a.gate[i] * v;
        if (a.q > 1) a.h[H + i] += a.gate1[i] * v;
        if (a.q > 2) a.h[2 * H + i] += a.gate2[i] * v;
    }
}
// Picks the best of the 64 sample groups (gumbel keys in red[64..128] when mode is 2, else s_max maxima).
struct DFlyTakeArgs { const f32* red; u32* token; u32* slot; i32 mode; };
KERNEL WG(32) void d_dfly_take(DFlyTakeArgs a) {
    if (tid() != 0) return;
    const int base = a.mode == 2 ? 64 : 0;
    f32 b = -__builtin_inff(); u32 tok = 0;
    for (int i = 0; i < 64; ++i) {
        const f32 v = a.red[(base + i) * 4];
        if (v > b) { b = v; tok = ((const u32*)a.red)[(base + i) * 4 + 1]; }
    }
    *a.token = tok; *a.slot = tok;
}
// Confidence head: sigmoid(dot(w, [hidden, slot_scale * low_rank]) + bias).
struct DFlyConfArgs { const f32* hidden; const f32* low; const f32* w; const f32* bias; f32* out; f32 scale; };
KERNEL WG(256) void d_dfly_conf(DFlyConfArgs a) {
    LDS f32 sums[8];
    const int l = tid(), lane = l & 31, wave = l >> 5;
    f32 acc = 0;
    for (int i = l; i < H; i += 256) acc += a.w[i] * a.hidden[i];
    for (int i = l; i < 128; i += 256) acc += a.w[H + i] * a.scale * a.low[i];
    acc = lane_sum<32>(acc);
    if (lane == 0) sums[wave] = acc;
    barrier();
    if (l == 0) {
        f32 tot = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sums[i];
        a.out[0] = sigmoid(tot + a.bias[0]);
    }
}

// ================================================================ Hy4 picture reader (mmproj)
// ViT: 27 layers of width 1152, 16 heads of 72, FFN 4304, patch 16, merge 2; no ViT rope.
// The blocks are in f32 between layers; the products use BF16 weights via eyes.h's v_gemm (input split to BF16).
#define EYES_BIAS
#include "eyes.h"
#include "eyesq8.h"
static constexpr int VIT_D = 1152, VIT_F = 4304, VIT_FP = 4320, VIT_HEADS = 16, VIT_VHD = 72, VIT_FREQ = 72;
static constexpr int VIT_PX = 3 * 16 * 16, VIT_TAIL_H = 3072, VIT_POS_GRID = 128;

// LayerNorm with weight then bias in w[0..2D], as qwen4's v_norm for its picture reader.
struct HvNormArgs { const f32* x; const f32* w; f32* y; i32 n; f32 eps; };
KERNEL WG(128) void hv_norm(HvNormArgs a) {
    LDS f32 sums[4];
    const int l = tid();
    const i64 o = (i64)gid() * VIT_D;
    f32 v[VIT_D / 128];
#pragma unroll
    for (int i = 0; i < VIT_D / 128; ++i) v[i] = a.x[o + i * 128 + l];
    auto all = [&](f32 s) {
        s = lane_sum<32>(s);
        if ((l & 31) == 0) sums[l >> 5] = s;
        barrier();
        s = sums[0] + sums[1] + sums[2] + sums[3];
        barrier();
        return s;
    };
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < VIT_D / 128; ++i) s += v[i];
    const f32 mean = all(s) / VIT_D;
    s = 0;
#pragma unroll
    for (int i = 0; i < VIT_D / 128; ++i) { v[i] -= mean; s += v[i] * v[i]; }
    const f32 r = rsqrt(all(s) / VIT_D + a.eps);
#pragma unroll
    for (int i = 0; i < VIT_D / 128; ++i) a.y[o + i * 128 + l] = v[i] * r * a.w[i * 128 + l] + a.w[VIT_D + i * 128 + l];
}

// x = [patch][queries | keys | values] f32 -> q,k [head][patch][128] and v [head][128][patch], each with f16 residual planes.
// The 72 real head values live in the first 72 slots; the rest are zero. q is scaled by 4/3 so eyes.h's 1/sqrt(128) gives 1/sqrt(72).
struct HvSplitArgs { const f32* x; f16* q; f16* k; f16* v; i32 n, np; };
KERNEL WG(256) void hv_split(HvSplitArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * 3 * VIT_D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int p = j * 256 + l, h = p >> 7, i = p & 127;
        const int o = h * VIT_VHD + i;
        if (i < VIT_VHD) {
            const f32 q = x[o] * (4.0f / 3.0f);
            const f32 k = x[VIT_D + o];
            const f32 v = x[2 * VIT_D + o];
            f16* y = a.v + (i64)(h * 128 + i) * a.np + t;
            y[0] = (f16)v; y[(i64)a.np * 2048] = (f16)(v - (f32)(f16)v);
            const i64 at = ((i64)h * a.n + t) * 128 + i, left = (i64)a.n * 2048;
            a.q[at] = (f16)q; a.q[at + left] = (f16)(q - (f32)(f16)q);
            a.k[at] = (f16)k; a.k[at + left] = (f16)(k - (f32)(f16)k);
        } else {
            const i64 at = ((i64)h * a.n + t) * 128 + i, left = (i64)a.n * 2048;
            a.q[at] = 0; a.q[at + left] = 0;
            a.k[at] = 0; a.k[at + left] = 0;
        }
    }
}

KERNEL WG(128) void hv_sum(VLookArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    if (l >= VIT_VHD) return;
    f32 v = 0;
#pragma unroll 4
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * 256 + t) * a.parts + i) * 128 + l];
    a.o[(i64)(a.q0 + t) * VIT_D + h * VIT_VHD + l] = v * a.z[h * 256 + t];
}

struct HvActArgs { f32* x; i32 exact; };
KERNEL WG(256) void hv_act(HvActArgs a) {
    f32* x = a.x + (i64)gid() * 1024 + tid() * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const f32 v = x[i];
        x[i] = v * (a.exact ? 0.5f * __ocml_erfc_f32(v * -0.70710678118654752f) : 0.5f + 0.5f * __ocml_tanh_f32(0.79788456080286536f * v * (1.0f + 0.044715f * v * v)));
    }
}

// 2x2 merge gather: x patches [ph][pw][D] -> y cells [oh][ow][4*D] with k = kw + 2*kh + 4*ic as mm.0's weight expects.
struct HvGatherArgs { const f32* x; f32* y; i32 cells, ow; };
KERNEL WG(256) void hv_gather(HvGatherArgs a) {
    const int cell = gid(), l = tid();
    if (cell >= a.cells) return;
    const int oy = cell / a.ow, ox = cell % a.ow, pw = a.ow * 2;
    f32* out = a.y + (i64)cell * (4 * VIT_D);
    for (int j = l; j < 4 * VIT_D; j += 256) {
        const int c = j >> 2, r = j & 3;
        const int px = ox * 2 + (r & 1), py = oy * 2 + (r >> 1);
        out[j] = a.x[(i64)(py * pw + px) * VIT_D + c];
    }
}

struct HvAdd2Args { f32* y; const f32* x; i32 n; };
KERNEL WG(256) void hv_add2(HvAdd2Args a) {
    const i64 i = (i64)gid() * 256 + tid();
    if (i < a.n) a.y[i] += a.x[i];
}

// F32 matrix multiply: y[t][n] = sum_k x[t][k] * w[n][k], plus bias and optional erf gelu in the caller.
// 16x16 output tile per workgroup; two 16x16 LDS tiles (padded to 17 columns) staged from K in 16-column steps.
struct HvMmArgs { const f32* w; const f32* x; const f32* bias; f32* y; i32 T, K, N; };
KERNEL WG(256) void hv_mm_f32(HvMmArgs a) {
    LDS f32 ta[16][17], tb[16][17];
    const int l = tid(), ar = l >> 4, ac = l & 15;
    const int t = gid() * 16 + ac, n = gidy() * 16 + ar;
    f32 acc = 0.0f;
    for (int k0 = 0; k0 < a.K; k0 += 16) {
        const int tt = gid() * 16 + ar, kk = k0 + ac;
        ta[ar][ac] = (tt < a.T && kk < a.K) ? a.x[(i64)tt * a.K + kk] : 0.0f;
        const int nn = gidy() * 16 + ar, bk = k0 + ac;
        tb[ar][ac] = (nn < a.N && bk < a.K) ? a.w[(i64)nn * a.K + bk] : 0.0f;
        barrier();
#pragma unroll
        for (int q = 0; q < 16; ++q) acc += ta[ac][q] * tb[ar][q];
        barrier();
    }
    if (t < a.T && n < a.N) a.y[(i64)t * a.N + n] = acc + (a.bias ? a.bias[n] : 0.0f);
}

// What the picture reader saw takes the place of token embeddings, in all four residual streams.
struct Put4Args { const f32* x; f32* st; i32 t; };
KERNEL WG(256) void d_put4(Put4Args a) {
    const int l = tid();
    const f32* src = a.x + (i64)gid() * VIT_TAIL_H;
    f32* st = a.st + (i64)gid() * WIDE;
    for (int i = l; i < VIT_TAIL_H; i += 256) {
        const f32 v = src[i];
        st[i] = v; st[H + i] = v; st[2 * H + i] = v; st[3 * H + i] = v;
    }
}

#include "hy4crew.h"
