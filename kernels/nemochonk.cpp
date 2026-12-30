// Pyroclast GPU kernels for NemoChonk on RDNA 2, 3 and 4 (wave32).
//
// Decode kernels (d_*) run one token, FP32 throughout, and are queued whole tokens ahead of the GPU.
// Prefill kernels (p_*) run many tokens with f16 activations on the WMMA matrix units, FP32 sums.
// Attention (a_*) kernels are shared by both; top-k (t_*) and sampling (s_*) are in sample.h, for every model.
#include "prelude.h"
#ifdef ANY
#define ANY_NV4                                            // any.h: matrices may be in NVFP4
#endif

enum {
    H = 3072, STREAMS = 3,
    HEADS = 24, DK = 128, DV = 64, HH = 3,                 // GDP
    GQ = 0, GK = 3072, GV = 12288, GCONV = 16896,          // offsets in the fused GDP projection
    GGATE = 16896, GALPHA = 18432, GBETA = 18456, GDIM = 18528,
    AH = 16, AD = 256, ID = 128, IH = 4,                   // DSA: attention heads/dim, indexer dim/heads
    AQ = 0, AK = 4096, AV = 4352, AIK = 4608, AIW = 4736, ADIM = 4740,
    TOPN = 2048,
    EXPERTS = 512, KX = 10, L = 768, I = 4096,             // MoE
};
#define CLAMP 16.0f
#define ROUTED_SCALE 3.16f

// One expert slot: [W1 nibbles][W1 scales][W2 nibbles][W2 scales]. W2 lies column by column, see nemochonk/experts.rs.
#define W_NIB (4096u * 768u / 2u)
#define W_SCL (4096u * 768u / 32u)
#define SLOT_BYTES (2u * (W_NIB + W_SCL))

// Two-rank expert parallel: the table entry of an expert the other rank owns. No table value, slot or RAM place
// comes near it: -1 is none, -2 - place is a RAM place, slots count up from 0.
#define NOT_OWNED (-16777216)
// Which rank owns a block-local expert id: the 512 experts of a layer split into `n` consecutive ranges.
DEV bool ep_owned(u32 id, u32 rank, u32 n) { return n <= 1u || (id / (512u / n)) % n == rank; }

#include "gemv.h"
#include "gemm.h"
#include "sample.h"
#include "tiles.h"
// A dense matrix times T vectors: Q8_0, or in the build for files with other formats (-DANY) whatever its parts are in.
#ifdef ANY
#include "anyn.h"
#define DENSE(T, LPR, RW, NW, ACT, w, s, x, group, rows, ...) gemvt_any<T, LPR, RW, NW, ACT>(w, s, x, group, rows, __VA_ARGS__)
#else
#define DENSE(T, LPR, RW, NW, ACT, w, s, x, group, rows, ...) gemvt<Q8, T, LPR, RW, NW, ACT>(w, s, x, group, rows, __VA_ARGS__)
#endif

#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8)
struct GemvArgs { const u8* w; const u8* s; const f32* x; f32* y; i32 rows; };   // x [T][columns], y [T][rows]
#define GEMV(name, T, LPR, RW, NW, ACT)                                                                          \
    KERNEL WG(NW * 32) void name##_t##T(GemvArgs a) {                                                            \
        DENSE(T, LPR, RW, NW, ACT, a.w, a.s, a.x, gid(), a.rows, [&](int t, int r, f32 v) { a.y[(i64)t * a.rows + r] = v; }); \
    }
#define GEMVS(T)                                                                                                 \
    GEMV(d_gemv_768, T, 8, 4, 3, false)                    /* 16 rows per group */                               \
    GEMV(d_gemv_1536, T, 16, 4, 3, false)                  /* 8 rows per group */                                \
    GEMV(d_gemv_3072, T, 32, 4, 3, false)                  /* 4 rows per group, as the rest */                   \
    GEMV(d_gemv_3072_act, T, 32, 4, 3, true)                                                                     \
    GEMV(d_gemv_4096, T, 32, 4, 4, false)                                                                        \
    GEMV(d_gemv_6144, T, 32, 4, 6, false)                                                                        \
    GEMV(d_gemv_12288, T, 32, 4, 12, false)
PER_T(GEMVS)

// Dense TP with VRAM inboxes: the partial sum goes to this rank's own copy and, over PCIe, to the peer's inbox.
struct DenseSend { GemvArgs proj; f32* peer; };
#define DENSE_SEND(T) KERNEL WG(192) void d_dense_send_t##T(DenseSend a) {                                   \
        DENSE(T, 32, 4, 6, false, a.proj.w, a.proj.s, a.proj.x, gid(), a.proj.rows, [&](int t, int r, f32 v) { \
            const i64 at = (i64)t * a.proj.rows + r; a.proj.y[at] = v; a.peer[at] = v; });                    \
    }
PER_T(DENSE_SEND)

// One copy group per 32 projection groups. Publish the corresponding
// contiguous 128 rows of the preceding tile while computing this tile.
struct HeadTile { GemvArgs proj; const u32x4* prev; u32x4* mail;
#ifdef ANY
    i32 first;                                             // the tile's first row: a part's address cannot be moved on
#endif
};
template<int T> DEV void head_tile(HeadTile a) {
    const int block = gid() / 33, within = gid() % 33;
    const auto& p = a.proj;
    if (within == 0) {
        for (int i = tid(); i < T * 32; i += 96) {
            const int at = (i / 32) * (p.rows / 4) + block * 32 + (i % 32);
            a.mail[at] = a.prev[at];
        }
        return;
    }
#ifdef ANY
    DENSE(T, 32, 4, 3, false, p.w, p.s, p.x, a.first / 4 + block * 32 + within - 1, a.first + p.rows,
        [&](int t, int r, f32 v) { p.y[t * p.rows + r - a.first] = v; });
#else
    gemvt<Q8, T, 32, 4, 3, false>(p.w, p.s, p.x, block * 32 + within - 1, p.rows,
        [&](int t, int r, f32 v) { p.y[t * p.rows + r] = v; });
#endif
}
#define HEAD_TILE(T) KERNEL WG(96) void d_head_tile_t##T(HeadTile a) { head_tile<T>(a); }
PER_T(HEAD_TILE)

// Both samplers consume the same full FP32 logits in vocabulary order.
// Local rows stay in VRAM. Read the other half only after its publication.
struct GatherHead { const u32x4* local; const u32x4* peer; const volatile u32* flag;
    u32x4* dst; u32 seq, rank, vectors, tokens; };
KERNEL WG(256) void d_gather_head(GatherHead a) {
    if (!tid()) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); // every wave: gfx11 keeps lines of a reused inbox in its first-level caches
    const u32 i = gid() * 256 + tid();
    const u32 tile = a.vectors / 4;
    const u32 t = (i / tile) % a.tokens;
    const u32 at = t * 2 * a.vectors + (i / tile / a.tokens) * tile + i % tile;
    a.dst[at + a.rank * a.vectors] = a.local[i];
    a.dst[at + (1 - a.rank) * a.vectors] = a.peer[i];
}

// ================================================================ wide residual
// Optionally adds an update to the three streams, then produces one or two normalized reads of them.
template <class F> struct WideArgs {
    f32* st; const F* u1; const F* u2; const f32* n1; F* o1; const f32* n2; F* o2;
    f32 wr[3], rt[3], r1[3], r2[3]; f32 eps;
};
template <class F> DEV void wide(const WideArgs<F>& a) {
    LDS f32 sums[8][2];
    const int l = tid(), t = gid(), wave = l >> 5;
    f32* st = a.st + (i64)t * STREAMS * H;
    f32 m1[12], m2[12], s1 = 0, s2 = 0;
    // All loads first, stores last: the compiler cannot know that the buffers do not overlap, and with stores in between
    // every load waits for the one before it.
    f32 x[12], y[12], z[12], u[12], n1[12], n2[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) { const int h = l + i * 256; x[i] = st[h]; y[i] = st[H + h]; z[i] = st[2 * H + h]; }
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 12; ++i) u[i] = (f32)a.u1[(i64)t * H + l + i * 256];
        if (a.u2)
#pragma unroll
            for (int i = 0; i < 12; ++i) u[i] += (f32)a.u2[(i64)t * H + l + i * 256];
    }
    if (a.o1)
#pragma unroll
        for (int i = 0; i < 12; ++i) n1[i] = a.n1[l + i * 256];
    if (a.o2)
#pragma unroll
        for (int i = 0; i < 12; ++i) n2[i] = a.n2[l + i * 256];
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            x[i] = x[i] * a.rt[0] + a.wr[0] * u[i];
            y[i] = y[i] * a.rt[1] + a.wr[1] * u[i];
            z[i] = z[i] * a.rt[2] + a.wr[2] * u[i];
        }
#pragma unroll
        for (int i = 0; i < 12; ++i) { const int h = l + i * 256; st[h] = x[i]; st[H + h] = y[i]; st[2 * H + h] = z[i]; }
    }
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        m1[i] = x[i] * a.r1[0] + y[i] * a.r1[1] + z[i] * a.r1[2];
        m2[i] = x[i] * a.r2[0] + y[i] * a.r2[1] + z[i] * a.r2[2];
        s1 += m1[i] * m1[i];
        s2 += m2[i] * m2[i];
    }
    if (!a.o1) return;
    s1 = lane_sum<32>(s1);
    s2 = lane_sum<32>(s2);
    if ((l & 31) == 0) { sums[wave][0] = s1; sums[wave][1] = s2; }
    barrier();
    s1 = s2 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s1 += sums[i][0]; s2 += sums[i][1]; }
    s1 = rsqrt(s1 / H + a.eps);
    s2 = rsqrt(s2 / H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        a.o1[(i64)t * H + h] = (F)(m1[i] * s1 * n1[i]);
        if (a.o2) a.o2[(i64)t * H + h] = (F)(m2[i] * s2 * n2[i]);
    }
}
KERNEL WG(256) void d_wide(WideArgs<f32> a) { wide(a); }
KERNEL WG(256) void p_wide(WideArgs<f16> a) { wide(a); }

// Token embedding straight from the page-locked Q8_0 table in host memory (34-byte blocks: f16 scale, 32 x i8).
// ids[t] is the token; decode passes the GPU-side token the sampler just wrote.
struct EmbedArgs { const u8* table; const u32* ids; f32* st; };
KERNEL WG(96) void d_embed(EmbedArgs a) {
    const int t = gid(), b = tid();
#ifdef ANY
    const AnyWord w = any_word(a.table, a.ids[t], b, 262144, H);
    f32* to = a.st + (i64)t * STREAMS * H + b * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) to[i] = to[H + i] = to[2 * H + i] = w.v[i];
    return;
#endif
    const u8* blk = a.table + ((u64)a.ids[t] * 96 + b) * 34;
    const f32 sc = (f32) * (const f16*)blk;
    f32* st = a.st + (i64)t * STREAMS * H + b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u16 q = ((const u16*)(blk + 2))[i];
        const f32 v0 = (f32)(i32)(i8)q * sc, v1 = (f32)(i32)(i8)(q >> 8) * sc;
        st[i * 2] = st[H + i * 2] = st[2 * H + i * 2] = v0;
        st[i * 2 + 1] = st[H + i * 2 + 1] = st[2 * H + i * 2 + 1] = v1;
    }
}

// ================================================================ two steps in one launch
// A launch of its own costs about 3 us however small it is, and a pass has hundreds. So a small step can share the launch of the step it
// follows: its groups come later in the launch and wait until the `of` groups before them have counted themselves. Those need nothing from
// the groups that wait, and groups start in order. at[0]: how many are done; at[1]: `seq` of the last launch whose first step is complete.
struct Chain { u32* at; u32 of, seq; };
DEV void chain_done(const Chain& c) {                      // every thread of the group
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __builtin_amdgcn_s_barrier();
    if (tid() == 0 && __atomic_fetch_add(c.at, 1u, __ATOMIC_ACQ_REL) + 1 == c.of) {
        __atomic_store_n(c.at, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(c.at + 1, c.seq, __ATOMIC_RELEASE);
    }
}
DEV void chain_wait(const Chain& c) {
    if (tid() == 0) while (__atomic_load_n(c.at + 1, __ATOMIC_ACQUIRE) != c.seq) __builtin_amdgcn_s_sleep(1);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");     // every wave: its first-level cache may have older lines
}

// ================================================================ router
// Gate (FP32 split into f16 hi + f16 lo * 2^12, exact to ~23 bits) and latent down-projection in one launch.
// unit: 0: the gate is two f16 matrices, see `Model::moe`. Otherwise one, and its weights are these numbers times `unit`: half the memory to read.
struct RouterArgs { const f16* gate; const u8* dw; const u8* ds; const f32* x; f32* logits; f32* lat; f32 unit; };
template <int T> DEV void router(const RouterArgs& a) {
    const int g = gid();
    if (g < 128) {
        if (a.unit != 0) gemvt<RAW0, T, 32, 4, 3, false>((const u8*)a.gate, 0, a.x, g, EXPERTS, [&](int t, int r, f32 v) { a.logits[t * EXPERTS + r] = v * a.unit; });
        else gemvt<F16P, T, 32, 4, 3, false>((const u8*)a.gate, 0, a.x, g, EXPERTS, [&](int t, int r, f32 v) { a.logits[t * EXPERTS + r] = v; });
    }
    else DENSE(T, 32, 4, 3, false, a.dw, a.ds, a.x, g - 128, L, [&](int t, int r, f32 v) { a.lat[t * L + r] = v; });
}
#define ROUTER(T) KERNEL WG(96) void d_router_t##T(RouterArgs a) { router<T>(a); }
PER_T(ROUTER)

// Top-10 of 512 by sigmoid(logit) + bias; ties go to the lower id. One wave, 16 experts per lane.
DEV void topk10(const f32* logits, const f32* bias, u32* ids, f32* wts) {
    const int lane = tid() & 31;
    f32 key[16], sc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        sc[j] = sigmoid(logits[e]);
        key[j] = sc[j] + bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bk = key[0], bs = sc[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < 16; ++j)
            if (key[j] > bk) { bk = key[j]; bs = sc[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi, u32 os) {
            const f32 o = as_f32(ok);
            if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; bs = as_f32(os); }
        };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi), xmask<1>(as_u32(bs)));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi), xmask<2>(as_u32(bs)));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi), xmask<4>(as_u32(bs)));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi), xmask<8>(as_u32(bs)));
        merge(swap16(as_u32(bk)), swap16(bi), swap16(as_u32(bs)));
        ids[k] = bi;
        wts[k] = bs;
        sum += bs;
        if ((bi & 31) == (u32)lane) key[bi >> 5] = -__builtin_inff();
    }
    const f32 inv = ROUTED_SCALE / sum;
#pragma unroll
    for (int k = 0; k < KX; ++k) wts[k] *= inv;
}

// What the GPU tells the CPU about one MoE layer of one token (coherent host memory).
struct Mail { volatile u32 seq; u32 n_cold; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 lat[L]; };
// The same decision for the expert kernels (device memory).
struct Route { u32 n_cold; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };

// Picks the experts, looks each one up in the on-GPU residency table, and mails the CPU its share.
// One group per token; the mails of one layer lie 4096 bytes apart. In the two-rank layout `rank`/`np` mark the
// experts of the other rank NOT_OWNED: no slot, no mail, no CPU work — the peer computes them.
struct RouteArgs { const f32* logits; const f32* bias; const f32* lat; const i32* table; Route* route; u8* mail; u32 seq, batch; u32 rank, np; };
DEV void route_one(const RouteArgs& a, int t) {            // one wave
    const int lane = tid();
    const f32* lat = a.lat + t * L;
    Mail* mail = (Mail*)(a.mail + t * 4096);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX];
    topk10(a.logits + t * EXPERTS, a.bias, ids, wts);
    u32 cold = 0;
    i32 slots[KX];
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = ep_owned(ids[k], a.rank, a.np) ? a.table[ids[k]] : NOT_OWNED; cold += slots[k] < 0 && slots[k] != NOT_OWNED; }
    if (cold) {
        f32 v[L / 32];
#pragma unroll
        for (int i = 0; i < L / 32; ++i) v[i] = lat[lane + i * 32];
#pragma unroll
        for (int i = 0; i < L / 32; ++i) mail->lat[lane + i * 32] = v[i];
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
KERNEL WG(32) void d_route(RouteArgs a) { route_one(a, gid()); }
// d_router and d_route in one launch
struct PickArgs { RouterArgs r; RouteArgs e; Chain c; };
#define PICK(T) KERNEL WG(96) void d_pick_t##T(PickArgs a) {                                                           \
        const int g = gid();                                                                                           \
        if (g < 320) { router<T>(a.r); chain_done(a.c); return; }                                                      \
        chain_wait(a.c);                                                                                               \
        if (tid() < 32) route_one(a.e, g - 320); }
PER_T(PICK)

// ================================================================ MoE FFN, decode
// First layers of the shared expert and of every resident routed expert, side by side in one launch.
#ifdef ANY
#include "anyx.h"
#endif
struct FfnArgs {
    const u8* sw; const u8* ss; const f32* sx; f32* sy;    // shared expert
    const u8* arena; const Route* route; const f32* ex; f32* ey;
};
// Experts of token t: route[t], input ex + t * columns, output ey[t][expert][rows]. Every wave of a group has its own rows.
template <int T> DEV void ffn1(const FfnArgs& a) {
    const int g = gid();
    if (g < 1024) {
        DENSE(T, 32, 4, 3, true, a.sw, a.ss, a.sx, g, I, [&](int t, int r, f32 v) { a.sy[t * I + r] = v; });
        return;
    }
    const int unit = (g - 1024) * 3 + (tid() >> 5), e = unit / 64, t = e / KX, k = e % KX;
    if (t >= T) return;
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
#ifdef ANY
    x_rows(x_slot(a.arena, slot), x_kind(a.arena) & 63, a.ex + t * L, unit % 64, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#else
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 16, 1, true>(p, p + W_NIB, a.ex + t * L, unit % 64, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#endif
}
// Rows q * 128 .. + 128 of an expert's second layer, from the columns whose input is not zero: usually one in six. Each of the
// four waves takes a quarter of the columns. Waiting for memory is what takes long here, so 32 columns are fetched at a time,
// without a branch in between: the list ends with columns times zero.
DEV void columns(const u8* w, const f32* x, int q, f32* y) {
    constexpr int PART = I / 4;
    LDS f32 val[4][PART + 32]; LDS u32 col[4][PART + 32]; LDS f32 part[4][32][4];
    const int lane = tid() & 31, wave = tid() >> 5;
    const u8* wq = w + q * (I * 64);
    const u8* sq = w + W_NIB + q * (I / 32 * 128);
    int n = 0;
#pragma unroll 1
    for (int i = 0; i < PART; i += 16 * 32) {
        f32 v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = x[wave * PART + i + j * 32 + lane];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 m = __builtin_amdgcn_ballot_w32(v[j] != 0.0f);
            const int at = n + __builtin_amdgcn_mbcnt_lo(m, 0);
            if (v[j] != 0.0f) { val[wave][at] = v[j]; col[wave][at] = wave * PART + i + j * 32 + lane; }
            n += __builtin_popcount(m);
        }
    }
    val[wave][n + lane] = 0; col[wave][n + lane] = 0;
    f32 a[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int i = 0; i < n; i += 32) {
        const u32 cv = col[wave][i + lane], xv = as_u32(0.5f * val[wave][i + lane]);
        u32 b[32], s[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const u32 c = __builtin_amdgcn_readlane(cv, j);
            b[j] = *(const u16*)(wq + c * 64 + (u64)(u32)(lane * 2));
            s[j] = *(const u32*)(sq + (c >> 5) * 128 + (u64)(u32)(lane * 4));
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const f32 v = as_f32(__builtin_amdgcn_readlane(xv, j));
            const u32 d = (b[j] & 0x0F0Fu) | ((b[j] & 0xF0F0u) << 12), h = mx_hi(d, d << 4);
            const f16x2 p0 = pair_lo(h), p1 = pair_hi(h);
            a[0] += (f32)p0.x * (v * e8m0((u8)s[j])); a[1] += (f32)p0.y * (v * e8m0((u8)(s[j] >> 8)));
            a[2] += (f32)p1.x * (v * e8m0((u8)(s[j] >> 16))); a[3] += (f32)p1.y * (v * e8m0((u8)(s[j] >> 24)));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane][j] = a[j];
    barrier();
    if (wave != 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = (part[0][lane][j] + part[1][lane][j]) + (part[2][lane][j] + part[3][lane][j]);
    f32* o = y + q * 128 + lane * 2;
    o[0] = a[0]; o[1] = a[1]; o[64] = a[2]; o[65] = a[3];
}
template <int T> DEV void ffn2(const FfnArgs& a) {
    const int g = gid(), e = g / 6, t = e / KX, k = e % KX;
    if (t >= T) {                                          // the experts come first: their waves take longest
        DENSE(T, 32, 4, 4, false, a.sw, a.ss, a.sx, g - T * KX * 6, H, [&](int t, int r, f32 v) { a.sy[t * H + r] = v; });
        return;
    }
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
#ifdef ANY
    x_columns(x_slot(a.arena, slot) + x_size(x_kind(a.arena) & 63), x_kind(a.arena) >> 6, a.ex + e * I, g % 6, a.ey + e * L);
#else
    columns(a.arena + (u64)slot * SLOT_BYTES + W_NIB + W_SCL, a.ex + e * I, g % 6, a.ey + e * L);
#endif
}
#define FFN(T)                                                  \
    KERNEL WG(96) void d_ffn1_t##T(FfnArgs a) { ffn1<T>(a); }   \
    KERNEL WG(128) void d_ffn2_t##T(FfnArgs a) { ffn2<T>(a); }
PER_T(FFN)

// Sums the experts in rank order (no atomics: the same result every run). If some were cold, waits here, on the GPU,
// for the CPU's sum; nothing else in the pipeline ever waits for the host.
struct MergeArgs { const Route* route; const f32* part; const volatile u32* flag; const f32* cpu; const f32* norm; f32* out; u32 seq; f32 eps; };
// `stop` (in VRAM, or 0) gets `seq` as soon as the CPU's sum is there, for the groups that read ahead meanwhile.
DEV void merge(const MergeArgs& a, u32* stop) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5, t = gid();
    const Route* route = a.route + t;
    const f32* part = a.part + t * KX * L;
    const bool cold = route->n_cold != 0 && a.flag;       // the draft head has no flag: it goes on without its cold experts
    if (cold) {
        if (l == 0) {
            while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
            if (stop) __atomic_store_n(stop, a.seq, __ATOMIC_RELAXED);
        }
        barrier();
    }
    // Everything is loaded at once, also what an expert outside VRAM left from before, and then added only where it counts:
    // a branch around each load would make each wait for the one before.
    f32 v[3] = {0, 0, 0}, s = 0, w[KX], q[KX][3], nm[3];
    bool on[KX];
    if (cold)
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] = a.cpu[t * L + l + i * 256];
#pragma unroll
    for (int k = 0; k < KX; ++k) { on[k] = route->slots[k] >= 0; w[k] = route->wts[k]; }
#pragma unroll
    for (int k = 0; k < KX; ++k)
#pragma unroll
        for (int i = 0; i < 3; ++i) q[k][i] = part[k * L + l + i * 256];
#pragma unroll
    for (int i = 0; i < 3; ++i) nm[i] = a.norm[l + i * 256];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        f32 x = v[i];
#pragma unroll
        for (int k = 0; k < KX; ++k) { const f32 y = x + w[k] * q[k][i]; x = on[k] ? y : x; }
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = v[i] * s * nm[i];
}
KERNEL WG(256) void d_merge(MergeArgs a) { merge(a, 0); }

// ================================================================ Two-rank expert parallel, decode
// The routed sum split over two ranks. d_ep_sum writes this rank's weighted partial — the CPU's row for the cold experts
// plus the owned hot ones — into coherent host memory; d_flag then publishes it; d_ep_fin waits for the peer's partial
// and does the norm d_merge would have. `mine` and `peer` already point at this visit's slot; the seqs count MoE block
// visits, one per block on every rank in the same order. The two slots alternate, and an overwrite of a slot always
// trails the peer's read of it: this rank's sum(v+2) follows its fin(v+1), which followed the peer's flag(v+1), set
// after the peer's sum(v+1), which follows the peer's fin(v) in the peer's stream.
struct EpArgs {
    const Route* route; const f32* part;              // this rank's expert outputs (device memory)
    const volatile u32* flag; u32 seq;                // the CPU's reply: wait here when an expert was cold
    const f32* cpu;                                   // the CPU's row for them (coherent host memory)
    f32* mine; f32* peer;                             // the two partial sums (coherent host memory)
    const volatile u32* xflag; u32 xseq;              // the peer's exchange flag
    const f32* norm; f32* out; f32 eps;
};
DEV void ep_sum(const EpArgs& a, u32* stop) {
    const int l = tid(), t = gid();
    const Route* route = a.route + t;
    const f32* part = a.part + t * KX * L;
    const bool cold = route->n_cold != 0 && a.flag;
    if (cold) {
        if (l == 0) {
            while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
            if (stop) __atomic_store_n(stop, a.seq, __ATOMIC_RELAXED);
        }
        barrier();
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = cold ? a.cpu[t * L + r] : 0.0f;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (route->slots[k] >= 0) x += route->wts[k] * part[k * L + r]; // NOT_OWNED is negative: left out
        a.mine[t * L + r] = x;
        if (a.peer) a.peer[t * L + r] = x;
    }
}
KERNEL WG(256) void d_ep_sum(EpArgs a) { ep_sum(a, 0); }
DEV void ep_fin(const EpArgs& a, u32* stop) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5, t = gid();
    if (l == 0) {
        while ((i32)(host_load(a.xflag) - a.xseq) < 0) __builtin_amdgcn_s_sleep(1);
        if (stop) __atomic_store_n(stop, a.xseq, __ATOMIC_RELAXED);
    }
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); // every wave: gfx11 keeps lines of a reused inbox in its first-level caches
    f32 v[3], s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = a.mine[t * L + r] + a.peer[t * L + r];
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = v[i] * s * a.norm[l + i * 256];
}
KERNEL WG(256) void d_ep_fin(EpArgs a) { ep_fin(a, 0); }

// The shared expert of a two-rank pass: each card has half of its hidden units. First layer: this rank's half of the rows, as in ffn1.
struct ShareUp { GemvArgs p; u32 rank; };
#define SHARE_UP(T) KERNEL WG(96) void d_share_up_t##T(ShareUp a) {                                                    \
        DENSE(T, 32, 4, 3, true, a.p.w, a.p.s, a.p.x, gid() + a.rank * (I / 8), I, [&](int t, int r, f32 v) { a.p.y[(i64)t * I + r] = v; }); }
PER_T(SHARE_UP)
// Second layer, Q8_0 only: the columns of this rank's half, for all rows. Two waves share four rows, a group has eight. The sums go to
// `y` and into the peer's inbox, whose flag follows with the routed experts' (d_ep_sum).
template <int T> DEV void share_down(const u8* w, const u8* s, const f32* x, f32* y, f32* peer, int rank, int group) {
    LDS f32 part[2][8][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, half = wave & 1, pair = wave >> 1, blk = rank * (I / 64) + half * 32 + lane;
    constexpr int B = T <= 6 ? T : 4;                      // as in gemvt
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
        f32 xr[B][32];
#pragma unroll
        for (int t = 0; t < B; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32x4 v = ((const f32x4*)(x + (t0 + t < T ? t0 + t : T - 1) * I + blk * 32))[i];
                xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
            }
#pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const i64 at = (i64)(group * 8 + pair * 4 + r) * (I / 32) + blk;
            const u32x4* wp = (const u32x4*)(w + at * 32);
            const u32x4 w0 = wp[0], w1 = wp[1];
            const f32 sc = (f32)((const f16*)s)[at];
            f32 acc[B];
#pragma unroll
            for (int t = 0; t < B; ++t) acc[t] = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 q = i < 4 ? w0[i & 3] : w1[i & 3];
                const f32 q0 = (f32)(i32)(i8)q, q1 = (f32)(i32)(i8)(q >> 8), q2 = (f32)(i32)(i8)(q >> 16), q3 = (f32)((i32)q >> 24);
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const f32* xb = xr[t] + i * 4;
                    acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
                }
            }
#pragma unroll
            for (int t = 0; t < B; ++t) { const f32 v = lane_sum<32>(acc[t] * sc); if (lane == 0 && t0 + t < T) part[half][pair * 4 + r][t0 + t] = v; }
        }
    }
    barrier();
#pragma unroll
    for (int j = l; j < 8 * T; j += 128) {
        const int t = j % T, q = j / T;
        const f32 v = part[0][q][t] + part[1][q][t];
        const i64 to = (i64)t * H + group * 8 + q;
        y[to] = v; peer[to] = v;
    }
}
struct ShareDown { FfnArgs f; f32* peer; u32 rank; };
#ifdef ANY
#define SHARE_EXPERT(a, e, slot) x_columns(x_slot(a.arena, slot) + x_size(x_kind(a.arena) & 63), x_kind(a.arena) >> 6, a.ex + e * I, gid() % 6, a.ey + e * L)
#else
#define SHARE_EXPERT(a, e, slot) columns(a.arena + (u64)slot * SLOT_BYTES + W_NIB + W_SCL, a.ex + e * I, gid() % 6, a.ey + e * L)
#endif
template <int T> DEV void share_ffn2(const ShareDown& a) {
    const int g = gid(), e = g / 6, t = e / KX;
    if (t >= T) { share_down<T>(a.f.sw, a.f.ss, a.f.sx, a.f.sy, a.peer, a.rank, g - T * KX * 6); return; }
    const i32 slot = a.f.route[t].slots[e % KX];
    if (slot >= 0) SHARE_EXPERT(a.f, e, slot);
}
#define SHARE_DOWN(T) KERNEL WG(128) void d_share_down_t##T(ShareDown a) { share_ffn2<T>(a); }
PER_T(SHARE_DOWN)

// ================================================================ GDP (gated delta product), decode
// One workgroup per head does the whole block: conv + SiLU, three Householder-style delta updates of the 64 x 128
// state, the read-out and the gated norm. T tokens run one after another with the state in registers. The state after
// every token goes to its own ring entry, so dropping tokens (a stop, a wrong guess) costs nothing.
#define RING 9
struct GdpArgs {
    const f32* x; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm; f32* out;
    u8* st[RING]; u64 c_off, s_off; i32 ring, T; f32 eps;
};
#define GDP_NAME gdp(const GdpArgs& a)
#define GDP_HEAD gid()
#define GDP_FROM a.st[a.ring]
#define GDP_TO(t) a.st[(a.ring + 1 + t) % RING]
#include "gdp.h"
KERNEL WG(256) void d_gdp(GdpArgs a) { gdp(a); }
// A pass for several chats: the rows first[c] to first[c + 1] - 1 belong to chat c. `from`: a chat's state before its first row; `to`:
// where the state after each row goes. 24 groups per chat. The maths is the same, and so are the bits.
#define MOST_ROWS 8                                        // VT in graph.rs
struct Chats { i32 first[MOST_ROWS + 1], chats; u8* from[MOST_ROWS]; u8* to[MOST_ROWS]; };
struct GdpChatsArgs { GdpArgs g; Chats c; };
#define GDP_NAME gdp_of(const GdpArgs& a, const Chats& all, int who)
#define GDP_HEAD (gid() % HEADS)
#define GDP_FROM all.from[who]
#define GDP_TO(t) all.to[all.first[who] + t]
#include "gdp.h"
DEV void gdp_chats(const GdpArgs& g, const Chats& c) {
    const int who = gid() / HEADS, r0 = c.first[who];
    GdpArgs a = g;
    a.x += (i64)r0 * GDIM; a.out += (i64)r0 * HEADS * DV; a.T = c.first[who + 1] - r0;
    gdp_of(a, c, who);
}
KERNEL WG(256) void c_gdp(GdpChatsArgs a) { gdp_chats(a.g, a.c); }
// Two ranks: one rank's half of the heads. Outputs also go into the peer's inbox; the pass's last head to finish publishes them.
struct GdpSend { f32* peer; u64* count; volatile u32* flag; u32 seq, rank; };
#define GDP_NAME gdp_half(const GdpArgs& a, int head, const GdpSend* to)
#define GDP_HEAD head
#define GDP_FROM a.st[a.ring]
#define GDP_TO(t) a.st[(a.ring + 1 + t) % RING]
#define GDP_SEND
#include "gdp.h"
struct GdpHalfArgs { GdpArgs g; GdpSend to; };
KERNEL WG(256) void d_gdp_half(GdpHalfArgs a) { gdp_half(a.g, gid() + a.to.rank * (HEADS / 2), &a.to); }
// The peer's heads, from this card's inbox: one group per token.
struct GdpTake { const f32* inbox; f32* out; const volatile u32* flag; u32 seq, rank; };
KERNEL WG(256) void d_gdp_take(GdpTake a) {
    if (!tid()) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); // every wave: gfx11 keeps lines of a reused inbox in its first-level caches
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const i64 i = (i64)gid() * HEADS * DV + (1 - a.rank) * (HEADS / 2 * DV) + j * 256 + tid();
        a.out[i] = a.inbox[i];
    }
}

// 128 tokens x 128 rows per group; shape picked by measurement
#ifdef ANY
KERNEL WG(128) void p_gemm(GemmArgs a) { dense_any<false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act(GemmArgs a) { dense_any<true, 2, 2, 4, 4, 32>(a); }
#else
KERNEL WG(128) void p_gemm(GemmArgs a) { dense_gemm<Q8, false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act(GemmArgs a) { dense_gemm<Q8, true, 2, 2, 4, 4, 32>(a); }
// The kernels *_ahead give the same numbers as those without it: see `gemm_ahead`. `Module::get` prefers them.
#ifndef ANY
KERNEL WG(128) void p_gemm_ahead(GemmArgs a) { dense_gemm<Q8, false, 2, 2, 4, 4, 32, true>(a); }
KERNEL WG(128) void p_gemm_act_ahead(GemmArgs a) { dense_gemm<Q8, true, 2, 2, 4, 4, 32, true>(a); }
#endif
#endif

// Transform the decode layout into 128-row by 32-column Q8T tiles.
// Each entry copies one original Q8 block and its f16 scale without conversion.
struct GdpPack { const u32x4* w; const u16* s; u32x4* out; u16* scales; };
KERNEL WG(256) void p_gdp_pack(GdpPack a) {
    const u32 block = gid() * 256 + tid();
    const u32 row = block / (H / 32);
    if (row >= GDIM) return;
    const u32 dst = (row / 128) * (128 * (H / 32)) + (block % (H / 32)) * 128 + row % 128;
    a.out[2 * dst] = a.w[2 * block];
    a.out[2 * dst + 1] = a.w[2 * block + 1];
    a.scales[dst] = a.s[block];
}
KERNEL WG(128) void p_gdp_tiled(GemmArgs a) { dense_gemm<Q8T, false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gdp_tiled_ahead(GemmArgs a) { dense_gemm<Q8T, false, 2, 2, 4, 4, 32, true>(a); }

// Each of Q,K0,K1,K2 spans 3072 channels; V0,V1,V2 and gate span
// 1536 each. Keep the original strides and replicate the 96 scalar rows.
DEV int gdp_channel(int local, int rank) {
    if (local < 6144) return local + (local / 1536 + rank) * 1536;
    return 12288 + local - 6144 + ((local - 6144) / 768 + rank) * 768;
}
// Decode: the same rows with the arithmetic of d_gemv_3072, four per group.
struct GdpProjHalf { GemvArgs p; int rank; };
#define GDP_PROJ_HALF(T) KERNEL WG(96) void d_gdp_proj_half_t##T(GdpProjHalf a) {                                     \
        const int i = gid() * 4, r0 = i >= 9216 ? GALPHA + i - 9216 : gdp_channel(i, a.rank);                          \
        DENSE(T, 32, 4, 3, false, a.p.w, a.p.s, a.p.x, r0 / 4, GDIM, [&](int t, int r, f32 v) { a.p.y[(i64)t * GDIM + r] = v; }); \
    }
PER_T(GDP_PROJ_HALF)
// d_pick and the mixer's first projection in one launch. The projection needs nothing from the router. The choice of experts is long work for
// one wave per token, and the card would otherwise stand still for it. rank < 0: every row of the projection, else the half of d_gdp_proj_half.
struct PickProj { PickArgs k; GdpProjHalf j; };
#define PICK_PROJ(T) KERNEL WG(96) void d_pick_proj_t##T(PickProj a) {                                                 \
        const int g = gid();                                                                                           \
        if (g < 320) { router<T>(a.k.r); chain_done(a.k.c); return; }                                                  \
        if (g < 320 + T) { chain_wait(a.k.c); if (tid() < 32) route_one(a.k.e, g - 320); return; }                     \
        const int i = (g - 320 - T) * 4, r0 = a.j.rank < 0 ? i : i >= 9216 ? GALPHA + i - 9216 : gdp_channel(i, a.j.rank); \
        DENSE(T, 32, 4, 3, false, a.j.p.w, a.j.p.s, a.j.p.x, r0 / 4, a.j.p.rows, [&](int t, int r, f32 v) { a.j.p.y[(i64)t * a.j.p.rows + r] = v; }); \
    }
PER_T(PICK_PROJ)

// The same as d_merge, d_ep_sum and d_ep_fin, and while they wait (for the CPU, or for the other card), `groups` more groups read the weights
// of the next block's first projection (w, s), from the first row on. What they get done comes out of the Infinity Cache afterwards instead of
// VRAM. Nothing uses what they read. They end with the matrix, or one round after `stop` says that the wait is over.
// `rows` counts what this card will read: with rank >= 0 its half as d_gdp_proj_half takes it, else the whole matrix.
struct Ahead { const u8* w; const u8* s; u32* stop; i32 rows; u32 batch, groups; i32 rank; };
template <int N = 256> DEV void read_ahead(const Ahead& a, u32 seq, int g) {
    constexpr int ROWS = 16, LINE = 64, W = ROWS * H, S = ROWS * H / 32 * 2;   // a round: bytes of weights, bytes of scales
    static_assert(W == 3 * 256 * LINE && S <= 256 * LINE);
    static_assert(768 % ROWS == 0 && GALPHA % ROWS == 0);                      // a round never crosses from one shard to the next
    const int l = tid();
#pragma unroll 1
    for (int c = g; c < a.rows / ROWS; c += a.groups) {
        const int i = c * ROWS, r = a.rank < 0 ? i : i >= 9216 ? GALPHA + i - 9216 : gdp_channel(i, a.rank);
        // one word per line is enough. No volatile loads: on RDNA 3 they carry the bit that keeps a line out of the Infinity Cache
        const u8* w = a.w + (i64)r * H + l * LINE;
        u32 x = 0;
#pragma unroll
        for (int j = 0; j < 768 / N; ++j) x ^= *(const u32*)(w + j * N * LINE);
        if (l < S / LINE) x ^= *(const u32*)(a.s + (i64)r * (H / 32 * 2) + l * LINE);
        const u32 now = __atomic_load_n(a.stop, __ATOMIC_RELAXED);
        __asm__ volatile("" :: "v"(x));                    // else the compiler drops loads that nobody uses
        if ((i32)(now - seq) >= 0) return;
    }
}
DEV bool any_cold(const Route* route, u32 batch) {
    bool any = false;
    for (u32 t = 0; t < batch; ++t) any |= route[t].n_cold != 0;
    return any;
}
struct MergeAheadArgs { MergeArgs m; Ahead a; };
KERNEL WG(256) void d_merge_ahead(MergeAheadArgs a) {
    if (gid() < a.a.batch) merge(a.m, a.a.stop); else if (any_cold(a.m.route, a.a.batch)) read_ahead(a.a, a.m.seq, gid() - a.a.batch);
}
struct EpAheadArgs { EpArgs e; Ahead a; };
KERNEL WG(256) void d_ep_sum_ahead(EpAheadArgs a) {
    if (gid() < a.a.batch) ep_sum(a.e, a.a.stop); else if (any_cold(a.e.route, a.a.batch)) read_ahead(a.a, a.e.seq, gid() - a.a.batch);
}
KERNEL WG(256) void d_ep_fin_ahead(EpAheadArgs a) {
    if (gid() < a.a.batch) ep_fin(a.e, a.a.stop); else read_ahead(a.a, a.e.xseq, gid() - a.a.batch);
}
// d_ep_fin_ahead, and `H / 256` groups per token that add the peer's half of the shared expert to this card's.
struct EpShareArgs { EpArgs e; Ahead a; const f32* theirs; f32* sum; };
KERNEL WG(256) void d_ep_fin_share(EpShareArgs a) {
    const u32 g = gid(), add = a.a.batch * (H / 256);
    if (g < a.a.batch) { ep_fin(a.e, a.a.stop); return; }
    if (g >= a.a.batch + add) { read_ahead(a.a, a.e.xseq, g - a.a.batch - add); return; }
    if (!tid()) while ((i32)(host_load(a.e.xflag) - a.e.xseq) < 0) __builtin_amdgcn_s_sleep(1);
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    const u32 i = (g - a.a.batch) * 256 + tid();
    a.sum[i] += a.theirs[i];
}
// d_ep_sum_ahead that also tells the peer: the last token's group sets its flag.
struct EpSumFlag { EpArgs e; Ahead a; u32* count; volatile u32* flag; u32 v; };
KERNEL WG(256) void d_ep_sum_flag(EpSumFlag a) {
    if (gid() >= a.a.batch) { if (any_cold(a.e.route, a.a.batch)) read_ahead(a.a, a.e.seq, gid() - a.a.batch); return; }
    ep_sum(a.e, a.a.stop);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
    __builtin_amdgcn_s_barrier();
    if (tid() == 0 && __atomic_fetch_add(a.count, 1u, __ATOMIC_ACQ_REL) + 1 == a.a.batch) {
        __atomic_store_n(a.count, 0u, __ATOMIC_RELEASE);
        host_store(a.flag, a.v);
    }
}
// d_ep_fin_share and the projection back to the model's width in one launch, in groups of 96: per token one for the experts' sum and its
// norm and four for the shared expert, then the projection's, then those that read ahead.
struct FinUp { EpShareArgs s; GemvArgs up; Chain c; };
DEV void peer_wait(const EpArgs& e, u32* stop) {
    if (tid() == 0) {
        while ((i32)(host_load(e.xflag) - e.xseq) < 0) __builtin_amdgcn_s_sleep(1);
        if (stop) __atomic_store_n(stop, e.xseq, __ATOMIC_RELAXED);
    }
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}
template <int T> DEV void fin_up(const FinUp& a) {
    LDS f32 sums[3];
    const EpArgs& e = a.s.e;
    const int l = tid(), g = gid(), ups = T * 5, reads = ups + H / 16;
    if (g < T) {
        peer_wait(e, a.s.a.stop);
        f32 v[8], s = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int r = l + i * 96; v[i] = e.mine[g * L + r] + e.peer[g * L + r]; s += v[i] * v[i]; }
        s = lane_sum<32>(s);
        if ((l & 31) == 0) sums[l >> 5] = s;
        barrier();
        s = rsqrt((sums[0] + sums[1] + sums[2]) / L + e.eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int r = l + i * 96; e.out[g * L + r] = v[i] * s * e.norm[r]; }
        chain_done(a.c);
    } else if (g < ups) {
        peer_wait(e, 0);
        const int from = (g - T) * 768 + l;
        f32 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = a.s.sum[from + i * 96] + a.s.theirs[from + i * 96];
#pragma unroll
        for (int i = 0; i < 8; ++i) a.s.sum[from + i * 96] = v[i];
    } else if (g < reads) {
        chain_wait(a.c);
        DENSE(T, 8, 4, 3, false, a.up.w, a.up.s, a.up.x, g - ups, a.up.rows, [&](int t, int r, f32 v) { a.up.y[(i64)t * a.up.rows + r] = v; });
    } else read_ahead<96>(a.s.a, e.xseq, g - reads);
}
#define FIN_UP(T) KERNEL WG(96) void d_fin_up_t##T(FinUp a) { fin_up<T>(a); }
PER_T(FIN_UP)
// d_gdp_take and the linear attention's output projection in one launch.
struct TakeOut { GdpTake t; GemvArgs out; Chain c; };
template <int T> DEV void take_out(const TakeOut& a) {
    const int g = gid();
    if (g >= T) {
        chain_wait(a.c);
        DENSE(T, 16, 4, 3, false, a.out.w, a.out.s, a.out.x, g - T, a.out.rows, [&](int t, int r, f32 v) { a.out.y[(i64)t * a.out.rows + r] = v; });
        return;
    }
    if (!tid()) while ((i32)(host_load(a.t.flag) - a.t.seq) < 0) __builtin_amdgcn_s_sleep(1);
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    const i64 from = (i64)g * HEADS * DV + (1 - a.t.rank) * (HEADS / 2 * DV) + tid();
    f32 v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = a.t.inbox[from + j * 96];
#pragma unroll
    for (int j = 0; j < 8; ++j) a.t.out[from + j * 96] = v[j];
    chain_done(a.c);
}
#define TAKE_OUT(T) KERNEL WG(96) void d_take_out_t##T(TakeOut a) { take_out<T>(a); }
PER_T(TAKE_OUT)
struct GdpShard { GemmArgs proj; int rank; };
template<int F, bool AHEAD = false> DEV void gdp_shard(GdpShard a) {
    const auto& p = a.proj;
    const int i = (p.rows ? gid() : gidy()) * 128;
    const int r0 = i == 9216 ? GALPHA : gdp_channel(i, a.rank);
    const int t0 = (p.rows ? gidy() : gid()) * 128;
    LDS Tile<128,128,32> tile;
    Acc<4,4> acc;
    const auto xrow = [&](int t) { return p.x + (i64)(t0 + t) * H; };
#ifdef ANY
    if constexpr (F == Q8) gemm<ANYP,2,2,4,4,32>(tile, 0, 0, H, r0, GDIM, p.T - t0, xrow, acc, 0, any_tile(p.w, p.s, r0, 128));
    else
#endif
    if constexpr (AHEAD) gemm_ahead<F,2,2,4,4,32,true>(tile, p.w, p.s, H, r0, GDIM, p.T - t0, xrow, acc);
    else gemm<F,2,2,4,4,32>(tile, p.w, p.s, H, r0, GDIM, p.T - t0, xrow, acc);
    gemm_out<2,4,4>(acc, [&](int t, int r, f32 v) {
        if (t0 + t < p.T && r0 + r < GDIM) p.y[(i64)(t0 + t)*GDIM + r0 + r] = (f16)v;
    });
}
KERNEL WG(128) void p_gdp_half(GdpShard a) { gdp_shard<Q8>(a); }
KERNEL WG(128) void p_gdp_half_tiled(GdpShard a) { gdp_shard<Q8T>(a); }
KERNEL WG(128) void p_gdp_half_tiled_ahead(GdpShard a) { gdp_shard<Q8T, true>(a); }
#ifndef ANY
KERNEL WG(128) void p_gdp_half_ahead(GdpShard a) { gdp_shard<Q8, true>(a); }
#endif

// In 16-byte vectors: 96 per token, then (on the final pass) half
// the convolution history and the 12 contiguous recurrent head states.
struct GdpMail {
    u32x4 *o, *conv, *ssm, *mail;
    const volatile u32* flag;
    u32 seq, rank, outputs, count;
};
template<bool READ> DEV void gdp_mail(GdpMail a) {
    if constexpr (READ) {
        if (!tid()) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
        barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    }
    const u32 i = gid() * 256 + tid();
    if (i >= a.count) return;
    const u32 j = i - a.outputs, history = GCONV / 2 * 3 / 4;
    u32x4* p;
    if (i < a.outputs) p = a.o + i + (i / 96 + a.rank) * 96;
    else if (j < history) p = a.conv + gdp_channel(j / 3 * 4, a.rank) / 4 * 3 + j % 3;
    else p = a.ssm + a.rank * (12 * DK * DV / 4) + (j - history);
    if constexpr (READ) *p = a.mail[i];
    else a.mail[i] = *p;
}
KERNEL WG(256) void p_gdp_send(GdpMail a) { gdp_mail<false>(a); }
KERNEL WG(256) void p_gdp_recv(GdpMail a) { gdp_mail<true>(a); }

// Prompts split by rows: `count` pieces of 16 bytes to the peer's inbox, or out of the own one after its flag was seen.
struct RowsArgs { const u32x4* from; u32x4* to; u32 count; };
KERNEL WG(256) void p_rows(RowsArgs a) { const u32 i = gid() * 256 + tid(); if (i < a.count) a.to[i] = a.from[i]; }

struct SharedWait { const volatile u32* flag; u32 seq; };
KERNEL WG(1) void p_shared_wait(SharedWait a) {
    while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
}

// Dense TP: keep the down projection in FP32 until both halves have been
// summed. The residual path expects half for prompts and float for decode.
struct DensePartial { GemmArgs proj; f32* local; };
template <bool AHEAD> DEV void dense_partial(const DensePartial& args) {
    const auto& a = args.proj;
    LDS Tile<128, 128, 32> tile;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    Acc<4, 4> acc;
    const auto xrow = [&](int t) { return a.x + (i64)(t0 + t) * a.K; };
#ifdef ANY
    gemm<ANYP, 2, 2, 4, 4, 32>(tile, 0, 0, a.K, r0, a.N, a.T - t0, xrow, acc, 0, any_tile(a.w, a.s, r0, 128));
#else
    if constexpr (AHEAD) gemm_ahead<Q8, 2, 2, 4, 4, 32, true>(tile, a.w, a.s, a.K, r0, a.N, a.T - t0, xrow, acc);
    else gemm<Q8, 2, 2, 4, 4, 32>(tile, a.w, a.s, a.K, r0, a.N, a.T - t0, xrow, acc);
#endif
    gemm_out<2, 4, 4>(acc, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) {
            const i64 i = (i64)(t0 + t) * a.N + r0 + r;
            ((f32*)a.y)[i] = v;
            args.local[i] = v;
        }
    });
}
KERNEL WG(128) void p_dense_partial(DensePartial a) { dense_partial<false>(a); }
#ifndef ANY
KERNEL WG(128) void p_dense_partial_ahead(DensePartial a) { dense_partial<true>(a); }
#endif
struct DenseSumArgs {
    const f32* local; const f32* peer; const volatile u32* flag; void* out;
    u32 seq, prompt;
};
KERNEL WG(256) void d_dense_sum(DenseSumArgs a) {
    if (!tid()) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); // every wave: gfx11 keeps lines of a reused inbox in its first-level caches
    const u32 i = gid() * 256 + tid();
    const f32 sum = a.local[i] + a.peer[i];
    if (a.prompt) ((f16*)a.out)[i] = (f16)sum;
    else ((f32*)a.out)[i] = sum;
}

struct GateArgs { const f16* gate; const f16* x; f32* y; i32 T; f32 unit; }; // unit: as in RouterArgs
// Eight waves with 4 x 2 blocks each: two sums of 4 x 4 would not fit into a wave's registers, and what the compiler then keeps in memory
// made this take four times as long.
template <bool AHEAD> DEV void gate_rows(GateArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gidy() * 128, r0 = gid() * 128;
    auto xr = [&](int t) { return a.x + (i64)(t0 + t) * H; };
    Acc<4, 2> hi, lo;
    const u8 *w = (const u8*)a.gate, *w2 = (const u8*)(a.gate + EXPERTS * H);
    if constexpr (AHEAD) {
        gemm_ahead<F16P, 2, 4, 4, 2, 32, true>(m, w, 0, H, r0, EXPERTS, a.T - t0, xr, hi);
        if (a.unit == 0) gemm_ahead<F16P, 2, 4, 4, 2, 32, true>(m, w2, 0, H, r0, EXPERTS, a.T - t0, xr, lo);
    } else {
        gemm<F16P, 2, 4, 4, 2, 32>(m, w, 0, H, r0, EXPERTS, a.T - t0, xr, hi);
        if (a.unit == 0) gemm<F16P, 2, 4, 4, 2, 32>(m, w2, 0, H, r0, EXPERTS, a.T - t0, xr, lo);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) hi.c[j][i] = a.unit == 0 ? hi.c[j][i] + lo.c[j][i] * (1.0f / 4096.0f) : hi.c[j][i] * a.unit;
    gemm_out<2>(hi, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * EXPERTS + r0 + r] = v; });
}
KERNEL WG(256) void p_gate(GateArgs a) { gate_rows<false>(a); }
KERNEL WG(256) void p_gate_ahead(GateArgs a) { gate_rows<true>(a); }

struct PRouteArgs { const f32* logits; const f32* bias; u32* ids; f32* wts; };
KERNEL WG(32) void p_route(PRouteArgs a) {
    const int t = gid(), lane = tid();
    u32 ids[KX]; f32 wts[KX];
    topk10(a.logits + (i64)t * EXPERTS, a.bias, ids, wts);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < KX; ++k) { a.ids[t * KX + k] = ids[k]; a.wts[t * KX + k] = wts[k]; }
}

#define FEW_ROWS (!RDNA2)                   // most groups are not full: see gemm.h
// Routed experts in prefill: up to 64 tokens of one expert per group. task = token * 10 + rank.
struct Group { const u8* expert; u32 off; u32 cnt; };
struct ExpertArgs {
    const Group* groups; const u32* tasks; const f16* lat; f16* inter; f32* part;
#ifdef ANY
    i32 kind;                                              // see anyx.h
#endif
};
KERNEL WG(128) void p_expert1(ExpertArgs a) {
    LDS Tile<64, 256, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#ifdef ANY
    x_expert1<1>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#else
    gemm<MX4, 1, 4, 4, 4, 32, false, FEW_ROWS>(m, g.expert, g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#endif
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
KERNEL WG(128) void p_expert2(ExpertArgs a) {
    LDS Tile<64, 256, 64> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#ifdef ANY
    x_expert2<1>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#else
    const u8* w = g.expert + W_NIB + W_SCL;
    gemm<MX4C, 1, 4, 4, 4, 64, false, FEW_ROWS>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#endif
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}

// The same for up to 128 tokens: twice as many share each read and unpacking of the weights. The numbers come out the same.
KERNEL WG(256) void p_expert1_wide(ExpertArgs a) {
    LDS Tile<128, 256, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#ifdef ANY
    x_expert1<2>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#else
    gemm<MX4, 2, 4, 4, 4, 32, false, FEW_ROWS>(m, g.expert, g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#endif
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
// gfx1100: retain 128 tokens and eight waves, halve the output rows
// per wave to reduce accumulator pressure without changing the K loop.
template<bool SWIZZLE> DEV void expert_up256(ExpertArgs a) {
    LDS Tile<128, 128, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 128;
    Acc<4, 2> c;
    gemm<MX4, 2, 4, 4, 2, 32, SWIZZLE, FEW_ROWS>(m, g.expert, g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
KERNEL WG(256) void p_up256(ExpertArgs a) { expert_up256<false>(a); }
KERNEL WG(256) void p_up256_lds(ExpertArgs a) { expert_up256<true>(a); }
KERNEL WG(256) void p_expert2_wide(ExpertArgs a) {
    LDS Tile<128, 256, 64> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#ifdef ANY
    x_expert2<2>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#else
    const u8* w = g.expert + W_NIB + W_SCL;
    gemm<MX4C, 2, 4, 4, 4, 64, false, FEW_ROWS>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#endif
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}
#ifndef ANY
KERNEL WG(256) void p_expert2_wide_ahead(ExpertArgs a) {
    LDS Tile<128, 256, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
    const u8* w = g.expert + W_NIB + W_SCL;
    gemm_ahead<MX4C, 2, 4, 4, 4, 32, true, FEW_ROWS>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}
#endif


// on_gpu[task] = 1 where `part` holds a GPU result; the CPU's experts are already summed per token in `cpu`.
struct PMergeArgs { const f32* wts; const u8* on_gpu; const f32* part; const f32* cpu; const f32* norm; f16* out; f32 eps; };
KERNEL WG(256) void p_merge(PMergeArgs a) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5;
    const i64 t = gid();
    f32 v[3] = {0, 0, 0}, s = 0;
    // Only a token that the CPU did something for has a row to fetch over PCIe; that of any other would be zeros.
    bool all = true;
#pragma unroll
    for (int k = 0; k < KX; ++k) all &= a.on_gpu[t * KX + k] != 0;
    if (a.cpu && !all) {
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] = a.cpu[t * L + l + i * 256];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = v[i];
#pragma unroll
        for (int k = 0; k < KX; ++k) if (a.on_gpu[t * KX + k]) x += a.wts[t * KX + k] * a.part[(t * KX + k) * L + r];
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = (f16)(v[i] * s * a.norm[l + i * 256]);
}

// The same split for a chunk of the prompt. `on_gpu` marks each pair: 1 an owned expert the GPU computed, 0 one the
// CPU took (its row is in `cpu`), 2 one the other rank owns — that pair's `part` row is stale and its weight is in
// the peer's partial, so only `== 1` pairs are summed here. As in decode: no GPU-side wait for the CPU, the host's
// `experts` has the rows ready before these launch.
struct PEpArgs {
    const f32* wts; const u8* on_gpu; const f32* part; const f32* cpu;
    f32* mine; f32* peer; // sum: publish and local copy; fin: local and peer
    const volatile u32* xflag; u32 xseq;              // the peer's exchange flag
    const f32* norm; f16* out; f32 eps;
};
KERNEL WG(256) void p_ep_sum(PEpArgs a) {
    const int l = tid();
    const i64 t = gid();
    f32 v[3] = {0, 0, 0};
    // Only a token that the CPU did something for has a row to fetch over PCIe; a 2 (the peer's) is not one.
    bool all = true;
#pragma unroll
    for (int k = 0; k < KX; ++k) all &= a.on_gpu[t * KX + k] != 0;
    if (a.cpu && !all) {
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] = a.cpu[t * L + l + i * 256];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = v[i];
#pragma unroll
        for (int k = 0; k < KX; ++k) if (a.on_gpu[t * KX + k] == 1) x += a.wts[t * KX + k] * a.part[(t * KX + k) * L + r];
        if (a.mine) a.mine[t * L + r] = x; // a prompt split by rows sends the peer's rows itself
        // The mixer has consumed xa; reuse it for our local FP32 partial.
        // Only the peer needs to read across PCIe.
        a.peer[t * L + r] = x;
    }
}
KERNEL WG(256) void p_ep_fin(PEpArgs a) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5;
    const i64 t = gid();
    if (l == 0) while ((i32)(host_load(a.xflag) - a.xseq) < 0) __builtin_amdgcn_s_sleep(1);
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); // `peer` may be a reused inbox in VRAM
    f32 v[3], s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = a.mine[t * L + r] + a.peer[t * L + r];
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = (f16)(v[i] * s * a.norm[l + i * 256]);
}

// ================================================================ GDP, prefill
struct PGdpArgs {
    const f16* x; f16* c; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm;
    const f32* conv_in; f32* conv_out; const f32* ssm_in; f32* ssm_out; f16* o; i32 T; f32 eps; f16* prep;
    i32 shard; // 0: full; 1,2: first/second half
};
// Causal 4-tap convolution + SiLU, all tokens in parallel, CONV_T in a group: a token needs the three before it, which are then
// fetched once and not four times. The last token's group writes the new conv state.
#define CONV_T 8
KERNEL WG(256) void p_conv(PGdpArgs a) {
    const int local = gid() * 256 + tid(), t0 = gidy() * CONV_T;
    const int ch = a.shard ? gdp_channel(local, a.shard - 1) : local;
    f32 w[4], x[CONV_T + 3];                               // x[i]: token t0 - 3 + i
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = a.conv[ch * 4 + i];
#pragma unroll
    for (int i = 0; i < 3; ++i) x[i] = t0 > 0 ? (f32)a.x[(i64)(t0 - 3 + i) * GDIM + ch] : a.conv_in[ch * 3 + i];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) x[3 + i] = (f32)a.x[(i64)(t0 + i < a.T ? t0 + i : a.T - 1) * GDIM + ch];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) {
        const int t = t0 + i;
        const f32 x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        if (t < a.T) a.c[(i64)t * GCONV + ch] = (f16)silu(x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3]);
        if (t == a.T - 1) { f32* d = a.conv_out + ch * 3; d[0] = x1; d[1] = x2; d[2] = x3; }
    }
}
// The recurrence itself: one wave owns 4 of a head's 64 state rows and walks the tokens in order.
KERNEL WG(32) void p_gdp(PGdpArgs a) {
    const int h = gid(), v0 = gidy() * 4, lane = tid();
    const i64 base = ((i64)h * DV + v0) * DK + lane * 4;
    f32x4 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = *(const f32x4*)(a.ssm_in + base + r * DK);
    const f32 an = a.a_neg[h], db = a.dt_bias[h];
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f16* x = a.x + (i64)t * GDIM;
        const f16* c = a.c + (i64)t * GCONV;
        const f32 decay = __ocml_exp_f32(an * softplus((f32)x[GALPHA + h] + db));
#pragma unroll
        for (int r = 0; r < 4; ++r) s[r] *= decay;
#pragma unroll
        for (int u = 0; u < HH; ++u) {
            const f16x4 kr = *(const f16x4*)(c + GK + (u * HEADS + h) * DK + lane * 4);
            const f16x4 vr = *(const f16x4*)(c + GV + (u * HEADS + h) * DV + v0);
            f32x4 k = {(f32)kr.x, (f32)kr.y, (f32)kr.z, (f32)kr.w};
            k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
            const f32 beta = sigmoid((f32)x[GBETA + u * HEADS + h]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * (((f32)vr[r] - mem) * beta);
            }
        }
        const f16x4 qr = *(const f16x4*)(c + GQ + h * DK + lane * 4);
        f32x4 q = {(f32)qr.x, (f32)qr.y, (f32)qr.z, (f32)qr.w};
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f;
        f16x4 y;
#pragma unroll
        for (int r = 0; r < 4; ++r) y[r] = (f16)lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
        if (lane == 0) *(f16x4*)(a.o + ((i64)t * HEADS + h) * DV + v0) = y;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) *(f32x4*)(a.ssm_out + base + r * DK) = s[r];
}
// ---------------------------------------------------------------- the same on the matrix units, 16 tokens (48 updates) at a time
// Update m = 3 * token + u. With g the sum of the log decays from the block's start, S the state before the block (value x key), k and
// q normalized:  A[m][i] = beta_m e^(g_m - g_i) k_m.k_i  (i < m),   P[t][i] = e^(g_t - g_i) q_t.k_i  (i <= 3t + 2),
//   T = (1 + A)^-1 diag(beta),  Y = v - e^g (S k),  updates D = T Y,  outputs = e^g (S q) + (P T) Y,  S' = e^g15 S + (e^(g15 - g) D)^T k
// which is the update by update recurrence written out; as in qwen4.cpp (p_gdn_blocks, p_gdn_scan), where the choices are explained.
// T and P T of all blocks come from p_gdp_blocks: per head in f16 the tiles [T (0,0) (1,0) (1,1) (2,0) (2,1) (2,2), P T 0 1 2][hi, lo]
// [row][column], then in f32 e^g / |k| of the 48 updates, e^g / |q| of the 16 tokens, e^g15. Powers of two keep both halves of
// a number inside f16: state and Y times GS (room up to 1023; the largest seen is 23), T / |k| times GT, P T times GP.
#define GS 64.0f
#define GT 32.0f
#define GP 256.0f
#define GB_HEAD 4768                                       // f16 per head and block; the engine knows this number too
#define GB (HEADS * GB_HEAD)
#define GB_S 4608
KERNEL WG(64) void p_gdp_blocks(PGdpArgs a) {
    LDS f32 A[48][48], P[16][48], nks[48], nqs[16], ga[16], be[48], g[16];
    const int h = gid() + (a.shard == 2 ? 12 : 0), ch = gidy(), l = tid(), n = l & 31, w = l >> 5, r = n & 15, t0 = ch * 16;
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };         // past the end: beta = 0, decay 1, any finite numbers
    f16* out = (f16*)a.prep + (i64)ch * GB + h * GB_HEAD;
    const f16* kr[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) { const int m = p * 16 + r; kr[p] = a.c + (i64)token(t0 + m / 3) * GCONV + GK + (m % 3 * HEADS + h) * DK + fa_col(n, 0); }
    const f16* qr = a.c + (i64)token(t0 + r) * GCONV + GQ + h * DK + fa_col(n, 0);
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    // wave 0: k k tiles (0,0) (1,0) (1,1), q k tiles 0 and 1; wave 1: k k tiles (2,0) (2,1) (2,2), q k tile 2
    f32x8 x0 = zero, x1 = zero, x2 = zero, y0 = zero, y1 = zero;
    f32 n0 = 0, n1 = 0, nq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Operand k0 = *(const Operand*)(kr[0] + j * 16), k1 = *(const Operand*)(kr[1] + j * 16), qo = *(const Operand*)(qr + j * 16);
        if (w == 0) {
            x0 = mmul(k0, k0, x0); x1 = mmul(k1, k0, x1); x2 = mmul(k1, k1, x2);
            y0 = mmul(qo, k0, y0); y1 = mmul(qo, k1, y1);
#pragma unroll
            for (int e = 0; e < FA_OP; ++e) { n0 += (f32)k0[e] * (f32)k0[e]; n1 += (f32)k1[e] * (f32)k1[e]; }
        } else {
            const Operand k2 = *(const Operand*)(kr[2] + j * 16);
            x0 = mmul(k2, k0, x0); x1 = mmul(k2, k1, x1); x2 = mmul(k2, k2, x2);
            y0 = mmul(qo, k2, y0);
#pragma unroll
            for (int e = 0; e < FA_OP; ++e) { n0 += (f32)k2[e] * (f32)k2[e]; nq += (f32)qo[e] * (f32)qo[e]; }
        }
    }
#if RDNA4
    n0 += as_f32(swap16(as_u32(n0))); n1 += as_f32(swap16(as_u32(n1))); nq += as_f32(swap16(as_u32(nq)));
#endif
    if (n < 16) {
        nks[(w == 0 ? 0 : 32) + r] = rsqrt(n0 + 1e-6f);
        if (w == 0) nks[16 + r] = rsqrt(n1 + 1e-6f);
        else {
            nqs[r] = rsqrt(nq + 1e-6f) * 0.08838834764831845f;         // 1/sqrt(128)
            const f16* x = a.x + (i64)token(t0 + r) * GDIM;
            ga[r] = t0 + r < a.T ? a.a_neg[h] * softplus((f32)x[GALPHA + h] + a.dt_bias[h]) : 0.0f;
        }
    }
    if (l < 48) be[l] = t0 + l / 3 < a.T ? sigmoid((f32)(a.x + (i64)token(t0 + l / 3) * GDIM)[GBETA + l % 3 * HEADS + h]) : 0.0f;
    barrier();
    if (l < 16) {
        f32 sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) if (i <= l) sum += ga[i];
        g[l] = sum;
    }
    barrier();
    // tile (p, q) of A and tile q of P from the products: component i is row fa_row(n, i), the lane is column r
    auto put_a = [&](int p, int q, f32x8 x) {
        const int i = q * 16 + r;
        const f32 ni = nks[i];
        const f32 gc = g[i / 3];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = p * 16 + fa_row(n, e);
            const f32 gm = g[m / 3];
            A[m][i] = i < m ? be[m] * __ocml_exp_f32(gm - gc) * ni * nks[m] * x[e] : 0.0f;
        }
    };
    auto put_p = [&](int q, f32x8 x) {
        const int i = q * 16 + r;
        const f32 ni = nks[i];
        const f32 gc = g[i / 3];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = fa_row(n, e);
            const f32 gt = g[t];
            P[t][i] = i <= 3 * t + 2 ? __ocml_exp_f32(gt - gc) * ni * nqs[t] * x[e] : 0.0f;
        }
    };
    if (w == 0) { put_a(0, 0, x0); put_a(1, 0, x1); put_a(1, 1, x2); put_p(0, y0); put_p(1, y1); }
    else { put_a(2, 0, x0); put_a(2, 1, x1); put_a(2, 2, x2); put_p(2, y0); }
    barrier();
    f32* s = (f32*)(out + GB_S);
    if (l < 48) {                                          // thread l: column l of T and of P T
        const int q = l >> 4, c = l & 15;
        f32 x[48];
#pragma unroll
        for (int m = 0; m < 48; ++m) {
            f32 v = m == l ? be[l] : 0.0f;
#pragma unroll
            for (int i = 0; i < m; ++i) v -= A[m][i] * x[i];           // x[i] is 0 above the diagonal
            x[m] = v;
            const f32 y = v * __ocml_exp_f32(g[15] - g[m / 3]) * (nks[m] * GT);
            const int p = m >> 4;
            if (q <= p) {
                f16* o = out + (p * (p + 1) / 2 + q) * 512 + (m & 15) * 16 + c;
                const f16 hi = (f16)y;
                o[0] = hi; o[256] = (f16)(y - (f32)hi);
            }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            f32 y = 0;
#pragma unroll
            for (int i = 0; i < 3 * t + 3; ++i) y += P[t][i] * x[i];
            y *= GP;
            f16* o = out + (6 + q) * 512 + t * 16 + c;
            const f16 hi = (f16)y;
            o[0] = hi; o[256] = (f16)(y - (f32)hi);
        }
        s[l] = __ocml_exp_f32(g[l / 3]) * nks[l];
    } else {
        s[l] = __ocml_exp_f32(g[l - 48]) * nqs[l - 48] * GP;
        if (l == 48) s[64] = __ocml_exp_f32(g[15]);
    }
}
// One group: 16 rows (values) of a head's state; each of its 4 waves holds 32 of the 128 columns (keys). The waves add up their shares of
// S k and S q through LDS, three of them work out D and the outputs, then every wave updates its columns. Rows of a.o up to the
// next multiple of 16 tokens are written.
KERNEL WG(128) void p_gdp_scan(PGdpArgs a) {
    LDS f32 ex[4][4][32][8];                               // [wave][S k of updates 0-15, 16-31, 32-47, S q][lane][component]
    LDS f16 kt[4][2][3][256];                              // [wave][16 of its columns][16 updates][key column][update]
    LDS f16 vs[3][256];                                    // [16 updates][update][row]
    LDS f16 ds[3][2][256];                                 // [16 updates][hi, lo][row][update]
    const int h = gid() + (a.shard == 2 ? 12 : 0), l = tid(), w = l >> 5, n = l & 31, r = n & 15, row = gidy() * 16 + r, blocks = (a.T + 15) / 16;
    const bool first = RDNA4 || n < 16;                    // RDNA 3: both halves of a wave hold the same operands, the first one writes
    const i64 base = ((i64)h * DV + row) * DK + w * 32;
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 s[2];                                            // the state times GS
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) s[j][i] = a.ssm_in[base + j * 16 + fa_row(n, i)] * GS;
    Operand k[3][2], q[2], v[3];
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
    auto fetch = [&](int ch) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int m = p * 16 + r, u = m % 3 * HEADS + h;
            const f16* c = a.c + (i64)token(ch * 16 + m / 3) * GCONV + fa_col(n, 0);
#pragma unroll
            for (int j = 0; j < 2; ++j) k[p][j] = *(const Operand*)(c + GK + u * DK + w * 32 + j * 16);
            if (w == p) v[p] = *(const Operand*)(c + GV + u * DV + gidy() * 16);
        }
        const f16* c = a.c + (i64)token(ch * 16 + r) * GCONV + GQ + h * DK + w * 32 + fa_col(n, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) q[j] = *(const Operand*)(c + j * 16);
    };
    fetch(0);
#pragma unroll 1
    for (int ch = 0; ch < blocks; ++ch) {
        const f16* b = (const f16*)a.prep + (i64)ch * GB + h * GB_HEAD;
        const f32* sc = (const f32*)(b + GB_S);
        const f16* mp = b + r * 16 + fa_col(n, 0);
        auto tile = [&](int i, int lo) { return *(const Operand*)(mp + i * 512 + lo * 256); };
        const f32 decay = sc[64];
        // S k and S q over this wave's columns; keys and values for later
        f32x8 x[3] = {zero, zero, zero}, y = zero;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Operand hi, lo;
            halves(s[j], hi, lo);
#pragma unroll
            for (int p = 0; p < 3; ++p) x[p] += mmul(k[p][j], hi, mmul(k[p][j], lo, zero));
            y += mmul(q[j], hi, mmul(q[j], lo, zero));
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int e = 0; e < 8; ++e) kt[w][j][p][fa_row(n, e) * 16 + r] = fa_own(k[p][j], e);
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            *(f32x8*)ex[w][p][n] = x[p];
            if (w == p && first) *(Operand*)(vs[p] + r * 16 + fa_col(n, 0)) = v[p];
        }
        *(f32x8*)ex[w][3][n] = y;
        barrier();
        auto shares = [&](int p) { return ((*(const f32x8*)ex[0][p][n] + *(const f32x8*)ex[1][p][n]) + *(const f32x8*)ex[2][p][n]) + *(const f32x8*)ex[3][p][n]; };
        if (w < 3) {
            Operand yh[3], yl[3];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                if (w == 0 && p == 2) break;
                f32x8 t = shares(p);
#pragma unroll
                for (int i = 0; i < 8; ++i) { const int m = fa_row(n, i); t[i] = (f32)vs[p][m * 16 + r] * GS - t[i] * sc[p * 16 + m]; }
                halves(t, yh[p], yl[p]);
            }
            // tile `at` times Y's tile p, small parts first
            auto add = [&](int at, int p, f32x8 d) { return mmul(tile(at, 0), yh[p], mmul(tile(at, 0), yl[p], mmul(tile(at, 1), yh[p], d))); };
            auto keep = [&](int p, f32x8 d) {
                Operand hi, lo;
                d *= 1.0f / GT;
                halves(d, hi, lo);
                if (first) { *(Operand*)(ds[p][0] + r * 16 + fa_col(n, 0)) = hi; *(Operand*)(ds[p][1] + r * 16 + fa_col(n, 0)) = lo; }
            };
            if (w == 0) { keep(0, add(0, 0, zero)); keep(1, add(2, 1, add(1, 0, zero))); }
            else if (w == 1) keep(2, add(5, 2, add(4, 1, add(3, 0, zero))));
            else {
                f32x8 o = shares(3);
#pragma unroll
                for (int i = 0; i < 8; ++i) o[i] *= sc[48 + fa_row(n, i)];
                o = add(8, 2, add(7, 1, add(6, 0, o)));
#pragma unroll
                for (int i = 0; i < 8; ++i) a.o[(i64)(ch * 16 + fa_row(n, i)) * (HEADS * DV) + h * DV + row] = (f16)(o[i] * (1.0f / (GS * GP)));
            }
        }
        fetch(ch + 1 < blocks ? ch + 1 : ch);              // their wait overlaps the rest of this block
        barrier();
        Operand dh[3], dl[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) { dh[p] = *(const Operand*)(ds[p][0] + r * 16 + fa_col(n, 0)); dl[p] = *(const Operand*)(ds[p][1] + r * 16 + fa_col(n, 0)); }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            f32x8 u = zero;
#pragma unroll
            for (int p = 0; p < 3; ++p) { const Operand c = *(const Operand*)(kt[w][j][p] + r * 16 + fa_col(n, 0)); u = mmul(c, dh[p], mmul(c, dl[p], u)); }
#pragma unroll
            for (int i = 0; i < 8; ++i) s[j][i] = __builtin_fmaf(s[j][i], decay, u[i]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.ssm_out[base + j * 16 + fa_row(n, i)] = s[j][i] * (1.0f / GS);
}
// The recurrence in f64, rounded once: only for measuring how far the fast kernels are from it (PYROCLAST_PROMPT=exact); slow.
// One wave: one row of a head's state. The state is handed on as f32.
KERNEL WG(32) void p_gdp_exact(PGdpArgs a) {
    const int h = gid(), row = gidy(), l = tid();
    const i64 base = ((i64)h * DV + row) * DK + l * 4;
    auto sum = [&](const double* v) {
        LDS double all[32];
        all[l] = v[0] + v[1] + v[2] + v[3];
        barrier();
        double s = 0;
        for (int i = 0; i < 32; ++i) s += all[i];
        barrier();
        return s;
    };
    auto unit = [&](const f16* p, double by, double* v) {
        double q[4];
        for (int i = 0; i < 4; ++i) { v[i] = (double)(f32)p[l * 4 + i]; q[i] = v[i] * v[i]; }
        const double n = by / __builtin_sqrt(sum(q) + 1e-6);
        for (int i = 0; i < 4; ++i) v[i] *= n;
    };
    double s[4], v[4], m[4];
    for (int i = 0; i < 4; ++i) s[i] = a.ssm_in[base + i];
    for (int t = 0; t < a.T; ++t) {
        const f16* x = a.x + (i64)t * GDIM;
        const f16* c = a.c + (i64)t * GCONV;
        const double z = (double)(f32)x[GALPHA + h] + (double)a.dt_bias[h];
        // ln(1 + e^z) through its slope at the f32 value: exact enough without a log in f64
        const f32 y0 = softplus((f32)z);
        const double ey = __ocml_exp_f64((double)y0), sp = (double)y0 + (1.0 + __ocml_exp_f64(z) - ey) / ey;
        const double decay = __ocml_exp_f64((double)a.a_neg[h] * sp);
        for (int i = 0; i < 4; ++i) s[i] *= decay;
        for (int u = 0; u < HH; ++u) {
            unit(c + GK + (u * HEADS + h) * DK, 1.0, v);
            const double beta = 1.0 / (1.0 + __ocml_exp_f64(-(double)(f32)x[GBETA + u * HEADS + h]));
            for (int i = 0; i < 4; ++i) m[i] = s[i] * v[i];
            const double d = ((double)(f32)c[GV + (u * HEADS + h) * DV + row] - sum(m)) * beta;
            for (int i = 0; i < 4; ++i) s[i] += v[i] * d;
        }
        unit(c + GQ + h * DK, 0.08838834764831844055, v);
        for (int i = 0; i < 4; ++i) m[i] = s[i] * v[i];
        const double o = sum(m);
        if (l == 0) a.o[((i64)t * HEADS + h) * DV + row] = (f16)o;
    }
    for (int i = 0; i < 4; ++i) a.ssm_out[base + i] = (f32)s[i];
}
// Gated per-head norm, in place on o.
KERNEL WG(32) void p_gdp_norm(PGdpArgs a) {
    const int h = gid() + (a.shard == 2 ? 12 : 0), t = gidy(), lane = tid(), d0 = h * DV + lane * 2;
    const f16* x = a.x + (i64)t * GDIM + GGATE + d0;
    f16* o = a.o + (i64)t * HEADS * DV + d0;
    const f32 g0 = (f32)o[0] * silu((f32)x[0]), g1 = (f32)o[1] * silu((f32)x[1]);
    const f32 n = rsqrt(lane_sum<32>(g0 * g0 + g1 * g1) / DV + a.eps);
    o[0] = (f16)(g0 * n * a.norm[d0]);
    o[1] = (f16)(g1 * n * a.norm[d0 + 1]);
}

// ================================================================ DSA attention
#include "kvnemo.h"
DEV KvEl* kv_block(u8* end, int layer, u32 pos) { return (KvEl*)(end - ((pos / KV_POS) + 1) * KV_BLOCK + (u64)layer * KV_LAYER); }
DEV KvEl* kv_k(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + (pos % KV_POS) * KV_ROW; }
DEV KvEl* kv_v(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * KV_ROW + (pos % KV_POS) * KV_ROW; }
DEV f16* kv_i(u8* end, int layer, u32 pos) { return (f16*)(kv_block(end, layer, pos) + KV_POS * 2 * KV_ROW) + (pos % KV_POS) * ID; }

struct AttnArgs {
    const void* x;                                         // fused projection, or the block input for a_idxq
    u8* kv; f32* q; f32* iw; const f32* nw; const f32* nb; void* y;
    f32* score; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;             // pos = position of the first token of this batch
};
DEV int keys_of(const AttnArgs& a, int t) { const int n = a.pos + t + 1; return n < TOPN ? n : TOPN; }
// The same for the rows of several chats. A row that sees no more than TOPN positions has no list.
struct AttnChatsArgs { AttnArgs a; u8* kv[MOST_ROWS]; i32 pos[MOST_ROWS]; };
DEV AttnArgs of_row(const AttnChatsArgs& c, int t) {
    AttnArgs a = c.a;
    a.kv = c.kv[t]; a.pos = c.pos[t] - t;
    if (c.pos[t] < TOPN) a.list = nullptr;
    return a;
}

// Splits the fused projection: scaled queries out, K / V / layer-normed indexer key into the cache.
template <class F> DEV void attn_prep(const AttnArgs& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) a.q[(i64)t * AH * AD + l + i * 256] = (f32)x[AQ + l + i * 256] * (1.0f / 16.0f);
#ifdef KV4
    kv_put(kv_k(a.kv, a.layer, pos), l, (f32)x[AK + l]);
    kv_put(kv_v(a.kv, a.layer, pos), l, (f32)x[AV + l]);
#else
    kv_k(a.kv, a.layer, pos)[l] = (f16)x[AK + l];
    kv_v(a.kv, a.layer, pos)[l] = (f16)x[AV + l];
#endif
    if (l < IH) a.iw[t * IH + l] = (f32)x[AIW + l] * 0.044194173824159216f; // 1/sqrt(4 * 128)
    const f32 v = l < ID ? (f32)x[AIK + l] : 0.0f;
    const f32 s = lane_sum<32>(v), q = lane_sum<32>(v * v);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    if (l >= ID) return;
    const f32 mean = (sums[0][0] + sums[1][0] + sums[2][0] + sums[3][0]) / ID;
    const f32 var = (sums[0][1] + sums[1][1] + sums[2][1] + sums[3][1]) / ID - mean * mean;
    kv_i(a.kv, a.layer, pos)[l] = (f16)((v - mean) * rsqrt((var > 0 ? var : 0) + a.eps) * a.nw[l] + a.nb[l]);
}
KERNEL WG(256) void d_attn_prep(AttnArgs a) { attn_prep<f32>(a); }
KERNEL WG(256) void c_attn_prep(AttnChatsArgs a) { attn_prep<f32>(of_row(a, gid())); }

// The experts are chosen before the block's mixer runs, and their first layers need nothing from it. So they go into those of
// its launches that would leave most of the GPU idle: GDP (24 groups) and the attention's preparation (one per token).
// Groups from `first` on, every wave with 64 rows of its own.
template <int T> DEV void beside(const FfnArgs& a, int first) {
    const int unit = (gid() - first) * 8 + (tid() >> 5), e = unit / 64, t = e / KX, k = e % KX;
    if (t >= T) return;
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
#ifdef ANY
    x_rows(x_slot(a.arena, slot), x_kind(a.arena) & 63, a.ex + t * L, unit % 64, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#else
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 16, 1, true>(p, p + W_NIB, a.ex + t * L, unit % 64, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#endif
}
struct GdpBesideArgs { GdpArgs g; FfnArgs f; };
struct GdpHalfBeside { GdpArgs g; GdpSend to; FfnArgs f; };
struct PrepBesideArgs { AttnArgs a; FfnArgs f; };
struct GdpBesideChatsArgs { GdpArgs g; FfnArgs f; Chats c; };
struct PrepBesideChatsArgs { AttnChatsArgs a; FfnArgs f; };
#define BESIDE(T)                                                                                                       \
    KERNEL WG(256) void d_gdp_beside_t##T(GdpBesideArgs a) { if (gid() < HEADS) gdp(a.g); else beside<T>(a.f, HEADS); }  \
    KERNEL WG(256) void d_gdp_half_beside_t##T(GdpHalfBeside a) {                                                       \
        if (gid() < HEADS / 2) gdp_half(a.g, gid() + a.to.rank * (HEADS / 2), &a.to); else beside<T>(a.f, HEADS / 2); } \
    KERNEL WG(256) void d_prep_beside_t##T(PrepBesideArgs a) { if (gid() < T) attn_prep<f32>(a.a); else beside<T>(a.f, T); }
PER_T(BESIDE)
#define BESIDE_CHATS(T)                                                                                                 \
    KERNEL WG(256) void c_gdp_beside_t##T(GdpBesideChatsArgs a) { const int n = a.c.chats * HEADS; if (gid() < n) gdp_chats(a.g, a.c); else beside<T>(a.f, n); }  \
    KERNEL WG(256) void c_prep_beside_t##T(PrepBesideChatsArgs a) { if (gid() < T) attn_prep<f32>(of_row(a.a, gid())); else beside<T>(a.f, T); }
PER_T(BESIDE_CHATS)
KERNEL WG(256) void p_attn_prep(AttnArgs a) { attn_prep<f16>(a); }

// LayerNorm of the block input for the indexer query.
template <class F> DEV void idx_norm(const AttnArgs& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const F* x = (const F*)a.x + (i64)t * H;
    f32 s = 0, q = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) { const f32 v = (f32)x[l + i * 256]; s += v; q += v * v; }
    s = lane_sum<32>(s); q = lane_sum<32>(q);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    s = q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s += sums[i][0]; q += sums[i][1]; }
    const f32 mean = s / H, var = q / H - mean * mean, inv = rsqrt((var > 0 ? var : 0) + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        ((F*)a.y)[(i64)t * H + h] = (F)(((f32)x[h] - mean) * inv * a.nw[h] + a.nb[h]);
    }
}
KERNEL WG(256) void d_idx_norm(AttnArgs a) { idx_norm<f32>(a); }
KERNEL WG(256) void p_idx_norm(AttnArgs a) { idx_norm<f16>(a); }

// Indexer score of 128 keys for one token: sum over 4 heads of weight * max(0, q . k). x = indexer queries [T][512].
template <class F> DEV void idx_score(const AttnArgs& a) {
    const int t = gidy(), lane = tid(), sub = lane & 7, n = a.pos + t + 1;
    const int j0 = gid() * 128;
    if (j0 >= n) return;
    const F* qp = (const F*)a.x + (i64)t * IH * ID;
    f32 q[IH][16], w[IH];
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        w[h] = a.iw[t * IH + h];
#pragma unroll
        for (int i = 0; i < 16; ++i) q[h][i] = (f32)qp[h * ID + sub * 16 + i];
    }
    const f16* base = kv_i(a.kv, a.layer, j0);             // 128 keys never cross a 4096 block
#pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        const int j = r * 4 + (lane >> 3);
        const f16x8* kp = (const f16x8*)(base + j * ID + sub * 16);
        const f16x8 k0 = kp[0], k1 = kp[1];
        f32 tot = 0;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += q[h][i] * (f32)k0[i] + q[h][8 + i] * (f32)k1[i];
            d = lane_sum<8>(d);
            tot += w[h] * (d > 0 ? d : 0);
        }
        if (sub == 0 && j0 + j < n) a.score[(i64)t * a.stride + j0 + j] = tot;
    }
}
// Decode: T consecutive tokens share one read of the keys.
template <int T> DEV void idx_scores(const AttnArgs& a) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * 128;
    constexpr int B = T <= 6 ? T : 4; // as in gemvt
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
    f32 q[B][IH][8], w[B][IH];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const int tt = t0 + t < T ? t0 + t : T - 1;
            w[t][h] = a.iw[tt * IH + h];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[t][h][i] = ((const f32*)a.x)[(tt * IH + h) * ID + sub * 8 + i];
        }
    const f16* base = kv_i(a.kv, a.layer, j0);             // 128 keys never cross a 4096 block
#pragma unroll 4
    for (int r = 0; r < 64; ++r) {
        const int j = r * 2 + (lane >> 4);
        const f16x8 k = *(const f16x8*)(base + j * ID + sub * 8);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            f32 tot = 0;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32 d = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += q[t][h][i] * (f32)k[i];
                d = lane_sum<16>(d);
                tot += w[t][h] * (d > 0 ? d : 0);
            }
            if (sub == 0 && t0 + t < T && j0 + j <= a.pos + t0 + t) a.score[(i64)(t0 + t) * a.stride + j0 + j] = tot;
        }
    }
    }
}
#define IDX(T) KERNEL WG(32) void d_idx_score_t##T(AttnArgs a) { idx_scores<T>(a); }
PER_T(IDX)
KERNEL WG(32) void p_idx_score(AttnArgs a) { idx_score<f16>(a); }

// The two for prompts on the matrix units. Queries and keys are f16 as they come out of the projections, so every product is exact.
// Scores of 16 keys for up to 128 tokens. x = indexer queries [T][4][128].
KERNEL WG(32) void p_idx_tiles(AttnArgs a) {
    const int n = tid(), r = n & 15, j0 = gid() * 16;
    if (j0 >= a.pos + a.T) return;
    const f16* base = kv_i(a.kv, a.layer, j0) + r * ID + fa_col(n, 0);   // 16 keys never cross a 4096 block
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};           // a matrix unit rounds its sum 8 times: the long sums stay outside
    Operand k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(base + j * 16);
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
#pragma unroll 1
    for (int t1 = 0; t1 < a.T; t1 += 16) {
        const f16* qp = (const f16*)a.x + (i64)token(t1 + r) * IH * ID + fa_col(n, 0);
        f32x8 tot = zero;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32x8 d = zero;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += mmul(*(const Operand*)(qp + h * ID + j * 16), k[j], zero);
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[i] += a.iw[token(t1 + fa_row(n, i)) * IH + h] * (d[i] > 0 ? d[i] : 0);
            __asm__ volatile("" ::: "memory");             // one head's queries at a time: registers
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int t = t1 + fa_row(n, i); if (t < a.T && j0 + r <= a.pos + t) a.score[(i64)t * a.stride + j0 + r] = tot[i]; }
    }
}
// a_dot: 16 heads times 16 keys at a time.
KERNEL WG(32) void p_dot_tiles(AttnArgs a) {
    const int t = gidy(), n = tid(), r = n & 15, all = keys_of(a, t), i0 = gid() * a.chunk, i1 = i0 + a.chunk < all ? i0 + a.chunk : all;
    if (i0 >= all) return;
    const f32* qp = a.q + ((i64)t * AH + r) * AD + fa_col(n, 0);
    Operand q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < FA_OP; ++e) q[j][e] = (f16)(qp[j * 16 + e] * 16.0f);   // exact: they were f16 before the 1/16
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const int at = i + r < all ? i + r : i;
#ifdef KV4
        const KvEl* k = kv_k(a.kv, a.layer, a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at);
#define KEYS(j) kv_operand(k, j, fa_col(n, 0) >> 3)
#else
        const f16* k = kv_k(a.kv, a.layer, a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at) + fa_col(n, 0);
#define KEYS(j) *(const Operand*)(k + (j) * 16)
#endif
        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 d = zero, d2 = zero;
#pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
#pragma unroll
            for (int j = j0; j < j0 + 4; j += 2) { d += mmul(q[j], KEYS(j), zero); d2 += mmul(q[j + 1], KEYS(j + 1), zero); }
            __asm__ volatile("" ::: "memory");             // the queries fill half of the registers: a few keys at a time
        }
        // Keep all lanes active for the final matrix product, including on partial tiles.
        // Each row has TOPN entries, chunks are 64 keys, and a_soft ignores the padding.
#pragma unroll
        for (int e = 0; e < 8; ++e) out[fa_row(n, e) * TOPN + i + r] = (d[e] + d2[e]) * (1.0f / 16.0f);
    }
}
#undef KEYS
#include "search.h"
// Queries x keys, softmax, and the values' weighted sum: for the rows of one chat, and for those of several.
#define ATTN_KERNEL(N, NAME) KERNEL WG(N) void a_##NAME(AttnArgs a) {
#include "attend.h"
#undef ATTN_KERNEL
#define ATTN_KERNEL(N, NAME) KERNEL WG(N) void c_##NAME(AttnChatsArgs all) { const AttnArgs a = of_row(all, gidy());
#include "attend.h"
#undef ATTN_KERNEL
template <class F> DEV void attn_sum(const AttnArgs& a) {
    const int t = gidy(), d = gid() * 256 + tid(), n = keys_of(a, t);
    const int chunks = (TOPN + a.chunk - 1) / a.chunk, used = (n + a.chunk - 1) / a.chunk;
    f32 s = 0;
    for (int c = 0; c < used; ++c) s += a.part[((i64)t * chunks + c) * AH * AD + d];
    ((F*)a.y)[(i64)t * AH * AD + d] = (F)s;
}
KERNEL WG(256) void d_attn_sum(AttnArgs a) { attn_sum<f32>(a); }
KERNEL WG(256) void c_attn_sum(AttnChatsArgs a) { attn_sum<f32>(of_row(a, gidy())); }
KERNEL WG(256) void p_attn_sum(AttnArgs a) { attn_sum<f16>(a); }

// The same for the attention of a prompt. One group per head and token.
KERNEL WG(256) void p_attn_exact(AttnArgs a) {
    LDS double w[TOPN];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * TOPN : nullptr;
    for (int i = l; i < n; i += 256) {
        const KvEl* k = kv_k(a.kv, a.layer, list ? (u32)list[i] : (u32)i);
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)kv_el(k, j);
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)kv_el(kv_v(a.kv, a.layer, list ? (u32)list[i] : (u32)i), l);
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s);
}

// ================================================================ streamed DSA attention
// Separate streamed argument layout and kernels: existing kernels above stay untouched. The indexer keys stay in a VRAM stack;
// K and V of each 4096-position block live in the resident window ring or the page-locked host spill.
#define KV_IDX_LAYER (KV_POS * ID * 2u)
#define KV_IDX_BLOCK (8ull * KV_IDX_LAYER)
#define KV_KV_LAYER (KV_LAYER - KV_IDX_LAYER)
#define KV_KV_BLOCK (8ull * KV_KV_LAYER)
struct AttnArgsS {
    const void* x;
    u8* kv; f32* q; f32* iw; const f32* nw; const f32* nb; void* y;
    f32* score; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;
    u8* win_base; u8* spill; u32 win_mask; u32 first; u8* stage;
};
struct PrepBesideArgsS { AttnArgsS a; FfnArgs f; };
DEV u8* skv_spot(const AttnArgsS& a, int layer, u32 blk) {
    if (blk >= a.first) return a.win_base + (u64)(blk & a.win_mask) * KV_KV_BLOCK + (u64)layer * KV_KV_LAYER;
    if (a.stage) return a.stage + (u64)blk * KV_KV_LAYER;
    return a.spill + (u64)blk * KV_KV_BLOCK + (u64)layer * KV_KV_LAYER;
}
DEV KvEl* skv_k(const AttnArgsS& a, int layer, u32 pos) { return (KvEl*)skv_spot(a, layer, pos / KV_POS) + (pos % KV_POS) * KV_ROW; }
DEV KvEl* skv_v(const AttnArgsS& a, int layer, u32 pos) { return (KvEl*)skv_spot(a, layer, pos / KV_POS) + KV_POS * KV_ROW + (pos % KV_POS) * KV_ROW; }
DEV f16* skv_i(const AttnArgsS& a, int layer, u32 pos) {
    u8* base = a.win_base - (u64)(pos / KV_POS + 1) * KV_IDX_BLOCK + (u64)layer * KV_IDX_LAYER;
    return (f16*)base + (pos % KV_POS) * ID;
}
DEV int keys_of_s(const AttnArgsS& a, int t) { const int n = a.pos + t + 1; return n < TOPN ? n : TOPN; }

template <class F> DEV void attn_prep_s(const AttnArgsS& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) a.q[(i64)t * AH * AD + l + i * 256] = (f32)x[AQ + l + i * 256] * (1.0f / 16.0f);
#ifdef KV4
    kv_put(skv_k(a, a.layer, pos), l, (f32)x[AK + l]);
    kv_put(skv_v(a, a.layer, pos), l, (f32)x[AV + l]);
#else
    skv_k(a, a.layer, pos)[l] = (f16)x[AK + l];
    skv_v(a, a.layer, pos)[l] = (f16)x[AV + l];
#endif
    if (l < IH) a.iw[t * IH + l] = (f32)x[AIW + l] * 0.044194173824159216f;
    const f32 v = l < ID ? (f32)x[AIK + l] : 0.0f;
    const f32 s = lane_sum<32>(v), q = lane_sum<32>(v * v);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    if (l >= ID) return;
    const f32 mean = (sums[0][0] + sums[1][0] + sums[2][0] + sums[3][0]) / ID;
    const f32 var = (sums[0][1] + sums[1][1] + sums[2][1] + sums[3][1]) / ID - mean * mean;
    skv_i(a, a.layer, pos)[l] = (f16)((v - mean) * rsqrt((var > 0 ? var : 0) + a.eps) * a.nw[l] + a.nb[l]);
}
KERNEL WG(256) void d_attn_prep_s(AttnArgsS a) { attn_prep_s<f32>(a); }
KERNEL WG(256) void p_attn_prep_s(AttnArgsS a) { attn_prep_s<f16>(a); }
#define BESIDE_S(T) KERNEL WG(256) void d_prep_beside_s_t##T(PrepBesideArgsS a) { if (gid() < T) attn_prep_s<f32>(a.a); else beside<T>(a.f, T); }
PER_T(BESIDE_S)

template <class F> DEV void idx_score_s(const AttnArgsS& a) {
    const int t = gidy(), lane = tid(), sub = lane & 7, n = a.pos + t + 1;
    const int j0 = gid() * 128;
    if (j0 >= n) return;
    const F* qp = (const F*)a.x + (i64)t * IH * ID;
    f32 q[IH][16], w[IH];
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        w[h] = a.iw[t * IH + h];
#pragma unroll
        for (int i = 0; i < 16; ++i) q[h][i] = (f32)qp[h * ID + sub * 16 + i];
    }
    const f16* base = skv_i(a, a.layer, j0);
#pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        const int j = r * 4 + (lane >> 3);
        const f16x8* kp = (const f16x8*)(base + j * ID + sub * 16);
        const f16x8 k0 = kp[0], k1 = kp[1];
        f32 tot = 0;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += q[h][i] * (f32)k0[i] + q[h][8 + i] * (f32)k1[i];
            d = lane_sum<8>(d);
            tot += w[h] * (d > 0 ? d : 0);
        }
        if (sub == 0 && j0 + j < n) a.score[(i64)t * a.stride + j0 + j] = tot;
    }
}
template <int T> DEV void idx_scores_s(const AttnArgsS& a) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * 128;
    constexpr int B = T <= 6 ? T : 4;
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
    f32 q[B][IH][8], w[B][IH];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const int tt = t0 + t < T ? t0 + t : T - 1;
            w[t][h] = a.iw[tt * IH + h];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[t][h][i] = ((const f32*)a.x)[(tt * IH + h) * ID + sub * 8 + i];
        }
    const f16* base = skv_i(a, a.layer, j0);
#pragma unroll 4
    for (int r = 0; r < 64; ++r) {
        const int j = r * 2 + (lane >> 4);
        const f16x8 k = *(const f16x8*)(base + j * ID + sub * 8);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            f32 tot = 0;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32 d = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += q[t][h][i] * (f32)k[i];
                d = lane_sum<16>(d);
                tot += w[t][h] * (d > 0 ? d : 0);
            }
            if (sub == 0 && t0 + t < T && j0 + j <= a.pos + t0 + t) a.score[(i64)(t0 + t) * a.stride + j0 + j] = tot;
        }
    }
    }
}
#define IDX_S(T) KERNEL WG(32) void d_idx_score_s_t##T(AttnArgsS a) { idx_scores_s<T>(a); }
PER_T(IDX_S)
KERNEL WG(32) void p_idx_score_s(AttnArgsS a) { idx_score_s<f16>(a); }

KERNEL WG(32) void p_idx_tiles_s(AttnArgsS a) {
    const int n = tid(), r = n & 15, j0 = gid() * 16;
    if (j0 >= a.pos + a.T) return;
    const f16* base = skv_i(a, a.layer, j0) + r * ID + fa_col(n, 0);
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    Operand k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(base + j * 16);
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
#pragma unroll 1
    for (int t1 = 0; t1 < a.T; t1 += 16) {
        const f16* qp = (const f16*)a.x + (i64)token(t1 + r) * IH * ID + fa_col(n, 0);
        f32x8 tot = zero;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32x8 d = zero;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += mmul(*(const Operand*)(qp + h * ID + j * 16), k[j], zero);
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[i] += a.iw[token(t1 + fa_row(n, i)) * IH + h] * (d[i] > 0 ? d[i] : 0);
            __asm__ volatile("" ::: "memory");
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int t = t1 + fa_row(n, i); if (t < a.T && j0 + r <= a.pos + t) a.score[(i64)t * a.stride + j0 + r] = tot[i]; }
    }
}

KERNEL WG(32) void a_dot_s(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), i0 = gid() * a.chunk;
    if (i0 >= n) return;
    f32 q[AH][8];
#pragma unroll
    for (int h = 0; h < AH; ++h) {
        const f32x4* p = (const f32x4*)(a.q + ((i64)t * AH + h) * AD + lane * 8);
        const f32x4 u = p[0], v = p[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[h][i] = u[i]; q[h][4 + i] = v[i]; }
    }
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 k = kv_eight(skv_k(a, a.layer, p), lane);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (f32)k[j];
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * TOPN + i] = mine;
    }
}
KERNEL WG(32) void p_dot_tiles_s(AttnArgsS a) {
    const int t = gidy(), n = tid(), r = n & 15, all = keys_of_s(a, t), i0 = gid() * a.chunk, i1 = i0 + a.chunk < all ? i0 + a.chunk : all;
    if (i0 >= all) return;
    const f32* qp = a.q + ((i64)t * AH + r) * AD + fa_col(n, 0);
    Operand q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < FA_OP; ++e) q[j][e] = (f16)(qp[j * 16 + e] * 16.0f);
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const int at = i + r < all ? i + r : i;
#ifdef KV4
        const KvEl* k = skv_k(a, a.layer, a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at);
#define KEYS(j) kv_operand(k, j, fa_col(n, 0) >> 3)
#else
        const f16* k = skv_k(a, a.layer, a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at) + fa_col(n, 0);
#define KEYS(j) *(const Operand*)(k + (j) * 16)
#endif
        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 d = zero, d2 = zero;
#pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
#pragma unroll
            for (int j = j0; j < j0 + 4; j += 2) { d += mmul(q[j], KEYS(j), zero); d2 += mmul(q[j + 1], KEYS(j + 1), zero); }
            __asm__ volatile("" ::: "memory");
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) out[fa_row(n, e) * TOPN + i + r] = (d[e] + d2[e]) * (1.0f / 16.0f);
    }
}
#undef KEYS
KERNEL WG(32) void a_val_s(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), g = gid(), i0 = g * a.chunk;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 v = kv_eight(skv_v(a, a.layer, p), lane);
        const f32x4 v0 = {(f32)v[0], (f32)v[1], (f32)v[2], (f32)v[3]}, v1 = {(f32)v[4], (f32)v[5], (f32)v[6], (f32)v[7]};
#pragma unroll
        for (int h = 0; h < AH; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
KERNEL WG(256) void p_attn_exact_s(AttnArgsS a) {
    LDS double w[TOPN];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of_s(a, t);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * TOPN : nullptr;
    for (int i = l; i < n; i += 256) {
        const KvEl* k = skv_k(a, a.layer, list ? (u32)list[i] : (u32)i);
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)kv_el(k, j);
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)kv_el(skv_v(a, a.layer, list ? (u32)list[i] : (u32)i), l);
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s);
}

// ================================================================ draft head
// One plain residual stream: adds up to two updates to it, then one or two normalized reads.
struct NormArgs { f32* x; const f32* u1; const f32* u2; const f32* n1; f32* o1; const f32* n2; f32* o2; i32 xs, os; f32 eps; };
KERNEL WG(256) void m_norm(NormArgs a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    f32* x = a.x + (i64)t * a.xs;
    f32 v[12], s = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        v[i] = x[h];
        if (a.u1) v[i] += a.u1[(i64)t * H + h];
        if (a.u2) v[i] += a.u2[(i64)t * H + h];
        s += v[i] * v[i];
    }
    if (a.u1)
#pragma unroll
        for (int i = 0; i < 12; ++i) x[l + i * 256] = v[i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / (f32)H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        a.o1[(i64)t * a.os + h] = v[i] * s * a.n1[h];
        if (a.o2) a.o2[(i64)t * a.os + h] = v[i] * s * a.n2[h];
    }
}
// For the many pairs of a prompt: one normalized read, rounded to f16 for the matrix units.
struct PNormArgs { const void* x; const f32* w; f16* y; i32 xs, ys; f32 eps; };
template <class F> DEV void norm_many(const PNormArgs& a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    const F* x = (const F*)a.x + (i64)t * a.xs;
    f32 v[12], s = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) { v[i] = (f32)x[l + i * 256]; s += v[i] * v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / (f32)H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) a.y[(i64)t * a.ys + l + i * 256] = (f16)(v[i] * s * a.w[l + i * 256]);
}
KERNEL WG(256) void m_norm_many(PNormArgs a) { norm_many<f32>(a); }
KERNEL WG(256) void m_norm_half(PNormArgs a) { norm_many<f16>(a); }
// The draft head's look at the first rows of the output head, in 4 bits (see `few` in model.rs): the model checks every guess anyway.
KERNEL WG(32) void d_few(GemvArgs a) { gemv<MX4, 32, 3, 4, 1, false>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
// Rare words that the chats have shown: their rows of the output head (8 bits) lie side by side in a table of their own, `tw` and `ts`, since
// with two cards each has only one half of the head. Group g copies the row of word ids[at[g]] to place at[g]; shard k has the rows from
// k * half on, and may be in the other card's VRAM.
struct LearnArgs { const u8* w[2]; const u8* s[2]; const u32* ids; const u32* at; u8* tw; u8* ts; i32 half; };
KERNEL WG(256) void d_learn(LearnArgs a) {
    constexpr int W = H / 16, S = H / 32 * 2 / 16;          // u32x4 of weights and of scales in a row
    const int l = tid(), at = (int)a.at[gid()], id = (int)a.ids[at], k = id >= a.half;
    const i64 row = id - k * a.half;
    if (l < W) ((u32x4*)a.tw)[(i64)at * W + l] = ((const u32x4*)a.w[k])[row * W + l];
    else if (l < W + S) ((u32x4*)a.ts)[(i64)at * S + l - W] = ((const u32x4*)a.s[k])[row * S + l - W];
}
// The draft head's look at the first `rows` rows of the output head, and behind them at the first `own` of that table: place i's score goes to
// y[rows + i]. d_few_own like d_few, d_short_own like d_gemv_3072.
struct OwnArgs { const u8* w; const u8* s; const f32* x; f32* y; const u8* tw; const u8* ts; i32 rows, own; };
KERNEL WG(32) void d_few_own(OwnArgs a) {
    const int g = gid(), i = g - a.rows / 4;
    if (i < 0) gemv<MX4, 32, 3, 4, 1, false>(a.w, a.s, a.x, g, a.rows, [&](int r, f32 v) { a.y[r] = v; });
    else gemv<Q8, 32, 3, 1, 1, false>(a.tw, a.ts, a.x, i, a.own, [&](int r, f32 v) { a.y[a.rows + r] = v; });
}
KERNEL WG(96) void d_short_own(OwnArgs a) {
    const int g = gid(), i = g - a.rows / 4;
    const bool own = i >= 0;
    f32* y = own ? a.y + a.rows : a.y;
    gemvt<Q8, 1, 32, 4, 3, false>(own ? a.tw : a.w, own ? a.ts : a.s, a.x, own ? i : g, own ? a.own : a.rows, [&](int, int r, f32 v) { y[r] = v; });
}
// m_pick for those scores: from row `few` on, a row stands for the word ids[row - few].
struct PickOwnArgs { GuessArgs g; const u32* ids; i32 few; };
KERNEL WG(1) void m_pick_own(PickOwnArgs a) {
    f32 m = -3.4e38f, z = 0; u32 tok = 0;
    for (int i = 0; i < a.g.n; ++i) { z += a.g.red[i * 4 + 2]; if (a.g.red[i * 4] > m) { m = a.g.red[i * 4]; tok = ((const u32*)a.g.red)[i * 4 + 1]; } }
    if (tok >= (u32)a.few) tok = host_load(a.ids + (tok - (u32)a.few));
    *a.g.token = tok;
    a.g.host[1] = as_u32(1.0f / z);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.g.host, tok);
}
// Softmax sums of the n groups s_max looked at, for the probability of a guess.
// For `pyroclast probe`: one MXFP4 expert layer per launch.
KERNEL WG(32) void x_mx1(GemvArgs a) { gemv<MX4, 8, 3, 16, 1, true>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
KERNEL WG(32) void x_mx2(GemvArgs a) { gemv<MX4, 32, 4, 4, 1, false>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }

// ================================================================ picture reader
// Patches are tokens here; all of them see each other. The reader amplifies rounding errors a lot (with bf16 values between the
// layers single patches end up somewhere else entirely), so everything stays in f32, and what enters the matrix units is split
// into two numbers, the rounded one and what the rounding left over.
#include "eyes.h"
struct VNormArgs { const f32* x; const f32* w; f32* y; i32 n; f32 eps; };
KERNEL WG(256) void v_norm(VNormArgs a) {
    LDS f32 sums[8];
    const int l = tid();
    const i64 o = (i64)gid() * a.n;
    f32 s = 0;
    for (int i = l; i < a.n; i += 256) s += a.x[o + i] * a.x[o + i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    const f32 r = rsqrt(s / a.n + a.eps);
    for (int i = l; i < a.n; i += 256) a.y[o + i] = a.x[o + i] * r * a.w[i];
}
// Splits into 16 heads of 128. Queries and keys [head][patch][128] are turned by their place (row: first half, column: second
// half); values lie the other way round, [head][128][patch]. What the rounding to f16 left over follows behind each of them.
struct VSplitArgs { const f32* x; const f32* rot; f16* y; i32 n, np, gw, v; };
KERNEL WG(256) void v_split(VSplitArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * 2048;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = j * 256 + l, h = p >> 6, i = p & 63;
        const f32 u = x[p * 2], v = x[p * 2 + 1];
        if (a.v) {
            f16* y = a.y + (i64)(h * 128 + i * 2) * a.np + t;
            const i64 left = (i64)a.np * 2048;
            y[0] = (f16)u; y[left] = (f16)(u - (f32)(f16)u);
            y[a.np] = (f16)v; y[a.np + left] = (f16)(v - (f32)(f16)v);
        } else {
            const f32* r = a.rot + (i < 32 ? t / a.gw : t % a.gw) * 128 + i * 2;
            f16* y = a.y + ((i64)h * a.n + t) * 128 + i * 2;
            const i64 left = (i64)a.n * 2048;
            const f32 c = u * r[0] - v * r[1], s = u * r[1] + v * r[0];
            y[0] = (f16)c; y[left] = (f16)(c - (f32)(f16)c);
            y[1] = (f16)s; y[left + 1] = (f16)(s - (f32)(f16)s);
        }
    }
}
KERNEL WG(128) void v_sum(VLookArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    f32 v = 0;
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * 256 + t) * a.parts + i) * 128 + l];
    a.o[(i64)(a.q0 + t) * 2048 + h * 128 + l] = v * a.z[h * 256 + t];
}
struct VGateArgs { const f32* a; const f32* b; f32* y; };
KERNEL WG(256) void v_gate(VGateArgs a) { const i64 i = (i64)gid() * 256 + tid(); a.y[i] = silu(a.a[i]) * a.b[i]; }
// 2 x 2 patches side by side: [cell][channel][row][column]
struct VFoldArgs { const f32* x; f32* y; i32 gw; };
KERNEL WG(256) void v_fold(VFoldArgs a) {
    const int m = gid(), w = a.gw / 2, l = tid();
    const i64 at = (i64)(m / w * 2) * a.gw + m % w * 2;
#pragma unroll
    for (int c = l; c < 2048; c += 256)
#pragma unroll
        for (int i = 0; i < 4; ++i) a.y[((i64)m * 2048 + c) * 4 + i] = a.x[(at + (i >> 1) * a.gw + (i & 1)) * 2048 + c];
}
// What was seen takes the place of token embeddings.
struct VPutArgs { const f32* x; f32* st; };
KERNEL WG(256) void v_put(VPutArgs a) {
    const int t = gid();
#pragma unroll
    for (int i = tid(); i < H; i += 256) {
        const f32 v = a.x[(i64)t * H + i];
        f32* st = a.st + (i64)t * 3 * H + i;
        st[0] = st[H] = st[2 * H] = v;
    }
}
