// Attention while a prompt is read, for Hy4.1 flash: one group per token takes HEADS heads at once, and goes through the cells in portions.
//
// The heads share their rows (keys with the latent values in front), and a row is worth 1152 bytes. With a few heads per group every group fetched
// all rows again, and the matrix units had a quarter of their rows filled. Here 16 heads fill them, and a portion's weights are used while its
// rows are still in the caches.
//
// The weights are exp(score - top), and `top` is only known at the end. So each portion uses the highest score so far, and when that rises, what
// has been added up is scaled down to it.
#pragma once
#define CONSTANT __attribute__((address_space(4)))
constexpr int GROUP = 1024, PORTION = 256;                      // threads; cells at a time: a tile of 16 cells x 16 heads for each of the 32 waves
template <int HEADS> struct WideLds {
    f16 q[HEADS][KEY_LEN];
    f16 w[HEADS][PORTION];                                      // the weights of a portion
    f32 high[2][HEADS / 2][PORTION / 16];                       // the highest score of each tile
    f32 top[HEADS], down[HEADS], sum[HEADS];
    f32 part[HEADS][PORTION / 16];
};
// The matrix units' operand for columns first .. + 15 of a row of 16 numbers of type f16.
DEV Operand operand_at(const f16* row, int lane) {
  #if RDNA4
    return *(const Operand*)(row + ((lane >> 4) & 1) * 8);
  #else
    return *(const Operand*)row;
  #endif
}
// `own`: 16 numbers of each lane's row; `b`: those of lane ^ 16. The operand with the rows of lanes 0 .. 15 (HALF 0) or 16 .. 31.
template <int HALF> DEV Operand operand_of(const u32 (&own)[8], const u32 (&other)[8], int lane) {
    const bool mine = (lane >> 4) == HALF;
  #if RDNA4
    u32x4 r;
    const int o = (lane >> 4) * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) { const u32 lo = mine ? own[i] : other[i], hi = mine ? own[4 + i] : other[4 + i]; r[i] = o ? hi : lo; }
    return __builtin_bit_cast(Operand, r);
  #else
    struct { u32 v[8]; } r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.v[i] = mine ? own[i] : other[i];
    return __builtin_bit_cast(Operand, r);
  #endif
}
// Lane l of four neighbours brings the f16 numbers 0 .. 3 of cell l (a: 0 and 1, b: 2 and 3) and takes number l of the cells 0 .. 3.
DEV void turn_four(u32 a, u32 b, int lane, u32& cells01, u32& cells23) {
    const bool upper = lane & 2, odd = lane & 1;
    const u32 keep = upper ? b : a, came = xmask<2>(upper ? a : b);
    const u32 u = upper ? came : keep, v = upper ? keep : came;             // two numbers of cells (l & 1) and (l & 1) + 2
    const u32 lo = (u & 0xFFFFu) | (v << 16), hi = (u >> 16) | (v & 0xFFFF0000u);
    const u32 mine = odd ? hi : lo, theirs = xmask<1>(odd ? lo : hi);
    const u32 even_cells = odd ? theirs : mine, odd_cells = odd ? mine : theirs;
    cells01 = (even_cells & 0xFFFFu) | (odd_cells << 16);
    cells23 = (even_cells >> 16) | (odd_cells & 0xFFFF0000u);
}
// `cells` of them; `row(c)` is a cell's row, or null if it does not count. `q`: HEADS x KEY_LEN; the latent values come back in the first KVR of each.
template <int HEADS, class R> DEV void wide_heads(WideLds<HEADS>& m, f32* q, const f32* sinks, int cells, R row) {
    const int l = tid(), lane = l & 31, wave = l >> 5;
    static_assert(HEADS == 32);
#pragma unroll
    for (int i = l; i < HEADS * KEY_LEN; i += GROUP) m.q[i / KEY_LEN][i % KEY_LEN] = (f16)q[i];
    if (l < HEADS) { m.top[l] = sinks[l]; m.sum[l] = 1.0f; }
    barrier();
    // wave: 32 dimensions of the latent, and one half of each portion's cells, for all heads
    const int dims = (wave >> 1) * 32, side = wave & 1, half = side, tile = wave >> 1;
    f32x8 acc[2][2] = {};
#pragma unroll 1
    for (int c0 = 0; c0 < cells; c0 += PORTION) {
        // scores of 16 heads x 16 cells by each wave
        const int cell = c0 + tile * 16 + (lane & 15);
        const f16* key = cell < cells ? row(cell) : nullptr;
        const bool live = key != nullptr;
        const f16* from = live ? key : (const f16*)q;                       // something that can be read
        f32x8 s = {};
#pragma unroll 1
        for (int k = 0; k < KEY_LEN; k += 16) s = mmul(operand_at(&m.q[half * 16 + (lane & 15)][k], lane), operand_at(from + k, lane), s);
        // component i of the result is head mm_token(half * 16, lane, i), cell lane % 16
        f32 high[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = live ? s[i] * KQ_SCALE : -__builtin_inff();
            f32 v = s[i];
            v = __builtin_fmaxf(v, as_f32(xmask<1>(as_u32(v)))); v = __builtin_fmaxf(v, as_f32(xmask<2>(as_u32(v))));
            v = __builtin_fmaxf(v, as_f32(xmask<4>(as_u32(v)))); v = __builtin_fmaxf(v, as_f32(xmask<8>(as_u32(v))));
            high[i] = v;
        }
        if ((lane & 15) == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) m.high[half][mm_token(0, lane, i)][tile] = high[i];
        barrier();
        if (l < HEADS) {
            f32 t = m.top[l];
            const f32 was = t;
#pragma unroll
            for (int i = 0; i < PORTION / 16; ++i) t = __builtin_fmaxf(t, m.high[l >> 4][l & 15][i]);
            const f32 d = t > was ? __ocml_exp_f32(was - t) : 1.0f;
            m.top[l] = t; m.down[l] = d; m.sum[l] *= d;
        }
        barrier();
        f32 sums[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = mm_token(half * 16, lane, i);
            const f16 w = live ? (f16)__ocml_exp_f32(s[i] - m.top[h]) : (f16)0;
            m.w[h][tile * 16 + (lane & 15)] = w;
            sums[i] = lane_sum<16>((f32)w);                                                 // as they are used
        }
        if ((lane & 15) == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) m.part[mm_token(half * 16, lane, i)][tile] = sums[i];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int d = 0; d < 2; ++d)
#pragma unroll
                for (int g = 0; g < 2; ++g) acc[g][d][i] *= m.down[mm_token(g * 16, lane, i)];
        barrier();
        if (l < HEADS) {
            f32 v = m.sum[l];
#pragma unroll
            for (int i = 0; i < PORTION / 16; ++i) v += m.part[l][i];
            m.sum[l] = v;
        }
        // the weights times the latent values: 16 cells x 32 dimensions at a time, a lane has one dimension of 16 cells
#pragma unroll 1
        for (int t = side; t < PORTION / 16 && c0 + t * 16 < cells; t += 2) {
            u32 own[8], other[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = c0 + t * 16 + 4 * i + (lane & 3);
                const f16* r = c < cells ? row(c) : nullptr;
                const u32x2 four = r ? *(const u32x2*)(r + dims + (lane & ~3)) : u32x2{0, 0};
                turn_four(four.x, four.y, lane, own[i * 2], own[i * 2 + 1]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) other[i] = swap16(own[i]);
            const Operand d0 = operand_of<0>(own, other, lane), d1 = operand_of<1>(own, other, lane);
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                const Operand w = operand_at(&m.w[g * 16 + (lane & 15)][t * 16], lane);
                acc[g][0] = mmul(w, d0, acc[g][0]);
                acc[g][1] = mmul(w, d1, acc[g][1]);
            }
        }
        barrier();
    }
    // the two halves of the cells come together in the output
    const auto put = [&](bool add) {
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int d = 0; d < 2; ++d)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h = mm_token(g * 16, lane, i);
                    f32& y = q[h * KEY_LEN + dims + d * 16 + (lane & 15)];
                    if (!add) y = acc[g][d][i]; else y = (y + acc[g][d][i]) / m.sum[h];
                }
    };
    if (side == 0) put(false);
    barrier_global();
    if (side == 1) put(true);
}
// The heads of a layer with chosen cells, token x.
DEV void sparse_wide(const PAttnSparseArgs& a) {
    LDS WideLds<HEADS_SPARSE> m;
    static_assert(sizeof(m) <= 65536);
    const int t = gid();
    if (t >= a.T) return;
    const u32* cells = a.cells + (i64)t * a.n_cells;
    // the chosen pools come first, then nothing, and the cells behind the last whole pool at the very end: what lies between is skipped
    const int vis = (a.pos0 + t) / KPOOL * KPOOL, some = a.n_cells < vis ? a.n_cells : vis, tail = a.n_cells - KPOOL, n = some < tail ? some + KPOOL : a.n_cells;
    wide_heads<HEADS_SPARSE>(m, const_cast<f32*>(a.q) + (i64)t * HEADS_SPARSE * KEY_LEN, a.sinks, n, [&](int c) {
        const u32 cell = cells[some < tail && c >= some ? tail + c - some : c];
        return cell == 0xFFFFFFFFu ? (const f16*)nullptr : (const f16*)kv_row(a.cache, cell);
    });
}
// 32 heads of a layer with a window, from head x * 32 on, token y.
DEV void window_wide(const PAttnSwaArgs& a) {
    constexpr int SOME = 32;
    LDS WideLds<SOME> m;
    const int t = gidy(), head = gid() * SOME;
    if (t >= a.T || head >= HEADS_SWA) return;
    const int start = a.starts[t], n = a.pos0 + t - start + 1;
    if (n > SWA_WINDOW) return;
    wide_heads<SOME>(m, const_cast<f32*>(a.q) + ((i64)t * HEADS_SWA + head) * KEY_LEN, a.sinks + head, n, [&](int c) {
        const int p = start + c;
        return p >= a.pos0 ? (const f16*)(a.fresh + (i64)(p - a.pos0) * KEY_LEN * 2) : (const f16*)kv_row(a.ring, p);
    });
}
// The same for prompts with all heads of a token in one group: what is fetched of a key serves 64 heads and not 16, and the 512 cells of a window are
// one portion, so nothing has to be scaled afterwards. The latent values come turned around, 16 cells of a dimension side by side, in tiles that
// begin at positions divisible by 16: see p_swa_tiles.
constexpr int TILE_BYTES = KVR * 16 * 2, HALF_KEY = KEY_LEN / 2, HALF_SLOTS = 272;  // 33 tiles, if a window begins within one: 17 and 16
DEV int first_tile(int pos0) { const int p = pos0 - (SWA_WINDOW - 1); return p > 0 ? p >> 4 : 0; }
DEV const f16* window_row(const PAttnSwaArgs& a, int p) { return p >= a.pos0 ? (const f16*)(a.fresh + (i64)(p - a.pos0) * KEY_LEN * 2) : (const f16*)kv_row(a.ring, p); }
DEV void swa_tile(const PAttnSwaArgs& a) {                      // one tile a group of 256: a lane turns two dimensions around
    const int tile = gid(), p0 = (first_tile(a.pos0) + tile) * 16, end = a.pos0 + a.T, l = tid();
    if (p0 >= end) return;
    f16x16 v[2];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int p = p0 + i;
        const f16* r = window_row(a, p < end ? p : end - 1);
        v[0][i] = r[l]; v[1][i] = r[l + 256];
    }
    f16x16* to = (f16x16*)((u8*)a.work + (i64)tile * TILE_BYTES);
    to[l] = v[0]; to[l + 256] = v[1];
}
struct WindowLds {
    union { f16 q[HEADS_SWA][HALF_KEY]; f16 w[HEADS_SWA][HALF_SLOTS]; };
    f32 high[HEADS_SWA][32];                                    // of each wave: the highest score, later the sum of its weights
    f32 top[HEADS_SWA], sum[HEADS_SWA];
};
DEV void window_64(const PAttnSwaArgs& a) {
    LDS WindowLds m;
    const int l = tid(), lane = l & 31, wave = l >> 5, row = lane & 15, t = gid();
    if (t >= a.T) return;
    const int start = a.starts[t], n = a.pos0 + t - start + 1;
    if (n > SWA_WINDOW) return;
    f32* q = const_cast<f32*>(a.q) + (i64)t * HEADS_SWA * KEY_LEN;
    // the scores of 16 cells by each wave
    const int cell = wave * 16 + row;
    const bool live = cell < n;
    const f16* key = window_row(a, start + (live ? cell : 0));
    f32x8 s[4] = {};
#pragma unroll 1
    for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int i = l; i < HEADS_SWA * HALF_KEY; i += GROUP) m.q[i / HALF_KEY][i % HALF_KEY] = (f16)q[i / HALF_KEY * KEY_LEN + part * HALF_KEY + i % HALF_KEY];
        barrier();
        if (wave * 16 < n)
#pragma unroll 1
        for (int k = 0; k < HALF_KEY; k += 16) {
            const Operand b = operand_at(key + part * HALF_KEY + k, lane);
#pragma unroll
            for (int g = 0; g < 4; ++g) s[g] = mmul(operand_at(&m.q[g * 16 + row][k], lane), b, s[g]);
        }
        barrier();
    }
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 x = live ? s[g][i] * KQ_SCALE : -__builtin_inff();
            s[g][i] = x;
            f32 v = x;
            v = __builtin_fmaxf(v, as_f32(xmask<1>(as_u32(v)))); v = __builtin_fmaxf(v, as_f32(xmask<2>(as_u32(v))));
            v = __builtin_fmaxf(v, as_f32(xmask<4>(as_u32(v)))); v = __builtin_fmaxf(v, as_f32(xmask<8>(as_u32(v))));
            if (row == 0) m.high[mm_token(g * 16, lane, i)][wave] = v;
        }
    barrier();
    if (l < HEADS_SWA) {
        f32 v = a.sinks[l];
#pragma unroll
        for (int i = 0; i < 32; ++i) v = __builtin_fmaxf(v, m.high[l][i]);
        m.top[l] = v;
    }
    barrier();
    f16x8 w[4];
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = mm_token(g * 16, lane, i);
            const f16 x = live ? (f16)__ocml_exp_f32(s[g][i] - m.top[h]) : (f16)0;
            w[g][i] = x;
            const f32 v = lane_sum<16>((f32)x);
            if (row == 0) m.high[h][wave] = v;
        }
    barrier();
    if (l < HEADS_SWA) {
        f32 v = __ocml_exp_f32(a.sinks[l] - m.top[l]);
#pragma unroll
        for (int i = 0; i < 32; ++i) v += m.high[l][i];
        m.sum[l] = v;
    }
    // the weights times the latent values: 16 dimensions by each wave
    const int off = start & 15, dim = wave * 16 + row;
    const u8* values = (const u8*)a.work + (i64)((start >> 4) - first_tile(a.pos0)) * TILE_BYTES + dim * 32;
    f32x8 acc[4] = {};
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int from = half * HALF_SLOTS, slot = cell + off - from;
        if (half) barrier();
#pragma unroll
        for (int i = l; i < HEADS_SWA * HALF_SLOTS; i += GROUP) m.w[i / HALF_SLOTS][i % HALF_SLOTS] = 0;
        barrier();
        if (slot >= 0 && slot < HALF_SLOTS)
#pragma unroll
            for (int g = 0; g < 4; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) m.w[mm_token(g * 16, lane, i)][slot] = w[g][i];
        barrier();
#pragma unroll 1
        for (int x = 0; x < HALF_SLOTS && from + x < n + off; x += 16) {
            const Operand v = operand_at((const f16*)(values + (i64)((from + x) >> 4) * TILE_BYTES), lane);
#pragma unroll
            for (int g = 0; g < 4; ++g) acc[g] = mmul(operand_at(&m.w[g * 16 + row][x], lane), v, acc[g]);
        }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int h = mm_token(g * 16, lane, i); q[h * KEY_LEN + dim] = acc[g][i] / m.sum[h]; }
}
// Each group stays on one half of a WGP, whose part of the local memory is the nearer one: 20% faster here (an RX 7900 XTX), slower in the other
// kernels. With up to 96 registers there is a group on both halves. Chips with 1024 registers per SIMD instead of 1536 have too few for that: there a
// group gets the whole WGP.
#if defined(WIDE_MODE)
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1151__) || defined(__GFX12__)
#define WIDE_MODE __attribute__((target("cumode"), amdgpu_num_vgpr(96)))
#else
#define WIDE_MODE __attribute__((amdgpu_num_vgpr(128)))
#endif
#ifndef WIDE_KERNEL
#define WIDE_KERNEL KERNEL WG(1024)
#endif
WIDE_KERNEL WIDE_MODE void p_attn_sparse_wide(PAttnSparseArgs a) { sparse_wide(a); }
WIDE_KERNEL WIDE_MODE void p_attn_swa_wide(PAttnSwaArgs a) { window_wide(a); }
WIDE_KERNEL WIDE_MODE void p_attn_swa_64(PAttnSwaArgs a) { window_64(a); }
KERNEL WG(256) void p_swa_tiles(PAttnSwaArgs a) { swa_tile(a); }

// How well the pools of four positions before token y fit it: for each of 16 heads the product of query and key, if it is above 0, times the head's
// weight. Pools x * 256 on, 32 per wave, one per lane: so no sums across lanes are needed, and a number of the query is the same for all of them and
// comes through the scalar cache, once for the whole group.
DEV void index_wide(const IdxScoreArgs& a) {
    const int l = tid(), lane = l & 31, t = gidy(), p0 = gid() * 256 + (int)__builtin_amdgcn_readfirstlane(l >> 5) * 32, p = p0 + lane;
    if (t >= a.T) return;
    const int most = (a.pos0 + t) / KPOOL, n = a.n < most ? a.n : most;
    if (p0 >= n) return;
    const CONSTANT f32* q = (const CONSTANT f32*)(u64)(a.q + (i64)t * INDEXER_HEADS * INDEXER_KEY);
    const CONSTANT f32* w = (const CONSTANT f32*)(u64)(a.w + (i64)t * INDEXER_HEADS);
    const f32* key = pool_key(a.keys, p0) + lane * INDEXER_KEY;
    f32x4 d[INDEXER_HEADS] = {};                                 // four sums each, which rounds less than one
    constexpr int SOME = 16;
#pragma unroll 1
    for (int i = 0; i < INDEXER_KEY; i += SOME) {
        f32x4 k[SOME / 4];
#pragma unroll
        for (int c = 0; c < SOME / 4; ++c) k[c] = ((const f32x4*)(key + i))[c];
#pragma unroll
        for (int h = 0; h < INDEXER_HEADS; ++h)
#pragma unroll
            for (int c = 0; c < SOME; ++c) d[h][c & 3] = __builtin_fmaf(q[h * INDEXER_KEY + i + c], k[c >> 2][c & 3], d[h][c & 3]);
    }
    f32 s = 0;
#pragma unroll
    for (int h = 0; h < INDEXER_HEADS; ++h) { const f32 v = (d[h].x + d[h].y) + (d[h].z + d[h].w); s += (v > 0.0f ? v : 0.0f) * w[h]; }
    if (p < n) a.out[(i64)t * a.stride + p] = a.mask ? s + a.mask[p] : s;
}
#ifndef INDEX_KERNEL
#define INDEX_KERNEL KERNEL WG(256)
#endif
INDEX_KERNEL void p_indexer_score(IdxScoreArgs a) { index_wide(a); }
