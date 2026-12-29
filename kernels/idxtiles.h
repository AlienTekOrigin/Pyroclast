// Included for the f16 keys and values and, by kvless.h, for those with fewer bits: idx_at says where the indexer's keys are.
// Eight waves share one staged tile of 32 tokens' queries and each takes a different 16-key block, twice over: 256 keys per
// group. The queries came from the L2 cache once for every 16 keys before. The products and their order are those of the
// earlier kernel: a matrix unit's sum for each head, then the head weights outside it.
SEARCH_KERNEL(256, p_idx_tiles, ATTN_ARGS) {
    LDS f16x8 q[IH][16][32];                               // [head][8 columns of each 16][token]
    const int l = tid(), lane = l & 31, row = lane & 15, wave = l >> 5, t0 = gidy() * 32;
    const int base0 = gid() * 256, end = a.pos + a.T;
    if (base0 >= end) return;
    const f16* x = (const f16*)a.x;
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
#pragma unroll
    for (int i = 0; i < IH * 16 * 32 / 256; ++i) {
        const int at = l + i * 256, t = at >> 6, h = (at >> 4) & 3, c0 = at & 15;
        q[h][c0][t] = *(const f16x8*)(x + (i64)token(t0 + t) * IH * ID + h * ID + c0 * 8);
    }
    barrier();
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};           // a matrix unit rounds its sum 8 times: the long sums stay outside
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int j0 = base0 + pass * 128 + wave * 16;
        if (j0 >= end) continue;
        const f16* base = idx_at(a, j0) + row * ID + fa_col(lane, 0);   // 16 keys never cross a 4096 block
        Operand k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(base + j * 16);
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
            const int tb = t0 + sub * 16;
            if (tb >= a.T) break;
            const int qt = row + sub * 16;
            f32x8 tot = zero;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32x8 d = zero;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    Operand qo;
#if RDNA4
                    qo = q[h][2 * j + (lane >> 4)][qt];
#else
                    qo.lo = q[h][2 * j][qt];
                    qo.hi = q[h][2 * j + 1][qt];
#endif
                    d += mmul(qo, k[j], zero);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = tb + fa_row(lane, i);
                    tot[i] += a.iw[token(t) * IH + h] * (d[i] > 0 ? d[i] : 0);
                }
                __asm__ volatile("" ::: "memory");         // one head's queries at a time: registers
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = tb + fa_row(lane, i);
                if (t < a.T && j0 + row <= a.pos + t) a.score[(i64)t * a.stride + j0 + row] = tot[i];
            }
        }
    }
}
