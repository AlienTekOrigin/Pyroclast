// Candidate shapes for the split GDP projection of prompts (p_gdp_half_tiled): see run.cpp.
#include "gemm.h"
constexpr int H = 3072, GDIM = 18528, GALPHA = 18432;
DEV int gdp_channel(int local, int rank) {
    if (local < 6144) return local + (local / 1536 + rank) * 1536;
    return 12288 + local - 6144 + ((local - 6144) / 768 + rank) * 768;
}
struct Args { const u8* w; const u8* s; const f16* x; void* y; i32 T, rows; };
// JOB 0: the split GDP projection (Q8T), 1: a dense matrix 3072 x 3072 (Q8), 2 and 3: W1 and W2 of 128 experts with T tokens each, 4: the router (F16P)
// The last number: 0 `gemm`, 1 `gemm_ahead`, 2 the same with SKIP
template <int JOB, int TW, int NW, int P, int Q, int KS, bool SWZ, int AHEAD> DEV void shape(const Args& a) {
    constexpr int TT = TW * P * 16, NN = NW * Q * 16, FMT = JOB == 0 ? Q8T : JOB == 1 ? Q8 : JOB == 2 ? MX4 : JOB == 3 ? MX4C : F16P;
    constexpr int K = JOB < 2 || JOB == 4 ? 3072 : JOB == 2 ? 768 : 4096, N = JOB == 0 ? GDIM : JOB == 1 ? 3072 : JOB == 2 ? 4096 : JOB == 3 ? 768 : 256;
    LDS Tile<TT, NN, KS> m;
    const int i = (a.rows ? gid() : gidy()) * NN, tg = (a.rows ? gidy() : gid());
    const int r0 = JOB ? i : i == 9216 ? GALPHA : gdp_channel(i, 0), t0 = JOB < 2 || JOB == 4 ? tg * TT : 0;
    const i64 e = JOB < 2 || JOB == 4 ? 0 : tg;
    const u8 *w = a.w + e * (K * N / 2), *s = a.s + e * (K * N / 32);
    Acc<P, Q> c;
    const auto xrow = [&](int t) { return a.x + (e * a.T + t0 + t) * K; };
    if constexpr (AHEAD) gemm_ahead<FMT, TW, NW, P, Q, KS, SWZ, AHEAD == 2>(m, w, s, K, r0, N, a.T - t0, xrow, c);
    else gemm<FMT, TW, NW, P, Q, KS, SWZ>(m, w, s, K, r0, N, a.T - t0, xrow, c);
    gemm_out<TW, P, Q>(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= N) return;
        const i64 at = (e * a.T + t0 + t) * N + r0 + r;
        if constexpr (JOB == 3) ((f32*)a.y)[at] = v; else ((f16*)a.y)[at] = (f16)v;
    });
}
#define S(J, TW, NW, P, Q, KS, Z, A) KERNEL WG(TW * NW * 32) void s_##J##_##TW##_##NW##_##P##_##Q##_##KS##_##Z##_##A(Args a) { shape<J, TW, NW, P, Q, KS, Z, A>(a); }
#include "shapes.inc"
