// Times the shapes of shapes.inc, job by job (see device.hip). In each job all must give the bits of the first one.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define HIP(c) do { auto e = (c); if (e != hipSuccess) { fprintf(stderr, "%s: %s\n", #c, hipGetErrorString(e)); exit(1); } } while (0)
struct Sh { int job, tw, nw, p, q, ks; const char* name; };
#define S(J, TW, NW, P, Q, KS, Z, A) {J, TW, NW, P, Q, KS, "s_" #J "_" #TW "_" #NW "_" #P "_" #Q "_" #KS "_" #Z "_" #A},
const Sh shapes[] = {
#include "shapes.inc"
};
int main(int argc, char** argv) {
    const int gpu = atoi(argv[2]), EX = 128; const char* only = argc > 4 ? argv[4] : "01234";
    HIP(hipSetDevice(gpu));
    size_t fr, tot; HIP(hipMemGetInfo(&fr, &tot));
    if (fr < (size_t)4 << 30) { fprintf(stderr, "GPU %d is in use\n", gpu); return 1; }
    hipModule_t mod; HIP(hipModuleLoad(&mod, argv[1]));
    std::mt19937 rng(7); std::normal_distribution<float> nd;
    auto up = [](const void* p, size_t n) { void* d; HIP(hipMalloc(&d, n)); HIP(hipMemcpy(d, p, n, hipMemcpyHostToDevice)); return d; };
    for (int job = 0; job < 5; job++) {
        if (!strchr(only, '0' + job)) continue;
        const int K = job < 2 || job == 4 ? 3072 : job == 2 ? 768 : 4096, N = job == 0 ? 18688 : job == 1 ? 3072 : job == 2 ? 4096 : job == 3 ? 768 : 256, T = argc > 3 && atoi(argv[3]) ? atoi(argv[3]) : job < 2 || job == 4 ? 2048 : 128;
        const int used = job ? N : 9312, E = job < 2 || job == 4 ? 1 : EX; const size_t blocks = (size_t)E * N * K / 32;
        std::vector<unsigned> w(blocks * (job == 4 ? 16 : job < 2 ? 8 : 4)); for (auto& v : w) v = rng();
        if (job == 4) { auto h = (_Float16*)w.data(); for (size_t i = 0; i < w.size() * 2; i++) h[i] = (_Float16)(nd(rng) * 0.05f); }
        std::vector<_Float16> x((size_t)E * T * K), s(job < 2 ? blocks : blocks / 2);
        for (auto& v : s) v = (_Float16)((1 + rng() % 100) * 1e-5f);
        if (job >= 2) { auto b = (unsigned char*)s.data(); for (size_t i = 0; i < blocks; i++) b[i] = 118 + rng() % 5; }
        for (auto& v : x) v = (_Float16)(nd(rng) * 0.1f);
        const size_t yb = (size_t)E * T * (job ? N : 18528) * (job == 3 ? 4 : 2);
        void *dw = up(w.data(), w.size() * 4), *ds = up(s.data(), s.size() * 2), *dx = up(x.data(), x.size() * 2), *dy; HIP(hipMalloc(&dy, yb));
        std::vector<const Sh*> v; for (auto& h : shapes) if (h.job == job) v.push_back(&h);
        const int count = v.size(); std::vector<hipFunction_t> f(count); for (int i = 0; i < count; i++) HIP(hipModuleGetFunction(&f[i], mod, v[i]->name));
        auto launch = [&](int i) {
            const Sh& h = *v[i]; const int nn = h.nw * h.q * 16, tt = h.tw * h.p * 16, r = (used + nn - 1) / nn, t = E == 1 ? (T + tt - 1) / tt : E; const bool rows = E > 1 || r <= 2 * t;
            struct { void *w, *s, *x, *y; int T, rows; } a{dw, ds, dx, dy, T, rows}; size_t n = sizeof a;
            void* cfg[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &a, HIP_LAUNCH_PARAM_BUFFER_SIZE, &n, HIP_LAUNCH_PARAM_END};
            HIP(hipModuleLaunchKernel(f[i], rows ? r : t, rows ? t : r, 1, h.tw * h.nw * 32, 1, 1, 0, nullptr, nullptr, cfg));
        };
        std::vector<char> ref, got(yb); std::vector<bool> ok(count);
        for (int i = 0; i < count; i++) { HIP(hipMemset(dy, 0, yb)); launch(i); HIP(hipMemcpy(got.data(), dy, yb, hipMemcpyDeviceToHost)); if (!i) ref = got; ok[i] = got == ref; }
        size_t nz = 0, bad = 0; if (job == 3) for (size_t i = 0; i < yb / 4; i++) { float z = ((float*)ref.data())[i]; nz += z != 0; bad += z - z != 0; } else for (size_t i = 0; i < yb / 2; i++) { float z = ((_Float16*)ref.data())[i]; nz += z != 0; bad += z - z != 0; }
        printf("job %d: %d tokens%s, %zu outputs not zero of %zu, %zu not finite\n", job, T, E > 1 ? " x 128 experts" : "", nz, (size_t)E * T * used, bad);
        hipEvent_t a, b; HIP(hipEventCreate(&a)); HIP(hipEventCreate(&b)); std::vector<std::vector<float>> t(count);
        for (int round = -4; round < 24; round++) for (int j = 0; j < count; j++) {
            const int i = (j + round + 4) % count; HIP(hipEventRecord(a, nullptr)); for (int r = 0; r < 8; r++) launch(i); HIP(hipEventRecord(b, nullptr)); HIP(hipEventSynchronize(b));
            float ms; HIP(hipEventElapsedTime(&ms, a, b)); if (round >= 0) t[i].push_back(ms / 8);
        }
        float base = 0;
        for (int i = 0; i < count; i++) { std::sort(t[i].begin(), t[i].end()); const float m = t[i][12]; if (!i) base = m; printf("  %-24s %8.4f ms  p10 %.4f p90 %.4f  %+6.1f%%  %5.1f TFLOP/s  %s\n", v[i]->name, m, t[i][2], t[i][21], (m / base - 1) * 100, 2.0 * E * T * used * K / m / 1e9, ok[i] ? "same bits" : "DIFFERENT"); }
        for (void* p : {dw, ds, dx, dy}) HIP(hipFree(p));
    }
}
