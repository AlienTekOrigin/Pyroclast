#include "mx256.h"
constexpr int N = 4096, K = 768, blocks = N * K / 32;

// As in beside(), the group has eight independent waves, or one for
// the standalone measurement. Return pre-activation values for exact checks.
template<int R, int Threads>
DEV void project(const u8* w, const u8* s, const float* x, float* y) {
    const int e = gidy(), wave = gid() * (Threads / 32) + tid() / 32;
    w += e * blocks * 16;
    s += e * blocks;
    auto store = [&](int r, float v) { y[e * N + r] = v; };
    if constexpr (R == 0) gemv<MX4,8,3,16,1,false>(w,s,x+e*K,wave,N,store);
    else mx256_up<R>(w,s,x+e*K,wave,store);
}
#define VARIANT(R,W) KERNEL WG(W) void rows##R##x##W(const u8* w,const u8* s,const float* x,float* y){project<R,W>(w,s,x,y);}
VARIANT(4,32)
VARIANT(8,32)
VARIANT(0,256)
VARIANT(4,256)
VARIANT(8,256)
VARIANT(16,256)
