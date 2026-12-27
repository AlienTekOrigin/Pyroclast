#include "prelude.h"
DEV int index_mx(int row,int b) {
    return (row/TILE*24+b)*TILE+row%TILE;
}
#include "gemm.h"
constexpr int N=4096,K=768,B=K/32;
KERNEL WG(128) void prefill(const u8* w,const u8* s,const f16* x,float* y) {
    LDS Tile<64,256,32> m;
    Acc<4,4> a;
    int e=gidy(),r0=gid()*256;
    gemm<MX4,1,4,4,4,32>(m,w+e*N*B*16,s+e*N*B,K,r0,N,64,
        [&](int t){return x+(e*64+t)*K;},a);
    gemm_out<1>(a,[&](int t,int r,float v){y[(e*64+t)*N+r0+r]=v;});
}
KERNEL WG(32) void decode(const u8* w,const u8* s,const float* x,float* y) {
    int e=gidy();
    gemv<MX4,8,3,16,1,false>(w+e*N*B*16,s+e*N*B,x+e*K,gid(),N,
        [&](int r,float v){y[e*N+r]=v;});
}
