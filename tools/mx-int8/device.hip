#include "gemm.h"
constexpr int N=4096, K=768, B=K/32, T=64;
using V = int __attribute__((ext_vector_type(4)));
using D = int __attribute__((ext_vector_type(8)));
// Twice E2M1, including negative zero. Select positive/negative lookup per byte.
DEV int unpack(u32 v) {
    u32 c=v&0x07070707, mask=((v>>3)&0x01010101)*255;
    return (__builtin_amdgcn_perm(0x0c080604,0x03020100,c)&~mask)
         | (__builtin_amdgcn_perm(0xf4f8fafc,0xfdfeff00,c)&mask);
}
#define ARGS const u32x4* w,const u8* s,const f16* x,const float* xf,const V* q,const float* scale,float* y
KERNEL WG(128) void baseline(ARGS) {
    LDS Tile<T,256,32> m;
    Acc<4,4> a;
    int e=gidy(), r0=gid()*256;
    gemm<MX4,1,4,4,4,32>(m,(const u8*)(w+e*N*B),s+e*N*B,K,r0,N,T,
        [&](int t){return x+(e*T+t)*K;},a);
    gemm_out<1>(a,[&](int t,int r,float v){y[(e*T+t)*N+r0+r]=v;});
}
template<bool packed> DEV void matrix(ARGS) {
    int lane=tid(), n=lane%16, row=gid()%128*32, token=gidy()*T+gid()/128*32;
    Acc<2,2> a={};
    for(int b=0;b<B;b++){
        V lo[2],hi[2]; float ws[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            int z=packed ? (gidy()*B+b)*N+row+16*i+n : (gidy()*N+row+16*i+n)*B+b;
            u32x4 v=w[z];
            ws[i]=0.5f*e8m0(s[z]);
            #pragma unroll
            for(int k=0;k<4;k++){lo[i][k]=unpack(v[k]);hi[i][k]=unpack(v[k]>>4);}
        }
        #pragma unroll
        for(int j=0;j<2;j++){
            int z=packed ? (gidy()*B+b)*T+token%T+16*j+n : (token+16*j+n)*B+b;
            float xs=scale[z];
            #pragma unroll
            for(int i=0;i<2;i++){
                D d=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,q[2*z],true,lo[i],D{},false);
                d=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,q[2*z+1],true,hi[i],d,false);
                #pragma unroll
                for(int k=0;k<8;k++){
                    u32 f=__builtin_amdgcn_ds_bpermute(4*mm_token(0,lane,k),__builtin_bit_cast(u32,xs));
                    a.c[j][i][k]+=d[k]*ws[i]*as_f32(f);
                }
            }
        }
    }
    gemm_out<1>(a,[&](int t,int r,float v){y[(token+t)*N+row+r]=v;});
}
KERNEL WG(32) void integer(ARGS) { matrix<false>(w,s,x,xf,q,scale,y); }
KERNEL WG(32) void packed(ARGS) { matrix<true>(w,s,x,xf,q,scale,y); }
KERNEL WG(32) void decode(ARGS) {
    int e=gidy();
    gemv<MX4,8,3,16,1,false>((const u8*)(w+e*N*B),s+e*N*B,xf+e*T*K,gid(),N,
        [&](int r,float v){y[e*N+r]=v;});
}
KERNEL WG(32) void dot(ARGS) {
    int e=gidy(), l=tid();
    #pragma unroll 1
    for(int r=0;r<16;r++){
        int row=e*N+gid()*64+r*4+l/8;
        float v=0;
        #pragma unroll
        for(int b=0;b<3;b++){
            int off=(l%8)*3+b,z=row*B+off,t=e*T*B+off;
            u32x4 a=w[z];
            int d=0;
            #pragma unroll
            for(int k=0;k<4;k++){
                d=__builtin_amdgcn_sudot4(true,unpack(a[k]),true,q[2*t][k],d,false);
                d=__builtin_amdgcn_sudot4(true,unpack(a[k]>>4),true,q[2*t+1][k],d,false);
            }
            v+=d*(0.5f*e8m0(s[z]))*scale[t];
        }
        v=lane_sum<8>(v);
        if(l%8==0)y[row]=v;
    }
}
