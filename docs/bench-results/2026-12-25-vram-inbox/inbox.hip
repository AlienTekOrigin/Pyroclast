#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#define OK(call) do { auto rc=(call); if(rc!=hipSuccess){fprintf(stderr,"%s: %s\n",#call,hipGetErrorString(rc));exit(1);} }while(0)
using U=unsigned;
constexpr int width=768*8;
struct Box { U flag[64]; U data[4][width]; };
__device__ U pattern(U r,U seq,U i){return (seq*2654435761u)^(i*65537u)^(r<<31);}
__global__ void test(Box* mine,Box* peer,U rank,U rounds,U* errors){
    U lane=threadIdx.x, bad=0;
    for(U k=1;k<=rounds;k++){
        U seq=0xfffff800u+k,slot=seq%4,n=768u<<(k%4);
        if((k%37)==rank) __builtin_amdgcn_s_sleep(100);
        for(U i=lane;i<n;i+=blockDim.x)peer->data[slot][i]=pattern(rank,seq,i);
        __threadfence_system();
        __syncthreads();
        if(!lane){
            __hip_atomic_store(peer->flag,seq,__ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
            U tries=0;
            while(int(__hip_atomic_load(mine->flag,__ATOMIC_ACQUIRE,__HIP_MEMORY_SCOPE_SYSTEM)-seq)<0){
                if(++tries==100000){atomicAdd(errors,1u);break;}
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __threadfence_system();
        for(U i=lane;i<n;i+=blockDim.x)bad+=mine->data[slot][i]!=pattern(1-rank,seq,i);
        __syncthreads();
        if(__syncthreads_or(*errors!=0))break;
    }
    if(bad)atomicAdd(errors,bad);
}
int main(){
    Box* b[2];U* errors[2];hipStream_t s[2];
    for(int d:{0,1}){
        OK(hipSetDevice(d));int can=0;OK(hipDeviceCanAccessPeer(&can,d,1-d));if(!can)return 2;
        OK(hipDeviceEnablePeerAccess(1-d,0));
        OK(hipStreamCreateWithFlags(&s[d],hipStreamNonBlocking));
        OK(hipExtMallocWithFlags((void**)&b[d],sizeof(Box),hipDeviceMallocUncached));
        U init=0xfffff800u;OK(hipMemcpy(b[d],&init,sizeof(init),hipMemcpyHostToDevice));
        OK(hipMalloc(&errors[d],4));OK(hipMemset(errors[d],0,4));OK(hipDeviceSynchronize());
    }
    for(int d:{0,1}){OK(hipSetDevice(d));test<<<1,256,0,s[d]>>>(b[d],b[1-d],d,16384,errors[d]);OK(hipGetLastError());}
    U total=0;
    for(int d:{0,1}){
        OK(hipSetDevice(d));OK(hipStreamSynchronize(s[d]));U e;
        OK(hipMemcpy(&e,errors[d],4,hipMemcpyDeviceToHost));total+=e;
        printf("rank %d: 16384 rounds, errors=%u\n",d,e);
    }
    return total!=0;
}
