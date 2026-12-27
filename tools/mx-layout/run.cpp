#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#define HIP(call) do { auto err=(call); if(err!=hipSuccess){ fprintf(stderr,"%s: %s\n",#call,hipGetErrorString(err)); exit(1); }}while(0)
using Byte = unsigned char;
constexpr int E=128, N=4096, B=24, K=B*32, T=64, blocks=E*N*B;

template<class A> void* upload(const std::vector<A>& v){
    void* p;
    HIP(hipMalloc(&p,v.size()*sizeof(A)));
    HIP(hipMemcpy(p,v.data(),v.size()*sizeof(A),hipMemcpyHostToDevice));
    return p;
}

struct Layout {
    int tile,adj;
    int rows=64,threads=0;
    void *w,*s;
    hipFunction_t fn[2];
    std::string name;
    void adapt(const std::string& dir,const Layout& source){
        w=source.w;
        s=source.s;
        name="rows"+std::to_string(rows)+"x"+std::to_string(threads);
        hipModule_t mod;
        HIP(hipModuleLoad(&mod,(dir+"/decode.co").c_str()));
        HIP(hipModuleGetFunction(fn+1,mod,name.c_str()));
    }
    void setup(const std::string& dir,const std::vector<Byte>& src){
        name="t"+std::to_string(tile)+"a"+std::to_string(adj);
        hipModule_t mod;
        HIP(hipModuleLoad(&mod,(dir+"/"+name+".co").c_str()));
        HIP(hipModuleGetFunction(fn,mod,"prefill"));
        HIP(hipModuleGetFunction(fn+1,mod,"decode"));
        std::vector<Byte> codes(blocks*16), scales(blocks);
        for(int r=0;r<E*N;r++)for(int b=0;b<B;b++){
            int at=(r/tile*B+b)*tile+r%tile;
            auto base=src.data()+(r/N)*N*B*17;
            int off=(r%N)*B+b;
            scales[at]=base[N*B*16+off];
            auto in=base+off*16;
            auto out=codes.data()+at*16;
            if(adj) std::memcpy(out,in,16);
            else for(int j=0;j<16;j++){
                int shift=4*(j%2);
                out[j]=((in[j/2]>>shift)&15)|((in[8+j/2]>>shift)<<4);
            }
        }
        w=upload(codes);
        s=upload(scales);
    }
};

int main(int argc,char** argv){
    if(argc!=3)return 1;
    std::vector<Byte> src(blocks*17);
    if(fread(src.data(),1,src.size(),stdin)!=src.size())return 2;
    int gpu=atoi(argv[2]);
    HIP(hipSetDevice(gpu));
    hipDeviceProp_t props;
    HIP(hipGetDeviceProperties(&props,gpu));
    printf("GPU %d %s %s\n",gpu,props.name,props.gcnArchName);
#ifdef ADAPT
    Layout variants[]={{1,0},{256,0},{256,0,4,32},{256,0,8,32},{1,0,0,256},
                       {256,0,4,256},{256,0,8,256},{256,0,16,256}};
#else
    Layout variants[]={{1,0},{1,1},{4,0},{8,0},{16,0},{32,0},{256,0},{256,1}};
#endif
    constexpr int count=sizeof(variants)/sizeof(Layout);
    for(auto& v:variants){
        if(v.threads)v.adapt(argv[1],variants[v.tile==1?0:1]);
        else v.setup(argv[1],src);
    }
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<_Float16> x(E*T*K);
    std::vector<float> xf(E*K);
    for(auto& f:x)f=normal(rng);
    for(int e=0;e<E;e++)for(int k=0;k<K;k++)xf[e*K+k]=x[e*T*K+k];
    void* input[]={upload(x),upload(xf)};
    void* y;
    HIP(hipMalloc(&y,E*T*N*sizeof(float)));
    hipEvent_t start,end;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&end));
#ifdef ADAPT
    for(int mode:{0,1,2}){
        const int experts=mode?10:128;
        const bool rotate=mode==2;
        const int d=1;
#else
    for(int d:{0,1}){
        const int experts=E;
        const bool rotate=false;
#endif
        auto launch=[&](Layout& v,int offset){
            auto w=(Byte*)v.w+offset*N*B*16;
            auto s=(Byte*)v.s+offset*N*B;
            void* args[]={&w,&s,input+d,&y};
            int threads=v.threads?v.threads:(d?32:128);
            int rows=v.rows?v.rows:64;
            HIP(hipModuleLaunchKernel(v.fn[d],d?N/rows/(threads/32):16,experts,1,threads,1,1,0,nullptr,args,nullptr));
        };
        std::vector<float> out(experts*N*(d?1:T)),ref;
        size_t bytes=out.size()*sizeof(float);
        for(auto& v:variants){
            HIP(hipMemset(y,255,bytes));
            launch(v,rotate?110:0);
            HIP(hipMemcpy(out.data(),y,bytes,hipMemcpyDeviceToHost));
            if(ref.empty()){
                for(float z:out)if(!std::isfinite(z))return 3;
                ref=out;
            }
            if(memcmp(ref.data(),out.data(),bytes)){
                fprintf(stderr,"%s %s mismatch\n",d?"decode":"prefill",v.name.c_str());
                return 4;
            }
        }
        printf("%s%s: %zu finite outputs per layout; all bit identical\n",d?"decode":"prefill",rotate?" rotating":"",out.size());
        const int reps=d?24:6;
        std::vector<float> times[count];
        for(int round=-8;round<32;round++)for(int j=0;j<count;j++){
            int i=(round+8+j)%count;
            HIP(hipEventRecord(start,nullptr));
            for(int r=0;r<reps;r++)launch(variants[i],rotate?(r%12)*10:0);
            HIP(hipEventRecord(end,nullptr));
            HIP(hipEventSynchronize(end));
            float ms;
            HIP(hipEventElapsedTime(&ms,start,end));
            if(round>=0)times[i].push_back(ms*1000/reps);
        }
        for(int i=0;i<count;i++){
            auto& a=times[i];
            std::sort(a.begin(),a.end());
            printf("%s us/launch median %.3f p10 %.3f p90 %.3f\n",
                   variants[i].name.c_str(),(a[15]+a[16])/2,a[3],a[28]);
        }
    }
}
