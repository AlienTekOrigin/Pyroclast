#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#define HIP(call) do { auto err=(call); if(err!=hipSuccess){ fprintf(stderr,"%s: %s\n",#call,hipGetErrorString(err)); exit(1); }}while(0)
template<class A> void* upload(const std::vector<A>& data){
    void* p;
    size_t bytes=data.size()*sizeof(A);
    HIP(hipMalloc(&p,bytes));
    HIP(hipMemcpy(p,data.data(),bytes,hipMemcpyHostToDevice));
    return p;
}
int main(int argc,char** argv){
    if(argc!=3 && argc!=4) return 1;
    bool packed=argc==4;
    int gpu=atoi(argv[2]);
    HIP(hipSetDevice(gpu));
    hipDeviceProp_t props;
    HIP(hipGetDeviceProperties(&props,gpu));
    printf("GPU %d %s %s\n",gpu,props.name,props.gcnArchName);
    hipModule_t mod;
    HIP(hipModuleLoad(&mod,argv[1]));
    constexpr int E=128,N=4096,T=64,K=768,B=K/32;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<unsigned char> w(E*N*K/2),s(E*N*B);
    for(auto& v:w)v=rng();
    for(auto& v:s)v=119+rng()%4;
    std::vector<_Float16> x(E*T*K);
    std::vector<float> xf(x.size()),scale(E*T*B);
    std::vector<signed char> q(x.size());
    for(int i=0;i<E*T*B;i++){
        float peak=0;
        for(int j=i*32;j<i*32+32;j++){
            xf[j]=x[j]=normal(rng);
            peak=std::max(peak,fabsf(xf[j]));
        }
        scale[i]=peak/127;
        for(int j=i*32;j<i*32+32;j++)q[j]=lrintf(xf[j]/scale[i]);
    }
    void* p[]={upload(w),upload(s),upload(x),upload(xf),upload(q),upload(scale),nullptr};
    HIP(hipMalloc(&p[6],E*T*N*sizeof(float)));
    void* args[7];
    for(int i=0;i<7;i++)args[i]=p+i;
    const char* names[]={"baseline",packed?"packed":"integer","decode","dot"};
    void* alt[7];
    std::copy(p,p+7,alt);
    void* altargs[7];
    if(packed){
        auto transpose=[&](const auto& data,int rows,int width){
            auto copy=data;
            for(int e=0;e<E;e++)for(int r=0;r<rows;r++)for(int b=0;b<B;b++)
                std::copy_n(&data[((e*rows+r)*B+b)*width],width,&copy[((e*B+b)*rows+r)*width]);
            return upload(copy);
        };
        alt[0]=transpose(w,N,16);
        alt[1]=transpose(s,N,1);
        alt[4]=transpose(q,T,32);
        alt[5]=transpose(scale,T,1);
        for(int i=0;i<7;i++)altargs[i]=alt+i;
    }
    int grid[]={16,256,64,64};
    hipFunction_t fn[4];
    for(int i=0;i<4;i++)HIP(hipModuleGetFunction(fn+i,mod,names[i]));
    auto launch=[&](int i){
        HIP(hipModuleLaunchKernel(fn[i],grid[i],E,1,i?32:128,1,1,0,nullptr,packed&&i==1?altargs:args,nullptr));
    };
    hipEvent_t start,end;
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&end));
    for(int pair:{0,2}){
        if(packed && pair)break;
        std::vector<float> out(E*N*(pair?1:T)),ref(out.size());
        for(int i=pair;i<pair+2;i++){
            HIP(hipMemset(p[6],255,out.size()*sizeof(float)));
            launch(i);
            HIP(hipMemcpy(out.data(),p[6],out.size()*sizeof(float),hipMemcpyDeviceToHost));
            if(i==pair)ref=out;
            double err=0,power=0;
            for(size_t j=0;j<out.size();j++){
                if(!std::isfinite(out[j]))return 2;
                err+=pow(out[j]-ref[j],2);
                power+=double(ref[j])*ref[j];
            }
            // Independent scalar check, including the quantized activation scales.
            double worst=0;
            for(int a=0;a<8192;a++){
                int j=rng()%out.size(), t=j/N, e=pair?t:t/T;
                double expected=0;
                for(int k=0;k<K;k++){
                    int b=(e*N+j%N)*B+k/32, z=(pair?e*T:t)*K+k;
                    int code=(w[b*16+k%16]>>(k%32>=16?4:0))&15;
                    const int lut[]={0,1,2,3,4,6,8,12};
                    double weight=ldexp((code&8?-1:1)*lut[code&7],s[b]-128);
                    expected+=weight*(i%2?q[z]*double(scale[z/32]):xf[z]);
                }
                worst=std::max(worst,fabs(expected-out[j]));
            }
            printf("%s relative_L2_vs_baseline=%.8f max_abs_vs_scalar=%.9g\n",names[i],sqrt(err/power),worst);
            if(worst>0.0001)return 3;
        }
        std::vector<float> times[2];
        int reps=pair?24:6;
        for(int round=-6;round<20;round++)for(int j=0;j<2;j++){
            int v=j^(round&1);
            HIP(hipEventRecord(start,nullptr));
            for(int r=0;r<reps;r++)launch(pair+v);
            HIP(hipEventRecord(end,nullptr));
            HIP(hipEventSynchronize(end));
            float ms;
            HIP(hipEventElapsedTime(&ms,start,end));
            if(round>=0) times[v].push_back(ms*1000/reps);
        }
        for(int v=0;v<2;v++){
            auto& a=times[v];
            std::sort(a.begin(),a.end());
            printf("%s us/launch median %.3f min %.3f max %.3f\n",names[pair+v],(a[9]+a[10])/2,a.front(),a.back());
        }
    }
}
