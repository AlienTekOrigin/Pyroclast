// Dependent steps on one queue: (1) one AQL packet each, as HIP does, (2) the same without cache scopes, (3) lists of PM4 commands. Checks every result.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <chrono>
#include <vector>
typedef uint32_t u32; typedef uint64_t u64;
#define CK(x) do{ hsa_status_t s_=(x); if(s_!=HSA_STATUS_SUCCESS&&s_!=HSA_STATUS_INFO_BREAK){const char*m="?";hsa_status_string(s_,&m);printf("%s: %s\n",#x,m);exit(1);} }while(0)
static std::vector<hsa_agent_t> gpus; static hsa_agent_t cpu; static hsa_amd_memory_pool_t vram,sys; static bool gv=false,gs=false;
struct K{ u64 obj; u32 group,priv,karg; };
int main(int c,char**v){ int dev=c>1?atoi(v[1]):0; CK(hsa_init());
  CK(hsa_iterate_agents([](hsa_agent_t a,void*){hsa_device_type_t t;hsa_agent_get_info(a,HSA_AGENT_INFO_DEVICE,&t); if(t==HSA_DEVICE_TYPE_GPU)gpus.push_back(a); else if(t==HSA_DEVICE_TYPE_CPU)cpu=a; return HSA_STATUS_SUCCESS;},0));
  hsa_agent_t g=gpus[dev]; char nm[64]; hsa_agent_get_info(g,HSA_AGENT_INFO_NAME,nm); printf("agent %s\n",nm);
  hsa_amd_agent_iterate_memory_pools(g,[](hsa_amd_memory_pool_t p,void*){hsa_amd_segment_t s;u32 f;hsa_amd_memory_pool_get_info(p,HSA_AMD_MEMORY_POOL_INFO_SEGMENT,&s); if(s==HSA_AMD_SEGMENT_GLOBAL){hsa_amd_memory_pool_get_info(p,HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS,&f); if((f&HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED)&&!gv){vram=p;gv=true;}} return HSA_STATUS_SUCCESS;},0);
  hsa_amd_agent_iterate_memory_pools(cpu,[](hsa_amd_memory_pool_t p,void*){hsa_amd_segment_t s;u32 f;hsa_amd_memory_pool_get_info(p,HSA_AMD_MEMORY_POOL_INFO_SEGMENT,&s); if(s==HSA_AMD_SEGMENT_GLOBAL){hsa_amd_memory_pool_get_info(p,HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS,&f); if((f&HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT)&&!gs){sys=p;gs=true;}} return HSA_STATUS_SUCCESS;},0);
  hsa_code_object_reader_t rd; hsa_file_t fd=open(v[2],O_RDONLY); CK(hsa_code_object_reader_create_from_file(fd,&rd));
  hsa_executable_t ex; CK(hsa_executable_create_alt(HSA_PROFILE_FULL,HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,0,&ex)); CK(hsa_executable_load_agent_code_object(ex,g,rd,0,0)); CK(hsa_executable_freeze(ex,0));
  auto get=[&](const char*n){ hsa_executable_symbol_t s; CK(hsa_executable_get_symbol_by_name(ex,n,&g,&s)); K k; hsa_executable_symbol_get_info(s,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,&k.obj); hsa_executable_symbol_get_info(s,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,&k.group); hsa_executable_symbol_get_info(s,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,&k.priv); hsa_executable_symbol_get_info(s,HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,&k.karg); return k; };
  K hop=get("hop.kd");
  hsa_queue_t*q; CK(hsa_queue_create(g,16384,HSA_QUEUE_TYPE_SINGLE,0,0,UINT32_MAX,UINT32_MAX,&q));
  const int N=2000; void *x[2]; const u32 cap=1<<20; for(auto&p:x) CK(hsa_amd_memory_pool_allocate(vram,cap*4,0,&p));
  char*ka; CK(hsa_amd_memory_pool_allocate(sys,N*64,0,(void**)&ka)); CK(hsa_amd_agents_allow_access(1,&g,0,ka));
  u32*ib; const size_t ibn=1<<20; CK(hsa_amd_memory_pool_allocate(sys,ibn*4,HSA_AMD_MEMORY_POOL_EXECUTABLE_FLAG,(void**)&ib)); CK(hsa_amd_agents_allow_access(1,&g,0,ib));
  u32*back; CK(hsa_amd_memory_pool_allocate(sys,cap*4,0,(void**)&back)); CK(hsa_amd_agents_allow_access(1,&g,0,back));
  hsa_signal_t done; CK(hsa_signal_create(1,0,0,&done));
  auto push=[&](const void*pk){ u64 w=hsa_queue_add_write_index_relaxed(q,1); while(w-hsa_queue_load_read_index_scacquire(q)>=q->size); u32*d=(u32*)q->base_address+(w%q->size)*16; memcpy(d+1,(const u32*)pk+1,60); __atomic_store_n(d,*(const u32*)pk,__ATOMIC_RELEASE); return w; };
  auto wait=[&]{ while(hsa_signal_wait_scacquire(done,HSA_SIGNAL_CONDITION_LT,1,UINT64_MAX,HSA_WAIT_STATE_ACTIVE)>0); };
  const char*names[]={"AQL, agent scopes","AQL, no scopes","PM4 list, flush + invalidate","PM4 list, flush only"};
  for(u32 groups:{1u,96u,768u}) for(int mode=0;mode<4;++mode) for(int per:{40,400}){ if(mode<2&&per!=40)continue; double best=1e9; u32 bad=0;
    for(int rep=0;rep<7;++rep){ const u32 n=groups*256; hsa_amd_memory_fill(x[0],0,n); hsa_amd_memory_fill(x[1],0,n); hsa_signal_store_relaxed(done,1);
      struct Arg{void*in,*out;u32 step,n;}; for(int i=0;i<N;++i){ Arg a{x[i&1],x[~i&1],(u32)i,n}; memcpy(ka+i*64,&a,sizeof a); }
      auto t0=std::chrono::steady_clock::now(); u64 last=0;
      if(mode<2){ for(int i=0;i<N;++i){ hsa_kernel_dispatch_packet_t p{}; int sc=(mode==0||i==N-1||i==0)?(i==N-1?HSA_FENCE_SCOPE_SYSTEM:HSA_FENCE_SCOPE_AGENT):HSA_FENCE_SCOPE_NONE; p.header=(HSA_PACKET_TYPE_KERNEL_DISPATCH<<HSA_PACKET_HEADER_TYPE)|(1<<HSA_PACKET_HEADER_BARRIER)|(sc<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|(sc<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE); p.setup=1; p.workgroup_size_x=256;p.workgroup_size_y=p.workgroup_size_z=1;p.grid_size_x=groups*256;p.grid_size_y=p.grid_size_z=1;p.group_segment_size=hop.group;p.kernel_object=hop.obj;p.kernarg_address=ka+i*64; if(i==N-1)p.completion_signal=done; last=push(&p); if(i%16==15) hsa_signal_store_screlease(q->doorbell_signal,last);} }
      else { const char*kd=(const char*)hop.obj; const u64 pc=(hop.obj+*(const int64_t*)(kd+16))>>8; const u32 r3=*(u32*)(kd+44),r1=*(u32*)(kd+48),r2=*(u32*)(kd+52)|(((hop.group+511)/512)<<15); const uint16_t props=*(uint16_t*)(kd+56);
        if(rep==0&&groups==1) { static bool once=false; if(!once){once=true;printf("props %x rsrc1 %x rsrc2 %x rsrc3 %x priv %u\n",props,r1,r2,r3,hop.priv);} } if((props&0x7f)!=8||hop.priv){printf("kernel needs more than its arguments\n");return 1;}
        u32 at=0; for(int i=0;i<N;i+=per){ const u32 from=at; auto E=[&](u32 d){ib[at++]=d;}; auto H=[&](u32 op,u32 dws){E(3u<<30|(dws-1)<<16|op<<8);}; auto SH=[&](u32 reg,std::initializer_list<u32> d){H(0x76,d.size()+1);E(reg-0x2C00);for(u32 y:d)E(y);};
          auto ACQ=[&](u32 gcr){H(0x58,7);E(0);E(0xffffffff);E(0xffffff);E(0);E(0);E(0xA);E(gcr);};
          ACQ(1<<7|1<<8|1<<9);
          for(int j=i;j<i+per&&j<N;++j){ const u64 k=(u64)(ka+j*64); SH(0x2E0C,{(u32)pc,(u32)(pc>>32)}); SH(0x2E12,{r1,r2}); SH(0x2E28,{r3}); SH(0x2E18,{0}); SH(0x2E15,{0}); SH(0x2E40,{(u32)k,(u32)(k>>32)}); SH(0x2E04,{0,0,0,256,1,1});
            H(0x15,4);E(groups);E(1);E(1);E(1|1<<2|((props>>10&1)<<15));
            H(0x46,1);E(7|4<<8); if(mode==2) ACQ(1<<8|1<<9); }
          struct{uint16_t h,v;u32 jump[4],rem,res[8];hsa_signal_t s;} p{}; static_assert(sizeof p==64); const u64 a=(u64)(ib+from); p.h=(HSA_PACKET_TYPE_VENDOR_SPECIFIC<<HSA_PACKET_HEADER_TYPE)|(1<<HSA_PACKET_HEADER_BARRIER)|(HSA_FENCE_SCOPE_AGENT<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|(HSA_FENCE_SCOPE_AGENT<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE); p.v=1; p.jump[0]=3u<<30|2<<16|0x3F<<8;p.jump[1]=(u32)a;p.jump[2]=a>>32;p.jump[3]=(at-from)|1<<23;p.rem=0xA; last=push(&p); hsa_signal_store_screlease(q->doorbell_signal,last);} 
        hsa_barrier_and_packet_t b{}; b.header=(HSA_PACKET_TYPE_BARRIER_AND<<HSA_PACKET_HEADER_TYPE)|(1<<HSA_PACKET_HEADER_BARRIER)|(HSA_FENCE_SCOPE_SYSTEM<<HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)|(HSA_FENCE_SCOPE_SYSTEM<<HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE); b.completion_signal=done; last=push(&b); }
      hsa_signal_store_screlease(q->doorbell_signal,last); wait(); double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count(); if(us<best)best=us;
      hsa_signal_t cs; hsa_signal_create(1,0,0,&cs); CK(hsa_amd_memory_async_copy(back,cpu,x[N&1],g,n*4,0,0,cs)); while(hsa_signal_wait_scacquire(cs,HSA_SIGNAL_CONDITION_LT,1,UINT64_MAX,HSA_WAIT_STATE_ACTIVE)>0); hsa_signal_destroy(cs); for(u32 i=0;i<n;++i) bad+=back[i]!=(u32)N; }
    printf("%4u groups  %-30s %3d per list: %.3f us per step, wrong cells %u\n",groups,names[mode],mode<2?1:per,best/N,bad); fflush(stdout); }
  hsa_shut_down(); }
