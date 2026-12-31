#define KERNEL extern "C" __attribute__((amdgpu_kernel))
typedef unsigned u32; typedef unsigned long u64;
static __attribute__((device,always_inline)) inline u32 tid(){ return __builtin_amdgcn_workitem_id_x(); }
struct A { u32* p; u32 step; };
// Each step adds 1 where it finds exactly `step`, otherwise it leaves a mark that never goes away. Reads what the last step wrote in another group.
extern "C" __attribute__((device,amdgpu_kernel,amdgpu_flat_work_group_size(256,256))) void inc(A a){
  const u32 i=__builtin_amdgcn_workgroup_id_x()*256+tid(); const u32 v=a.p[i]; a.p[i]= v==a.step ? v+1 : 0x80000000u|v; }
// Reads the neighbour group's cell of the array the last step wrote, writes the other array.
struct B { const u32* in; u32* out; u32 step, n; };
extern "C" __attribute__((device,amdgpu_kernel,amdgpu_flat_work_group_size(256,256))) void hop(B b){
  const u32 i=__builtin_amdgcn_workgroup_id_x()*256+tid(); const u32 v=b.in[(i+256*7+13)%b.n]; b.out[i]= v==b.step ? v+1 : 0x80000000u|v; }
