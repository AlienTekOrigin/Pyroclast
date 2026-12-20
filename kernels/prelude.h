// Pyroclast GPU prelude: the few HIP keywords and gfx1100 builtins the kernels use, without the HIP headers.
#pragma once

#define KERNEL extern "C" __attribute__((global))
#define DEV static __attribute__((device)) __attribute__((always_inline)) inline
#define LDS __attribute__((shared))
#define WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
typedef _Float16 f16;
typedef float f32;

typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x4 __attribute__((ext_vector_type(4)));
typedef f16 f16x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));

extern "C" __attribute__((device)) float __ocml_tanh_f32(float);
extern "C" __attribute__((device)) float __ocml_log1p_f32(float);
extern "C" __attribute__((device)) float __ocml_exp_f32(float);
extern "C" __attribute__((device)) float __ocml_log_f32(float);
extern "C" __attribute__((device)) float __ocml_erfc_f32(float);

DEV u32 tid() { return __builtin_amdgcn_workitem_id_x(); }                 // thread in the workgroup
DEV u32 gid() { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 gidy() { return __builtin_amdgcn_workgroup_id_y(); }
// Orders local (LDS) memory only: every barrier here hands LDS data from one wave to another. A fence over global memory
// as well would flush the first-level cache twice per barrier.
DEV void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

DEV u32 as_u32(f32 x) { return __builtin_bit_cast(u32, x); }
DEV f32 as_f32(u32 x) { return __builtin_bit_cast(f32, x); }

// ---- cross-lane moves in one wave32 (DPP, no memory) ----
template <int MASK> DEV u32 xmask(u32 v) {                                  // lane ^ MASK, MASK in 1..15
    return __builtin_amdgcn_update_dpp(v, v, 0x160 + MASK, 0xF, 0xF, true);
}
DEV u32 swap16(u32 v) {                                                     // lane ^ 16
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
}
// Sum over each group of N consecutive lanes (N = 1, 2, 4, 8, 16, 32); every lane gets the result.
template <int N> DEV f32 lane_sum(f32 v) {
    if constexpr (N >= 2) v += as_f32(xmask<1>(as_u32(v)));
    if constexpr (N >= 4) v += as_f32(xmask<2>(as_u32(v)));
    if constexpr (N >= 8) v += as_f32(xmask<4>(as_u32(v)));
    if constexpr (N >= 16) v += as_f32(xmask<8>(as_u32(v)));
    if constexpr (N >= 32) v += as_f32(swap16(as_u32(v)));
    return v;
}

// ---- host-visible (coherent) memory ----
DEV u32 host_load(const volatile u32* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
DEV void host_store(volatile u32* p, u32 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }