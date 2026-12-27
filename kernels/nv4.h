// Writing NVFP4 numbers: the keys and values of --kv nvfp4, for Qwen4 and NemoChonk. The rule in plain Rust is in src/qwen4/kvq.rs.
#pragma once
#include "gemv.h"

// The largest over each 16 or 32 lanes: of whole numbers, which sizes of floats are.
template <int N> DEV u32 lane_max(u32 v) {
    const auto mx = [&](u32 o) { v = o > v ? o : v; };
    mx(xmask<1>(v)); mx(xmask<2>(v)); mx(xmask<4>(v)); mx(xmask<8>(v));
    if constexpr (N == 32) mx(swap16(v));
    return v;
}
// The code of the scale nearest to s; `ue4m3` reads it as half of that.
DEV u32 to_ue4m3(f32 s) {
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 0x7E;
    if (s < 0.015625f) { const int m = (int)__builtin_rintf(s * 512.0f); return m < 1 ? 1 : m > 8 ? 8 : m; }
    const u32 b = as_u32(s);
    int e = (int)(b >> 23) - 120, m = (int)__builtin_rintf((f32)(b & 0x7FFFFFu) * (1.0f / 1048576.0f));
    if (m == 8) { m = 0; ++e; }
    const u32 c = (u32)e << 3 | (u32)m;
    return c >= 0x7F ? 0x7E : c;
}
// x is one of 256 elements, one per thread. byte: this thread's element and the one four further on (for the threads of the first four
// of eight); scale: that of its 16 elements.
struct Code4 { u32 byte, scale; };
DEV Code4 nv4_code(f32 x) {
    // llama.cpp's and Ember's rule: the largest element becomes 6 times the scale (12 times its half)
    const f32 ax = __builtin_fabsf(x);
    const u32 c = to_ue4m3(as_f32(lane_max<16>(as_u32(ax))) / 6.0f);
    const f32 d = ue4m3(c);
    const f32 r = d > 0.0f ? ax / d : 0.0f;
    u32 m = r < 0.5f ? 0 : r < 1.5f ? 1 : r < 2.5f ? 2 : r < 3.5f ? 3 : r < 5.0f ? 4 : r < 7.0f ? 5 : r < 10.0f ? 6 : 7;
    if (x < 0.0f && m) m |= 8;
    return {m | xmask<4>(m) << 4, c};
}
// Four elements from the lower (or upper) halves of w's bytes, before scaling; exact in f16, times their scale too.
DEV f16x4 nv4_four(u32 w, bool upper) {
    const u32 h = upper ? mx_hi(w >> 4, w) : mx_hi(w, w << 4);
    return __builtin_bit_cast(f16x4, (u32x2){__builtin_amdgcn_perm(0u, h, 0x010C000Cu), __builtin_amdgcn_perm(0u, h, 0x030C020Cu)});
}
