// Attention of a pass whose tokens belong to several chats (--slots). Included by muse.cpp, whose parts it uses.
//
// Every row has a place of its own: `pos` where its chat's part of the pass begins, `row` which token of that part it is, `first` the
// position in the shared memory where its chat's keys begin. `a.tree` has the branches of each chat, by the numbers of its own rows, so a
// token goes through the arithmetic that it would in a pass of its chat alone: same bits.
// at, parts: where a row's shares of the result lie, and how many there are.
#pragma once
struct JointArgs { AttnArgs a; i32 pos[16], first[16], at[16]; u8 row[16], parts[16]; };

// a_prep for the layers with a window.
KERNEL WG(128) void j_prep(JointArgs j) {
    LDS f32 r[4];
    const AttnArgs& a = j.a;
    const int g = gid(), t = gidy(), d = tid(), key = g - HEADS, pos = j.pos[t] + a.tree.depth[t], slot = j.first[t] + (j.pos[t] + j.row[t]) % a.ring;
    const f32* y = a.y + (i64)t * QKGV;
    const f32 x = y[key < 0 ? g * HD + d : 2 * HEADS * HD + key * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + 1e-5f);
    f32 o = x * k * (key < 0 ? a.wq : a.wk)[d];
    if (a.turns) {
        f32 mate = as_f32(xmask<1>(as_u32(o)));
        __asm__ volatile("" : "+v"(mate));               // as in a_prep
        const double turn = (double)pos * a.turns[d >> 1];
        const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
        const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
        o = d & 1 ? mate * sn + o * cs : o * cs - mate * sn;
    }
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = o; return; }
    a.k[((i64)slot * KEYH + key) * HD + d] = (f16)o;
    a.v[(((i64)(slot >> 2) * KEYH + key) * HD + d) * 4 + (slot & 3)] = (f16)y[(2 * HEADS + KEYH + key) * HD + d];
}
// a_flash
KERNEL WG(64) void j_flash(JointArgs j) {
    LDS f32 ex[2][2][8][32];
    const int t = gidy();
    const i64 from = (i64)j.first[t] * KEYH * HD;          // `first` is a multiple of 4: the values lie as far on as the keys
    one_token<2, false, KV_F16, 1>(j.a, gid(), t, ex, j.pos[t], from);
}
// a_sum and a_long_sum: the same as `join`, but a row's shares lie where it says.
template <bool BACK> DEV __attribute__((always_inline)) void join_row(const JointArgs& j) {
    const AttnArgs& a = j.a;
    const int h = gid(), t = gidy(), d = tid(), PARTS = j.parts[t];
    const i64 at = (i64)j.at[t] * HEADS + h;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < PARTS; ++s) mx = __builtin_fmaxf(mx, a.dots[(at + s * HEADS) * 2]);
    f32 sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < PARTS; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[(at + s * HEADS) * 2] - mx);
        sum += w * a.dots[(at + s * HEADS) * 2 + 1];
        o += w * a.part[(at + s * HEADS) * HD + d];
    }
    f16 v;
    if constexpr (BACK) { LDS f32 turn[HD]; v = (f16)(hadamard(o * (1.0f / 16384.0f) / sum, turn) * (1.0f / 16.0f) * sigmoid(a.y[(i64)t * QKGV + (HEADS + h) * HD + d])); }
    else v = (f16)(o * (1.0f / 16384.0f) / sum * sigmoid(a.y[(i64)t * QKGV + (HEADS + h) * HD + d]));
    a.x[((i64)t * HEADS + h) * HD + d] = v;
    if (!a.sx) return;
    const f32 all = lane_sum<32>((f32)v);
    if ((d & 31) == 0) a.sx[(h * 4 + (d >> 5)) * 16 + slot_of(t)] = all;
}
KERNEL WG(128) void j_sum(JointArgs j) { join_row<false>(j); }
KERNEL WG(128) void j_sum_back(JointArgs j) { join_row<true>(j); }
