// The layers of the DFly2.1 guesser in one launch, for a block of T tokens: the last one that is known and blanks behind it. They are built like the
// attention and the dense half of the model, so most of it is hy4crew.h's, with the guesser's matrices and buffers in a FrontLayer:
// `st` the state, `attn.norm` and `ffn.norm` the norms before the two halves, `routed` what the second half gave; `idx` of the arguments holds the
// cells of the chat that the model's own layer has chosen. An entry with only `todo` 1 ends the last layer and gives the normed state.
#pragma once
enum GuessStep { G_IN, G_FIRST, G_NORMS, G_SECOND, G_QUERIES, G_HEADS, G_GATE, G_GATED, G_OUTPUT, G_BACK, G_GLU, G_DOWN, G_STEPS };
constexpr int GUESS_CELLS = TOP_K_CELLS + MOST_TOKENS;

template <int T> DEV void guess_quit(const FrontArgs& a) {
    for (int i = 0; i < T * H; i += 64) layer_of(a).st[i] = __builtin_nanf("");
    clear_next(a);
}
// What a half gave, in parts of its columns, goes to the state, normed first if it has a norm; then the state's norm is the next half's input.
DEV void guess_state(f32* red, f32* h, const f32* gave, int segs, const f32* gave_norm, const f32* norm, f32* y) {
    constexpr int N = H / CREW;
    const int l = here();
    f32 v[N], x[N] = {}, ss = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int e = l + i * CREW;
        v[i] = h[e];
        if (gave) { x[i] = gave[(i64)e * segs]; if (segs > 1) x[i] += gave[(i64)e * segs + 1]; }
        ss += x[i] * x[i];
    }
    if (gave) {
        const f32 r = gave_norm ? rsqrt(crew_sum(red, ss) / (f32)H + NORM_EPS) : 1.0f;
#pragma unroll
        for (int i = 0; i < N; ++i) { const int e = l + i * CREW; v[i] += gave_norm ? x[i] * r * gave_norm[e] : x[i]; h[e] = v[i]; }
    }
    ss = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) ss += v[i] * v[i];
    const f32 r = rsqrt(crew_sum(red, ss) / (f32)H + NORM_EPS);
#pragma unroll
    for (int i = 0; i < N; ++i) y[l + i * CREW] = v[i] * r * norm[l + i * CREW];
}
// Every token looks at the chosen cells of the chat and at the block up to itself.
template <int T> DEV void guess_heads(const FrontArgs& a, u32* room, int g, int groups) {
    const FrontLayer& f = layer_of(a);
    const int l = here(), all = T * HEADS_SPARSE;
    auto& h = *(HeadLds<CREW, GUESS_CELLS>*)room;
    static_assert(sizeof(h) / 4 + GUESS_CELLS <= 14400);
    u32* cells = room + sizeof(h) / 4;
    const u32* chosen = a.chosen;
    for (int i = l; i < GUESS_CELLS; i += CREW) {
        const u32 c = i < TOP_K_CELLS ? chosen[i] : 0;
        cells[i] = i >= TOP_K_CELLS ? (u32)(a.at[0] + i - TOP_K_CELLS) : c >= (u32)a.at[0] ? NO_CELL : c;
    }
    barrier();
#pragma unroll 1
    for (int at = g; at - g < (all + groups - 1) / groups * groups; at += groups) {
        const bool in = at < all;
        const int i = in ? at : 0, head = i % HEADS_SPARSE, t = i / HEADS_SPARSE;
        mla_head<CREW>(h, f.qcur + (i64)i * KEY_LEN, a.chat[0] + a.kv, in ? TOP_K_CELLS + t + 1 : 0, f.sinks[head], f.vw + (i64)head * VAL_MLA * KVR, f.vs + (i64)head * (VAL_MLA * KVR / 16), 0, in ? f.lat + (i64)i * VAL_MLA : nullptr, nullptr, [&](int c) { return cells[c]; });
    }
}
// One layer. False: it gave up. As in front_layer, those who are not needed for the heads read the gate meanwhile.
template <int T> DEV bool guess_layer(u64 args, u32* room, bool* on, int g, int groups, int part, u64 from) {
    if (g == 0) { const FrontArgs& a = fresh<FrontArgs>(args); clear_next(a); if (here() == 0 && a.clock) a.clock[0] = __builtin_readsteadycounter(); }
    f32* red = (f32*)room;
    constexpr int AHEAD = T == 1 ? SPAN : 2;
    u32 goal = 0, goal_part = 0;
    int tick = 1;
#pragma unroll 1
    for (int step = G_IN; step < G_STEPS; ++step) {
        const FrontArgs& a = fresh<FrontArgs>(args);
        const FrontLayer& f = layer_of(a);
        u32* const taken = a.meet + a.turn * CREW_WORDS + MEET_TAKEN + step;
        const bool some = step >= G_FIRST && step <= G_HEADS;
        const int l = here(), n = some ? part : groups, me = (l >> 5) * n + g, waves = n * 32;
        if (some && g >= part) {
            rows_ahead<T, AHEAD>(a, f.first + 5, 1, (l >> 5) * (groups - part) + g - part, (groups - part) * 32, taken - step + G_GATE, nullptr, [](bool) {});
            step = G_GATE - 1;
            continue;
        }
        const auto matrices = [&](const RowJob* jobs, int count, int mine, int dealt) INLINE { rows_ahead<T, AHEAD>(a, jobs, count, mine, dealt, taken, nullptr, [](bool) {}); };
        switch (step) {
            case G_IN: case G_BACK: {
                const bool first = step == G_IN;
#pragma unroll 1
                for (int t = g; t < T; t += groups)
                    guess_state(red, f.st + (i64)t * H, first ? a.todo & 1 ? f.routed + (i64)t * H : nullptr : f.attn_out + (i64)t * H * f.output.segs, first ? 1 : f.output.segs, first ? nullptr : f.post_norm, first ? f.attn.norm : f.ffn.norm, f.xn + (i64)t * H);
                break;
            }
            case G_FIRST: matrices(f.first + 1, 2, me, waves); break;
            case G_NORMS:
#pragma unroll 1
                for (int i = g; i < 2 * T; i += n) { const int t = i % T; if (i < T) norm1024(red, f.qr_raw + (i64)t * CREW * PARTS, f.q_norm, f.qr + (i64)t * CREW); else front_key(a, t, red); }
                break;
            case G_SECOND: matrices(f.second, 1, me, waves); break;
            case G_QUERIES: front_queries<T>(a, me, waves); break;
            case G_HEADS: guess_heads<T>(a, room, g, n); break;
            case G_GATE: if (part == groups) matrices(f.first + 5, 1, me, waves); else if (g < part) matrices(f.first + 5, 1, -1, (groups - part) * 32); break;
            case G_GATED: for (int i = g * CREW + l; i < T * HEADS_SPARSE * VAL_MLA; i += groups * CREW) f.lat[i] *= sigmoid(f.gate[i]); break;
            case G_OUTPUT: matrices(&f.output, 1, me, waves); break;
            case G_GLU: matrices(f.third + 3, 1, me, waves); break;
            case G_DOWN: matrices(&f.down, 1, me, waves); break;
            default: break;
        }
        if (!gather(a, on, some ? MEET_PART : MEET_HERE, some ? goal_part : goal, n, g == 0, tick, from)) return false;
        if (!(a.todo & 2)) break;
    }
    return true;
}
