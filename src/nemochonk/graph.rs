// NemoChonk on the GPU: its kernels, their buffers, and the order in which a pass (decode) and a chunk (prompt) launch them.
// Part of engine.rs, see mod.rs.

const KX: usize = 10;
const L: usize = 768;
const I: usize = 4096;
/// Widths of a routed expert: input, middle, output; and its GPU groups per 64 tokens.
const XI: usize = L;
const XM: usize = I;
const XO: usize = L;
const XG: (u32, u32) = (16, 3);
const XT: (usize, u32) = (64, 128); // tokens of one expert per GPU group, and its threads
const XT_WIDE: (usize, u32) = (128, 256); // the same for long prompts, where most experts have that many
const WIDE_FROM: usize = 4096; // tokens of a chunk; with 2,000 it was no faster
const MAIL: usize = 4096; // bytes per mail
const LOGITS: usize = VOCAB; // floats per row of logits
const IMG: u32 = crate::tok::IMG;
const AHEAD_TOKENS: usize = usize::MAX; // no experts are fetched ahead: too many are missing per layer, it made nothing faster
const TURNS: bool = false; // the threads calculate one expert after the other
const FORESEEN: usize = 0;
const WARM: usize = 0;
const WARMED: f32 = 1.0;
fn touch(_: &Model, _: usize, _: usize, _: usize) { unreachable!() }
const HINT: usize = 0; // where in a mail the guess at the next layer's experts is; 0: there is none
const SSD_CHUNK: usize = 8192; // the longest chunk of a prompt if some experts stay on the SSD
const MAX_PARTS: usize = 12; // of the staging ring while a prompt is read
const ABATCH: usize = 128; // prompt tokens per attention batch
const SEEN: usize = 2048; // pairs the draft head attends to
const NO_PART: MixPart = MixPart { w: 0, rows: 0, fmt: 0 };
use super::model::{MixPart, Parts, FEW, SHORT}; // the draft head only proposes the most common tokens: the first rows of the output head
const KV_BLOCK: usize = 8 * KV_POS * 1280;
/// Bytes of a block of 4096 positions of context. Keys and values at 4 bits are Qwen4's alone.
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::F16 { Ok(KV_BLOCK) } else { Err(format!("--kv {}: NemoChonk keeps its keys and values as f16 only", kv.name())) } }
fn kv_kv_block(kv: Kv) -> usize { if kv == Kv::F16 { KV_KV_BLOCK } else { 0 } }
fn kv_kv_layer(kv: Kv) -> usize { if kv == Kv::F16 { KV_KV_LAYER } else { 0 } }
fn kv_stage_layer(kv: Kv) -> usize { if kv == Kv::F16 { KV_KV_LAYER } else { 0 } }
/// Streamed KV layout: the indexer keys stay in VRAM; K and V of each block live in the window ring or host spill.
const KV_LAYERS: usize = 8;
const KV_IDX_LAYER: usize = KV_POS * 128 * 2;
const KV_IDX_BLOCK: usize = KV_LAYERS * KV_IDX_LAYER;
const KV_KV_LAYER: usize = KV_POS * (2 * 256) * 2;
const KV_KV_BLOCK: usize = KV_LAYERS * KV_KV_LAYER;
const TOPN: usize = 2048;
const SHARES: bool = false; // no kernels for it
const DRAFT_WORTH: f32 = 0.5; // a draft expert in VRAM only makes a guess better, a main one saves the CPU its work
const DRAFT_LEAVES: bool = false;
const VT: usize = 8; // most tokens in one decode pass: one real token and the guesses
const DRAFTS: usize = 3; // guesses in a row from the draft head; text that was seen before may fill the whole pass
/// Tokens and milliseconds per pass, without and with guesses, until some have been timed; and the longest that one counts.
const PACE: [(f32, f32); 2] = [(1.0, 8.5), (1.6, 10.5)];
const SLOW: f32 = 40.0;
const RING: usize = 9; // recurrent states: one before and one after every token of a pass; kernels know this number too
const FEW_STATES: usize = RING; // the same on every card
const ONE_STATE: bool = false;
const ROOMY: usize = 0;
const CONV: usize = 16896 * 3 * 4;
const SSM: usize = 24 * 64 * 128 * 4;
const STATE: usize = 32 * (CONV + SSM);

#[repr(C)] #[derive(Clone, Copy)] struct Gemv { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32, /// only the kernels for i-quants look at them
    parts: Parts }
#[repr(C)] #[derive(Clone, Copy)] struct Wide { st: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, wr: [f32; 3], rt: [f32; 3], r1: [f32; 3], r2: [f32; 3], eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, st: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Router { gate: Ptr, dw: Ptr, ds: Ptr, x: Ptr, logits: Ptr, lat: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, bias: Ptr, lat: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { sw: Ptr, ss: Ptr, sx: Ptr, sy: Ptr, arena: Ptr, route: Ptr, ex: Ptr, ey: Ptr, /// Kind::number; only the kernels for i-quants look at it
    kind: i32, /// the shared expert's matrix, if it is not Q8
    sm: MixPart }
#[repr(C)] #[derive(Clone, Copy)] struct Merge { route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, seq: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: [Ptr; RING], c: Ptr, s: Ptr, ring: i32, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpBeside { g: GdpA, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct PrepBeside { a: AttnA, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct Gemm { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, rows: i32, parts: Parts }
#[repr(C)] #[derive(Clone, Copy)] struct Gate { gate: Ptr, x: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, lat: Ptr, inter: Ptr, part: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMerge { wts: Ptr, on_gpu: Ptr, part: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGdp { x: Ptr, c: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, conv_in: Ptr, conv_out: Ptr, ssm_in: Ptr, ssm_out: Ptr, o: Ptr, t: i32, eps: f32, prep: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct AttnA { x: Ptr, kv: Ptr, q: Ptr, iw: Ptr, nw: Ptr, nb: Ptr, y: Ptr, score: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32 }
/// For the search deep in a long chat, see kernels/search.h.
#[repr(C)] #[derive(Clone, Copy)] struct Sift { x: Ptr, kv: Ptr, iw: Ptr, v: Ptr, at: Ptr, cnt: Ptr, th: Ptr, few: Ptr, out: Ptr, layer: i32, pos: i32, t: i32, stride: i32, step: i32, nf: i32 }
/// From this position on the sifted search is faster than scoring and sorting everything (RX 7900 XTX).
const SIFT_FROM: usize = 131072;
/// Every how many positions one is scored for the limit. At SIFT_FROM that makes 8192, four times as many as get chosen.
const SIFT_STEP: usize = 16;
/// Not on RDNA 2, which has no matrix units. PYROCLAST_SEARCH=whole turns it off, for measuring: the lists are the same either way.
fn sifting() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| !hip::gpu().rdna2() && std::env::var("PYROCLAST_SEARCH").as_deref() != Ok("whole"))
}
impl Sift {
    const SEG: usize = 512;
    const SEGS: usize = 2048;
    /// How many positions to score for the limit: all tokens of a batch from `pos` on see them.
    fn few(pos: usize, step: usize) -> usize { pos / step / 16 * 16 }
    /// Bytes per token of a batch.
    fn row(stride: usize) -> usize { stride.next_multiple_of(Self::SEG) * 6 + Self::SEGS * 2 }
    /// The most tokens per search. More at once is faster: every launch has its fixed cost.
    const MOST: usize = 512;
    /// How many tokens to search for at once, before position `end`: their lists and rows fit in `rows` bytes, the sample in `few`.
    fn tokens(rows: usize, few: usize, end: usize) -> usize {
        ((rows - Self::MOST * TOPN * 4) / Self::row(end)).min(few / (Self::few(end, SIFT_STEP) * 4 + 4)).min(Self::MOST).max(64) / 64 * 64
    }
    /// For the sample of `t` tokens from x.pos on, at `at`.
    fn sample(x: &AttnA, t: usize, step: usize, at: Ptr) -> Sift {
        Sift { x: x.x, kv: x.kv, iw: x.iw, v: 0, at: 0, cnt: 0, th: at, few: at + (t * 4) as Ptr, out: 0, layer: x.layer, pos: x.pos, t: t as i32, stride: 0, step: step as i32, nf: Self::few(x.pos as usize, step) as i32 }
    }
    /// For the search of the batch `x`, with limits that lie at `th`; `at`: room for x.t rows.
    fn batch(x: &AttnA, th: Ptr, at: Ptr) -> Sift {
        let (t, stride) = (x.t as usize, (x.stride as usize).next_multiple_of(Self::SEG));
        let cnt = at + (t * stride * 4) as Ptr;
        Sift { x: x.x, kv: x.kv, iw: x.iw, v: at, at: cnt + (t * Self::SEGS * 2) as Ptr, cnt, th, few: 0, out: x.list, layer: x.layer, pos: x.pos, t: x.t, stride: stride as i32, step: 0, nf: 0 }
    }
    fn limits(&self, s: &Stream, few: Kernel, floor: Kernel) {
        s.launch(few, (groups(self.nf as usize, 16), 1), 32, self);
        s.launch(floor, (self.t as u32, 1), 256, self);
    }
    fn search(&self, s: &Stream, sift: Kernel, best: Kernel) {
        s.launch(sift, (groups(self.t as usize, 64), groups((self.pos + self.t) as usize, Self::SEG)), 256, self);
        s.launch(best, (self.t as u32, 1), 256, self);
    }
}
#[repr(C)] #[derive(Clone, Copy)] struct AttnAS { x: Ptr, kv: Ptr, q: Ptr, iw: Ptr, nw: Ptr, nb: Ptr, y: Ptr, score: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32, win_base: Ptr, spill: Ptr, win_mask: u32, first: u32, stage: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PrepBesideS { a: AttnAS, f: FfnA }
#[derive(Clone, Copy)] struct SpillKernels { d_prep_s: Kernel, p_prep_s: Kernel, p_idx_score_s: Kernel, p_idx_tiles_s: Kernel, a_dot_s: Kernel, p_dot_tiles_s: Kernel, a_val_s: Kernel, p_attn_exact_s: Kernel, d_idx_score_s: [Kernel; VT], d_prep_beside_s: [Kernel; VT] }
impl SpillKernels {
    fn new(m: &Module) -> SpillKernels {
        SpillKernels {
            d_prep_s: m.get("d_attn_prep_s"), p_prep_s: m.get("p_attn_prep_s"), p_idx_score_s: m.get("p_idx_score_s"), p_idx_tiles_s: m.get("p_idx_tiles_s"),
            a_dot_s: m.get("a_dot_s"), p_dot_tiles_s: m.get("p_dot_tiles_s"), a_val_s: m.get("a_val_s"), p_attn_exact_s: m.get("p_attn_exact_s"),
            d_idx_score_s: std::array::from_fn(|i| m.get(&format!("d_idx_score_s_t{}", i + 1))),
            d_prep_beside_s: std::array::from_fn(|i| m.get(&format!("d_prep_beside_s_t{}", i + 1))),
        }
    }
}
#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, xs: i32, os: i32, eps: f32 }

kernels! {
    d_few d_wide p_wide d_embed d_route d_table
    d_merge d_gdp p_gemm p_gemm_act p_gate p_route p_expert1 p_expert2 p_expert1_wide p_expert2_wide p_merge p_conv p_gdp p_gdp_blocks p_gdp_scan p_gdp_exact p_attn_exact p_gdp_norm d_attn_prep p_attn_prep d_idx_norm
    p_idx_norm p_idx_score p_idx_tiles p_sift_few p_sift_floor p_sift p_sift_best p_dot_tiles t_row a_dot a_soft a_val d_attn_sum p_attn_sum t_hist t_pick t_count t_emit v_put s_adjust s_max s_gum s_sum s_pick d_token
    d_copy d_flag d_stamp m_norm m_norm_many m_norm_half m_sum m_pick
}

// Decode kernels that exist once per number of tokens in the pass; index with T - 1.
batch_kernels! { d_gemv_768 d_gemv_1536 d_gemv_3072 d_gemv_3072_act d_gemv_4096 d_gemv_6144 d_gemv_12288 d_router d_ffn1 d_ffn2 d_idx_score d_gdp_beside d_prep_beside }

/// How prompts are read: PYROCLAST_PROMPT = fp32 (token by token, without the matrix units) or exact (the recurrence and the
/// attention in f64, slow), both for measuring; otherwise the matrix units.
#[derive(Clone, Copy, PartialEq)]
enum Prompt { Tiles, Fp32, Exact }
fn prompt_kind() -> Prompt {
    static P: std::sync::OnceLock<Prompt> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("PYROCLAST_PROMPT").as_deref() {
        Ok("fp32") => { eprintln!("prompts: FP32 kernels"); Prompt::Fp32 }
        Ok("exact") => { eprintln!("prompts: linear attention and attention exact (f64), slow"); Prompt::Exact }
        _ => Prompt::Tiles,
    })
}
/// Bytes that `p_gdp_blocks` writes per 16 tokens.
const BLOCK: usize = 24 * 4768 * 2;

/// `pyroclast beside-test`: the experts' first layers inside the launches of the mixer, alone on made-up weights, against the
/// separate launches: the bits must be equal.
pub fn beside_test() -> Result<(), String> {
    let module = Module::load(hip::gpu().nemochonk())?;
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    const SLOTS: usize = 64;
    let (nib, scl) = (4096 * 768 / 2, 4096 * 768 / 32);
    let slot = 2 * (nib + scl);
    let mut arena = vec![0u8; SLOTS * slot];
    for (i, b) in arena.chunks_mut(8).enumerate() { let at = i * 8 % (nib + scl); let v = rnd().to_le_bytes(); for (x, v) in b.iter_mut().zip(v) { *x = if at < nib { v } else { 118 + v % 6 }; } }
    let floats: Vec<f32> = (0..1 << 21).map(|_| (rnd() >> 40) as f32 / 8388608.0 - 1.0).collect();
    let below: Vec<f32> = floats.iter().take(64).map(|v| -v.abs() - 0.1).collect();
    let (sw, ss): (Vec<u64>, Vec<u16>) = ((0..I * H / 8).map(|_| rnd()).collect(), (0..I * H / 32).map(|_| crate::gguf::f32_to_f16(1e-3)).collect());
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let (da, df, db, dw, ds) = (up(arena.as_ptr(), arena.len()), up(floats.as_ptr() as _, floats.len() * 4), up(below.as_ptr() as _, 256), up(sw.as_ptr() as _, I * H), up(ss.as_ptr() as _, ss.len() * 2));
    let routes: Vec<Ptr> = (0..6).map(|_| {
        let r: Vec<u32> = (0..VT).flat_map(|_| { let mut r = vec![0u32; 31]; for k in 0..KX { let v = rnd(); r[21 + k] = if v % 5 == 0 { u32::MAX } else { (v >> 8) as u32 % SLOTS as u32 }; } r }).collect();
        up(r.as_ptr() as _, r.len() * 4)
    }).collect();
    let st: [Ptr; RING] = std::array::from_fn(|_| up(floats.as_ptr() as _, CONV + SSM));
    let (ey, sy, o, kv, q, iw) = (hip::malloc(VT * KX * I * 4), hip::malloc(VT * I * 4), hip::malloc(VT * 4096 * 4), hip::malloc(KV_BLOCK), hip::malloc(VT * 4096 * 4), hip::malloc(VT * 16));
    let mut bad = vec![];
    for gdp in [true, false] {
        for t in 1..=VT {
            let kernel = |n: &str| module.get(&format!("{n}_t{t}"));
            let (mut want, mut line) = (vec![], format!("{} {t} token(s)", if gdp { "recurrence          " } else { "attention, prepare  " }));
            for new in [false, true] {
                let mut best = f64::MAX;
                let zero = |p: Ptr, n: usize| s.zero(p, n);
                zero(ey, VT * KX * I * 4); zero(sy, VT * I * 4); zero(o, VT * 4096 * 4); zero(kv, KV_BLOCK); zero(q, VT * 4096 * 4);
                for _ in 0..8 {
                    s.sync();
                    let (t0, rounds) = (Instant::now(), 24);
                    for r in 0..rounds {
                        let f = FfnA { sw: dw, ss: ds, sx: df, sy, arena: da, route: routes[r % routes.len()], ex: df, ey, kind: 0, sm: NO_PART };
                        let g = GdpA { x: df, conv: df, a: db, dt: df, norm: df, out: o, st, c: 0, s: CONV as Ptr, ring: 0, t: t as i32, eps: 1e-6 };
                        let a = AttnA { x: df, kv: kv + KV_BLOCK as Ptr, /* its end: positions count down from there */ q, iw, nw: df, nb: df, y: o, score: 0, list: 0, dots: 0, part: 0, layer: 0, pos: 5, t: t as i32, chunk: 32, stride: 0, eps: 1e-6 };
                        let more = t as u32 * 80;
                        match (gdp, new) {
                            (true, false) => s.launch(module.get("d_gdp"), (24, 1), 256, &g),
                            (true, true) => s.launch(kernel("d_gdp_beside"), (24 + more, 1), 256, &GdpBeside { g, f }),
                            (false, false) => s.launch(module.get("d_attn_prep"), (t as u32, 1), 256, &a),
                            (false, true) => s.launch(kernel("d_prep_beside"), (t as u32 + more, 1), 256, &PrepBeside { a, f }),
                        }
                        s.launch(kernel("d_ffn1"), (if new { 1024 } else { 1024 + groups(t * 640, 3) }, 1), 96, &f);
                    }
                    s.sync();
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / rounds as f64);
                }
                let mut all = vec![];
                let mut parts = vec![(ey, VT * KX * I), (sy, VT * I), (o, VT * 4096), (q, VT * 4096), (kv, KV_BLOCK / 4)];
                if gdp { parts.extend(st.iter().map(|p| (*p, (CONV + SSM) / 4))); }
                for (p, n) in parts { let mut v = vec![0u32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); all.extend(v); }
                if all[..I * KX].iter().all(|v| *v == 0) || all[..VT * KX * I].iter().any(|v| !f32::from_bits(*v).is_finite()) { bad.push(format!("{t} tokens: no usable numbers")); }
                line += &format!("  {} {best:5.1} us", if new { "together" } else { "apart" });
                if new { if want == all { line += "  same bits"; } else { line += "  DIFFERENT"; bad.push(format!("{t} tokens, recurrence {gdp}")); } } else { want = all; }
            }
            println!("{line}");
        }
    }
    if bad.is_empty() { println!("beside-test: PASS"); Ok(()) } else { Err(format!("beside-test: {}", bad.join(", "))) }
}

/// GPU groups for the second layers of a token's experts: rows of i-quants are read whole, 16 per group; of MXFP4 only the columns that count.
fn second_groups(k: maths::Kind) -> u32 { (KX * if k.mx() { 6 } else { L / 16 }) as u32 }

/// Part of `pyroclast iq-test`: the kernels for files with experts in i-quants, and the processor's, on made-up experts against f64.
pub fn iq_test() -> Result<(), String> {
    use super::experts::{pack2, Kind, E, SLOT, W_SCL};
    use crate::gguf::{f16_to_f32, f32_to_f16, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS};
    let module = Module::load(hip::gpu().nemochonki())?;
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut bits = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let mut fail = false;
    let mut told = |what: &str, got: &[f32], want: &[f64], limit: f64| {
        let (mut e, mut b) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) { let d = *g as f64 - w; e += d * d; b += w * w; }
        let e = if got.len() == want.len() && b > 0.0 { (e / b).sqrt() } else { f64::NAN };
        let good = e < limit;
        fail |= !good;
        println!("  {what:52} off by {e:.1e}{}", if good { "" } else { "  <-- FAIL" });
    };
    const N: usize = 100; // tokens of a prompt
    const PAGE: usize = 3; // where the expert lies; wrong units would show
    let xh: Vec<u16> = (0..N * L).map(|_| f32_to_f16(((bits() >> 40) as f32 / 8388608.0 - 1.0) * 3.0)).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let floats = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let halves = |p: Ptr, n: usize| { let mut v = vec![0u16; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 2); s.sync(); v.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>() };
    // the shared expert's matrices, 8 bits
    let q8: Vec<u8> = (0..I * H).map(|_| (bits() % 255) as u8).collect();
    let sc: Vec<u16> = (0..I * H / 32).map(|_| f32_to_f16(1e-4 + (bits() % 100) as f32 * 1e-6)).collect();
    let xs: Vec<f32> = (0..VT * I).map(|_| (bits() >> 40) as f32 / 8388608.0 - 1.0).collect();
    let v8 = |r: usize, k: usize, x: &[f32]| (0..k).map(|i| q8[r * k + i] as i8 as f64 * f16_to_f32(sc[(r * k + i) / 32]) as f64 * x[i] as f64).sum::<f64>();
    let (dxh, dxf, dq, dsc, dxs) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4), up(q8.as_ptr(), q8.len()), up(sc.as_ptr() as _, sc.len() * 2), up(xs.as_ptr() as _, xs.len() * 4));
    let (ey, part, sy, inter, st) = (hip::malloc(VT * KX * I * 4), hip::malloc(N * KX * L * 4), hip::malloc(VT * I * 4), hip::malloc(N * I * 2), hip::malloc((CONV + SSM) * 2));
    let act = |v: f64| if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 };
    let kinds = [(IQ3_S, IQ3_XXS), (IQ3_XXS, IQ3_S), (IQ3_S, IQ2_S), (IQ2_XXS, IQ1_M), (IQ2_XS, IQ2_XXS), (IQ2_S, IQ2_XS), (IQ1_M, IQ3_S)].map(|(a, d)| Kind::of(a, d).unwrap());
    for k in kinds.into_iter().chain([Kind::MX]) {
        let kind = k.number();
        println!("experts: types {} and {} (kind {kind})", k.up, k.down);
        let mut b = vec![0u8; PAGE * 4096 + k.size() + 4096];
        let e = unsafe { b.as_mut_ptr().add(PAGE * 4096) };
        let mut small = || bits() as u32;
        let (mut w1, mut w2) = (vec![], vec![]);
        if k.mx() {
            let file: Vec<u8> = (0..2 * W_SCL * 17).map(|i| if i % 17 == 0 { 116 + (small() % 5) as u8 } else { small() as u8 }).collect();
            unsafe { super::model::pack1(&file[..W_SCL * 17], e, 0..W_SCL); pack2(file.as_ptr().add(W_SCL * 17), e.add(SLOT / 2), 0..maths::PIECES); }
            let v: Vec<f32> = file.chunks_exact(17).flat_map(|b| { let u = f32::from_bits((b[0] as u32) << 23); (0..32).map(move |i| super::experts::LUT[(b[1 + i % 16] >> (i / 16 * 4) & 15) as usize] * u).collect::<Vec<_>>() }).collect();
            (w1, w2) = (v[..I * L].to_vec(), v[I * L..].to_vec());
        } else {
            for (ty, at, w) in [(k.up, 0, &mut w1), (k.down, k.down_at(), &mut w2)] {
                let file: Vec<u8> = (0..I * L / 256).flat_map(|_| crate::muse::mixed::made_up(ty, &mut small)).collect();
                w.extend(file.chunks_exact(crate::muse::mixed::bytes(ty)).flat_map(|b| crate::muse::mixed::weights(ty, b)).map(|v| v as f32));
                unsafe { super::experts::put(ty, &file, e.add(at), 0) };
            }
        }
        let arena = up(b.as_ptr(), b.len());
        let mids: Vec<Vec<f64>> = (0..N).map(|t| (0..I).map(|r| act(w1[r * L..(r + 1) * L].iter().zip(&xf[t * L..]).map(|(a, b)| *a as f64 * *b as f64).sum())).collect()).collect();
        let outs: Vec<Vec<f64>> = mids[..VT].iter().map(|m| (0..L).map(|r| w2[r * I..(r + 1) * I].iter().zip(m).map(|(a, b)| *a as f64 * b).sum()).collect()).collect();
        // decode: every token has the expert at ranks 0 and 5, the last one also at 9
        let mut route = vec![0u32; 31 * VT];
        for t in 0..VT { for i in 0..KX { route[t * 31 + 21 + i] = if i == 0 || i == 5 || i == 9 && t == VT - 1 { PAGE as u32 } else { u32::MAX }; } }
        let r = up(route.as_ptr() as _, route.len() * 4);
        let mut alone: Vec<Vec<u32>> = vec![];
        for t in [1usize, 3, VT] {
            let f = FfnA { sw: dq, ss: dsc, sx: dxs, sy, arena, route: r, ex: dxf, ey, kind, sm: NO_PART };
            s.zero(ey, VT * KX * I * 4); s.zero(part, VT * KX * L * 4);
            s.launch(module.get(&format!("d_ffn1_t{t}")), (1024 + groups(t * 640, 3), 1), 96, &f);
            s.sync();
            let mid = floats(ey, t * KX * I);
            s.launch(module.get(&format!("d_ffn2_t{t}")), (768 + t as u32 * second_groups(k), 1), 128, &FfnA { ex: ey, ey: part, ..f });
            s.sync();
            let (out, shared) = (floats(part, t * KX * L), floats(sy, t * H));
            let row = |v: &[f32], n: usize, t: usize, k: usize| v[(t * KX + k) * n..(t * KX + k + 1) * n].to_vec();
            told(&format!("writing, {t} token(s), first half"), &row(&mid, I, t - 1, 5), &mids[t - 1], 1e-6);
            told(&format!("writing, {t} token(s), second half"), &row(&out, L, t - 1, 5), &outs[t - 1], 2e-6);
            if k == kinds[0] { told("  the expert that all share", &shared[(t - 1) * H..], &(0..H).map(|r| v8(r, I, &xs[(t - 1) * I..t * I])).collect::<Vec<_>>(), 1e-6); }
            if t == VT && row(&out, L, t - 1, 9) != row(&out, L, t - 1, 0) { return Err("iq-test: the same expert at two ranks gives different numbers".into()); }
            // the first token's bits do not depend on the others
            let bits: Vec<u32> = row(&mid, I, 0, 0).into_iter().chain(row(&out, L, 0, 0)).map(f32::to_bits).collect();
            alone.push(bits);
            // the first halves beside the mixer
            s.zero(ey, VT * KX * I * 4); s.zero(st, (CONV + SSM) * 2);
            let g = GdpA { x: dxs, conv: st, a: dxs, dt: dxs, norm: dxs, out: part, st: [st; RING], c: 0, s: CONV as Ptr, ring: 0, t: 0, eps: 1e-6 };
            s.launch(module.get(&format!("d_gdp_beside_t{t}")), (24 + t as u32 * 80, 1), 256, &GdpBeside { g, f });
            s.sync();
            if floats(ey, t * KX * I).iter().zip(&mid).any(|(a, b)| a.to_bits() != b.to_bits()) { return Err(format!("iq-test: kind {kind}, {t} tokens: other bits beside the mixer")); }
        }
        if alone.iter().any(|a| *a != alone[0]) { return Err(format!("iq-test: kind {kind}: a token's numbers depend on the others")); }
        if !k.mx() {
            // prompt: 100 tokens, all of them with this expert at rank 3
            #[repr(C)] struct G { e: Ptr, off: u32, cnt: u32 }
            let tasks = up((0..N as u32).map(|t| t * KX as u32 + 3).collect::<Vec<_>>().as_ptr() as _, N * 4);
            let g = [G { e: arena + (PAGE * 4096) as Ptr, off: 0, cnt: 64 }, G { e: arena + (PAGE * 4096) as Ptr, off: 64, cnt: 36 }, G { e: arena + (PAGE * 4096) as Ptr, off: 0, cnt: N as u32 }];
            let g = up(g.as_ptr() as _, 48);
            let mut before = vec![];
            for (wide, first, second, n, th) in [(false, "p_expert1", "p_expert2", 2, XT.1), (true, "p_expert1_wide", "p_expert2_wide", 1, XT_WIDE.1)] {
                let x = ExpertA { groups: g + if wide { 32 } else { 0 }, tasks, lat: dxh, inter, part, kind };
                s.zero(inter, N * I * 2); s.zero(part, N * KX * L * 4);
                s.launch(module.get(first), (XG.0, n), th, &x);
                s.launch(module.get(second), (XG.1, n), th, &x);
                s.sync();
                let (m, y) = (halves(inter, N * I), floats(part, N * KX * L));
                told(if wide { "reading, 128 per group, first half" } else { "reading, first half (f16 weights and results)" }, &m, &mids.concat(), 6e-4);
                told("  second half", &(0..VT).flat_map(|t| y[(t * KX + 3) * L..(t * KX + 4) * L].to_vec()).collect::<Vec<_>>(), &outs.concat(), 6e-4);
                let bits: Vec<u32> = m.iter().chain(&y).map(|v| v.to_bits()).collect();
                if wide && bits != before { return Err(format!("iq-test: kind {kind}: 128 tokens per group give other bits than 64")); }
                before = bits;
            }
            for p in [tasks, g] { hip::free(p); }
        }
        let mut one = vec![0f32; L];
        unsafe { maths::expert(E { p: e, kind: k }, &[xf.as_ptr()], &[one.as_mut_ptr()], &mut vec![]) };
        told("processor", &one, &outs[0], 2e-6);
        for p in [arena, r] { hip::free(p); }
    }
    // the large matrices: every format alone, and beside others in one matrix; the shared expert's
    use crate::gguf::{IQ1_S, IQ4_XS, Q4_K, Q8_0};
    use crate::muse::mixed;
    let mut small = || bits() as u32;
    // a random part as the file has it, and as the loader puts it into VRAM
    let mut part_of = |ty: u32, rows: usize, k: usize| -> (Vec<u8>, MixPart) {
        let (n, mut file) = (rows * k, vec![]);
        let mut m = vec![0u8; mixed::size(ty, n)];
        let at = mixed::places(ty, n);
        let to: [*mut u8; 4] = std::array::from_fn(|i| unsafe { m.as_mut_ptr().add(at[i]) });
        for i in 0..n / 256 { let b = mixed::made_up(ty, &mut small); unsafe { mixed::store(ty, &mixed::read(ty, &b), to, i, |c| i * 8 + c) }; file.extend(b); }
        (file, MixPart { w: up(m.as_ptr(), m.len()), rows: rows as i32, fmt: mixed::kernel_format(ty) as i32 })
    };
    let row = |ty: u32, file: &[u8], r: usize, k: usize| -> Vec<f64> { let each = mixed::bytes(ty); file[r * k / 256 * each..(r + 1) * k / 256 * each].chunks_exact(each).flat_map(|b| mixed::weights(ty, b)).collect() };
    let xh: Vec<u16> = (0..N * 4096).map(|i| f32_to_f16(xs[i % xs.len()] * 1.7)).collect();
    let xw: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxw, y) = (up(xh.as_ptr() as _, xh.len() * 2), up(xw.as_ptr() as _, xw.len() * 4), hip::malloc(N * 4096 * 4));
    let none = up(vec![u32::MAX; 31 * VT].as_ptr() as _, 31 * VT * 4);
    let dot = |w: &[f64], t: usize| w.iter().zip(&xw[t * w.len()..]).map(|(a, b)| a * *b as f64).sum::<f64>();
    for (ty, name) in [(Q4_K, "Q4_K"), (IQ4_XS, "IQ4_XS"), (IQ3_S, "IQ3_S"), (IQ3_XXS, "IQ3_XXS"), (IQ2_S, "IQ2_S"), (IQ2_XS, "IQ2_XS"), (IQ2_XXS, "IQ2_XXS"), (IQ1_M, "IQ1_M"), (IQ1_S, "IQ1_S")] {
        println!("large matrices in {name}");
        for (k, parts) in [(3072usize, vec![(IQ3_S, 128usize), (ty, 256), (Q4_K, 128), (Q8_0, 96)]), (1536, vec![(ty, 256)])] {
            let (mut m, mut want) = (Mat { k, ..Mat::default() }, vec![vec![]; N]);
            for (i, &(ty, rows)) in parts.iter().enumerate() {
                let (file, p) = part_of(ty, rows, k);
                m.parts[i] = p;
                for r in 0..rows { let w = row(ty, &file, r, k); for (t, v) in want.iter_mut().enumerate() { v.push(dot(&w, t)); } }
                m.n += rows;
            }
            for t in [1usize, 3, 6, VT] {
                s.zero(y, t * m.n * 4);
                s.launch(module.get(&format!("d_gemv_{k}_t{t}")), (groups(m.n, if k == 3072 { 4 } else { 8 }), 1), 96, &Gemv { w: 0, s: 0, x: dxw, y, rows: m.n as i32, parts: m.parts });
                s.sync();
                told(&format!("writing, {k} columns, {} part(s), {t} token(s)", parts.len()), &floats(y, t * m.n), &want[..t].concat(), 1e-6);
            }
            for rows in [false, true] {
                let (gt, gr) = (groups(N, 256), groups(m.n, 128));
                s.zero(y, N * m.n * 2);
                s.launch(module.get("p_gemm"), if rows { (gr, gt) } else { (gt, gr) }, 256, &Gemm { w: 0, s: 0, x: dxh, y, t: N as i32, k: k as i32, n: m.n as i32, rows: rows as i32, parts: m.parts });
                s.sync();
                told("reading (f16 weights and results)", &halves(y, N * m.n), &want.concat(), 6e-4);
            }
            for p in m.parts.iter().filter(|p| p.fmt != 0) { hip::free(p.w); }
        }
        for (k, rows, first) in [(3072usize, 4096usize, true), (4096, 3072, false)] {
            let (file, p) = part_of(ty, rows, k);
            let f = FfnA { sw: 0, ss: 0, sx: dxw, sy: y, arena: 0, route: none, ex: 0, ey: 0, kind: kinds[0].number(), sm: p };
            for t in [1usize, VT] {
                s.zero(y, t * rows * 4);
                if first { s.launch(module.get(&format!("d_ffn1_t{t}")), (1024, 1), 96, &f); } else { s.launch(module.get(&format!("d_ffn2_t{t}")), (768 + t as u32 * second_groups(kinds[0]), 1), 128, &f); }
                s.sync();
                let y = floats(y, t * rows);
                let pick: Vec<usize> = (0..rows).step_by(61).collect();
                let want: Vec<f64> = pick.iter().map(|&r| { let v = dot(&row(ty, &file, r, k), t - 1); if first { act(v) } else { v } }).collect();
                told(&format!("shared expert, {} half, {t} token(s)", if first { "first" } else { "second" }), &pick.iter().map(|&r| y[(t - 1) * rows + r]).collect::<Vec<_>>(), &want, 1e-6);
            }
            hip::free(p.w);
        }
    }
    if fail { return Err("iq-test: numbers are off".into()); }
    println!("iq-test, NemoChonk: PASS");
    Ok(())
}

/// `pyroclast tiles-test`: the matrix-unit kernels of a prompt alone, on made-up data, without the model: against f64 on the CPU and
/// against the kernels that work token by token.
pub fn tiles_test() -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const DK: usize = 128;
    const DV: usize = 64;
    let module = Module::load(hip::gpu().nemochonk())?;
    let k = |n: &str| module.get(n);
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let best = |f: &dyn Fn()| { let mut b = f64::MAX; for _ in 0..12 { let t0 = Instant::now(); f(); s.sync(); b = b.min(t0.elapsed().as_secs_f64() * 1e3); } b };
    let off = |v: &mut dyn Iterator<Item = (f64, f64)>| { let (mut e, mut b) = (0.0, 0.0); for (g, r) in v { e += (g - r) * (g - r); b += r * r; } (e / b).sqrt() };
    let mut bad = vec![];
    // the recurrence; neighbouring tokens have similar keys, as in real text: the hard case for working on 16 at a time
    for t in [2048usize, 37] {
        let like: Vec<f32> = (0..16896).map(|_| rnd() * 1.5).collect();
        let c: Vec<u16> = (0..t * 16896).map(|i| f32_to_f16(match i % 16896 { k @ 3072..12288 => like[k] + rnd() * 0.6, _ => rnd() * 1.7 })).collect();
        let x: Vec<u16> = (0..t * GDIM).map(|_| f32_to_f16(rnd() * 3.0)).collect();
        let a_neg: Vec<f32> = (0..24).map(|_| -(rnd() * 3.0 - 3.0).exp()).collect();
        let dt: Vec<f32> = (0..24).map(|_| rnd()).collect();
        let ssm: Vec<f32> = (0..SSM / 4).map(|_| rnd() * 0.1).collect();
        let mut sr: Vec<f64> = ssm.iter().map(|&v| v as f64).collect();
        let mut yr = vec![0f64; t * 24 * DV];
        let ys = yr.as_mut_ptr() as usize;
        std::thread::scope(|sc| for (h, st) in sr.chunks_mut(DK * DV).enumerate() {
            let (c, x, a_neg, dt) = (&c, &x, &a_neg, &dt);
            sc.spawn(move || for tt in 0..t {
                let xv = |i: usize| f16_to_f32(x[tt * GDIM + i]) as f64;
                let unit = |off: usize, by: f64| -> Vec<f64> { let v: Vec<f64> = (0..DK).map(|i| f16_to_f32(c[tt * 16896 + off + i]) as f64).collect(); let n = (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt().recip() * by; v.iter().map(|x| x * n).collect() };
                let z = xv(18432 + h) + dt[h] as f64;
                let decay = (a_neg[h] as f64 * z.exp().ln_1p()).exp();
                for v in st.iter_mut() { *v *= decay; }
                for u in 0..3 {
                    let (k, beta) = (unit(3072 + (u * 24 + h) * DK, 1.0), 1.0 / (1.0 + (-xv(18456 + u * 24 + h)).exp()));
                    for (r, row) in st.chunks_mut(DK).enumerate() {
                        let mem: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                        let d = (f16_to_f32(c[tt * 16896 + 12288 + (u * 24 + h) * DV + r]) as f64 - mem) * beta;
                        for (s, k) in row.iter_mut().zip(&k) { *s += k * d; }
                    }
                }
                let q = unit(h * DK, 128f64.sqrt().recip());
                for (r, row) in st.chunks(DK).enumerate() { unsafe { *(ys as *mut f64).add((tt * 24 + h) * DV + r) = row.iter().zip(&q).map(|(a, b)| a * b).sum(); } }
            });
        });
        let (dc, dx, da, ddt, din) = (up(c.as_ptr() as _, c.len() * 2), up(x.as_ptr() as _, x.len() * 2), up(a_neg.as_ptr() as _, 96), up(dt.as_ptr() as _, 96), up(ssm.as_ptr() as _, SSM));
        let (dout, dprep, dco) = (hip::malloc(SSM), hip::malloc(t.div_ceil(16) * BLOCK), hip::malloc(t.next_multiple_of(16) * 24 * DV * 2));
        let a = PGdp { x: dx, c: dc, conv: 0, a: da, dt: ddt, norm: 0, conv_in: 0, conv_out: 0, ssm_in: din, ssm_out: dout, o: dco, t: t as i32, eps: 1e-6, prep: dprep };
        let read = || {
            let (mut o, mut st) = (vec![0u16; t * 24 * DV], vec![0f32; SSM / 4]);
            s.copy_d2h(o.as_mut_ptr() as _, dco, o.len() * 2);
            s.copy_d2h(st.as_mut_ptr() as _, dout, SSM);
            s.sync();
            (off(&mut o.iter().zip(&yr).map(|(&g, &r)| (f16_to_f32(g) as f64, r))), off(&mut st.iter().zip(&sr).map(|(&g, &r)| (g as f64, r))))
        };
        let (k0, k1, k2) = (k("p_gdp"), k("p_gdp_blocks"), k("p_gdp_scan"));
        let m0 = best(&|| s.launch(k0, (24, 16), 32, &a));
        let e0 = read();
        let m1 = best(&|| s.launch(k1, (24, groups(t, 16)), 64, &a));
        let m2 = best(&|| s.launch(k2, (24, 4), 128, &a));
        let e1 = read();
        println!("recurrence, {t} tokens: token by token {m0:.3} ms, output off by {:.2e}, state by {:.2e} | matrix units {m1:.3} + {m2:.3} ms, {:.2e}, {:.2e}", e0.0, e0.1, e1.0, e1.1);
        if !(e1.0 < e0.0 * 1.02 && e1.1 < 1e-6) { bad.push("recurrence"); }
        for p in [dc, dx, da, ddt, din, dout, dprep, dco] { hip::free(p); }
    }
    // scores of positions, and queries times keys
    let t = 128usize;
    let (n, blocks) = (32768usize, 8usize);
    let kv = hip::malloc(blocks * KV_BLOCK);
    let mut one = vec![0u16; KV_POS * 640];
    let mut keys = vec![0f32; n * 256];
    let mut ikeys = vec![0f32; n * 128];
    for b in 0..blocks {
        for v in one.iter_mut() { *v = f32_to_f16(rnd() * 2.0); }
        for p in 0..KV_POS {
            for c in 0..256 { keys[(b * KV_POS + p) * 256 + c] = f16_to_f32(one[p * 256 + c]); }
            for c in 0..128 { ikeys[(b * KV_POS + p) * 128 + c] = f16_to_f32(one[KV_POS * 512 + p * 128 + c]); }
        }
        s.copy_h2d(kv + ((blocks - 1 - b) * KV_BLOCK) as Ptr, one.as_ptr() as _, one.len() * 2);
        s.sync();
    }
    let iq: Vec<u16> = (0..t * 512).map(|_| f32_to_f16(rnd() * 2.0)).collect();
    let iw: Vec<f32> = (0..t * 4).map(|_| f16_to_f32(f32_to_f16(rnd() + 0.7)) * 0.044194173824159216).collect();
    let q: Vec<f32> = (0..t * 4096).map(|_| f16_to_f32(f32_to_f16(rnd() * 3.0)) / 16.0).collect();
    let list: Vec<i32> = (0..t * TOPN).map(|i| ((i % TOPN) * 16 + ((rnd() + 1.0) * 7.99) as usize) as i32).collect();
    let (diq, diw, dq, dl) = (up(iq.as_ptr() as _, iq.len() * 2), up(iw.as_ptr() as _, iw.len() * 4), up(q.as_ptr() as _, q.len() * 4), up(list.as_ptr() as _, list.len() * 4));
    let (score, dots) = (hip::malloc(t * n * 4), hip::malloc(t * 16 * TOPN * 4));
    let base = AttnA { x: diq, kv: kv + (blocks * KV_BLOCK) as Ptr, q: dq, iw: diw, nw: 0, nb: 0, y: 0, score, list: 0, dots, part: 0, layer: 0, pos: (n - t) as i32, t: t as i32, chunk: 64, stride: n as i32, eps: 1e-6 };
    let fetch = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let (k0, k1) = (k("p_idx_score"), k("p_idx_tiles"));
    let m0 = best(&|| s.launch(k0, (groups(n, 128), t as u32), 32, &base));
    let v0 = fetch(score, t * n);
    let m1 = best(&|| s.launch(k1, (groups(n, 16), 1), 32, &base));
    let v1 = fetch(score, t * n);
    let mut want = vec![0f64; t * n];
    std::thread::scope(|sc| for (tt, w) in want.chunks_mut(n).enumerate() {
        let (iq, iw, ikeys) = (&iq, &iw, &ikeys);
        sc.spawn(move || for (j, w) in w.iter_mut().enumerate().take(n - t + tt + 1) {
            *w = (0..4).map(|h| iw[tt * 4 + h] as f64 * (0..128).map(|i| f16_to_f32(iq[(tt * 4 + h) * 128 + i]) as f64 * ikeys[j * 128 + i] as f64).sum::<f64>().max(0.0)).sum();
        });
    });
    let seen = |i: usize| i % n < n - t + i / n + 1;
    let e = |v: &[f32]| off(&mut (0..t * n).filter(|&i| seen(i)).map(|i| (v[i] as f64, want[i])));
    let (e0, e1) = (e(&v0), e(&v1));
    println!("position scores, {t} tokens x {n}: one by one {m0:.3} ms, off by {e0:.2e} | matrix units {m1:.3} ms, {e1:.2e}");
    if !(e1 < 3e-7) { bad.push("scores"); }
    let (k0, k1) = (k("a_dot"), k("p_dot_tiles"));
    for (what, a) in [("chosen positions", AttnA { list: dl, ..base }), ("first positions", AttnA { pos: 1000, ..base })] {
        let last = (a.pos as usize + t).min(TOPN);
        let m0 = best(&|| s.launch(k0, (groups(last, 64), t as u32), 32, &a));
        let v0 = fetch(dots, t * 16 * TOPN);
        let m1 = best(&|| s.launch(k1, (groups(last, 64), t as u32), 32, &a));
        let v1 = fetch(dots, t * 16 * TOPN);
        let mut pairs = [vec![], vec![]];
        for tt in (0..t).step_by(9) { for h in 0..16 { for i in (0..(a.pos as usize + tt + 1).min(TOPN)).step_by(5).chain([(a.pos as usize + tt).min(TOPN - 1)]) {
            let p = if a.list != 0 { list[tt * TOPN + i] as usize } else { i };
            let w: f64 = (0..256).map(|d| q[(tt * 16 + h) * 256 + d] as f64 * keys[p * 256 + d] as f64).sum();
            pairs[0].push((v0[(tt * 16 + h) * TOPN + i] as f64, w)); pairs[1].push((v1[(tt * 16 + h) * TOPN + i] as f64, w));
        } } }
        let [p0, p1] = pairs;
        let (e0, e1) = (off(&mut p0.into_iter()), off(&mut p1.into_iter()));
        println!("queries x keys, {what}: one by one {m0:.3} ms, off by {e0:.2e} | matrix units {m1:.3} ms, {e1:.2e}");
        if !(e1 < 3e-7) { bad.push("queries x keys"); }
    }
    // the search deep in a chat: the same lists as scores of everything and the best 2048 of them. The keys repeat from some position
    // on, so there are equal scores, and one row in four has only negative weights.
    {
        const BLOCKS: usize = 64;
        let all = BLOCKS * KV_POS;
        let (kv, score) = (hip::malloc(BLOCKS * KV_BLOCK), hip::malloc(t * all * 4));
        let (l0, l1, room) = (hip::malloc(t * TOPN * 4), hip::malloc(t * TOPN * 4), hip::malloc(t * (Sift::row(all) + all + 4)));
        for b in 0..BLOCKS {
            for (i, v) in one.iter_mut().enumerate() { *v = if b < BLOCKS * 3 / 4 { f32_to_f16(rnd() * 2.0) } else { v.rotate_left((i % 640 == 0) as u32) }; }
            s.copy_h2d(kv + ((BLOCKS - 1 - b) * KV_BLOCK) as Ptr, one.as_ptr() as _, one.len() * 2);
            s.sync();
        }
        let iw: Vec<f32> = iw.iter().enumerate().map(|(i, w)| if i / 4 % 4 == 3 { -w.abs() } else { *w }).collect();
        let diw = up(iw.as_ptr() as _, iw.len() * 4);
        for (n, t, step) in [(all, t, 16usize), (all, t, 8), (all - 1000, 37, 16), (131072, t, 16), (131072, t, 8), (70001, t, 8), (70001, 1, 4)] {
            let x = AttnA { x: diq, kv: kv + (BLOCKS * KV_BLOCK) as Ptr, iw: diw, score, pos: (n - t) as i32, t: t as i32, stride: n as i32, list: l1, ..base };
            let top = Top { v: score, hist: 0, meta: 0, cnt: 0, out: l0, stride: n as i32, n0: (n - t + 1) as i32, inc: 1, level: 0 };
            let (ka, kb) = (k("p_idx_tiles"), k("t_row"));
            let m0 = best(&|| s.launch(ka, (groups(n, 16), 1), 32, &x));
            let m1 = best(&|| s.launch(kb, (t as u32, 1), 256, &top));
            let few = Sift::sample(&x, t, step, room);
            let sift = Sift::batch(&x, room, room + (t * (few.nf as usize * 4 + 4)) as Ptr);
            let ks = ["p_sift_few", "p_sift_floor", "p_sift", "p_sift_best"].map(k);
            s.copy_h2d(l1, vec![0u8; t * TOPN * 4].as_ptr(), t * TOPN * 4);
            let m = best(&|| { few.limits(&s, ks[0], ks[1]); sift.search(&s, ks[2], ks[3]); });
            let (tt, nn) = (t, n);
            let each = [best(&|| s.launch(ks[0], (groups(few.nf as usize, 16), 1), 32, &few)), best(&|| s.launch(ks[1], (tt as u32, 1), 256, &few)),
                best(&|| s.launch(ks[2], (groups(tt, 64), groups(nn, Sift::SEG)), 256, &sift)), best(&|| s.launch(ks[3], (tt as u32, 1), 256, &sift))];
            let (v0, v1) = (fetch(l0, t * TOPN), fetch(l1, t * TOPN));
            let wrong = (0..t).filter(|r| (0..TOPN).any(|i| v0[r * TOPN + i].to_bits() != v1[r * TOPN + i].to_bits())).count();
            println!("search in {n}, {t} tokens, every {step}th: scores {m0:.3} + best 2048 {m1:.3} ms | sifted {m:.3} ms ({:.3} few, {:.3} floor, {:.3} sift, {:.3} best), {}", each[0], each[1], each[2], each[3], if wrong == 0 { "the same lists".into() } else { format!("{wrong} DIFFERENT LISTS") });
            if wrong > 0 { bad.push("search"); }
        }
        for p in [kv, score, l0, l1, room, diw] { hip::free(p); }
    }
    for p in [kv, diq, diw, dq, dl, score, dots] { hip::free(p); }
    // the best 2048, with many equal values
    let old = ["t_hist", "t_pick", "t_count", "t_emit"].map(k);
    let new = k("t_row");
    for (n, t) in [(2049usize, 128usize), (4096, 128), (32768, 128), (32768, 1), (131072, 64), (131072, 1), (262144, 32)] {
        let v: Vec<f32> = (0..n * t).map(|i| { let r = rnd(); if i / n % 2 == 1 { (r * 40.0).round() * 0.25 } else { r * r * r * 7.0 } }).collect();
        let dv = up(v.as_ptr() as _, v.len() * 4);
        let (hist, meta, cnt, out) = (up(vec![0u8; t * 8192].as_ptr(), t * 8192), hip::malloc(t * 16), hip::malloc(t * 1024), hip::malloc(t * TOPN * 4));
        let a = Top { v: dv, hist, meta, cnt, out, stride: n as i32, n0: (n + 1 - t) as i32, inc: 1, level: 0 };
        let g = (groups(n, 8192), t as u32);
        let m0 = best(&|| { for level in 0..3 { let a = Top { level, ..a }; s.launch(old[0], g, 256, &a); s.launch(old[1], (1, t as u32), 32, &a); } s.launch(old[2], g, 256, &a); s.launch(old[3], g, 256, &a); });
        let v0 = fetch(out, t * TOPN);
        s.copy_h2d(out, vec![0u8; t * TOPN * 4].as_ptr(), t * TOPN * 4);
        let m1 = best(&|| s.launch(new, (t as u32, 1), 256, &a));
        let v1 = fetch(out, t * TOPN);
        let same = (0..t).all(|r| { let u = (n + 1 - t + r).min(TOPN); (0..u).all(|i| v0[r * TOPN + i].to_bits() == v1[r * TOPN + i].to_bits()) });
        println!("best 2048 of {n}, {t} rows: eight launches {m0:.3} ms | one {m1:.3} ms, {}", if same { "the same lists" } else { "DIFFERENT LISTS" });
        if !same { bad.push("best 2048"); }
        for p in [dv, hist, meta, cnt, out] { hip::free(p); }
    }
    if !bad.is_empty() { return Err(format!("tiles-test: FAIL ({})", bad.join(", "))); }
    println!("tiles-test: PASS");
    Ok(())
}

/// `pyroclast spill-test`: streamed kernels against the normal kernels on made-up data in a window ring and host spill.
pub fn spill_test() -> Result<(), String> {
    use crate::gguf::f32_to_f16;
    const AD: usize = 256;
    const AH: usize = 16;
    const ID: usize = 128;
    const IH: usize = 4;
    const ADIM: usize = 4740;
    let module = Module::load(hip::gpu().nemochonk())?;
    let k = |n: &str| module.get(n);
    let s = Stream::new();
    let (total_blocks, win, first, mask) = (3usize, 2usize, 1usize, 1u32);
    let layer_bytes = KV_BLOCK / KV_LAYERS;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 8388608.0) - 1.0 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let read = |p: Ptr, n: usize| { let mut v = vec![0u8; n]; s.copy_d2h(v.as_mut_ptr(), p, n); v };
    let check = |name: &str, p0: Ptr, p1: Ptr, n: usize| -> Result<(), String> {
        let (a, b) = (read(p0, n), read(p1, n));
        if a == b { return Ok(()); }
        let at = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
        Err(format!("{name}: differs at byte {at} ({} vs {})", a[at], b[at]))
    };

    // Normal full-block layout and the same bytes split into the streamed indexer stack, window ring and spill.
    let nbytes = total_blocks * KV_BLOCK;
    let mut host = vec![0u16; nbytes / 2];
    for (i, v) in host.iter_mut().enumerate() {
        let z = (i as u32).wrapping_mul(0x9E37_79B9) ^ ((i as u32) >> 7);
        *v = 0x3000 | ((z >> 15) & 0x07FF) as u16;
    }
    let raw = unsafe { std::slice::from_raw_parts(host.as_ptr() as *const u8, nbytes) };
    let mut idx_host = vec![0u8; total_blocks * KV_IDX_BLOCK];
    let mut win_host = vec![0u8; win * KV_KV_BLOCK];
    let mut spill_host = vec![0u8; (total_blocks - first) * KV_KV_BLOCK];
    for b in 0..total_blocks {
        for l in 0..KV_LAYERS {
            let src = (total_blocks - 1 - b) * KV_BLOCK + l * layer_bytes;
            let kv = if b >= first { &mut win_host[(b & mask as usize) * KV_KV_BLOCK + l * KV_KV_LAYER..][..KV_KV_LAYER] } else { &mut spill_host[b * KV_KV_BLOCK + l * KV_KV_LAYER..][..KV_KV_LAYER] };
            kv.copy_from_slice(&raw[src..src + KV_KV_LAYER]);
            let idst = (total_blocks - 1 - b) * KV_IDX_BLOCK + l * KV_IDX_LAYER;
            idx_host[idst..idst + KV_IDX_LAYER].copy_from_slice(&raw[src + KV_KV_LAYER..src + KV_KV_LAYER + KV_IDX_LAYER]);
        }
    }
    let mut stream_host = Vec::with_capacity(idx_host.len() + win_host.len());
    stream_host.extend_from_slice(&idx_host);
    stream_host.extend_from_slice(&win_host);
    let norm = up(host.as_ptr() as _, nbytes);
    let stream = up(stream_host.as_ptr(), stream_host.len());
    let spill = up(spill_host.as_ptr(), spill_host.len());
    let stage_dev = hip::malloc(KV_KV_LAYER);
    s.copy_h2d(stage_dev, unsafe { spill_host.as_ptr().add(KV_KV_LAYER) }, KV_KV_LAYER);
    s.sync();
    let norm_end = norm + nbytes as Ptr;
    let win_base = stream + idx_host.len() as Ptr;
    let norm_at = |l: usize, pos: usize, kind: usize| -> Ptr {
        let b = pos / KV_POS;
        let base = norm + ((total_blocks - 1 - b) * KV_BLOCK + l * layer_bytes) as Ptr;
        match kind { 0 => base + ((pos % KV_POS) * AD * 2) as Ptr, 1 => base + (KV_POS * AD * 2 + (pos % KV_POS) * AD * 2) as Ptr, _ => base + (KV_POS * 2 * AD * 2 + (pos % KV_POS) * ID * 2) as Ptr }
    };
    let stream_at = |l: usize, pos: usize, kind: usize| -> Ptr {
        let b = pos / KV_POS;
        if kind == 2 { return win_base - ((b + 1) * KV_IDX_BLOCK) as Ptr + (l * KV_IDX_LAYER + (pos % KV_POS) * ID * 2) as Ptr; }
        let base = if b >= first { win_base + ((b & mask as usize) * KV_KV_BLOCK + l * KV_KV_LAYER) as Ptr } else { spill + (b * KV_KV_BLOCK + l * KV_KV_LAYER) as Ptr };
        match kind { 0 => base + ((pos % KV_POS) * AD * 2) as Ptr, _ => base + (KV_POS * AD * 2 + (pos % KV_POS) * AD * 2) as Ptr }
    };
    let same_pos = |l: usize, pos: usize| -> Result<(), String> {
        for (kind, n) in [(0, AD * 2), (1, AD * 2), (2, ID * 2)] {
            check(&format!("prep layer {l} pos {pos} kind {kind}"), norm_at(l, pos, kind), stream_at(l, pos, kind), n)?;
        }
        Ok(())
    };

    // Preparation kernels write K, V and the indexer key into spill block 0 and window slots 0 and 1.
    let xf_host: Vec<f32> = (0..ADIM).map(|_| rnd()).collect();
    let x16_host: Vec<u16> = xf_host.iter().map(|&v| f32_to_f16(v)).collect();
    let nw_host: Vec<f32> = (0..ID).map(|i| 0.7 + 0.3 * ((i % 7) as f32)).collect();
    let nb_host: Vec<f32> = (0..ID).map(|i| -0.1 + 0.02 * ((i % 5) as f32)).collect();
    let (dxf, dx16, dnw, dnb) = (up(xf_host.as_ptr() as _, ADIM * 4), up(x16_host.as_ptr() as _, ADIM * 2), up(nw_host.as_ptr() as _, ID * 4), up(nb_host.as_ptr() as _, ID * 4));
    let (dq, diw) = (hip::malloc(AH * AD * 4), hip::malloc(IH * 4));
    let mut route_host = vec![0u8; 8 * 124];
    for t in 0..8 { for k in 0..10 { let o = t * 124 + 84 + k * 4; route_host[o..o + 4].copy_from_slice(&(-1i32).to_le_bytes()); } }
    let droute = up(route_host.as_ptr(), route_host.len());
    let ffn = FfnA { sw: 0, ss: 0, sx: 0, sy: 0, arena: 0, route: droute, ex: 0, ey: 0, kind: 0, sm: NO_PART };
    for pos in [7usize, KV_POS + 7, 2 * KV_POS + 7] {
        let na = AttnA { x: dxf, kv: norm_end, q: dq, iw: diw, nw: dnw, nb: dnb, y: 0, score: 0, list: 0, dots: 0, part: 0, layer: 3, pos: pos as i32, t: 1, chunk: 32, stride: (pos + 1) as i32, eps: 1e-6 };
        let sa = AttnAS { x: dxf, kv: norm_end, q: dq, iw: diw, nw: dnw, nb: dnb, y: 0, score: 0, list: 0, dots: 0, part: 0, layer: 3, pos: pos as i32, t: 1, chunk: 32, stride: (pos + 1) as i32, eps: 1e-6, win_base, spill, win_mask: mask, first: first as u32, stage: 0 };
        s.launch(k("d_attn_prep"), (1, 1), 256, &na);
        s.launch(k("d_attn_prep_s"), (1, 1), 256, &sa);
        s.sync();
        same_pos(3, pos)?;
        let pa = AttnA { x: dx16, ..na };
        let psa = AttnAS { x: dx16, ..sa };
        s.launch(k("p_attn_prep"), (1, 1), 256, &pa);
        s.launch(k("p_attn_prep_s"), (1, 1), 256, &psa);
        s.sync();
        same_pos(3, pos)?;
        s.launch(k("d_prep_beside_t1"), (1 + 80, 1), 256, &PrepBeside { a: na, f: ffn });
        s.launch(k("d_prep_beside_s_t1"), (1 + 80, 1), 256, &PrepBesideS { a: sa, f: ffn });
        s.sync();
        same_pos(3, pos)?;
    }

    // Indexer kernels read keys across spill block 0, window slot 1 and window slot 0.
    let t = 2usize;
    let iq16_host: Vec<u16> = (0..t * IH * ID).map(|_| f32_to_f16(rnd())).collect();
    let iw_host: Vec<f32> = (0..t * IH).map(|_| 0.05 + 0.01 * rnd()).collect();
    let (diq16, diw_i) = (up(iq16_host.as_ptr() as _, iq16_host.len() * 2), up(iw_host.as_ptr() as _, iw_host.len() * 4));
    let n = total_blocks * KV_POS;
    let pos = n - t - 1;
    let (score0, score1) = (hip::malloc(t * n * 4), hip::malloc(t * n * 4));
    let base_n = AttnA { x: diq16, kv: norm_end, q: 0, iw: diw_i, nw: 0, nb: 0, y: 0, score: score0, list: 0, dots: 0, part: 0, layer: 2, pos: pos as i32, t: t as i32, chunk: 64, stride: n as i32, eps: 1e-6 };
    let base_s = AttnAS { x: diq16, kv: norm_end, q: 0, iw: diw_i, nw: 0, nb: 0, y: 0, score: score1, list: 0, dots: 0, part: 0, layer: 2, pos: pos as i32, t: t as i32, chunk: 64, stride: n as i32, eps: 1e-6, win_base, spill, win_mask: mask, first: first as u32, stage: 0 };
    s.zero(score0, t * n * 4);
    s.zero(score1, t * n * 4);
    s.launch(k("p_idx_score"), (groups(n, 128), t as u32), 32, &base_n);
    s.launch(k("p_idx_score_s"), (groups(n, 128), t as u32), 32, &base_s);
    s.sync();
    check("p_idx_score", score0, score1, t * n * 4)?;
    let tt = 4usize;
    let iq_tiles: Vec<u16> = (0..tt * IH * ID).map(|_| f32_to_f16(rnd())).collect();
    let diq_tiles = up(iq_tiles.as_ptr() as _, iq_tiles.len() * 2);
    let iw_tiles: Vec<f32> = (0..tt * IH).map(|_| 0.05 + 0.01 * rnd()).collect();
    let diw_tiles = up(iw_tiles.as_ptr() as _, iw_tiles.len() * 4);
    let (tpos, tn) = (n - 8, n);
    let (tscore0, tscore1) = (hip::malloc(tt * tn * 4), hip::malloc(tt * tn * 4));
    let tn_ = AttnA { x: diq_tiles, kv: norm_end, q: 0, iw: diw_tiles, nw: 0, nb: 0, y: 0, score: tscore0, list: 0, dots: 0, part: 0, layer: 2, pos: tpos as i32, t: tt as i32, chunk: 64, stride: tn as i32, eps: 1e-6 };
    let ts_ = AttnAS { x: diq_tiles, kv: norm_end, q: 0, iw: diw_tiles, nw: 0, nb: 0, y: 0, score: tscore1, list: 0, dots: 0, part: 0, layer: 2, pos: tpos as i32, t: tt as i32, chunk: 64, stride: tn as i32, eps: 1e-6, win_base, spill, win_mask: mask, first: first as u32, stage: 0 };
    s.zero(tscore0, tt * tn * 4);
    s.zero(tscore1, tt * tn * 4);
    s.launch(k("p_idx_tiles"), (groups(n, 16), 1), 32, &tn_);
    s.launch(k("p_idx_tiles_s"), (groups(n, 16), 1), 32, &ts_);
    s.sync();
    check("p_idx_tiles", tscore0, tscore1, tt * tn * 4)?;
    for batch in 1..=VT {
        let (p, stride) = (n - batch, n);
        let xh: Vec<f32> = (0..batch * IH * ID).map(|_| rnd()).collect();
        let wh: Vec<f32> = (0..batch * IH).map(|_| 0.05 + 0.01 * rnd()).collect();
        let (dx, dw) = (up(xh.as_ptr() as _, xh.len() * 4), up(wh.as_ptr() as _, wh.len() * 4));
        let (sc0, sc1) = (hip::malloc(batch * stride * 4), hip::malloc(batch * stride * 4));
        let bn = AttnA { x: dx, kv: norm_end, q: 0, iw: dw, nw: 0, nb: 0, y: 0, score: sc0, list: 0, dots: 0, part: 0, layer: 2, pos: p as i32, t: batch as i32, chunk: 32, stride: stride as i32, eps: 1e-6 };
        let bs = AttnAS { x: dx, kv: norm_end, q: 0, iw: dw, nw: 0, nb: 0, y: 0, score: sc1, list: 0, dots: 0, part: 0, layer: 2, pos: p as i32, t: batch as i32, chunk: 32, stride: stride as i32, eps: 1e-6, win_base, spill, win_mask: mask, first: first as u32, stage: 0 };
        s.zero(sc0, batch * stride * 4);
        s.zero(sc1, batch * stride * 4);
        s.launch(k(&format!("d_idx_score_t{batch}")), (groups(n, 128), 1), 32, &bn);
        s.launch(k(&format!("d_idx_score_s_t{batch}")), (groups(n, 128), 1), 32, &bs);
        s.sync();
        check(&format!("d_idx_score_t{batch}"), sc0, sc1, batch * stride * 4)?;
        for p in [dx, dw, sc0, sc1] { hip::free(p); }
    }

    // Attention kernels read values from every block and layer 1.
    let at = 2usize;
    let chunk = 64usize;
    let q_host: Vec<f32> = (0..at * AH * AD).map(|_| rnd() * 0.3).collect();
    let dq_a = up(q_host.as_ptr() as _, q_host.len() * 4);
    let pos = n - at - 1;
    let picks = [0usize, 7, KV_POS - 1, KV_POS, KV_POS + 1, KV_POS + 7, 2 * KV_POS - 1, 2 * KV_POS, 2 * KV_POS + 3, n - 1];
    let list_host: Vec<i32> = (0..at * TOPN).map(|i| picks[(i % picks.len() + i / picks.len()) % picks.len()] as i32).collect();
    let dl = up(list_host.as_ptr() as _, list_host.len() * 4);
    let weights_host: Vec<f32> = (0..at * AH * TOPN).map(|_| rnd().abs() * 0.1 + 0.001).collect();
    let dw_a = up(weights_host.as_ptr() as _, weights_host.len() * 4);
    let dots_n = hip::malloc(at * AH * TOPN * 4);
    let dots_s = hip::malloc(at * AH * TOPN * 4);
    let chunks = (TOPN + chunk - 1) / chunk;
    let part_n = hip::malloc(at * chunks * AH * AD * 4);
    let part_s = hip::malloc(at * chunks * AH * AD * 4);
    let y_n = hip::malloc(at * AH * AD * 2);
    let y_s = hip::malloc(at * AH * AD * 2);
    let a_n = AttnA { x: 0, kv: norm_end, q: dq_a, iw: diw_i, nw: 0, nb: 0, y: y_n, score: score0, list: dl, dots: dots_n, part: part_n, layer: 1, pos: pos as i32, t: at as i32, chunk: chunk as i32, stride: n as i32, eps: 1e-6 };
    let a_s = AttnAS { x: 0, kv: norm_end, q: dq_a, iw: diw_i, nw: 0, nb: 0, y: y_s, score: score1, list: dl, dots: dots_s, part: part_s, layer: 1, pos: pos as i32, t: at as i32, chunk: chunk as i32, stride: n as i32, eps: 1e-6, win_base, spill, win_mask: mask, first: first as u32, stage: stage_dev };
    let g = (groups(TOPN, chunk), at as u32);
    s.zero(dots_n, at * AH * TOPN * 4);
    s.zero(dots_s, at * AH * TOPN * 4);
    s.launch(k("a_dot"), g, 32, &a_n);
    s.launch(k("a_dot_s"), g, 32, &a_s);
    s.sync();
    check("a_dot", dots_n, dots_s, at * AH * TOPN * 4)?;
    let a_nw = AttnA { dots: dw_a, ..a_n };
    let a_sw = AttnAS { dots: dw_a, ..a_s };
    s.zero(part_n, at * chunks * AH * AD * 4);
    s.zero(part_s, at * chunks * AH * AD * 4);
    s.launch(k("a_val"), g, 32, &a_nw);
    s.launch(k("a_val_s"), g, 32, &a_sw);
    s.sync();
    check("a_val", part_n, part_s, at * chunks * AH * AD * 4)?;
    s.zero(dots_n, at * AH * TOPN * 4);
    s.zero(dots_s, at * AH * TOPN * 4);
    s.launch(k("p_dot_tiles"), g, 32, &a_n);
    s.launch(k("p_dot_tiles_s"), g, 32, &a_s);
    s.sync();
    check("p_dot_tiles", dots_n, dots_s, at * AH * TOPN * 4)?;
    s.zero(y_n, at * AH * AD * 2);
    s.zero(y_s, at * AH * AD * 2);
    s.launch(k("p_attn_exact"), (16, at as u32), 256, &a_n);
    s.launch(k("p_attn_exact_s"), (16, at as u32), 256, &a_s);
    s.sync();
    check("p_attn_exact", y_n, y_s, at * AH * AD * 2)?;
    hip::free(stage_dev);

    println!("spill-test (NemoChonk): PASS");
    Ok(())
}

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy)]
struct Scratch {
    st: Ptr, xa: Ptr, xr: Ptr, um: Ptr, us: Ptr, uu: Ptr, logits: Ptr, lat: Ptr, inter: Ptr, part: Ptr, proj: Ptr, conv: Ptr, o: Ptr,
    iq: Ptr, aq: Ptr, aiw: Ptr, route: Ptr, hid: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, list: Ptr, red: Ptr, vocab: Ptr, token: Ptr, groups: Ptr, tasks: Ptr,
    join: Ptr, res: Ptr, na: Ptr, nb: Ptr, dh: Ptr, dkv: Ptr, // draft head
    score: Ptr, score_len: usize, dots: Ptr, apart: Ptr, abatch: usize,
}

impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram) -> Scratch {
        Scratch { st: 0, xa: 0, xr: 0, um: 0, us: 0, uu: 0, logits: 0, lat: 0, inter: 0, part: 0, proj: 0, conv: 0, o: 0, iq: 0, aq: 0, aiw: 0, list: 0, groups: 0, tasks: 0, score: 0, score_len: 0, dots: 0, apart: 0, abatch: 0,
            route: v.get(2048), hid: v.get(VT * (KX * I + 12288) * 4), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(VT * 2048), vocab: v.get(VT * VOCAB * 4), token: v.get(256),
            join: v.get(VT * 2 * H * 4), res: v.get(VT * H * 4), na: v.get(VT * H * 4), nb: v.get(VT * H * 4), dh: v.get(H * 4), dkv: v.get(KV_POS * 1280),
        }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        let sub = c.min(SUB);
        let abatch = c.min(ABATCH);
        let (dots, apart) = (abatch * 16 * TOPN * 4, abatch * 64 * 4096 * 4);
        let part = if c <= 8 { (VT * KX * L * 4).max((VT + 1) * ctx * 4) } else { (c * KX * L * 4).max(64 << 20) };
        let (partp, interp) = (get(part), get(if c <= 8 { dots + apart } else { (c.min(TASKS / KX + 1) * KX).clamp(sub, TASKS).max(TASKS.min(c * KX)) * I * 2 }.max(dots + apart)));
        Scratch {
            st: get(c * 3 * H * 4), xa: get(c * H * 4), xr: get(c * H * if c <= 8 { 4 } else { 2 }), um: get(c * H * if c <= 8 { 4 } else { 2 }), us: get(c * H * if c <= 8 { 4 } else { 2 }), uu: get(c * H * if c <= 8 { 4 } else { 2 }),
            logits: get(c * EXPERTS * 4), lat: get(c * L * 4), inter: interp, part: partp, proj: get(sub * GDIM * if c <= 8 { 4 } else { 2 }), conv: get(sub * 16896 * 2), o: get(sub * 4096 * if c <= 8 { 4 } else { 2 }),
            iq: get(sub * 512 * 4), aq: get(sub * 4096 * 4), aiw: get(sub * 16), list: get(abatch * TOPN * 4), groups: get(1 << 20), tasks: get(c * KX * 4 + 4096),
            score: partp, score_len: part / 4, dots: interp, apart: interp + dots as Ptr, abatch, ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

/// NemoChonk has no table that could stay on the SSD (see qwen4/graph.rs).
#[derive(Default)]
struct Near;
impl Near { fn new(_: &Model, _: usize) -> Near { Near } }
impl Engine {
    fn share_test(&self) -> Result<String, String> { Err("this model has no kernels that read experts from RAM".into()) }
    fn step_by_step(&self) -> bool { false }
    fn soon(&mut self, _: &[u32]) {}
    fn now(&mut self, _: &[u32]) {}
    fn near_over(&mut self) {}
    fn near_next(&mut self, _: &[u32], _: Option<usize>) {}
    fn complete(&self) -> bool { true }
    fn tokens_after(&self, t: usize) -> usize { t }
}
impl Engine {
    fn spill_args(&self, a: AttnA) -> AttnAS { AttnAS { x: a.x, kv: a.kv, q: a.q, iw: a.iw, nw: a.nw, nb: a.nb, y: a.y, score: a.score, list: a.list, dots: a.dots, part: a.part, layer: a.layer, pos: a.pos, t: a.t, chunk: a.chunk, stride: a.stride, eps: a.eps, win_base: self.win_base, spill: self.spill_dev, win_mask: self.win_mask, first: self.first as u32, stage: self.stage } }
    fn run_experts(&self, layer: usize, b: &Batch, (_, th, first, second): (usize, u32, Kernel, Kernel)) {
        let x = self.expert_args(layer, b);
        self.main.launch(first, (XG.0, (b.g1 - b.g0) as u32), th, &x);
        self.main.launch(second, (XG.1, (b.g1 - b.g0) as u32), th, &x);
    }
    fn expert_args(&self, layer: usize, b: &Batch) -> ExpertA { let sc = &self.sc; ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part, kind: self.m.kinds[layer].number() } }
    /// How the experts of a prompt chunk of `t` tokens run: tokens per group, threads per group, the two kernels.
    fn expert_shape(&self, t: usize) -> (usize, u32, Kernel, Kernel) {
        if t >= WIDE_FROM || self.m.iq { (XT_WIDE.0, XT_WIDE.1, self.k.p_expert1_wide, self.k.p_expert2_wide) } else { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let (k, per, th) = match m.k { 768 => (self.kt.d_gemv_768, 16, 96), 1536 => (self.kt.d_gemv_1536, 8, 96), 3072 => (self.kt.d_gemv_3072, 4, 96), 4096 => (self.kt.d_gemv_4096, 4, 128), 6144 => (self.kt.d_gemv_6144, 4, 192), 12288 => (self.kt.d_gemv_12288, 4, 384), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, per), 1), th, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32, parts: m.parts });
    }
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, act: bool) {
        let (g, rows) = if self.m.iq { hip::tiles(t.div_ceil(2), m.n) } else { hip::tiles(t, m.n) }; // for i-quants 256 tokens per group
        self.main.launch(if act { self.k.p_gemm_act } else { self.k.p_gemm }, g, if self.m.iq { 256 } else { 128 }, &Gemm { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, rows: rows as i32, parts: m.parts });
    }
    /// Update the streams (if u1), then up to two normalized reads.
    fn wide(&self, k: Kernel, t: usize, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) {
        let w = up.map_or(WriteOp::default(), |u| *u.2);
        let (a, b) = (o1.map_or(ReadOp::default(), |x| *x.1), o2.map_or(ReadOp::default(), |x| *x.1));
        self.main.launch(k, (t as u32, 1), 256, &Wide {
            st: self.sc.st, u1: up.map_or(0, |u| u.0), u2: up.map_or(0, |u| u.1), n1: a.norm, o1: o1.map_or(0, |x| x.0), n2: b.norm, o2: o2.map_or(0, |x| x.0),
            wr: w.wr, rt: w.rt, r1: a.r, r2: b.r, eps: self.m.eps,
        });
    }
    /// The reads block `b` starts with: mixer input into xa and, for MoE blocks, router input into xr. Past the end: head input.
    fn next_reads<'a>(&self, m: &'a Model, b: usize) -> (Option<(Ptr, &'a ReadOp)>, Option<(Ptr, &'a ReadOp)>) {
        let Some(x) = m.blocks.get(b) else { return (Some((self.sc.xa, &m.head_read)), None) };
        (Some((self.sc.xa, &x.aread)), if let Ffn::Moe(q) = &x.ffn { Some((self.sc.xr, &q.read)) } else { None })
    }
    /// Top-2048 indexer lists for `t` consecutive positions whose scores are in `score`.
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let nmax = n0 + inc * (t - 1);
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(nmax, 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }

    /// The best positions of the `t` tokens of a pass. Up to so many positions, one group per token is quicker than eight launches.
    fn best(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, t: usize) {
        if n0 + t > 32768 { return self.top(v, out, stride, n0, 1, t); }
        self.main.launch(self.k.t_row, (t as u32, 1), 256, &Top { v, hist: 0, meta: 0, cnt: 0, out, stride: stride as i32, n0: n0 as i32, inc: 1, level: 0 });
    }
    /// Where a pass leaves what the draft head wants to see of the model.
    fn for_draft(&self) -> Ptr { self.sc.xa }
    /// The 40 blocks for `n` tokens; their final hidden states land in sc.xa.
    fn graph(&self, ids: Ptr, pos: usize, n: usize) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, eps, i, tn) = (self.step, m.eps, n - 1, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: m.embed_dev, ids, st: sc.st });
        let (r1, r2) = self.next_reads(&m, 0);
        self.wide(k.d_wide, n, None, r1, r2);
        let mut gi = 0;
        // the routed experts' first layers run in the mixer's launches, see `beside` in nemochonk.cpp
        let beside = FfnA { sw: 0, ss: 0, sx: 0, sy: 0, arena: self.arena, route: sc.route, ex: sc.lat, ey: sc.hid + (VT * I * 4) as Ptr, kind: maths::Kind::MX.number(), sm: NO_PART };
        for (b, blk) in m.blocks.iter().enumerate() {
            self.hand_over(b);
            let moe = matches!(blk.ffn, Ffn::Moe(_));
            let beside = if let Ffn::Moe(q) = &blk.ffn { FfnA { kind: m.kinds[q.mi].number(), ..beside } } else { beside };
            if let Ffn::Moe(q) = &blk.ffn {
                s.launch(kt.d_router[i], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat });
                s.launch(k.d_route, (tn, 1), 32, &RouteA {
                    logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (q.mi * EXPERTS * 4) as Ptr, route: sc.route,
                    mail: p(self.mails) + (q.mi * VT * 4096) as Ptr, seq: seq_of(step, q.mi), batch: tn,
                });
            }
            match &blk.mixer {
                Mixer::Gdp(g) => {
                    self.gemv(&g.proj, sc.xa, sc.proj, n);
                    let x = GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: (gi * CONV) as Ptr, s: (32 * CONV + gi * SSM) as Ptr, ring: self.ring as i32, t: n as i32, eps };
                    if moe { s.launch(kt.d_gdp_beside[i], (24 + tn * 80, 1), 256, &GdpBeside { g: x, f: beside }); } else { s.launch(k.d_gdp, (24, 1), 256, &x); }
                    self.gemv(&g.out, sc.o, sc.um, n);
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    self.gemv(&a.proj, sc.xa, sc.proj, n);
                    let end = pos + n;
                    let mut t = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 32, stride: end as i32, eps: 1e-6 };
                    if moe {
                        if let Some(sk) = self.sk { s.launch(sk.d_prep_beside_s[i], (tn + tn * 80, 1), 256, &PrepBesideS { a: self.spill_args(t), f: beside }); }
                        else { s.launch(kt.d_prep_beside[i], (tn + tn * 80, 1), 256, &PrepBeside { a: t, f: beside }); }
                    } else if let Some(sk) = self.sk { s.launch(sk.d_prep_s, (tn, 1), 256, &self.spill_args(t)); }
                    else { s.launch(k.d_attn_prep, (tn, 1), 256, &t); }
                    if end > TOPN {
                        s.launch(k.d_idx_norm, (tn, 1), 256, &AttnA { x: sc.xa, nw: a.qw, nb: a.qb_b, y: sc.us, ..t });
                        self.gemv(&a.qb, sc.us, self.sc.iq, n);
                        let it = AttnA { x: sc.iq, ..t };
                        if let Some(sk) = self.sk { s.launch(sk.d_idx_score_s[i], (groups(end, 128), 1), 32, &self.spill_args(it)); }
                        else { s.launch(kt.d_idx_score[i], (groups(end, 128), 1), 32, &it); }
                        self.best(sc.score, sc.list, end, pos + 1, n);
                        t.list = sc.list;
                    }
                    let g = groups(end.min(TOPN), 32);
                    if let Some(sk) = self.sk {
                        let ts = self.spill_args(t);
                        s.launch(sk.a_dot_s, (g, tn), 32, &ts);
                        s.launch(k.a_soft, (16, tn), 256, &t);
                        s.launch(sk.a_val_s, (g, tn), 32, &ts);
                        s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    } else {
                        s.launch(k.a_dot, (g, tn), 32, &t);
                        s.launch(k.a_soft, (16, tn), 256, &t);
                        s.launch(k.a_val, (g, tn), 32, &t);
                        s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    }
                    self.gemv(&a.out, sc.o, sc.um, n);
                }
            }
            let (r1, r2) = self.next_reads(&m, b + 1);
            let xf = sc.xr;
            match &blk.ffn {
                Ffn::None => self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), r1, r2),
                Ffn::Dense(up, down) => {
                    self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    s.launch(kt.d_gemv_3072_act[i], (groups(up.n, 4), 1), 96, &Gemv { w: up.w, s: up.s, x: xf, y: sc.hid, rows: up.n as i32, parts: up.parts });
                    self.gemv(down, sc.hid, sc.us, n);
                    self.wide(k.d_wide, n, Some((sc.us, 0, &blk.fwrite)), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    let eh = sc.hid + (VT * I * 4) as Ptr;
                    let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: xf, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: eh, kind: m.kinds[q.mi].number(), sm: q.s1.parts[0] };
                    s.launch(kt.d_ffn1[i], (if moe { 1024 } else { 1024 + groups(n * 640, 3) }, 1), 96, &f);
                    s.launch(kt.d_ffn2[i], (768 + tn * second_groups(m.kinds[q.mi]), 1), 128, &FfnA { sm: q.s2.parts[0], sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
                    let seq = seq_of(step, q.mi);
                    s.launch(k.d_merge, (tn, 1), 256, &Merge { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (q.mi * 64) as Ptr, cpu: p(self.replies) + (q.mi * VT * L * 4) as Ptr, norm: q.norm, out: sc.conv, seq, eps });
                    self.gemv(&q.up, sc.conv, sc.uu, n);
                    self.wide(k.d_wide, n, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2);
                }
            }
        }
    }
    /// Shows the draft head `n` new pairs: the tokens at `ids` and the hidden states (at `hs`) of the tokens before them.
    /// Only writes its cache and leaves the block input in sc.res.
    fn draft_in(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize) {
        let (k, s, sc, eps, tn) = (self.k, self.main, &self.sc, self.m.eps, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: self.m.embed_dev, ids, st: sc.st });
        let nm = Norm { x: sc.st, u1: 0, u2: 0, n1: d.e_norm, o1: sc.join, n2: 0, o2: 0, xs: 3 * H as i32, os: 2 * H as i32, eps };
        s.launch(k.m_norm, (tn, 1), 256, &nm);
        s.launch(k.m_norm, (tn, 1), 256, &Norm { x: hs, n1: d.h_norm, o1: sc.join + (H * 4) as Ptr, xs: H as i32, ..nm });
        self.gemv(&d.join, sc.join, sc.res, n);
        s.launch(k.m_norm, (tn, 1), 256, &Norm { x: sc.res, n1: d.attn_norm, o1: sc.na, n2: d.moe.read.norm, o2: sc.nb, xs: H as i32, os: H as i32, ..nm });
        self.gemv(&d.attn.proj, sc.na, sc.proj, n);
        let a = self.draft_attn(d, at, n);
        s.launch(k.d_attn_prep, (tn, 1), 256, &a);
    }
    fn draft_attn(&self, d: &Draft, at: usize, n: usize) -> AttnA {
        let sc = &self.sc;
        AttnA { x: sc.proj, kv: sc.dkv + KV_BLOCK as Ptr, q: sc.aq, iw: sc.aiw, nw: d.attn.kw, nb: d.attn.kb, y: sc.o, score: 0, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: (at % SEEN) as i32, t: n as i32, chunk: 32, stride: 0, eps: 1e-6 }
    }
    /// One guess: takes in `n` pairs, then puts the most likely token after the last one at `out` and into `host`.
    /// The hidden state that led to it goes to sc.dh. Nothing here touches the model's own state.
    fn draft_step(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize, out: Ptr, host: Ptr, mail: Ptr) {
        self.draft_in(d, ids, hs, n, at);
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, self.m.eps);
        let row = |p: Ptr, w: usize| p + ((n - 1) * w * 4) as Ptr;
        let keys = (at + n).min(SEEN);
        let a = AttnA { q: row(sc.aq, 4096), pos: keys as i32 - 1, t: 1, ..self.draft_attn(d, 0, 1) };
        let g = groups(keys, 32);
        s.launch(k.a_dot, (g, 1), 32, &a);
        s.launch(k.a_soft, (16, 1), 256, &a);
        s.launch(k.a_val, (g, 1), 32, &a);
        s.launch(k.d_attn_sum, (16, 1), 256, &a);
        self.gemv(&d.attn.out, sc.o, sc.um, 1);
        let q = &d.moe;
        s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: row(sc.nb, H), logits: sc.logits, lat: sc.lat });
        s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (MOE * EXPERTS * 4) as Ptr, route: sc.route, mail, seq: 0, batch: 1 });
        let nm = Norm { x: row(sc.res, H), u1: sc.um, u2: 0, n1: d.ffn_norm, o1: sc.na, n2: 0, o2: 0, xs: H as i32, os: H as i32, eps };
        s.launch(k.m_norm, (1, 1), 256, &nm);
        let eh = sc.hid + (VT * I * 4) as Ptr;
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.na, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: eh, kind: self.m.kinds[MOE].number(), sm: q.s1.parts[0] };
        s.launch(self.kt.d_ffn1[0], (1024 + groups(640, 3), 1), 96, &f);
        s.launch(self.kt.d_ffn2[0], (768 + second_groups(self.m.kinds[MOE]), 1), 128, &FfnA { sm: q.s2.parts[0], sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
        s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps });
        self.gemv(&q.up, sc.conv, sc.uu, 1);
        s.launch(k.m_norm, (1, 1), 256, &Norm { u1: sc.us, u2: sc.uu, n1: d.norm, o1: sc.dh, ..nm });
        let rows = if let Some((w, by)) = d.few { s.launch(k.d_few, (groups(FEW, 4), 1), 32, &Gemv { w, s: by, x: sc.dh, y: sc.vocab, rows: FEW as i32, parts: Parts::default() }); FEW } else { self.gemv(&Mat { n: SHORT, ..self.m.head }, sc.dh, sc.vocab, 1); SHORT };
        s.launch(k.s_max, ((rows / 4096) as u32, 1), 256, &SampleA { logits: sc.vocab, red: sc.red, list: 0, token: 0, out: 0, seq: 0, mode: 1, top_k: 0, inv_temp: 1.0, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] });
        let ga = Guess { logits: sc.vocab, red: sc.red, token: out, host, n: (rows / 4096) as i32 };
        s.launch(k.m_sum, ((rows / 4096) as u32, 1), 256, &ga);
        s.launch(k.m_pick, (1, 1), 1, &ga);
    }
    /// Guesses up to `most` tokens after `input`, going on while the chance that all of them are right is good enough.
    /// Returns where the pass finds [input, guesses], and the guesses with the draft head's own confidence.
    fn draft(&mut self, input: u32, most: usize, _: (f32, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        let d = m.draft.as_ref().unwrap();
        let c = self.new_pairs(input);
        let gid = self.sc.token + 64;
        self.main.launch(self.k.d_token, (1, 1), 1, &TokenA { token: gid, v: input });
        let (mut out, mut all) = (vec![], 1.0);
        for i in 0..most {
            let (ids, hs, c, at) = if i == 0 { (p(self.h_ids), self.last_h, c, self.pairs) } else { (gid + (i * 4) as Ptr, self.sc.dh, 1, self.pairs + c + i - 1) };
            let host = unsafe { &*(self.guess_at(i) as *const [AtomicU32; 2]) };
            host[0].store(u32::MAX, Release);
            self.draft_step(d, ids, hs, c, at, gid + (i * 4 + 4) as Ptr, p(self.guess_at(i)), p(self.mails) + ((MOE * VT + i) * 4096) as Ptr);
            self.flush();
            spin(|| host[0].load(Acquire) != u32::MAX);
            let (tok, prob) = (host[0].load(Acquire), f32::from_bits(host[1].load(Acquire)));
            all *= self.trust[i][bin(prob)];
            if all < self.opt.bar && i > 0 { break; }
            out.push((tok, prob));
            if all < self.opt.bar * 1.6 { break; } // the next one would hardly pass
        }
        self.pairs += c;
        (gid, out)
    }
    /// Before a pass with guesses from the text: the draft head still has to see the pairs of the last pass.
    fn draft_catch_up(&mut self, input: u32) {
        if self.last_n == 0 { return; }
        let (m, c) = (self.m.clone(), self.new_pairs(input));
        self.draft_in(m.draft.as_ref().unwrap(), p(self.h_ids), self.last_h, c, self.pairs);
        self.pairs += c;
    }
    /// Times every decode kernel: many launches back to back, so launch and barrier overhead is included once each.
    fn profile_decode(&mut self) {
        let m = self.m.clone();
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, m.eps);
        let (g, gb) = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some((*g, b)) } else { None }).unwrap();
        let a = m.blocks.iter().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(*a) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(*q) } else { None }).unwrap();
        let (du, dd) = m.blocks.iter().find_map(|b| if let Ffn::Dense(u, d) = &b.ffn { Some((*u, *d)) } else { None }).unwrap();
        let route: [u32; 31] = std::array::from_fn(|i| if i == 0 || i >= 21 { 0 } else { 1 });
        let mut route = route;
        { let c = self.svc.cache.lock().unwrap(); let mut r = (0..c.0.slots.len()).filter(|&x| c.0.slots[x] >= 0); for x in &mut route[21..31] { let s = r.next().unwrap() * 37 % 4000 + 100; *x = if self.m.iq { self.sizes.number(s % self.n_slots) as u32 } else { s as u32 }; } }
        s.copy_h2d(sc.route, route.as_ptr() as *const u8, 124);
        s.sync();
        let mut total = 0.0;
        let mut t = |name: &str, per_token: usize, bytes: usize, f: &dyn Fn()| {
            let n = 300;
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..n { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
            total += us * per_token as f64;
            println!("{name:28} {us:8.1} us x {per_token:3} = {:7.0} us  {:5.0} GB/s", us * per_token as f64, bytes as f64 / us / 1000.0);
        };
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.xr, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: sc.hid + 16384, kind: m.kinds[q.mi].number(), sm: q.s1.parts[0] };
        let half = m.kinds[q.mi].size() / 2 * KX;
        let at = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: 4095, t: 1, chunk: 32, stride: 4096, eps: 1e-6 };
        t("wide", 69, 0, &|| self.wide(k.d_wide, 1, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("router (gate + down)", 28, q.down.bytes() + 512 * H * 4, &|| s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat }));
        t("route + mail", 28, 0, &|| s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table, route: sc.route + 1024, mail: p(self.mails) + (MOE * VT * 4096 - 4096) as Ptr, seq: 0, batch: 1 }));
        t("GDP projection", 32, g.proj.bytes(), &|| self.gemv(&g.proj, sc.xa, sc.proj, 1));
        t("GDP recurrence", 32, 0, &|| s.launch(k.d_gdp, (24, 1), 256, &GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: 0, s: (32 * CONV) as Ptr, ring: 0, t: 1, eps }));
        t("GDP output", 32, g.out.bytes(), &|| self.gemv(&g.out, sc.o, sc.um, 1));
        t("experts + shared, layer 1", 28, q.s1.bytes() + half, &|| s.launch(self.kt.d_ffn1[0], (1024 + 214, 1), 96, &f));
        t("experts + shared, layer 2", 28, q.s2.bytes() + half, &|| s.launch(self.kt.d_ffn2[0], (768 + second_groups(m.kinds[q.mi]), 1), 128, &FfnA { sm: q.s2.parts[0], sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: sc.hid + 16384, ey: sc.part, ..f }));
        t("merge", 28, 0, &|| s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps }));
        t("latent up", 28, q.up.bytes(), &|| self.gemv(&q.up, sc.conv, sc.uu, 1));
        t("attention projection", 8, a.proj.bytes(), &|| self.gemv(&a.proj, sc.xa, sc.proj, 1));
        t("attention output", 8, a.out.bytes(), &|| self.gemv(&a.out, sc.o, sc.um, 1));
        t("indexer score + top 2048", 8, 0, &|| { s.launch(self.kt.d_idx_score[0], (32, 1), 32, &AttnA { x: sc.iq, ..at }); self.top(sc.score, sc.list, 4096, 4096, 1, 1); });
        t("dot + softmax + values", 8, 0, &|| { s.launch(k.a_dot, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.a_soft, (16, 1), 256, &at); s.launch(k.a_val, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.d_attn_sum, (16, 1), 256, &at); });
        t("dense up", 4, du.bytes(), &|| s.launch(self.kt.d_gemv_3072_act[0], (groups(du.n, 4), 1), 96, &Gemv { w: du.w, s: du.s, x: sc.xr, y: sc.hid, rows: du.n as i32, parts: du.parts }));
        t("dense down", 4, dd.bytes(), &|| self.gemv(&dd, sc.hid, sc.us, 1));
        t("output head", 1, m.head.bytes(), &|| self.gemv(&m.head, sc.xa, sc.vocab, 1));
        if let Some(d) = &m.draft { t("draft head, one guess", 0, 0, &|| self.draft_step(d, p(self.h_ids), sc.xa, 1, 2048, sc.token + 68, p(self.guess_at(0)), p(self.mails) + (MOE * VT * 4096) as Ptr)); }
        println!("sum {:.2} ms per token", total / 1000.0);
        self.bandwidth();
    }

    /// Times the prefill kernels on a full mixer pass (2048 tokens) or chunk.
    pub fn profile_prefill(&mut self) {
        self.reset();
        self.prompt_room(2 * SUB);
        let m = self.m.clone();
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, m.eps);
        let (g, gb) = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some((*g, b)) } else { None }).unwrap();
        let a = m.blocks.iter().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(*a) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(*q) } else { None }).unwrap();
        let (du, dd) = m.blocks.iter().find_map(|b| if let Ffn::Dense(u, d) = &b.ffn { Some((*u, *d)) } else { None }).unwrap();
        let n = SUB;
        let mut total = 0.0;
        // `times`: passes of 2048 tokens for a 4096-token prompt
        let mut t = |name: &str, times: usize, macs: f64, f: &dyn Fn()| {
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..4 { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 4.0;
            total += us * times as f64;
            println!("{name:28} {us:8.0} us x {times:3} = {:7.1} ms  {:5.1} T mult-adds/s", us * times as f64 / 1000.0, macs / us / 1e6);
        };
        let mac = |m: &Mat| (m.k * m.n * n) as f64;
        t("wide", 69 * 2, 0.0, &|| self.wide(k.p_wide, n, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("gate", 56, (n * 512 * H * 2) as f64, &|| s.launch(k.p_gate, (4, groups(n, 128)), 256, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: n as i32 }));
        t("latent down", 56, mac(&q.down), &|| self.gemm(&q.down, sc.xr, sc.lat, n, false));
        t("route", 56, 0.0, &|| s.launch(k.p_route, (n as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) }));
        t("GDP projection", 64, mac(&g.proj), &|| self.gemm(&g.proj, sc.xa, sc.proj, n, false));
        let z = (32 * CONV) as Ptr;
        let x = PGdp { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: self.state[1], conv_out: self.state[2], ssm_in: self.state[1] + z, ssm_out: self.state[2] + z, o: sc.o, t: n as i32, eps, prep: sc.inter };
        t("GDP convolution", 64, 0.0, &|| s.launch(k.p_conv, (66, groups(n, CONV_T)), 256, &x));
        t("GDP recurrence", 64, 0.0, &|| { s.launch(k.p_gdp_blocks, (24, groups(n, 16)), 64, &x); s.launch(k.p_gdp_scan, (24, 4), 128, &x); });
        t("GDP norm", 64, 0.0, &|| s.launch(k.p_gdp_norm, (24, n as u32), 32, &x));
        t("GDP output", 64, mac(&g.out), &|| self.gemm(&g.out, sc.o, sc.um, n, false));
        t("attention, all of it", 16, 0.0, &|| self.attention(&a, sc.xa, sc.um, 2048, n));
        t("shared expert 1", 56, mac(&q.s1), &|| self.gemm(&q.s1, sc.xr, sc.inter, n, true));
        t("shared expert 2", 56, mac(&q.s2), &|| self.gemm(&q.s2, sc.inter, sc.us, n, false));
        t("latent up", 56, mac(&q.up), &|| self.gemm(&q.up, sc.lat, sc.uu, n, false));
        t("dense up", 8, mac(&du), &|| self.gemm(&du, sc.xr, sc.inter, n, true));
        t("dense down", 8, mac(&dd), &|| self.gemm(&dd, sc.inter, sc.us, n, false));
        // 160 experts with 128 tokens each = 20480 pairs = one chunk of 2048
        for (name, wide, each) in [("routed experts, 128 each", false, 128), ("  128 tokens per group", true, 128), ("routed experts, 40 each", false, 40), ("  128 tokens per group", true, 40)] {
            let shape = self.expert_shape(if wide { usize::MAX } else { 0 });
            let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, per: shape.0, mark: 0, batches: vec![] };
            let mut i = 0u32;
            for e in 0..160 { let v: Vec<u32> = (0..each).map(|_| { i += 1; (i - 1) % (n * KX) as u32 }).collect(); w.add(&v, self.slot(30 + e * 7), e, None); }
            w.close(None);
            s.copy_h2d(sc.groups, self.h_groups as *const u8, w.ng * 16);
            s.copy_h2d(sc.tasks, self.h_tasks as *const u8, w.nt * 4);
            s.sync();
            {
                t(name, if wide || each < 128 { 0 } else { 56 }, w.nt as f64 * (2 * I * L) as f64, &|| for b in &w.batches {
                    let x = ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part, kind: m.kinds[q.mi].number() };
                    s.launch(shape.2, (XG.0, (b.g1 - b.g0) as u32), shape.1, &x);
                    s.launch(shape.3, (XG.1, (b.g1 - b.g0) as u32), shape.1, &x);
                });
            }
        }
        t("merge", 56, 0.0, &|| s.launch(k.p_merge, (n as u32, 1), 256, &PMerge { wts: p(self.h_wts), on_gpu: p(self.h_on), part: sc.part, cpu: 0, norm: q.norm, out: sc.lat, eps }));
        println!("sum {:.2} s for 4096 tokens = {:.0} tok/s", total / 1e6, 4096.0 / total * 1e6);
        self.main.sync();
        self.sc = self.small;
        self.fit_kv(1);
        self.reset();
    }
    /// Streaming speed over weights that do not fit the GPU's cache.
    pub fn bandwidth(&self) {
        let s = self.main;
        let run = |name: &str, list: &[Mat]| {
            let bytes: usize = list.iter().map(|m| m.bytes()).sum();
            let mut best = f64::MAX;
            for _ in 0..6 {
                s.sync();
                let t = Instant::now();
                for m in list { self.gemv(m, self.sc.xa, self.sc.vocab, 1); }
                s.record(self.ev[7]);
                s.sync();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{name:44} {:6.0} MB {:6.0} GB/s", bytes as f64 / 1e6, bytes as f64 / best / 1e9);
        };
        let mats: Vec<Mat> = self.m.blocks.iter().filter_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some(g.proj) } else { None }).collect();
        run("all GDP projections, one after another", &mats);
        run("output head", &[self.m.head]);
        let h = self.m.head;
        let cut = |base: Ptr, n: usize| -> Vec<Mat> { (0..n).map(|i| { let w = base + (i * 18432 * 3264) as Ptr; Mat { w, s: w + (18432 * 3072) as Ptr, k: 3072, n: 18432, ..Mat::default() } }).collect() };
        if !h.mixed() { run("output head memory, as 14 matrices", &cut(h.w, 14)); }
        for g in [0, self.arena_len / 4, self.arena_len / 2] { run(&format!("expert arena at {:.1} GiB, as 14 matrices", g as f64 / (1u64 << 30) as f64), &cut(self.arena + g as Ptr, 14)); }
    }
    /// After `feed`: scores every position for the last attention layer again and compares the GPU's choice of 2048 with a
    /// plain sort, and the scores with ones computed here from the cached keys.
    pub fn verify_indexer(&self) -> Result<String, String> {
        let n = self.tokens.len();
        if n <= TOPN { return Ok("context too short for the indexer".into()); }
        let sc = &self.sc;
        let a = self.m.blocks.iter().rev().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(a) } else { None }).unwrap();
        self.main.sync();
        let it = AttnA { x: sc.iq, kv: self.kv_end, q: 0, iw: sc.aiw, nw: 0, nb: 0, y: 0, score: sc.score, list: 0, dots: 0, part: 0, layer: a.layer as i32, pos: n as i32 - 1, t: 1, chunk: 32, stride: n as i32, eps: 1e-6 };
        if let Some(sk) = self.sk { self.main.launch(sk.d_idx_score_s[0], (groups(n, 128), 1), 32, &self.spill_args(it)); }
        else { self.main.launch(self.kt.d_idx_score[0], (groups(n, 128), 1), 32, &it); }
        self.best(sc.score, sc.list, n, n, 1);
        self.main.sync();
        let get = |p: Ptr, bytes: usize| { let mut v = vec![0u32; bytes / 4]; self.main.copy_d2h(v.as_mut_ptr() as *mut u8, p, bytes); self.main.sync(); v };
        let f = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let score = f(get(sc.score, n * 4));
        let list = get(sc.list, TOPN * 4);
        let mut want: Vec<u32> = (0..n as u32).collect();
        want.sort_by(|&x, &y| score[y as usize].total_cmp(&score[x as usize]).then(x.cmp(&y)));
        want.truncate(TOPN);
        want.sort();
        if want != list { return Err(format!("the GPU's 2048 positions differ from a plain sort in {} places", want.iter().zip(&list).filter(|(a, b)| a != b).count())); }
        let (q, w) = (f(get(sc.iq, 2048)), f(get(sc.aiw, 16)));
        let mut worst = 0f32;
        let step = (n / 400).max(1);
        for j in (0..n).step_by(step) {
            let at = if self.win > 0 {
                self.win_base - ((j / KV_POS + 1) * self.kv_idxb) as Ptr + (a.layer * KV_IDX_LAYER + j % KV_POS * 256) as Ptr
            } else {
                self.kv_end - ((j / KV_POS + 1) * KV_BLOCK) as Ptr + (a.layer * KV_POS * 1280 + KV_POS * 1024 + j % KV_POS * 256) as Ptr
            };
            let k: Vec<f32> = get(at, 256).iter().flat_map(|&x| [x as u16, (x >> 16) as u16]).map(crate::gguf::f16_to_f32).collect();
            let s: f32 = (0..4).map(|h| w[h] * (0..128).map(|i| q[h * 128 + i] * k[i]).sum::<f32>().max(0.0)).sum();
            worst = worst.max((s - score[j]).abs());
        }
        let top = score.iter().copied().fold(f32::MIN, f32::max);
        Ok(format!("the 2048 chosen of {n} positions match a plain sort exactly (from {} to {}); scores recomputed on the CPU differ by at most {worst:.1e} (best score {top:.2})", list[0], list[TOPN - 1]))
    }

    /// Puts what the picture reader saw where the embeddings of the pictures' tokens would be, in a chunk from `pos` on.
    fn place_pictures(&self, pos: usize, t: usize) {
        let rows = t.next_multiple_of(SUB).min(self.opt.chunk) / 2; // fit into sc.um
        for (at, p) in &self.pictures {
            let (mut i, end) = (pos.max(*at), (pos + t).min(at + p.tokens()));
            while i < end {
                let n = rows.min(end - i);
                let seen = &p.seen().expect("read before the prompt")[(i - at) * H..];
                self.main.sync(); // the piece before has left sc.um
                self.main.copy_h2d(self.sc.um, seen.as_ptr() as _, n * H * 4);
                #[repr(C)] #[derive(Clone, Copy)] struct Put { x: Ptr, st: Ptr }
                self.main.launch(self.k.v_put, (n as u32, 1), 256, &Put { x: self.sc.um, st: self.sc.st + ((i - pos) * 3 * H * 4) as Ptr });
                i += n;
            }
        }
    }
    /// After a conversation came back from RAM: nothing more to do.
    fn restored(&self) {}
    /// Its positions simply count on, pictures or not.
    fn turned(&mut self) {}
    fn chunk(&mut self, ids: &[u32]) {
        let m = self.m.clone();
        let t = ids.len();
        let pos = self.tokens.len();
        let k = self.k;
        let s = self.main;
        let eps = m.eps;
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        s.launch(k.d_embed, (t as u32, 1), 96, &Embed { table: m.embed_dev, ids: p(self.h_ids), st: self.sc.st });
        self.place_pictures(pos, t);
        let (r1, r2) = self.next_reads(&m, 0);
        self.wide(k.p_wide, t, None, r1, r2);
        let ring0 = self.ring;
        let subs = t.div_ceil(SUB);
        let mut gi = 0;
        let host0 = Instant::now();
        self.stamp("");
        let attn_layers: Vec<(usize, usize)> = m.blocks.iter().enumerate().filter_map(|(b, blk)| if let Mixer::Attn(a) = &blk.mixer { Some((b, a.layer)) } else { None }).collect();
        if let Some(&(_, l0)) = attn_layers.first() { self.prefetch_layer(l0, 0); }
        let mut attn_at = 0usize;
        for (b, blk) in m.blocks.iter().enumerate() {
            let mut seq = 0;
            if let Ffn::Moe(q) = &blk.ffn {
                let sc = &self.sc;
                s.launch(k.p_gate, (4, groups(t, 128)), 256, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: t as i32 });
                self.stamp("gate");
                self.gemm(&q.down, sc.xr, sc.lat, t, false);
                self.stamp("squeeze for the experts");
                s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) });
                self.stamp("route");
                self.lat_to_ram(t);
                self.stamp("lat_to_ram");
                seq = self.signal();
                self.flush();
            }
            if attn_at < attn_layers.len() && attn_layers[attn_at].0 == b {
                let (cur, alt) = (attn_at & 1, (attn_at + 1) & 1);
                if self.stage_bufs[0] != 0 && self.first > 0 && self.kv_stage > 0 {
                    self.stage = self.stage_bufs[cur];
                    self.main.wait_event(self.stage_ready[cur].last());
                }
                if let Some(&(_, ln)) = attn_layers.get(attn_at + 1) { self.prefetch_layer(ln, alt); }
                attn_at += 1;
            }
            let sc = &self.sc;
            for j in 0..subs {
                let (o, n) = (j * SUB, SUB.min(t - j * SUB));
                let x = sc.xa + (o * H * 2) as Ptr;
                let um = sc.um + (o * H * 2) as Ptr;
                match &blk.mixer {
                    Mixer::Gdp(g) => {
                        self.gemm(&g.proj, x, sc.proj, n, false);
                        self.stamp("linear attention, projection");
                        let (from, to) = (self.state[(ring0 + j) % RING], self.state[(ring0 + j + 1) % RING]);
                        let (c, z) = ((gi * CONV) as Ptr, (32 * CONV + gi * SSM) as Ptr);
                        let a = PGdp { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: from + c, conv_out: to + c, ssm_in: from + z, ssm_out: to + z, o: sc.o, t: n as i32, eps, prep: sc.inter };
                        s.launch(k.p_conv, (66, groups(n, CONV_T)), 256, &a);
                        self.stamp("linear attention, convolution");
                        match prompt_kind() {
                            Prompt::Tiles => { s.launch(k.p_gdp_blocks, (24, groups(n, 16)), 64, &a); s.launch(k.p_gdp_scan, (24, 4), 128, &a); }
                            Prompt::Fp32 => s.launch(k.p_gdp, (24, 16), 32, &a),
                            Prompt::Exact => s.launch(k.p_gdp_exact, (24, 64), 32, &a),
                        }
                        self.stamp("linear attention, recurrence");
                        s.launch(k.p_gdp_norm, (24, n as u32), 32, &a);
                        self.stamp("linear attention, norm");
                        self.gemm(&g.out, sc.o, um, n, false);
                        self.stamp("linear attention, output");
                    }
                    Mixer::Attn(a) => { self.attention(a, x, um, pos + o, n); self.stamp("attention"); }
                }
            }
            if matches!(blk.mixer, Mixer::Gdp(_)) { gi += 1; }
            let (r1, r2) = self.next_reads(&m, b + 1);
            let sc = &self.sc;
            let xf = sc.xr;
            match &blk.ffn {
                Ffn::None => self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), r1, r2),
                Ffn::Dense(up, down) => {
                    self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    for o in (0..t).step_by(SUB) {
                        let n = SUB.min(t - o);
                        self.gemm(up, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.gemm(down, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.wide(k.p_wide, t, Some((sc.us, 0, &blk.fwrite)), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    self.stamp("wide");
                    for o in (0..t).step_by(TASKS) {
                        let n = TASKS.min(t - o);
                        self.gemm(&q.s1, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.stamp("shared expert, up");
                        self.gemm(&q.s2, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.stamp("shared expert, down");
                    self.flush();
                    let cpu = self.experts(q.mi, t, seq);
                    self.stamp("waiting for the CPU's experts");
                    let sc = &self.sc;
                    s.launch(k.p_merge, (t as u32, 1), 256, &PMerge { wts: p(self.h_wts), on_gpu: p(self.h_on), part: sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, norm: q.norm, out: sc.lat, eps });
                    self.stamp("merge");
                    self.gemm(&q.up, sc.lat, sc.uu, t, false);
                    self.stamp("up from the experts");
                    self.wide(k.p_wide, t, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2);
                }
            }
            self.stamp(if matches!(blk.ffn, Ffn::Dense(..)) { "dense" } else { "wide" });
            if b % 8 == 7 { self.flush(); }
        }
        self.ring = (ring0 + subs) % RING;
        let t1 = Instant::now();
        s.sync();
        self.times[4] += t1.elapsed().as_secs_f64();
        self.report_stamps(t, host0.elapsed().as_secs_f64());
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }

    fn attention(&self, a: &Attn, x: Ptr, um: Ptr, pos: usize, n: usize) {
        let (k, s, sc) = (self.k, self.main, &self.sc);
        self.gemm(&a.proj, x, sc.proj, n, false);
        let end = pos + n;
        let base = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 64, stride: end as i32, eps: 1e-6 };
        if let Some(sk) = self.sk { s.launch(sk.p_prep_s, (n as u32, 1), 256, &self.spill_args(base)); }
        else { s.launch(k.p_attn_prep, (n as u32, 1), 256, &base); }
        if end > TOPN {
            s.launch(k.p_idx_norm, (n as u32, 1), 256, &AttnA { x, nw: a.qw, nb: a.qb_b, y: um, ..base }); // um is free until the output
            self.gemm(&a.qb, um, sc.iq, n, false);
        }
        self.stamp("attention, projections");
        let deep = pos >= SIFT_FROM && end <= Sift::SEG * Sift::SEGS && prompt_kind() == Prompt::Tiles && self.sk.is_none() && sifting();
        let batch = if deep { sc.abatch } else { sc.abatch.min(sc.score_len / end).max(1) };
        // deep in a chat: the search for `many` tokens at once, whose lists serve several batches. sc.dots and the rest of its buffer are free until then
        let many = if deep { Sift::tokens(sc.score_len * 4, sc.abatch * (16 * TOPN + 64 * 4096) * 4, end) } else { 0 };
        let mut lists = 0..0;
        let tiles = prompt_kind() == Prompt::Tiles;
        let mut next = 0;
        while next < n {
            let o = next;
            if deep && o == lists.end {
                lists = o..(o + many).min(n);
                let x = AttnA { x: sc.iq + (o * 1024) as Ptr, iw: sc.aiw + (o * 16) as Ptr, pos: (pos + o) as i32, t: lists.len() as i32, list: sc.score, ..base };
                Sift::sample(&x, lists.len(), SIFT_STEP, sc.dots).limits(&s, k.p_sift_few, k.p_sift_floor);
                Sift::batch(&x, sc.dots, sc.score + (Sift::MOST * TOPN * 4) as Ptr).search(&s, k.p_sift, k.p_sift_best);
            }
            let c = batch.min(if deep { lists.end } else { n } - o);
            next += c;
            let last = pos + o + c;
            let off = |b: Ptr, per: usize| b + (o * per) as Ptr;
            let mut t = AttnA { q: off(sc.aq, 4096 * 4), iw: off(sc.aiw, 16), y: off(sc.o, 4096 * 2), pos: (pos + o) as i32, t: c as i32, ..base };
            if last > TOPN {
                let x = AttnA { x: off(sc.iq, 1024), ..t };
                if deep {
                } else if tiles {
                    if let Some(sk) = self.sk { s.launch(sk.p_idx_tiles_s, (groups(last, 16), 1), 32, &self.spill_args(x)); }
                    else { s.launch(k.p_idx_tiles, (groups(last, 16), 1), 32, &x); }
                    s.launch(k.t_row, (c as u32, 1), 256, &Top { v: sc.score, hist: 0, meta: 0, cnt: 0, out: sc.list, stride: end as i32, n0: (pos + o + 1) as i32, inc: 1, level: 0 });
                } else {
                    if let Some(sk) = self.sk { s.launch(sk.p_idx_score_s, (groups(last, 128), c as u32), 32, &self.spill_args(x)); }
                    else { s.launch(k.p_idx_score, (groups(last, 128), c as u32), 32, &x); }
                    self.top(sc.score, sc.list, end, pos + o + 1, 1, c);
                }
                t.list = if deep { sc.score + ((o - lists.start) * TOPN * 4) as Ptr } else { sc.list };
                self.stamp("attention, search");
            }
            let g = (groups(last.min(TOPN), 64), c as u32);
            if prompt_kind() == Prompt::Exact {
                if let Some(sk) = self.sk { s.launch(sk.p_attn_exact_s, (16, c as u32), 256, &self.spill_args(t)); }
                else { s.launch(k.p_attn_exact, (16, c as u32), 256, &t); }
                continue;
            }
            if let Some(sk) = self.sk {
                let ts = self.spill_args(t);
                s.launch(if tiles { sk.p_dot_tiles_s } else { sk.a_dot_s }, g, 32, &ts);
                self.stamp("attention, keys");
                s.launch(k.a_soft, (16, c as u32), 256, &t);
                s.launch(sk.a_val_s, g, 32, &ts);
                s.launch(k.p_attn_sum, (16, c as u32), 256, &t);
                self.stamp("attention, softmax and values");
            } else {
                s.launch(if tiles { k.p_dot_tiles } else { k.a_dot }, g, 32, &t);
                self.stamp("attention, keys");
                s.launch(k.a_soft, (16, c as u32), 256, &t);
                s.launch(k.a_val, g, 32, &t);
                s.launch(k.p_attn_sum, (16, c as u32), 256, &t);
                self.stamp("attention, softmax and values");
            }
        }
        self.gemm(&a.out, sc.o, um, n, false);
    }

    /// After a chunk of the prompt (`ids[at..at + t]`): the final hidden states of all its tokens go to sc.xa.
    fn hidden(&self, t: usize) { self.wide(self.k.d_wide, t, None, Some((self.sc.xa, &self.m.head_read)), None); }
    /// Shows the draft head the pairs `from..to` of a chunk whose hidden states are in sc.xa, on the matrix units. Only their keys and
    /// values count. The buffers of the routed experts are free by then; rows of sc.st before `to` are overwritten.
    fn many_pairs(&mut self, d: &Draft, from: usize, to: usize) {
        #[repr(C)] #[derive(Clone, Copy)] struct Many { x: Ptr, w: Ptr, y: Ptr, xs: i32, ys: i32, eps: f32 }
        const N: usize = 256;
        let (k, s, sc, eps, h) = (self.k, self.main, self.sc, self.m.eps, H as i32);
        let (x, y) = (sc.part, sc.part + (N * 2 * H * 2) as Ptr);
        let z = y + (N * H * 2) as Ptr;
        let mut i = from;
        while i < to {
            let n = N.min(self.opt.chunk).min(to - i).min(SEEN - self.pairs % SEEN); // its cache is a ring of SEEN pairs
            s.launch(k.d_embed, (n as u32, 1), 96, &Embed { table: self.m.embed_dev, ids: p(self.h_ids) + (i * 4 + 4) as Ptr, st: sc.st });
            s.launch(k.m_norm_many, (n as u32, 1), 256, &Many { x: sc.st, w: d.e_norm, y: x, xs: 3 * h, ys: 2 * h, eps });
            s.launch(k.m_norm_many, (n as u32, 1), 256, &Many { x: sc.xa + (i * H * 4) as Ptr, w: d.h_norm, y: x + (H * 2) as Ptr, xs: h, ys: 2 * h, eps });
            self.gemm(&d.join, x, y, n, false);
            s.launch(k.m_norm_half, (n as u32, 1), 256, &Many { x: y, w: d.attn_norm, y: z, xs: h, ys: h, eps });
            self.gemm(&d.attn.proj, z, sc.proj, n, false);
            s.launch(k.p_attn_prep, (n as u32, 1), 256, &self.draft_attn(d, self.pairs, n));
            self.pairs += n;
            i += n;
        }
    }
    /// After a chunk of the prompt: the draft head sees its last pairs.
    fn prompt_pairs(&mut self, ids: &[u32], at: usize, t: usize) {
        if let Some(d) = &self.m.clone().draft {
            // the draft head sees the last SEEN pairs of the prompt
            self.wide(self.k.d_wide, t, None, Some((self.sc.xa, &self.m.head_read)), None);
            let st = ids.len().saturating_sub(SEEN).max(at) - at;
            self.many_pairs(d, st, t - 1);
            if at + t == ids.len() {
                let r = &self.m.head_read;
                self.main.launch(self.k.d_wide, (1, 1), 256, &Wide { st: self.sc.st + ((t - 1) * 3 * H * 4) as Ptr, u1: 0, u2: 0, n1: r.norm, o1: self.small.xa, n2: 0, o2: 0, wr: [0.0; 3], rt: [0.0; 3], r1: r.r, r2: [0.0; 3], eps: self.m.eps });
                (self.last_h, self.last_n) = (self.small.xa, 1);
            }
            self.main.sync();
        }
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test] fn streamed_layout_sums_to_full_block() {
        assert_eq!(KV_KV_BLOCK + KV_IDX_BLOCK, KV_BLOCK);
        assert_eq!((KV_KV_BLOCK, KV_IDX_BLOCK), (32 << 20, 8 << 20));
        assert_eq!((KV_IDX_LAYER, KV_IDX_BLOCK), (1 << 20, 8 << 20));
        assert_eq!((KV_KV_LAYER, KV_KV_BLOCK), (4 << 20, 32 << 20));
    }
}
