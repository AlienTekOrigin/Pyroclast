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
/// Microseconds from the choice of a token's experts until the card can take one over PCIe.
const BEGIN: f32 = 12.0;
fn touch(_: &Model, _: usize, _: usize, _: usize) { unreachable!() }
const HINT: usize = 0; // where in a mail the guess at the next layer's experts is; 0: there is none
const SSD_CHUNK: usize = 8192; // the longest chunk of a prompt if some experts stay on the SSD
const LONG_CHUNK: usize = 32768; // of a long prompt, if there is room: reads faster
const MAX_PARTS: usize = 12; // of the staging ring while a prompt is read
const FULL_PARTS: usize = 0; // see `gpu_only`
const RING_DIV: usize = 128; // tokens per extra staging-ring part, see `lent`
fn prompt_c(t: usize, chunk: usize) -> usize { t.next_multiple_of(SUB).min(chunk) }
const ABATCH: usize = 128; // prompt tokens per attention batch
const SEEN: usize = 2048; // pairs the draft head attends to
use super::experts::PIECES;
use super::iq::Layout;
use crate::signs::Signs;
use super::model::{FEW, SHORT}; // the draft head proposes the most common tokens: the first rows of the output head
const EXTRA: usize = 4096; // rare words, from row FEW on, that it may propose besides because the chats have shown them; whole groups of `s_max`
const KV_BLOCK: usize = 8 * KV_POS * 1280;
/// Bytes of a key and of a value: of one position in one layer. With fewer bits, 32 elements share a scale (kernels/kvq.h).
fn kv_vectors(kv: Kv) -> Result<(usize, usize), String> {
    let of = |bits: usize| 256 * bits / 8 + 256 / 32 * 2;
    Ok(match kv {
        Kv::F16 => (512, 512),
        Kv::Int8 => (of(8), of(8)),
        Kv::K6v4 => (of(6), of(4)),
        Kv::Q4 => (of(4), of(4)),
        Kv::Nvfp4 => return Err("--kv nvfp4 is for Qwen4; NemoChonk has int8, k6v4 and q4_0".into()),
    })
}
/// Bytes of a block of 4096 positions of context: with the indexer's keys, without them, and those of one layer.
fn kv_block(kv: Kv) -> Result<usize, String> { kv_vectors(kv).map(|(k, v)| KV_LAYERS * (KV_POS * (k + v) + KV_IDX_LAYER)) }
fn kv_kv_block(kv: Kv) -> usize { KV_LAYERS * kv_kv_layer(kv) }
fn kv_kv_layer(kv: Kv) -> usize { kv_vectors(kv).map_or(0, |(k, v)| KV_POS * (k + v)) }
fn kv_stage_layer(kv: Kv) -> usize { kv_kv_layer(kv) }
/// Streamed KV layout: the indexer keys stay in VRAM; K and V of each block live in the window ring or host spill.
const KV_LAYERS: usize = 8;
const KV_IDX_LAYER: usize = KV_POS * 128 * 2;
const KV_IDX_BLOCK: usize = KV_LAYERS * KV_IDX_LAYER;
const KV_KV_LAYER: usize = KV_POS * (2 * 256) * 2;
const KV_KV_BLOCK: usize = KV_LAYERS * KV_KV_LAYER;
const TOPN: usize = 2048;
/// Keys per group of d_idx_score, whose waves read them one after another: few keys fill the GPU only in short rows.
/// Long rows use fewer keys per group to keep more waves on the card; each score depends only on its own key.
/// More tokens in a pass reuse each loaded key, so they can keep more keys per group and fewer query loads.
const SEARCH_KEYS_T1: usize = 32; // one token: fill the wave slots at long rows
const SEARCH_KEYS_MULTI: usize = 64; // up to four tokens: balance occupancy and query loads
const SEARCH_KEYS_MANY: usize = 128; // five or more tokens: query reuse is large enough for the largest group
fn search_keys(n: usize, t: usize) -> usize {
    let cap = if t <= 1 { SEARCH_KEYS_T1 } else if t <= 4 { SEARCH_KEYS_MULTI } else { SEARCH_KEYS_MANY };
    (n / 512).next_power_of_two().clamp(16, cap)
}
const T_ROW_MANY_FROM: usize = 36000; // longest row that uses 1024 threads; longer rows use 512
const DOTS: usize = 8; // keys per group of a_dot while writing: a wave reads its keys one after another, so short rows of them wait less
const SHARES: bool = false; // no kernels for it
/// A draft expert in VRAM makes guesses better, a main one saves the CPU its work. With 16 GB (simulated) 0.5 left 16% of the draft head's experts there
/// and 47 guesses in 100 right, 2.0 has 75% and 59: 170 instead of 154 tok/s. With 24 GB all of them are there either way.
const DRAFT_WORTH: f32 = 2.0;
const DRAFT_LEAVES: bool = false;
const VT: usize = 8; // most tokens in one decode pass: one real token and the guesses
const DRAFTS: usize = 3; // guesses in a row from the draft head; text that was seen before may fill the whole pass
/// Tokens and milliseconds per pass, without and with guesses, until some have been timed; and the longest that one counts.
const PACE: [(f32, f32); 2] = [(1.0, 8.5), (1.6, 10.5)];
const SLOW: f32 = 40.0;
const RING: usize = 9; // recurrent states: one before and one after every token of a pass; kernels know this number too
const FEW_STATES: usize = RING; // the same on every card
const ONE_STATE: bool = false;
const SHOWN: usize = H * 4; // bytes per token of what the draft head sees of the model
const ROOMY: usize = 0;
/// Workgroups of `d_merge_ahead` that read the next projection while the pass waits for the CPU. More keep VRAM busier, but have more reads
/// on their way when the CPU's answer comes, and the pass waits for those.
const FETCHERS: u32 = 32;
/// Whether they are launched: only where the Infinity Cache holds the projection (60.5 MB) and the 11 MB of other weights that are read before it.
/// With 64 MB or less the rows read first would be gone again when they are needed, and reading fewer has not been tried. HIP does not
/// tell the size, so this goes by AMD's table: of the gfx1100 cards those with 20 or 24 GB have 80 or 96 MB, with 48 GB 96, but with 16 or 32 GB 64.
/// RDNA 2 (gfx1030) has 128 MB, but nobody has measured it there. Only the RX 7900 XTX is tested.
fn reads_ahead() -> bool {
    let (g, gib) = (hip::gpu(), hip::gpu().total as f64 / (1u64 << 30) as f64);
    g.chip == "gfx1100" && ((18.0..28.0).contains(&gib) || gib > 40.0)
}
use super::fore;
/// Where the launches of a pass tell `d_fore` how far they are, and the pass's own first stage.
#[derive(Clone, Copy)] struct Told(Option<(Ptr, u32)>);
impl Told { fn to(&self, block: usize, part: usize) -> Tell { self.0.map_or(Tell::default(), |(at, base)| Tell { at, stage: base.wrapping_add(fore::stage(block, part)), pad: 0 }) } }
const CONV: usize = 16896 * 3 * 4;
const SSM: usize = 24 * 64 * 128 * 4;
const STATE: usize = 32 * (CONV + SSM);
const LAT_F32: bool = false;

#[repr(C)] #[derive(Clone, Copy)] struct Gemv { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Planes { s: Signs, x: Ptr, look: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct SiftSigns { s: Signs, look: Ptr, best: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Finalists { best: Ptr, ids: Ptr, x: Ptr, y: Ptr, head: Ptr, scales: Ptr, n: i32, all: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DrawFinal { v: Ptr, best: Ptr, ids: Ptr, token: Ptr, host: Ptr, n: i32, own: i32, inv_temp: f32, top_p: f32, u: f32, top_k: i32 }
/// How far a pass is, for `d_fore`. Nobody is told if `at` is 0.
#[repr(C)] #[derive(Clone, Copy, Default)] struct Tell { at: Ptr, stage: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Wide { st: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, wr: [f32; 3], rt: [f32; 3], r1: [f32; 3], r2: [f32; 3], eps: f32, to: Tell }
#[repr(C)] #[derive(Clone, Copy)] struct WideBoth { a: Wide, u: Ptr, wr: [f32; 3], rt: [f32; 3] }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, st: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Router { gate: Ptr, dw: Ptr, ds: Ptr, x: Ptr, logits: Ptr, lat: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, bias: Ptr, lat: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Choose { r: Router, o: RouteA, g: Gemv, done: Ptr, to: Tell }
const CHOOSERS: u32 = 320; // groups of d_choose before the projection's
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { sw: Ptr, ss: Ptr, sx: Ptr, sy: Ptr, arena: Ptr, route: Ptr, ex: Ptr, ey: Ptr, to: Tell }
#[repr(C)] #[derive(Clone, Copy)] struct Merge { route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, seq: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct MergeAhead { m: Merge, w: Ptr, s: Ptr, stop: Ptr, rows: i32, batch: u32, groups: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: [Ptr; RING], c: Ptr, s: Ptr, ring: i32, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpBeside { g: GdpA, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct PrepBeside { a: AttnA, f: FfnA }
/// The same for the rows of several chats; kernels know the sizes.
#[repr(C)] #[derive(Clone, Copy)] struct ChatsA { first: [i32; VT + 1], chats: i32, from: [Ptr; VT], to: [Ptr; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct GdpChats { g: GdpA, c: ChatsA }
#[repr(C)] #[derive(Clone, Copy)] struct GdpBesideChats { g: GdpA, f: FfnA, c: ChatsA }
#[repr(C)] #[derive(Clone, Copy)] struct AttnChats { a: AttnA, kv: [Ptr; VT], pos: [i32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct PrepBesideChats { a: AttnChats, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct Gemm { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gate { gate: Ptr, x: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, lat: Ptr, inter: Ptr, part: Ptr, /// only for `Model::any`
    kind: i32 }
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
    /// How many tokens to search for at once, before position `end`, with `score` and `dots` bytes of scratch; and whether their rows are
    /// split. The lists always lie at the start of `score`. Behind them the rows, and the sample in `dots`; or, if fewer than 64 fit
    /// like that (the scratch of a short prompt, deep in a chat), the kept scores in `dots` and all the rest behind the lists.
    fn tokens(score: usize, dots: usize, end: usize) -> (usize, bool) {
        let (rest, stride) = (score - Self::MOST * TOPN * 4, end.next_multiple_of(Self::SEG));
        let whole = (rest / Self::row(end)).min(dots / (Self::few(end, SIFT_STEP) * 4 + 4));
        let split = (dots / (stride * 4)).min(rest / (stride * 2 + Self::SEGS * 2 + 4));
        let (t, is_split) = if whole >= 64 || whole >= split { (whole, false) } else { (split, true) };
        let t = t.min(Self::MOST);
        (if t < 64 { t } else { t / 64 * 64 }, is_split) // never more than fit
    }
    /// For the sample of `t` tokens from x.pos on, at `at`.
    fn sample(x: &AttnA, t: usize, step: usize, at: Ptr) -> Sift {
        Sift { x: x.x, kv: x.kv, iw: x.iw, v: 0, at: 0, cnt: 0, th: at, few: at + (t * 4) as Ptr, out: 0, layer: x.layer, pos: x.pos, t: t as i32, stride: 0, step: step as i32, nf: Self::few(x.pos as usize, step) as i32 }
    }
    /// For the search of the batch `x`, with limits that lie at `th`; `at`: room for x.t rows.
    fn batch(x: &AttnA, th: Ptr, at: Ptr) -> Sift {
        let (t, stride) = (x.t as usize, (x.stride as usize).next_multiple_of(Self::SEG));
        Self::rows(x, th, at, at + (t * stride * 4) as Ptr)
    }
    /// The same with the kept scores at `at` and the rest of the rows at `cnt`. The sample may lie there too: it is done with by then.
    fn rows(x: &AttnA, th: Ptr, at: Ptr, cnt: Ptr) -> Sift {
        let (t, stride) = (x.t as usize, (x.stride as usize).next_multiple_of(Self::SEG));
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
impl SiftL {
    fn limits(&self, s: &Stream, few: Kernel, floor: Kernel) {
        s.launch(few, (groups(self.s.nf as usize, 16), 1), 32, self);
        s.launch(floor, (self.s.t as u32, 1), 256, &self.s);
    }
    fn search(&self, s: &Stream, sift: Kernel, best: Kernel) {
        s.launch(sift, (groups(self.s.t as usize, 64), groups((self.s.pos + self.s.t) as usize, Sift::SEG)), 256, self);
        s.launch(best, (self.s.t as u32, 1), 256, &self.s);
    }
}
#[repr(C)] #[derive(Clone, Copy)] struct AttnAS { x: Ptr, kv: Ptr, q: Ptr, iw: Ptr, nw: Ptr, nb: Ptr, y: Ptr, score: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32, win_base: Ptr, spill: Ptr, win_mask: u32, first: u32, stage: Ptr }
/// AttnArgsL and SiftArgsL of kernels/kvless.h: for keys and values with fewer bits, where the blocks are.
#[repr(C)] #[derive(Clone, Copy)] struct AttnAL { a: AttnA, win: Ptr, spill: Ptr, stage: Ptr, idx: Ptr, win_step: i64, win_mask: u32, first: u32, block: u32, of_layer: u32, idx_step: u32, idx_layer: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct SiftL { s: Sift, idx: Ptr, idx_step: u32, idx_layer: u32 }
/// The kernels for keys and values with fewer bits, those that depend on their format.
#[derive(Clone, Copy)] struct Less { d_prep: Kernel, p_prep: Kernel, dot: Kernel, val: Kernel, tiles: Kernel, exact: Kernel }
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
    d_few d_wide d_fore p_wide p_wide_peek p_wide_both d_embed d_route d_table
    d_merge d_merge_ahead d_gdp p_gemm p_gemm_act p_gate p_route p_expert1 p_expert2 p_expert1_wide p_expert2_wide p_merge p_conv p_gdp p_gdp_blocks p_gdp_scan p_gdp_exact p_attn_exact p_gdp_norm d_attn_prep p_attn_prep d_idx_norm
    p_idx_norm p_idx_score p_idx_tiles p_sift_few p_sift_floor p_sift p_sift_best p_dot_tiles t_row t_row_many t_row_more a_dot a_soft a_soft_short a_val p_val d_attn_sum p_attn_sum t_hist t_pick t_count t_emit v_put s_adjust s_max s_gum s_sum s_pick d_token
    d_copy p_send d_flag d_stamp m_norm m_norm_many m_norm_half m_sum m_pick d_planes d_signs d_finalists d_draw_final
    c_gdp c_attn_prep c_dot c_soft c_soft_short c_val c_attn_sum
    d_attn_prep_i8 p_attn_prep_i8 a_dot_i8 a_val_i8 p_dot_tiles_i8 p_attn_exact_i8
    d_attn_prep_k6 p_attn_prep_k6 a_dot_k6 a_val_k6 p_dot_tiles_k6 p_attn_exact_k6
    d_attn_prep_q4 p_attn_prep_q4 a_dot_q4 a_val_q4 p_dot_tiles_q4 p_attn_exact_q4
    d_attn_sum_back p_attn_sum_back p_idx_score_l p_idx_tiles_l p_sift_few_l p_sift_l
}
impl Kernels {
    fn less(&self, kv: Kv) -> Option<Less> {
        let k = self;
        Some(match kv {
            Kv::F16 | Kv::Nvfp4 => return None,
            Kv::Int8 => Less { d_prep: k.d_attn_prep_i8, p_prep: k.p_attn_prep_i8, dot: k.a_dot_i8, val: k.a_val_i8, tiles: k.p_dot_tiles_i8, exact: k.p_attn_exact_i8 },
            Kv::K6v4 => Less { d_prep: k.d_attn_prep_k6, p_prep: k.p_attn_prep_k6, dot: k.a_dot_k6, val: k.a_val_k6, tiles: k.p_dot_tiles_k6, exact: k.p_attn_exact_k6 },
            Kv::Q4 => Less { d_prep: k.d_attn_prep_q4, p_prep: k.p_attn_prep_q4, dot: k.a_dot_q4, val: k.a_val_q4, tiles: k.p_dot_tiles_q4, exact: k.p_attn_exact_q4 },
        })
    }
}

// Decode kernels that exist once per number of tokens in the pass; index with T - 1.
batch_kernels! { d_choose d_gemv_768 d_gemv_1536 d_gemv_3072 d_gemv_3072_act d_gemv_4096 d_gemv_6144 d_gemv_12288 d_router d_ffn1 d_ffn2 d_idx_score d_gdp_beside d_prep_beside c_gdp_beside c_prep_beside d_idx_score_l d_beside | d_ffn2_whole d_ffn2_col4 }
/// Short attention rows use a 32-thread softmax; it gives the same bits as the 256-thread one for up to 256 keys.
fn soft_launch(k: &Kernels, keys: usize) -> (Kernel, u32) { if keys <= 256 { (k.a_soft_short, 32) } else { (k.a_soft, 256) } }
fn chats_soft_launch(k: &Kernels, keys: usize) -> (Kernel, u32) { if keys <= 256 { (k.c_soft_short, 32) } else { (k.c_soft, 256) } }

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
/// Rows that a group takes of a matrix with 3072 columns that may be in few bits; half as many columns, twice the rows. FEW_RW in kernels/iqn.h.
fn few_rows(iq: bool) -> usize { if iq && hip::gpu().rdna2() { 16 } else { 4 } }
/// Groups of the kernel for the second matrices of the experts of `t` tokens and of the shared expert, and the threads of one: `ffn2` in
/// kernels/nemochonk.cpp. `iq`: whether the file has i-quants.
fn second_size(layout: Layout, t: usize, iq: bool) -> (u32, u32) {
    let (shared_rows, per_expert, threads) = match layout {
        Layout::Columns => (few_rows(iq), PIECES, 128),
        Layout::Rows => (few_rows(iq), L / if hip::gpu().rdna2() { 32 } else { 16 }, 128), // X_SECOND in kernels/iqn.h
        Layout::Col4 => (16, PIECES, 512),
    };
    (groups(H, shared_rows) + (t * KX * per_expert) as u32, threads)
}

/// Bytes that `p_gdp_blocks` writes per 16 tokens.
const BLOCK: usize = 24 * 4768 * 2;

/// `pyroclast any-test`: the kernels for files with matrices in any common formats alone, on made-up weights and without the model,
/// compared with f64: every format in every width, and matrices whose parts have formats of their own, as in real files.
pub fn any_test() -> Result<(), String> {
    use super::model::{Part, Parts};
    use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16, BF16, F16, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0};
    use crate::qwen4::{any, kq};
    let module = Module::load(hip::gpu().nemochonka())?;
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mut fail = 0;
    let mut told = |what: &str, got: &[f32], want: &[f64], limit: f64| {
        let (e, b) = got.iter().zip(want).fold((0f64, 0f64), |(e, b), (g, w)| (e + (*g as f64 - w).powi(2), b + w * w));
        let e = if got.len() == want.len() { (e / b).sqrt() } else { f64::NAN };
        let good = e < limit;
        fail += !good as usize;
        println!("  {what:58} off by {e:.1e}{}", if good { "" } else { "  <-- FAIL" });
    };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
    // a random matrix of n weights, row after row, and its values
    let mut fill = |ty: u32, n: usize| -> (Vec<u8>, Vec<f32>) {
        let mut out = vec![0u8; any::size(ty, n)];
        if ty == F16 || ty == BF16 {
            let v = out.chunks_exact_mut(2).map(|o| {
                let h = f32_to_f16((next() % 2003) as f32 * 1e-5 - 0.01);
                let h = if ty == F16 { h } else { (f16_to_f32(h).to_bits() >> 16) as u16 };
                o.copy_from_slice(&h.to_le_bytes());
                if ty == F16 { f16_to_f32(h) } else { bf16_to_f32(h) }
            }).collect();
            return (out, v);
        }
        let mut v = Vec::with_capacity(n);
        let to = kq::parts(out.as_mut_ptr(), n);
        for i in 0..n / 256 {
            let mut b: Vec<u8> = (0..kq::bytes(ty)).map(|_| next() as u8).collect();
            for at in kq::halves_at(ty) { b[at..at + 2].copy_from_slice(&f32_to_f16(if ty == Q6_K { 1e-5 } else { 1e-4 } + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
            v.extend(kq::values(ty, &b));
            unsafe { kq::store(ty, &kq::read(ty, &b), to, i, |c| i * 8 + c) };
        }
        (out, v)
    };
    let mut seed2 = 1234567u64;
    let mut rnd = || { seed2 ^= seed2 << 13; seed2 ^= seed2 >> 7; seed2 ^= seed2 << 17; ((seed2 >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    const N: usize = 70; // tokens of a prompt: more than one tile of 64
    const WIDEST: usize = 12288;
    let xh: Vec<u16> = (0..N * WIDEST).map(|_| f32_to_f16(rnd())).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxf, y) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4), hip::malloc(N * 1024 * 4));
    let act = |v: f64| if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 };
    // (rows, format) of the parts; no format: rows that only keep the layout. Rows of the draft head's end like that
    let mut test = |name: &str, k: usize, parts: &[(usize, u32)], limit: (f64, f64)| {
        let rows: usize = parts.iter().map(|p| p.0).sum();
        let (mut all, mut v, mut from, mut mem) = (Parts::default(), vec![], 0, vec![]);
        for &(n, ty) in parts {
            if ty != u32::MAX {
                let (mut b, w) = fill(ty, n * k);
                if ty == Q8_0 { // these lie as for the Q8_0 kernels
                    let (low, high) = (b[..n * k / 2].to_vec(), b[kq::ext_at(n * k)..].to_vec());
                    let sc = b[kq::sc_at(n * k)..][..n * k / 16].to_vec();
                    for i in 0..n * k { let (j, h) = (i / 32 * 16 + i % 16, i % 32 / 16 * 4); b[i] = low[j] >> h & 15 | (high[j] >> h & 15) << 4; }
                    b[n * k..][..sc.len()].copy_from_slice(&sc);
                    b.truncate(Parts::size(ty, n * k));
                }
                let p = up(b.as_ptr(), b.len());
                all.p[all.n as usize] = Part { w: p, from: from as i32, rows: n as i32, ty: ty as i32, pad: 0 };
                all.n += 1;
                mem.push(p);
                v.extend(w);
            }
            from += n;
        }
        let have = v.len() / k; // the rows that are there
        let m = all.mat(k, rows, |list| { let p = up(list.as_ptr(), list.len()); mem.push(p); p });
        let want: Vec<f64> = (0..N).flat_map(|t| { let (x, v) = (&xf[t * k..(t + 1) * k], &v); (0..have).map(move |r| v[r * k..(r + 1) * k].iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()) }).collect();
        let (per, th) = match k { 768 => (16, 96), 1536 => (8, 96), 3072 => (4, 96), 4096 => (4, 128), 6144 => (4, 192), _ => (4, 384) };
        let cut = |y: Vec<f32>, t: usize| (0..t).flat_map(|t| y[t * rows..t * rows + have].to_vec()).collect::<Vec<f32>>();
        let mut before: Vec<f32> = vec![];
        for t in [1, 3, 5, 6, VT] {
            s.launch(module.get(&format!("d_gemv_{k}_t{t}")), (groups(rows, per), 1), th, &Gemv { w: m.w, s: m.s, x: dxf, y, rows: rows as i32 });
            let mut got = vec![0f32; t * rows];
            s.copy_d2h(got.as_mut_ptr() as _, y, t * rows * 4);
            s.sync();
            let got = cut(got, t);
            told(&format!("{name}: writing, {t} tokens"), &got, &want[..t * have], limit.0);
            // a token's numbers must not depend on its neighbours
            if before.iter().zip(&got).any(|(a, b)| a.to_bits() != b.to_bits()) { told(&format!("{name}: {t} tokens, other bits than with fewer"), &[1.0], &[0.0], 0.0); }
            before = got;
        }
        let (g, by) = hip::tiles(N, rows);
        for squared in [false, true] {
            if squared && k != 3072 { continue; }
            s.launch(module.get(if squared { "p_gemm_act" } else { "p_gemm" }), g, 128, &Gemm { w: m.w, s: m.s, x: dxh, y, t: N as i32, k: k as i32, n: rows as i32, rows: by as i32 });
            let mut got = vec![0u16; N * rows];
            s.copy_d2h(got.as_mut_ptr() as _, y, N * rows * 2);
            s.sync();
            let want: Vec<f64> = want.iter().map(|&v| if squared { act(v) } else { v }).collect();
            told(&format!("{name}: reading{}", if squared { ", activated" } else { "" }), &cut(got.iter().map(|&h| f16_to_f32(h)).collect(), N), &want, limit.1);
        }
        for p in mem { hip::free(p); }
    };
    let limit = (2e-6, 1.2e-3);
    let none = u32::MAX;
    for ty in any::LIST.into_iter().chain([F16, BF16]) {
        println!("type {ty}");
        for k in [768, 1536, 3072, 4096, 6144, WIDEST] { test(&format!("type {ty}, {k} columns"), k, &[(144, ty)], limit); }
    }
    println!("several formats in one matrix");
    // queries, keys, values, gate, alpha, beta, and the attention's five, some as in real files; whole tiles of 128 rows but for the last ones
    for (i, p) in [
        vec![(128, Q6_K), (256, Q8_0), (128, Q6_K), (128, Q8_0), (24, BF16), (72, Q8_0)], vec![(128, Q4_K), (128, Q5_K), (128, Q4_K), (128, Q6_K), (24, Q8_0), (72, F16)],
        vec![(128, IQ4_XS), (128, Q4_K), (128, IQ3_S), (128, Q3_K), (24, F16), (72, BF16)], vec![(512, Q5_K), (96, BF16)], vec![(128, Q8_0), (128, Q2_K), (128, Q5_0), (128, Q4_0), (24, Q3_K), (72, Q6_K)],
        vec![(256, Q4_K), (128, Q6_K), (128, BF16), (4, F16)], vec![(256, Q8_0), (256, BF16), (4, none)],
    ].iter().enumerate() { test(&format!("mix {}", i + 1), 3072, p, limit); }
    println!("words");
    let ids: [u32; 8] = [0, 1, 77, 4095, 4096, 131071, 200001, VOCAB as u32 - 1];
    let all = VOCAB * H;
    let table = hip::malloc(all * 2 + 4096).next_multiple_of(4096);
    let (dids, st) = (up(ids.as_ptr() as _, 32), hip::malloc(8 * 3 * H * 4));
    for ty in any::LIST.into_iter().chain([F16, BF16]) {
        let mut want = vec![];
        for &id in &ids {
            let r = id as usize;
            let (b, v) = fill(ty, H);
            want.extend(v.into_iter().map(|v| v as f64));
            let pieces = if ty == F16 || ty == BF16 { vec![(0, r * H * 2, H * 2)] } else { vec![(0, r * H / 2, H / 2), (kq::sc_at(H), kq::sc_at(all) + r * H / 16, H / 16), (kq::sup_at(H), kq::sup_at(all) + r * H / 64, H / 64), (kq::ext_at(H), kq::ext_at(all) + r * kq::upper(ty, H), kq::upper(ty, H))] };
            for (from, to, n) in pieces { if n > 0 { s.copy_h2d(table + to as Ptr, b[from..].as_ptr(), n); s.sync(); } }
        }
        s.launch(module.get("d_embed"), (ids.len() as u32, 1), 96, &Embed { table: table + ty as Ptr, ids: dids, st });
        let mut y = vec![0f32; 8 * 3 * H];
        s.copy_d2h(y.as_mut_ptr() as _, st, y.len() * 4);
        s.sync();
        for stream in [0, 2] { told(&format!("words of type {ty}, stream {stream}"), &(0..8).flat_map(|t| y[(t * 3 + stream) * H..][..H].to_vec()).collect::<Vec<_>>(), &want, 1e-6); }
    }
    any_experts(&s, &module, &mut told)?;
    if fail > 0 { return Err(format!("any-test: {fail} FAIL")); }
    println!("any-test: PASS");
    any_speed(&s, &module)?;
    expert_speed(&s, &module)
}
/// A shared expert's matrix that is all zeros, as the kernels for any formats want it.
fn no_mat(s: &Stream, k: usize, rows: usize) -> Mat {
    use super::model::{Part, Parts};
    let size = Parts::size(crate::gguf::Q8_0, rows * k);
    let w = hip::malloc(size);
    s.zero(w, size);
    let mut p = Parts { n: 1, ..Default::default() };
    p.p[0] = Part { w, from: 0, rows: rows as i32, ty: crate::gguf::Q8_0 as i32, pad: 0 };
    p.mat(k, rows, |_| unreachable!())
}
/// Experts with made-up weights one after the other, on pages, as they lie in a slot; and their values: first and second matrix.
fn made_up(kind: usize, n: usize, next: &mut impl FnMut() -> u64) -> (Vec<u8>, Vec<[Vec<f32>; 2]>) {
    use super::any as mix;
    let size = mix::used(kind).next_multiple_of(4096);
    let mut all = vec![0u8; n * size];
    let [a, b] = mix::types(kind);
    let v = all.chunks_exact_mut(size).map(|e| {
        let ((x, v), (y, w)) = (mix::random(a, mix::N, next), mix::random(b, mix::N, next));
        unsafe { mix::pack_first(a, a, &x, e.as_mut_ptr(), 0..3); mix::pack_second(b, b, &y, e.as_mut_ptr().add(mix::second_at(kind)), 0..3); }
        [v, w]
    }).collect();
    (all, v)
}
/// The experts' kernels in every format, for writing and for prompts, compared with f64.
fn any_experts(s: &Stream, module: &Module, told: &mut dyn FnMut(&str, &[f32], &[f64], f64)) -> Result<(), String> {
    use super::any as mix;
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const N: usize = 100; // tokens of a prompt
    const HAVE: usize = 2; // experts
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let down = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    // half of the rows below 0, whatever the weights lean to
    let xh: Vec<u16> = (0..N).flat_map(|_| { let x: Vec<f32> = (0..L).map(|_| (next() % 20001) as f32 * 1e-4 - 1.0).collect(); let m = x.iter().sum::<f32>() / L as f32; x.into_iter().map(move |v| f32_to_f16(v - m)) }).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxf) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4));
    let act = |v: f64| if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 };
    let times = |w: &[f32], k: usize, x: &[f64]| -> Vec<f64> { w.chunks_exact(k).map(|w| w.iter().zip(x).map(|(a, b)| *a as f64 * *b).sum()).collect() };
    let (s1, s2) = (no_mat(s, H, I), no_mat(s, I, H));
    let (sx, sy, su) = (hip::malloc(VT * H * 4), hip::malloc(VT * I * 4), hip::malloc(VT * H * 4));
    s.zero(sx, VT * H * 4);
    let (mid, part) = (hip::malloc((VT * KX).max(HAVE * N) * I * 4), hip::malloc((VT * KX).max(N * KX) * L * 4));
    // which expert each choice of a token means, -1: one on the processor
    let of = |t: usize, k: usize| if (t + k) % 7 == 3 { -1 } else { ((t * 3 + k) % HAVE) as i32 };
    for kind in mix::some() {
        let [a, b] = mix::types(kind);
        println!("experts of types {a} and {b}");
        let (bytes, v) = made_up(kind, HAVE, &mut next);
        let size = bytes.len() / HAVE;
        let room = hip::malloc(bytes.len() + 4096);
        let arena = room.next_multiple_of(4096);
        s.copy_h2d(arena, bytes.as_ptr(), bytes.len());
        s.sync();
        // [expert][token]
        let mut refs: Vec<Vec<(Vec<f64>, Vec<f64>)>> = vec![vec![Default::default(); N]; HAVE];
        std::thread::scope(|sc| for (e, r) in refs.iter_mut().enumerate() { for (i, r) in r.chunks_mut(N / 10).enumerate() {
            let (v, xf, times, act) = (&v[e], &xf, &times, &act);
            sc.spawn(move || for (j, r) in r.iter_mut().enumerate() {
                let x: Vec<f64> = xf[(i * (N / 10) + j) * L..][..L].iter().map(|&x| x as f64).collect();
                let m: Vec<f64> = times(&v[0], L, &x).into_iter().map(act).collect();
                let o = times(&v[1], I, &m);
                *r = (m, o);
            });
        } });
        let mut before: Vec<f32> = vec![];
        for t in [1, 3, 4, VT] {
            let route: Vec<u32> = (0..t).flat_map(|t| { let mut r = [0u32; 31]; for k in 0..KX { let e = of(t, k); r[21 + k] = if e < 0 { u32::MAX } else { (e as usize * size / 4096) as u32 }; } r }).collect();
            let route = up(route.as_ptr() as _, route.len() * 4);
            s.zero(mid, VT * KX * I * 4); s.zero(part, VT * KX * L * 4);
            let f = FfnA { sw: s1.w, ss: s1.s, sx, sy, arena: arena + kind as Ptr, route, ex: dxf, ey: mid, to: Tell::default() };
            s.launch(module.get(&format!("d_ffn1_t{t}")), (1024 + groups(t * 640, 3), 1), 96, &f);
            s.launch(module.get(&format!("d_ffn2_t{t}")), (768 + t as u32 * 60, 1), 128, &FfnA { sw: s2.w, ss: s2.s, sx: sy, sy: su, ex: mid, ey: part, ..f });
            let (m, o) = (down(mid, t * KX * I), down(part, t * KX * L));
            let want = |second: bool| -> Vec<f64> { (0..t * KX).flat_map(|i| match of(i / KX, i % KX) { -1 => vec![0.0; if second { L } else { I }], e => { let r = &refs[e as usize][i / KX]; if second { r.1.clone() } else { r.0.clone() } } }).collect() };
            told(&format!("writing, {t} tokens: first matrix"), &m, &want(false), 3e-6);
            told(&format!("writing, {t} tokens: second matrix"), &o, &want(true), 4e-6);
            if before.iter().zip(&o).any(|(a, b)| a.to_bits() != b.to_bits()) { told(&format!("writing, {t} tokens, other bits than with fewer"), &[1.0], &[0.0], 0.0); }
            before = o;
            hip::free(route);
        }
        // prompts: token t's choice k = expert, so tasks are t * KX + k
        for (name, per, th) in [("", XT.0, XT.1), ("_wide", XT_WIDE.0, XT_WIDE.1)] {
            let (mut g, mut tasks) = (vec![], vec![]);
            for e in 0..HAVE { for from in (0..N).step_by(per) {
                let n = per.min(N - from);
                g.push((arena + (e * size) as Ptr, tasks.len() as u32, n as u32));
                tasks.extend((from..from + n).map(|t| (t * KX + e) as u32));
            } }
            let (dg, dt) = (up(g.as_ptr() as _, g.len() * 16), up(tasks.as_ptr() as _, tasks.len() * 4));
            s.zero(part, N * KX * L * 4);
            let x = ExpertA { groups: dg, tasks: dt, lat: dxh, inter: mid, part, kind: kind as i32 };
            s.launch(module.get(&format!("p_expert1{name}")), (XG.0, g.len() as u32), th, &x);
            s.launch(module.get(&format!("p_expert2{name}")), (XG.1, g.len() as u32), th, &x);
            let mut m = vec![0u16; HAVE * N * I];
            s.copy_d2h(m.as_mut_ptr() as _, mid, m.len() * 2);
            s.sync();
            let o = down(part, N * KX * L);
            let o: Vec<f32> = (0..HAVE * N).flat_map(|i| o[(i % N * KX + i / N) * L..][..L].to_vec()).collect();
            let what = if name.is_empty() { "reading" } else { "reading, wide" };
            told(&format!("{what}: first matrix"), &m.iter().map(|&h| f16_to_f32(h)).collect::<Vec<_>>(), &refs.iter().flatten().flat_map(|r| r.0.clone()).collect::<Vec<_>>(), 2e-3);
            told(&format!("{what}: second matrix"), &o, &refs.iter().flatten().flat_map(|r| r.1.clone()).collect::<Vec<_>>(), 2e-3);
            hip::free(dg); hip::free(dt);
        }
        hip::free(room);
    }
    for p in [dxh, dxf, s1.w, s2.w, sx, sy, su, mid, part] { hip::free(p); }
    Ok(())
}
/// How fast experts of each kind are, against the kernels for MXFP4 files. The weights are zeros, a sixth of the middle numbers is not.
fn expert_speed(s: &Stream, module: &Module) -> Result<(), String> {
    use super::any as mix;
    use crate::gguf::{IQ3_S, IQ4_XS, MXFP4, Q3_K, Q4_K, Q6_K, Q8_0};
    let own = Module::load(hip::gpu().nemochonk())?;
    const SLOTS: usize = 128;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mids: Vec<f32> = (0..VT * KX * I).map(|_| if next() % 6 == 0 { (next() % 1000) as f32 * 1e-3 } else { 0.0 }).collect();
    let (dm, x) = (up(mids.as_ptr() as _, mids.len() * 4), hip::malloc(VT * I * 4));
    s.zero(x, VT * I * 4);
    let (s1, s2) = (no_mat(s, H, I), no_mat(s, I, H));
    let (sy, ey) = (hip::malloc(VT * I * 4), hip::malloc(VT * KX * I * 4));
    let (dxh, tasks) = (hip::malloc(2048 * I * 2), up((0..2048u32).collect::<Vec<_>>().as_ptr() as _, 8192));
    let part = hip::malloc(2048 * L * 4);
    s.zero(dxh, 2048 * I * 2);
    println!("microseconds: first matrices (1 token, 4), second (1, 4), 16 groups of a prompt (first, second; the wide ones)");
    let pairs = [None, Some([MXFP4; 2]), Some([Q8_0; 2]), Some([Q6_K; 2]), Some([Q4_K, Q6_K]), Some([Q4_K; 2]), Some([IQ4_XS; 2]), Some([IQ3_S; 2]), Some([Q3_K; 2]), Some([Q3_K, Q4_K])];
    for p in pairs {
        let kind = p.map_or(0, |p| mix::kind(p).unwrap());
        let size = if p.is_some() { mix::used(kind).next_multiple_of(4096) } else { maths::SLOT };
        let room = hip::malloc(SLOTS * size + 4096);
        s.zero(room, SLOTS * size + 4096);
        let arena = room.next_multiple_of(4096);
        let module = if p.is_some() { module } else { &own };
        let routes: Vec<Ptr> = (0..8).map(|_| {
            let r: Vec<u32> = (0..VT).flat_map(|_| { let mut r = [0u32; 31]; for k in 0..KX { let i = next() as usize % SLOTS; r[21 + k] = if p.is_some() { i * size / 4096 } else { i } as u32; } r }).collect();
            up(r.as_ptr() as _, r.len() * 4)
        }).collect();
        // without lists of parts, what the own kernels read as weights and scales is there too: the same zeros
        let (a, b) = if p.is_some() { (s1, s2) } else { (Mat { s: s1.w + (I * H) as Ptr, ..s1 }, Mat { s: s2.w + (I * H) as Ptr, ..s2 }) };
        let time = |f: &dyn Fn(usize)| {
            let mut best = f64::MAX;
            for _ in 0..10 { s.sync(); let t0 = Instant::now(); for i in 0..32 { f(i); } s.sync(); best = best.min(t0.elapsed().as_secs_f64() * 1e6 / 32.0); }
            best
        };
        let mut line = format!("  {:16}", p.map_or("MXFP4 kernels".to_string(), |p| format!("types {}, {}", p[0], p[1])));
        for second in [false, true] { for t in [1, 4] {
            let k = module.get(&format!("d_ffn{}_t{t}", 1 + second as usize));
            line += &format!(" {:6.1}", time(&|i| {
                let f = FfnA { sw: a.w, ss: a.s, sx: x, sy, arena: arena + kind as Ptr, route: routes[i % 8], ex: if second { dm } else { x }, ey, to: Tell::default() };
                if second { s.launch(k, (768 + t as u32 * 60, 1), 128, &FfnA { sw: b.w, ss: b.s, ..f }) } else { s.launch(k, (1024 + groups(t * 640, 3), 1), 96, &f) }
            }));
        } }
        for (name, per, th) in [("", XT.0, XT.1), ("_wide", XT_WIDE.0, XT_WIDE.1)] {
            let g: Vec<(Ptr, u32, u32)> = (0..16).map(|i| (arena + ((i * 37 % SLOTS) * size) as Ptr, (i * per) as u32, per as u32)).collect();
            let dg = up(g.as_ptr() as _, 256);
            for (which, n) in [(1, XG.0), (2, XG.1)] {
                let k = module.get(&format!("p_expert{which}{name}"));
                line += &format!(" {:6.1}", time(&|_| s.launch(k, (n, 16), th, &ExpertA { groups: dg, tasks, lat: dxh, inter: dxh, part, kind: kind as i32 })));
            }
            hip::free(dg);
        }
        println!("{line}");
        for r in routes { hip::free(r); }
        hip::free(room);
    }
    for p in [dm, x, s1.w, s2.w, sy, ey, dxh, tasks, part] { hip::free(p); }
    Ok(())
}
/// How fast matrices of each format are read, against the kernels for Q8_0: the output head, and mixers one after the other, which are
/// small enough that what comes before the first weight counts. The weights are zeros.
fn any_speed(s: &Stream, module: &Module) -> Result<(), String> {
    use super::model::{Part, Parts};
    use crate::gguf::{BF16, F16, Q8_0};
    let own = Module::load(hip::gpu().nemochonk())?;
    let (big, small, many) = (VOCAB, 18528usize, 14usize);
    let room = VOCAB * H * 2;
    let (w, x, y) = (hip::malloc(room), hip::malloc(VT * H * 4), hip::malloc(VT * VOCAB * 4));
    s.zero(w, room); s.zero(x, VT * H * 4);
    let list = hip::malloc(many * std::mem::size_of::<Parts>());
    println!("microseconds: output head, mixer (1 token and 4), mixer of six parts");
    for ty in [None].into_iter().chain(crate::qwen4::any::LIST.into_iter().chain([F16, BF16]).map(Some)) {
        let module = if ty.is_some() { module } else { &own };
        let size = |rows: usize| Parts::size(ty.unwrap_or(Q8_0), rows * H);
        let one = |i: usize, rows: usize| { let at = w + (i * size(rows).next_multiple_of(4096)) as Ptr; match ty { None => Mat { w: at, s: at + (rows * H) as Ptr, k: H, n: rows }, Some(ty) => { let mut p = Parts { n: 1, ..Default::default() }; p.p[0] = Part { w: at, from: 0, rows: rows as i32, ty: ty as i32, pad: 0 }; p.mat(H, rows, |_| 0) } } };
        let time = |mats: &[Mat], t: usize| {
            let k = module.get(&format!("d_gemv_3072_t{t}"));
            let mut best = f64::MAX;
            for _ in 0..12 {
                s.sync();
                let t0 = Instant::now();
                for m in mats { s.launch(k, (groups(m.n, 4), 1), 96, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 }); }
                s.sync();
                best = best.min(t0.elapsed().as_secs_f64() * 1e6 / mats.len() as f64);
            }
            best
        };
        let mixers: Vec<Mat> = (0..many).map(|i| one(i, small)).collect();
        let mut line = format!("  {:20} {:7.1} {:7.1} {:7.1}", ty.map_or("Q8_0 kernels".to_string(), |t| format!("type {t}")), time(&[one(0, big)], 1), time(&mixers, 1), time(&mixers, 4));
        if let Some(ty) = ty {
            let six: Vec<Mat> = (0..many).map(|i| {
                let (mut p, mut from, mut at) = (Parts::default(), 0, w + (i * size(small).next_multiple_of(4096)) as Ptr);
                for rows in [3072, 9216, 4608, 1536, 24, 72] { p.p[p.n as usize] = Part { w: at, from: from as i32, rows: rows as i32, ty: ty as i32, pad: 0 }; p.n += 1; from += rows; at += size(rows) as Ptr; }
                p.mat(H, small, |b| { let to = list + (i * b.len()) as Ptr; s.copy_h2d(to, b.as_ptr(), b.len()); s.sync(); to })
            }).collect();
            line += &format!(" {:7.1}", time(&six, 1));
        }
        println!("{line}");
    }
    for p in [w, x, y, list] { hip::free(p); }
    Ok(())
}

/// `pyroclast beside-test`: the experts' first layers inside the launches of the mixer, alone on made-up weights, against the
/// separate launches: the bits must be equal. Then `d_merge_ahead`, whose answer comes while it reads, against `d_merge`.
pub fn beside_test() -> Result<(), String> {
    use super::any as mix;
    together_test()?;
    signs_test(false)?;
    beside_of(None)?;
    for kind in mix::some() { beside_of(Some(kind))?; }
    println!("beside-test: PASS");
    Ok(())
}
/// The draft head's look through signs: a state that looks like one row of the head has to lead to that word, also to a rare one.
/// `few`: with a head in Q4_K, as files with i-quants have it, and their kernels.
fn signs_test(few: bool) -> Result<(), String> {
    use crate::gguf::{f32_to_f16, Q4_K};
    let module = Module::load(if few { hip::gpu().nemochonki() } else { hip::gpu().nemochonk() })?;
    let k = |n: &str| module.get(n);
    let s = Stream::new();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let rows = FEW + 1024;
    let w: Vec<i8> = (0..rows * H / 8).flat_map(|_| rnd().to_le_bytes()).map(|b| (b as i8).max(-127)).collect();
    let sc: Vec<u16> = (0..rows * H / 32).map(|_| crate::gguf::f32_to_f16(1e-4 + (rnd() >> 48) as f32 * 1e-8)).collect();
    let norm: Vec<f32> = (0..H).map(|i| if i % 97 == 5 { 8.0 } else { 1.0 }).collect();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let (dn, x, y, token) = (up(norm.as_ptr() as _, H * 4), hip::malloc(H * 4), hip::malloc(16384 * 4), hip::malloc(256));
    // Q4_K with the same scales everywhere: a weight is 0.005 times a number from 0 to 15, less 0.0375
    let mut file = vec![0u8; if few { rows * H / 256 * 144 } else { 0 }];
    for b in file.chunks_exact_mut(144) {
        b[..2].copy_from_slice(&f32_to_f16(0.005 / 15.0).to_le_bytes());
        b[2..4].copy_from_slice(&f32_to_f16(0.0375 / 15.0).to_le_bytes());
        b[4..12].fill(15);
        b[12..16].fill(255);
        for x in b[16..].chunks_exact_mut(8) { x.copy_from_slice(&rnd().to_le_bytes()); }
    }
    let (head, table) = if few {
        use crate::muse::mixed;
        let mut packed = vec![0u8; mixed::size(Q4_K, rows * H)];
        unsafe { mixed::words(Q4_K, &file, 0, rows, H, packed.as_mut_ptr()) };
        let part = super::model::Part { w: up(packed.as_ptr(), packed.len()), from: 0, rows: rows as i32, ty: mixed::kernel_format(Q4_K) as i32, pad: 0 };
        let mut all = super::model::Parts::default();
        (all.p[0], all.n) = (part, 1);
        (all.few(H, rows, |_| unreachable!()), super::model::signs_of(&s, Q4_K, &file[..FEW * H / 256 * 144], dn, 8, &mut 0))
    } else {
        let head = Mat { w: up(w.as_ptr() as _, w.len()), s: up(sc.as_ptr() as _, sc.len() * 2), k: H, n: rows };
        (head, super::model::signs(&s, &head, dn, 8, &mut 0))
    };
    let number = |r: usize, c: usize| if few { let b = &file[(r * H + c) / 256 * 144 + 16..]; let i = c % 256; ((b[i / 64 * 32 + i % 32] >> (i / 32 % 2 * 4) & 15) as f32 * 0.005 - 0.0375) * 1.2 } else { w[r * H + c] as f32 * crate::gguf::f16_to_f32(sc[(r * H + c) / 32]) };
    let (ids, host) = (hip::host_alloc(EXTRA * 4, true) as *mut u32, hip::host_alloc(256, true) as *mut u32);
    for i in 0..EXTRA { unsafe { ids.add(i).write_volatile((FEW + i % 1024) as u32) }; }
    s.fill(y, 0xFE, (4096 + EXTRA) * 4);
    let (look, best, n) = (y + (8192 * 4) as Ptr, y + (10240 * 4) as Ptr, (FEW / 256) as u32);
    let mut us = f64::MAX;
    for i in 0..200 {
        let own = i % 4 == 3;
        let want = if own { FEW + rnd() as usize % 1024 } else { rnd() as usize % FEW };
        let v: Vec<f32> = (0..H).map(|c| number(want, c) * 100.0 + ((rnd() >> 40) as f32 / 8388608.0 - 1.0) * 6.0).collect();
        s.copy_h2d(x, v.as_ptr() as _, H * 4);
        s.sync();
        let t = Instant::now();
        s.launch(k("d_planes"), (1, 1), 96, &Planes { s: table, x, look });
        s.launch(k("d_signs"), (n, 1), 128, &SiftSigns { s: table, look, best });
        s.launch(k("d_finalists"), (n + 1024, 1), 32, &Finalists { best, ids: p(ids), x, y, head: head.w, scales: head.s, n: n as i32, all: rows as i32 });
        // the likeliest word, drawn from all, drawn from a nucleus: one word is so far ahead that all three have to find it
        let (inv_temp, top_p) = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.95)][i % 3];
        s.launch(k("d_draw_final"), (1, 1), 256, &DrawFinal { v: y, best, ids: p(ids), token, host: p(host), n: n as i32, own: EXTRA as i32, inv_temp, top_p, u: (rnd() >> 40) as f32 / 16777216.0, top_k: 0 });
        s.sync();
        us = us.min(t.elapsed().as_secs_f64() * 1e6);
        let got = unsafe { (host.read_volatile(), f32::from_bits(host.add(1).read_volatile())) };
        if got.0 as usize != want || !(got.1 > 0.0 && got.1 <= 1.001) { return Err(format!("signs: state {i} looks like word {want}, found {} with {}", got.0, got.1)); }
    }
    print!("the draft head's words by signs{}: 200 of 200 found,", if few { ", head in Q4_K" } else { "" });
    println!(" {us:.1} us (with the wait for the card)");
    for p in [head.w, if few { 0 } else { head.s }, dn, x, y, token] { if p != 0 { hip::free(p); } }
    Ok(())
}
/// d_choose against its three kernels one after the other: the same bits, also in the mails, many times in a row, because which group ends
/// last changes. Nothing waits here for an answer, so a mail that never comes is an error and no hanging card.
fn together_test() -> Result<(), String> {
    let module = Module::load(hip::gpu().nemochonk())?;
    let s = Stream::new();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let half = |v: f32| crate::gguf::f32_to_f16(v);
    let mut f = |n: usize, by: f32| -> Vec<f32> { (0..n).map(|_| ((rnd() >> 40) as f32 / 8388608.0 - 1.0) * by).collect() };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    const ROWS: usize = 6144;
    const XS: usize = 16; // inputs to begin at
    let x = f((VT + XS) * H, 1.0);
    let gate: Vec<u16> = f(2 * EXPERTS * H, 0.05).into_iter().map(half).collect();
    let bias = f(EXPERTS, 0.1);
    let weights: Vec<u32> = f(ROWS * H / 4, 1.0).into_iter().map(|v| v.to_bits().wrapping_mul(0x9E3779B1)).collect();
    let scales = vec![half(1e-3); ROWS * H / 32];
    let table: Vec<i32> = (0..EXPERTS as i32).map(|e| if e % 5 == 0 { -1 } else { e * 3 }).collect();
    let (dx, dg, db, dw, ds, dt) = (up(x.as_ptr() as _, x.len() * 4), up(gate.as_ptr() as _, gate.len() * 2), up(bias.as_ptr() as _, EXPERTS * 4), up(weights.as_ptr() as _, ROWS * H), up(scales.as_ptr() as _, scales.len() * 2), up(table.as_ptr() as _, EXPERTS * 4));
    let (logits, lat, route, y, done) = (hip::malloc(VT * EXPERTS * 4), hip::malloc(VT * L * 4), hip::malloc(VT * 124), hip::malloc(VT * ROWS * 4), hip::malloc(256));
    let mail = hip::host_alloc(VT * 4096, true);
    s.zero(done, 256);
    for t in 1..=VT {
        let mut best = [f64::MAX; 2];
        let mut want: Vec<Vec<u32>> = vec![];
        for (new, rounds) in [(false, 1), (true, 40)] {
            for round in 0..rounds {
                for i in 0..XS {
                    for (p, n) in [(logits, VT * EXPERTS * 4), (lat, VT * L * 4), (route, VT * 124), (y, VT * ROWS * 4)] { s.zero(p, n); }
                    s.sync();
                    unsafe { std::ptr::write_bytes(mail, 0, VT * 4096) };
                    let r = Router { gate: dg, dw, ds, x: dx + (i * H * 4) as Ptr, logits, lat };
                    let o = RouteA { logits, bias: db, lat, table: dt, route, mail: p(mail), seq: 7 + i as u32, batch: t as u32 };
                    let g = Gemv { w: dw, s: ds, x: dx + (i * H * 4) as Ptr, y, rows: ROWS as i32 };
                    let t0 = Instant::now();
                    if new { s.launch(module.get(&format!("d_choose_t{t}")), (CHOOSERS + groups(ROWS, 4), 1), 96, &Choose { r, o, g, done, to: Tell::default() }); }
                    else {
                        s.launch(module.get(&format!("d_router_t{t}")), (CHOOSERS, 1), 96, &r);
                        s.launch(module.get("d_route"), (t as u32, 1), 32, &o);
                        s.launch(module.get(&format!("d_gemv_3072_t{t}")), (groups(ROWS, 4), 1), 96, &g);
                    }
                    s.sync();
                    best[new as usize] = best[new as usize].min(t0.elapsed().as_secs_f64() * 1e6);
                    let mut all = vec![];
                    for (p, n) in [(logits, VT * EXPERTS), (lat, VT * L), (route, VT * 31), (y, VT * ROWS)] { let mut v = vec![0u32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); all.extend(v); }
                    all.extend(unsafe { std::slice::from_raw_parts(mail as *const u32, VT * 1024) });
                    if !new { want.push(all); } else if want[i] != all { return Err(format!("d_choose, {t} tokens, round {round}, input {i}: {} numbers differ", want[i].iter().zip(&all).filter(|(a, b)| a != b).count())); }
                }
            }
        }
        if want[0] == want[1] || (0..t).any(|k| want[0][want[0].len() - VT * 1024 + k * 1024] != 7) { return Err("d_choose: the test itself is wrong".into()); }
        println!("choosing + projection, {t} token(s): apart {:5.1} us, together {:5.1} us, same bits {} times (with the wait for the card)", best[0], best[1], 40 * XS);
    }
    Ok(())
}
/// `kind`: experts of any formats, see any.rs.
fn beside_of(kind: Option<usize>) -> Result<(), String> {
    let module = Module::load(if kind.is_some() { hip::gpu().nemochonka() } else { hip::gpu().nemochonk() })?;
    let s = Stream::new();
    if let Some(k) = kind { println!("experts of types {:?}", super::any::types(k)); }
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    const ALL: usize = 64;
    let slots = if kind.is_some() { 4 } else { ALL };
    let (nib, scl) = (4096 * 768 / 2, 4096 * 768 / 32);
    let slot = 2 * (nib + scl);
    let mut arena = vec![0u8; if kind.is_some() { 0 } else { slots * slot }];
    for (i, b) in arena.chunks_mut(8).enumerate() { let at = i * 8 % (nib + scl); let v = rnd().to_le_bytes(); for (x, v) in b.iter_mut().zip(v) { *x = if at < nib { v } else { 118 + v % 6 }; } }
    if let Some(k) = kind { arena = made_up(k, slots, &mut rnd).0; }
    let step = if kind.is_some() { arena.len() / slots / 4096 } else { 1 }; // what a slot's number counts
    let floats: Vec<f32> = (0..1 << 21).map(|_| (rnd() >> 40) as f32 / 8388608.0 - 1.0).collect();
    let below: Vec<f32> = floats.iter().take(64).map(|v| -v.abs() - 0.1).collect();
    let (sw, ss): (Vec<u64>, Vec<u16>) = ((0..I * H / 8).map(|_| rnd()).collect(), (0..I * H / 32).map(|_| crate::gguf::f32_to_f16(1e-3)).collect());
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let room = hip::malloc(arena.len() + 4096);
    let da = room.next_multiple_of(4096);
    s.copy_h2d(da, arena.as_ptr(), arena.len()); s.sync();
    let da = da + kind.unwrap_or(0) as Ptr;
    let (df, db, dw, ds) = ( up(floats.as_ptr() as _, floats.len() * 4), up(below.as_ptr() as _, 256), up(sw.as_ptr() as _, I * H), up(ss.as_ptr() as _, ss.len() * 2));
    let (dw, ds) = if kind.is_some() { let m = no_mat(&s, H, I); (m.w, m.s) } else { (dw, ds) };
    let routes: Vec<Ptr> = (0..6).map(|_| {
        let r: Vec<u32> = (0..VT).flat_map(|_| { let mut r = vec![0u32; 31]; for k in 0..KX { let v = rnd(); r[21 + k] = if v % 5 == 0 { u32::MAX } else { (v >> 8) as u32 % slots as u32 * step as u32 }; } r }).collect();
        up(r.as_ptr() as _, r.len() * 4)
    }).collect();
    let st: [Ptr; RING] = std::array::from_fn(|_| up(floats.as_ptr() as _, CONV + SSM));
    let (ey, sy, o, kv, q, iw) = (hip::malloc(VT * KX * I * 4), hip::malloc(VT * I * 4), hip::malloc(VT * 4096 * 4), hip::malloc(KV_BLOCK), hip::malloc(VT * 4096 * 4), hip::malloc(VT * 16));
    let mut bad = vec![];
    for gdp in [true, false] {
        for t in 1..=VT {
            if kind.is_some() && ![1, 3, VT].contains(&t) { continue; }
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
                        let f = FfnA { sw: dw, ss: ds, sx: df, sy, arena: da, route: routes[r % routes.len()], ex: df, ey, to: Tell::default() };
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
    // the answer comes while the other groups read (these need a plain Q8_0 matrix: not for files in any formats)
    if kind.is_none() {
        let (flag, stop, sum) = (hip::host_alloc(64, true) as *mut u32, hip::malloc(256), hip::malloc(VT * L * 4));
        for t in 1..=VT {
            for waits in [false, true] {
                // the last token waits, and of the others every second
                let r: Vec<u32> = (0..VT).flat_map(|i| { let cold = waits && i % 2 == (t - 1) % 2; let mut r = vec![0u32; 31]; r[0] = cold as u32; for k in 0..KX { r[11 + k] = (0.1f32 + k as f32 / 100.0).to_bits(); } if cold { r[21] = u32::MAX; } r }).collect();
                let m = Merge { route: up(r.as_ptr() as _, r.len() * 4), part: df, flag: p(flag), cpu: df, norm: df, out: sum, seq: 1, eps: 1e-6 };
                let read = |p: Ptr, n: usize| { let mut v = vec![0u32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
                s.zero(stop, 256);
                unsafe { flag.write_volatile(1); }
                s.launch(module.get("d_merge"), (t as u32, 1), 256, &m);
                let want = read(sum, t * L);
                s.zero(sum, VT * L * 4);
                s.sync();
                unsafe { flag.write_volatile(0); }
                s.launch(module.get("d_merge_ahead"), (t as u32 + FETCHERS, 1), 256, &MergeAhead { m, w: dw, s: ds, stop, rows: I as i32, batch: t as u32, groups: FETCHERS, pad: 0 });
                s.record(Event::new());                            // hands it to the GPU
                std::thread::sleep(std::time::Duration::from_millis(2));
                unsafe { flag.write_volatile(1); }
                if read(sum, t * L) != want || want.iter().all(|v| *v == 0) || read(stop, 1)[0] != waits as u32 { bad.push(format!("merge and reading ahead, {t} tokens, waits {waits}")); }
            }
        }
        hip::free(stop); hip::free(sum);
    }
    for p in st.into_iter().chain(routes).chain([room, df, db, ey, sy, o, kv, q, iw]) { hip::free(p); }
    if bad.is_empty() { Ok(()) } else { Err(format!("beside-test: {}", bad.join(", "))) }
}

/// `pyroclast chats-test`: the kernels that serve several chats in one launch, alone on made-up numbers, against a launch per chat: the
/// bits must be equal, and nothing else may be written.
pub fn chats_test() -> Result<(), String> {
    use crate::gguf::f32_to_f16;
    let module = Module::load(hip::gpu().nemochonk())?;
    let k = |n: &str| module.get(n);
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / 8388608.0 - 1.0 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let floats: Vec<f32> = (0..1 << 21).map(|_| rnd()).collect();
    let below: Vec<f32> = floats.iter().take(64).map(|v| -v.abs() - 0.1).collect();
    let keys: Vec<u16> = (0..KV_BLOCK / 2).map(|_| f32_to_f16(rnd())).collect();
    let (df, db) = (up(floats.as_ptr() as _, floats.len() * 4), up(below.as_ptr() as _, 256));
    const ADIM: usize = 4740; // values per token of the projection
    const LONG: usize = 3000; // a chat that has a list of chosen positions
    let lists: Vec<i32> = (0..VT * TOPN).map(|i| (i % TOPN + (i % TOPN) * (LONG - TOPN) / TOPN) as i32).collect();
    let dl = up(lists.as_ptr() as _, lists.len() * 4);
    let mut bad = vec![];
    // rows and positions of the chats; one ends right before positions have to be chosen
    let mixes: [&[(usize, usize)]; 6] = [&[(1, 5), (1, LONG)], &[(3, 5), (1, LONG), (2, TOPN - 2)], &[(1, LONG), (4, 100), (1, 0), (2, LONG + 7)], &[(4, 700), (4, LONG)], &[(1, 0), (1, 1), (1, 2047), (1, 2048), (1, LONG), (1, 9), (1, 4000), (1, 31)], &[(1, 5), (2, 100), (4, 250)]];
    for chats in mixes {
        let n: usize = chats.iter().map(|c| c.0).sum();
        let first: Vec<usize> = std::iter::once(0).chain(chats.iter().scan(0, |a, c| { *a += c.0; Some(*a) })).collect();
        let mut all: [Vec<Vec<u32>>; 2] = [vec![], vec![]];
        for (together, out) in all.iter_mut().enumerate() {
            let state = CONV + SSM;
            let from: Vec<Ptr> = (0..chats.len()).map(|c| up(unsafe { floats.as_ptr().add(c * 1000) } as _, state)).collect();
            let kv: Vec<Ptr> = chats.iter().map(|_| up(keys.as_ptr() as _, KV_BLOCK)).collect();
            let sizes = [VT * state, VT * 4096 * 4, VT * 4096 * 4, VT * 16, VT * 16 * TOPN * 4, VT * 64 * 4096 * 4, VT * 4096 * 4];
            let b: Vec<Ptr> = sizes.iter().map(|&n| { let p = hip::malloc(n); s.zero(p, n); p }).collect();
            let to: [Ptr; VT] = std::array::from_fn(|t| b[0] + (t * state) as Ptr);
            let g = GdpA { x: df, conv: df, a: db, dt: df, norm: df, out: b[1], st: [0; RING], c: 0, s: CONV as Ptr, ring: 0, t: n as i32, eps: 1e-6 };
            let a = AttnA { x: df, kv: 0, q: b[2], iw: b[3], nw: df, nb: df, y: b[6], score: 0, list: 0, dots: b[4], part: b[5], layer: 3, pos: 0, t: n as i32, chunk: 32, stride: 0, eps: 1e-6 };
            let keys_seen = |end: usize| groups(end.min(TOPN), 32);
            if together == 1 {
                let c = ChatsA { first: std::array::from_fn(|i| first.get(i).copied().unwrap_or(n) as i32), chats: chats.len() as i32, from: std::array::from_fn(|i| from.get(i).copied().unwrap_or(0)), to };
                s.launch(k("c_gdp"), (24 * chats.len() as u32, 1), 256, &GdpChats { g, c });
                let rows: Vec<(Ptr, i32)> = chats.iter().zip(&kv).flat_map(|(c, &v)| (0..c.0).map(move |t| (v + KV_BLOCK as Ptr, (c.1 + t) as i32))).collect();
                let mut c = AttnChats { a, kv: std::array::from_fn(|i| rows.get(i).map_or(0, |r| r.0)), pos: std::array::from_fn(|i| rows.get(i).map_or(0, |r| r.1)) };
                s.launch(k("c_attn_prep"), (n as u32, 1), 256, &c);
                c.a.list = dl;
                let end = chats.iter().map(|c| c.0 + c.1).max().unwrap();
                let e = keys_seen(end);
                let (soft, soft_threads) = if end <= 256 { ("c_soft_short", 32) } else { ("c_soft", 256) };
                for (name, g, th) in [("c_dot", e, 32), (soft, 16, soft_threads), ("c_val", e * 4, 32), ("c_attn_sum", 16, 256)] { s.launch(k(name), (g, n as u32), th, &c); }
            } else {
                for (i, &(t, pos)) in chats.iter().enumerate() {
                    let r = first[i];
                    let at = |p: Ptr, bytes: usize| p + (r * bytes) as Ptr;
                    s.launch(k("d_gdp"), (24, 1), 256, &GdpA { x: at(df, GDIM * 4), out: at(g.out, 24 * 64 * 4), st: std::array::from_fn(|j| if j == 0 { from[i] } else { to.get(r + j - 1).copied().unwrap_or(0) }), t: t as i32, ..g });
                    let mut a = AttnA { x: at(df, ADIM * 4), kv: kv[i] + KV_BLOCK as Ptr, q: at(a.q, 4096 * 4), iw: at(a.iw, 16), y: at(a.y, 4096 * 4), dots: at(a.dots, 16 * TOPN * 4), part: at(a.part, 64 * 4096 * 4), pos: pos as i32, t: t as i32, ..a };
                    s.launch(k("d_attn_prep"), (t as u32, 1), 256, &a);
                    if pos >= TOPN { a.list = at(dl, TOPN * 4); }
                    let e = keys_seen(pos + t);
                    for (name, g, th) in [("a_dot", e, 32), ("a_soft", 16, 256), ("a_val", e, 32), ("d_attn_sum", 16, 256)] { let g = if name == "a_val" { g * 4 } else { g }; s.launch(k(name), (g, t as u32), th, &a); }
                }
            }
            s.sync();
            for (&p, n) in b.iter().zip(sizes).chain(from.iter().map(|p| (p, state))).chain(kv.iter().map(|p| (p, KV_BLOCK))) { let mut v = vec![0u32; n / 4]; s.copy_d2h(v.as_mut_ptr() as _, p, n); s.sync(); out.push(v); hip::free(p); }
        }
        let names = ["states", "recurrence", "queries", "weights", "dots", "parts", "attention"];
        let differ: Vec<String> = all[0].iter().zip(&all[1]).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| names.get(i).map_or(format!("buffer {i}"), |n| n.to_string())).collect();
        let usable = [0, 1, 2, 6].iter().all(|&i| all[1][i].iter().any(|&v| v != 0) && all[1][i].iter().all(|&v| f32::from_bits(v).is_finite()));
        println!("{} chats, rows and positions {chats:?}: {}", chats.len(), if !usable { "NO USABLE NUMBERS".into() } else if differ.is_empty() { "same bits".into() } else { format!("DIFFERENT: {}", differ.join(", ")) });
        if !usable || !differ.is_empty() { bad.push(format!("{chats:?}")); }
    }
    if bad.is_empty() { println!("chats-test: PASS"); Ok(()) } else { Err(format!("chats-test: {}", bad.join(", "))) }
}

/// Part of `pyroclast iq-test`: the kernels for files with experts in i-quants, and the processor's, on made-up experts against f64.
pub fn iq_test() -> Result<(), String> { signs_test(true)?; iq_test_of(false)?; iq_test_of(true) }
/// `more`: the kernels for files that have experts in other formats beside i-quants.
fn iq_test_of(more: bool) -> Result<(), String> {
    use super::experts::{pack2, SLOT, W_SCL};
    use super::model::{Part, Parts};
    use super::{any as mix, iq};
    use crate::gguf::{f16_to_f32, f32_to_f16, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, MXFP4, Q2_K, Q3_K, Q5_K, Q6_K};
    let module = Module::load(if more { hip::gpu().nemochonkm() } else { hip::gpu().nemochonki() })?;
    println!("kernels: {}", if more { "nemochonkm" } else { "nemochonki" });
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
    let second = |kind: usize, t: usize, f: &FfnA| {
        let layout = iq::layout(kind);
        let name = match layout { Layout::Columns => "d_ffn2", Layout::Rows => "d_ffn2_whole", Layout::Col4 => "d_ffn2_col4" };
        let (n, threads) = second_size(layout, t, true);
        s.launch(module.get(&format!("{name}_t{t}")), (n, 1), threads, f);
    };
    // the shared expert's matrices, 8 bits
    let q8: Vec<u8> = (0..I * H).map(|_| (bits() % 255) as u8).collect();
    let sc: Vec<u16> = (0..I * H / 32).map(|_| f32_to_f16(1e-4 + (bits() % 100) as f32 * 1e-6)).collect();
    let xs: Vec<f32> = (0..VT * I).map(|_| (bits() >> 40) as f32 / 8388608.0 - 1.0).collect();
    let v8 = |r: usize, k: usize, x: &[f32]| (0..k).map(|i| q8[r * k + i] as i8 as f64 * f16_to_f32(sc[(r * k + i) / 32]) as f64 * x[i] as f64).sum::<f64>();
    let (dxh, dxf, dq, dsc, dxs) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4), up(q8.as_ptr(), q8.len()), up(sc.as_ptr() as _, sc.len() * 2), up(xs.as_ptr() as _, xs.len() * 4));
    let (ey, part, sy, inter, st) = (hip::malloc(VT * KX * I * 4), hip::malloc(N * KX * L * 4), hip::malloc(VT * I * 4), hip::malloc(N * I * 2), hip::malloc((CONV + SSM) * 2));
    let act = |v: f64| if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 };
    let kinds = [(IQ3_S, IQ3_XXS), (IQ3_XXS, IQ3_S), (IQ3_S, IQ2_S), (IQ2_XXS, IQ1_M), (IQ2_XS, IQ2_XXS), (IQ2_S, IQ2_XS), (IQ1_M, IQ3_S)].map(|(a, d)| iq::kind([a, d]).unwrap());
    use crate::gguf::{IQ4_XS as X4, Q4_K as K4, Q8_0 as K8};
    let others = [(IQ1_M, Q2_K), (Q2_K, IQ2_XXS), (Q3_K, Q3_K), (Q3_K, K4), (K4, Q5_K), (Q5_K, Q6_K), (Q6_K, X4), (X4, K8), (K8, MXFP4), (MXFP4, IQ3_S), (IQ3_XXS, MXFP4), (MXFP4, Q2_K)].map(|(a, d)| iq::kind([a, d]).unwrap());
    for k in kinds.into_iter().chain(others.into_iter().filter(|_| more)).chain(mix::kind([MXFP4; 2])) {
        let (quants, bytes) = (iq::is(k), if iq::is(k) { iq::used(k) } else { mix::used(k) });
        println!("experts: types {:?}", if quants { iq::types(k) } else { mix::types(k) });
        let mut b = vec![0u8; (PAGE + 1) * 4096 + bytes + 4096];
        // on a page, as in the engine: the lower bits of an address are the kind
        let e = b.as_mut_ptr().wrapping_add(b.as_ptr().align_offset(4096) + PAGE * 4096);
        let mut small = || bits() as u32;
        let (mut w1, mut w2) = (vec![], vec![]);
        if !quants {
            let file: Vec<u8> = (0..2 * W_SCL * 17).map(|i| if i % 17 == 0 { 116 + (small() % 5) as u8 } else { small() as u8 }).collect();
            unsafe { super::model::pack1(&file[..W_SCL * 17], e, 0..W_SCL); pack2(file.as_ptr().add(W_SCL * 17), e.add(SLOT / 2), 0..maths::PIECES); }
            let v: Vec<f32> = file.chunks_exact(17).flat_map(|b| { let u = f32::from_bits((b[0] as u32) << 23); (0..32).map(move |i| super::experts::LUT[(b[1 + i % 16] >> (i / 16 * 4) & 15) as usize] * u).collect::<Vec<_>>() }).collect();
            (w1, w2) = (v[..I * L].to_vec(), v[I * L..].to_vec());
        } else {
            for (i, at, w) in [(0, 0, &mut w1), (1, iq::second_at(k), &mut w2)] {
                let ty = iq::types(k)[i];
                let (file, v) = iq::made_up(ty, &mut small);
                w.extend(v.into_iter().map(|v| v as f32));
                unsafe { iq::pack(i, ty, &file, e.add(at), 0..3) };
            }
        }
        let room = hip::malloc(b.len());
        let arena = room.next_multiple_of(4096);
        s.copy_h2d(arena + (PAGE * 4096) as Ptr, e, bytes); s.sync();
        let mids: Vec<Vec<f64>> = (0..N).map(|t| (0..I).map(|r| act(w1[r * L..(r + 1) * L].iter().zip(&xf[t * L..]).map(|(a, b)| *a as f64 * *b as f64).sum())).collect()).collect();
        let outs: Vec<Vec<f64>> = mids[..VT].iter().map(|m| (0..L).map(|r| w2[r * I..(r + 1) * I].iter().zip(m).map(|(a, b)| *a as f64 * b).sum()).collect()).collect();
        // decode: every token has the expert at ranks 0 and 5, the last one also at 9
        let mut route = vec![0u32; 31 * VT];
        for t in 0..VT { for i in 0..KX { route[t * 31 + 21 + i] = if i == 0 || i == 5 || i == 9 && t == VT - 1 { PAGE as u32 } else { u32::MAX }; } }
        let r = up(route.as_ptr() as _, route.len() * 4);
        let mut alone: Vec<Vec<u32>> = vec![];
        for t in [1usize, 3, VT] {
            let f = FfnA { sw: dq, ss: dsc, sx: dxs, sy, arena: arena + k as Ptr, route: r, ex: dxf, ey, to: Tell::default() };
            s.zero(ey, VT * KX * I * 4); s.zero(part, VT * KX * L * 4);
            s.launch(module.get(&format!("d_ffn1_t{t}")), (groups(I, few_rows(true)) + groups(t * 640, 3), 1), 96, &f);
            s.sync();
            let mid = floats(ey, t * KX * I);
            second(k, t, &FfnA { ex: ey, ey: part, ..f });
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
            if floats(ey, t * KX * I).iter().zip(&mid).any(|(a, b)| a.to_bits() != b.to_bits()) { return Err(format!("iq-test: kind {k}, {t} tokens: other bits beside the mixer")); }
        }
        if alone.iter().any(|a| *a != alone[0]) { return Err(format!("iq-test: kind {k}: a token's numbers depend on the others")); }
        if quants || more {
            // prompt: 100 tokens, all of them with this expert at rank 3
            #[repr(C)] struct G { e: Ptr, off: u32, cnt: u32 }
            let tasks = up((0..N as u32).map(|t| t * KX as u32 + 3).collect::<Vec<_>>().as_ptr() as _, N * 4);
            let g = [G { e: arena + (PAGE * 4096) as Ptr, off: 0, cnt: 64 }, G { e: arena + (PAGE * 4096) as Ptr, off: 64, cnt: 36 }, G { e: arena + (PAGE * 4096) as Ptr, off: 0, cnt: N as u32 }];
            let g = up(g.as_ptr() as _, 48);
            let mut before = vec![];
            for (wide, first, second, n, th) in [(false, "p_expert1", "p_expert2", 2, XT.1), (true, "p_expert1_wide", "p_expert2_wide", 1, XT_WIDE.1)] {
                let x = ExpertA { groups: g + if wide { 32 } else { 0 }, tasks, lat: dxh, inter, part, kind: k as i32 };
                s.zero(inter, N * I * 2); s.zero(part, N * KX * L * 4);
                s.launch(module.get(first), (XG.0, n), th, &x);
                s.launch(module.get(second), (XG.1, n), th, &x);
                s.sync();
                let (m, y) = (halves(inter, N * I), floats(part, N * KX * L));
                told(if wide { "reading, 128 per group, first half" } else { "reading, first half (f16 weights and results)" }, &m, &mids.concat(), 6e-4);
                told("  second half", &(0..VT).flat_map(|t| y[(t * KX + 3) * L..(t * KX + 4) * L].to_vec()).collect::<Vec<_>>(), &outs.concat(), 6e-4);
                let bits: Vec<u32> = m.iter().chain(&y).map(|v| v.to_bits()).collect();
                if wide && bits != before { return Err(format!("iq-test: kind {k}: 128 tokens per group give other bits than 64")); }
                before = bits;
            }
            for p in [tasks, g] { hip::free(p); }
        }
        let mut one = vec![0f32; L];
        unsafe { maths::expert(e.wrapping_add(if quants { k } else { 0 }), &[xf.as_ptr()], &[one.as_mut_ptr()], &mut vec![]) };
        told("processor", &one, &outs[0], 2e-6);
        for p in [room, r] { hip::free(p); }
    }
    // the large matrices: every format alone, and beside others in one matrix; the shared expert's
    use crate::gguf::{IQ1_S, IQ4_XS, Q4_K, Q8_0};
    use crate::muse::mixed;
    let mut small = || bits() as u32;
    // a random part as the file has it, and as the loader puts it into VRAM
    let mut part_of = |ty: u32, rows: usize, k: usize| -> (Vec<u8>, Part) {
        let (n, mut file) = (rows * k, vec![]);
        let mut m = vec![0u8; mixed::size(ty, n)];
        let at = mixed::places(ty, n);
        let to: [*mut u8; 4] = std::array::from_fn(|i| unsafe { m.as_mut_ptr().add(at[i]) });
        for i in 0..n / 256 { let b = mixed::made_up(ty, &mut small); unsafe { mixed::store(ty, &mixed::read(ty, &b), to, i, |c| i * 8 + c) }; file.extend(b); }
        (file, Part { w: up(m.as_ptr(), m.len()), from: 0, rows: rows as i32, ty: mixed::kernel_format(ty) as i32, pad: 0 })
    };
    let row = |ty: u32, file: &[u8], r: usize, k: usize| -> Vec<f64> { let each = mixed::bytes(ty); file[r * k / 256 * each..(r + 1) * k / 256 * each].chunks_exact(each).flat_map(|b| mixed::weights(ty, b)).collect() };
    let xh: Vec<u16> = (0..N * 4096).map(|i| f32_to_f16(xs[i % xs.len()] * 1.7)).collect();
    let xw: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxw, y) = (up(xh.as_ptr() as _, xh.len() * 2), up(xw.as_ptr() as _, xw.len() * 4), hip::malloc(N * 4096 * 4));
    let none = up(vec![u32::MAX; 31 * VT].as_ptr() as _, 31 * VT * 4);
    let dot = |w: &[f64], t: usize| w.iter().zip(&xw[t * w.len()..]).map(|(a, b)| a * *b as f64).sum::<f64>();
    for (ty, name) in [(Q4_K, "Q4_K"), (IQ4_XS, "IQ4_XS"), (IQ3_S, "IQ3_S"), (IQ3_XXS, "IQ3_XXS"), (IQ2_S, "IQ2_S"), (IQ2_XS, "IQ2_XS"), (IQ2_XXS, "IQ2_XXS"), (IQ1_M, "IQ1_M"), (IQ1_S, "IQ1_S")] {
        println!("large matrices in {name}");
        for (k, parts) in [(3072usize, vec![(IQ3_S, 128usize), (ty, 256), (Q4_K, 128), (Q8_0, 96)]), (1536, vec![(ty, 256)]), (3072, vec![(Q8_0, 128), (ty, 96)])] {
            let (mut all, mut n, mut want) = (Parts::default(), 0, vec![vec![]; N]);
            for (i, &(ty, rows)) in parts.iter().enumerate() {
                let (file, p) = part_of(ty, rows, k);
                all.p[i] = Part { from: n as i32, ..p };
                all.n += 1;
                for r in 0..rows { let w = row(ty, &file, r, k); for (t, v) in want.iter_mut().enumerate() { v.push(dot(&w, t)); } }
                n += rows;
            }
            let mut list = 0;
            let m = all.few(k, n, |b| { list = up(b.as_ptr(), b.len()); list });
            for t in [1usize, 3, 6, VT] {
                s.zero(y, t * m.n * 4);
                s.launch(module.get(&format!("d_gemv_{k}_t{t}")), (groups(m.n, few_rows(true) * if k == 3072 { 1 } else { 2 }), 1), 96, &Gemv { w: m.w, s: m.s, x: dxw, y, rows: m.n as i32 });
                s.sync();
                told(&format!("writing, {k} columns, {} part(s), {t} token(s)", parts.len()), &floats(y, t * m.n), &want[..t].concat(), 1e-6);
            }
            for rows in [false, true] {
                let (gt, gr) = (groups(N, 256), groups(m.n, 128));
                s.zero(y, N * m.n * 2);
                s.launch(module.get("p_gemm"), if rows { (gr, gt) } else { (gt, gr) }, 256, &Gemm { w: m.w, s: m.s, x: dxh, y, t: N as i32, k: k as i32, n: m.n as i32, rows: rows as i32 });
                s.sync();
                told("reading (f16 weights and results)", &halves(y, N * m.n), &want.concat(), 6e-4);
            }
            for p in all.p.iter().map(|p| p.w).chain([list]).filter(|&p| p != 0) { hip::free(p); }
        }
        for (k, rows, first) in [(3072usize, 4096usize, true), (4096, 3072, false)] {
            let (file, p) = part_of(ty, rows, k);
            let m = Parts { p: std::array::from_fn(|i| if i == 0 { p } else { Part::default() }), n: 1, pad: 0 }.few(k, rows, |_| unreachable!());
            // every kernel for second matrices calculates the shared expert's too
            let ways = if first { vec![kinds[0]] } else { vec![kinds[0], kinds[2], iq::kind([MXFP4; 2]).unwrap()] };
            for (kind, t) in ways.into_iter().flat_map(|kind| [(kind, 1usize), (kind, VT)]) {
                let f = FfnA { sw: m.w, ss: m.s, sx: dxw, sy: y, arena: kind as Ptr, route: none, ex: 0, ey: 0, to: Tell::default() };
                s.zero(y, t * rows * 4);
                if first { s.launch(module.get(&format!("d_ffn1_t{t}")), (groups(I, few_rows(true)), 1), 96, &f); } else { second(kind, t, &f); }
                s.sync();
                let y = floats(y, t * rows);
                let pick: Vec<usize> = (0..rows).step_by(61).collect();
                let want: Vec<f64> = pick.iter().map(|&r| { let v = dot(&row(ty, &file, r, k), t - 1); if first { act(v) } else { v } }).collect();
                let half = if first { "first half".into() } else { format!("second half beside {:?}", iq::layout(kind)) };
                told(&format!("shared expert, {half}, {t} token(s)"), &pick.iter().map(|&r| y[(t - 1) * rows + r]).collect::<Vec<_>>(), &want, 1e-6);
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
    let m1 = best(&|| s.launch(k1, (groups(t, 32), groups(n, 256)), 256, &base));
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
        for (n, t, step, split) in [(all, t, 16usize, false), (all, t, 8, false), (all, 64, 16, false), (all, 64, 16, true), (all, 32, 16, true), (all - 1000, 37, 16, false), (all - 1000, 29, 16, true), (all, 9, 16, true),
            (131072, t, 16, false), (131072, t, 8, false), (70001, t, 8, false), (70001, 1, 4, false)] {
            let x = AttnA { x: diq, kv: kv + (BLOCKS * KV_BLOCK) as Ptr, iw: diw, score, pos: (n - t) as i32, t: t as i32, stride: n as i32, list: l1, ..base };
            let top = Top { v: score, hist: 0, meta: 0, cnt: 0, out: l0, stride: n as i32, n0: (n - t + 1) as i32, inc: 1, level: 0 };
            let ka = k("p_idx_tiles");
            let (kb, kw) = if t < 16 { (k("t_row"), 256) } else if n > T_ROW_MANY_FROM { (k("t_row_many"), 512) } else { (k("t_row_more"), 1024) };
            let m0 = best(&|| s.launch(ka, (groups(t, 32), groups(n, 256)), 256, &x));
            let m1 = best(&|| s.launch(kb, (t as u32, 1), kw, &top));
            let few = Sift::sample(&x, t, step, room);
            // split as in `attention`: the scores somewhere else, the rest over the sample
            let sift = if split { Sift::rows(&x, room, room + (t * (n.next_multiple_of(Sift::SEG) * 2 + Sift::SEGS * 2 + 4)) as Ptr, room + (t * 4) as Ptr) }
                else { Sift::batch(&x, room, room + (t * (few.nf as usize * 4 + 4)) as Ptr) };
            let ks = ["p_sift_few", "p_sift_floor", "p_sift", "p_sift_best"].map(k);
            s.copy_h2d(l1, vec![0u8; t * TOPN * 4].as_ptr(), t * TOPN * 4);
            let m = best(&|| { few.limits(&s, ks[0], ks[1]); sift.search(&s, ks[2], ks[3]); });
            let (tt, nn) = (t, n);
            let each = [best(&|| s.launch(ks[0], (groups(few.nf as usize, 16), 1), 32, &few)), best(&|| s.launch(ks[1], (tt as u32, 1), 256, &few)),
                best(&|| s.launch(ks[2], (groups(tt, 64), groups(nn, Sift::SEG)), 256, &sift)), best(&|| s.launch(ks[3], (tt as u32, 1), 256, &sift))];
            let (v0, v1) = (fetch(l0, t * TOPN), fetch(l1, t * TOPN));
            let wrong = (0..t).filter(|r| (0..TOPN).any(|i| v0[r * TOPN + i].to_bits() != v1[r * TOPN + i].to_bits())).count();
            println!("search in {n}, {t} tokens, every {step}th{}: scores {m0:.3} + best 2048 {m1:.3} ms | sifted {m:.3} ms ({:.3} few, {:.3} floor, {:.3} sift, {:.3} best), {}", if split { ", split" } else { "" }, each[0], each[1], each[2], each[3], if wrong == 0 { "the same lists".into() } else { format!("{wrong} DIFFERENT LISTS") });
            if wrong > 0 { bad.push("search"); }
        }
        for p in [kv, score, l0, l1, room, diw] { hip::free(p); }
    }
    for p in [kv, diq, diw, dq, dl, score, dots] { hip::free(p); }
    // the best 2048, with many equal values
    let old = ["t_hist", "t_pick", "t_count", "t_emit"].map(k);
    for (n, t) in [(2049usize, 128usize), (4096, 128), (32768, 128), (32768, 1), (131072, 64), (131072, 1), (262144, 32)] {
        let (new, nw) = if t < 16 { (k("t_row"), 256) } else if n > T_ROW_MANY_FROM { (k("t_row_many"), 512) } else { (k("t_row_more"), 1024) };
        let v: Vec<f32> = (0..n * t).map(|i| { let r = rnd(); if i / n % 2 == 1 { (r * 40.0).round() * 0.25 } else { r * r * r * 7.0 } }).collect();
        let dv = up(v.as_ptr() as _, v.len() * 4);
        let (hist, meta, cnt, out) = (up(vec![0u8; t * 8192].as_ptr(), t * 8192), hip::malloc(t * 16), hip::malloc(t * 1024), hip::malloc(t * TOPN * 4));
        let a = Top { v: dv, hist, meta, cnt, out, stride: n as i32, n0: (n + 1 - t) as i32, inc: 1, level: 0 };
        let g = (groups(n, 8192), t as u32);
        let m0 = best(&|| { for level in 0..3 { let a = Top { level, ..a }; s.launch(old[0], g, 256, &a); s.launch(old[1], (1, t as u32), 32, &a); } s.launch(old[2], g, 256, &a); s.launch(old[3], g, 256, &a); });
        let v0 = fetch(out, t * TOPN);
        s.copy_h2d(out, vec![0u8; t * TOPN * 4].as_ptr(), t * TOPN * 4);
        let m1 = best(&|| s.launch(new, (t as u32, 1), nw, &a));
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
    let ffn = FfnA { sw: 0, ss: 0, sx: 0, sy: 0, arena: 0, route: droute, ex: 0, ey: 0, to: Tell::default() };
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
    // Whole-VRAM layout for p_idx_tiles_l (less_whole with the production Kv::Int8 block geometry):
    // each physical block holds per-layer K/V (wlayer bytes) followed by the layer's indexer keys (KV_IDX_LAYER).
    let wblock = kv_block(Kv::Int8)?;
    let wlayer = kv_kv_layer(Kv::Int8);
    let wof = wblock / KV_LAYERS;
    let mut whole_host = vec![0u8; total_blocks * wblock];
    for b in 0..total_blocks { for l in 0..KV_LAYERS {
        let src = (total_blocks - 1 - b) * KV_IDX_BLOCK + l * KV_IDX_LAYER;
        let dst = (total_blocks - 1 - b) * wblock + l * wof + wlayer;
        whole_host[dst..dst + KV_IDX_LAYER].copy_from_slice(&idx_host[src..src + KV_IDX_LAYER]);
    } }
    let whole = up(whole_host.as_ptr(), whole_host.len());
    let whole_end = whole + whole_host.len() as Ptr;
    let mut idx_case = |name: &str, pos: usize, t: usize, stride: usize| -> Result<(), String> {
        let last = pos + t;
        let iq_tiles: Vec<u16> = (0..t * IH * ID).map(|_| f32_to_f16(rnd())).collect();
        let diq_tiles = up(iq_tiles.as_ptr() as _, iq_tiles.len() * 2);
        let iw_tiles: Vec<f32> = (0..t * IH).map(|_| 0.05 + 0.01 * rnd()).collect();
        let diw_tiles = up(iw_tiles.as_ptr() as _, iw_tiles.len() * 4);
        let grid = (groups(t, 32), groups(last, 256));
        let bytes = t * stride * 4;
        let (sn, sn2, so, sl, sl2, sw, sw2) = (hip::malloc(bytes), hip::malloc(bytes), hip::malloc(bytes), hip::malloc(bytes), hip::malloc(bytes), hip::malloc(bytes), hip::malloc(bytes));
        for p in [sn, sn2, so, sl, sl2, sw, sw2] { s.zero(p, bytes); }
        let tn_ = AttnA { x: diq_tiles, kv: norm_end, q: 0, iw: diw_tiles, nw: 0, nb: 0, y: 0, score: sn, list: 0, dots: 0, part: 0, layer: 2, pos: pos as i32, t: t as i32, chunk: 64, stride: stride as i32, eps: 1e-6 };
        let tn2_ = AttnA { score: sn2, ..tn_ };
        let ts_ = AttnAS { x: diq_tiles, kv: norm_end, q: 0, iw: diw_tiles, nw: 0, nb: 0, y: 0, score: so, list: 0, dots: 0, part: 0, layer: 2, pos: pos as i32, t: t as i32, chunk: 64, stride: stride as i32, eps: 1e-6, win_base, spill, win_mask: mask, first: first as u32, stage: 0 };
        let tl_ = AttnAL { a: AttnA { score: sl, ..tn_ }, win: win_base, spill, stage: 0, idx: win_base, win_step: KV_KV_BLOCK as i64, win_mask: mask, first: first as u32, block: KV_KV_BLOCK as u32, of_layer: KV_KV_LAYER as u32, idx_step: KV_IDX_BLOCK as u32, idx_layer: KV_IDX_LAYER as u32 };
        let tl2_ = AttnAL { a: AttnA { score: sl2, ..tn_ }, ..tl_ };
        let tw_ = AttnAL { a: AttnA { kv: whole_end, score: sw, ..tn_ }, win: whole_end - wblock as Ptr, spill: 0, stage: 0, idx: whole_end + wlayer as Ptr, win_step: -(wblock as i64), win_mask: !0, first: 0, block: wblock as u32, of_layer: wof as u32, idx_step: wblock as u32, idx_layer: wof as u32 };
        let tw2_ = AttnAL { a: AttnA { score: sw2, ..tw_.a }, ..tw_ };
        s.launch(k("p_idx_tiles"), grid, 256, &tn_);
        s.launch(k("p_idx_tiles"), grid, 256, &tn2_);
        s.launch(k("p_idx_tiles_s"), (groups(last, 16), 1), 32, &ts_);
        s.launch(k("p_idx_tiles_l"), grid, 256, &tl_);
        s.launch(k("p_idx_tiles_l"), grid, 256, &tl2_);
        s.launch(k("p_idx_tiles_l"), grid, 256, &tw_);
        s.launch(k("p_idx_tiles_l"), grid, 256, &tw2_);
        s.sync();
        check(&format!("{name}_tiles_vs_old"), sn, so, bytes)?;
        check(&format!("{name}_tiles_repeat"), sn, sn2, bytes)?;
        check(&format!("{name}_tiles_l_stream_vs_old"), sl, so, bytes)?;
        check(&format!("{name}_tiles_l_stream_repeat"), sl, sl2, bytes)?;
        check(&format!("{name}_tiles_l_whole_vs_old"), sw, so, bytes)?;
        check(&format!("{name}_tiles_l_whole_repeat"), sw, sw2, bytes)?;
        println!("indexer exact bytes: {name}, T={t}, pos={pos}, last={last}, stride={stride}, grid=({},{}), p_idx_tiles new=old repeat=same, p_idx_tiles_l stream new=old repeat=same whole new=old repeat=same", grid.0, grid.1);
        for p in [diq_tiles, diw_tiles, sn, sn2, so, sl, sl2, sw, sw2] { hip::free(p); }
        Ok(())
    };
    for tt in [1usize, 4, 9, 33, 64, 128, 256] { idx_case(&format!("T{tt}"), n - tt, tt, n)?; }
    // Shifted production prefill batches: o > 0, batches of ABATCH=128 and a tail, stride = end > last for early batches,
    // and last % 256 != 0 at every batch.
    let (pos0, total_t) = (6000usize, 300usize);
    let stride = pos0 + total_t;
    let mut o = 0;
    while o < total_t {
        let c = ABATCH.min(total_t - o);
        idx_case(&format!("batch_o{o}"), pos0 + o, c, stride)?;
        o += c;
    }
    hip::free(whole);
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
        s.launch(k(&format!("d_idx_score_t{batch}")), (groups(n, 32), 1), 32, &bn);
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
    // the same in the groups used while writing
    let gd = (groups(TOPN, DOTS), at as u32);
    s.zero(dots_s, at * AH * TOPN * 4);
    s.launch(k("a_dot"), gd, 32, &AttnA { chunk: DOTS as i32, dots: dots_s, ..a_n });
    s.sync();
    check("a_dot, small groups", dots_n, dots_s, at * AH * TOPN * 4)?;
    s.zero(dots_s, at * AH * TOPN * 4);
    s.launch(k("a_dot_s"), gd, 32, &AttnAS { chunk: DOTS as i32, ..a_s });
    s.sync();
    check("a_dot_s, small groups", dots_n, dots_s, at * AH * TOPN * 4)?;
    let a_nw = AttnA { dots: dw_a, ..a_n };
    let a_sw = AttnAS { dots: dw_a, ..a_s };
    s.zero(part_n, at * chunks * AH * AD * 4);
    s.zero(part_s, at * chunks * AH * AD * 4);
    s.launch(k("a_val"), (g.0 * 4, g.1), 32, &a_nw);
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
    join: Ptr, res: Ptr, na: Ptr, nb: Ptr, dh: Ptr, dkv: Ptr, guessed: Ptr, // draft head
    score: Ptr, score_len: usize, dots: Ptr, apart: Ptr, abatch: usize,
}

impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram, _m: &Model) -> Scratch {
        Scratch { st: 0, xa: 0, xr: 0, um: 0, us: 0, uu: 0, logits: 0, lat: 0, inter: 0, part: 0, proj: 0, conv: 0, o: 0, iq: 0, aq: 0, aiw: 0, list: 0, groups: 0, tasks: 0, score: 0, score_len: 0, dots: 0, apart: 0, abatch: 0,
            route: v.get(2048), hid: v.get(VT * (KX * I + 12288) * 4), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(VT * 2048), vocab: v.get(VT * VOCAB * 4), token: v.get(256),
            join: v.get(VT * 2 * H * 4), res: v.get(VT * H * 4), na: v.get(VT * H * 4), nb: v.get(VT * H * 4), dh: v.get(H * 4), dkv: v.get(KV_POS * 1280), guessed: v.get((FEW + EXTRA) * 4),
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

/// NemoChonk has no table that could stay on the SSD (see qwen4/graph.rs). What it has here are the rare words that its chats have shown, for the
/// draft head: `ids`, of which the first `n` count. When all are taken, the one learned first makes room. Draft steps that are still queued may read
/// `ids` at any time, so every entry is the number of a row of the output head from the start on, and is exchanged in one piece.
struct Near { ids: *mut u32, slot: Vec<u16>, n: usize, next: usize, filled: bool }
impl Near {
    const NONE: u16 = u16::MAX;
    fn new(_: &Model, _: usize) -> Near { Near::over(hip::host_alloc(EXTRA * 4, true) as *mut u32) }
    /// `ids`: room for EXTRA numbers, page-locked unless no GPU is to read them.
    fn over(ids: *mut u32) -> Near {
        for i in 0..EXTRA { unsafe { ids.add(i).write_volatile(FEW as u32); } }
        Near { ids, slot: vec![Self::NONE; VOCAB - FEW], n: 0, next: 0, filled: false }
    }
    /// Only while nothing is queued. The scores of the words that go must not stay: `filled`.
    fn forget(&mut self) { self.slot.fill(Self::NONE); (self.n, self.next, self.filled) = (0, 0, false); }
    fn learn(&mut self, t: u32) {
        let t = t as usize;
        if !(FEW..VOCAB).contains(&t) || self.slot[t - FEW] != Self::NONE { return; } // common, no word at all, or known
        let at = if self.n < EXTRA { self.n += 1; self.n - 1 } else {
            let at = self.next;
            self.next = (at + 1) % EXTRA;
            let old = unsafe { self.ids.add(at).read_volatile() } as usize;
            self.slot[old - FEW] = Self::NONE;
            at
        };
        self.slot[t - FEW] = at as u16;
        unsafe { (*(self.ids.add(at) as *const AtomicU32)).store(t as u32, Release); }
    }
    /// The rare words of the chat and of the texts to copy from, as far as they are new since the last time.
    fn hear(&mut self, l: &mut Lookup) {
        for &t in l.ready.text[l.heard[1]..].iter().chain(&l.said.text[l.heard[0]..]) { self.learn(t); }
        l.heard = [l.said.text.len(), l.ready.text.len()];
    }
}
/// What each chat has of its own besides its state: the draft head's keys and values.
#[derive(Default)]
struct Own { dkv: Ptr }
impl Own { fn new(v: &mut Vram) -> Own { Own { dkv: v.get(KV_POS * 1280) } } }
impl Engine {
    fn swap_own(&mut self, o: &mut Own) { std::mem::swap(&mut self.small.dkv, &mut o.dkv); self.sc.dkv = self.small.dkv; }
    fn past(&self, _: &Own) -> Ptr { 0 }
    fn share_test(&self) -> Result<String, String> { Err("this model has no kernels that read experts from RAM".into()) }
    fn step_by_step(&self) -> bool { false }
    fn soon(&mut self, _: &[u32]) {}
    fn now(&mut self, _: &[u32]) {}
    fn now_too(&mut self, _: &[u32]) {}
    fn near_over(&mut self) {}
    fn near_next(&mut self, _: &[u32], _: Option<usize>) {}
    fn complete(&self) -> bool { true }
    /// The newest state inside the chunk of `t` tokens that was just read, and how many tokens before the end it belongs.
    /// The recurrence leaves one after every SUB tokens, for all layers, until the ring comes round again.
    fn inputs_sent(&self) -> bool { false }
    fn inside(&self, t: usize) -> Option<(usize, Ptr)> {
        let subs = t.div_ceil(SUB);
        let j = (1..subs).rev().find(|j| t - j * SUB >= 64)?;
        Some((t - j * SUB, self.state[(self.ring + RING - (subs - j)) % RING]))
    }
    fn tokens_after(&self, t: usize) -> usize { t }
}
/// The blocks from a.kv, their end, downwards: `block` bytes each, of which `layer` are the keys and values of a layer.
fn less_whole(a: AttnA, block: usize, layer: usize) -> AttnAL {
    let of_layer = (block / KV_LAYERS) as u32;
    AttnAL { a, win: a.kv - block as Ptr, spill: 0, stage: 0, idx: a.kv + layer as Ptr, win_step: -(block as i64), win_mask: !0, first: 0, block: block as u32, of_layer, idx_step: block as u32, idx_layer: of_layer }
}
impl Engine {
    fn spill_args(&self, a: AttnA) -> AttnAS { AttnAS { x: a.x, kv: a.kv, q: a.q, iw: a.iw, nw: a.nw, nb: a.nb, y: a.y, score: a.score, list: a.list, dots: a.dots, part: a.part, layer: a.layer, pos: a.pos, t: a.t, chunk: a.chunk, stride: a.stride, eps: a.eps, win_base: self.win_base, spill: self.spill_dev, win_mask: self.win_mask, first: self.first as u32, stage: self.stage } }
    /// The same for keys and values with fewer bits: one kind of kernels, whether old blocks are in RAM or not.
    fn less_args(&self, a: AttnA) -> AttnAL {
        let (kvb, layer) = (self.kvb, kv_kv_layer(self.opt.kv));
        if self.win > 0 {
            AttnAL { a, win: self.win_base, spill: self.spill_dev, stage: self.stage, idx: self.win_base, win_step: self.kvkvb as i64, win_mask: self.win_mask, first: self.first as u32, block: self.kvkvb as u32, of_layer: layer as u32, idx_step: KV_IDX_BLOCK as u32, idx_layer: KV_IDX_LAYER as u32 }
        } else {
            less_whole(a, kvb, layer)
        }
    }
    fn run_experts(&self, layer: usize, b: &Batch, (_, th, first, second): (usize, u32, Kernel, Kernel)) {
        let x = self.expert_args(layer, b);
        self.main.launch(first, (XG.0, (b.g1 - b.g0) as u32), th, &x);
        self.main.launch(second, (XG.1, (b.g1 - b.g0) as u32), th, &x);
    }
    fn expert_args(&self, layer: usize, b: &Batch) -> ExpertA { let sc = &self.sc; ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part, kind: self.m.kind(layer) as i32 } }
    /// Where the experts are, and what those of a layer are: the kernels for any formats find that in the lower bits.
    fn arena_of(&self, layer: usize) -> Ptr { debug_assert!(self.arena % 4096 == 0); self.arena + self.m.kind(layer) as Ptr }
    /// How the experts of a prompt chunk of `t` tokens run: tokens per group, threads per group, the two kernels.
    fn expert_shape(&self, t: usize) -> (usize, u32, Kernel, Kernel) {
        if t >= WIDE_FROM || self.m.iq { (XT_WIDE.0, XT_WIDE.1, self.k.p_expert1_wide, self.k.p_expert2_wide) } else { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let (k, per, th) = match m.k { 768 => (self.kt.d_gemv_768, 16, 96), 1536 => (self.kt.d_gemv_1536, 2 * few_rows(self.m.iq), 96), 3072 => (self.kt.d_gemv_3072, few_rows(self.m.iq), 96), 4096 => (self.kt.d_gemv_4096, 4, 128), 6144 => (self.kt.d_gemv_6144, 4, 192), 12288 => (self.kt.d_gemv_12288, 4, 384), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, per), 1), th, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 });
    }
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, act: bool) {
        let (g, rows) = hip::tiles(if self.m.iq { t.div_ceil(2) } else { t }, m.n); // the kernels for i-quants take 256 tokens per group
        self.main.launch(if act { self.k.p_gemm_act } else { self.k.p_gemm }, g, if self.m.iq { 256 } else { 128 }, &Gemm { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, rows: rows as i32 });
    }
    /// Update the streams (if u1), then up to two normalized reads.
    fn wide(&self, k: Kernel, t: usize, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) {
        self.main.launch(k, (t as u32, 1), 256, &self.wide_args(up, o1, o2));
    }
    fn wide_args(&self, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) -> Wide {
        let w = up.map_or(WriteOp::default(), |u| *u.2);
        let (a, b) = (o1.map_or(ReadOp::default(), |x| *x.1), o2.map_or(ReadOp::default(), |x| *x.1));
        Wide {
            st: self.sc.st, u1: up.map_or(0, |u| u.0), u2: up.map_or(0, |u| u.1), n1: a.norm, o1: o1.map_or(0, |x| x.0), n2: b.norm, o2: o2.map_or(0, |x| x.0),
            wr: w.wr, rt: w.rt, r1: a.r, r2: b.r, eps: self.m.eps, to: Tell::default(),
        }
    }
    /// `d_wide` in a pass, which tells `d_fore` by it what it has come to.
    fn wide_told(&self, t: usize, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>, to: Tell) {
        self.main.launch(self.k.d_wide, (t as u32, 1), 256, &Wide { to, ..self.wide_args(up, o1, o2) });
    }
    /// The end of a prompt's block after `p_wide_peek`: the update from the mixer, which that one did not store, and then `up`.
    fn wide_both(&self, t: usize, was: &WriteOp, up: (Ptr, Ptr, &WriteOp), o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) {
        self.main.launch(self.k.p_wide_both, (t as u32, 1), 256, &WideBoth { a: self.wide_args(Some(up), o1, o2), u: self.sc.um, wr: was.wr, rt: was.rt });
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
        let (k, th) = if t < 16 { (self.k.t_row, 256) } else { (self.k.t_row_more, 1024) };
        self.main.launch(k, (t as u32, 1), th, &Top { v, hist: 0, meta: 0, cnt: 0, out, stride: stride as i32, n0: n0 as i32, inc: 1, level: 0 });
    }
    /// Where a pass leaves what the draft head wants to see of the model.
    fn for_draft(&self) -> Ptr { self.sc.xa }
    /// Whether one pass can serve several chats, see `Rows` in engine.rs.
    fn shares(&self) -> usize { if self.opt.kv == Kv::F16 { self.widest() } else { 0 } } // the kernels for several chats read f16
    /// The 40 blocks for `n` tokens; their final hidden states land in sc.xa. With `rows` they belong to several chats, and `pos` means nothing.
    fn graph(&self, ids: Ptr, pos: usize, n: usize, rows: Option<&Rows>) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, eps, i, tn) = (self.step, m.eps, n - 1, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: m.embed_dev, ids, st: sc.st });
        let (r1, r2) = self.next_reads(&m, 0);
        let fore = Told(fore::get(|| (!m.any && reads_ahead()).then(|| (m.in_order(), m.in_order_of_guess()))).map(|f| f.start(k.d_fore, step as u32, sc.route, self.arena, sc.hid + (VT * I * 4) as Ptr, n)));
        self.wide_told(n, None, r1, r2, fore.to(0, 0));
        let mut gi = 0;
        // the routed experts' first layers run in the mixer's launches, see `beside` in nemochonk.cpp
        let mut beside = FfnA { sw: 0, ss: 0, sx: 0, sy: 0, arena: self.arena, route: sc.route, ex: sc.lat, ey: sc.hid + (VT * I * 4) as Ptr, to: Tell::default() };
        let chats = rows.map(|r| ChatsA { first: std::array::from_fn(|i| r.first.get(i).copied().unwrap_or(n) as i32), chats: r.chats() as i32, from: std::array::from_fn(|i| r.from.get(i).copied().unwrap_or(0)), to: r.to });
        for (b, blk) in m.blocks.iter().enumerate() {
            self.hand_over(b);
            let moe = matches!(blk.ffn, Ffn::Moe(_));
            if let Ffn::Moe(q) = &blk.ffn {
                (beside.arena, beside.to) = (self.arena_of(q.mi), fore.to(b, 2));
                let r = Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat };
                let o = RouteA {
                    logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (q.mi * EXPERTS * 4) as Ptr, route: sc.route,
                    mail: p(self.mails) + (q.mi * VT * 4096) as Ptr, seq: seq_of(step, q.mi), batch: tn,
                };
                let w = match &blk.mixer { Mixer::Gdp(g) => &g.proj, Mixer::Attn(a) => &a.proj };
                s.launch(kt.d_choose[i], (CHOOSERS + groups(w.n, few_rows(m.iq)), 1), 96, &Choose { r, o, g: Gemv { w: w.w, s: w.s, x: sc.xa, y: sc.proj, rows: w.n as i32 }, done: sc.token + 200, to: fore.to(b, 1) });
            }
            match &blk.mixer {
                Mixer::Gdp(g) => {
                    if !moe { self.gemv(&g.proj, sc.xa, sc.proj, n); }
                    let x = GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: (gi * CONV) as Ptr, s: (32 * CONV + gi * SSM) as Ptr, ring: self.ring as i32, t: n as i32, eps };
                    if let Some(c) = chats {
                        let per = 24 * c.chats as u32;
                        if moe { s.launch(kt.c_gdp_beside[i], (per + tn * 80, 1), 256, &GdpBesideChats { g: x, f: beside, c }); } else { s.launch(k.c_gdp, (per, 1), 256, &GdpChats { g: x, c }); }
                    } else if moe { s.launch(kt.d_gdp_beside[i], (24 + tn * 80, 1), 256, &GdpBeside { g: x, f: beside }); } else { s.launch(k.d_gdp, (24, 1), 256, &x); }
                    self.gemv(&g.out, sc.o, sc.um, n);
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    if !moe { self.gemv(&a.proj, sc.xa, sc.proj, n); }
                    let end = rows.map_or(pos + n, |r| r.end());
                    let mut t = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 32, stride: end as i32, eps: 1e-6 };
                    if let Some(r) = rows {
                        self.attend(r, a, t, moe.then_some(beside));
                        self.gemv(&a.out, sc.o, sc.um, n);
                        let (r1, r2) = self.next_reads(&m, b + 1);
                        self.rest(&m, b, n, r1, r2, fore);
                        continue;
                    }
                    let less = k.less(self.opt.kv);
                    if let Some(l) = less {
                        s.launch(l.d_prep, (tn, 1), 256, &self.less_args(t));
                        if moe { s.launch(kt.d_beside[i], (tn * 80, 1), 256, &beside); }
                    } else if moe {
                        if let Some(sk) = self.sk { s.launch(sk.d_prep_beside_s[i], (tn + tn * 80, 1), 256, &PrepBesideS { a: self.spill_args(t), f: beside }); }
                        else { s.launch(kt.d_prep_beside[i], (tn + tn * 80, 1), 256, &PrepBeside { a: t, f: beside }); }
                    } else if let Some(sk) = self.sk { s.launch(sk.d_prep_s, (tn, 1), 256, &self.spill_args(t)); }
                    else { s.launch(k.d_attn_prep, (tn, 1), 256, &t); }
                    if end > TOPN {
                        s.launch(k.d_idx_norm, (tn, 1), 256, &AttnA { x: sc.xa, nw: a.qw, nb: a.qb_b, y: sc.us, ..t });
                        self.gemv(&a.qb, sc.us, self.sc.iq, n);
                        let it = AttnA { x: sc.iq, ..t };
                        if less.is_some() { s.launch(kt.d_idx_score_l[i], (groups(end, 128), 1), 32, &self.less_args(it)); }
                        else if let Some(sk) = self.sk { s.launch(sk.d_idx_score_s[i], (groups(end, 128), 1), 32, &self.spill_args(it)); }
                        else { let keys = search_keys(end, n); s.launch(kt.d_idx_score[i], (groups(end, keys), 1), 32, &AttnA { chunk: keys as i32, ..it }); }
                        self.best(sc.score, sc.list, end, pos + 1, n);
                        t.list = sc.list;
                    }
                    let g = groups(end.min(TOPN), 32);
                    // a_dot's results do not depend on its chunk; a_val's do, its chunks are sums of their own
                    let (gd, dot) = (groups(end.min(TOPN), DOTS), AttnA { chunk: DOTS as i32, ..t });
                    let (soft, soft_threads) = soft_launch(&k, end);
                    if let Some(l) = less {
                        s.launch(l.dot, (gd, tn), 32, &self.less_args(dot));
                        s.launch(soft, (16, tn), soft_threads, &t);
                        s.launch(l.val, (g, tn), 32, &self.less_args(t));
                        s.launch(k.d_attn_sum_back, (16, tn), 256, &t);
                    } else if let Some(sk) = self.sk {
                        let ts = self.spill_args(t);
                        s.launch(sk.a_dot_s, (gd, tn), 32, &self.spill_args(dot));
                        s.launch(soft, (16, tn), soft_threads, &t);
                        s.launch(sk.a_val_s, (g, tn), 32, &ts);
                        s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    } else {
                        s.launch(k.a_dot, (gd, tn), 32, &dot);
                        s.launch(soft, (16, tn), soft_threads, &t);
                        s.launch(k.a_val, (g * 4, tn), 32, &t);
                        s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    }
                    self.gemv(&a.out, sc.o, sc.um, n);
                }
            }
            let (r1, r2) = self.next_reads(&m, b + 1);
            self.rest(&m, b, n, r1, r2, fore);
        }
    }
    /// The second matrices of the experts of layer `mi` for `t` tokens, and of the shared expert.
    fn second(&self, mi: usize, t: usize, f: &FfnA) {
        let layout = super::iq::layout(self.m.kind(mi));
        let k = match layout { Layout::Columns => self.kt.d_ffn2, Layout::Rows => self.kt.d_ffn2_whole.unwrap(), Layout::Col4 => self.kt.d_ffn2_col4.unwrap() };
        let (n, threads) = second_size(layout, t, self.m.iq);
        self.main.launch(k[t - 1], (n, 1), threads, f);
    }
    /// Block `b` from the mixer's output on: the experts, and what the next block reads.
    fn rest(&self, m: &Model, b: usize, n: usize, r1: Option<(Ptr, &ReadOp)>, r2: Option<(Ptr, &ReadOp)>, fore: Told) {
        let (k, kt, s, sc, blk) = (self.k, self.kt, self.main, &self.sc, &m.blocks[b]);
        let (step, eps, i, tn, moe) = (self.step, m.eps, n - 1, n as u32, matches!(blk.ffn, Ffn::Moe(_)));
        let (xf, mid, end) = (sc.xr, fore.to(b, 3), fore.to(b + 1, 0));
        match &blk.ffn {
            Ffn::None => self.wide_told(n, Some((sc.um, 0, &blk.awrite)), r1, r2, end),
            Ffn::Dense(up, down) => {
                self.wide_told(n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None, mid);
                s.launch(kt.d_gemv_3072_act[i], (groups(up.n, 4), 1), 96, &Gemv { w: up.w, s: up.s, x: xf, y: sc.hid, rows: up.n as i32 });
                self.gemv(down, sc.hid, sc.us, n);
                self.wide_told(n, Some((sc.us, 0, &blk.fwrite)), r1, r2, end);
            }
            Ffn::Moe(q) => {
                self.wide_told(n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None, mid);
                let eh = sc.hid + (VT * I * 4) as Ptr;
                let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: xf, sy: sc.hid, arena: self.arena_of(q.mi), route: sc.route, ex: sc.lat, ey: eh, to: Tell::default() };
                s.launch(kt.d_ffn1[i], (groups(I, few_rows(m.iq)) + if moe { 0 } else { groups(n * 640, 3) }, 1), 96, &f);
                self.second(q.mi, n, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
                let seq = seq_of(step, q.mi);
                let merge = Merge { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (q.mi * 64) as Ptr, cpu: p(self.replies) + (q.mi * VT * L * 4) as Ptr, norm: q.norm, out: sc.conv, seq, eps };
                match m.blocks.get(b + 1) {
                    // the word at 192 of `token` is nobody else's. In files with any formats `w` and `s` are no plain addresses. With i-quants, whose
                    // projections are half as large, it was tried and gained nothing
                    Some(Block { mixer: Mixer::Gdp(g), .. }) if !m.any && reads_ahead() => s.launch(k.d_merge_ahead, (tn + FETCHERS, 1), 256, &MergeAhead { m: merge, w: g.proj.w, s: g.proj.s, stop: sc.token + 192, rows: g.proj.n as i32, batch: tn, groups: FETCHERS, pad: 0 }),
                    _ => s.launch(k.d_merge, (tn, 1), 256, &merge),
                }
                self.gemv(&q.up, sc.conv, sc.uu, n);
                self.wide_told(n, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2, end);
            }
        }
    }
    /// An attention for the rows of several chats, up to its result in sc.o. The search has a launch per chat: its rows share the keys they read.
    fn attend(&self, r: &Rows, a: &Attn, t: AttnA, beside: Option<FfnA>) {
        let (k, kt, s, sc, tn) = (self.k, self.kt, self.main, &self.sc, r.n as u32);
        let mut c = AttnChats { a: t, kv: r.kv, pos: std::array::from_fn(|i| r.pos[i] as i32) };
        if let Some(f) = beside { s.launch(kt.c_prep_beside[r.n - 1], (tn + tn * 80, 1), 256, &PrepBesideChats { a: c, f }); } else { s.launch(k.c_attn_prep, (tn, 1), 256, &c); }
        let end = r.end();
        if end > TOPN {
            s.launch(k.d_idx_norm, (tn, 1), 256, &AttnA { x: sc.xa, nw: a.qw, nb: a.qb_b, y: sc.us, ..t });
            self.gemv(&a.qb, sc.us, sc.iq, r.n);
            for i in 0..r.chats() {
                let (o, n) = (r.first[i], r.first[i + 1] - r.first[i]);
                let last = r.pos[o] + n;
                if last <= TOPN { continue; }
                let score = sc.score + (o * end * 4) as Ptr;
                let keys = search_keys(last, n);
                s.launch(kt.d_idx_score[n - 1], (groups(last, keys), 1), 32, &AttnA { chunk: keys as i32, x: sc.iq + (o * 512 * 4) as Ptr, kv: r.kv[o], iw: sc.aiw + (o * 16) as Ptr, score, pos: r.pos[o] as i32, t: n as i32, ..t });
                self.best(score, sc.list + (o * TOPN * 4) as Ptr, end, r.pos[o] + 1, n);
            }
            c.a.list = sc.list;
        }
        let g = groups(end.min(TOPN), 32);
        let (soft, soft_threads) = chats_soft_launch(&k, end);
        s.launch(k.c_dot, (g, tn), 32, &c);
        s.launch(soft, (16, tn), soft_threads, &c);
        s.launch(k.c_val, (g * 4, tn), 32, &c);
        s.launch(k.c_attn_sum, (16, tn), 256, &c);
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
    /// Before a draft step: the rare words that came since the last one. Only where `d_finalists` reads the output head; elsewhere the
    /// list stays empty.
    fn hear(&mut self) {
        if !self.m.draft.as_ref().is_some_and(|d| d.signs.is_some()) { return; }
        self.near.hear(&mut self.look);
        // -1.7e38 where no word is yet: never the best, and nothing in the sum
        if !self.near.filled { self.near.filled = true; self.main.fill(self.sc.guessed, 0xFE, (4096 + EXTRA) * 4); }
    }
    /// For `reset`. The words outlast a chat, because the next one often has the same. But measurements write the same answers several times
    /// (`tune` once per value of a setting), and the later ones would know their rare words from the first.
    fn forget(&mut self) { self.near.forget(); self.look.heard = [0; 2]; }
    /// One guess: takes in `n` pairs, then puts the most likely token after the last one at `out` and into `host`.
    /// The hidden state that led to it goes to sc.dh. Nothing here touches the model's own state.
    #[allow(clippy::too_many_arguments)]
    fn draft_step(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize, out: Ptr, host: Ptr, mail: Ptr, luck: Option<(&Sampling, f32)>) {
        if let Some(f) = fore::now() { f.guess(self.k.d_fore); }
        self.draft_in(d, ids, hs, n, at);
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, self.m.eps);
        let row = |p: Ptr, w: usize| p + ((n - 1) * w * 4) as Ptr;
        let keys = (at + n).min(SEEN);
        let a = AttnA { q: row(sc.aq, 4096), pos: keys as i32 - 1, t: 1, ..self.draft_attn(d, 0, 1) };
        let g = groups(keys, 32);
        let (soft, soft_threads) = soft_launch(&k, keys);
        s.launch(k.a_dot, (groups(keys, DOTS), 1), 32, &AttnA { chunk: DOTS as i32, ..a });
        s.launch(soft, (16, 1), soft_threads, &a);
        s.launch(k.a_val, (g * 4, 1), 32, &a);
        s.launch(k.d_attn_sum, (16, 1), 256, &a);
        self.gemv(&d.attn.out, sc.o, sc.um, 1);
        let q = &d.moe;
        s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: row(sc.nb, H), logits: sc.logits, lat: sc.lat });
        s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (MOE * EXPERTS * 4) as Ptr, route: sc.route, mail, seq: 0, batch: 1 });
        let nm = Norm { x: row(sc.res, H), u1: sc.um, u2: 0, n1: d.ffn_norm, o1: sc.na, n2: 0, o2: 0, xs: H as i32, os: H as i32, eps };
        s.launch(k.m_norm, (1, 1), 256, &nm);
        let eh = sc.hid + (VT * I * 4) as Ptr;
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.na, sy: sc.hid, arena: self.arena_of(MOE), route: sc.route, ex: sc.lat, ey: eh, to: Tell::default() };
        s.launch(self.kt.d_ffn1[0], (groups(I, few_rows(self.m.iq)) + groups(640, 3), 1), 96, &f);
        self.second(MOE, 1, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
        s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps });
        self.gemv(&q.up, sc.conv, sc.uu, 1);
        s.launch(k.m_norm, (1, 1), 256, &Norm { u1: sc.us, u2: sc.uu, n1: d.norm, o1: sc.dh, ..nm });
        let (own, ids, head) = (self.near.n, p(self.near.ids), self.m.head);
        if let Some(signs) = d.signs {
            let (look, best, n) = (sc.guessed + (8192 * 4) as Ptr, sc.guessed + (10240 * 4) as Ptr, (FEW / 256) as u32);
            s.launch(k.d_planes, (1, 1), 96, &Planes { s: signs, x: sc.dh, look });
            s.launch(k.d_signs, (n, 1), 128, &SiftSigns { s: signs, look, best });
            s.launch(k.d_finalists, (n + own as u32, 1), 32, &Finalists { best, ids, x: sc.dh, y: sc.guessed, head: head.w, scales: head.s, n: n as i32, all: VOCAB as i32 });
            let (inv_temp, top_p, top_k, u) = luck.map_or((0.0, 1.0, 0, 0.0), |(sp, u)| (1.0 / sp.temp, sp.top_p, sp.top_k, u));
            s.launch(k.d_draw_final, (1, 1), 256, &DrawFinal { v: sc.guessed, best, ids, token: out, host, n: n as i32, own: own as i32, inv_temp, top_p, u, top_k });
            return;
        }
        let rows = match d.few {
            Some((w, by)) => { s.launch(k.d_few, (groups(FEW, 4), 1), 32, &Gemv { w, s: by, x: sc.dh, y: sc.guessed, rows: FEW as i32 }); FEW }
            None => { self.gemv(&Mat { n: SHORT, ..head }, sc.dh, sc.guessed, 1); SHORT }
        };
        s.launch(k.s_max, ((rows / 4096) as u32, 1), 256, &SampleA { logits: sc.guessed, red: sc.red, list: 0, token: 0, out: 0, seq: 0, mode: 1, top_k: 0, inv_temp: 1.0, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] });
        let ga = Guess { logits: sc.guessed, red: sc.red, token: out, host, n: (rows / 4096) as i32 };
        s.launch(k.m_sum, ((rows / 4096) as u32, 1), 256, &ga);
        s.launch(k.m_pick, (1, 1), 1, &ga);
    }
    /// Guesses up to `most` tokens after `input`, going on while the chance that all of them are right is good enough.
    /// Returns where the pass finds [input, guesses], and the guesses with the draft head's own confidence.
    fn draft(&mut self, input: u32, most: usize, (sp, us): (&Sampling, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        self.hear();
        let m = self.m.clone();
        let d = m.draft.as_ref().unwrap();
        let c = self.new_pairs(input);
        let gid = self.sc.token + 64;
        self.main.launch(self.k.d_token, (1, 1), 1, &TokenA { token: gid, v: input });
        let (mut out, mut all) = (vec![], 1.0);
        // Where the model draws from all words, a guess that is drawn with the same random number meets it more often than the likeliest word.
        let drawn = sp.temp > 0.0 && sp.top_p >= 1.0 && sp.top_k <= 0;
        for i in 0..most {
            let (ids, hs, c, at) = if i == 0 { (self.pair_ids(), self.last_h, c, self.pairs) } else { (gid + (i * 4) as Ptr, self.sc.dh, 1, self.pairs + c + i - 1) };
            let host = unsafe { &*(self.guess_at(i) as *const [AtomicU32; 2]) };
            host[0].store(u32::MAX, Release);
            self.draft_step(d, ids, hs, c, at, gid + (i * 4 + 4) as Ptr, p(self.guess_at(i)), p(self.mails) + ((MOE * VT + i) * 4096) as Ptr, drawn.then_some((sp, us[i])));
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
        self.draft_in(m.draft.as_ref().unwrap(), self.pair_ids(), self.last_h, c, self.pairs);
        self.pairs += c;
    }
    /// Times every decode kernel: many launches back to back, so launch and barrier overhead is included once each.
    fn profile_decode(&mut self) {
        if self.opt.kv != Kv::F16 { println!("(the times of single kernels are for --kv f16)"); return; }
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
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.xr, sy: sc.hid, arena: self.arena_of(q.mi), route: sc.route, ex: sc.lat, ey: sc.hid + 16384, to: Tell::default() };
        let half = m.size(q.mi * EXPERTS) / 2 * KX;
        let at = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: 4095, t: 1, chunk: 32, stride: 4096, eps: 1e-6 };
        t("wide", 69, 0, &|| self.wide(k.d_wide, 1, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("router (gate + down)", 28, q.down.bytes() + 512 * H * 4, &|| s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat }));
        t("route + mail", 28, 0, &|| s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table, route: sc.route + 1024, mail: p(self.mails) + (MOE * VT * 4096 - 4096) as Ptr, seq: 0, batch: 1 }));
        t("GDP projection", 32, g.proj.bytes(), &|| self.gemv(&g.proj, sc.xa, sc.proj, 1));
        t("GDP recurrence", 32, 0, &|| s.launch(k.d_gdp, (24, 1), 256, &GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: 0, s: (32 * CONV) as Ptr, ring: 0, t: 1, eps }));
        t("GDP output", 32, g.out.bytes(), &|| self.gemv(&g.out, sc.o, sc.um, 1));
        t("experts + shared, layer 1", 28, q.s1.bytes() + half, &|| s.launch(self.kt.d_ffn1[0], (groups(I, few_rows(m.iq)) + 214, 1), 96, &f));
        t("experts + shared, layer 2", 28, q.s2.bytes() + half, &|| self.second(q.mi, 1, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: sc.hid + 16384, ey: sc.part, ..f }));
        t("merge", 28, 0, &|| s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps }));
        t("latent up", 28, q.up.bytes(), &|| self.gemv(&q.up, sc.conv, sc.uu, 1));
        t("attention projection", 8, a.proj.bytes(), &|| self.gemv(&a.proj, sc.xa, sc.proj, 1));
        t("attention output", 8, a.out.bytes(), &|| self.gemv(&a.out, sc.o, sc.um, 1));
        t("indexer score + top 2048", 8, 0, &|| { s.launch(self.kt.d_idx_score[0], (32, 1), 32, &AttnA { x: sc.iq, ..at }); self.top(sc.score, sc.list, 4096, 4096, 1, 1); });
        t("dot + softmax + values", 8, 0, &|| { s.launch(k.a_dot, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.a_soft, (16, 1), 256, &at); s.launch(k.a_val, (64 * 4, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.d_attn_sum, (16, 1), 256, &at); });
        t("dense up", 4, du.bytes(), &|| s.launch(self.kt.d_gemv_3072_act[0], (groups(du.n, 4), 1), 96, &Gemv { w: du.w, s: du.s, x: sc.xr, y: sc.hid, rows: du.n as i32 }));
        t("dense down", 4, dd.bytes(), &|| self.gemv(&dd, sc.hid, sc.us, 1));
        t("output head", 1, m.head.bytes(), &|| self.gemv(&m.head, sc.xa, sc.vocab, 1));
        if let Some(d) = &m.draft { t("draft head, one guess", 0, 0, &|| self.draft_step(d, p(self.h_ids), sc.xa, 1, 2048, sc.token + 68, p(self.guess_at(0)), p(self.mails) + (MOE * VT * 4096) as Ptr, None)); }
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
                    let x = ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part, kind: self.m.kind(0) as i32 };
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
        if self.m.any { return; } // the rest reads memory as if it were Q8_0 matrices
        let cut = |base: Ptr, n: usize| -> Vec<Mat> { (0..n).map(|i| { let w = base + (i * 18432 * 3264) as Ptr; Mat { w, s: w + (18432 * 3072) as Ptr, k: 3072, n: 18432 } }).collect() };
        run("output head memory, as 14 matrices", &cut(h.w, 14));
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
        if self.opt.kv != Kv::F16 { self.main.launch(self.kt.d_idx_score_l[0], (groups(n, 128), 1), 32, &self.less_args(it)); }
        else if let Some(sk) = self.sk { self.main.launch(sk.d_idx_score_s[0], (groups(n, 128), 1), 32, &self.spill_args(it)); }
        else { self.main.launch(self.kt.d_idx_score[0], (groups(n, 32), 1), 32, &it); }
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
                self.kv_end - ((j / KV_POS + 1) * self.kvb) as Ptr + (a.layer * (self.kvb / KV_LAYERS) + kv_kv_layer(self.opt.kv) + j % KV_POS * 256) as Ptr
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
            self.report_layer(b, m.blocks.len(), t);
            let mut seq = 0;
            if let Ffn::Moe(q) = &blk.ffn {
                let sc = &self.sc;
                s.launch(k.p_gate, (4, groups(t, 128)), 256, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: t as i32 });
                self.stamp("gate");
                self.gemm(&q.down, sc.xr, sc.lat, t, false);
                self.stamp("squeeze for the experts");
                s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) });
                self.stamp("route");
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
                    self.wide(k.p_wide_peek, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    for o in (0..t).step_by(SUB) {
                        let n = SUB.min(t - o);
                        self.gemm(up, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.gemm(down, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.wide_both(t, &blk.awrite, (sc.us, 0, &blk.fwrite), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.p_wide_peek, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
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
                    self.wide_both(t, &blk.awrite, (sc.us, sc.uu, &blk.fwrite), r1, r2);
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
        let less = k.less(self.opt.kv);
        if let Some(l) = less { s.launch(l.p_prep, (n as u32, 1), 256, &self.less_args(base)); }
        else if let Some(sk) = self.sk { s.launch(sk.p_prep_s, (n as u32, 1), 256, &self.spill_args(base)); }
        else { s.launch(k.p_attn_prep, (n as u32, 1), 256, &base); }
        if end > TOPN {
            s.launch(k.p_idx_norm, (n as u32, 1), 256, &AttnA { x, nw: a.qw, nb: a.qb_b, y: um, ..base }); // um is free until the output
            self.gemm(&a.qb, um, sc.iq, n, false);
        }
        self.stamp("attention, projections");
        let deep = pos >= SIFT_FROM && end <= Sift::SEG * Sift::SEGS && prompt_kind() == Prompt::Tiles && self.sk.is_none() && sifting();
        let batch = if deep { sc.abatch } else { sc.abatch.min(sc.score_len / end).max(1) };
        // deep in a chat: the search for `many` tokens at once, whose lists serve several batches. sc.dots and the rest of its buffer are free until then
        let (many, split) = if deep { Sift::tokens(sc.score_len * 4, sc.abatch * (16 * TOPN + 64 * 4096) * 4, end) } else { (0, false) };
        let mut lists = 0..0;
        let tiles = prompt_kind() == Prompt::Tiles;
        let mut next = 0;
        while next < n {
            let o = next;
            if deep && o == lists.end {
                lists = o..(o + many).min(n);
                let x = AttnA { x: sc.iq + (o * 1024) as Ptr, iw: sc.aiw + (o * 16) as Ptr, pos: (pos + o) as i32, t: lists.len() as i32, list: sc.score, ..base };
                let rest = sc.score + (Sift::MOST * TOPN * 4) as Ptr; // behind the lists
                let limits = if split { rest } else { sc.dots };
                let sample = Sift::sample(&x, lists.len(), SIFT_STEP, limits);
                let rows = if split { Sift::rows(&x, limits, sc.dots, limits + (lists.len() * 4) as Ptr) } else { Sift::batch(&x, limits, rest) };
                if less.is_some() {
                    let l = self.less_args(x);
                    let of = |s: Sift| SiftL { s, idx: l.idx, idx_step: l.idx_step, idx_layer: l.idx_layer };
                    of(sample).limits(&s, k.p_sift_few_l, k.p_sift_floor);
                    of(rows).search(&s, k.p_sift_l, k.p_sift_best);
                } else {
                    sample.limits(&s, k.p_sift_few, k.p_sift_floor);
                    rows.search(&s, k.p_sift, k.p_sift_best);
                }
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
                    if less.is_some() { s.launch(k.p_idx_tiles_l, (groups(c, 32), groups(last, 256)), 256, &self.less_args(x)); }
                    else if let Some(sk) = self.sk { s.launch(sk.p_idx_tiles_s, (groups(last, 16), 1), 32, &self.spill_args(x)); }
                    else { s.launch(k.p_idx_tiles, (groups(c, 32), groups(last, 256)), 256, &x); }
                    let (rowk, rowth) = if last > T_ROW_MANY_FROM { (k.t_row_many, 512) } else { (k.t_row_more, 1024) };
                    s.launch(rowk, (c as u32, 1), rowth, &Top { v: sc.score, hist: 0, meta: 0, cnt: 0, out: sc.list, stride: end as i32, n0: (pos + o + 1) as i32, inc: 1, level: 0 });
                } else {
                    if less.is_some() { s.launch(k.p_idx_score_l, (groups(last, 128), c as u32), 32, &self.less_args(x)); }
                    else if let Some(sk) = self.sk { s.launch(sk.p_idx_score_s, (groups(last, 128), c as u32), 32, &self.spill_args(x)); }
                    else { s.launch(k.p_idx_score, (groups(last, 128), c as u32), 32, &x); }
                    self.top(sc.score, sc.list, end, pos + o + 1, 1, c);
                }
                t.list = if deep { sc.score + ((o - lists.start) * TOPN * 4) as Ptr } else { sc.list };
                self.stamp("attention, search");
            }
            let g = (groups(last.min(TOPN), 64), c as u32);
            if prompt_kind() == Prompt::Exact {
                if let Some(l) = less { s.launch(l.exact, (16, c as u32), 256, &self.less_args(t)); }
                else if let Some(sk) = self.sk { s.launch(sk.p_attn_exact_s, (16, c as u32), 256, &self.spill_args(t)); }
                else { s.launch(k.p_attn_exact, (16, c as u32), 256, &t); }
                continue;
            }
            let (soft, soft_threads) = soft_launch(&k, last);
            if let Some(l) = less {
                s.launch(if tiles { l.tiles } else { l.dot }, g, 32, &self.less_args(t));
                self.stamp("attention, keys");
                s.launch(soft, (16, c as u32), soft_threads, &t);
                s.launch(l.val, g, 32, &self.less_args(t));
                s.launch(k.p_attn_sum_back, (16, c as u32), 256, &t);
                self.stamp("attention, softmax and values");
            } else if let Some(sk) = self.sk {
                let ts = self.spill_args(t);
                s.launch(if tiles { sk.p_dot_tiles_s } else { sk.a_dot_s }, g, 32, &ts);
                self.stamp("attention, keys");
                s.launch(soft, (16, c as u32), soft_threads, &t);
                s.launch(sk.a_val_s, g, 32, &ts);
                s.launch(k.p_attn_sum, (16, c as u32), 256, &t);
                self.stamp("attention, softmax and values");
            } else {
                s.launch(if tiles { k.p_dot_tiles } else { k.a_dot }, g, 32, &t);
                self.stamp("attention, keys");
                s.launch(soft, (16, c as u32), soft_threads, &t);
                if hip::gpu().rdna2() { s.launch(k.a_val, (g.0 * 4, g.1), 32, &t); } else { s.launch(k.p_val, g, 32, &t); } // RDNA 2 gains nothing from it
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
    /// Tokens of a chunk from position `now` on, at most `t`: only Gemma must not cut a picture.
    fn uncut(&self, _: usize, t: usize) -> usize { t }
    /// For checks: makes the chat's state hold no numbers, so that the next pass has none.
    fn poison(&mut self) {
        let bad = vec![f32::NAN; STATE / 4];
        self.main.copy_h2d(self.state[self.ring], bad.as_ptr() as _, STATE);
        self.main.sync();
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
                self.main.launch(self.k.d_wide, (1, 1), 256, &Wide { st: self.sc.st + ((t - 1) * 3 * H * 4) as Ptr, u1: 0, u2: 0, n1: r.norm, o1: self.small.xa, n2: 0, o2: 0, wr: [0.0; 3], rt: [0.0; 3], r1: r.r, r2: [0.0; 3], eps: self.m.eps, to: Tell::default() });
                (self.last_h, self.last_n) = (self.small.xa, 1);
            }
            self.main.sync();
        }
    }
}

#[cfg(test)]
mod layout_tests {
    /// Scratch as `prompt_room` takes it for chunks of all sizes, with every length of chat for which it is searched like that.
    #[test] fn the_rows_of_a_search_fit_in_the_scratch() {
        for c in [100, 512, 1024, 2048, 4096, 8192, 16384, 32768] {
            let sc = unsafe { std::mem::zeroed::<Scratch>() }.sized(&mut |_| 0, c, 0);
            let (score, dots) = (sc.score_len * 4, sc.abatch * (16 * TOPN + 64 * 4096) * 4);
            for end in (SIFT_FROM + 1..=Sift::SEG * Sift::SEGS).step_by(97).chain([162_816, 162_817, 325_120, Sift::SEG * Sift::SEGS]) {
                let (t, split) = Sift::tokens(score, dots, end);
                assert!((1..=Sift::MOST).contains(&t), "{t} tokens, chunk {c}, end {end}");
                let mut x = unsafe { std::mem::zeroed::<AttnA>() };
                (x.pos, x.t, x.stride) = ((end - t) as i32, t as i32, end as i32);
                let lists = Sift::MOST * TOPN * 4;
                // positions in a made-up memory: `score` from 0 on, `dots` from FAR on
                const FAR: usize = 1 << 40;
                let (rest, far) = (lists as Ptr, FAR as Ptr);
                let few = Sift::sample(&x, t, SIFT_STEP, if split { rest } else { far });
                let r = if split { Sift::rows(&x, rest, far, rest + (t * 4) as Ptr) } else { Sift::batch(&x, far, rest) };
                let n = t * r.stride as usize;
                assert!(r.stride as usize >= end);
                let fits = |p: Ptr, n: usize| if p as usize >= FAR { p as usize - FAR + n <= dots } else { p as usize >= lists && p as usize + n <= score };
                for (what, p, n) in [("limits", r.th, t * 4), ("sample", few.few, t * few.nf as usize * 4), ("scores", r.v, n * 4), ("places", r.at, n * 2), ("counts", r.cnt, t * Sift::SEGS * 2)] {
                    assert!(fits(p, n), "{what}: {n} bytes for {t} tokens, chunk {c}, end {end}, split {split}");
                }
                // the limits outlast the sample; scores, places and counts are used together
                let mut all = [(r.th as usize, t * 4), (r.v as usize, n * 4), (r.at as usize, n * 2), (r.cnt as usize, t * Sift::SEGS * 2)];
                all.sort();
                assert!(all.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "overlap, chunk {c}, end {end}, split {split}");
            }
        }
    }
    use super::*;
    #[test] fn streamed_layout_sums_to_full_block() {
        assert_eq!(KV_KV_BLOCK + KV_IDX_BLOCK, KV_BLOCK);
        assert_eq!((KV_KV_BLOCK, KV_IDX_BLOCK), (32 << 20, 8 << 20));
        assert_eq!((KV_IDX_LAYER, KV_IDX_BLOCK), (1 << 20, 8 << 20));
        assert_eq!((KV_KV_LAYER, KV_KV_BLOCK), (4 << 20, 32 << 20));
    }
    #[test] fn rare_words_are_learned_and_make_room() {
        let mut ids = vec![0u32; EXTRA];
        let at = ids.as_mut_ptr();
        let (mut near, few) = (Near::over(at), FEW as u32);
        let id = |i: usize| unsafe { at.add(i).read_volatile() };
        let valid = || (0..EXTRA).all(|i| (FEW..VOCAB).contains(&(id(i) as usize)));
        assert!(valid()); // before the first word too
        for t in [0, few - 1, few + 7, few + 7, VOCAB as u32 - 1, VOCAB as u32, 1 << 31, u32::MAX] { near.learn(t); }
        assert_eq!((near.n, id(0), id(1)), (2, few + 7, VOCAB as u32 - 1)); // common ones, pictures and ends of texts are none
        // full: the word learned first goes, and may come back in place of the next one
        for t in 0..EXTRA as u32 - 2 { near.learn(few + 100 + t); }
        assert_eq!((near.n, near.next), (EXTRA, 0));
        near.learn(few + 50000);
        assert_eq!((near.n, id(0), id(1)), (EXTRA, few + 50000, VOCAB as u32 - 1));
        near.learn(few + 50000);
        near.learn(few + 7);
        assert_eq!((near.next, id(0), id(1), id(2)), (2, few + 50000, few + 7, few + 100));
        for t in 0..2 * EXTRA as u32 + 5 { near.learn(few + 60000 + t); }
        assert!(valid() && near.n == EXTRA);
        for i in 0..EXTRA { assert_eq!(near.slot[id(i) as usize - FEW] as usize, i); }
        assert_eq!(near.slot.iter().filter(|&&s| s != Near::NONE).count(), EXTRA);
        near.forget();
        assert!(near.n == 0 && !near.filled && near.slot.iter().all(|&s| s == Near::NONE) && valid());
        near.learn(few + 3);
        assert_eq!((near.n, id(0)), (1, few + 3));
    }
    #[test] fn rare_words_are_heard_once_in_every_chat() {
        let mut ids = vec![0u32; EXTRA];
        let (mut near, mut l, few) = (Near::over(ids.as_mut_ptr()), Lookup::default(), FEW as u32);
        l.sources(vec![vec![5, few + 1]]);
        l.start(&[1, few + 2], 3);
        near.hear(&mut l);
        assert_eq!((near.n, l.heard), (2, [3, 3])); // a text and its end
        l.push(few + 3);
        near.hear(&mut l);
        assert_eq!((near.n, l.heard), (3, [4, 3]));
        // another chat, the same up to its first word: what comes after that is looked through again, and the old words stay
        l.sources(vec![]);
        l.start(&[1, few + 4], few + 5);
        assert_eq!(l.heard, [1, 0]);
        near.hear(&mut l);
        assert_eq!((near.n, l.heard), (5, [3, 0]));
    }
}

/// `pyroclast kv-test`: attention on keys and values with fewer bits against a plain calculation in f64 on what the kernels stored, for a
/// context that lies in VRAM as a whole and for one with old blocks in RAM; and how far what they stored is from the f16 keys and values.
pub fn kv_test() -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    use crate::muse::kvq;
    const AD: usize = 256;
    const AH: usize = 16;
    const ID: usize = 128;
    const IH: usize = 4;
    const ADIM: usize = 4740;
    let module = Module::load(hip::gpu().nemochonk())?;
    let (k, kt, s) = (Kernels::new(&module), Batched::new(&module), Stream::new());
    let (blocks, total, layer, t) = (3usize, 2 * KV_POS + 700, 5usize, 5usize);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 8388608.0) - 1.0 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let read = |p: Ptr, n: usize| { let mut v = vec![0u8; n]; s.copy_d2h(v.as_mut_ptr(), p, n); s.sync(); v };
    let floats = |p: Ptr, n: usize| -> Vec<f32> { read(p, n * 4).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect() };
    // some columns are much larger than the others, as in the model
    let xs: Vec<u16> = (0..total * ADIM).map(|i| f32_to_f16(rnd() * rnd() * if i % ADIM % 61 == 0 { 9.0 } else { 1.0 })).collect();
    let last: Vec<f32> = xs[(total - t) * ADIM..].iter().map(|&x| f16_to_f32(x)).collect();
    let (dx, dlast, one) = (up(xs.as_ptr() as _, xs.len() * 2), up(last.as_ptr() as _, last.len() * 4), up(vec![1f32; ID].as_ptr() as _, ID * 4));
    let (q, iw, y) = (hip::malloc(total * AH * AD * 4), hip::malloc(total * IH * 4), hip::malloc(t * AH * AD * 4));
    let (dots, part, score) = (hip::malloc(t * AH * TOPN * 4), hip::malloc(t * 64 * AH * AD * 4), hip::malloc(t * total * 4));
    let pos = total - t;
    let iq: Vec<f32> = (0..t * IH * ID).map(|_| f16_to_f32(f32_to_f16(rnd()))).collect();
    let iq16: Vec<u16> = iq.iter().map(|&x| f32_to_f16(x)).collect();
    let (diq, diq16) = (up(iq.as_ptr() as _, iq.len() * 4), up(iq16.as_ptr() as _, iq16.len() * 2));
    // every token looks at positions of its own, from all blocks
    let lists: Vec<Vec<i32>> = (0..t).map(|r| { let n = pos + r + 1; let mut of: Vec<(u32, i32)> = (0..n as i32).map(|p| (rnd().to_bits(), p)).collect(); of.sort(); let mut l: Vec<i32> = of[..TOPN].iter().map(|x| x.1).collect(); l.sort(); l }).collect();
    let list = up(lists.concat().as_ptr() as _, t * TOPN * 4);
    for kv in [Kv::Int8, Kv::K6v4, Kv::Q4] {
        let l = k.less(kv).unwrap();
        let ((kb, vb), (kbits, vbits)) = (kv_vectors(kv)?, match kv { Kv::Int8 => (8, 8), Kv::K6v4 => (6, 4), _ => (4, 4) });
        let (block, bare, of) = (kv_block(kv)?, kv_kv_block(kv), kv_kv_layer(kv));
        let mem = hip::malloc(blocks * block);
        s.zero(mem, blocks * block);
        let base = AttnA { x: dx, kv: mem + (blocks * block) as Ptr, q, iw, nw: one, nb: one, y, score, list: 0, dots, part, layer: layer as i32, pos: 0, t: total as i32, chunk: 32, stride: total as i32, eps: 1e-6 };
        s.launch(l.p_prep, (total as u32, 1), 256, &less_whole(base, block, of));
        s.sync();
        let host = read(mem, blocks * block);
        let at = |p: usize| (blocks - 1 - p / KV_POS) * block + layer * (block / KV_LAYERS);
        let keys: Vec<[f32; AD]> = (0..total).map(|p| kvq::key(&host[at(p) + p % KV_POS * kb..], kbits)).collect();
        let vals: Vec<[f32; AD]> = (0..total).map(|p| kvq::key(&host[at(p) + KV_POS * kb + p % KV_POS * vb..], vbits)).collect();
        // how far what is stored is from what the f16 KV would hold
        let (mut off, mut all) = ([0f64; 2], [0f64; 2]);
        for p in 0..total { for (i, (first, got)) in [(4096, &keys[p]), (4352, &vals[p])].into_iter().enumerate() {
            let mut b: Vec<f64> = got.iter().map(|&x| x as f64).collect();
            kvq::turn(&mut b);
            for (e, b) in b.iter().enumerate() { let a = f16_to_f32(xs[p * ADIM + first + e]) as f64; off[i] += (a - b / 16.0).powi(2); all[i] += a * a; }
        } }
        let far = |i: usize| (off[i] / all[i]).sqrt();
        let most = |bits: usize| match bits { 8 => 0.01, 6 => 0.03, _ => 0.13 };
        if far(0) > most(kbits) || far(1) > most(vbits) { return Err(format!("kv-test (NemoChonk), {}: keys are off by {:.4}, values by {:.4}", kv.name(), far(0), far(1))); }
        // the same context with block 0 in RAM (here: elsewhere), as --kv-spill has it: indexer keys below, a ring of two blocks above
        let ring = hip::malloc(blocks * KV_IDX_BLOCK + 2 * bare);
        let old = hip::malloc(bare);
        for b in 0..blocks { for lay in 0..KV_LAYERS {
            let from = ((blocks - 1 - b) * block + lay * (block / KV_LAYERS)) as usize;
            s.copy_h2d(ring + ((blocks - 1 - b) * KV_IDX_BLOCK + lay * KV_IDX_LAYER) as Ptr, host[from + of..].as_ptr(), KV_IDX_LAYER);
            let to = if b == 0 { old + (lay * of) as Ptr } else { ring + (blocks * KV_IDX_BLOCK + (b & 1) * bare + lay * of) as Ptr };
            s.copy_h2d(to, host[from..].as_ptr(), of);
        } }
        s.sync();
        let split = |a: AttnA| AttnAL { a, win: ring + (blocks * KV_IDX_BLOCK) as Ptr, spill: old, stage: 0, idx: ring + (blocks * KV_IDX_BLOCK) as Ptr, win_step: bare as i64, win_mask: 1, first: 1, block: bare as u32, of_layer: of as u32, idx_step: KV_IDX_BLOCK as u32, idx_layer: KV_IDX_LAYER as u32 };
        let mut told = vec![];
        for (whole, short) in [(true, false), (false, false), (true, true)] {
            // `short`: few positions, all of them seen, so no list
            let pos = if short { 700 - t } else { pos };
            let place = |a: AttnA| if whole { less_whole(a, block, of) } else { split(a) };
            let rows: Vec<f32> = if short { xs[pos * ADIM..(pos + t) * ADIM].iter().map(|&x| f16_to_f32(x)).collect() } else { last.clone() };
            let drows = if short { up(rows.as_ptr() as _, rows.len() * 4) } else { dlast };
            let a = AttnA { x: drows, pos: pos as i32, t: t as i32, list: if short { 0 } else { list }, ..base };
            let slot = |p: usize| if whole { mem + (at(p) + p % KV_POS * kb) as Ptr } else { ring + (blocks * KV_IDX_BLOCK + (p / KV_POS & 1) * bare + layer * of + p % KV_POS * kb) as Ptr };
            let before = read(slot(pos), t * kb);
            s.launch(l.d_prep, (t as u32, 1), 256, &place(a));
            s.sync();
            if read(slot(pos), t * kb) != before { return Err(format!("kv-test (NemoChonk), {}: writing stores other keys than reading a prompt", kv.name())); }
            let qs = floats(q, t * AH * AD);
            // queries times keys, without the turn, are what the f16 KV's kernels calculate: x / 16 . k
            let mut want = vec![0f64; t * AH * AD];
            for (i, o) in want.chunks_exact_mut(AD).enumerate() {
                let (r, qv) = (i / AH, &qs[i * AD..(i + 1) * AD]);
                let seen: Vec<usize> = if short { (0..pos + r + 1).collect() } else { lists[r].iter().map(|&p| p as usize).collect() };
                let sc: Vec<f64> = seen.iter().map(|&p| qv.iter().zip(&keys[p]).map(|(a, b)| *a as f64 * *b as f64).sum()).collect();
                let m = sc.iter().copied().fold(f64::MIN, f64::max);
                let mut z = 0.0;
                for (&p, s) in seen.iter().zip(&sc) { let c = (s - m).exp(); z += c; for (o, v) in o.iter_mut().zip(&vals[p]) { *o += c * *v as f64; } }
                kvq::turn(o);
                for o in o.iter_mut() { *o /= 16.0 * z; }
            }
            let size = (want.iter().map(|x| x * x).sum::<f64>() / want.len() as f64).sqrt();
            let n = if short { pos + t } else { TOPN };
            for name in ["writing", "prompt", "exact"] {
                let small = AttnA { chunk: DOTS as i32, ..a };
                let a = AttnA { chunk: if name == "prompt" { 64 } else { 32 }, ..a };
                let (g, tn) = (groups(n, a.chunk as usize), t as u32);
                match name {
                    "writing" => { s.launch(l.dot, (groups(n, DOTS), tn), 32, &place(small)); s.launch(k.a_soft, (16, tn), 256, &a); s.launch(l.val, (g, tn), 32, &place(a)); s.launch(k.d_attn_sum_back, (16, tn), 256, &a); }
                    "prompt" => { s.launch(l.tiles, (g, tn), 32, &place(a)); s.launch(k.a_soft, (16, tn), 256, &a); s.launch(l.val, (g, tn), 32, &place(a)); s.launch(k.p_attn_sum_back, (16, tn), 256, &a); }
                    _ => s.launch(l.exact, (16, tn), 256, &place(a)),
                }
                s.sync();
                let got: Vec<f32> = if name == "writing" { floats(y, t * AH * AD) } else { read(y, t * AH * AD * 2).chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect() };
                let worst = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs() / (size + b.abs())).fold(0.0, f64::max);
                let name = format!("{name}{}{}", if short { ", short" } else { "" }, if whole { "" } else { ", blocks in RAM" });
                if worst.is_nan() || worst > 0.002 { return Err(format!("kv-test (NemoChonk), {}: {name} is off by up to {worst:.5}; before: {}", kv.name(), told.join(", "))); }
                told.push(format!("{name} {worst:.5}"));
            }
            if short { hip::free(drows); continue; }
            // the search: scores of the indexer's keys, by all kernels that calculate them
            let w: Vec<f32> = (0..t * IH).map(|i| 0.05 + 0.01 * (i % 5) as f32).collect();
            let dw = up(w.as_ptr() as _, w.len() * 4);
            let ix = AttnA { x: diq, iw: dw, ..a };
            let of_idx = |p: usize| { let o = at(p) + of + p % KV_POS * ID * 2; host[o..o + ID * 2].chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64).collect::<Vec<f64>>() };
            let some: Vec<usize> = (0..pos).step_by(97).chain([KV_POS - 1, KV_POS, 2 * KV_POS - 1, 2 * KV_POS, pos]).collect();
            for (name, kernel, g, th, x) in [("d_idx_score_l", kt.d_idx_score_l[t - 1], (groups(total, 128), 1), 32, diq), ("p_idx_score_l", k.p_idx_score_l, (groups(total, 128), t as u32), 32, diq16), ("p_idx_tiles_l", k.p_idx_tiles_l, (groups(t, 32), groups(total, 256)), 256, diq16)] {
                s.zero(score, t * total * 4);
                s.launch(kernel, g, th, &place(AttnA { x, ..ix }));
                s.sync();
                let got = floats(score, t * total);
                for &p in &some { let key = of_idx(p); for r in 0..t {
                    let want: f64 = (0..IH).map(|h| w[r * IH + h] as f64 * (0..ID).map(|e| iq[(r * IH + h) * ID + e] as f64 * key[e]).sum::<f64>().max(0.0)).sum();
                    if (got[r * total + p] as f64 - want).abs() > 1e-4 * (1.0 + want) { return Err(format!("kv-test (NemoChonk), {}: {name} gives {} for position {p}, not {want}", kv.name(), got[r * total + p])); }
                } }
            }
            hip::free(dw);
        }
        println!("kv-test (NemoChonk), {}: keys off by {:.4}, values by {:.4} of their size; the result differs from f64 by at most: {}", kv.name(), far(0), far(1), told.join(", "));
        for p in [mem, ring, old] { hip::free(p); }
    }
    println!("kv-test (NemoChonk): PASS");
    Ok(())
}
