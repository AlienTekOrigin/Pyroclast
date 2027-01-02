// Gemma 4 26B-A4B on the GPU: what a pass and a prompt's chunk launch. Included by mod.rs after src/engine.rs.
// The layers near keep their last keys and values in a ring that is the chat's state (STATE), as DeepSeek's windows are; those of the layers
// far lie at the end of the arena, in blocks of 4096 positions growing downwards.
use super::super::kvq::{which, Form};
use super::super::{cut, far, pieces, tops, units, Attn, Spans, FAR, GROUP, NEAR, PIECE, PROMPT, UNITS, WINDOW};

const KX: usize = 8;
const RING_DIV: usize = 128; // tokens per extra staging-ring part, see `lent`
fn prompt_c(t: usize, chunk: usize) -> usize { t.next_multiple_of(SUB).min(chunk) }
/// Numbers in an expert's input, and its result.
const XI: usize = H;
const XO: usize = H;
const IMG: u32 = crate::tok::gemma::IMG;
const LOGITS: usize = VOCAB; // floats per row of logits
const AHEAD_TOKENS: usize = 40;
const FORESEEN: usize = 0;
const WARM: usize = 0;
const WARMED: f32 = 1.0;
/// Microseconds from the choice of a token's experts until the card can take one over PCIe.
const BEGIN: f32 = 12.0;
fn touch(_: &Model, _: usize, _: usize, _: usize) {}
const MAIL: usize = 16384;
const TURNS: bool = false;
const HINT: usize = 0;
const SSD_CHUNK: usize = 8192;
const LONG_CHUNK: usize = 16384; // of a long prompt, if there is room: larger ones are no faster here
const MAX_PARTS: usize = PARTS;
const FULL_PARTS: usize = 0; // see `gpu_only`
const ABATCH: usize = 128;
const SHARES: bool = false;
const DRAFT_WORTH: f32 = 0.5;
const DRAFT_LEAVES: bool = false;
const VT: usize = 5; // most tokens in one decode pass: with 6 the kernels for the dense matrices spill registers
const DRAFTS: usize = VT - 1;
/// Milliseconds of a pass, by its tokens: a guess for the start.
const PACE: [(f32, f32); 2] = [(1.0, 6.0), (1.5, 7.5)];
const SLOW: f32 = 40.0;
const RING: usize = VT + 1;
const FEW_STATES: usize = RING;
const ROOMY: usize = 0;
const ONE_STATE: bool = true; // the rings hold more than any pass writes: a wrong guess is written over
const LAT_F32: bool = false;
const SHOWN: usize = H * 4; // bytes per token of what the draft head sees of the model
const SLIDING: usize = BLOCKS - FULL;
const FULL: usize = BLOCKS / 6;
const NEAR_SLOT: usize = KVH[0] * NEAR * 2; // bytes of the keys, and of the values, of one position in a layer near
const SRING: usize = WINDOW + 32; // positions in the state's rings
const STATE: usize = SLIDING * SRING * 2 * NEAR_SLOT;
const PSUB: usize = 1024; // a prompt's tokens per launch of attention's matrices
const PRING: usize = (WINDOW + 2 * PIECE + 32).next_multiple_of(16); // positions in a prompt's ring, which a layer fills from the state and leaves there
const PBATCH: [usize; 2] = [512, 512]; // tokens per launch of the attention itself, near and far
const PPARTS: [usize; 2] = [1, 4]; // parts the keys are cut into for each group of them; far, all tokens of a launch share a part in the caches
const XT: (usize, u32) = (128, 256);
const XG: (u32, u32) = (XM.div_ceil(128) as u32, (H / 256) as u32);

/// Bytes of the keys, and of the values, of a position in a layer far.
fn form(kv: Kv) -> Result<Form, String> { Form::of(kv, KVH[1] * FAR) }
/// Of a layer in a block of 4096 positions, and of all layers.
fn kv_kv_layer(kv: Kv) -> usize { form(kv).map_or(0, |f| f.both() * KV_POS) }
fn kv_kv_block(kv: Kv) -> usize { FULL * kv_kv_layer(kv) }
fn kv_stage_layer(kv: Kv) -> usize { kv_kv_layer(kv) }
fn kv_block(kv: Kv) -> Result<usize, String> { form(kv).map(|_| kv_kv_block(kv)) }
const KV_IDX_BLOCK: usize = 0;
struct SpillKernels;
impl SpillKernels { fn new(_: &Module) -> SpillKernels { SpillKernels } }

// ---------------------------------------------------------------- kernel arguments (same layout as in kernels/gmoe.h)
#[repr(C)] #[derive(Clone, Copy)] struct WordA { w: Ptr, ids: Ptr, h: Ptr, fmt: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SplitA { y: Ptr, wy: Ptr, h: Ptr, w: [Ptr; 3], x1: Ptr, x2: Ptr, x3: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct MulA { w: Ptr, x: Ptr, y: Ptr, rows: i32, stride: i32, fmt: i32, bend: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DenseA { gate: Ptr, up: Ptr, x: Ptr, y: Ptr, fg: i32, fu: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouterA { w: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PRouterA { r: RouterA, t: i32, pad: i32 }
/// Launches in one, see kernels/gmoe.h.
#[repr(C)] #[derive(Clone, Copy)] struct QkvA { w: [Ptr; 3], x: Ptr, y: Ptr, k: i32, v: i32, rows: i32, f: [i32; 3] }
#[repr(C)] #[derive(Clone, Copy)] struct SideA { r: RouterA, d: DenseA }
#[repr(C)] #[derive(Clone, Copy)] struct HalfA { e: FfnA, r: RouteA, w: Ptr, x: Ptr, y: Ptr, fmt: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, scale: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { arena: Ptr, route: Ptr, x: Ptr, y: Ptr, slot: u32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct CloseA { route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, wts: Ptr, on: Ptr, dense: Ptr, w1: Ptr, w2: Ptr, wy: Ptr, h: Ptr, wx: Ptr, x: Ptr, seq: u32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct EnterA { h: Ptr, wx: Ptr, x: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PMulA { w: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, fmt: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PDenseA { gate: Ptr, up: Ptr, x: Ptr, y: Ptr, t: i32, fg: i32, fu: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRouteA { logits: Ptr, scale: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, x: Ptr, inter: Ptr, part: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RingA { from: Ptr, to: Ptr, fring: i32, tring: i32, pos: i32, words: i32 }

kernels! {
    d_table d_token d_copy p_send d_flag d_stamp s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit m_sum m_pick
    a_prep_near a_near a_join_near a_join_near_f a_prep_far a_prep_far_i8 a_prep_far_k6 a_prep_far_q4 a_far a_far_i8 a_far_k6 a_far_q4 p_far p_far_i8 p_far_k6 p_far_q4 a_join_far a_join_far_back a_join_far_f a_join_far_back_f
    c_prep_near c_near c_join_near c_prep_far c_prep_far_i8 c_prep_far_k6 c_prep_far_q4 c_far c_far_i8 c_far_k6 c_far_q4 c_join_far c_join_far_back
    g_words p_router d_split p_split d_route d_half_own d_ffn2 d_close p_close d_enter p_enter p_mul p_mul_wide p_dense1 p_route p_expert1 p_expert2 p_ring
}
batch_kernels! { d_mul_2816 d_mul_4096 d_mul_8192 d_qkv d_side d_half }

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy, Default)]
struct Scratch {
    h: Ptr, xa: Ptr, x1: Ptr, lat: Ptr, xr: Ptr, y: Ptr, o: Ptr, apart: Ptr, dots: Ptr, // the stream; inputs: of what comes next, of the dense part, of the experts, of the router; attention
    logits: Ptr, mid: Ptr, dense: Ptr, route: Ptr, ey: Ptr, part: Ptr, groups: Ptr, tasks: Ptr, inter: Ptr, // the feed-forward
    win: Ptr, // a prompt's ring
    list: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr, // drawing a token
}
#[derive(Default)]
struct Own;
impl Own { fn new(_: &mut Vram) -> Own { Own } }
impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram, _m: &Model) -> Scratch {
        Scratch { route: v.get(VT * 256), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(VT * 2048), vocab: v.get(VT * LOGITS * 4), token: v.get(256), list: v.get(VT * 2048 * 4), ..Scratch::default() }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, _: usize) -> Scratch {
        let wide = |parts: [usize; 2], t: [usize; 2]| (t[0] * parts[0] * sizes_of(false).0).max(t[1] * parts[1] * sizes_of(true).0) * 4;
        if c > VT {
            let sub = c.min(PIECE); // a picture may take more than PSUB
            let part = wide(PPARTS, PBATCH);
            return Scratch {
                h: get(c * H * 4), xa: get(c * H * 4), x1: get(sub * H * 2), lat: get(c * H * 2), xr: get(sub * H * 4), y: get(sub * qkv(true) * 4), o: get(sub * sizes_of(true).0 * 2), apart: get(part), dots: get(part / NEAR * 2),
                logits: get(c * EXPERTS * 4), mid: get(sub * MIDP * 2), dense: get(c * H * 4), part: get(c * KX * H * 4), inter: get(TASKS.min(c * KX) * XM * 2), groups: get(1 << 20), tasks: get(c * KX * 4 + 4096),
                win: get(PRING * 2 * NEAR_SLOT), ..self
            };
        }
        let part = wide([6, UNITS], [c, c]);
        Scratch {
            h: get(c * H * 4), xa: get(c * H * 4), x1: get(c * H * 4), lat: get(c * H * 4), xr: get(c * H * 4), y: get(c * qkv(true) * 4), o: get(c * sizes_of(true).0 * 4), apart: get(part), dots: get(part / NEAR * 2),
            logits: get(c * EXPERTS * 4), mid: get(c * MIDP * 4), dense: get(c * H * 4), ey: get(c * KX * XM * 4), part: get(c * KX * H * 4), ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}
/// Nothing here is read from a table on the drive. `tops`: for a chunk with pictures, see `tops`.
#[derive(Default)]
struct Near { tops: usize }
impl Near { fn new(_: &Model, chunk: usize) -> Near { Near { tops: hip::host_alloc(chunk.max(PIECE) * 4, true) as usize } } }
/// Among the layers near, or among those far, the how manieth `b` is.
fn index(b: usize) -> usize { if far(b) { b / 6 } else { b - b / 6 } }

impl Engine {
    fn swap_own(&mut self, _: &mut Own) {}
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
    fn inputs_sent(&self) -> bool { false }
    fn inside(&self, _: usize) -> Option<(usize, Ptr)> { None }
    fn tokens_after(&self, t: usize) -> usize { t }
    fn for_draft(&self) -> Ptr { self.sc.xa }
    fn shares(&self) -> usize { self.widest() }
    fn forget(&mut self) {}
    fn draft_catch_up(&mut self, _: u32) {}
    /// Guesses the tokens after `input` and keeps as many as are likely enough to be right together, see gemma/draft.rs.
    fn draft(&mut self, input: u32, most: usize, (sp, us): (&Sampling, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        self.stamp("between passes");
        let pos = self.tokens.len();
        let [near, far] = super::super::draft::last(BLOCKS);
        let lent = super::super::draft::Lent {
            s: &self.main, flush: &|| self.flush(), stamp: &|_| {}, word: &|ids, to| self.main.launch(self.k.g_words, (1, 1), 96, &WordA { w: m.head.w, ids, h: to, fmt: m.head.ty as i32, rows: m.head.n as i32 }),
            state: (self.last_h + ((self.last_n - 1) * H * 4) as Ptr, true),
            kv: self.opt.kv, keys: [self.attn(near, (self.window(near), SRING), 0, 0, pos, 1), self.attn(far, (0, SRING), 0, 0, pos, 1)],
        };
        let mut all = 1.0;
        let (ids, out, refused) = m.draft.as_ref().unwrap().guess(&lent, input, pos, most, sp, &us, super::super::draft::Eager::plain(self.opt.bar), &mut |i, sure| { all *= self.trust[i][bin(sure)]; all });
        self.refused = refused;
        self.stamp("draft model");
        (ids, out)
    }
    fn uncut(&self, now: usize, t: usize) -> usize { pieces(&self.pictures, now, t, usize::MAX / 2).first().map_or(t, |p| p.1) }
    /// For checks: makes the chat's state hold no numbers, so that the next pass has none.
    fn poison(&mut self) {
        let bad = vec![f32::NAN; STATE / 4];
        self.main.copy_h2d(self.state[self.ring], bad.as_ptr() as _, STATE);
        self.main.sync();
    }
    fn prompt_pairs(&mut self, _: &[u32], _: usize, _: usize) {}
    fn restored(&self) {}
    fn turned(&mut self) {}
    fn profile_decode(&mut self) { println!("no timings of single kernels for this model: PYROCLAST_STAMPS=1 with bench"); }
    pub fn profile_prefill(&mut self) {}
    pub fn verify_indexer(&self) -> Result<String, String> { Ok("none in this model".into()) }

    fn run_experts(&self, layer: usize, b: &Batch, (_, th, first, second): (usize, u32, Kernel, Kernel)) {
        let (sc, n) = (&self.sc, (b.g1 - b.g0) as u32);
        let x = ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, x: sc.lat, inter: sc.inter, part: sc.part, kind: self.m.blocks[layer].kind as i32 };
        self.main.launch(first, (XG.0, n), th, &x);
        self.main.launch(second, (XG.1, n), th, &x);
    }
    fn expert_shape(&self, _: usize) -> (usize, u32, Kernel, Kernel) { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    /// y = W x for the tokens of a pass, all FP32.
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) { self.gemv_to(m, x, y, t, m.n) }
    fn gemv_to(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let (k, th) = match m.k { H => (self.kt.d_mul_2816, 352), 4096 => (self.kt.d_mul_4096, 256), 8192 => (self.kt.d_mul_8192, 256), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, 8), 1), th, &MulA { w: m.w, x, y, rows: m.n as i32, stride: stride as i32, fmt: m.ty as i32, bend: (m.n == VOCAB) as i32 });
    }
    /// The same for a prompt, whose inputs are f16.
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let (g, rows) = hip::tiles(t, m.n);
        let (g, look, th) = match (m.k > H, rows) {        // `tiles` counts 128 rows a group, p_mul_wide takes 256
            (false, _) => (g, self.k.p_mul, 128),
            (true, true) => ((g.0.div_ceil(2), g.1), self.k.p_mul_wide, 256),
            (true, false) => ((g.0, g.1.div_ceil(2)), self.k.p_mul_wide, 256),
        };
        self.main.launch(look, g, th, &PMulA { w: m.w, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, stride: stride as i32, fmt: m.ty as i32, rows: rows as i32 });
    }
    /// The best tokens of `t` rows of logits, for a draw.
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(n0 + inc * (t - 1), 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }
    /// Where the state has the ring of a layer near: its keys, then its values.
    fn window(&self, b: usize) -> Ptr { self.state[0] + (index(b) * SRING * 2 * NEAR_SLOT) as Ptr }
    /// The attention's arguments for `t` tokens from `pos` on, whose rows are at `y`; the ring for a layer near.
    fn attn(&self, b: usize, (win, ring): (Ptr, usize), y: Ptr, x: Ptr, pos: usize, t: usize) -> Attn {
        let (f, blk, sc) = (far(b), &self.m.blocks[b], &self.sc);
        let form = form(self.opt.kv).unwrap();
        // The keys of the layers far: all in blocks below `kv_end`; or, with --kv-spill, the newest in a ring of blocks and the others in RAM, or in
        // `stage`, where a prompt has those of one layer.
        let mine = (index(b) * self.kv_layer) as Ptr;
        let (k, v, ring, (old, step), first) = if !f { (win, win + (ring * NEAR_SLOT) as Ptr, ring, (0, 0), 0) }
            else if self.win == 0 { (0, 0, KV_POS, (self.kv_end - self.kvb as Ptr + mine, -(self.kvb as i64)), i32::MAX) }
            else { let k = self.win_base + mine; (k, k + (KV_POS * form.k) as Ptr, self.win * KV_POS, if self.stage != 0 { (self.stage, self.kv_stage as i64) } else { (self.spill_dev + mine, self.kvkvb as i64) }, (self.first * KV_POS) as i32) };
        Attn { y, wq: blk.q_norm, wk: blk.k_norm, turns: self.m.turns + if f { NEAR as Ptr / 2 * 8 } else { 0 }, k, v, part: sc.apart, dots: sc.dots, x, tops: 0, old, step, kstep: self.kvkvb as i64, vstep: self.kvkvb as i64, pos: pos as i32, window: if f { 1 << 30 } else { WINDOW as i32 }, ring: ring as i32, t: t as i32, unit: 0, u0: 0, parts: 1, first }
    }
    /// The kernels of the layers far for the form their keys have: what makes ready, looks, and adds up for a prompt and for a pass.
    fn far_ones(&self) -> [Kernel; 5] {
        let (k, i) = (&self.k, which(self.opt.kv));
        let back = i > 0;
        [[k.a_prep_far, k.a_prep_far_i8, k.a_prep_far_k6, k.a_prep_far_q4][i], [k.a_far, k.a_far_i8, k.a_far_k6, k.a_far_q4][i], if back { k.a_join_far_back } else { k.a_join_far }, if back { k.a_join_far_back_f } else { k.a_join_far_f }, [k.p_far, k.p_far_i8, k.p_far_k6, k.p_far_q4][i]]
    }
    /// The 30 layers for `n` tokens; the input of the output matrix lands in sc.xa.
    fn graph(&self, ids: Ptr, pos: usize, n: usize, rows: Option<&Rows>) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, i, tn) = (self.step, n - 1, n as u32);
        let [prep, look, _, join, _] = self.far_ones();
        // whose rows these are; a pass that goes past a length where the attention's unit changes is cut there too
        let spans = match rows {
            None => cut(&[(0, n, pos, 0)]),
            Some(r) => cut(&(0..r.chats()).map(|c| (r.first[c], r.first[c + 1] - r.first[c], r.pos[r.first[c]], c)).collect::<Vec<_>>()),
        };
        let i_kv = which(self.opt.kv);
        let many = [[k.c_prep_near, k.c_near, k.c_join_near], [[k.c_prep_far, k.c_prep_far_i8, k.c_prep_far_k6, k.c_prep_far_q4][i_kv], [k.c_far, k.c_far_i8, k.c_far_k6, k.c_far_q4][i_kv], if i_kv > 0 { k.c_join_far_back } else { k.c_join_far }]];
        self.stamp("between passes");
        s.launch(k.g_words, (tn, 1), 96, &WordA { w: m.head.w, ids, h: sc.h, fmt: m.head.ty as i32, rows: m.head.n as i32 });
        s.launch(k.d_enter, (tn, 1), 352, &EnterA { h: sc.h, wx: m.blocks[0].norm, x: sc.xa });
        for (b, blk) in m.blocks.iter().enumerate() {
            // Queued work reaches the GPU only when it is handed over: the first layers go at once.
            if matches!(b, 1 | 4 | 12) { self.flush(); }
            let f = far(b);
            let (q, kv) = sizes_of(f);
            s.launch(kt.d_qkv[i], (groups(qkv(f), 8), 1), 352, &QkvA { w: std::array::from_fn(|j| blk.qkv[j].w), x: sc.xa, y: sc.y, k: q as i32, v: (q + kv) as i32, rows: qkv(f) as i32, f: std::array::from_fn(|j| blk.qkv[j].ty as i32) });
            self.stamp("attention: queries, keys, values");
            let (kind, d) = (f as usize, if f { FAR } else { NEAR });
            if rows.is_some() || spans.len() > 1 {
                let a = self.attn(b, (if f { 0 } else { self.window(b) }, SRING), sc.y, sc.o, pos, n);
                let (a, look) = Spans::new(a, &spans, f, KVH[kind], &|c| match rows {
                    None => (a.k, a.v, a.old),
                    Some(r) if f => (a.k, a.v, a.old.wrapping_sub(self.kv_end).wrapping_add(r.kv[r.first[c]])),
                    Some(r) => { let its = |x: Ptr| x.wrapping_sub(self.state[0]).wrapping_add(r.from[c]); (its(a.k), its(a.v), 0) }
                });
                s.launch(many[kind][0], ((qkv(f) / d) as u32, tn), d as u32, &a);
                s.launch(many[kind][1], (look, 1), GROUP[kind].1, &a);
                s.launch(many[kind][2], (HEADS as u32, tn), d as u32, &a);
            } else {
            let (u0, parts) = units(pos, n, f);
            let a = Attn { unit: super::super::unit(pos, f) as i32, u0: u0 as i32, parts: parts as i32, ..self.attn(b, (if f { 0 } else { self.window(b) }, SRING), sc.y, sc.o, pos, n) };
            s.launch(if f { prep } else { k.a_prep_near }, ((qkv(f) / d) as u32, tn), d as u32, &a);
            s.launch(if f { look } else { k.a_near }, ((KVH[kind] * parts) as u32, groups(n, GROUP[kind].0)), GROUP[kind].1, &a);
            s.launch(if f { join } else { k.a_join_near_f }, (HEADS as u32, tn), d as u32, &a);
            }
            self.stamp(if f { "attention: look-up far" } else { "attention: look-up near" });
            self.gemv(&blk.out, sc.o, sc.dense, n);
            self.stamp("attention: output");
            s.launch(k.d_split, (tn, 1), 352, &SplitA { y: sc.dense, wy: blk.post, h: sc.h, w: blk.enter, x1: sc.x1, x2: sc.lat, x3: sc.xr });
            let [gate, up, down] = &blk.dense;
            s.launch(kt.d_side[i], (tn * (EXPERTS / 8) as u32 + groups(MIDP, 8), 1), 352, &SideA { r: RouterA { w: blk.router, x: sc.xr, y: sc.logits }, d: DenseA { gate: gate.w, up: up.w, x: sc.x1, y: sc.mid, fg: gate.ty as i32, fu: up.ty as i32 } });
            let seq = seq_of(step, b);
            let r = RouteA { logits: sc.logits, scale: blk.factors, x: sc.lat, table: self.table + (b * EXPERTS * 4) as Ptr, route: sc.route, mail: p(self.mails) + (b * VT * MAIL) as Ptr, seq, batch: tn };
            let own = n == 1;                              // the choice in one launch with what follows
            if !own { s.launch(k.d_route, (tn, 1), 32, &r); }
            self.stamp("router, dense part");
            let e = FfnA { arena: self.arena, route: sc.route, x: sc.lat, y: sc.ey, slot: m.step() as u32, kind: blk.kind as i32 };
            s.launch(if own { k.d_half_own } else { kt.d_half[i] }, (own as u32 + tn * (KX * XM / 32) as u32 + groups(H, 8), 1), 352, &HalfA { e, r, w: down.w, x: sc.mid, y: sc.dense, fmt: down.ty as i32, pad: 0 });
            s.launch(k.d_ffn2, (tn * (KX * H / 64) as u32, 1), 352, &FfnA { x: sc.ey, y: sc.part, ..e });
            self.stamp("feed-forward");
            s.launch(k.d_close, (tn, 1), 352, &CloseA { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (b * 64) as Ptr, cpu: p(self.replies) + (b * VT * XO * 4) as Ptr, dense: sc.dense, w1: blk.parts[0], w2: blk.parts[1], wy: blk.ffn_post, h: sc.h, wx: m.blocks.get(b + 1).map_or(m.norm, |x| x.norm), x: sc.xa, seq, scale: blk.scale, ..Default::default() });
            self.stamp("waiting for the CPU, sum");
        }
    }
    /// After a chunk: the inputs of the output matrix for all its tokens go to sc.xa, FP32.
    fn hidden(&self, t: usize) {
        self.main.launch(self.k.d_enter, (t as u32, 1), 352, &EnterA { h: self.sc.h, wx: self.m.norm, x: self.sc.xa });
    }
    /// Copies the last keys and values of a layer near between the state's ring and the prompt's.
    fn rings(&self, b: usize, pos: usize, there: bool) {
        if pos == 0 { return; }
        let from = looks_from(pos);
        let (small, big) = ((self.window(b), SRING), (self.sc.win, PRING));
        let ((f, fr), (t, tr)) = if there { (small, big) } else { (big, small) };
        for part in 0..2 {
            self.main.launch(self.k.p_ring, (groups(pos - from, 4), 1), 256, &RingA { from: f + (part * fr * NEAR_SLOT) as Ptr, to: t + (part * tr * NEAR_SLOT) as Ptr, fring: fr as i32, tring: tr as i32, pos: from as i32, words: (NEAR_SLOT / 4) as i32 });
        }
    }
    /// Reads a chunk.
    fn chunk(&mut self, ids: &[u32]) {
        let m = self.m.clone();
        let (t, pos, k, s) = (ids.len(), self.tokens.len(), self.k, self.main);
        let [prep, _, join, _, look] = self.far_ones();
        self.prefetch_layer(0, 0); // --kv-spill: the blocks in RAM come to the card layer by layer, each while the one before works
        let host0 = Instant::now();
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        s.launch(k.g_words, (t as u32, 1), 96, &WordA { w: m.head.w, ids: p(self.h_ids), h: self.sc.h, fmt: m.head.ty as i32, rows: m.head.n as i32 });
        for (at, p) in &self.pictures {
            let (from, to) = (pos.max(*at), (pos + t).min(at + p.tokens()));
            if from >= to { continue; }
            s.sync(); // what the reader saw takes the place of the words
            s.copy_h2d(self.sc.h + ((from - pos) * H * 4) as Ptr, p.seen().expect("read before the prompt")[(from - at) * H..].as_ptr() as _, (to - from) * H * 4);
            s.sync();
        }
        let seen = tops(&self.pictures, pos, unsafe { std::slice::from_raw_parts_mut(self.near.tops as *mut i32, t) });
        // It lies where experts were, and goes to and from the state in groups of 4 positions: those nobody writes must be numbers too, or a later
        // pass is none (their weight is zero, but nothing times what is no number is no number).
        s.zero(self.sc.win, PRING * 2 * NEAR_SLOT);
        let cut = pieces(&self.pictures, pos, t, PSUB);
        s.launch(k.p_enter, (t as u32, 1), 352, &EnterA { h: self.sc.h, wx: m.blocks[0].norm, x: self.sc.xa });
        self.flush();
        for (b, blk) in m.blocks.iter().enumerate() {
            self.report_layer(b, m.blocks.len(), t);
            let f = far(b);
            let (q, kv) = sizes_of(f);
            let (kind, d, row) = (f as usize, if f { FAR } else { NEAR }, qkv(f));
            if !f { self.rings(b, pos, true); }
            else if self.stage_bufs[0] != 0 && self.first > 0 {
                let i = index(b);
                self.stage = self.stage_bufs[i & 1];
                self.main.wait_event(self.stage_ready[i & 1].last());
                if i + 1 < FULL { self.prefetch_layer(i + 1, i + 1 & 1); }
            }
            for &(o, n) in &cut {
                let sc = &self.sc;
                let x = sc.xa + (o * H * 2) as Ptr;
                for (w, at) in blk.qkv.iter().zip([0, q, q + kv]) { self.gemm(w, x, sc.y + (at * 4) as Ptr, n, row); }
                self.stamp("attention: queries, keys, values");
                let a = Attn { parts: PPARTS[kind] as i32, ..self.attn(b, (if f { 0 } else { sc.win }, PRING), sc.y, sc.o, pos + o, n) };
                s.launch(if f { prep } else { k.a_prep_near }, ((row / d) as u32, n as u32), d as u32, &a);
                for i in (0..n).step_by(PBATCH[kind]) {
                    let c = PBATCH[kind].min(n - i);
                    let a = Attn { y: a.y + (i * row * 4) as Ptr, x: a.x + (i * q * 2) as Ptr, pos: (pos + o + i) as i32, t: c as i32, tops: if seen && !f { (self.near.tops + (o + i) * 4) as Ptr } else { 0 }, ..a };
                    if f { s.launch(look, (KVH[1] as u32 * groups(c, PROMPT), PPARTS[1] as u32), GROUP[1].1, &a); }
                    else { s.launch(k.a_near, ((KVH[0] * PPARTS[0]) as u32, groups(c, GROUP[0].0)), GROUP[0].1, &a); }
                    s.launch(if f { join } else { k.a_join_near }, (HEADS as u32, c as u32), d as u32, &a);
                }
                let y = sc.dense + (o * H * 4) as Ptr;
                self.stamp(if f { "attention: look-up far" } else { "attention: look-up near" });
                self.gemm(&blk.out, sc.o, y, n, H);
                self.stamp("attention: output");
                s.launch(k.p_split, (n as u32, 1), 352, &SplitA { y, wy: blk.post, h: sc.h + (o * H * 4) as Ptr, w: blk.enter, x1: sc.x1, x2: sc.lat + (o * H * 2) as Ptr, x3: sc.xr });
                self.stamp("split");
                s.launch(k.p_router, ((EXPERTS / 8) as u32, groups(n, 16)), 352, &PRouterA { r: RouterA { w: blk.router, x: sc.xr, y: sc.logits + (o * EXPERTS * 4) as Ptr }, t: n as i32, pad: 0 });
                self.stamp("router");
                let [gate, up, down] = &blk.dense;
                s.launch(k.p_dense1, (groups(MIDN_ROWS, 64), groups(n, 128)), 128, &PDenseA { gate: gate.w, up: up.w, x: sc.x1, y: sc.mid, t: n as i32, fg: gate.ty as i32, fu: up.ty as i32, pad: 0 });
                self.gemm(down, sc.mid, y, n, H);
                self.stamp("dense feed-forward");
            }
            if !f { self.rings(b, pos + t, false); }
            let sc = &self.sc;
            s.launch(k.p_route, (t as u32, 1), 32, &PRouteA { logits: sc.logits, scale: blk.factors, ids: p(self.h_route), wts: p(self.h_wts) });
            let seq = self.signal();
            self.flush();
            let cpu = self.experts(b, t, seq);
            self.stamp("experts");
            let sc = &self.sc;
            s.launch(k.p_close, (t as u32, 1), 352, &CloseA { part: sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, wts: p(self.h_wts), on: p(self.h_on), dense: sc.dense, w1: blk.parts[0], w2: blk.parts[1], wy: blk.ffn_post, h: sc.h, wx: m.blocks.get(b + 1).map_or(m.norm, |x| x.norm), x: sc.xa, scale: blk.scale, ..Default::default() });
            self.stamp("sum");
        }
        s.sync();
        self.report_stamps(t, host0.elapsed().as_secs_f64());
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }
}
/// The first position the prompt kernels read in the layers near for a token at `pos`: `base` of `attend` in gattn.h. The ring must have all from
/// there on. Those before the window count nothing, but the ring lies where experts were, and nothing times what is no number is no number.
fn looks_from(pos: usize) -> usize { (pos + 1).saturating_sub(WINDOW) & !15 }
#[test] fn the_ring_has_what_is_looked_at() {
    for pos in 1..5000 {
        let (from, low) = (looks_from(pos), (pos + 1).saturating_sub(WINDOW));
        assert!(from <= low && from % 16 == 0 && pos - from + 16 <= SRING, "{pos}: {from}");
    }
}
/// The rows of the dense middle and those of the zeros behind it, which one more group writes.
const MIDN_ROWS: usize = MIDDLE + 64;
