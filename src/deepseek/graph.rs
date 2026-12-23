// DeepSeek V4.1 Flash on the GPU: its kernels, their buffers, and the order in which a pass (decode) and a chunk (prompt) launch them.
// Part of engine.rs, see mod.rs.
use super::args::*;
use super::table::{LAST, NONE as NO_WORD, ROWS as TABLE_ROWS};
use crate::rows::Batch as Fetched;

const KX: usize = 6;
/// Widths of a routed expert: input, middle, output.
const XI: usize = H;
const XM: usize = 2304;
const XO: usize = H;
const IMG: u32 = crate::tok::deepseek::IMG;
const LOGITS: usize = 1 << 18; // floats per row of logits, as the kernels that draw a token want it; those past the vocabulary are -inf
const AHEAD_TOKENS: usize = usize::MAX;
const MAX_PARTS: usize = 12; // of the staging ring while a prompt is read
const ABATCH: usize = 128; // prompt tokens per attention batch
const TOPN: usize = 2048; // tokens that a draw may choose from
const PICKS: usize = 512; // kept keys that a token attends to
const OFFER: usize = 2048 * 8; // keys in the blocks that layer 20 offers to later ones
const SHARES: bool = false;
const VT: usize = 6; // most tokens in one decode pass: one real token and the guesses
const DRAFTS: usize = 5;
const RING: usize = VT + 1;
const FEW_STATES: usize = RING;
const ROOMY: usize = 0;
/// What a layer has to know of the tokens before lies in rings by position (see below): one state is enough, and going back a few tokens is free.
const ONE_STATE: bool = true;
const WRING: usize = 256; // positions in the ring of a layer's window; it sees 128
const PRING: usize = 16; // positions in the ring of what the compressor joins in pairs
const LAYERS: usize = BLOCKS + 3; // with the guesser's
const WINDOW: usize = WRING * HD * 2; // bytes per layer
const PAIRS: usize = PRING * 2 * HD * 4; // bytes per layer whose keys are made of pairs
const STATE: usize = LAYERS * WINDOW + 3 * PAIRS;
/// Numbers per token that the query's matrices give: attention's, then the search's.
const QS: usize = 64 * HD + 32 * 128;
/// Bytes of a block of 4096 positions of context. The model itself keeps its keys in 4 bits: there is nothing to choose.
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::F16 { Ok(KV_BLOCK) } else { Err(format!("--kv {}: DeepSeek keeps its context in 4 bits by itself", kv.name())) } }
fn kv_kv_block(_: Kv) -> usize { 0 }
fn kv_kv_layer(_: Kv) -> usize { 0 }
fn kv_stage_layer(_: Kv) -> usize { 0 }
const KV_IDX_BLOCK: usize = 0;
struct SpillKernels;
impl SpillKernels { fn new(_: &Module) -> SpillKernels { SpillKernels } }

kernels! {
    d_table d_token d_copy d_flag d_stamp s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit m_sum m_pick
    d_embed d_wide d_fin d_engram d_near d_prep d_latent d_find_q d_score d_blocks k_row b_row d_attn d_route d_ffn1 d_ffn2 d_merge
}
batch_kernels! { d_in d_qb d_outa d_mul_8192 d_mul_5120 d_mul_6144 d_gates }

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy, Default)]
struct Scratch {
    st: Ptr, u: Ptr, mix: Ptr, sums: Ptr, xr: Ptr, xa: Ptr, // the streams; a half layer's result; how streams mix; sums on the way to that; its input, normalized
    near: Ptr, nkv: Ptr, // the word table
    y: Ptr, qr: Ptr, q: Ptr, o: Ptr, oa: Ptr, // attention
    fq: Ptr, score: Ptr, bscore: Ptr, picks: Ptr, blocks: Ptr, // the search
    logits: Ptr, mid: Ptr, route: Ptr, y1: Ptr, part: Ptr, lat: Ptr, groups: Ptr, tasks: Ptr, // experts
    list: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr, // drawing a token
}
impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram) -> Scratch {
        Scratch { route: v.get(VT * ROUTE), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(VT * 2048), vocab: v.get(VT * LOGITS * 4), token: v.get(256), list: v.get(VT * TOPN * 4), ..Scratch::default() }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        if c > VT { return Scratch { xa: get(c * H * 4), lat: get(c * H * 2), part: get(4096), groups: get(1 << 20), tasks: get(c * KX * 4 + 4096), ..self }; }
        Scratch {
            st: get(c * 4 * H * 4), u: get(c * H * 4), mix: get(c * 24 * 4), sums: get(c * H / 256 * 32 * 4), xr: get(c * H * 4), xa: get(c * H * 4),
            near: get(c * 6144 * 4), nkv: get(c * 5 * H * 4),
            y: get(c * 2848 * 4), qr: get(c * QR * 4), q: get(c * QS * 4), o: get(c * 64 * HD * 4), oa: get(c * 8192 * 4),
            fq: get(c * FIND_Q), score: get(c * (ctx + 8) * 4), bscore: get(c * (ctx / 8 + 8) * 4), picks: get(c * PICKS * 4), blocks: get(c * 2048 * 4),
            logits: get(c * EXPERTS * 4), mid: get(c * XM * 4), y1: get(c * KX * XM * 4), part: get(c * KX * H * 4), ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

/// The rows of the word table for the next pass or chunk. They are asked for as early as possible: a token's as soon as it is known.
const NEAR: usize = 32; // passes that may be queued at once: `feed` queues 16
const NEAR_BYTES: usize = 2 * TABLE_ROWS * 144; // per token
type Words = [u32; LAST];
#[derive(Default)]
struct Near {
    ring: usize,                       // page-locked: rows of the last NEAR passes
    soon: Vec<(Words, Arc<Fetched>)>,  // tokens that may come
    now: Vec<u32>,                     // the tokens of the next pass
}
impl Near { fn new(_: &Model, _: usize) -> Near { Near { ring: hip::host_alloc(NEAR * VT * NEAR_BYTES, true) as usize, ..Near::default() } } }
impl Engine {
    fn share_test(&self) -> Result<String, String> { Err("this model has no kernels that read experts from RAM".into()) }
    /// The word of the token at position `i` of the sequence, or of `more` behind it.
    fn word_at(&self, more: &[u32], i: isize) -> u32 {
        if i < 0 { return NO_WORD; }
        let (i, n) = (i as usize, self.tokens.len());
        let t = word(if i < n { self.tokens[i] } else { more[i - n] });
        if t == IMG { NO_WORD } else { self.m.table.word(t) }
    }
    fn words(&self, more: &[u32], i: usize) -> Words { std::array::from_fn(|k| self.word_at(more, i as isize - k as isize)) }
    /// Whether every token must be known before its pass is queued.
    fn step_by_step(&self) -> bool { true }
    /// These tokens probably follow: the rows of the last one are fetched already.
    fn soon(&mut self, more: &[u32]) { if !more.is_empty() { let w = self.words(more, self.tokens.len() + more.len() - 1); self.ask(w); } }
    fn ask(&mut self, w: Words) {
        if self.near.soon.iter().any(|x| x.0 == w) { return; }
        let b = self.m.rows.fetch(self.m.table.rows_of(w).as_flattened(), None);
        self.near.soon.push((w, b));
    }
    /// The tokens of the next pass.
    fn now(&mut self, ids: &[u32]) {
        self.near.now = ids.to_vec();
        for i in 0..ids.len() { let w = self.words(ids, self.tokens.len() + i); self.ask(w); }
    }
    /// Waits for the rows of a pass; where the GPU finds them: those of the first layer for all tokens, then those of the second.
    fn near_pass(&self, n: usize) -> Ptr {
        let to = self.near.ring + self.step as usize % NEAR * VT * NEAR_BYTES;
        assert!(self.near.now.len() == n);
        for i in 0..n {
            let w = self.words(&self.near.now, self.tokens.len() + i);
            let b = &self.near.soon.iter().find(|x| x.0 == w).expect("asked for in `now`").1;
            for (l, x) in b.own().chunks_exact(NEAR_BYTES / 2).enumerate() { unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), (to + (l * VT + i) * NEAR_BYTES / 2) as *mut u8, x.len()) }; }
        }
        to as Ptr
    }
    /// After a pass: what was asked for and did not come true is forgotten (the cache keeps the rows).
    fn near_over(&mut self) { let n = self.near.soon.len(); if n > 24 { self.near.soon.drain(..n - 12); } }
    fn near_next(&mut self, _: &[u32]) {}
}

impl Engine {
    fn run_experts(&self, _: usize, _: &Batch, _: (usize, u32, Kernel, Kernel)) { unreachable!() }
    fn expert_shape(&self, _: usize) -> (usize, u32, Kernel, Kernel) { unreachable!() }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let (k, th, stride) = match m.k { 5120 => (self.kt.d_mul_5120, 160, if m.n == VOCAB { LOGITS } else { m.n }), 6144 => (self.kt.d_mul_6144, 192, m.n), 8192 => (self.kt.d_mul_8192, 256, m.n), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, 4), 1), th, &MulArgs { w: m.w, x, y, n: m.n as i32, stride: stride as i32 });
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
    fn window(&self, layer: usize) -> Ptr { self.state[0] + (layer * WINDOW) as Ptr }
    fn pairs_of(&self, source: usize) -> Ptr { self.state[0] + (LAYERS * WINDOW + source * PAIRS) as Ptr }
    /// Where a pass leaves what a guesser wants to see of the model.
    fn for_draft(&self) -> Ptr { self.sc.xa }
    /// Gives the last half layer's result to the streams, and leaves the next one's input in sc.xa. `how`: see WideArgs.
    fn half(&self, how: i32, n: usize, h: &Half) {
        let (s, sc, tn) = (self.main, &self.sc, n as u32);
        s.launch(self.k.d_wide, ((H / 256) as u32, tn), 256, &WideArgs { st: sc.st, u: sc.u, mix: sc.mix, func: h.func, x: sc.xr, part: sc.sums, how, pad: 0 });
        s.launch(self.k.d_fin, (tn, 1), 256, &FinArgs { part: sc.sums, scale: h.scale, base: h.base, mix: sc.mix, x: sc.xr, norm: h.norm, y: sc.xa });
    }
    /// The 40 layers for `n` tokens; their final hidden states land in sc.xa.
    fn graph(&self, ids: Ptr, pos: usize, n: usize) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, i, tn, end) = (self.step, n - 1, n as u32, pos + n);
        s.launch(k.d_embed, (tn, 1), 160, &EmbedArgs { table: m.embed_dev, ids, u: sc.u });
        let (mut how, mut near) = (1, 0);
        let mut chosen = (0, 0); // what the last search chose, and the blocks its numbers mean, if it chose from some
        for (b, blk) in m.blocks.iter().enumerate() {
            // the GPU has nothing else to do: it gets the first layers at once, and works while the words are fetched
            if matches!(b, 1 | 4 | 12) { self.flush(); }
            if let Some((w, gate)) = &blk.table {
                if near == 0 { near = self.near_pass(n); }
                let at = TABLES.iter().position(|&t| t == b).unwrap();
                s.launch(k.d_near, (tn, 1), 192, &NearArgs { rows: near + (at * VT * NEAR_BYTES / 2) as Ptr, y: sc.near });
                self.gemv(w, sc.near, sc.nkv, n);
                s.launch(k.d_engram, (tn, 1), 256, &EngramArgs { st: sc.st, u: sc.u, mix: sc.mix, kv: sc.nkv, gate: *gate, on: 0, how, pad: 0 });
                how = 2;
            }
            self.half(how, n, &blk.attn);
            how = 0;
            self.attention(blk, b, pos, n, &mut chosen);
            self.half(how, n, &blk.ffn);
            s.launch(kt.d_gates[i], ((EXPERTS / 4 + XM / 2) as u32, 1), 160, &GateArgs { gate: blk.gate, w: blk.shared[0].w, x: sc.xa, logits: sc.logits, mid: sc.mid });
            let seq = seq_of(step, b);
            s.launch(k.d_route, (tn, 1), 32, &RouteArgs { logits: sc.logits, bias: blk.bias, x: sc.xa, table: self.table + (b * EXPERTS * 4) as Ptr, route: sc.route, mail: p(self.mails) + (b * VT * MAIL) as Ptr, seq, batch: tn });
            let f = FfnArgs { arena: self.arena, route: sc.route, x: sc.xa, y: sc.y1, w: blk.shared[1].w, mid: sc.mid, u: sc.u, slot: SLOT as i64, kind: blk.kind.number(), t: n as i32 };
            s.launch(k.d_ffn1, (tn * (KX * XM / 2) as u32, 1), 160, &f);
            s.launch(k.d_ffn2, (tn * ((KX + 1) * H / 16) as u32, 1), 288, &FfnArgs { x: sc.y1, y: sc.part, ..f });
            s.launch(k.d_merge, (tn, 1), 256, &MergeArgs { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (b * 64) as Ptr, cpu: p(self.replies) + (b * VT * XO * 4) as Ptr, u: sc.u, seq, pad: 0 });
        }
        let _ = end;
        self.half(how, n, &Half { func: 0, scale: 0, base: 0, norm: m.norm });
    }
    /// Attention of layer `b` for the `n` tokens whose inputs are in sc.xa; the result goes to sc.u.
    fn attention(&self, blk: &Block, b: usize, pos: usize, n: usize, chosen: &mut (Ptr, Ptr)) {
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (i, tn, end) = (n - 1, n as u32, pos + n);
        let (turns, stride) = (self.m.turns[(b >= SOURCES[0].0) as usize], blk.stride as i32);
        let [a, more] = blk.first;
        s.launch(kt.d_in[i], (groups(a.n as usize, 4) + groups(more.n as usize, 4), 1), 160, &InArgs { a, b: more, x: sc.xa, y: sc.y, stride, pad: 0 });
        let own = blk.source.map(|x| (x, blk.keys.unwrap()));
        let div = blk.keys.map_or(1, |i| SOURCES[i].1);
        let win = self.window(b);
        s.launch(k.d_prep, (tn, 1), 256, &PrepArgs { y: sc.y, qn: blk.qn, kn: blk.kn, turns, qr: sc.qr, win, pairs: own.filter(|_| div == 2).map_or(0, |o| self.pairs_of(o.1)), pos: pos as i32, stride, ratio: div as i32, pad: 0 });
        if let Some((x, src)) = own {
            let first = pos / div; // the keys that these tokens complete
            if end / div > first { s.launch(k.d_latent, ((end / div - first) as u32, 1), 256, &LatentArgs { y: sc.y, pairs: self.pairs_of(src.min(2)), norm: x.norm, find: x.find, fnorm: x.fnorm, turns, end: self.kv_end, src: src as i32, first: first as i32, pos: pos as i32, stride }); }
        }
        let [a, more] = blk.query;
        s.launch(kt.d_qb[i], (groups(a.n as usize, 16) + groups(more.n as usize, 16), 1), 160, &InArgs { a, b: more, x: sc.qr, y: sc.q, stride: QS as i32, pad: 0 });
        let src = blk.keys.map_or(-1, |i| i as i32);
        let keys = if src < 0 { 0 } else { end / div };
        if blk.finds {
            *chosen = (0, 0);
            if keys > PICKS {
                let later = b > OFFERS;
                let row = if later { keys.min(OFFER) } else { keys }.next_multiple_of(8);
                s.launch(k.d_find_q, (tn, 1), 256, &FindArgs { q: sc.q + (64 * HD * 4) as Ptr, w: sc.y + ((blk.stride - 32) * 4) as Ptr, turns, out: sc.fq, pos: pos as i32, stride: QS as i32, wstride: stride, pad: 0 });
                let a = ScoreArgs { end: self.kv_end, q: sc.fq, blocks: if later { sc.blocks } else { 0 }, score: sc.score, src, n0: pos as i32 + 1, div: div as i32, stride: row as i32 };
                s.launch(k.d_score, (groups(row, 256), tn), 64, &a);
                // among more blocks than there is room for, every row is full
                let (n0, inc, level) = if later && keys > OFFER { (OFFER, 0, 1) } else { (pos + 1, 1, div) };
                let t = Top { v: sc.score, hist: 0, meta: 0, cnt: 0, out: sc.picks, stride: row as i32, n0: n0 as i32, inc, level: level as i32 };
                s.launch(k.k_row, (tn, 1), 256, &t);
                *chosen = (sc.picks, a.blocks);
                if b == OFFERS {
                    let nb = row / 8;
                    s.launch(k.d_blocks, (groups(nb, 256), tn), 256, &ScoreArgs { blocks: sc.bscore, ..a });
                    s.launch(k.b_row, (tn, 1), 256, &Top { v: sc.bscore, out: sc.blocks, stride: nb as i32, n0: pos as i32 + 8, inc: 1, level: 8, ..t });
                }
            }
        }
        s.launch(k.d_attn, (16, tn), 160, &AttnArgs { q: sc.q, win, end: self.kv_end, list: if src < 0 { 0 } else { chosen.0 }, blocks: if src < 0 { 0 } else { chosen.1 }, sink: blk.sinks, turns, o: sc.o, src, pos: pos as i32, n0: pos as i32 + 1, div: div as i32, stride: QS as i32, pad: 0 });
        s.launch(kt.d_outa[i], (groups(blk.outa.n, 4), 1), 128, &MulArgs { w: blk.outa.w, x: sc.o, y: sc.oa, n: blk.outa.n as i32, stride: blk.outa.n as i32 });
        self.gemv(&blk.outb, sc.oa, sc.u, n);
    }
    fn draft(&mut self, _: u32, _: usize) -> (Ptr, Vec<(u32, f32)>) { unreachable!() }
    fn draft_catch_up(&mut self, _: u32) {}
    fn prompt_pairs(&mut self, _: &[u32], _: usize, _: usize) {}
    fn profile_decode(&mut self) { println!("no timings of single kernels for this model"); }
    pub fn profile_prefill(&mut self) {}
    pub fn verify_indexer(&self) -> Result<String, String> { Ok("see deepseek-test".into()) }
    fn restored(&self) {}
    fn turned(&mut self) {}
    fn hidden(&self, _: usize) {}
    /// For now a prompt goes the way of the tokens that are written.
    fn chunk(&mut self, ids: &[u32]) {
        let (big, at) = (std::mem::replace(&mut self.sc, self.small), self.tokens.len());
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        self.service(true);
        for c in ids.chunks(VT * 8) {
            for (i, &t) in c.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(t) }; }
            for (i, g) in c.chunks(VT).enumerate() {
                self.now(g);
                self.pass(p(self.h_ids) + (i * VT * 4) as Ptr, self.tokens.len(), g.len(), None, false);
                self.main.launch(self.k.d_copy, (groups(g.len() * H * 4, 4096), 1), 256, &Cp { dst: big.xa + ((self.tokens.len() - at) * H * 4) as Ptr, src: self.small.xa });
                self.tokens.extend_from_slice(g);
            }
            self.main.sync();
        }
        self.wait_service();
        self.service(false);
        self.tokens.truncate(at);
        self.sc = big;
    }
}
