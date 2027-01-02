// Hy4.1 flash on the GPU: its kernels, buffers, attention, indexer, Engram and expert launches.
// Part of the shared engine (src/engine.rs); see mod.rs.
use super::draft;
use super::model::{self, Ffn, Model, OutHead};
use super::table::Table as EngramTable;
use crate::gguf;
use crate::mem::Vram;
use crate::rows::Batch as Fetched;
use std::cell::{Cell, RefCell};

pub const NEAR_BYTES: usize = ENGRAM_MODULES * ENGRAM_COLS * ENGRAM_ROW;
pub const ROWS_PER_TOKEN: usize = ENGRAM_MODULES * ENGRAM_COLS;
pub const LOOKAHEAD: usize = 32;
/// Decode verification pass width and the kernel argument arrays' token limit.
pub const VT: usize = 16;
/// Prompt tokens processed in one chunked pass, so each expert weight is read for many tokens.
pub const PVT: usize = 128;
pub type NearWords = [Option<u32>; ENGRAM_NGRAM];

const IMG: u32 = crate::tok::hy4::IMAGE_PAD;
const MOE: usize = MOE_COUNT;
const XI: usize = LATENT;
const XO: usize = LATENT;
const XM: usize = M;
const LOGITS: usize = 262144;
const AHEAD_TOKENS: usize = usize::MAX;
/// Behind the table of experts: for every layer how much its router's values usually differ from the guess, the guessed values of two
/// layers in turns.
const FORESEEN: usize = MOE * EXPERTS * 4 + 2 * VT * EXPERTS * 4;
const WARM: usize = 2 * KX; // experts of the next layer that come into the processor's caches ahead of time, at most
const WARMED: f32 = 0.74;
/// Microseconds from the choice of a token's experts until the card can take one over PCIe. Here the same launch calculates those in VRAM first.
const BEGIN: f32 = 60.0;
const TURNS: bool = true; // the threads calculate all experts of a layer in turns: some come from RAM, others from the caches
const HINT: usize = 6400; // where in a mail the guess at the next layer's experts is
const SSD_CHUNK: usize = 2048; // the longest chunk of a prompt if some experts stay on the SSD
const LONG_CHUNK: usize = 16384; // larger ones were not tried
const MAX_PARTS: usize = 40;
const FULL_PARTS: usize = 0; // see `gpu_only`
const RING_DIV: usize = 32; // tokens per extra staging-ring part, see `lent`
fn prompt_c(t: usize, chunk: usize) -> usize { t.min(chunk) }
const ABATCH: usize = 128;
/// Prompt tokens of one attention slice; attention-half buffers are sized for a slice, the FFN half runs on the whole chunk.
const ASLICE: usize = 1024;
const TOPN: usize = 2048;
const PICKS: usize = 512;
const OFFER: usize = 16384;
const SHARES: bool = true; // the GPU helps with experts that are not in VRAM
const DRAFT_WORTH: f32 = 0.5;
const DRAFT_LEAVES: bool = false;
const DRAFTS: usize = 15;
/// Query rows the DFly scratch buffers hold (slots, anchor included in the target pass).
const DFLY_QMAX: usize = 16;
const PACE: [(f32, f32); 2] = [(1.0, 35.0), (2.0, 50.0)];
const SLOW: f32 = 400.0;
const RING: usize = VT + 1;
const FEW_STATES: usize = RING;
const ROOMY: usize = 0;
const ONE_STATE: bool = true;
const SHOWN: usize = H * 4;
const STATE: usize = 8;
const XT: (usize, u32) = (128, 192);
const XG: (u32, u32) = ((XM / 32) as u32, (LATENT / 64) as u32);
const LAT_F32: bool = true;
const MAIL: usize = 8192;
const ROUTE: usize = 4 + KX * 12;
/// What a chat leaves behind in KV_POS positions, from the lowest address of its block on: the latent keys of all layers and of the guesser that
/// some files have, then the indexer's rows of the sparse layers and the guesser, then their pooled keys. Window layers look back 512 tokens only,
/// but theirs stay too: a chat can go on from any earlier place.
const KV_BLOCK: usize = (BLOCKS + 1) * KV_POS * KV_BYTES + (SPARSE_LAYERS + 1) * (KV_POS * IDX_BYTES + POOL_POS * POOL_BYTES);
const POOL_POS: usize = KV_POS / KPOOL;
const POOL_BYTES: usize = INDEXER_KEY * 4;
/// Row `i` of a part that begins at `base` in the first block and has `per` rows of `bytes` in each.
fn row_at(base: Ptr, i: usize, per: usize, bytes: usize) -> Ptr { base - (i / per * KV_BLOCK) as Ptr + (i % per * bytes) as Ptr }
const KV_IDX_BLOCK: usize = 0;
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::F16 { Ok(KV_BLOCK) } else { Err(format!("--kv {}: Hy4 keeps its latent KV and indexer caches in f16 only", kv.name())) } }
fn kv_kv_block(_: Kv) -> usize { 0 }
fn kv_kv_layer(_: Kv) -> usize { 0 }
fn kv_stage_layer(_: Kv) -> usize { 0 }
struct SpillKernels;
impl SpillKernels { fn new(_: &Module) -> SpillKernels { SpillKernels } }
fn touch(m: &Model, e: usize, p: usize, j: usize) { maths::touch(m.weights(e).kind, p, j) }

kernels! {
    d_table d_token d_copy p_send d_flag d_stamp s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit m_sum m_pick
    d_rms_norm d_q8 p_q8 p_q8_wmma d_rope p_rope d_add d_ihc_pre d_ihc_post d_ihc_head d_sandwich p_sandwich
    d_q8_glu p_q8_glu p_q8_glu_up_wmma p_q8_glu_wmma d_routed_up d_routed_down d_f32_rows p_f32_rows p_f32_rows_wmma d_gate_mul
    d_absorb_q p_absorb_q p_absorb_q_wmma d_mla_kv d_attn_swa d_attn_swa_ref p_attn_swa p_attn_swa_wide p_attn_swa_64 p_swa_tiles d_attn_sparse p_attn_sparse p_attn_sparse_wide p_attn_v_wmma
    d_indexer_store p_indexer_store d_indexer_pool d_pool_norm d_indexer_weights p_indexer_weights d_indexer_score p_indexer_score d_indexer_topk
    d_put4 d_embed p_embed d_engram_norm d_engram_kv d_engram_delta d_head_bf16 p_head_bf16 p_kv_store
    d_route_shared d_route_share d_look d_experts_shared1 d_experts_shared2 d_merge_shared
    p_route_shared p_half p_groups_s1 p_groups_s2 p_groups_s1_wmma p_groups_s1_any_wmma p_groups_s2_wmma p_groups_s2_any_wmma p_groups_s1_tight_wmma p_groups_s2_tight_wmma p_merge_shared
    d_embed_any p_any p_any_glu d_head_any p_head_any
    p_absorb_q_any p_attn_swa_any p_attn_sparse_any
    d_experts_shared1_any d_experts_shared2_any p_groups_s1_any p_groups_s2_any
    d_front d_front_2 d_front_3 d_front_4 d_guess_3 p_dfly_attn p_dfly_attn_any d_draft_embed d_dfly_fuse d_dfly_take d_dfly_conf
}

struct Batched;
impl Batched { fn new(_: &Module) -> Batched { Batched } }

/// VRAM scratch. All buffers and the per-chat context caches live in Vram from startup.
#[derive(Clone, Copy, Default, PartialEq)]
struct Scratch {
    // shared engine fields
    hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr, list: Ptr, groups: Ptr, tasks: Ptr, xa: Ptr, lat: Ptr,
    // caches and constants
    ctx: usize, turns_sparse: Ptr, turns_swa: Ptr,
    // model buffers
    st: Ptr, cur: Ptr, cur2: Ptr, xn: Ptr, mix1: Ptr, mix2: Ptr,
    qr_raw: Ptr, qr: Ptr, qraw: Ptr, qcur: Ptr, kvraw: Ptr,
    attn_lat: Ptr, gate_logits: Ptr, attn_out: Ptr,
    ffn_mid: Ptr, ffn_out: Ptr, shared_mid: Ptr,
    latf: Ptr, /// the same as f16, for the experts of a prompt
    lat16: Ptr, lat_out: Ptr, routed_full: Ptr, shared_out: Ptr,
    route_logits: Ptr, route: Ptr, cur_h: Ptr,
    eng_norm: Ptr, eng_kv: Ptr, valid: Ptr, eng_rows: Ptr, embed_ids: Ptr,
    idx_ik_raw: Ptr, idx_ik: Ptr, idx_q: Ptr, idx_w: Ptr,
    pool_raw: Ptr, pool_cells: Ptr, pool_mask: Ptr, pool_pos: Ptr,
    tail: Ptr, scores: Ptr, selected: Ptr, kv_chunk: Ptr, chunk_pos: Ptr, chunk_start: Ptr, pic_buf: Ptr, swa_work: Ptr,
    expert_mid: Ptr, expert_out: Ptr, part: Ptr,
    // DFly2.1 drafter: target indexer snapshots and the drafter's own small working set
    snap: Ptr,
    dl_h: Ptr, dl_xn: Ptr, dl_qr_raw: Ptr, dl_qr: Ptr, dl_qraw: Ptr, dl_qcur: Ptr, dl_kvraw: Ptr, dl_kvchunk: Ptr,
    dl_attn_lat: Ptr, dl_gate: Ptr, dl_attn_out: Ptr, dl_mid: Ptr, dl_ffn_out: Ptr, dl_out: Ptr,
    dl_fusion: Ptr, dl_fused: Ptr, dl_cnorm: Ptr, dl_corr_mid: Ptr, dl_corr_low: Ptr, dl_delta: Ptr, dl_embed: Ptr,
    dl_ids: Ptr, dl_prev_tok: Ptr, dl_toks: Ptr, dl_conf: Ptr,
    n_hid: Ptr,
    /// The layers' table for the merged launches, and where their threads meet, see front.rs.
    front: Ptr, meet: Ptr,
    /// What each wave gave for a tile of an expert, then how many waves are done with each.
    expert_sums: Ptr,
    /// Bytes of a token's rows of the word table.
    near: usize,
}
impl Scratch {
    fn fixed(_: &mut Vram, m: &Model) -> Scratch { Scratch { near: m.rows.row() * ROWS_PER_TOKEN, ..Scratch::default() } }
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        let init = ctx != 0;
        let n = if init { VT } else { c.max(1) };
        let a = if init { VT } else { c.max(1).min(ASLICE) };
        let g = |get: &mut dyn FnMut(usize) -> Ptr, words: usize| get(words * 4);
        let max_pool = ctx.div_ceil(KPOOL).max(1) + 1;
        let (turns_sparse, turns_swa, pool_cells, pool_mask, pool_pos, pool_raw, swa_work) = if init {
            let turns_sparse = get(ROPE_TURNS * 8);
            let turns_swa = get(ROPE_TURNS * 8);
            let pool_cells = g(get, max_pool * 4);
            let pool_pos = g(get, POOL_POS * 3);
            let pool_mask = g(get, max_pool);
            let pool_raw = g(get, POOL_POS * INDEXER_KEY);
            let swa_work = g(get, HEADS_SWA * SWA_RING);
            (turns_sparse, turns_swa, pool_cells, pool_mask, pool_pos, pool_raw, swa_work)
        } else {
            (self.turns_sparse, self.turns_swa, self.pool_cells, self.pool_mask, self.pool_pos, self.pool_raw, self.swa_work)
        };
        let maxp = if init { ctx } else { self.ctx }.div_ceil(KPOOL).max(1) + 1;
        let (hist, meta, cnt, red, vocab, token, list, groups, tasks, route, expert_out) = if init {
            (get(ABATCH * 2048 * 4), get(ABATCH * 16), get(ABATCH * 1024), get(VT * 2048), get(VT * LOGITS * 4), get(256),
             get(VT * TOPN * 4), get(1 << 20), get(n * KX * 4 + 4096), get(VT * ROUTE), g(get, VT * KX * LATENT))
        } else {
            (self.hist, self.meta, self.cnt, self.red, self.vocab, self.token, self.list, self.groups, get(n * KX * 4 + 4096), self.route, self.expert_out)
        };
        let latf = g(get, n * LATENT);
        let (snap, dl_h, dl_xn, dl_qr_raw, dl_qr, dl_qraw, dl_qcur, dl_kvraw, dl_kvchunk, dl_attn_lat, dl_gate, dl_attn_out, dl_mid, dl_ffn_out, dl_out, dl_fusion, dl_fused, dl_cnorm, dl_corr_mid, dl_corr_low, dl_delta, dl_embed, dl_ids, dl_prev_tok, dl_toks, dl_conf, n_hid) = if init {
            let q = DFLY_QMAX;
            (get(SPARSE_LAYERS * VT * TOP_K * 4),
             get(q * H * 4), get(q * H * 4), get(q * QR * 4), get(q * QR * 4),
             get(q * HEADS_SPARSE * KEY_MLA * 4), get(q * HEADS_SPARSE * KEY_LEN * 4),
             get(q * KEY_LEN * 4), get(q * KEY_LEN * 2),
             get(q * HEADS_SPARSE * VAL_MLA * 4), get(q * HEADS_SPARSE * VAL_MLA * 4), get(q * H * 4),
             get(q * DENSE_FFN * 4), get(q * H * 4), get(q * H * 4),
             get(2 * H * 4), get(H * 4), get(2 * H * 4), get(H * 4), get(draft::RANK * 4), get(VOCAB * 4), get(H * 4),
             get(q * 4), get(4), get(q * 4), get(q * 4), get(H * 4))
        } else {
            (self.snap, self.dl_h, self.dl_xn, self.dl_qr_raw, self.dl_qr, self.dl_qraw, self.dl_qcur, self.dl_kvraw, self.dl_kvchunk, self.dl_attn_lat, self.dl_gate, self.dl_attn_out, self.dl_mid, self.dl_ffn_out, self.dl_out, self.dl_fusion, self.dl_fused, self.dl_cnorm, self.dl_corr_mid, self.dl_corr_low, self.dl_delta, self.dl_embed, self.dl_ids, self.dl_prev_tok, self.dl_toks, self.dl_conf, self.n_hid)
        };
        // Buffers whose lifetimes do not overlap share one allocation: ffn_io holds attn_out, ffn_out, shared_out, pic_buf and eng_norm; ffn_mid uses part; expert_mid and part use the attention buffers.
        // Attention-half buffers hold a slice of `a` tokens (ASLICE at most); the FFN half and Engram keep chunk-sized buffers.
        let ffn_io = g(get, n * H);
        let (embed_ids, valid, tail, chunk_pos, chunk_start, eng_rows) = if init {
            let i = get(IN_ROWS + VT * self.near);
            (i, i + IN_VALID as Ptr, i + IN_TAIL as Ptr, i + IN_POS as Ptr, i + IN_START as Ptr, i + IN_ROWS as Ptr)
        } else { (g(get, n), g(get, n * ENGRAM_COLS), g(get, n * KPOOL), g(get, n * 3), g(get, n), get(n * self.near)) };
        // expert_mid holds the first expert kernel's rows as f16 (the second rounded them to f16 on load anyway): half a word each.
        let attn_region = g(get, (a * (HEADS_SWA * KEY_LEN + HEADS_SWA * VAL_MLA)).max(n * KX * (M / 2 + LATENT)));
        let qcur = attn_region;
        let attn_lat = attn_region + (a * HEADS_SWA * KEY_LEN * 4) as Ptr;
        let qraw = g(get, a * HEADS_SWA * KEY_MLA);
        let expert_mid = attn_region;
        let part = attn_region + (n * KX * M * 2) as Ptr;
        let s = Scratch {
            hist, meta, cnt, red, vocab, token, list, groups, tasks, xa: g(get, n * H), lat: latf,
            ctx: if init { ctx } else { self.ctx }, turns_sparse, turns_swa,
            st: g(get, n * 4 * H), cur: g(get, n * H), cur2: g(get, n * H), xn: g(get, n * H),
            mix1: g(get, n * 8), mix2: g(get, n * 8),
            qr_raw: g(get, a * QR), qr: g(get, a * QR), qraw, qcur, kvraw: g(get, a * KEY_LEN),
            attn_lat, gate_logits: g(get, a * HEADS_SWA * VAL_MLA), attn_out: ffn_io,
            ffn_mid: part, ffn_out: ffn_io, shared_mid: g(get, n * M),
            latf, lat16: g(get, n * LATENT / 2), lat_out: g(get, n * LATENT), routed_full: g(get, n * H), shared_out: ffn_io,
            route_logits: g(get, n * EXPERTS), route, cur_h: g(get, n * H),
            eng_norm: ffn_io, eng_kv: g(get, n * 5 * H), valid, eng_rows, embed_ids,
            idx_ik_raw: g(get, a * INDEXER_KEY), idx_ik: g(get, a * INDEXER_KEY), idx_q: g(get, a * INDEXER_HEADS * INDEXER_KEY), idx_w: g(get, a * INDEXER_HEADS),
            pool_raw, pool_cells, pool_mask, pool_pos,
            tail, scores: g(get, maxp * a), selected: g(get, a * TOP_K), kv_chunk: get(a * KEY_LEN * 2), chunk_pos, chunk_start,
            pic_buf: ffn_io, swa_work,
            expert_mid, expert_out, part,
            snap, dl_h, dl_xn, dl_qr_raw, dl_qr, dl_qraw, dl_qcur, dl_kvraw, dl_kvchunk, dl_attn_lat, dl_gate, dl_attn_out, dl_mid, dl_ffn_out, dl_out, dl_fusion, dl_fused, dl_cnorm, dl_corr_mid, dl_corr_low, dl_delta, dl_embed, dl_ids, dl_prev_tok, dl_toks, dl_conf, n_hid, near: self.near,
            front: if init { get((BLOCKS + 1 + draft::LAYERS + 1) * std::mem::size_of::<FrontLayer>()) } else { self.front }, meet: if init { get(CREW_RING * CREW_WORDS * 4) } else { self.meet },
            expert_sums: if init { get(EXPERT_SUMS + MOST_TOKENS * KX * XM / 32 * 2 * 4) } else { self.expert_sums },
            ..Scratch::default()
        };
        if init {
            let strm = Stream::new();
            let ts = rope_turns(model::ROPE_BASE);
            let tw = rope_turns(model::ROPE_BASE_SWA);
            strm.copy_h2d(turns_sparse, ts.as_ptr() as _, ts.len() * 8);
            strm.copy_h2d(turns_swa, tw.as_ptr() as _, tw.len() * 8);
            let cells: Vec<u32> = (0..max_pool).flat_map(|p| { let b = (p * KPOOL) as u32; [b, b + 1, b + 2, b + 3] }).collect();
            strm.copy_h2d(pool_cells, cells.as_ptr() as _, cells.len() * 4);
            strm.zero(pool_pos, POOL_POS * 3 * 4);
            strm.zero(pool_mask, max_pool);
            strm.sync();
        }
        s
    }
    fn size(self, c: usize) -> usize {
        let mut at = 0usize;
        self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0);
        at
    }
}
/// What a pass of a few tokens gets from the processor lies together, so that one copy brings it: the token ids, which rows of the word table
/// count, the cells of the last pool, positions, where windows begin, and the rows themselves, which come a little later.
const IN_VALID: usize = VT * 4;
const IN_TAIL: usize = IN_VALID + VT * ENGRAM_COLS * 4;
const IN_POS: usize = IN_TAIL + VT * KPOOL * 4;
const IN_START: usize = IN_POS + VT * 12;
const IN_ROWS: usize = (IN_START + VT * 4).next_multiple_of(1024);
/// Rows of the Engram table for the next pass or chunk, fetched while the GPU works on the current one.
const NEAR: usize = 32; // passes whose rows may be queued at once
/// The rows of a prompt chunk come in the order in which the layers with a table need them, one module after the other: the card waits for the
/// first quarter only, and the others arrive while it calculates.
type Modules = [Arc<Fetched>; ENGRAM_MODULES];
struct Asked { pos: usize, n: usize, job: std::thread::JoinHandle<Modules> }
struct Near {
    ring: usize,                         // page-locked: the inputs of the last NEAR token passes, see IN_ROWS
    each: usize,                         // bytes of one of them
    big: [usize; 2],                     // page-locked: rows of two prompt chunks, in turns
    asked: [Option<Asked>; 2],           // what is on its way into them
    here: Option<(Modules, usize)>,      // the rows of the chunk that is being read, and where they arrive
    turn: usize,
    soon: Vec<(NearWords, Arc<Fetched>)>, // token triples whose rows are cached or on their way
    now: RefCell<Vec<u32>>,              // the token ids of the next pass
    next: Vec<u32>,                      // the tokens after the chunk that comes
    all: bool,                           // the results of all its tokens are wanted
    after: usize,                        // how many tokens the next block's experts get
    was: Vec<u32>,                       // the tokens the chunk rows on their way are for
    pending: Option<(Vec<u32>, Vec<u32>, Vec<[f32; ENGRAM_COLS]>)>, // next chunk's tokens, row ids and valid flags
    crew: Crew,
    told: usize,                         // page-locked: what the guesser says, DFLY_QMAX tokens and how sure it is of each
}
unsafe impl Send for Near {}
impl Near {
    fn new(m: &Model, chunk: usize) -> Near {
        let slots = chunk.max(VT);
        let bytes = m.rows.row() * ROWS_PER_TOKEN;
        let each = (IN_ROWS + VT * bytes).next_multiple_of(4096);
        let (ring, b0, b1) = (hip::host_alloc(NEAR * each, true) as usize, hip::host_alloc(slots * bytes, true) as usize, hip::host_alloc(slots * bytes, true) as usize);
        Near { ring, each, big: [b0, b1], asked: [None, None], here: None, turn: 0, soon: Vec::new(), now: RefCell::new(vec![]), next: Vec::new(), all: true, after: 0, was: Vec::new(), pending: None, crew: Crew::default(), told: hip::host_alloc(2 * DFLY_QMAX * 4, true) as usize }
    }
}
impl Drop for Near {
    fn drop(&mut self) {
        hip::host_free(self.ring as *mut u8);
        hip::host_free(self.big[0] as *mut u8);
        hip::host_free(self.big[1] as *mut u8);
        hip::host_free(self.told as *mut u8);
    }
}

/// How many of a chat's pooled keys are made: of each sparse layer, and of the guesser that some files have.
#[derive(Default)]
struct Own { pool_filled: RefCell<[usize; SPARSE_LAYERS]>, n_pool_filled: Cell<usize> }
impl Own { fn new(_: &mut Vram) -> Own { Own::default() } }
impl Engine {
    fn swap_own(&mut self, _: &mut Own) {}
    fn clear_pools(&self) { self.chats[self.cur].own.pool_filled.borrow_mut().fill(0); self.chats[self.cur].own.n_pool_filled.set(0); }
    fn past(&self, _: &Own) -> Ptr { 0 }
    /// Only the merged launches take tokens of several chats.
    fn shares(&self) -> usize { if self.front_ready() { MOST_TOKENS } else { 0 } }
    fn step_by_step(&self) -> bool { true }
    fn for_draft(&self) -> Ptr { self.sc.xa }
    /// These tokens probably follow: their rows are fetched already.
    fn soon(&mut self, more: &[u32]) {
        if more.is_empty() { return; }
        let w = self.near_words(more, (self.tokens.len() + more.len() - 1) as isize);
        let _ = self.ask_token(w);
    }
    fn ask_token(&mut self, w: NearWords) -> Arc<Fetched> {
        if let Some(x) = self.near.soon.iter().find(|x| x.0 == w) { return x.1.clone(); }
        let (ids, _) = row_ids(&self.m.table, w);
        let b = self.m.rows.fetch(&ids, None);
        self.near.soon.push((w, b.clone()));
        b
    }
    fn now_too(&mut self, ids: &[u32]) {
        for i in 0..ids.len() {
            let w = self.near_words(ids, (self.tokens.len() + i) as isize);
            self.near.now.borrow_mut().push(ids[i]);
            let _ = self.ask_token(w);
        }
    }
    fn near_over(&mut self) { let n = self.near.soon.len(); if n > 24 { self.near.soon.drain(..n - 12); } }
    fn near_next(&mut self, ids: &[u32], more: Option<usize>) {
        self.near.next = ids[..ids.len().min(self.opt.chunk)].to_vec();
        self.near.all = more.is_none() || matches!(self.m.draft, Some(draft::Drafter::Nextn(_))); // that guesser reads what comes out at the end
    }
    /// From which token on a chunk of `n` goes all the way through the last block. What comes out of it is only needed for the token after a prompt,
    /// which a pass of its own calculates: so the block leaves its keys and no more. But which experts the end of a prompt uses tells which the answer
    /// will need, so the last `ENDING` tokens take part.
    fn whole_from(&self, n: usize) -> usize {
        const ENDING: usize = 2 * ASLICE;
        if self.near.all { 0 } else if self.last_chunk { n.saturating_sub(ENDING).next_multiple_of(ASLICE).min(n) } else { n }
    }
    /// The token at position `i`, from the committed tokens or the given future tokens.
    fn near_word(&self, more: &[u32], i: isize) -> Option<u32> {
        if i < 0 { return None; }
        let i = i as usize;
        if i < self.tokens.len() { Some(self.tokens[i]) } else { more.get(i - self.tokens.len()).copied() }
    }
    /// The current token and the two before it at position `i`.
    fn near_words(&self, more: &[u32], i: isize) -> NearWords { [self.near_word(more, i), self.near_word(more, i - 1), self.near_word(more, i - 2)] }
    /// Begins to fetch the rows `ids` of the chunk `toks` at position `pos`, into the next chunk buffer.
    fn near_ask_ids(&mut self, pos: usize, toks: &[u32], ids: &[u32]) {
        let n = ids.len() / ROWS_PER_TOKEN;
        if n == 0 { return; }
        self.near.turn ^= 1;
        let i = self.near.turn;
        if let Some(a) = self.near.asked[i].take() { for b in &a.job.join().expect("row fetch thread panicked") { b.wait(); } }
        let (m, to, flat) = (self.m.clone(), self.near.big[i], ids.to_vec());
        let job = std::thread::spawn(move || std::array::from_fn(|module| {
            let own: Vec<u32> = flat.chunks_exact(ROWS_PER_TOKEN).flat_map(|t| &t[module * ENGRAM_COLS..(module + 1) * ENGRAM_COLS]).copied().collect();
            m.rows.fetch(&own, Some((to + module * n * ENGRAM_COLS * m.rows.row()) as *mut u8))
        }));
        self.near.asked[i] = Some(Asked { pos, n, job });
        self.near.was = toks.to_vec();
    }
    /// Before a prompt chunk: its rows are on their way, from the ids computed once for the chunk.
    fn near_chunk_ids(&mut self, toks: &[u32], pos: usize, ids: &[u32]) {
        let i = self.near.turn;
        if self.near.asked[i].as_ref().is_some_and(|a| a.pos == pos && a.n >= toks.len()) && self.near.was == toks { return; }
        self.near_ask_ids(pos, toks, ids);
    }
    /// Takes over the rows of the prompt chunk `toks`, which may still be on their way, and asks for those of the next one (its tokens, row ids and
    /// valid flags).
    fn near_begin(&mut self, pos: usize, toks: &[u32], next: Option<(Vec<u32>, Vec<u32>, Vec<[f32; ENGRAM_COLS]>)>) {
        let i = self.near.turn;
        let a = self.near.asked[i].take().expect("rows asked for before the chunk");
        assert_eq!(a.n, toks.len());
        self.near.here = Some((a.job.join().expect("row fetch thread panicked"), self.near.big[i]));
        if let Some((toks_next, ids, valids)) = next {
            self.near_ask_ids(pos + toks.len(), &toks_next, &ids);
            self.near.pending = Some((toks_next, ids, valids));
        }
    }
    /// Waits for a module's rows of a chunk of `n` tokens and sends them to the card; where they are there.
    fn near_module(&self, module: usize, n: usize) -> Ptr {
        let (all, from) = self.near.here.as_ref().expect("the chunk's rows were asked for");
        let bytes = n * ENGRAM_COLS * self.m.rows.row();
        self.flush(); // the card goes on meanwhile
        all[module].wait();
        let to = self.sc.eng_rows + (module * bytes) as Ptr;
        self.main.copy_h2d(to, (from + module * bytes) as *const u8, bytes);
        to
    }
    /// The page-locked place for the inputs of the token pass that is being queued.
    fn inputs(&self) -> usize { self.near.ring + (self.step as usize % NEAR) * self.near.each }
    /// Waits for the rows of a token pass and sends them to the card.
    fn near_pass(&self, nears: &[NearWords], n: usize) {
        assert!(n <= VT);
        let bytes = self.sc.near;
        let to = self.inputs() + IN_ROWS;
        for i in 0..n {
            let b = &self.near.soon.iter().find(|x| x.0 == nears[i]).expect("rows asked for in now").1;
            let own = b.own();
            assert_eq!(own.len(), bytes);
            unsafe { std::ptr::copy_nonoverlapping(own.as_ptr(), (to + i * bytes) as *mut u8, bytes) };
        }
        self.to_card(self.sc.eng_rows, to, n * bytes);
    }
    /// Copies page-locked RAM to the card with a kernel, which does not hold up the queue as the driver's own copies do; whole KiB.
    fn to_card(&self, dst: Ptr, src: usize, n: usize) { #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr } self.main.launch(self.k.d_copy, (groups(n, 4096), 1), 256, &Cp { dst, src: p(src as *mut u8) }); }
    fn complete(&self) -> bool { true }
    fn inputs_sent(&self) -> bool { false }
    fn inside(&self, _: usize) -> Option<(usize, Ptr)> { None }
    fn tokens_after(&self, _: usize) -> usize { self.near.after }
    /// Tokens of a chunk from position `now` on, at most `t`: only Gemma must not cut a picture.
    fn uncut(&self, _: usize, t: usize) -> usize { t }
    /// For checks: makes the chat's context hold no numbers. Hy4 has no recurrent state: f16 NaN goes into the last written row
    /// of every sliding-window layer's cache, which the next pass reads.
    fn poison(&mut self) {
        let pos = self.tokens.len().saturating_sub(1);
        let bad = vec![0x7E00u16; KEY_LEN]; // f16 NaN
        for b in (0..BLOCKS).filter(|&b| !model::is_sparse(b)) {
            let at = row_at(self.kv_base(b), pos, KV_POS, KV_BYTES);
            self.main.copy_h2d(at, bad.as_ptr() as _, KV_BYTES);
        }
        self.main.sync();
    }
    fn prompt_pairs(&mut self, ids: &[u32], at: usize, t: usize) {
        let m = self.m.clone();
        let Some(draft::Drafter::Nextn(nx)) = m.draft.as_ref() else { return; };
        if t == 0 { return; }
        self.hidden(t);
        let final_chunk = at + t == ids.len();
        let pairs = if final_chunk { t - 1 } else { t };
        let mut done = 0usize;
        while done < pairs {
            let n = (pairs - done).min(DFLY_QMAX);
            for j in 0..n {
                let i = done + j;
                let next = if i + 1 < t { ids[at + i + 1] } else { ids[at + t] };
                unsafe { *self.h_ids.add(j) = next; }
            }
            let at_pos = self.pairs;
            let hs = self.sc.xa + (done * H * 4) as Ptr;
            let pos = self.sc.chunk_pos + (done * 3 * 4) as Ptr;
            self.nextn_cache_pairs(nx, p(self.h_ids), hs, pos, n, at_pos);
            self.pairs += n;
            done += n;
        }
        if final_chunk {
            #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
            let src = self.sc.xa + ((t - 1) * H * 4) as Ptr;
            self.main.launch(self.k.d_copy, (groups(H * 4, 4096), 1), 256, &Cp { dst: self.small.xa, src });
            let src_pos = self.sc.chunk_pos + ((t - 1) * 3 * 4) as Ptr;
            self.main.copy_d2d(self.small.chunk_pos, src_pos, 12);
            (self.last_h, self.last_n) = (self.small.xa, 1);
        }
    }
    /// Times every decode kernel of one token: many launches back to back, so launch and barrier overhead is included once each.
    fn profile_decode(&mut self) {
        self.sc = self.small;
        let m = self.m.clone();
        let (k, s, sc) = (self.k, self.main, self.sc);
        let (dense_b, spa_b, swa_b) = (&m.blocks[0], &m.blocks[1], &m.blocks[2]);
        let att = &spa_b.attn;
        let ix = att.indexer.as_ref().expect("sparse block has an indexer");
        let eng = spa_b.engram.as_ref().expect("block 1 looks up the Engram table");
        let sw = &swa_b.attn;
        let moe = match &swa_b.ffn { Ffn::Moe(q) => q, _ => unreachable!("block 2 is a MoE block") };
        let (dg, du, dd) = match &dense_b.ffn { Ffn::Dense { gate, up, down } => (gate, up, down), _ => unreachable!("block 0 is dense") };
        let mi = 0usize;
        let (kind, any) = (model::Model::kernel_kind(m.kinds[mi]), model::Model::is_any_kind(m.kinds[mi]));
        let mrope = (m.rope_sections || !self.pictures.is_empty()) as i32;
        let ctx = sc.ctx;
        let at = 2048.min(ctx.saturating_sub(1));
        let max_sel = at / KPOOL;
        let max_pool = ctx.div_ceil(KPOOL).max(1) + 1;
        let (swa_base, spa_base, idx_base) = (self.kv_base(2), self.kv_base(1), self.idx_base(sparse_index(1).unwrap()));
        let (turns_s, turns_w) = (sc.turns_sparse, sc.turns_swa);
        let mail = self.mails as Ptr + (mi * VT * MAIL) as Ptr;
        let table = self.table + (mi * EXPERTS * 4) as Ptr;
        let share = self.share;
        let ram = share.map_or(0, |h| h.ram);
        let row_bytes = m.rows.row();
        let near_bytes = row_bytes * ROWS_PER_TOKEN;
        let engram_kind = m.table_ty as i32;
        { let pos = vec![0i32; VT * 3]; s.copy_h2d(sc.chunk_pos, pos.as_ptr() as _, pos.len() * 4); let z = vec![0f32; VT * 16]; s.copy_h2d(sc.valid, z.as_ptr() as _, z.len() * 4); s.zero(sc.lat, VT * LATENT * 4); s.zero(sc.xn, VT * H * 4); s.zero(sc.latf, VT * LATENT * 4); s.sync(); }
        let mut total = 0.0f64;
        let mut t = |name: &str, per_token: f64, bytes: usize, f: &dyn Fn()| {
            let reps = 300;
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..reps { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            total += us * per_token;
            println!("{name:32} {us:8.1} us x {per_token:5.1} = {:7.0} us  {:5.0} GB/s", us * per_token, bytes as f64 / us / 1000.0);
        };
        // Engram lookup (blocks 1, 11, 21, 31)
        t("engram norm", 4.0, 0, &|| s.launch(k.d_engram_norm, (1, 1), 256, &EngramNormArgs { rows: sc.eng_rows, norm: eng.lookup_norm, valid: sc.valid, y: sc.eng_norm, t: 1, row_stride: near_bytes as i32, row_bytes: row_bytes as i32, kind: engram_kind }));
        t("engram kv (d_q8 or p_any)", 4.0, eng.kv.bytes(), &|| if eng.kv.fmt == 0 {
            s.launch(k.d_q8, (eng.kv.n.div_ceil(8) as u32, 1), 256, &Q8Args { w: eng.kv.w, s: eng.kv.s, x: sc.eng_norm, y: sc.eng_kv, k: eng.kv.k as i32, rows: eng.kv.n as i32, scale: 1.0, bias: eng.kv_b });
        } else {
            s.launch(k.p_any, (eng.kv.n.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: eng.kv.w, x: sc.eng_norm, y: sc.eng_kv, bias: eng.kv_b, fmt: eng.kv.fmt, k: eng.kv.k as i32, rows: eng.kv.n as i32, t: 1, stride: eng.kv.n as i32, scale: 1.0 });
        });
        t("engram delta", 4.0, 0, &|| s.launch(k.d_engram_delta, (1, 1), 256, &EngramDeltaArgs { st: sc.st, kv: sc.eng_kv, gate: eng.gate, pre_gamma: eng.pre_gamma, hc_scale: eng.hc_scale, valid: sc.valid, t: 1 }));
        // hyper-connections and norms
        t("ihc_pre", 84.0, 0, &|| s.launch(k.d_ihc_pre, (1, 1), 256, &IhcPreArgs { h: sc.st, f: swa_b.hc_attn.func, scale: swa_b.hc_attn.scale, base: swa_b.hc_attn.base, cur: sc.cur, mix: sc.mix1, n: H as i32, t: 1 }));
        t("rms_norm (H)", 84.0, 0, &|| s.launch(k.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.cur, w: sw.norm, y: sc.xn, n: H as i32, rows: 1, eps: NORM_EPS as f32 }));
        t("rms_norm (QR)", 42.0, 0, &|| s.launch(k.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.qr_raw, w: sw.q_a_norm, y: sc.qr, n: QR as i32, rows: 1, eps: NORM_EPS as f32 }));
        t("rms_norm (128, indexer)", 12.0, 0, &|| s.launch(k.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: 1, eps: NORM_EPS as f32 }));
        // attention projections, decode layout
        t("q_a (d_q8)", 42.0, sw.q_a.bytes(), &|| s.launch(k.d_q8, (QR.div_ceil(8) as u32, 1), 256, &Q8Args { w: sw.q_a.w, s: sw.q_a.s, x: sc.xn, y: sc.qr_raw, k: H as i32, rows: QR as i32, scale: 1.0, bias: 0 }));
        t("q_b SWA (d_q8)", 30.0, sw.q_b.bytes(), &|| s.launch(k.d_q8, ((HEADS_SWA * KEY_MLA).div_ceil(8) as u32, 1), 256, &Q8Args { w: sw.q_b.w, s: sw.q_b.s, x: sc.qr, y: sc.qraw, k: QR as i32, rows: (HEADS_SWA * KEY_MLA) as i32, scale: 1.0, bias: 0 }));
        t("q_b sparse (d_q8)", 12.0, att.q_b.bytes(), &|| s.launch(k.d_q8, ((HEADS_SPARSE * KEY_MLA).div_ceil(8) as u32, 1), 256, &Q8Args { w: att.q_b.w, s: att.q_b.s, x: sc.qr, y: sc.qraw, k: QR as i32, rows: (HEADS_SPARSE * KEY_MLA) as i32, scale: 1.0, bias: 0 }));
        t("p_rope SWA q (64 heads)", 30.0, 0, &|| s.launch(k.p_rope, (1, 1), 32, &PRopeArgs { x: sc.qraw, turns: turns_w, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: HEADS_SWA as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: 1 }));
        t("p_rope sparse q (32 heads)", 12.0, 0, &|| s.launch(k.p_rope, (1, 1), 32, &PRopeArgs { x: sc.qraw, turns: turns_s, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: HEADS_SPARSE as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: 1 }));
        t("p_rope indexer q (16 heads)", 12.0, 0, &|| s.launch(k.p_rope, (1, 1), 32, &PRopeArgs { x: sc.idx_q, turns: turns_s, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope, t: 1 }));
        t("absorb_q SWA", 30.0, sw.k_b.bytes(), &|| if sw.k_b.fmt == 0 {
            s.launch(k.d_absorb_q, ((HEADS_SWA * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: sw.k_b.w, ks: sw.k_b.s, heads: HEADS_SWA as i32 });
        } else {
            s.launch(k.p_absorb_q_any, ((HEADS_SWA * (KVR / 8)) as u32, 1), 256, &PAbsorbAnyArgs { qraw: sc.qraw, qcur: sc.qcur, kw: sw.k_b.w, ks: sw.k_b.s, heads: HEADS_SWA as i32, t: 1, kfmt: sw.k_b.fmt });
        });
        t("absorb_q sparse", 12.0, att.k_b.bytes(), &|| if att.k_b.fmt == 0 {
            s.launch(k.d_absorb_q, ((HEADS_SPARSE * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: HEADS_SPARSE as i32 });
        } else {
            s.launch(k.p_absorb_q_any, ((HEADS_SPARSE * (KVR / 8)) as u32, 1), 256, &PAbsorbAnyArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: HEADS_SPARSE as i32, t: 1, kfmt: att.k_b.fmt });
        });
        t("kv_a_mqa (d_q8)", 42.0, sw.kv_a_mqa.bytes(), &|| s.launch(k.d_q8, (KEY_LEN.div_ceil(8) as u32, 1), 256, &Q8Args { w: sw.kv_a_mqa.w, s: sw.kv_a_mqa.s, x: sc.xn, y: sc.kvraw, k: H as i32, rows: KEY_LEN as i32, scale: 1.0, bias: 0 }));
        t("mla_kv", 42.0, 0, &|| s.launch(k.d_mla_kv, (1, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: sw.kv_a_norm, out: sc.kv_chunk, turns: turns_w, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: 1, mrope }));
        t("kv_store SWA", 30.0, 0, &|| s.launch(k.p_kv_store, (KEY_LEN.div_ceil(256) as u32, 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: swa_base, pos0: at as i32, n: 1, slots: 0 }));
        t("kv_store sparse", 12.0, 0, &|| s.launch(k.p_kv_store, (KEY_LEN.div_ceil(256) as u32, 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: spa_base, pos0: at as i32, n: 1, slots: 0 }));
        t("attention SWA", 30.0, sw.v_b.bytes(), &|| if sw.v_b.fmt == 0 {
            s.launch(k.d_attn_swa, (HEADS_SWA as u32, 1), 1024, &AttnSwaArgs { q: sc.qcur, ring: swa_base, sinks: sw.sinks, vw: sw.v_b.w, vs: sw.v_b.s, out: sc.attn_lat, work: sc.swa_work, pos: at as i32, start: (at + 1).saturating_sub(SWA) as i32 });
        } else {
            s.launch(k.p_attn_swa_any, ((HEADS_SWA / 2) as u32, 1), 256, &PAttnSwaAnyArgs { q: sc.qcur, ring: swa_base, fresh: sc.kv_chunk, sinks: sw.sinks, vw: sw.v_b.w, vs: sw.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: sc.chunk_start, pos0: at as i32, t: 1, vfmt: sw.v_b.fmt });
        });
        // indexer (12 sparse blocks)
        t("idx q_b (d_q8)", 12.0, ix.attn_q_b.bytes(), &|| s.launch(k.d_q8, ((INDEXER_HEADS * INDEXER_KEY).div_ceil(8) as u32, 1), 256, &Q8Args { w: ix.attn_q_b.w, s: ix.attn_q_b.s, x: sc.qr, y: sc.idx_q, k: QR as i32, rows: (INDEXER_HEADS * INDEXER_KEY) as i32, scale: 1.0, bias: 0 }));
        t("idx attn_k (d_q8)", 12.0, ix.attn_k.bytes(), &|| s.launch(k.d_q8, (INDEXER_KEY.div_ceil(8) as u32, 1), 256, &Q8Args { w: ix.attn_k.w, s: ix.attn_k.s, x: sc.xn, y: sc.idx_ik_raw, k: H as i32, rows: INDEXER_KEY as i32, scale: 1.0, bias: 0 }));
        t("idx store", 12.0, ix.comp_value.bytes() + ix.comp_gate.bytes(), &|| s.launch(k.d_indexer_store, ((2 * INDEXER_KEY / 8) as u32, 1), 256, &IdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: idx_base + (at * IDX_BYTES) as Ptr }));
        t("idx weights", 12.0, 0, &|| s.launch(k.d_indexer_weights, (1, 1), 256, &IdxWArgs { w: ix.proj, x: sc.xn, out: sc.idx_w, scale: 1.0 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt() }));
        let pool_keys = self.pool_base(0);
        t("idx pool (1 pool, amortised)", 3.0, 0, &|| s.launch(k.d_indexer_pool, (1, 1), 256, &IdxPoolArgs { cache: idx_base, cells: sc.pool_cells, ape: ix.comp_ape, out: sc.pool_raw, n: 1 }));
        t("idx pool norm (amortised)", 3.0, 0, &|| s.launch(k.d_pool_norm, (1, 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: pool_keys, n: 1 }));
        t("idx pool rope (amortised)", 3.0, 0, &|| s.launch(k.d_rope, (1, 1), 32, &RopeArgs { x: pool_keys, turns: turns_s, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: 1, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope }));
        t("idx score", 12.0, 0, &|| s.launch(k.d_indexer_score, ((max_sel as u32).div_ceil(8), 1), 256, &IdxScoreArgs { q: sc.idx_q, keys: pool_keys, w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: max_sel as i32, pos0: at as i32, t: 1, stride: max_pool as i32 }));
        t("idx topk", 12.0, 0, &|| s.launch(k.d_indexer_topk, (1, 1), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail, out: sc.selected, n: max_sel as i32, pos0: at as i32, t: 1, stride: max_pool as i32 }));
        t("attention sparse", 12.0, att.v_b.bytes(), &|| if att.v_b.fmt == 0 {
            s.launch(k.d_attn_sparse, (HEADS_SPARSE as u32, 1), 1024, &AttnSparseArgs { q: sc.qcur, cache: spa_base, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32 });
        } else {
            s.launch(k.p_attn_sparse_any, (HEADS_SPARSE as u32, 1), 256, &PAttnSparseAnyArgs { q: sc.qcur, cache: spa_base, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, t: 1, vfmt: att.v_b.fmt });
        });
        t("gate SWA (d_q8)", 30.0, sw.gate.bytes(), &|| s.launch(k.d_q8, ((HEADS_SWA * VAL_MLA).div_ceil(8) as u32, 1), 256, &Q8Args { w: sw.gate.w, s: sw.gate.s, x: sc.xn, y: sc.gate_logits, k: H as i32, rows: (HEADS_SWA * VAL_MLA) as i32, scale: 1.0, bias: 0 }));
        t("gate sparse (d_q8)", 12.0, att.gate.bytes(), &|| s.launch(k.d_q8, ((HEADS_SPARSE * VAL_MLA).div_ceil(8) as u32, 1), 256, &Q8Args { w: att.gate.w, s: att.gate.s, x: sc.xn, y: sc.gate_logits, k: H as i32, rows: (HEADS_SPARSE * VAL_MLA) as i32, scale: 1.0, bias: 0 }));
        t("gate_mul SWA", 30.0, 0, &|| s.launch(k.d_gate_mul, (((HEADS_SWA * VAL_MLA) / 256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: (HEADS_SWA * VAL_MLA) as i32 }));
        t("gate_mul sparse", 12.0, 0, &|| s.launch(k.d_gate_mul, (((HEADS_SPARSE * VAL_MLA) / 256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: (HEADS_SPARSE * VAL_MLA) as i32 }));
        t("output SWA (d_q8)", 30.0, sw.output.bytes(), &|| s.launch(k.d_q8, (H.div_ceil(8) as u32, 1), 256, &Q8Args { w: sw.output.w, s: sw.output.s, x: sc.attn_lat, y: sc.attn_out, k: (HEADS_SWA * VAL_MLA) as i32, rows: H as i32, scale: 1.0, bias: 0 }));
        t("output sparse (d_q8)", 12.0, att.output.bytes(), &|| s.launch(k.d_q8, (H.div_ceil(8) as u32, 1), 256, &Q8Args { w: att.output.w, s: att.output.s, x: sc.attn_lat, y: sc.attn_out, k: (HEADS_SPARSE * VAL_MLA) as i32, rows: H as i32, scale: 1.0, bias: 0 }));
        t("sandwich", 84.0, 0, &|| s.launch(k.p_sandwich, (1, 1), 256, &PSandwichArgs { x: sc.attn_out, w: swa_b.attn.post_norm, st: sc.st, mix: sc.mix1, n: H as i32, t: 1 }));
        // MoE block (41 blocks)
        t("router (d_f32_rows)", 41.0, 0, &|| s.launch(k.d_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &F32RowsArgs { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32 }));
        t("routed_down (d_q8)", 41.0, moe.routed_down.bytes(), &|| s.launch(k.d_q8, (LATENT.div_ceil(8) as u32, 1), 256, &Q8Args { w: moe.routed_down.w, s: moe.routed_down.s, x: sc.xn, y: sc.latf, k: H as i32, rows: LATENT as i32, scale: 1.0, bias: 0 }));
        t("route (share or shared)", 41.0, 0, &|| {
            if let Some(h) = share {
                s.launch(k.d_route_share, (1, 1), 32, &RouteShareArgs { logits: sc.route_logits, bias: moe.bias, x: sc.latf, table, route: sc.route, mail, seq: 0, batch: 1, cpu: h.cpu, gpu: h.gpu, begin: h.begin });
            } else {
                s.launch(k.d_route_shared, (1, 1), 32, &RouteSharedArgs { logits: sc.route_logits, bias: moe.bias, x: sc.latf, table, route: sc.route, mail, seq: 0, batch: 1 });
            }
        });
        t("shared glu (d_q8_glu)", 41.0, moe.shared_gate.bytes() + moe.shared_up.bytes(), &|| s.launch(k.d_q8_glu, (M.div_ceil(8) as u32, 1), 256, &Q8GluArgs { gw: moe.shared_gate.w, gs: moe.shared_gate.s, uw: moe.shared_up.w, us: moe.shared_up.s, x: sc.xn, mid: sc.shared_mid, k: H as i32, rows: M as i32 }));
        t("shared down (d_q8)", 41.0, moe.shared_down.bytes(), &|| s.launch(k.d_q8, (H.div_ceil(8) as u32, 1), 256, &Q8Args { w: moe.shared_down.w, s: moe.shared_down.s, x: sc.shared_mid, y: sc.shared_out, k: M as i32, rows: H as i32, scale: 1.0, bias: 0 }));
        t("experts 1 (d_experts_shared1)", 41.0, 0, &|| if any {
            s.launch(k.d_experts_shared1_any, ((M / 32) as u32, KX as u32), 192, &ExpertsShared1Args { arena: self.arena, ram, route: sc.route, x: sc.latf, mid: sc.expert_mid, kind });
        } else {
            s.launch(k.d_experts_shared1, ((M / 32) as u32, KX as u32), 192, &ExpertsShared1Args { arena: self.arena, ram, route: sc.route, x: sc.latf, mid: sc.expert_mid, kind });
        });
        t("experts 2 (d_experts_shared2)", 41.0, 0, &|| if any {
            s.launch(k.d_experts_shared2_any, ((LATENT / 64) as u32, KX as u32), 192, &ExpertsShared2Args { arena: self.arena, ram, route: sc.route, mid: sc.expert_mid, y: sc.expert_out, kind });
        } else {
            s.launch(k.d_experts_shared2, ((LATENT / 64) as u32, KX as u32), 192, &ExpertsShared2Args { arena: self.arena, ram, route: sc.route, mid: sc.expert_mid, y: sc.expert_out, kind });
        });
        t("merge_shared", 41.0, 0, &|| s.launch(k.d_merge_shared, (LATENT.div_ceil(256) as u32, 1), 256, &MergeSharedArgs { route: sc.route, gpu: sc.expert_out, cpu: 0, flag: 0, y: sc.lat_out, seq: 0, batch: 1, lost: 0 }));
        t("routed_up (d_q8)", 41.0, moe.routed_up.bytes(), &|| s.launch(k.d_q8, (H.div_ceil(8) as u32, 1), 256, &Q8Args { w: moe.routed_up.w, s: moe.routed_up.s, x: sc.lat_out, y: sc.routed_full, k: LATENT as i32, rows: H as i32, scale: 1.0, bias: 0 }));
        t("add", 41.0, 0, &|| s.launch(k.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: H as i32 }));
        // dense block 0
        t("dense glu (d_q8_glu)", 1.0, dg.bytes() + du.bytes(), &|| s.launch(k.d_q8_glu, (DENSE_FFN.div_ceil(8) as u32, 1), 256, &Q8GluArgs { gw: dg.w, gs: dg.s, uw: du.w, us: du.s, x: sc.xn, mid: sc.ffn_mid, k: H as i32, rows: DENSE_FFN as i32 }));
        t("dense down (d_q8)", 1.0, dd.bytes(), &|| s.launch(k.d_q8, (H.div_ceil(8) as u32, 1), 256, &Q8Args { w: dd.w, s: dd.s, x: sc.ffn_mid, y: sc.ffn_out, k: DENSE_FFN as i32, rows: H as i32, scale: 1.0, bias: 0 }));
        // output head and sampler
        t("ihc_head", 1.0, 0, &|| s.launch(k.d_ihc_head, (1, 1), 256, &IhcHeadArgs { h: sc.st, f: m.head_hc.func, scale: m.head_hc.scale, base: m.head_hc.base, y: sc.cur_h, n: H as i32, t: 1 }));
        t("head norm (rms_norm)", 1.0, 0, &|| s.launch(k.d_rms_norm, (1, 1), 256, &RmsArgs { x: sc.cur_h, w: m.output_norm, y: sc.xa, n: H as i32, rows: 1, eps: NORM_EPS as f32 }));
        t("output head", 1.0, if m.head.fmt == 0 { m.head.n * m.head.k * 2 } else { 0 }, &|| if m.head.fmt == 0 {
            s.launch(k.d_head_bf16, (m.head.n.div_ceil(32) as u32, 1), 256, &HeadArgs { w: m.head.w, x: sc.xa, y: sc.vocab, k: m.head.k as i32, rows: m.head.n as i32, scale: 1.0 });
        } else {
            s.launch(k.d_head_any, (m.head.n.div_ceil(8) as u32, 1), 256, &HeadAnyArgs { w: m.head.w, x: sc.xa, y: sc.vocab, fmt: m.head.fmt, k: m.head.k as i32, rows: m.head.n as i32, scale: 1.0 });
        });
        let sa = SampleA { logits: sc.vocab, red: sc.red, list: sc.list, token: sc.token, out: p(self.out_at(0, 0) as *mut Out), seq: 1, mode: 1, top_k: 0, inv_temp: 1.0, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] };
        t("sample max (s_max)", 1.0, 0, &|| s.launch(k.s_max, (64, 1), 256, &sa));
        t("sample pick (s_pick)", 1.0, 0, &|| s.launch(k.s_pick, (1, 1), 256, &sa));
        println!("sum {:.2} ms per token", total / 1000.0);
        self.main.sync();
    }

    /// Times the prompt kernels on one pass of `PYROCLAST_PROFILE_N` tokens (default 2048), attention at position `PYROCLAST_PROFILE_AT` (default 2048).
    /// Prints microseconds per launch and the time of one 2048-token pass.
    pub fn profile_prefill(&mut self) {
        self.reset();
        let n: usize = std::env::var("PYROCLAST_PROFILE_N").ok().and_then(|v| v.parse().ok()).unwrap_or(SUB).clamp(128, 16384);
        let sn = n.min(ASLICE); // width of one attention slice (the engine slices attention at ASLICE)
        let slices = n.div_ceil(sn);
        let ctx = self.sc.ctx;
        let at: usize = std::env::var("PYROCLAST_PROFILE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(SUB).min(ctx.saturating_sub(sn));
        self.prompt_room(n);
        let m = self.m.clone();
        let (k, s, sc) = (self.k, self.main, self.sc);
        let (dense_b, spa_b, swa_b) = (&m.blocks[0], &m.blocks[1], &m.blocks[2]);
        let att = &spa_b.attn;
        let ix = att.indexer.as_ref().expect("sparse block has an indexer");
        let eng = spa_b.engram.as_ref().expect("block 1 looks up the Engram table");
        let sw = &swa_b.attn;
        let moe = match &swa_b.ffn { Ffn::Moe(q) => q, _ => unreachable!("block 2 is a MoE block") };
        let (dg, du, dd) = match &dense_b.ffn { Ffn::Dense { gate, up, down } => (gate, up, down), _ => unreachable!("block 0 is dense") };
        let kind = model::Model::kernel_kind(m.kinds[0]);
        let mrope = (m.rope_sections || !self.pictures.is_empty()) as i32;
        let max_pool = sc.ctx.div_ceil(KPOOL).max(1) + 1;
        let max_sel = (at + sn - 1) / KPOOL;
        let (swa_base, spa_base, idx_base) = (self.kv_base(2), self.kv_base(1), self.idx_base(sparse_index(1).unwrap()));
        let (turns_s, turns_w) = (sc.turns_sparse, sc.turns_swa);
        let row_bytes = m.rows.row();
        let near_bytes = row_bytes * ROWS_PER_TOKEN;
        let engram_kind = m.table_ty as i32;
        let pos_host: Vec<i32> = (0..n).flat_map(|i| { let p = (at + i) as i32; [p, p, p] }).collect();
        let start_host: Vec<i32> = (0..n).map(|i| (at + i + 1).saturating_sub(SWA) as i32).collect();
        let mut tails = Vec::with_capacity(n * 4);
        for i in 0..n { let abs = at + i; let b0 = (abs / KPOOL * KPOOL) as u32; tails.extend_from_slice(&[b0, (b0 + 1).min(abs as u32), (b0 + 2).min(abs as u32), (b0 + 3).min(abs as u32)]); }
        s.copy_h2d(sc.chunk_pos, pos_host.as_ptr() as _, pos_host.len() * 4);
        s.copy_h2d(sc.chunk_start, start_host.as_ptr() as _, start_host.len() * 4);
        s.copy_h2d(sc.tail, tails.as_ptr() as _, tails.len() * 4);
        { let z = vec![0f32; n * 16]; s.copy_h2d(sc.valid, z.as_ptr() as _, z.len() * 4); }
        s.sync();
        // routed experts: one layer's work list of the pass, in batches of TASKS pairs
        let pairs = n * KX;
        let per_e = (pairs / EXPERTS).max(1);
        let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, per: XT.0, mark: m.mark(), batches: vec![] };
        let mut next = 0u32;
        for e in 0..EXPERTS {
            let v: Vec<u32> = (0..per_e).map(|_| { let x = next % pairs as u32; next += 1; x }).collect();
            w.add(&v, self.slot(e % self.n_slots), e, None);
        }
        w.close(None);
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        s.launch(k.d_copy, (groups(w.ng * 16, 4096), 1), 256, &Cp { dst: sc.groups, src: p(self.h_groups) });
        s.launch(k.d_copy, (groups(w.nt * 4, 4096), 1), 256, &Cp { dst: sc.tasks, src: p(self.h_tasks) });
        s.sync();
        let batches = w.batches.len();
        let scale = SUB as f64 / n as f64;
        let reps = if n >= SUB { 1 } else { 2 };
        let mut total = 0.0f64;
        let mut t = |name: &str, times: usize, f: &dyn Fn()| {
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..reps { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let per = times as f64 * scale;
            total += us * per;
            println!("{name:32} {us:9.1} us x {per:6.1} = {:9.1} us per 2048 tokens", us * per);
        };
        println!("prompt pass of {n} tokens in {slices} attention slice(s) of {sn} at position {at} (ctx {ctx}), {batches} expert batch(es) per layer");
        let rows8 = |rows: usize| (n.div_ceil(128) as u32, rows.div_ceil(256) as u32);
        let proj = |mat: &model::Mat, x: Ptr, y: Ptr, bias: Ptr, width: usize, rows: usize| {
            if mat.fmt == 0 {
                s.launch(k.p_q8_wmma, rows8(rows), 256, &P8Args { w: mat.w, s: mat.s, x, y, bias, k: width as i32, rows: rows as i32, t: n as i32, scale: 1.0 });
            } else {
                s.launch(k.p_any, (rows.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: mat.w, x, y, bias, fmt: mat.fmt, k: width as i32, rows: rows as i32, t: n as i32, stride: rows as i32, scale: 1.0 });
            }
        };
        let rows8s = |rows: usize| (sn.div_ceil(128) as u32, rows.div_ceil(256) as u32);
        let aproj = |mat: &model::Mat, x: Ptr, y: Ptr, bias: Ptr, width: usize, rows: usize| {
            if mat.fmt == 0 {
                s.launch(k.p_q8_wmma, rows8s(rows), 256, &P8Args { w: mat.w, s: mat.s, x, y, bias, k: width as i32, rows: rows as i32, t: sn as i32, scale: 1.0 });
            } else {
                s.launch(k.p_any, (rows.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: mat.w, x, y, bias, fmt: mat.fmt, k: width as i32, rows: rows as i32, t: sn as i32, stride: rows as i32, scale: 1.0 });
            }
        };
        let ids_host: Vec<u32> = (0..n).map(|i| 2000 + (i * 7) as u32 % 4000).collect();
        s.copy_h2d(sc.embed_ids, ids_host.as_ptr() as _, n * 4);
        if m.embed_fmt == 0 {
            t("embed (p_embed)", 1, &|| s.launch(k.p_embed, (n as u32, 1), 128, &PEmbedArgs { table: m.embed_dev, ids: sc.embed_ids, y: sc.st, t: n as i32 }));
        } else {
            t("embed (d_embed_any, per token)", n, &|| s.launch(k.d_embed_any, (1, 1), 128, &EmbedAnyArgs { table: m.embed_dev, y: sc.st, row: 2000, fmt: m.embed_fmt }));
        }
        t("engram norm", 4, &|| s.launch(k.d_engram_norm, (n as u32, 1), 256, &EngramNormArgs { rows: sc.eng_rows, norm: eng.lookup_norm, valid: sc.valid, y: sc.eng_norm, t: n as i32, row_stride: near_bytes as i32, row_bytes: row_bytes as i32, kind: engram_kind }));
        t("engram kv (projection)", 4, &|| proj(&eng.kv, sc.eng_norm, sc.eng_kv, eng.kv_b, eng.kv.k, eng.kv.n));
        t("engram delta", 4, &|| s.launch(k.d_engram_delta, (n as u32, 1), 256, &EngramDeltaArgs { st: sc.st, kv: sc.eng_kv, gate: eng.gate, pre_gamma: eng.pre_gamma, hc_scale: eng.hc_scale, valid: sc.valid, t: n as i32 }));
        t("ihc_pre (attn)", 42 * slices, &|| s.launch(k.d_ihc_pre, (sn as u32, 1), 256, &IhcPreArgs { h: sc.st, f: swa_b.hc_attn.func, scale: swa_b.hc_attn.scale, base: swa_b.hc_attn.base, cur: sc.cur, mix: sc.mix1, n: H as i32, t: sn as i32 }));
        t("ihc_pre (ffn)", 42, &|| s.launch(k.d_ihc_pre, (n as u32, 1), 256, &IhcPreArgs { h: sc.st, f: swa_b.hc_ffn.func, scale: swa_b.hc_ffn.scale, base: swa_b.hc_ffn.base, cur: sc.cur2, mix: sc.mix2, n: H as i32, t: n as i32 }));
        t("rms_norm (attn, H)", 42 * slices, &|| s.launch(k.d_rms_norm, (sn as u32, 1), 256, &RmsArgs { x: sc.cur, w: sw.norm, y: sc.xn, n: H as i32, rows: sn as i32, eps: NORM_EPS as f32 }));
        t("rms_norm (ffn, H)", 42, &|| s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur2, w: swa_b.ffn_norm, y: sc.xn, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 }));
        t("rms_norm (QR)", 42 * slices, &|| s.launch(k.d_rms_norm, (sn as u32, 1), 256, &RmsArgs { x: sc.qr_raw, w: sw.q_a_norm, y: sc.qr, n: QR as i32, rows: sn as i32, eps: NORM_EPS as f32 }));
        t("rms_norm (128, indexer)", 12 * slices, &|| s.launch(k.d_rms_norm, (sn as u32, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: sn as i32, eps: NORM_EPS as f32 }));
        t("proj: q_a", 42 * slices, &|| aproj(&sw.q_a, sc.xn, sc.qr_raw, 0, H, QR));
        t("proj: q_b SWA", 30 * slices, &|| aproj(&sw.q_b, sc.qr, sc.qraw, 0, QR, HEADS_SWA * KEY_MLA));
        t("proj: q_b sparse", 12 * slices, &|| aproj(&att.q_b, sc.qr, sc.qraw, 0, QR, HEADS_SPARSE * KEY_MLA));
        t("p_rope SWA q (64 heads)", 30 * slices, &|| s.launch(k.p_rope, (sn as u32, 1), 32, &PRopeArgs { x: sc.qraw, turns: turns_w, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: HEADS_SWA as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: sn as i32 }));
        t("p_rope sparse q (32 heads)", 12 * slices, &|| s.launch(k.p_rope, (sn as u32, 1), 32, &PRopeArgs { x: sc.qraw, turns: turns_s, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: HEADS_SPARSE as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: sn as i32 }));
        t("p_rope indexer q (16 heads)", 12 * slices, &|| s.launch(k.p_rope, (sn as u32, 1), 32, &PRopeArgs { x: sc.idx_q, turns: turns_s, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope, t: sn as i32 }));
        t("absorb_q_wmma SWA", 30 * slices, &|| if sw.k_b.fmt == 0 {
            s.launch(k.p_absorb_q_wmma, ((HEADS_SWA * (KVR / 256)) as u32, sn.div_ceil(128) as u32), 256, &PAbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: sw.k_b.w, ks: sw.k_b.s, heads: HEADS_SWA as i32, t: sn as i32 });
        } else {
            s.launch(k.p_absorb_q_any, ((HEADS_SWA * (KVR / 8)) as u32, sn as u32), 256, &PAbsorbAnyArgs { qraw: sc.qraw, qcur: sc.qcur, kw: sw.k_b.w, ks: sw.k_b.s, heads: HEADS_SWA as i32, t: sn as i32, kfmt: sw.k_b.fmt });
        });
        t("absorb_q_wmma sparse", 12 * slices, &|| if att.k_b.fmt == 0 {
            s.launch(k.p_absorb_q_wmma, ((HEADS_SPARSE * (KVR / 256)) as u32, sn.div_ceil(128) as u32), 256, &PAbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: HEADS_SPARSE as i32, t: sn as i32 });
        } else {
            s.launch(k.p_absorb_q_any, ((HEADS_SPARSE * (KVR / 8)) as u32, sn as u32), 256, &PAbsorbAnyArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: HEADS_SPARSE as i32, t: sn as i32, kfmt: att.k_b.fmt });
        });
        t("proj: kv_a_mqa", 42 * slices, &|| aproj(&sw.kv_a_mqa, sc.xn, sc.kvraw, 0, H, KEY_LEN));
        t("mla_kv", 42 * slices, &|| s.launch(k.d_mla_kv, (sn as u32, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: sw.kv_a_norm, out: sc.kv_chunk, turns: turns_w, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: sn as i32, mrope }));
        t("kv_store SWA", 30 * slices, &|| s.launch(k.p_kv_store, (((sn * KEY_LEN) as u32).div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: swa_base, pos0: at as i32, n: sn as i32, slots: 0 }));
        t("attention SWA (QK + latent)", 30 * slices, &|| if sw.v_b.fmt == 0 {
            s.launch(k.p_attn_swa_wide, ((HEADS_SWA / 32) as u32, sn as u32), 1024, &PAttnSwaArgs { q: sc.qcur, ring: swa_base, fresh: sc.kv_chunk, sinks: sw.sinks, vw: sw.v_b.w, vs: sw.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: sc.chunk_start, pos0: at as i32, t: sn as i32 });
        } else {
            s.launch(k.p_attn_swa_any, ((HEADS_SWA / 2) as u32, sn as u32), 256, &PAttnSwaAnyArgs { q: sc.qcur, ring: swa_base, fresh: sc.kv_chunk, sinks: sw.sinks, vw: sw.v_b.w, vs: sw.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: sc.chunk_start, pos0: at as i32, t: sn as i32, vfmt: sw.v_b.fmt });
        });
        t("attn_v_wmma SWA", 30 * slices, &|| s.launch(k.p_attn_v_wmma, (HEADS_SWA as u32, sn.div_ceil(128) as u32), 256, &VProjArgs { lat: sc.qcur, vw: sw.v_b.w, vs: sw.v_b.s, out: sc.attn_lat, heads: HEADS_SWA as i32, t: sn as i32 }));
        // sparse layers (12): indexer and sparse attention
        t("proj: idx q_b", 12 * slices, &|| aproj(&ix.attn_q_b, sc.qr, sc.idx_q, 0, QR, INDEXER_HEADS * INDEXER_KEY));
        t("proj: idx attn_k", 12 * slices, &|| aproj(&ix.attn_k, sc.xn, sc.idx_ik_raw, 0, H, INDEXER_KEY));
        t("indexer store", 12 * slices, &|| s.launch(k.p_indexer_store, ((2 * INDEXER_KEY / 8) as u32, sn as u32), 256, &PIdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: idx_base, pos0: at as i32, t: sn as i32 }));
        t("indexer weights", 12 * slices, &|| s.launch(k.p_indexer_weights, (1, sn as u32), 256, &PIdxWArgs { w: ix.proj, x: sc.xn, out: sc.idx_w, scale: 1.0 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt(), t: sn as i32 }));
        let pool_add = (sn / KPOOL).max(1);
        t("indexer pool", 12 * slices, &|| s.launch(k.d_indexer_pool, ((pool_add as u32).div_ceil(8), 1), 256, &IdxPoolArgs { cache: idx_base, cells: sc.pool_cells, ape: ix.comp_ape, out: sc.pool_raw, n: pool_add as i32 }));
        t("indexer pool norm", 12 * slices, &|| s.launch(k.d_pool_norm, ((pool_add as u32).div_ceil(8), 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: self.pool_base(0), n: pool_add as i32 }));
        t("indexer pool rope", 12 * slices, &|| s.launch(k.d_rope, (pool_add as u32, 1), 32, &RopeArgs { x: self.pool_base(0), turns: turns_s, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: pool_add as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope }));
        t("indexer score", 12 * slices, &|| s.launch(k.p_indexer_score, ((max_sel as u32).div_ceil(256), sn as u32), 256, &IdxScoreArgs { q: sc.idx_q, keys: self.pool_base(0), w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: max_sel as i32, pos0: at as i32, t: sn as i32, stride: max_pool as i32 }));
        t("indexer topk", 12 * slices, &|| s.launch(k.d_indexer_topk, (1, sn as u32), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail, out: sc.selected, n: max_sel as i32, pos0: at as i32, t: sn as i32, stride: max_pool as i32 }));
        t("kv_store sparse", 12 * slices, &|| s.launch(k.p_kv_store, (((sn * KEY_LEN) as u32).div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: spa_base, pos0: at as i32, n: sn as i32, slots: 0 }));
        t("attention sparse (QK + latent)", 12 * slices, &|| if att.v_b.fmt == 0 {
            s.launch(k.p_attn_sparse_wide, (sn as u32, 1), 1024, &PAttnSparseArgs { q: sc.qcur, cache: spa_base, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, pos0: at as i32, t: sn as i32 });
        } else {
            s.launch(k.p_attn_sparse_any, (HEADS_SPARSE as u32, sn as u32), 256, &PAttnSparseAnyArgs { q: sc.qcur, cache: spa_base, cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, t: sn as i32, vfmt: att.v_b.fmt });
        });
        t("attn_v_wmma sparse", 12 * slices, &|| s.launch(k.p_attn_v_wmma, (HEADS_SPARSE as u32, sn.div_ceil(128) as u32), 256, &VProjArgs { lat: sc.qcur, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, heads: HEADS_SPARSE as i32, t: sn as i32 }));
        t("proj: gate SWA", 30 * slices, &|| aproj(&sw.gate, sc.xn, sc.gate_logits, 0, H, HEADS_SWA * VAL_MLA));
        t("proj: gate sparse", 12 * slices, &|| aproj(&att.gate, sc.xn, sc.gate_logits, 0, H, HEADS_SPARSE * VAL_MLA));
        t("gate_mul SWA", 30 * slices, &|| s.launch(k.d_gate_mul, (((HEADS_SWA * VAL_MLA * sn) / 256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: (HEADS_SWA * VAL_MLA * sn) as i32 }));
        t("gate_mul sparse", 12 * slices, &|| s.launch(k.d_gate_mul, (((HEADS_SPARSE * VAL_MLA * sn) / 256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: (HEADS_SPARSE * VAL_MLA * sn) as i32 }));
        t("proj: output SWA", 30 * slices, &|| aproj(&sw.output, sc.attn_lat, sc.attn_out, 0, HEADS_SWA * VAL_MLA, H));
        t("proj: output sparse", 12 * slices, &|| aproj(&att.output, sc.attn_lat, sc.attn_out, 0, HEADS_SPARSE * VAL_MLA, H));
        t("p_sandwich (attn)", 42 * slices, &|| s.launch(k.p_sandwich, (sn as u32, 1), 256, &PSandwichArgs { x: sc.attn_out, w: swa_b.attn.post_norm, st: sc.st, mix: sc.mix1, n: H as i32, t: sn as i32 }));
        t("router (p_f32_rows_wmma)", 41, &|| s.launch(k.p_f32_rows_wmma, (n.div_ceil(128) as u32, EXPERTS.div_ceil(128) as u32), 128, &PF32Args { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32, t: n as i32 }));
        t("proj: routed_down", 41, &|| proj(&moe.routed_down, sc.xn, sc.latf, 0, H, LATENT));
        t("route (p_route_shared)", 41, &|| s.launch(k.p_route_shared, (n as u32, 1), 32, &PRouteSArgs { logits: sc.route_logits, bias: moe.bias, ids: self.h_route as Ptr, wts: self.h_wts as Ptr }));
        t("glu: shared (p_q8_glu_wmma)", 41, &|| if moe.shared_gate.fmt == 0 && moe.shared_up.fmt == 0 {
            s.launch(k.p_q8_glu_wmma, rows8(M), 256, &P8GluArgs { gw: moe.shared_gate.w, gs: moe.shared_gate.s, uw: moe.shared_up.w, us: moe.shared_up.s, x: sc.xn, mid: sc.shared_mid, k: H as i32, rows: M as i32, t: n as i32 });
        } else {
            s.launch(k.p_any_glu, (M.div_ceil(8) as u32, 1), 256, &PAnyGluArgs { gw: moe.shared_gate.w, uw: moe.shared_up.w, x: sc.xn, mid: sc.shared_mid, gfmt: moe.shared_gate.fmt, ufmt: moe.shared_up.fmt, k: H as i32, rows: M as i32, t: n as i32 });
        });
        t("proj: shared down", 41, &|| proj(&moe.shared_down, sc.shared_mid, sc.shared_out, 0, M, H));
        t("merge_shared (p_merge_shared)", 41, &|| s.launch(k.p_merge_shared, (LATENT.div_ceil(256) as u32, n as u32), 256, &PMergeSArgs { wts: self.h_wts as Ptr, on: self.h_on as Ptr, part: sc.part, cpu: 0, y: sc.lat_out }));
        t("proj: routed_up", 41, &|| proj(&moe.routed_up, sc.lat_out, sc.routed_full, 0, LATENT, H));
        t("add", 41, &|| s.launch(k.d_add, (((H * n).div_ceil(256)) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: (H * n) as i32 }));
        t("p_sandwich (ffn)", 42, &|| s.launch(k.p_sandwich, (n as u32, 1), 256, &PSandwichArgs { x: sc.routed_full, w: swa_b.post_ffw_norm, st: sc.st, mix: sc.mix2, n: H as i32, t: n as i32 }));
        t("glu: dense (p_q8_glu_wmma)", 1, &|| if dg.fmt == 0 && du.fmt == 0 {
            s.launch(k.p_q8_glu_wmma, rows8(DENSE_FFN), 256, &P8GluArgs { gw: dg.w, gs: dg.s, uw: du.w, us: du.s, x: sc.xn, mid: sc.ffn_mid, k: H as i32, rows: DENSE_FFN as i32, t: n as i32 });
        } else {
            s.launch(k.p_any_glu, (DENSE_FFN.div_ceil(8) as u32, 1), 256, &PAnyGluArgs { gw: dg.w, uw: du.w, x: sc.xn, mid: sc.ffn_mid, gfmt: dg.fmt, ufmt: du.fmt, k: H as i32, rows: DENSE_FFN as i32, t: n as i32 });
        });
        t("proj: dense down", 1, &|| proj(dd, sc.ffn_mid, sc.ffn_out, 0, DENSE_FFN, H));
        let (first, second) = self.prompt_experts(m.kinds[0]);
        t("experts s1 (p_groups_s1_wmma)", 41 * batches, &|| for b in &w.batches {
            let args = PGroupsS1Args { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, x: sc.lat16, mid: sc.expert_mid, kind };
            s.launch(first, (XM.div_ceil(128) as u32, (b.g1 - b.g0) as u32), 256, &args);
        });
        t("experts s2 (p_groups_s2_wmma)", 41 * batches, &|| for b in &w.batches {
            let args = PGroupsS2Args { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, mid: sc.expert_mid, part: sc.part, kind };
            s.launch(second, (LATENT.div_ceil(256) as u32, (b.g1 - b.g0) as u32), 256, &args);
        });
        println!("sum {:8.1} ms per 2048 tokens (pass of {n} tokens at position {at})", total / 1000.0);
        self.main.sync();
        self.sc = self.small;
        self.fit_kv(1);
        self.reset();
    }
    fn forget(&mut self) { self.near.next.clear(); self.clear_pools(); }
    fn now(&mut self, ids: &[u32]) { self.near.now.borrow_mut().clear(); self.now_too(ids); }
    /// The places of the pairs `at` and on for that guesser.
    fn pair_places(&self, at: usize, n: usize) -> Ptr {
        let places: Vec<[i32; 3]> = (at..at + n).map(|i| self.turn_place(i)).collect();
        self.main.copy_h2d(self.sc.chunk_pos, places.as_ptr() as _, n * 12);
        self.sc.chunk_pos
    }
    fn draft_catch_up(&mut self, input: u32) {
        let m = self.m.clone();
        let Some(draft::Drafter::Nextn(nx)) = m.draft.as_ref() else { return; };
        if self.last_n == 0 { return; }
        let c = self.new_pairs(input);
        let ids = self.pair_ids();
        let at = self.pairs;
        self.nextn_cache_pairs(nx, ids, self.last_h, self.pair_places(at, c), c, at);
        self.pairs += c;
    }
    fn draft(&mut self, input: u32, most: usize, (sp, us): (&Sampling, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        let luck = (if draw_mode(sp) == 2 { 1.0 / sp.temp } else { 0.0 }, us);
        let m = self.m.clone();
        match m.draft.as_ref() {
            Some(draft::Drafter::Dfly(d)) => self.draft_dfly(d, input, most, luck),
            Some(draft::Drafter::Nextn(n)) => self.draft_nextn(n, input, most, luck),
            None => (p(self.h_ids) + 32, vec![]),
        }
    }
    /// Before the guesser begins: nothing of what it says is there yet.
    fn hush(&self) { for i in 0..2 * DFLY_QMAX { unsafe { (*(self.near.told as *const AtomicU32).add(i)).store(u32::MAX, Release) }; } }
    /// Waits for the guesser's `q` tokens, and with `sure` for how sure it is of each (1 otherwise). The kernels write them to the processor's memory
    /// themselves. If they do not come there are no guesses, which costs time and never changes the text.
    fn said(&self, q: usize, sure: bool) -> Vec<(u32, f32)> {
        self.flush();
        let (word, t0) = (|i: usize| unsafe { (*(self.near.told as *const AtomicU32).add(i)).load(Acquire) }, Instant::now());
        for i in (0..q).chain(DFLY_QMAX..DFLY_QMAX + if sure { q } else { 0 }) {
            while word(i) == u32::MAX { if t0.elapsed() > crate::fetch::PATIENCE { crate::logging::warn(format!("the guesser gave no answer")); return vec![]; } std::hint::spin_loop(); }
        }
        (0..q).map(|i| (word(i), if sure { f32::from_bits(word(DFLY_QMAX + i)).max(0.0).min(1.0) } else { 1.0 })).collect()
    }
    fn draft_dfly(&mut self, d: &draft::Dfly, input: u32, most: usize, luck: (f32, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        let mut q = most.min(d.slots).min(DFLY_QMAX - 1).min(VT - 1);
        let pos = self.tokens.len();
        // a block of GUESS goes in one launch; a longer block does not change its first guesses
        let merged = (1..=GUESS).contains(&q) && d.slots >= GUESS && pos + GUESS <= self.sc.ctx && self.front_ready() && self.plain_dfly().is_some();
        if merged { q = GUESS; }
        if q == 0 || self.last_n == 0 || self.last_n > VT || pos + q > self.sc.ctx { return (p(self.h_ids) + 32, vec![]); }
        let (sc, k, s) = (self.sc, self.k, self.main);
        // what the model chose for the token before is still there only right after that token's pass
        let Some(row) = self.last_h.checked_sub(sc.xa).map(|d| d as usize / SHOWN).filter(|&r| r < VT) else { return (p(self.h_ids) + 32, vec![]) };
        self.hush();
        let (source_row, place) = (row + self.last_n - 1, self.turn_place(pos)[0]);
        let target_cache: Vec<Ptr> = d.target_kv.iter().map(|&il| self.kv_base(il)).collect();
        let target_hist: Vec<Ptr> = d.target_index.iter().map(|&il| {
            let slot = sparse_index(il).expect("DFly target index layer is sparse");
            sc.snap + ((slot * VT + source_row) * TOP_K * 4) as Ptr
        }).collect();
        let target_hidden = sc.xa + (source_row * SHOWN) as Ptr;
        let turns = sc.turns_sparse;
        let proj = |mat: &model::Mat, x: Ptr, y: Ptr, width: usize, rows: usize, t: usize| {
            if mat.fmt == 0 {
                if t == 1 {
                    s.launch(k.d_q8, (rows.div_ceil(8) as u32, 1), 256, &Q8Args { w: mat.w, s: mat.s, x, y, k: width as i32, rows: rows as i32, scale: 1.0, bias: 0 });
                } else {
                    s.launch(k.p_q8, (rows.div_ceil(32) as u32, t.div_ceil(8) as u32), 256, &P8Args { w: mat.w, s: mat.s, x, y, bias: 0, k: width as i32, rows: rows as i32, t: t as i32, scale: 1.0 });
                }
            } else {
                s.launch(k.p_any, (rows.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: mat.w, x, y, bias: 0, fmt: mat.fmt, k: width as i32, rows: rows as i32, t: t as i32, stride: rows as i32, scale: 1.0 });
            }
        };
        let glu = |g: &model::Mat, u: &model::Mat, x: Ptr, mid: Ptr, width: usize, rows: usize, t: usize| {
            if g.fmt == 0 && u.fmt == 0 {
                if t == 1 {
                    s.launch(k.d_q8_glu, (rows.div_ceil(8) as u32, 1), 256, &Q8GluArgs { gw: g.w, gs: g.s, uw: u.w, us: u.s, x, mid, k: width as i32, rows: rows as i32 });
                } else {
                    s.launch(k.p_q8_glu, (rows.div_ceil(8) as u32, 1), 256, &P8GluArgs { gw: g.w, gs: g.s, uw: u.w, us: u.s, x, mid, k: width as i32, rows: rows as i32, t: t as i32 });
                }
            } else {
                s.launch(k.p_any_glu, (rows.div_ceil(8) as u32, 1), 256, &PAnyGluArgs { gw: g.w, uw: u.w, x, mid, gfmt: g.fmt, ufmt: u.fmt, k: width as i32, rows: rows as i32, t: t as i32 });
            }
        };
        let norm = |x: Ptr, w: Ptr, y: Ptr, n: usize, rows: usize| {
            s.launch(k.d_rms_norm, (rows as u32, 1), 256, &RmsArgs { x, w, y, n: n as i32, rows: rows as i32, eps: NORM_EPS as f32 });
        };
        let mut phost = Vec::with_capacity(q * 3);
        for t in 0..q { let v = place + t as i32; phost.extend_from_slice(&[v, v, v]); }
        s.copy_h2d(sc.chunk_pos, phost.as_ptr() as _, q * 12);
        let mut idhost = vec![d.mask; q];
        idhost[0] = input;
        s.copy_h2d(sc.dl_ids, idhost.as_ptr() as _, q * 4);
        s.launch(k.d_draft_embed, (q as u32, 1), 128, &DraftEmbedArgs { table: m.embed_dev, ids: sc.dl_ids, y: sc.dl_h, t: q as i32, fmt: m.embed_fmt });
        norm(sc.dl_h, d.fusion_enorm, sc.dl_fusion, H, 1);
        norm(target_hidden, d.fusion_hnorm, sc.dl_fusion + (H * 4) as Ptr, H, 1);
        proj(&d.fusion_eh, sc.dl_fusion, sc.dl_fused, 2 * H, H, 1);
        s.launch(k.d_dfly_fuse, (1, 1), 256, &DFlyFuseArgs { h: sc.dl_h, fused: sc.dl_fused, gate: d.fusion_gate, gate1: d.fusion_gate1, gate2: d.fusion_gate2, q: q as i32 });
        if merged { self.guess_go(pos, place, &target_hist, &target_cache); }
        for (i, ly) in d.layers.iter().enumerate().take(if merged { 0 } else { d.layers.len() }) {
            norm(sc.dl_h, ly.norm, sc.dl_xn, H, q);
            proj(&ly.q_a, sc.dl_xn, sc.dl_qr_raw, H, QR, q);
            norm(sc.dl_qr_raw, ly.q_a_norm, sc.dl_qr, QR, q);
            proj(&ly.q_b, sc.dl_qr, sc.dl_qraw, QR, HEADS_SPARSE * KEY_MLA, q);
            s.launch(k.p_rope, (q as u32, 1), 32, &PRopeArgs { x: sc.dl_qraw, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: HEADS_SPARSE as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope: 1, t: q as i32 });
            if ly.k_b.fmt == 0 {
                if q == 1 {
                    s.launch(k.d_absorb_q, ((HEADS_SPARSE * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.dl_qraw, qcur: sc.dl_qcur, kw: ly.k_b.w, ks: ly.k_b.s, heads: HEADS_SPARSE as i32 });
                } else {
                    s.launch(k.p_absorb_q, ((HEADS_SPARSE * (KVR / 8)) as u32, q.div_ceil(4) as u32), 256, &PAbsorbArgs { qraw: sc.dl_qraw, qcur: sc.dl_qcur, kw: ly.k_b.w, ks: ly.k_b.s, heads: HEADS_SPARSE as i32, t: q as i32 });
                }
            } else {
                s.launch(k.p_absorb_q_any, ((HEADS_SPARSE * (KVR / 8)) as u32, q as u32), 256, &PAbsorbAnyArgs { qraw: sc.dl_qraw, qcur: sc.dl_qcur, kw: ly.k_b.w, ks: ly.k_b.s, heads: HEADS_SPARSE as i32, t: q as i32, kfmt: ly.k_b.fmt });
            }
            proj(&ly.kv_a, sc.dl_xn, sc.dl_kvraw, H, KEY_LEN, q);
            s.launch(k.d_mla_kv, (q as u32, 1), 256, &MlaKvArgs { raw: sc.dl_kvraw, norm: ly.kv_a_norm, out: sc.dl_kvchunk, turns, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: q as i32, mrope: 1 });
            let total = (q * KEY_LEN) as u32;
            s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.dl_kvchunk, dst: target_cache[i], pos0: pos as i32, n: q as i32, slots: 0 });
            let aa = DFlyAttnArgs { q: sc.dl_qcur, cache: target_cache[i], cells: target_hist[i], sinks: ly.sinks, vw: ly.v_b.w, vs: ly.v_b.s, out: sc.dl_attn_lat, n_hist: TOP_K as i32, pos: pos as i32, t: q as i32, vfmt: ly.v_b.fmt };
            if ly.v_b.fmt == 0 { s.launch(k.p_dfly_attn, (HEADS_SPARSE as u32, q as u32), 1024, &aa); }
            else { s.launch(k.p_dfly_attn_any, (HEADS_SPARSE as u32, q as u32), 1024, &aa); }
            proj(&ly.gate, sc.dl_xn, sc.dl_gate, H, HEADS_SPARSE * VAL_MLA, q);
            let flat = q * HEADS_SPARSE * VAL_MLA;
            s.launch(k.d_gate_mul, (flat.div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.dl_attn_lat, g: sc.dl_gate, n: flat as i32 });
            proj(&ly.output, sc.dl_attn_lat, sc.dl_attn_out, HEADS_SPARSE * VAL_MLA, H, q);
            norm(sc.dl_attn_out, ly.post_norm, sc.dl_ffn_out, H, q);
            let flat = q * H;
            s.launch(k.d_add, (flat.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_h, b: sc.dl_ffn_out, n: flat as i32 });
            norm(sc.dl_h, ly.ffn_norm, sc.dl_xn, H, q);
            glu(&ly.ffn_gate, &ly.ffn_up, sc.dl_xn, sc.dl_mid, H, draft::FFN, q);
            proj(&ly.ffn_down, sc.dl_mid, sc.dl_ffn_out, draft::FFN, H, q);
            s.launch(k.d_add, (flat.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_h, b: sc.dl_ffn_out, n: flat as i32 });
        }
        if !merged { norm(sc.dl_h, d.norm, sc.dl_out, H, q); }
        self.gemv(&m.head, sc.dl_out, sc.vocab, q);
        let inv_temp = luck.0;
        let mode = if inv_temp > 0.0 { 2 } else { 0 };
        for step in 0..q {
            let logits = sc.vocab + (step * LOGITS * 4) as Ptr;
            let hidden = sc.dl_out + (step * H * 4) as Ptr;
            if step == 0 { s.launch(k.d_token, (1, 1), 1, &TokenA { token: sc.dl_prev_tok, v: input }); }
            norm(hidden, d.corr_hnorm, sc.dl_cnorm, H, 1);
            s.launch(k.d_draft_embed, (1, 1), 128, &DraftEmbedArgs { table: m.embed_dev, ids: sc.dl_prev_tok, y: sc.dl_embed, t: 1, fmt: m.embed_fmt });
            norm(sc.dl_embed, d.corr_enorm, sc.dl_cnorm + (H * 4) as Ptr, H, 1);
            glu(&d.corr_gate, &d.corr_up, sc.dl_cnorm, sc.dl_corr_mid, 2 * H, H, 1);
            proj(&d.corr_down, sc.dl_corr_mid, sc.dl_corr_low, H, draft::RANK, 1);
            let scale = d.corr_scale[step];
            if d.corr_out.fmt == 0 {
                s.launch(k.d_q8, (model::VOCAB.div_ceil(8) as u32, 1), 256, &Q8Args { w: d.corr_out.w, s: d.corr_out.s, x: sc.dl_corr_low, y: sc.dl_delta, k: draft::RANK as i32, rows: model::VOCAB as i32, scale, bias: 0 });
            } else {
                s.launch(k.p_any, (model::VOCAB.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: d.corr_out.w, x: sc.dl_corr_low, y: sc.dl_delta, bias: 0, fmt: d.corr_out.fmt, k: draft::RANK as i32, rows: model::VOCAB as i32, t: 1, stride: model::VOCAB as i32, scale });
            }
            s.launch(k.d_add, (model::VOCAB.div_ceil(256) as u32, 1), 256, &AddArgs { a: logits, b: sc.dl_delta, n: model::VOCAB as i32 });
            let mut sa = SampleA { logits, red: sc.red, list: 0, token: sc.dl_prev_tok, out: 0, seq: step as u32 + 1, mode, top_k: 0, inv_temp, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] };
            sa.u[0] = luck.1.get(step).copied().unwrap_or(0.0);
            s.launch(k.s_max, (64, 1), 256, &sa);
            if mode == 2 { s.launch(k.s_gum, (64, 1), 256, &sa); }
            s.launch(k.d_dfly_take, (1, 1), 32, &DFlyTakeArgs { red: sc.red, token: sc.dl_prev_tok, slot: self.near.told as Ptr + (step * 4) as Ptr, mode });
            s.launch(k.d_dfly_conf, (1, 1), 256, &DFlyConfArgs { hidden, low: sc.dl_corr_low, w: d.conf_w, bias: d.conf_b, out: self.near.told as Ptr + ((DFLY_QMAX + step) * 4) as Ptr, scale });
        }
        let mut out = self.said(q, true);
        // A guess makes the pass longer whether it is right or not: those go along that are likely enough, by how often guesses like them were right.
        let mut all = 1.0;
        let good = out.iter().enumerate().take_while(|&(i, x)| { all *= self.trust[i][bin(x.1)]; all >= self.opt.bar }).count();
        let good = good.min(most);
        self.refused = out.get(good).filter(|_| good < most).copied();
        out.truncate(good);
        (p(self.h_ids) + 32, out)
    }
    fn restored(&self) { self.clear_pools(); }
    fn turned(&mut self) { self.clear_pools(); }
    fn share_test(&self) -> Result<String, String> { super::test::verify_share() }
    pub fn verify_indexer(&self) -> Result<String, String> { super::test::verify_indexer() }
}

#[repr(C)] #[derive(Clone, Copy)] struct RmsArgs { x: Ptr, w: Ptr, y: Ptr, n: i32, rows: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPreArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, cur: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcPostArgs { st: Ptr, cur: Ptr, post: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IhcHeadArgs { h: Ptr, f: Ptr, scale: Ptr, base: Ptr, y: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramNormArgs { rows: Ptr, norm: Ptr, valid: Ptr, y: Ptr, t: i32, row_stride: i32, row_bytes: i32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EngramKvArgs { w: Ptr, s: Ptr, r: Ptr, bias: Ptr, kv: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct EngramDeltaArgs { st: Ptr, kv: Ptr, gate: Ptr, pre_gamma: Ptr, hc_scale: Ptr, valid: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Q8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8VecArgs { w: Ptr, s: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Q8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct LookArgs { logits: Ptr, was: Ptr, bias: Ptr, now: Ptr, next: Ptr, fixed: Ptr, mail: Ptr, seq: u32, rate: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct RopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MlaKvArgs { raw: Ptr, norm: Ptr, out: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, mrope: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AbsorbArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GateArgs { a: Ptr, g: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnSwaArgs { q: Ptr, ring: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, pos: i32, start: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxStoreArgs { ik: Ptr, vw: Ptr, vs: Ptr, gw: Ptr, gs: Ptr, vf: Ptr, gf: Ptr, out: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct IdxPoolArgs { cache: Ptr, cells: Ptr, ape: Ptr, out: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PoolNormArgs { x: Ptr, w: Ptr, y: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxWArgs { w: Ptr, x: Ptr, out: Ptr, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct IdxScoreArgs { q: Ptr, keys: Ptr, w: Ptr, mask: Ptr, out: Ptr, n: i32, pos0: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct TopkArgs { scores: Ptr, pools: Ptr, tail: Ptr, out: Ptr, n: i32, pos0: i32, t: i32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedArgs { table: Ptr, y: Ptr, row: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PEmbedArgs { table: Ptr, ids: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct F32RowsArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct AddArgs { a: Ptr, b: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8Args { w: Ptr, s: Ptr, x: Ptr, y: Ptr, bias: Ptr, k: i32, rows: i32, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct P8GluArgs { gw: Ptr, gs: Ptr, uw: Ptr, us: Ptr, x: Ptr, mid: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct VProjArgs { lat: Ptr, vw: Ptr, vs: Ptr, out: Ptr, heads: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAnyArgs { w: Ptr, x: Ptr, y: Ptr, bias: Ptr, fmt: u32, k: i32, rows: i32, t: i32, stride: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAnyGluArgs { gw: Ptr, uw: Ptr, x: Ptr, mid: Ptr, gfmt: u32, ufmt: u32, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct HeadAnyArgs { w: Ptr, x: Ptr, y: Ptr, fmt: u32, k: i32, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PHeadAnyArgs { w: Ptr, x: Ptr, y: Ptr, fmt: u32, k: i32, rows: i32, t: i32, scale: f32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedAnyArgs { table: Ptr, y: Ptr, row: u32, fmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAbsorbAnyArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32, t: i32, kfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSwaAnyArgs { q: Ptr, ring: Ptr, fresh: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, starts: Ptr, pos0: i32, t: i32, vfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSparseAnyArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32, t: i32, vfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct PF32Args { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PSandwichArgs { x: Ptr, w: Ptr, st: Ptr, mix: Ptr, n: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRopeArgs { x: Ptr, turns: Ptr, pos: Ptr, p0: i32, p1: i32, p2: i32, n: i32, stride: i32, off: i32, mrope: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAbsorbArgs { qraw: Ptr, qcur: Ptr, kw: Ptr, ks: Ptr, heads: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PKvStoreArgs { src: Ptr, dst: Ptr, pos0: i32, n: i32, slots: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSwaArgs { q: Ptr, ring: Ptr, fresh: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, work: Ptr, starts: Ptr, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PAttnSparseArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_cells: i32, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIdxStoreArgs { ik: Ptr, vw: Ptr, vs: Ptr, gw: Ptr, gs: Ptr, vf: Ptr, gf: Ptr, out: Ptr, pos0: i32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PIdxWArgs { w: Ptr, x: Ptr, out: Ptr, scale: f32, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PHeadArgs { w: Ptr, x: Ptr, y: Ptr, k: i32, rows: i32, t: i32, scale: f32, stride: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Put4Args { x: Ptr, st: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteSharedArgs { logits: Ptr, bias: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteShareArgs { logits: Ptr, bias: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32, cpu: f32, gpu: f32, begin: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertsShared1Args { arena: Ptr, ram: Ptr, route: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertsShared2Args { arena: Ptr, ram: Ptr, route: Ptr, mid: Ptr, y: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct MergeSharedArgs { route: Ptr, gpu: Ptr, cpu: Ptr, flag: Ptr, y: Ptr, seq: u32, batch: u32, lost: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PRouteSArgs { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PHalfArgs { x: Ptr, y: Ptr, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroupsS1Args { groups: Ptr, tasks: Ptr, x: Ptr, mid: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGroupsS2Args { groups: Ptr, tasks: Ptr, mid: Ptr, part: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMergeSArgs { wts: Ptr, on: Ptr, part: Ptr, cpu: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct DFlyAttnArgs { q: Ptr, cache: Ptr, cells: Ptr, sinks: Ptr, vw: Ptr, vs: Ptr, out: Ptr, n_hist: i32, pos: i32, t: i32, vfmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct DraftEmbedArgs { table: Ptr, ids: Ptr, y: Ptr, t: i32, fmt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct DFlyFuseArgs { h: Ptr, fused: Ptr, gate: Ptr, gate1: Ptr, gate2: Ptr, q: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DFlyTakeArgs { red: Ptr, token: Ptr, slot: Ptr, mode: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct DFlyConfArgs { hidden: Ptr, low: Ptr, w: Ptr, bias: Ptr, out: Ptr, scale: f32 }

// ---------------------------------------------------------------- Engram rows, cache positions, layout helpers
pub fn row_ids(table: &EngramTable, near: NearWords) -> ([u32; ROWS_PER_TOKEN], [f32; ENGRAM_COLS]) {
    let (ids, valid) = table.all(near);
    let mut flat = [0u32; ROWS_PER_TOKEN];
    for m in 0..ENGRAM_MODULES { flat[m * ENGRAM_COLS..(m + 1) * ENGRAM_COLS].copy_from_slice(&ids[m]); }
    (flat, valid)
}
pub fn many_ids(table: &EngramTable, nears: &[NearWords]) -> (Vec<u32>, Vec<[f32; ENGRAM_COLS]>) {
    let mut ids = Vec::with_capacity(nears.len() * ROWS_PER_TOKEN);
    let mut valids = Vec::with_capacity(nears.len());
    for &w in nears { let (a, v) = row_ids(table, w); ids.extend_from_slice(&a); valids.push(v); }
    (ids, valids)
}
pub const KV_BYTES: usize = KEY_LEN * 2;
pub const SWA_RING: usize = 16384; // room for the scores of a head
pub const SPARSE_LAYERS: usize = INDEXER_LAYERS.len();
pub const IDX_F16: usize = 2 * INDEXER_KEY;
pub const IDX_BYTES: usize = IDX_F16 * 2;
pub const ROPE_TURNS: usize = ROT / 2;
pub fn sparse_index(il: usize) -> Option<usize> { INDEXER_LAYERS.iter().position(|&b| b == il) }
pub fn picture_position(base: i32, ow: usize, oh: usize, i: usize) -> [i32; 3] { assert!(i < (ow + 1) * oh); let nx = ow + 1; [base, base + (i / nx) as i32, base + (i % nx) as i32] }
pub fn picture_advance(ow: usize, oh: usize) -> i32 { (ow + 1).max(oh) as i32 }
/// The longest chat that `free` bytes of VRAM less `reserve` have room for beside a GiB for everything else.
pub fn context_limit(free: usize, reserve: usize, model_ctx: usize) -> usize {
    (free.saturating_sub(reserve).saturating_sub(1 << 30) / (KV_BLOCK / KV_POS + 32)).max(1).min(model_ctx)
}
pub fn rope_turns(base: f64) -> Vec<f64> { (0..ROPE_TURNS).map(|i| base.powf(-2.0 * i as f64 / ROT as f64) / (2.0 * std::f64::consts::PI)).collect() }

pub struct LookNear { ring: *mut u8, slots: usize, at: Cell<usize> }
unsafe impl Send for LookNear {}
unsafe impl Sync for LookNear {}
impl LookNear {
    pub fn new(slots: usize) -> LookNear { assert!(slots > 0); let ring = hip::host_alloc(slots * NEAR_BYTES, true); LookNear { ring, slots, at: Cell::new(0) } }
    pub fn slot(&self) -> *mut u8 { let i = self.at.get(); self.at.set((i + 1) % self.slots); unsafe { self.ring.add(i * NEAR_BYTES) } }
    pub fn bytes(&self) -> *mut u8 { self.ring }
    pub fn fetch(&self, rows: &crate::rows::Rows, table: &EngramTable, near: NearWords) -> (Arc<Fetched>, [f32; ENGRAM_COLS], *mut u8) {
        let p = self.slot(); let (ids, valid) = row_ids(table, near); (rows.fetch(&ids, Some(p)), valid, p)
    }
    pub fn fetch_into(&self, rows: &crate::rows::Rows, table: &EngramTable, near: NearWords, to: *mut u8) -> (Arc<Fetched>, [f32; ENGRAM_COLS]) {
        let (ids, valid) = row_ids(table, near); (rows.fetch(&ids, Some(to)), valid)
    }
    pub fn fetch_many(&self, rows: &crate::rows::Rows, table: &EngramTable, nears: &[NearWords], to: *mut u8) -> (Arc<Fetched>, Vec<[f32; ENGRAM_COLS]>) {
        let (ids, valids) = many_ids(table, nears); (rows.fetch(&ids, Some(to)), valids)
    }
}
impl Drop for LookNear { fn drop(&mut self) { hip::host_free(self.ring); } }
pub fn chunk(tokens: usize) -> *mut u8 { hip::host_alloc(tokens * NEAR_BYTES, true) }
pub fn chunk_free(p: *mut u8) { hip::host_free(p); }

/// The place of token number `at` for the turns, in a chat with these pictures: one's tokens share places, and what follows goes on behind them.
fn place_in(pictures: &[(usize, Arc<Picture>)], at: usize) -> [i32; 3] {
    let saved: usize = pictures.iter().filter(|(from, p)| from + p.tokens() <= at).map(|(_, p)| p.tokens() - picture_advance(p.gw, p.gh) as usize).sum();
    match pictures.iter().find(|(from, p)| (*from..from + p.tokens()).contains(&at)) {
        Some((from, p)) => picture_position((from - saved) as i32, p.gw, p.gh, at - from),
        None => [(at - saved) as i32; 3],
    }
}
/// Where the latent keys of a layer begin in a chat's first block; layer BLOCKS is the guesser that some files have.
const fn kv_at(layer: usize) -> usize { layer * KV_POS * KV_BYTES }
/// The same for the indexer's rows of sparse layer number `i`, and for its pooled keys; number SPARSE_LAYERS is the guesser.
const fn idx_at(i: usize) -> usize { kv_at(BLOCKS + 1) + i * KV_POS * IDX_BYTES }
const fn pool_at(i: usize) -> usize { idx_at(SPARSE_LAYERS + 1) + i * POOL_POS * POOL_BYTES }

impl Engine {
    /// The present chat's `place_in`.
    fn turn_place(&self, at: usize) -> [i32; 3] { place_in(&self.pictures, at) }
    fn first_block(&self) -> Ptr { self.kv_end - KV_BLOCK as Ptr }
    fn kv_base(&self, layer: usize) -> Ptr { self.first_block() + kv_at(layer) as Ptr }
    fn idx_base(&self, i: usize) -> Ptr { self.first_block() + idx_at(i) as Ptr }
    fn pool_base(&self, i: usize) -> Ptr { self.first_block() + pool_at(i) as Ptr }
    /// Which pools of sparse layer `i` a pass of `n` tokens of a chat from `pos` on has to make: from one to before another. A pool with a row of its own, or with
    /// one of a pass before whose guess was wrong, is made anew.
    fn new_pools(&self, chat: usize, i: usize, pos: usize, n: usize) -> (usize, usize) {
        let all = (pos + n - 1) / KPOOL;
        let had = std::mem::replace(&mut self.chats[chat].own.pool_filled.borrow_mut()[i], all);
        (had.min(pos / KPOOL), all)
    }
    /// Makes the pooled keys `from` to `to` - 1 of sparse layer number `i`, a block at a time, for the chat whose first block is at `base`.
    fn fill_pools(&self, base: Ptr, pictures: &[(usize, Arc<Picture>)], i: usize, ix: &model::Indexer, from: usize, to: usize, mrope: i32) {
        let (k, s, sc) = (self.k, self.main, &self.sc);
        let mut at = from;
        while at < to {
            let n = (POOL_POS - at % POOL_POS).min(to - at);
            let keys = row_at(base + pool_at(i) as Ptr, at, POOL_POS, POOL_BYTES);
            let places: Vec<[i32; 3]> = (at..at + n).map(|p| place_in(pictures, p * KPOOL)).collect();
            s.copy_h2d(sc.pool_pos, places.as_ptr() as _, n * 12);
            s.launch(k.d_indexer_pool, ((n as u32).div_ceil(8), 1), 256, &IdxPoolArgs { cache: base + idx_at(i) as Ptr, cells: sc.pool_cells + (at * KPOOL * 4) as Ptr, ape: ix.comp_ape, out: sc.pool_raw, n: n as i32 });
            s.launch(k.d_pool_norm, ((n as u32).div_ceil(8), 1), 256, &PoolNormArgs { x: sc.pool_raw, w: ix.comp_norm, y: keys, n: n as i32 });
            s.launch(k.d_rope, (n as u32, 1), 32, &RopeArgs { x: keys, turns: sc.turns_sparse, pos: sc.pool_pos, p0: 0, p1: 0, p2: 0, n: n as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope });
            at += n;
        }
    }
    fn gemv(&self, m: &OutHead, x: Ptr, y: Ptr, t: usize) {
        if m.fmt == 0 {
            if t == 1 {
                self.main.launch(self.k.d_head_bf16, (m.n.div_ceil(32) as u32, 1), 256, &HeadArgs { w: m.w, x, y, k: m.k as i32, rows: m.n as i32, scale: 1.0 });
            } else {
                self.main.launch(self.k.p_head_bf16, (m.n.div_ceil(32) as u32, 1), 256, &PHeadArgs { w: m.w, x, y, k: m.k as i32, rows: m.n as i32, t: t as i32, scale: 1.0, stride: LOGITS as i32 });
            }
        } else if t == 1 {
            self.main.launch(self.k.d_head_any, (m.n.div_ceil(8) as u32, 1), 256, &HeadAnyArgs { w: m.w, x, y, fmt: m.fmt, k: m.k as i32, rows: m.n as i32, scale: 1.0 });
        } else {
            self.main.launch(self.k.p_head_any, (m.n.div_ceil(8) as u32, 1), 256, &PHeadAnyArgs { w: m.w, x, y, fmt: m.fmt, k: m.k as i32, rows: m.n as i32, t: t as i32, scale: 1.0, stride: LOGITS as i32 });
        }
    }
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
    fn hidden(&self, t: usize) {
        let model = &self.m;
        let sc = &self.sc;
        let hm = &model.head_hc;
        self.main.launch(self.k.d_ihc_head, (t as u32, 1), 256, &IhcHeadArgs { h: sc.st, f: hm.func, scale: hm.scale, base: hm.base, y: sc.cur_h, n: H as i32, t: t as i32 });
        self.main.launch(self.k.d_rms_norm, (t as u32, 1), 256, &RmsArgs { x: sc.cur_h, w: model.output_norm, y: sc.xa, n: H as i32, rows: t as i32, eps: NORM_EPS as f32 });
    }
    /// Fills the nextn drafter's sparse and pooled-indexer caches for `n <= DFLY_QMAX` context pairs.
    /// `pos` points at the n rows of 3 x i32 M-RoPE positions for those pairs.
    #[allow(clippy::too_many_arguments)]
    fn nextn_cache_pairs(&self, nx: &draft::Nextn, ids: Ptr, hs: Ptr, pos: Ptr, n: usize, at: usize) {
        if n == 0 { return; }
        assert!(n <= DFLY_QMAX, "nextn cache batch is too wide");
        let (m, sc, k, s) = (&self.m, &self.sc, self.k, self.main);
        let mrope = (m.rope_sections || !self.pictures.is_empty()) as i32;
        let norm = |x: Ptr, w: Ptr, y: Ptr, width: usize| {
            s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x, w, y, n: width as i32, rows: n as i32, eps: NORM_EPS as f32 });
        };
        let proj = |w: &model::Mat, x: Ptr, y: Ptr, width: usize, rows: usize| {
            if w.fmt == 0 && n == 1 {
                s.launch(k.d_q8, (rows.div_ceil(8) as u32, 1), 256, &Q8Args { w: w.w, s: w.s, x, y, k: width as i32, rows: rows as i32, scale: 1.0, bias: 0 });
            } else {
                s.launch(k.p_q8, (rows.div_ceil(32) as u32, n.div_ceil(8) as u32), 256, &P8Args { w: w.w, s: w.s, x, y, bias: 0, k: width as i32, rows: rows as i32, t: n as i32, scale: 1.0 });
            }
        };
        s.launch(k.d_draft_embed, (n as u32, 1), 128, &DraftEmbedArgs { table: m.embed_dev, ids, y: sc.dl_h, t: n as i32, fmt: m.embed_fmt });
        norm(sc.dl_h, nx.enorm, sc.dl_xn, H);
        norm(hs, nx.hnorm, sc.dl_ffn_out, H);
        proj(&nx.join_e, sc.dl_xn, sc.dl_h, H, H);
        proj(&nx.join_h, sc.dl_ffn_out, sc.dl_attn_out, H, H);
        let flat = n * H;
        s.launch(k.d_add, (flat.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_h, b: sc.dl_attn_out, n: flat as i32 });
        norm(sc.dl_h, nx.attn.norm, sc.dl_xn, H);
        proj(&nx.attn.kv_a_mqa, sc.dl_xn, sc.dl_kvraw, H, KEY_LEN);
        s.launch(k.d_mla_kv, (n as u32, 1), 256, &MlaKvArgs { raw: sc.dl_kvraw, norm: nx.attn.kv_a_norm, out: sc.dl_kvchunk, turns: sc.turns_sparse, pos, p0: 0, p1: 0, p2: 0, n: n as i32, mrope });
        let total = (n * KEY_LEN) as u32;
        s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.dl_kvchunk, dst: self.kv_base(BLOCKS), pos0: at as i32, n: n as i32, slots: 0 });
        let ix = nx.attn.indexer.as_ref().expect("nextn has an indexer");
        proj(&ix.attn_k, sc.dl_xn, sc.dl_qr_raw, H, INDEXER_KEY);
        norm(sc.dl_qr_raw, ix.k_norm, sc.dl_qr, INDEXER_KEY);
        if n == 1 {
            s.launch(k.d_indexer_store, ((2 * INDEXER_KEY / 8) as u32, 1), 256, &IdxStoreArgs { ik: sc.dl_qr, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: row_at(self.idx_base(SPARSE_LAYERS), at, KV_POS, IDX_BYTES) });
        } else {
            s.launch(k.p_indexer_store, ((2 * INDEXER_KEY / 8) as u32, n as u32), 256, &PIdxStoreArgs { ik: sc.dl_qr, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: self.idx_base(SPARSE_LAYERS), pos0: at as i32, t: n as i32 });
        }
    }
    /// One nextn/MTP transformer step at pair position `pos`: fills its cache row there and leaves the
    /// head-normalized hidden state in `sc.n_hid` for the LM head and the next draft step.
    fn nextn_forward(&self, nx: &draft::Nextn, ids: Ptr, hs: Ptr, pos: usize, rope_pos: i32) {
        let (m, sc, k, s) = (&self.m, &self.sc, self.k, self.main);
        let mrope = (m.rope_sections || !self.pictures.is_empty()) as i32;
        let p3 = [rope_pos; 3];
        s.copy_h2d(sc.chunk_pos, p3.as_ptr() as _, 12);
        let norm1 = |x: Ptr, w: Ptr, y: Ptr, width: usize| {
            s.launch(k.d_rms_norm, (1, 1), 256, &RmsArgs { x, w, y, n: width as i32, rows: 1, eps: NORM_EPS as f32 });
        };
        let proj = |w: &model::Mat, x: Ptr, y: Ptr, width: usize, rows: usize| {
            if w.fmt == 0 {
                s.launch(k.d_q8, (rows.div_ceil(8) as u32, 1), 256, &Q8Args { w: w.w, s: w.s, x, y, k: width as i32, rows: rows as i32, scale: 1.0, bias: 0 });
            } else {
                s.launch(k.p_q8, (rows.div_ceil(32) as u32, 1), 256, &P8Args { w: w.w, s: w.s, x, y, bias: 0, k: width as i32, rows: rows as i32, t: 1, scale: 1.0 });
            }
        };
        s.launch(k.d_draft_embed, (1, 1), 128, &DraftEmbedArgs { table: m.embed_dev, ids, y: sc.dl_embed, t: 1, fmt: m.embed_fmt });
        norm1(sc.dl_embed, nx.enorm, sc.dl_h, H);
        norm1(hs, nx.hnorm, sc.dl_xn, H);
        proj(&nx.join_e, sc.dl_h, sc.dl_fused, H, H);
        proj(&nx.join_h, sc.dl_xn, sc.dl_attn_out, H, H);
        s.launch(k.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_fused, b: sc.dl_attn_out, n: H as i32 });
        norm1(sc.dl_fused, nx.attn.norm, sc.dl_xn, H);
        let att = &nx.attn;
        proj(&att.q_a, sc.dl_xn, sc.dl_qr_raw, H, QR);
        norm1(sc.dl_qr_raw, att.q_a_norm, sc.dl_qr, QR);
        proj(&att.q_b, sc.dl_qr, sc.dl_qraw, QR, HEADS_SPARSE * KEY_MLA);
        s.launch(k.p_rope, (1, 1), 32, &PRopeArgs { x: sc.dl_qraw, turns: sc.turns_sparse, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: HEADS_SPARSE as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: 1 });
        s.launch(k.d_absorb_q, ((HEADS_SPARSE * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.dl_qraw, qcur: sc.dl_qcur, kw: att.k_b.w, ks: att.k_b.s, heads: HEADS_SPARSE as i32 });
        proj(&att.kv_a_mqa, sc.dl_xn, sc.dl_kvraw, H, KEY_LEN);
        s.launch(k.d_mla_kv, (1, 1), 256, &MlaKvArgs { raw: sc.dl_kvraw, norm: att.kv_a_norm, out: sc.dl_kvchunk, turns: sc.turns_sparse, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: 1, mrope });
        s.launch(k.p_kv_store, (KEY_LEN.div_ceil(256) as u32, 1), 256, &PKvStoreArgs { src: sc.dl_kvchunk, dst: self.kv_base(BLOCKS), pos0: pos as i32, n: 1, slots: 0 });
        let ix = att.indexer.as_ref().expect("nextn has an indexer");
        proj(&ix.attn_q_b, sc.dl_qr, sc.dl_attn_out, QR, INDEXER_HEADS * INDEXER_KEY);
        s.launch(k.p_rope, (1, 1), 32, &PRopeArgs { x: sc.dl_attn_out, turns: sc.turns_sparse, pos: sc.chunk_pos, p0: 0, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope, t: 1 });
        proj(&ix.attn_k, sc.dl_xn, sc.dl_qr_raw, H, INDEXER_KEY);
        norm1(sc.dl_qr_raw, ix.k_norm, sc.dl_qr, INDEXER_KEY);
        s.launch(k.d_indexer_store, ((2 * INDEXER_KEY / 8) as u32, 1), 256, &IdxStoreArgs { ik: sc.dl_qr, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: row_at(self.idx_base(SPARSE_LAYERS), pos, KV_POS, IDX_BYTES) });
        let iw_scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
        s.launch(k.d_indexer_weights, (1, 1), 256, &IdxWArgs { w: ix.proj, x: sc.dl_xn, out: sc.idx_w, scale: iw_scale });
        let max_pool = sc.ctx.div_ceil(KPOOL).max(1) + 1;
        let max_sel = pos / KPOOL;
        let own = &self.chats[self.cur].own;
        let filled = own.n_pool_filled.get().min(max_sel);
        self.fill_pools(self.first_block(), &self.pictures, SPARSE_LAYERS, ix, filled, max_sel, mrope);
        own.n_pool_filled.set(max_sel);
        if max_sel > 0 {
            let g = max_sel as u32;
            s.launch(k.d_indexer_score, (g.div_ceil(8), 1), 256, &IdxScoreArgs { q: sc.dl_attn_out, keys: self.pool_base(SPARSE_LAYERS), w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: max_sel as i32, pos0: pos as i32, t: 1, stride: max_pool as i32 });
        }
        let b0 = ((pos / KPOOL) * KPOOL) as u32;
        let p = pos as u32;
        let tail = [b0, (b0 + 1).min(p), (b0 + 2).min(p), (b0 + 3).min(p)];
        s.copy_h2d(sc.tail, tail.as_ptr() as _, 16);
        s.launch(k.d_indexer_topk, (1, 1), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail, out: sc.selected, n: max_sel as i32, pos0: pos as i32, t: 1, stride: max_pool as i32 });
        s.launch(k.d_attn_sparse, (HEADS_SPARSE as u32, 1), 1024, &AttnSparseArgs { q: sc.dl_qcur, cache: self.kv_base(BLOCKS), cells: sc.selected, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.dl_attn_lat, n_cells: TOP_K as i32 });
        proj(&att.gate, sc.dl_xn, sc.dl_gate, H, HEADS_SPARSE * VAL_MLA);
        s.launch(k.d_gate_mul, ((HEADS_SPARSE * VAL_MLA).div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.dl_attn_lat, g: sc.dl_gate, n: (HEADS_SPARSE * VAL_MLA) as i32 });
        proj(&att.output, sc.dl_attn_lat, sc.dl_attn_out, HEADS_SPARSE * VAL_MLA, H);
        norm1(sc.dl_attn_out, att.post_norm, sc.dl_ffn_out, H);
        s.launch(k.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_fused, b: sc.dl_ffn_out, n: H as i32 });
        norm1(sc.dl_fused, nx.ffn_norm, sc.dl_xn, H);
        proj(&nx.moe.routed_down, sc.dl_xn, sc.dl_attn_lat, H, LATENT);
        s.launch(k.d_f32_rows, (EXPERTS.div_ceil(8) as u32, 1), 256, &F32RowsArgs { w: nx.moe.router, x: sc.dl_xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32 });
        let mut lat_in = vec![0f32; LATENT];
        let mut logits = vec![0f32; EXPERTS];
        let mut bias = vec![0f32; EXPERTS];
        s.copy_d2h(lat_in.as_mut_ptr() as _, sc.dl_attn_lat, LATENT * 4);
        s.copy_d2h(logits.as_mut_ptr() as _, sc.route_logits, EXPERTS * 4);
        s.copy_d2h(bias.as_mut_ptr() as _, nx.moe.bias, EXPERTS * 4);
        s.sync();
        let mut p = vec![0f32; EXPERTS];
        for i in 0..EXPERTS { p[i] = 1.0 / (1.0 + (-logits[i]).exp()); }
        let mut order: Vec<usize> = (0..EXPERTS).collect();
        order.sort_by(|&a, &b| (p[b] + bias[b]).total_cmp(&(p[a] + bias[a])).then(a.cmp(&b)));
        order.truncate(KX);
        let sum: f32 = order.iter().map(|&e| p[e]).sum();
        let denom = sum.max(NORM_CLAMP as f32);
        // The 16 experts run on the pool, one job each; the merge keeps the expert order.
        let mut lat_out = vec![0f32; LATENT];
        let mut ys = vec![0f32; KX * LATENT];
        let wts: Vec<f32> = order.iter().map(|&e| p[e] / denom * EXPERT_SCALE as f32).collect();
        let (inp, outp) = (lat_in.as_ptr() as usize, ys.as_mut_ptr() as usize);
        self.pool.run(KX, &|j| unsafe {
            thread_local! { static TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
            TMP.with(|tmp| maths::expert(m.weights(MOE * EXPERTS + order[j]), &[inp as *const f32], &[(outp as *mut f32).add(j * LATENT)], &mut tmp.borrow_mut()));
        });
        for j in 0..KX {
            let w = wts[j];
            let y = &ys[j * LATENT..(j + 1) * LATENT];
            for i in 0..LATENT { lat_out[i] += w * y[i]; }
        }
        s.copy_h2d(sc.dl_attn_lat, lat_out.as_ptr() as _, LATENT * 4);
        proj(&nx.moe.routed_up, sc.dl_attn_lat, sc.dl_attn_out, LATENT, H);
        s.launch(k.d_q8_glu, (M.div_ceil(8) as u32, 1), 256, &Q8GluArgs { gw: nx.moe.shared_gate.w, gs: nx.moe.shared_gate.s, uw: nx.moe.shared_up.w, us: nx.moe.shared_up.s, x: sc.dl_xn, mid: sc.dl_mid, k: H as i32, rows: M as i32 });
        proj(&nx.moe.shared_down, sc.dl_mid, sc.dl_ffn_out, M, H);
        s.launch(k.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_attn_out, b: sc.dl_ffn_out, n: H as i32 });
        norm1(sc.dl_attn_out, nx.post_ffw_norm, sc.dl_ffn_out, H);
        s.launch(k.d_add, (H.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.dl_fused, b: sc.dl_ffn_out, n: H as i32 });
        norm1(sc.dl_fused, nx.head_norm, sc.n_hid, H);
    }
    fn draft_nextn(&mut self, nx: &draft::Nextn, input: u32, most: usize, luck: (f32, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        const NEXTN_DRAFTS: usize = 3;
        let q = most.min(NEXTN_DRAFTS).min(VT - 1);
        if q == 0 || self.last_n == 0 || self.last_n > VT { return (p(self.h_ids) + 32, vec![]); }
        let c = self.new_pairs(input);
        let last_pos = self.pairs + c - 1;
        if last_pos + q >= self.sc.ctx { return (p(self.h_ids) + 32, vec![]); }
        let m = self.m.clone();
        let ids = self.pair_ids();
        if c > 1 { self.nextn_cache_pairs(nx, ids, self.last_h, self.pair_places(self.pairs, c - 1), c - 1, self.pairs); }
        let rope0 = self.turn_place(last_pos)[0];
        let (sc, k, s) = (self.sc, self.k, self.main);
        self.hush();
        s.launch(k.d_token, (1, 1), 1, &TokenA { token: sc.dl_prev_tok, v: input });
        self.nextn_forward(nx, sc.dl_prev_tok, self.last_h + ((c - 1) * H * 4) as Ptr, last_pos, rope0);
        let inv_temp = luck.0;
        let mode = if inv_temp > 0.0 { 2 } else { 0 };
        for step in 0..q {
            self.gemv(&m.head, sc.n_hid, sc.vocab, 1);
            let mut sa = SampleA { logits: sc.vocab, red: sc.red, list: 0, token: sc.dl_prev_tok, out: 0, seq: step as u32 + 1, mode, top_k: 0, inv_temp, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] };
            sa.u[0] = luck.1.get(step).copied().unwrap_or(0.0);
            s.launch(k.s_max, (64, 1), 256, &sa);
            if mode == 2 { s.launch(k.s_gum, (64, 1), 256, &sa); }
            s.launch(k.d_dfly_take, (1, 1), 32, &DFlyTakeArgs { red: sc.red, token: sc.dl_prev_tok, slot: self.near.told as Ptr + (step * 4) as Ptr, mode });
            if step + 1 < q { self.nextn_forward(nx, sc.dl_prev_tok, sc.n_hid, last_pos + 1 + step, rope0 + 1 + step as i32); }
        }
        self.pairs += c;
        let out = self.said(q, false);
        (p(self.h_ids) + 32, out)
    }
    fn expert_shape(&self, _: usize) -> (usize, u32, Kernel, Kernel) { (XT.0, XT.1, self.k.p_groups_s1, self.k.p_groups_s2) }
    /// The kernels for both halves of an expert of this kind, for prompts.
    fn prompt_experts(&self, kind: u16) -> (Kernel, Kernel) {
        let (k, formats) = (self.k, model::Model::kernel_kind(kind) as u32);
        let tight = |shifts: &[u32]| shifts.iter().all(|s| super::kq::is_tight(formats >> s & 31));
        if !model::Model::is_any_kind(kind) { return (k.p_groups_s1_wmma, k.p_groups_s2_wmma); }
        // gate, up and down: see any_gate_m in hy4.cpp
        (if tight(&[0, 5]) { k.p_groups_s1_tight_wmma } else { k.p_groups_s1_any_wmma }, if tight(&[10]) { k.p_groups_s2_tight_wmma } else { k.p_groups_s2_any_wmma })
    }
    fn run_experts(&self, layer: usize, b: &Batch, _: (usize, u32, Kernel, Kernel)) {
        let n = (b.g1 - b.g0) as u32;
        if n == 0 { return; }
        let (sc, m) = (&self.sc, &self.m);
        let groups = sc.groups + (b.g0 * 16) as Ptr;
        let tasks = sc.tasks + (b.t0 * 4) as Ptr;
        let kind = model::Model::kernel_kind(m.kinds[layer]);
        let (first, second) = self.prompt_experts(m.kinds[layer]);
        self.main.launch(first, (XM.div_ceil(128) as u32, n), 256, &PGroupsS1Args { groups, tasks, x: sc.lat16, mid: sc.expert_mid, kind });
        self.main.launch(second, (LATENT.div_ceil(256) as u32, n), 256, &PGroupsS2Args { groups, tasks, mid: sc.expert_mid, part: sc.part, kind });
    }

    /// Runs all 42 blocks for `toks` starting at token position `pos0`.
    /// `decode`: routed experts go through the shared mailbox service; otherwise through `self.experts()`.
    /// The tokens `toks` of the present chat from `pos0` on, a part of a prompt or a token and what was guessed to follow; or those of several chats,
    /// as `rows` says, each at a position of its own.
    fn eval_batch(&mut self, toks: &[u32], pos0: usize, decode: bool, rows: Option<&Rows>) {
        let n = toks.len();
        assert!(n >= 1 && n <= 16384, "Hy4 batch holds 1 to 16384 tokens");
        let model = self.m.clone();
        let posv: Vec<[i32; 3]> = match rows {
            None => (pos0..pos0 + n).map(|i| self.turn_place(i)).collect(),
            Some(r) => r.spots().map(|(chat, row)| place_in(&self.chats[chat].pictures, r.pos[row])).collect(),
        };
        // The window counts words, and those of a picture one by one, although they share a position: as Tencent's code for vLLM and SGLang does.
        let starts: Vec<i32> = (pos0..pos0 + n).map(|i| (i + 1).saturating_sub(model::SWA) as i32).collect();
        let front = (decode && n <= MOST_TOKENS && self.front_ready()).then(|| {
            let mut t = Front { n, mrope: (model.rope_sections || posv.iter().any(|p| p[0] != p[1] || p[0] != p[2])) as i32, ..Front::default() };
            match rows {
                None => for i in 0..n { t.spots[i] = Spot { chat: self.cur, base: self.first_block(), at: pos0 + i, place: posv[i] }; },
                Some(r) => for (chat, i) in r.spots() { t.spots[i] = Spot { chat, base: r.kv[i] - KV_BLOCK as Ptr, at: r.pos[i], place: posv[i] }; },
            }
            t
        });
        assert!(rows.is_none() || front.is_some(), "only a merged launch takes several chats");
        let sc = self.sc;
        let (s, k) = (self.main, self.k);
        let proj = |m: &model::Mat, x: Ptr, y: Ptr, bias: Ptr, width: usize, rows: usize, t: usize| {
            if m.fmt == 0 {
                if t == 1 {
                    s.launch(k.d_q8, (rows.div_ceil(8) as u32, 1), 256, &Q8Args { w: m.w, s: m.s, x, y, k: width as i32, rows: rows as i32, scale: 1.0, bias });
                } else if t <= VT {
                    s.launch(k.p_q8, (rows.div_ceil(32) as u32, t.div_ceil(8) as u32), 256, &P8Args { w: m.w, s: m.s, x, y, bias, k: width as i32, rows: rows as i32, t: t as i32, scale: 1.0 });
                } else {
                    s.launch(k.p_q8_wmma, (t.div_ceil(128) as u32, rows.div_ceil(256) as u32), 256, &P8Args { w: m.w, s: m.s, x, y, bias, k: width as i32, rows: rows as i32, t: t as i32, scale: 1.0 });
                }
            } else {
                s.launch(k.p_any, (rows.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: m.w, x, y, bias, fmt: m.fmt, k: width as i32, rows: rows as i32, t: t as i32, stride: rows as i32, scale: 1.0 });
            }
        };
        let glu = |g: &model::Mat, u: &model::Mat, x: Ptr, mid: Ptr, width: usize, rows: usize, t: usize| {
            if g.fmt == 0 && u.fmt == 0 {
                if t == 1 {
                    s.launch(k.d_q8_glu, (rows.div_ceil(8) as u32, 1), 256, &Q8GluArgs { gw: g.w, gs: g.s, uw: u.w, us: u.s, x, mid, k: width as i32, rows: rows as i32 });
                } else if t <= VT {
                    s.launch(k.p_q8_glu, (rows.div_ceil(8) as u32, 1), 256, &P8GluArgs { gw: g.w, gs: g.s, uw: u.w, us: u.s, x, mid, k: width as i32, rows: rows as i32, t: t as i32 });
                } else {
                    s.launch(k.p_q8_glu_wmma, (t.div_ceil(128) as u32, rows.div_ceil(128) as u32), 256, &P8GluArgs { gw: g.w, gs: g.s, uw: u.w, us: u.s, x, mid, k: width as i32, rows: rows as i32, t: t as i32 });
                }
            } else {
                s.launch(k.p_any_glu, (rows.div_ceil(8) as u32, 1), 256, &PAnyGluArgs { gw: g.w, uw: u.w, x, mid, gfmt: g.fmt, ufmt: u.fmt, k: width as i32, rows: rows as i32, t: t as i32 });
            }
        };
        let mrope = front.as_ref().map_or((model.rope_sections || !self.pictures.is_empty()) as i32, |t| t.mrope);
        let pos_host: Vec<i32> = posv.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let start_host: Vec<i32> = starts.clone();
        let mut tails = Vec::with_capacity(n * 4);
        let mut nears = Vec::with_capacity(n);
        for i in 0..n {
            let abs = pos0 + i;
            let b0 = (abs / KPOOL * KPOOL) as u32;
            tails.extend_from_slice(&[b0, (b0 + 1).min(abs as u32), (b0 + 2).min(abs as u32), (b0 + 3).min(abs as u32)]);
            if rows.is_none() {
                let prev = |q: usize| if q >= pos0 { toks[q - pos0] } else { self.tokens[q] };
                nears.push([Some(toks[i]), abs.checked_sub(1).map(prev), abs.checked_sub(2).map(prev)]);
            }
        }
        if let Some(r) = rows {
            for (chat, i) in r.spots() {
                let (own, at) = (&self.chats[chat].tokens, r.pos[i]);
                let prev = |q: usize| if q >= own.len() { toks[i - (at - q)] } else { own[q] };
                nears.push([Some(toks[i]), at.checked_sub(1).map(prev), at.checked_sub(2).map(prev)]);
            }
        }
        let row_bytes = model.rows.row();
        let near_bytes = row_bytes * ROWS_PER_TOKEN;
        /// Puts numbers at their place among the inputs of a token pass.
        fn put<T: Copy>(to: usize, v: &[T]) { unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), to as *mut T, v.len()) }; }
        // One Engram row-id pass per chunk: a chunk reuses the ids its predecessor computed for its prefetch, else computes them here.
        let reuse = if decode { None } else { self.near.pending.take().filter(|p| p.0 == toks).map(|p| (p.1, p.2)) };
        let (eng_ids, valids) = match reuse { Some(x) => x, None => many_ids(&model.table, &nears) };
        let flat_valid: Vec<f32> = valids.iter().flat_map(|v| v.iter().copied()).collect();
        let next = if decode { None } else { Some(std::mem::take(&mut self.near.next)) };
        if !decode { self.near_chunk_ids(toks, pos0, &eng_ids); }
        let ids: Vec<u32> = toks.iter().map(|&t| if t >> 31 == 0 { t } else { 0 }).collect();
        if decode {
            let to = self.inputs();
            put(to, &ids); put(to + IN_VALID, &flat_valid); put(to + IN_TAIL, &tails); put(to + IN_POS, &pos_host); put(to + IN_START, &start_host);
            self.to_card(sc.embed_ids, to, IN_ROWS);
        }
        if model.embed_fmt == 0 {
            if !decode { s.copy_h2d(sc.embed_ids, ids.as_ptr() as _, n * 4); }
            s.launch(k.p_embed, (n as u32, 1), 128, &PEmbedArgs { table: model.embed_dev, ids: sc.embed_ids, y: sc.st, t: n as i32 });
        } else {
            for i in 0..n {
                let tok = toks[i];
                if tok >> 31 == 0 { s.launch(k.d_embed_any, (1, 1), 128, &EmbedAnyArgs { table: model.embed_dev, y: sc.st + (i * 4 * H * 4) as Ptr, row: tok, fmt: model.embed_fmt }); }
            }
        }
        // The next chunk's Engram rows are asked for once its ids are known: computed here, reused by that chunk.
        let mut next_eng = if decode { None } else {
            let nx = next.as_deref().unwrap_or(&[]);
            if nx.is_empty() { None } else {
                let more = [toks, nx].concat();
                let nears_next: Vec<NearWords> = (0..nx.len()).map(|j| self.near_words(&more, (pos0 + n + j) as isize)).collect();
                let (ids, valids) = many_ids(&model.table, &nears_next);
                Some((nx.to_vec(), ids, valids))
            }
        };
        for (at, pic) in self.pictures.iter().filter(|_| !decode) {
            let (from, to) = (pos0.max(*at), (pos0 + n).min(*at + pic.tokens()));
            if from >= to { continue; }
            let seen = pic.seen().expect("picture read before the prompt");
            let rows = &seen[(from - *at) * H..(to - *at) * H];
            s.copy_h2d(sc.pic_buf, rows.as_ptr() as _, rows.len() * 4);
            s.launch(k.d_put4, ((to - from) as u32, 1), 256, &Put4Args { x: sc.pic_buf, st: sc.st + ((from - pos0) * 4 * H * 4) as Ptr, t: (to - from) as i32 });
        }
        if !decode {
            s.copy_h2d(sc.valid, flat_valid.as_ptr() as _, n * 16 * 4);
            s.copy_h2d(sc.tail, tails.as_ptr() as _, n * 16);
            s.copy_h2d(sc.chunk_pos, pos_host.as_ptr() as _, n * 3 * 4);
            s.copy_h2d(sc.chunk_start, start_host.as_ptr() as _, n * 4);
        }
        let engram_kind = model.table_ty as i32;
        let last_whole = if decode { 0 } else { self.whole_from(n) };
        for b in 0..BLOCKS {
            if decode { self.hand_over(b); }
            let whole = if b + 1 < BLOCKS { 0 } else { last_whole }; // the tokens before this one only leave their keys
            let blk = &model.blocks[b];
            let sparse = model::is_sparse(b);
            let mut todo = ATTENTION | if matches!(blk.ffn, Ffn::Moe(_)) { ROUTING | if model::Model::is_any_kind(model.kinds[b - 1]) { EXPERTS_TOO } else { 0 } } else { 0 } | if b > model::MOE_START { END } else { 0 };
            if let (Some(t), true) = (&front, blk.engram.is_some() && todo & END != 0) { self.front(b, END, t, &Pools::default()); self.front_go(n); todo &= !END; }
            let heads = model::head_count(b);
            let turns = if sparse { sc.turns_sparse } else { sc.turns_swa };
            if b == model::ENGRAM_LAYERS[0] {
                if decode { self.near_pass(&nears, n); } else { self.near_begin(pos0, toks, next_eng.take()); }
            }
            if let Some(eng) = &blk.engram {
                let mi = model::engram_index(b).unwrap();
                // a token pass has all modules of a token together, a chunk all tokens of a module
                let (rows_ptr, row_stride) = if decode { (sc.eng_rows + (mi * ENGRAM_COLS * row_bytes) as Ptr, near_bytes) } else { (self.near_module(mi, n), ENGRAM_COLS * row_bytes) };
                s.launch(k.d_engram_norm, (n as u32, 1), 256, &EngramNormArgs { rows: rows_ptr, norm: eng.lookup_norm, valid: sc.valid, y: sc.eng_norm, t: n as i32, row_stride: row_stride as i32, row_bytes: row_bytes as i32, kind: engram_kind });
                proj(&eng.kv, sc.eng_norm, sc.eng_kv, eng.kv_b, eng.kv.k, eng.kv.n, n);
                s.launch(k.d_engram_delta, (n as u32, 1), 256, &EngramDeltaArgs { st: sc.st, kv: sc.eng_kv, gate: eng.gate, pre_gamma: eng.pre_gamma, hc_scale: eng.hc_scale, valid: sc.valid, t: n as i32 });
                self.stamp("engram");
            }
            let hc = &blk.hc_attn;
            let att = &blk.attn;
            let vdim = heads * VAL_MLA;
            if let Some(t) = &front {
                let mut pools = Pools::default();
                if let (true, Some(ix)) = (sparse, att.indexer.as_ref()) {
                    let i = sparse_index(b).unwrap();
                    let mut row = 0;
                    while row < n {
                        let (spot, first) = (t.spots[row], row);
                        while row < n && t.spots[row].chat == spot.chat { row += 1; }
                        let (mut from, to) = self.new_pools(spot.chat, i, spot.at, row - first);
                        let pictures = if rows.is_some() { &self.chats[spot.chat].pictures } else { &self.pictures };
                        if pools.n + to - from > n {
                            let whole = spot.at / KPOOL; // the rows of these are all there already
                            self.front_go(n);
                            self.fill_pools(spot.base, pictures, i, ix, from, whole, mrope);
                            from = whole;
                        }
                        for p in from..to {
                            (pools.pool[pools.n], pools.row[pools.n], pools.place[pools.n]) = (p as i32, first as i32, place_in(pictures, p * KPOOL));
                            pools.n += 1;
                        }
                    }
                }
                self.front(b, todo, t, &pools);
                if todo & ROUTING == 0 { self.front_go(n); }
            }
            // The attention half runs in slices of ASLICE tokens; the buffers of that half are sized for one slice.
            let asl = if decode { n } else { n.min(ASLICE) };
            for t0 in (0..if front.is_some() { 0 } else { n }).step_by(asl) {
                let sn = asl.min(n - t0);
                let spos = pos0 + t0;
                let st_s = sc.st + (t0 * 4 * H * 4) as Ptr;
                let xn_s = sc.xn + (t0 * H * 4) as Ptr;
                let cur_s = sc.cur + (t0 * H * 4) as Ptr;
                let mix_s = sc.mix1 + (t0 * 8 * 4) as Ptr;
                let cpos_s = sc.chunk_pos + (t0 * 3 * 4) as Ptr;
                let cstart_s = sc.chunk_start + (t0 * 4) as Ptr;
                let pproj = |m: &model::Mat, x: Ptr, y: Ptr, bias: Ptr, width: usize, rows: usize| {
                    if m.fmt == 0 {
                        if decode && sn == 1 {
                            s.launch(k.d_q8, (rows.div_ceil(8) as u32, 1), 256, &Q8Args { w: m.w, s: m.s, x, y, k: width as i32, rows: rows as i32, scale: 1.0, bias });
                        } else if sn <= VT {
                            s.launch(k.p_q8, (rows.div_ceil(32) as u32, sn.div_ceil(8) as u32), 256, &P8Args { w: m.w, s: m.s, x, y, bias, k: width as i32, rows: rows as i32, t: sn as i32, scale: 1.0 });
                        } else {
                            s.launch(k.p_q8_wmma, (sn.div_ceil(128) as u32, rows.div_ceil(256) as u32), 256, &P8Args { w: m.w, s: m.s, x, y, bias, k: width as i32, rows: rows as i32, t: sn as i32, scale: 1.0 });
                        }
                    } else {
                        s.launch(k.p_any, (rows.div_ceil(8) as u32, 1), 256, &PAnyArgs { w: m.w, x, y, bias, fmt: m.fmt, k: width as i32, rows: rows as i32, t: sn as i32, stride: rows as i32, scale: 1.0 });
                    }
                };
                s.launch(k.d_ihc_pre, (sn as u32, 1), 256, &IhcPreArgs { h: st_s, f: hc.func, scale: hc.scale, base: hc.base, cur: cur_s, mix: mix_s, n: H as i32, t: sn as i32 });
                s.launch(k.d_rms_norm, (sn as u32, 1), 256, &RmsArgs { x: cur_s, w: att.norm, y: xn_s, n: H as i32, rows: sn as i32, eps: NORM_EPS as f32 });
                self.stamp("attention: streams in");
                let results = t0 >= whole;
                if results {
                    pproj(&att.q_a, xn_s, sc.qr_raw, 0, H, QR);
                    s.launch(k.d_rms_norm, (sn as u32, 1), 256, &RmsArgs { x: sc.qr_raw, w: att.q_a_norm, y: sc.qr, n: QR as i32, rows: sn as i32, eps: NORM_EPS as f32 });
                    let qrows = heads * KEY_MLA;
                    pproj(&att.q_b, sc.qr, sc.qraw, 0, QR, qrows);
                    self.stamp("attention: q_a, q_b");
                    s.launch(k.p_rope, (sn as u32, 1), 32, &PRopeArgs { x: sc.qraw, turns, pos: cpos_s, p0: 0, p1: 0, p2: 0, n: heads as i32, stride: KEY_MLA as i32, off: NOPE as i32, mrope, t: sn as i32 });
                    if att.k_b.fmt == 0 {
                        if decode && sn == 1 {
                            s.launch(k.d_absorb_q, ((heads * (KVR / 8)) as u32, 1), 256, &AbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32 });
                        } else if sn <= VT {
                            s.launch(k.p_absorb_q, ((heads * (KVR / 8)) as u32, sn.div_ceil(4) as u32), 256, &PAbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32, t: sn as i32 });
                        } else {
                            s.launch(k.p_absorb_q_wmma, ((heads * (KVR / 256)) as u32, sn.div_ceil(128) as u32), 256, &PAbsorbArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32, t: sn as i32 });
                        }
                    } else {
                        s.launch(k.p_absorb_q_any, ((heads * (KVR / 8)) as u32, sn as u32), 256, &PAbsorbAnyArgs { qraw: sc.qraw, qcur: sc.qcur, kw: att.k_b.w, ks: att.k_b.s, heads: heads as i32, t: sn as i32, kfmt: att.k_b.fmt });
                    }
                    self.stamp("attention: k_b");
                }
                pproj(&att.kv_a_mqa, xn_s, sc.kvraw, 0, H, KEY_LEN);
                s.launch(k.d_mla_kv, (sn as u32, 1), 256, &MlaKvArgs { raw: sc.kvraw, norm: att.kv_a_norm, out: sc.kv_chunk, turns, pos: cpos_s, p0: 0, p1: 0, p2: 0, n: sn as i32, mrope });
                self.stamp("attention: kv_a");
                if !results && !sparse {
                    s.launch(k.p_kv_store, (((sn * KEY_LEN) as u32).div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: self.kv_base(b), pos0: spos as i32, n: sn as i32, slots: 0 });
                } else if !sparse {
                    let base = self.kv_base(b);
                    let total = (sn * KEY_LEN) as u32;
                    let mut stored = false;
                    if att.v_b.fmt == 0 {
                        let args = PAttnSwaArgs { q: sc.qcur, ring: base, fresh: sc.kv_chunk, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: cstart_s, pos0: spos as i32, t: sn as i32 };
                        if decode && sn == 1 {
                            s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: base, pos0: spos as i32, n: sn as i32, slots: 0 });
                            stored = true;
                            s.launch(k.d_attn_swa, (HEADS_SWA as u32, 1), 1024, &AttnSwaArgs { q: sc.qcur, ring: base, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, pos: spos as i32, start: starts[t0] });
                        } else {
                            if decode {
                                s.launch(k.p_attn_swa_wide, ((HEADS_SWA / 32) as u32, sn as u32), 1024, &args);
                            } else {
                                s.launch(k.p_swa_tiles, (((spos + sn).div_ceil(16) - spos.saturating_sub(model::SWA - 1) / 16) as u32, 1), 256, &args);
                                s.launch(k.p_attn_swa_64, (sn as u32, 1), 1024, &args);
                            }
                            s.launch(k.p_attn_v_wmma, (HEADS_SWA as u32, sn.div_ceil(128) as u32), 256, &VProjArgs { lat: sc.qcur, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, heads: HEADS_SWA as i32, t: sn as i32 });
                        }
                    } else {
                        let args = PAttnSwaAnyArgs { q: sc.qcur, ring: base, fresh: sc.kv_chunk, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, work: sc.swa_work, starts: cstart_s, pos0: spos as i32, t: sn as i32, vfmt: att.v_b.fmt };
                        s.launch(k.p_attn_swa_any, ((HEADS_SWA / 2) as u32, sn as u32), 256, &args);
                    }
                    if !stored { s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: base, pos0: spos as i32, n: sn as i32, slots: 0 }); }
                } else {
                    let ix = att.indexer.as_ref().expect("sparse block has an indexer");
                    let sidx = sparse_index(b).unwrap();
                    let (ibase, sbase) = (self.idx_base(sidx), self.kv_base(b));
                    if results { pproj(&ix.attn_q_b, sc.qr, sc.idx_q, 0, QR, INDEXER_HEADS * INDEXER_KEY); }
                    if results { s.launch(k.p_rope, (sn as u32, 1), 32, &PRopeArgs { x: sc.idx_q, turns, pos: cpos_s, p0: 0, p1: 0, p2: 0, n: INDEXER_HEADS as i32, stride: INDEXER_KEY as i32, off: (INDEXER_KEY - ROT) as i32, mrope, t: sn as i32 }); }
                    pproj(&ix.attn_k, xn_s, sc.idx_ik_raw, 0, H, INDEXER_KEY);
                    s.launch(k.d_rms_norm, (sn as u32, 1), 256, &RmsArgs { x: sc.idx_ik_raw, w: ix.k_norm, y: sc.idx_ik, n: INDEXER_KEY as i32, rows: sn as i32, eps: NORM_EPS as f32 });
                    if decode && sn == 1 {
                        s.launch(k.d_indexer_store, ((2 * INDEXER_KEY / 8) as u32, 1), 256, &IdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: row_at(ibase, spos, KV_POS, IDX_BYTES) });
                    } else {
                        s.launch(k.p_indexer_store, ((2 * INDEXER_KEY / 8) as u32, sn as u32), 256, &PIdxStoreArgs { ik: sc.idx_ik, vw: ix.comp_value.w, vs: ix.comp_value.s, gw: ix.comp_gate.w, gs: ix.comp_gate.s, vf: ix.comp_value_f32, gf: ix.comp_gate_f32, out: ibase, pos0: spos as i32, t: sn as i32 });
                    }
                    let iw_scale = 1.0f32 / ((INDEXER_KEY * INDEXER_HEADS) as f32).sqrt();
                    if decode && sn == 1 {
                        s.launch(k.d_indexer_weights, (1, 1), 256, &IdxWArgs { w: ix.proj, x: xn_s, out: sc.idx_w, scale: iw_scale });
                    } else if results {
                        s.launch(k.p_indexer_weights, (1, sn as u32), 256, &PIdxWArgs { w: ix.proj, x: xn_s, out: sc.idx_w, scale: iw_scale, t: sn as i32 });
                    }
                    self.stamp("indexer: projections");
                    let max_sel = (spos + sn - 1) / KPOOL;
                    let cells = if decode { sc.snap + (sidx * VT * TOP_K * 4) as Ptr } else { sc.selected }; // a guesser needs them after the pass
                    let max_pool = sc.ctx.div_ceil(KPOOL).max(1) + 1;
                    let (old, _) = self.new_pools(self.cur, sidx, spos, sn);
                    self.fill_pools(self.first_block(), &self.pictures, sidx, ix, old, max_sel, mrope);
                    if max_sel > 0 && results {
                        s.launch(k.p_indexer_score, ((max_sel as u32).div_ceil(256), sn as u32), 256, &IdxScoreArgs { q: sc.idx_q, keys: self.pool_base(sidx), w: sc.idx_w, mask: sc.pool_mask, out: sc.scores, n: max_sel as i32, pos0: spos as i32, t: sn as i32, stride: max_pool as i32 });
                    }
                    if results { s.launch(k.d_indexer_topk, (1, sn as u32), 256, &TopkArgs { scores: sc.scores, pools: sc.pool_cells, tail: sc.tail + (t0 * 4 * 4) as Ptr, out: cells, n: max_sel as i32, pos0: spos as i32, t: sn as i32, stride: max_pool as i32 }); }
                    let total = (sn * KEY_LEN) as u32;
                    s.launch(k.p_kv_store, (total.div_ceil(256), 1), 256, &PKvStoreArgs { src: sc.kv_chunk, dst: sbase, pos0: spos as i32, n: sn as i32, slots: 0 });
                    if !results {
                    } else if att.v_b.fmt == 0 {
                        if decode && sn == 1 {
                            s.launch(k.d_attn_sparse, (HEADS_SPARSE as u32, 1), 1024, &AttnSparseArgs { q: sc.qcur, cache: sbase, cells, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32 });
                        } else {
                            let args = PAttnSparseArgs { q: sc.qcur, cache: sbase, cells, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, pos0: spos as i32, t: sn as i32 };
                            s.launch(k.p_attn_sparse_wide, (sn as u32, 1), 1024, &args);
                            s.launch(k.p_attn_v_wmma, (HEADS_SPARSE as u32, sn.div_ceil(128) as u32), 256, &VProjArgs { lat: sc.qcur, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, heads: HEADS_SPARSE as i32, t: sn as i32 });
                        }
                    } else {
                        s.launch(k.p_attn_sparse_any, (HEADS_SPARSE as u32, sn as u32), 256, &PAttnSparseAnyArgs { q: sc.qcur, cache: sbase, cells, sinks: att.sinks, vw: att.v_b.w, vs: att.v_b.s, out: sc.attn_lat, n_cells: TOP_K as i32, t: sn as i32, vfmt: att.v_b.fmt });
                    }
                }
                self.stamp(if sparse { "attention: sparse layers" } else { "attention: window layers" });
                if !results { continue; }
                pproj(&att.gate, xn_s, sc.gate_logits, 0, H, vdim);
                let flat = vdim * sn;
                s.launch(k.d_gate_mul, (flat.div_ceil(256) as u32, 1), 256, &GateArgs { a: sc.attn_lat, g: sc.gate_logits, n: flat as i32 });
                pproj(&att.output, sc.attn_lat, sc.attn_out, 0, vdim, H);
                s.launch(k.p_sandwich, (sn as u32, 1), 256, &PSandwichArgs { x: sc.attn_out, w: att.post_norm, st: st_s, mix: mix_s, n: H as i32, t: sn as i32 });
                self.stamp("attention: gate, output, streams");
            }
            let hf = &blk.hc_ffn;
            if whole >= n { break; }
            let (n, st) = (n - whole, sc.st + (whole * 4 * H * 4) as Ptr);
            if front.is_none() {
                s.launch(k.d_ihc_pre, (n as u32, 1), 256, &IhcPreArgs { h: st, f: hf.func, scale: hf.scale, base: hf.base, cur: sc.cur2, mix: sc.mix2, n: H as i32, t: n as i32 });
                s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur2, w: blk.ffn_norm, y: sc.xn, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 });
            }
            let ffn_src;
            match &blk.ffn {
                Ffn::Dense { gate, up, down } => {
                    glu(gate, up, sc.xn, sc.ffn_mid, H, DENSE_FFN, n);
                    proj(down, sc.ffn_mid, sc.ffn_out, 0, DENSE_FFN, H, n);
                    ffn_src = sc.ffn_out;
                    self.stamp("dense ffn");
                }
                Ffn::Moe(moe) => {
                    if front.is_some() {
                    } else if n == 1 {
                        s.launch(k.d_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &F32RowsArgs { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32 });
                    } else {
                        s.launch(k.p_f32_rows_wmma, (n.div_ceil(128) as u32, (EXPERTS as usize).div_ceil(128) as u32), 128, &PF32Args { w: moe.router, x: sc.xn, y: sc.route_logits, k: H as i32, rows: EXPERTS as i32, t: n as i32 });
                    }
                    if front.is_none() { proj(&moe.routed_down, sc.xn, sc.latf, 0, H, LATENT, n); }
                    let mi = b - 1;
                    let kind = model::Model::kernel_kind(model.kinds[mi]);
                    let any = model::Model::is_any_kind(model.kinds[mi]);
                    if decode {
                        let seq = seq_of(self.step, mi);
                        let mail = self.mails as Ptr + (mi * VT * MAIL) as Ptr;
                        let ram = self.share.map_or(0, |h| h.ram);
                        if front.is_none() {
                            if let Some(h) = self.share {
                                s.launch(k.d_route_share, (n as u32, 1), 32, &RouteShareArgs { logits: sc.route_logits, bias: moe.bias, x: sc.latf, table: self.table + (mi * EXPERTS * 4) as Ptr, route: sc.route, mail, seq, batch: n as u32, cpu: h.cpu, gpu: h.gpu, begin: h.begin });
                            } else {
                                s.launch(k.d_route_shared, (n as u32, 1), 32, &RouteSharedArgs { logits: sc.route_logits, bias: moe.bias, x: sc.latf, table: self.table + (mi * EXPERTS * 4) as Ptr, route: sc.route, mail, seq, batch: n as u32 });
                            }
                            self.stamp("router, route");
                            glu(&moe.shared_gate, &moe.shared_up, sc.xn, sc.shared_mid, H, M, n);
                            proj(&moe.shared_down, sc.shared_mid, sc.shared_out, 0, M, H, n);
                            self.stamp("shared expert");
                        }
                        if any && front.is_some() {
                        } else if any {
                            s.launch(k.d_experts_shared1_any, ((M / 32) as u32, (n * KX) as u32), 192, &ExpertsShared1Args { arena: self.arena, ram, route: sc.route, x: sc.latf, mid: sc.expert_mid, kind });
                            s.launch(k.d_experts_shared2_any, ((LATENT / 64) as u32, (n * KX) as u32), 192, &ExpertsShared2Args { arena: self.arena, ram, route: sc.route, mid: sc.expert_mid, y: sc.expert_out, kind });
                        } else {
                            s.launch(k.d_experts_shared1, ((M / 32) as u32, (n * KX) as u32), 192, &ExpertsShared1Args { arena: self.arena, ram, route: sc.route, x: sc.latf, mid: sc.expert_mid, kind });
                            s.launch(k.d_experts_shared2, ((LATENT / 64) as u32, (n * KX) as u32), 192, &ExpertsShared2Args { arena: self.arena, ram, route: sc.route, mid: sc.expert_mid, y: sc.expert_out, kind });
                        }
                        if !any || front.is_none() { self.stamp("experts in VRAM"); }
                        let cpu = self.replies as Ptr + (mi * VT * XO * 4) as Ptr;
                        let flag = self.reply_flags as Ptr + (mi * 64) as Ptr;
                        if front.is_some() { continue; } // the next launch goes on from here
                        s.launch(k.d_merge_shared, (LATENT.div_ceil(256) as u32, n as u32), 256, &MergeSharedArgs { route: sc.route, gpu: sc.expert_out, cpu, flag, y: sc.lat_out, seq, batch: n as u32, lost: self.lost_flag() });
                        self.stamp("waiting for the CPU's experts");
                    } else {
                        s.launch(k.p_route_shared, (n as u32, 1), 32, &PRouteSArgs { logits: sc.route_logits, bias: moe.bias, ids: self.h_route as Ptr, wts: self.h_wts as Ptr });
                        s.launch(k.p_half, ((n * LATENT).div_ceil(2048) as u32, 1), 256, &PHalfArgs { x: sc.latf, y: sc.lat16, n: (n * LATENT) as i32 });
                        let seq = self.signal();
                        self.flush();
                        self.stamp("router, route");
                        glu(&moe.shared_gate, &moe.shared_up, sc.xn, sc.shared_mid, H, M, n);
                        proj(&moe.shared_down, sc.shared_mid, sc.shared_out, 0, M, H, n);
                        self.stamp("shared expert");
                        self.near.after = if b + 2 == BLOCKS { n - last_whole } else { n };
                        let cpu = self.experts(mi, n, seq);
                        self.stamp("waiting for the CPU's experts");
                        s.launch(k.p_merge_shared, (LATENT.div_ceil(256) as u32, n as u32), 256, &PMergeSArgs { wts: self.h_wts as Ptr, on: self.h_on as Ptr, part: sc.part, cpu: if cpu { self.h_cpu as Ptr } else { 0 }, y: sc.lat_out });
                    }
                    proj(&moe.routed_up, sc.lat_out, sc.routed_full, 0, LATENT, H, n);
                    let flat = H * n;
                    s.launch(k.d_add, (flat.div_ceil(256) as u32, 1), 256, &AddArgs { a: sc.routed_full, b: sc.shared_out, n: flat as i32 });
                    ffn_src = sc.routed_full;
                }
            }
            s.launch(k.p_sandwich, (n as u32, 1), 256, &PSandwichArgs { x: ffn_src, w: blk.post_ffw_norm, st, mix: sc.mix2, n: H as i32, t: n as i32 });
            self.stamp("ffn end");
            if decode && b > 0 && front.is_none() { self.foresee(b - 1, n, seq_of(self.step, b - 1)); self.stamp("look ahead"); }
        }
        if let Some(t) = &front { self.front(BLOCKS, END, t, &Pools::default()); self.front_go(n); }
        if decode {
            let hm = &model.head_hc;
            s.launch(k.d_ihc_head, (n as u32, 1), 256, &IhcHeadArgs { h: sc.st, f: hm.func, scale: hm.scale, base: hm.base, y: sc.cur_h, n: H as i32, t: n as i32 });
            s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur_h, w: model.output_norm, y: sc.xa, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 });
        }
    }
    /// Of MoE layer `mi`: the usual difference and the guessed values.
    fn foreseen(&self, mi: usize) -> (Ptr, Ptr) {
        let at = self.table + (ALL * 4) as Ptr;
        (at + (mi * EXPERTS * 4) as Ptr, at + ((MOE + mi % 2 * VT) * EXPERTS * 4) as Ptr)
    }
    /// Which experts will the layer after `mi` choose? Its router looks at the streams as they are before its attention, and what that usually
    /// changes is added. What is likely and not in VRAM comes nearer while the attention is calculated. `cur`, `mix1` and `cur_h` are free then.
    fn foresee(&self, mi: usize, n: usize, seq: u32) {
        let (k, s, sc) = (self.k, self.main, &self.sc);
        if mi + 1 >= MOE { return; }
        let Some(x) = self.m.blocks.get(mi + 2) else { return };
        let Ffn::Moe(q) = &x.ffn else { return };
        let ((bias, was), (next, now)) = (self.foreseen(mi), self.foreseen(mi + 1));
        let hf = &x.hc_ffn;
        s.launch(k.d_ihc_pre, (n as u32, 1), 256, &IhcPreArgs { h: sc.st, f: hf.func, scale: hf.scale, base: hf.base, cur: sc.cur, mix: sc.mix1, n: H as i32, t: n as i32 });
        s.launch(k.d_rms_norm, (n as u32, 1), 256, &RmsArgs { x: sc.cur, w: x.ffn_norm, y: sc.cur_h, n: H as i32, rows: n as i32, eps: NORM_EPS as f32 });
        if n == 1 { s.launch(k.d_f32_rows, ((EXPERTS / 8) as u32, 1), 256, &F32RowsArgs { w: q.router, x: sc.cur_h, y: now, k: H as i32, rows: EXPERTS as i32 }); }
        else { s.launch(k.p_f32_rows_wmma, (n.div_ceil(128) as u32, EXPERTS.div_ceil(128) as u32), 128, &PF32Args { w: q.router, x: sc.cur_h, y: now, k: H as i32, rows: EXPERTS as i32, t: n as i32 }); }
        s.launch(k.d_look, (n as u32, 1), 32, &LookArgs { logits: sc.route_logits, was: if mi > 0 { was } else { 0 }, bias, now, next, fixed: q.bias, mail: self.mails as Ptr + (mi * VT * MAIL) as Ptr, seq, rate: 0.03 });
    }
    fn graph(&mut self, _ids: Ptr, pos: usize, n: usize, rows: Option<&Rows>) {
        let toks = self.near.now.borrow().clone();
        assert!(toks.len() >= n, "Hy4 decode pass has no host token ids");
        self.eval_batch(&toks[..n], pos, true, rows);
    }
    fn chunk(&mut self, ids: &[u32]) {
        let pos = self.tokens.len();
        let host0 = Instant::now();
        self.eval_batch(ids, pos, false, None);
        // With PYROCLAST_STAMPS: the GPU's time per step of the chunk, read once the queue is empty (the stamps of `experts` included).
        if stamps().is_some() {
            self.main.sync();
            self.report_stamps(ids.len(), host0.elapsed().as_secs_f64());
        }
    }
}

#[cfg(test)]
mod graph_tests {
    use super::*;
    /// How many of the word table's rows a cache of some size would have had for a text:
    /// PYROCLAST_TABLE=MODEL PYROCLAST_TEXT=FILE cargo test --release what_a_cache_has -- --ignored --nocapture
    #[test]
    #[ignore]
    fn what_a_cache_has() {
        let (Ok(file), Ok(text)) = (std::env::var("PYROCLAST_TABLE"), std::env::var("PYROCLAST_TEXT")) else { println!("PYROCLAST_TABLE and PYROCLAST_TEXT are not set: nothing measured"); return };
        let g = crate::gguf::Gguf::open(std::path::Path::new(&file)).unwrap();
        let (tk, table) = (crate::tok::Tokenizer::load(&g).unwrap(), EngramTable::load(&g).unwrap());
        let ids = tk.encode(&std::fs::read_to_string(text).unwrap());
        let nears: Vec<NearWords> = (0..ids.len()).map(|i| [Some(ids[i]), i.checked_sub(1).map(|j| ids[j]), i.checked_sub(2).map(|j| ids[j])]).collect();
        let rows = many_ids(&table, &nears).0;
        let row = g.tensor("per_layer_token_embd.weight").unwrap().bytes_of(ENGRAM_ROW);
        println!("{} tokens, {} rows of {row} bytes", ids.len(), rows.len());
        for mib in [32usize, 128, 512, 2048, 8192] {
            let mut tags = vec![u32::MAX; (mib << 20) / row];
            let n = tags.len();
            let (mut had, mut late) = (0usize, 0usize);
            for (i, &r) in rows.iter().enumerate() { let t = &mut tags[r as usize % n]; if *t == r { had += 1; if i >= rows.len() / 2 { late += 1; } } *t = r; }
            println!("  {mib:5} MiB: {:.1}% of all rows, {:.1}% of the second half's", had as f64 * 100.0 / rows.len() as f64, late as f64 * 200.0 / rows.len() as f64);
        }
    }
    #[test] fn a_block_has_room_for_all_layers() {
        assert_eq!(SPARSE_LAYERS, 12);
        assert_eq!(KV_BLOCK, 43 * 4096 * 1152 + 13 * (4096 * 512 + 1024 * 512)); // as in kernels/hy4.cpp
        assert_eq!(KV_BLOCK % 4096, 0);
        let base = 1 << 40;
        assert_eq!(row_at(base, 4095, KV_POS, KV_BYTES), base + 4095 * 1152);
        assert_eq!(row_at(base, 4096, KV_POS, KV_BYTES), base - KV_BLOCK as Ptr);
        assert_eq!(row_at(base, 2 * 1024 + 3, POOL_POS, POOL_BYTES), base - 2 * KV_BLOCK as Ptr + 3 * 512);
        assert_eq!(rope_turns(10_000.0).len(), 32);
    }
    #[test] fn picture_positions_follow_mrope_grid() {
        assert_eq!(picture_position(100, 2, 2, 0), [100, 100, 100]);
        assert_eq!(picture_position(100, 2, 2, 1), [100, 100, 101]);
        assert_eq!(picture_position(100, 2, 2, 2), [100, 100, 102]);
        assert_eq!(picture_position(100, 2, 2, 3), [100, 101, 100]);
        assert_eq!(picture_advance(2, 2), 3);
        let picture = |n: usize| Arc::new(Picture::new(crate::picture::Kind::Hy, n as u64, &crate::picture::Rgb { w: 64, h: 64, px: vec![n as u8; 64 * 64 * 3] }).unwrap());
        let two = [(5, picture(1)), (20, picture(2))]; // 2 x 2 cells and a line's end each: six tokens on three places
        assert_eq!(two[0].1.tokens(), 6);
        assert_eq!([0, 4, 5, 8, 10, 11, 19, 20, 26].map(|at| place_in(&two, at)), [[0; 3], [4; 3], [5; 3], [5, 6, 5], [5, 6, 7], [8; 3], [16; 3], [17; 3], [20; 3]]);
    }
    #[test] fn a_context_fits_the_budget() {
        let reserve = 4 << 30;
        let free = reserve + (1 << 30) + (KV_BLOCK / KV_POS + 32) * 16384;
        assert_eq!(context_limit(free, reserve, 1 << 20), 16384);
        assert!(context_limit(free / 2, reserve, 1 << 20) < 16384);
        assert!(context_limit(free, reserve, 8192) <= 8192);
    }
}
