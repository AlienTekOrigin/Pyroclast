// The engine for Gemma 4 31B: one GPU, every weight in VRAM. Its frame is that of src/muse/engine.rs. Several chats at once: chats.rs.
//
// Writing: a pass runs up to WIDEST tokens at once, the last real one and guesses for those after it. Reading the weights takes the
// time, not the tokens, so guesses are nearly free. The model draws its own token at every position; a guess only counts if it is
// that very token, so guessing changes the speed and never the text.
// Five of six layers see the last WINDOW tokens only and keep them in a ring; going back further takes a checkpoint in RAM. Every chat has
// such rings, 0.8 GiB. A prompt's chunk needs more positions, but of one layer at a time: that ring is there once, for all layers and chats.
#[path = "chats.rs"]
mod chats;
use chats::{Chat, Part, Writing};
use super::super::draft::{self, Draft};
use super::super::eyes::Eyes;
use super::super::kvq::{self, Form};
use super::super::stamps;
use super::super::{far, pieces, cut, room_to_step, tops, units, Attn, Spans, FAR, GROUP, NEAR, UNITS, VOCAB, WINDOW};
use super::model::*;
use crate::grammar::Rules;
use crate::hip::{self, Event, Kernel, Module, Ptr, Relay, Stream};
use crate::mem;
use crate::muse::engine::{chats::Pays, uniform};
use crate::muse::mixed;
use crate::muse::model::Mat;
use crate::picture::{Picture, Reader};
use crate::qwen4::engine::{pick, Lookup, Repeats};
use crate::run::{Head, Options, Part as Piece, Pen, ProgressCallback, Sampling, Stats, Told};
use crate::tok::gemma::IMG;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::Arc;
use std::time::Instant;

pub const WIDEST: usize = 16; // most tokens in one pass: the rows of a matrix operand
const CHUNK: usize = 1024; // prompt tokens per pass
const LONG_CHUNK: usize = 2048; // the same if there is room: the products of a prompt keep all of the card busy for longer, which reads 3 to 4% faster
const BATCH: [usize; 2] = [512, 256]; // of them per attention launch, near and far
const PARTS: [usize; 2] = [1, 4]; // parts the keys are cut into for each group of a prompt's tokens; far, all tokens of a launch share a part in the caches
const LOGITS: usize = VOCAB; // floats per row of logits
const DRAWN: usize = 16; // rows per launch of the drawing kernels
const PENALIZED: usize = 1 << 16; // ENTRIES in kernels/sample.h
const DOWN_PARTS: usize = 3; // groups that share the columns of `down`; its 168 groups of rows alone would leave the GPU half idle
const MIX_ROWS: usize = 32; // 16 MIX_Q in kernels/mix.h
const NARROW: usize = 8; // tokens for which its faster kernels do
const READY: f32 = 0.1; // see `draft::Eager`: 0.05 to 0.15 are equally fast
const MIDDLE_SCALE: f32 = 16.0; // 1 / MID in kernels/gemma.cpp
const SLOT: usize = KV[0] * NEAR * 2; // bytes of the keys, and of the values, of one position in a layer near
const FULL_LAYERS: usize = LAYERS / 6;
const SLIDING: usize = LAYERS - FULL_LAYERS;
const RING: usize = WINDOW + 32; // positions a chat keeps in a layer near: the window, a pass, and what the blocks of 16 take
const HELD: usize = RING * 2 * SLOT * SLIDING; // bytes of a checkpoint
const MARKS: usize = 3; // checkpoints at most, unless asked for otherwise: each takes 0.8 GiB of RAM

// Streamed full-context KV: 4096-position blocks, a power-of-two window in VRAM, older blocks in page-locked RAM.
const KV_POS: usize = 4096;
const NO_PREFETCH: usize = usize::MAX;
fn pow2_le(n: usize) -> usize { if n == 0 { 0 } else { 1 << (usize::BITS - 1 - n.leading_zeros()) } }
fn full_index(layer: usize) -> usize { layer / 6 }

// ---------------------------------------------------------------- kernel arguments (same layout as in kernels/)
#[repr(C)] #[derive(Clone, Copy)] struct FormatMat { w: Ptr, rows: i32, fmt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Formats { m: [FormatMat; 3], x: Ptr, y: Ptr, t: i32, k: i32, stride: i32, limit: i32, scale: f32, parts: i32, bend: i32, pad: i32, sx: Ptr, sums: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Sums { x: Ptr, sx: Ptr, k: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Summed<A: Copy> { a: A, sums: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Words { m: FormatMat, ids: Ptr, h: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Turn { y: Ptr, wy: Ptr, h: Ptr, wx: Ptr, x: Ptr, scale: f32, parts: i32, sx: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Sample { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: [f32; DRAWN] }
#[repr(C)] #[derive(Clone, Copy)] struct RingA { from: Ptr, to: Ptr, fring: i32, tring: i32, pos: i32, words: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Adjust { logits: Ptr, list: Ptr, n: [i32; DRAWN], rep: f32 }
#[repr(C, align(64))] struct Out { seq: AtomicU32, token: u32, overflow: u32, max_logit: f32 }

/// Tokens of a chunk from which the kernels for one format are faster than those for any, and the rows of their groups.
const LONG: usize = 768;
const LONG_ROWS: usize = 256;
macro_rules! kernels { ($($n:ident)*) => { struct Kernels { $($n: Kernel,)* } impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } } } }
kernels! { d_mix d_mix_ffn d_mix8 d_mix8_ffn d_sums p_mix p_mix_ffn p_one_k4 p_ffn_k4 p_one_k5 p_ffn_k5 g_words g_turn a_prep_near a_near a_join_near a_join_near_s c_prep_near c_near c_join_near c_join_near_s p_ring t_hist t_pick t_count t_emit s_adjust s_max s_gum s_sum s_pick d_stamp }

/// Buffers for one pass. `sx`, `smid`: the sums of the inputs in `x` and `mid`, see kernels/mix.h. The attention's result lies where the middle of the feed-forward is written later.
struct Scratch { h: Ptr, x: Ptr, y: Ptr, mid: Ptr, part: Ptr, dots: Ptr, logits: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, list: Ptr, red: Ptr, token: Ptr, turns: Ptr, sx: Ptr, smid: Ptr }
struct Checkpoint { pos: usize, buf: *mut u8, base: bool } // base: where other conversations are likely to branch off

/// A conversation set aside in RAM: the keys and values of the layers that see everything, and its newest checkpoints, the last one
/// at its end. All of it page-locked, so that it comes back at the speed of the bus.
struct Parked { tokens: Vec<u32>, kv: *mut u8, size: usize, marks: Vec<Checkpoint>, used: u64 }

/// How often a guess of the draft model is right, by its place and by how sure it is.
pub(super) type Trust = [[f32; 10]; draft::MOST];
pub struct Engine {
    m: Model,
    draft: Option<Draft>,
    trust: Trust, // how often a guess of the draft model is right, by its place and by how sure it is
    pictures: Vec<(usize, Arc<Picture>)>, // of the next prompt, with the positions they start at
    eyes: Option<(Eyes, Stream, hip::Ferry)>,
    lent: (*mut u8, usize), // a copy in RAM of the weights where pictures are read, once there has been one
    tops: *mut i32, // of a prompt's tokens, see `tops`
    last: Option<(u64, usize)>, // the pass that ended with the chat's last token, and its row: until the next pass, what the model had in mind there is in sc.x
    runs: u64, // passes and chunks so far
    k: Kernels,
    _module: Module,
    main: Stream,
    sc: Scratch,
    kv: Vec<(Ptr, Ptr)>, // keys and values of every layer, of the present chat
    home: Vec<(Ptr, Ptr)>, // those of the first chat, from which `chats` finds the place of the others
    chats: Vec<Chat>, // one per slot
    cur: usize, // the present one, whose things are in the fields here
    pays: [Pays; WIDEST + 1], // by the number of chats in a pass
    pause: Option<Arc<AtomicBool>>,
    after: usize, // tokens of a prompt that are read later, see `prepare_part`
    pool: usize, // checkpoints that stay in use
    ctx: usize,
    wide: (Ptr, usize),  // the ring of a prompt's chunk, keys and then values, and its positions
    win: usize,          // streamed: blocks of full-context KV kept in VRAM; 0 = off
    win_mask: u32,
    first: usize,        // streamed: oldest full-context block in the window (0..first are in the spill)
    spill_host: *mut u8,
    spill_blocks: usize,
    spill_per_layer: usize,
    spill_copy: Stream,
    spill_src: Relay,
    spill_dst: Relay,
    stage_bufs: [Ptr; 2],
    kept: Ptr,                 // streamed, with a draft model: the old blocks of the last layer, which it looks at for every guess, stay in VRAM; or 0
    stage_ready: [Relay; 2],
    stage_free: [Relay; 2],
    stage_parity: usize,       // buffer of far layer 0 in the next graph
    stage_prefetched: usize,   // spilled blocks already copied for the next graph's far layer 0, or NO_PREFETCH
    form: Form,
    far: [Kernel; 4], // of the layers that see the whole chat, for this form: what makes ready, looks, adds up, and looks for a prompt
    far_sums: [Kernel; 2], // the third one of each, if it also leaves the sums of what it writes
    far_all: [Kernel; 3], // the first three for a pass of several chats
    /// PYROCLAST_PROMPT=exact: prompts through the matrix products of writing, slower, to judge the faster ones by.
    exact: bool,
    unsummed: bool, // the output matrix is about to get inputs from a prompt, whose sums nobody has worked out
    held: (usize, usize), // from .. to: the positions the rings hold now
    tokens: Vec<u32>,    // everything the caches have seen
    marks: Vec<Checkpoint>,
    spare: Vec<*mut u8>,
    parked: Vec<Parked>,
    clock: u64,
    splits: Vec<usize>,  // positions of the next prompt to keep a checkpoint at
    h_ids: *mut u32,     // by position; the ids of a decode pass come after the last one
    outs: *mut Out,
    h_adjust: *mut [u32; 2], // WIDEST lists of PENALIZED entries; allocated when first needed
    step: u32,
    ev: [Event; 4],
    look: Lookup,
    usual: std::ops::Range<u32>,
    cancel: Arc<AtomicBool>,
    /// Hears how far a prompt is, and how much of it was known already.
    progress: Option<ProgressCallback>,
    progress_cache: usize,
    opt: Options,
    own: usize,
    stats: Stats,
    times: [f64; 6],
}
unsafe impl Send for Engine {}

fn p<T>(x: *mut T) -> Ptr { x as Ptr }
/// The token itself, or <|image|> for a stand-in that only marks a part of a picture.
fn word(t: u32) -> u32 { if (t as usize) < VOCAB { t } else { IMG } }
/// Do the kernels for these want the sums of the inputs?
fn low(m: &[Mat]) -> bool { let g = hip::gpu(); !g.rdna2() && !g.rdna4() && m.iter().any(|m| matches!(m.ty, crate::gguf::Q4_K | crate::gguf::Q5_K)) }
fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
/// Waits for the GPU's answer without giving the core away; a pass takes about 20 ms, so it rests while there is time.
fn wait(o: &Out, seq: u32) { let t = Instant::now(); while o.seq.load(Acquire) != seq { if t.elapsed().as_millis() > 2000 { std::thread::yield_now(); } else { std::hint::spin_loop(); } } }

impl Engine {
    pub fn new(m: Model, draft: Option<Draft>, opt: Options) -> Result<Engine, String> {
        let form = Form::of(opt.kv, sizes(true).1)?;
        hip::bind_thread();
        if crate::hip::gpu().rdna4() || crate::hip::gpu().rdna2() { crate::probe::matrix_units()?; } // rather no answer than a wrong one
        let module = Module::load(hip::gpu().gemma())?;
        let k = Kernels::new(&module);
        let own = std::cell::Cell::new(m.vram + draft.as_ref().map_or(0, |d| d.vram));
        let budget = opt.card.saturating_sub((opt.reserve * (1u64 << 30) as f64) as usize);
        let usual = opt.chunk.clamp(256, if opt.chunk_asked { LONG_CHUNK } else { CHUNK });
        // The larger one must not cost any of the context that was asked for. 256 MiB are for the buffers that do not depend on it, and to spare.
        let buffers = |c: usize| c * (6 * H + 4 * qkv(true).max(qkv(false)) + 2 * MIDDLE) + 2 * (WINDOW + c + 32) * SLOT;
        let needed = buffers(LONG_CHUNK) + HELD + FULL_LAYERS * form.both() * opt.ctx.min(m.ctx) + (256 << 20);
        let long = !opt.chunk_asked && opt.chunk >= CHUNK && opt.slots == 1 && opt.kv_spill == 0 && needed <= budget.saturating_sub(own.get()).min(hip::mem_info().0.saturating_sub(256 << 20));
        let chunk = if long { LONG_CHUNK } else { usual }.max(crate::picture::GEMMA_TOKENS.load(Relaxed)); // a picture has to fit into one
        let get = |n: usize| -> Result<Ptr, String> { let n = n.next_multiple_of(256); own.set(own.get() + n); hip::try_malloc(n).map_err(|e| format!("not enough VRAM: {e}")) };
        let part = [BATCH[0] * PARTS[0] * sizes(false).0, BATCH[1] * PARTS[1] * sizes(true).0, WIDEST * UNITS * sizes(true).0].into_iter().max().unwrap() * 4;
        let sc = Scratch {
            h: get(chunk * H * 4)?, x: get(chunk * H * 2)?, y: get(chunk * qkv(true).max(qkv(false)) * 4)?, mid: get(chunk * MIDDLE * 2)?, part: get(part)?, dots: get(part / NEAR * 2)?,
            logits: get(WIDEST * LOGITS * 4)?, hist: get(WIDEST * 2048 * 4)?, meta: get(WIDEST * 16)?, cnt: get(WIDEST * 1024)?, list: get(WIDEST * 2048 * 4)?, red: get(WIDEST * 2048)?, token: get(256)?, turns: get(m.turns.len() * 8)?, sx: get(H / 2 * 4)?, smid: get(MIDDLE / 2 * 4)?,
        };
        let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
        let ring = (WINDOW + chunk + 32).next_multiple_of(16);
        let wide = (get(2 * ring * SLOT)?, ring);
        // Rings for every chat that is written at the same time, as long as enough room for their contexts is left
        if opt.kv_spill > 0 && opt.slots > 1 { crate::logging::warn(format!("--slots {}: not together with --kv-spill; one chat at a time", opt.slots)); }
        let asked = if opt.kv_spill > 0 { 1 } else { opt.slots.clamp(1, WIDEST) };
        let left = |slots: usize| budget.saturating_sub(own.get() + slots * HELD).min(hip::mem_info().0.saturating_sub((256 << 20) + slots * HELD)) / (FULL_LAYERS * form.both());
        let slots = (1..=asked).rev().find(|&s| s == 1 || left(s).min(m.ctx) >= (4096 * s).max(8192)).unwrap();
        if slots < asked { crate::logging::warn(format!("--slots {asked}: the graphics memory has room for {slots} at once; every chat takes {:.1} GiB besides its tokens. A smaller --reserve or --kv int8 makes more room", gib(HELD))); }
        let mut kv = vec![(0, 0); LAYERS];
        for (i, x) in kv.iter_mut().enumerate() { if !far(i) { *x = (get(slots * RING * SLOT)?, get(slots * RING * SLOT)?); } }
        let mib = |n: usize| n as f64 / (1u64 << 20) as f64;
        let room = budget.saturating_sub(own.get()).min(hip::mem_info().0.saturating_sub(256 << 20));
        let mut win = 0usize;
        let mut win_mask = 0u32;
        let mut spill_blocks = 0usize;
        let mut spill_per_layer = 0usize;
        let mut spill_host: *mut u8 = std::ptr::null_mut();
        let mut stage_bufs = [0 as Ptr; 2];
        let mut kept = 0;
        let stages = if draft.is_some() { 3 } else { 2 }; // layers whose old blocks are in VRAM at a time
        let ctx: usize;
        if opt.kv_spill == 0 {
            ctx = (room / (FULL_LAYERS * form.both())).min(opt.ctx).min(m.ctx) / 1024 * 1024;
            if ctx < 8192 { return Err(format!("not enough VRAM: the model takes {:.1} GiB, and with {:.1} GiB left for other programs there is room for {ctx} tokens only (8192 are needed). Close other programs or use a smaller --reserve", gib(own.get()), opt.reserve)); }
            let bytes = FULL_LAYERS * ctx * form.both();
            if ctx < opt.ctx.min(m.ctx) {
                crate::logging::info_err(format!("graphics memory: {:.1} GiB, less {:.1} for other programs (--reserve) and {:.1} for the model and its working memory: {:.1} are left for the chat, {ctx} of {} tokens. Every GiB more holds {} more",
                    gib(opt.card), opt.reserve, gib(own.get()), gib(bytes), opt.ctx.min(m.ctx), (1 << 30) / (FULL_LAYERS * form.both()) / 1000 * 1000));
            }
            // Each block its own piece: if Windows finds no room for all of them on the card, it moves whole pieces to system RAM.
            for (_, x) in kv.iter_mut().enumerate().filter(|x| far(x.0)) { *x = (get(ctx * form.k)?, get(ctx * form.v)?); }
        } else {
            let (layer_block, block) = (KV_POS * form.both(), FULL_LAYERS * KV_POS * form.both()); // K then V of one far layer in a block of positions; all of them
            spill_blocks = opt.kv_spill / block;
            if spill_blocks == 0 { return Err(format!("--kv-spill is smaller than one spill block ({:.2} MiB for --kv {})", mib(block), opt.kv.name())); }
            let spill_bytes = spill_blocks.checked_mul(block).ok_or("--kv-spill is too large")?;
            let want = if opt.kv_window > 0 { pow2_le(opt.kv_window).max(1) } else { 0 };
            let min_win = 1 + chunk.div_ceil(KV_POS);
            let ctx_blocks = opt.ctx.min(m.ctx).div_ceil(KV_POS).max(1);
            let afford = room / block;
            if want > 0 {
                win = want;
                if win > afford { return Err(format!("--kv-window {}: at most {afford} blocks of {:.2} MiB fit in VRAM for the window with --kv {}", opt.kv_window, mib(block), opt.kv.name())); }
                if win < min_win { return Err(format!("--kv-window {}: {win} blocks (a power of two) is fewer than --chunk {chunk} needs in the window ({min_win} blocks)", opt.kv_window)); }
            } else {
                // Keep the most context, then the largest window that fits its two staging buffers.
                let mut best = (0usize, 0usize);
                let mut w = pow2_le(ctx_blocks.max(min_win.next_power_of_two()));
                while w >= min_win {
                    if let Some(bytes) = w.checked_mul(block).filter(|&bytes| bytes <= room) {
                        let stage_each = (room - bytes) / (stages * layer_block);
                        let max_vram = (w + stage_each).saturating_mul(KV_POS);
                        let max_spill = (w + spill_blocks).saturating_mul(KV_POS);
                        let c = opt.ctx.min(m.ctx).min(max_vram).min(max_spill) / 1024 * 1024;
                        if c >= 8192 && (c, w) > best { best = (c, w); }
                    }
                    w >>= 1;
                }
                if best.1 == 0 { return Err(format!("not enough VRAM for a streamed KV window: {afford} blocks of {:.2} MiB fit, at least {min_win} are needed with --chunk {chunk} (--kv {})", mib(block), opt.kv.name())); }
                win = best.1;
            }
            win_mask = (win - 1) as u32;
            let window_bytes = win.checked_mul(block).ok_or("--kv-window is too large")?;
            let stage_each = room.saturating_sub(window_bytes) / (stages * layer_block);
            let max_vram = (win + stage_each).saturating_mul(KV_POS);
            let max_spill = (win + spill_blocks).saturating_mul(KV_POS);
            ctx = opt.ctx.min(m.ctx).min(max_vram).min(max_spill) / 1024 * 1024;
            if ctx < 8192 { return Err(format!("not enough VRAM: the model takes {:.1} GiB, and with {:.1} GiB left for other programs there is room for {ctx} tokens only (8192 are needed). Close other programs or use a smaller --reserve", gib(own.get()), opt.reserve)); }
            let (sh, _) = mem::gpu_host(spill_bytes).map_err(|e| format!("--kv-spill {:.2} GiB (--kv {}): {e}", gib(spill_bytes), opt.kv.name()))?;
            spill_host = sh; spill_per_layer = spill_blocks * layer_block;
            let spilled = ctx.div_ceil(KV_POS).saturating_sub(win);
            let stage_bytes = spilled * layer_block;
            let window_base = get(window_bytes)?;
            let (part_k, both) = (win * KV_POS * form.k, win * KV_POS * form.both());
            for (fi, layer) in (0..LAYERS).filter(|&i| far(i)).enumerate() {
                kv[layer] = (window_base + (fi * both) as Ptr, window_base + (fi * both + part_k) as Ptr);
            }
            stage_bufs = if stage_bytes > 0 { [get(stage_bytes)?, get(stage_bytes)?] } else { [0, 0] };
            if stage_bytes > 0 && draft.is_some() { kept = get(stage_bytes)?; }
            crate::logging::info_err(format!("KV streaming (--kv {}): window of {} blocks ({:.2} MiB of VRAM, {:.2} MiB blocks), spill of {} blocks ({:.2} GiB of page-locked RAM)", opt.kv.name(), win, mib(window_bytes), mib(block), spill_blocks, gib(spill_bytes)));
        }
        let main = Stream::new();
        let spill_copy = if win > 0 { Stream::new() } else { Stream::nowhere() }; // one more stream would share a queue with the others
        main.copy_h2d(sc.turns, m.turns.as_ptr() as _, m.turns.len() * 8);
        main.zero(sc.hist, WIDEST * 2048 * 4);
        // the kernels also read what lies before the window: it counts nothing, but must be numbers, even after a chat has come back to a new ring
        for (i, x) in kv.iter().enumerate() { if !far(i) { main.zero(x.0, slots * RING * SLOT); main.zero(x.1, slots * RING * SLOT); } }
        main.zero(wide.0, 2 * ring * SLOT);
        main.sync();
        let pool = if opt.checkpoints == 16 { MARKS } else { opt.checkpoints.clamp(2, 8) }.max(if slots > 1 { 2 * slots } else { 0 });
        let spare = (0..pool).map(|_| hip::try_host_alloc(HELD, false)).collect::<Result<Vec<_>, _>>()?;
        Ok(Engine {
            home: kv.clone(), chats: (0..slots).map(|_| Chat::new(if slots == 1 { ctx } else { 0 })).collect(), cur: 0, pays: std::array::from_fn(Pays::new), pause: None, after: 0, pool, runs: 0, wide,
            draft, trust: [std::array::from_fn(|i| 0.05 + 0.1 * i as f32); draft::MOST], pictures: vec![], eyes: None, lent: (std::ptr::null_mut(), 0), tops: hip::try_host_alloc(chunk * 4, true)? as _, last: None, k, main, sc, kv, ctx, win, win_mask, first: 0, spill_host, spill_blocks, spill_per_layer, spill_copy, spill_src: Relay::new(), spill_dst: Relay::new(), stage_bufs, kept, stage_ready: [Relay::new(), Relay::new()], stage_free: [Relay::new(), Relay::new()], stage_parity: 0, stage_prefetched: NO_PREFETCH,
            form, far: { let n = kvq::NAMES[kvq::which(opt.kv)]; [module.get(&format!("a_prep_far{n}")), module.get(&format!("a_far{n}")), module.get(if n.is_empty() { "a_join_far" } else { "a_join_far_back" }), module.get(&format!("p_far{n}"))] },
            far_sums: { let n = if kvq::which(opt.kv) == 0 { "far_s" } else { "far_back_s" }; [module.get(&format!("a_join_{n}")), module.get(&format!("c_join_{n}"))] },
            far_all: { let n = kvq::NAMES[kvq::which(opt.kv)]; [module.get(&format!("c_prep_far{n}")), module.get(&format!("c_far{n}")), module.get(if n.is_empty() { "c_join_far" } else { "c_join_far_back" })] }, _module: module, exact: std::env::var("PYROCLAST_PROMPT").is_ok_and(|v| v == "exact"), unsummed: false, held: (0, 0), tokens: vec![], marks: vec![], spare, parked: vec![], clock: 0, splits: vec![],
            h_ids: hip::try_host_alloc((ctx + WIDEST) * 4, true)? as _, outs: hip::try_host_alloc(WIDEST * 64, true)? as _, h_adjust: std::ptr::null_mut(),
            step: 0, ev: std::array::from_fn(|_| Event::new()), look: Lookup::default(), usual: 0..VOCAB as u32, cancel: Arc::default(), progress: None, progress_cache: 0,
            opt: Options { chunk, checkpoints: pool, park: opt.park.min(opt.ram.map_or(usize::MAX, |r| r / 2)), ..opt }, own: own.get(), m, stats: Stats::default(), times: [0.0; 6],
        })
    }

    // ------------------------------------------------------------ the graph
    /// For `n` tokens of a long prompt and matrices of one format: the kernels for a product, and for the middle of the feed-forward. Only for
    /// cards with registers enough.
    fn one(&self, m: &[Mat], n: usize) -> Option<(Kernel, Kernel)> {
        if n < LONG || !matches!(hip::gpu().chip.as_str(), "gfx1100" | "gfx1101" | "gfx1151" | "gfx1200" | "gfx1201") || m.iter().any(|x| x.ty != m[0].ty || x.n % LONG_ROWS != 0) { return None; }
        match m[0].ty { crate::gguf::Q4_K => Some((self.k.p_one_k4, self.k.p_ffn_k4)), crate::gguf::Q5_K => Some((self.k.p_one_k5, self.k.p_ffn_k5)), _ => None }
    }
    /// y = W x with matrices of any formats, up to three one under the other. `bend`: for the output head.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, m: &[Mat], x: Ptr, y: Ptr, stride: usize, n: usize, scale: f32, prompt: bool, bend: bool) {
        let parts = if m[0].k == MIDDLE && !prompt { DOWN_PARTS } else { 1 };
        let a = self.mix_args(m, x, y, stride, n, scale, parts, bend);
        // nobody has left the sums of a prompt's tokens
        let sum = |x: Ptr, n: usize| if a.sx != 0 { self.main.launch(self.k.d_sums, (n as u32, 1), 256, &Sums { x, sx: a.sx, k: m[0].k as i32, pad: 0 }); };
        let rows = m.iter().map(|m| m.n).sum();
        assert_eq!(m[0].k / 32 % (8 * parts), 0, "columns would be left out");
        if prompt && self.exact {
            for from in (0..n).step_by(WIDEST) { sum(x + (from * m[0].k * 2) as Ptr, (n - from).min(WIDEST)); self.main.launch(self.k.d_mix, (groups(rows, MIX_ROWS), 1), 256, &Formats { x: x + (from * m[0].k * 2) as Ptr, y: y + (from * stride * 4) as Ptr, t: (n - from).min(WIDEST) as i32, ..a }); }
            return;
        }
        if prompt {
            let mut at = 0;
            for m in if n < LONG { m.chunks(m.len()).collect::<Vec<_>>() } else { m.chunk_by(|a, b| a.ty == b.ty).collect() } {
                let rows = m.iter().map(|m| m.n).sum();
                let (k, per) = self.one(m, n).map_or((self.k.p_mix, 128), |k| (k.0, LONG_ROWS));
                let (g, first) = hip::tiles_of(n, rows, 128, per);
                self.main.launch(k, g, per as u32, &Formats { parts: 1 + first as i32, ..self.mix_args(m, x, y + (at * 4) as Ptr, stride, n, scale, 1, bend) });
                at += rows;
            }
            return;
        }
        if bend && self.unsummed { sum(x, n); }
        self.main.launch(if n <= NARROW { self.k.d_mix8 } else { self.k.d_mix }, (groups(rows, MIX_ROWS), parts as u32), 256, &a);
    }
    #[allow(clippy::too_many_arguments)]
    fn mix_args(&self, m: &[Mat], x: Ptr, y: Ptr, stride: usize, n: usize, scale: f32, parts: usize, bend: bool) -> Formats {
        let mats = std::array::from_fn(|i| m.get(i).map_or(FormatMat { w: 0, rows: 1 << 30, fmt: 0 }, |m| FormatMat { w: m.w, rows: m.n as i32, fmt: mixed::kernel_format(m.ty) as i32 }));
        Formats { m: mats, x, y, t: n as i32, k: m[0].k as i32, stride: stride as i32, limit: m.iter().map(|m| m.rows).sum::<usize>() as i32, scale, parts: parts as i32, bend: bend as i32, pad: 0, sx: if low(m) { if m[0].k == H { self.sc.sx } else { self.sc.smid } } else { 0 }, sums: 0 }
    }
    /// gelu(gate x) * up x, the middle of the feed-forward.
    /// `sums`: where the sums of the result go, or 0.
    fn mix_ffn(&self, pair: &[Mat; 2], x: Ptr, y: Ptr, sums: Ptr, n: usize, prompt: bool) {
        let a = Formats { sums, ..self.mix_args(pair, x, y, MIDDLE, n, 1.0, 1, false) };
        if prompt && self.exact {
            for from in (0..n).step_by(WIDEST) {
                let x = x + (from * H * 2) as Ptr;
                if a.sx != 0 { self.main.launch(self.k.d_sums, ((n - from).min(WIDEST) as u32, 1), 256, &Sums { x, sx: a.sx, k: H as i32, pad: 0 }); }
                self.main.launch(self.k.d_mix_ffn, (groups(MIDDLE, MIX_ROWS), 1), 256, &Formats { x, y: y + (from * MIDDLE * 2) as Ptr, t: (n - from).min(WIDEST) as i32, sums: 0, ..a });
            }
            return;
        }
        if prompt {
            let (k, per) = self.one(pair, n).map_or((self.k.p_mix_ffn, 128), |k| (k.1, LONG_ROWS));
            let (g, first) = hip::tiles_of(n, 2 * MIDDLE, 128, per);
            return self.main.launch(k, g, per as u32, &Formats { parts: 1 + first as i32, ..a });
        }
        self.main.launch(if n <= NARROW { self.k.d_mix8_ffn } else { self.k.d_mix_ffn }, (groups(MIDDLE, MIX_ROWS), 1), 256, &a);
    }
    fn stamp(&self, what: &'static str) { stamps::stamp(&self.main, self.k.d_stamp, what); }
    /// One pass over the `n` tokens whose ids are at `ids`, from position `pos` on. Afterwards sc.x has the input of the output
    /// head, unless `blind`: then only the caches are of interest. `chats`: the tokens belong to several chats, and `pos` means nothing.
    fn graph(&mut self, ids: Ptr, pos: usize, n: usize, prompt: bool, blind: bool, chats: Option<&[Part]>) {
        self.runs += 1;
        let parity = self.stage_parity & 1;
        let spans = chats.map(|c| cut(&c.iter().map(|p| (p.at, p.n, p.pos, p.slot)).collect::<Vec<_>>()));
        let (m, s, k, sc) = (&self.m, &self.main, &self.k, &self.sc);
        let t = n as u32;
        // for whom the inputs are, whose sums are wanted then
        let sums = |m: &[Mat], to: Ptr| if !prompt && low(m) { to } else { 0 };
        let turn = |y: Ptr, wy: Ptr, wx: Ptr, scale: f32, parts: usize, next: &[Mat]| s.launch(k.g_turn, (t, 1), 192, &Turn { y, wy, h: sc.h, wx, x: sc.x, scale, parts: if prompt { 1 } else { parts as i32 }, sx: sums(next, sc.sx) });
        self.stamp("-before");
        s.launch(k.g_words, (t, 1), 256, &Words { m: FormatMat { w: m.head.w, rows: m.head.n as i32, fmt: mixed::kernel_format(m.head.ty) as i32 }, ids, h: sc.h });
        for (at, p) in if prompt { &self.pictures[..] } else { &[] } {
            let (from, to) = (pos.max(*at), (pos + n).min(at + p.tokens()));
            if from >= to { continue; }
            s.sync(); // what the reader saw takes the place of the words
            s.copy_h2d(sc.h + ((from - pos) * H * 4) as Ptr, p.seen().expect("read before the prompt")[(from - at) * H..].as_ptr() as _, (to - from) * H * 4);
            s.sync();
        }
        let seen = prompt && tops(&self.pictures, pos, unsafe { std::slice::from_raw_parts_mut(self.tops, n) });
        if self.win > 0 && self.first > 0 && self.stage_bufs[0] != 0 && self.stage_prefetched != self.first { self.prefetch_layer(5, parity); }
        self.stage_prefetched = NO_PREFETCH;
        turn(0, 0, m.blocks[0].norm, 1.0, 1, &m.blocks[0].qkv);
        for (i, b) in m.blocks.iter().enumerate() {
            // Queued work reaches the GPU only when it is handed over: the first layers go at once.
            if !prompt && matches!(i, 1 | 6 | 20) { s.hand_over(self.ev[3]); }
            let f = far(i);
            self.mix(&b.qkv, sc.x, sc.y, qkv(f), n, 1.0, prompt, false);
            self.stamp(if f { "qkv far" } else { "qkv near" });
            let mut old = 0;
            if f && self.win > 0 {
                let fi = full_index(i);
                let cur = (fi + parity) & 1;
                if self.first > 0 && self.stage_bufs[0] != 0 {
                    if i + 1 == LAYERS && self.kept != 0 { old = self.kept; } else {
                        self.main.wait_event(self.stage_ready[cur].last());
                        old = self.stage_bufs[cur];
                    }
                }
                let next = (fi + 1) * 6 + 5;
                if next < LAYERS && (next + 1 < LAYERS || self.kept == 0) { self.prefetch_layer(next, (fi + 1 + parity) & 1); }
                if next >= LAYERS && self.first > 0 && self.stage_bufs[0] != 0 {
                    self.prefetch_layer(5, parity ^ 1);
                    self.stage_prefetched = self.first;
                }
            }
            if let Some(spans) = &spans { self.look_all(i, n, spans, sums(&[b.out], sc.smid)); } else {
            let mut a = Attn { tops: if seen && !f { p(self.tops) } else { 0 }, ..self.keys(i, old, pos, n) };
            if prompt && !f { (a.k, a.v, a.ring) = (self.wide.0, self.wide.0 + (self.wide.1 * SLOT) as Ptr, self.wide.1 as i32); self.rings(i, pos, true); }
            let d = if f { FAR } else { NEAR };
            s.launch(if f { self.far[0] } else { k.a_prep_near }, ((qkv(f) / d) as u32, t), d as u32, &a);
            if blind && i + 1 == LAYERS { return; }
            self.look(&a, f, n, prompt, sums(&[b.out], sc.smid));
            if prompt && !f { self.rings(i, pos + n, false); }
            }
            self.stamp(if f { "attention far" } else { "attention near" });
            self.mix(&[b.out], sc.mid, sc.y, H, n, 1.0, prompt, false);
            self.stamp("out");
            turn(sc.y, b.post, b.ffn_norm, 1.0, 1, &b.pair);
            self.stamp("turn 1");
            self.mix_ffn(&b.pair, sc.x, sc.mid, sums(&[b.down], sc.smid), n, prompt);
            self.stamp("gate, up");
            self.mix(&[b.down], sc.mid, sc.y, H, n, MIDDLE_SCALE, prompt, false);
            self.stamp("down");
            turn(sc.y, b.ffn_post, if i + 1 < LAYERS { m.blocks[i + 1].norm } else { m.norm }, b.scale, DOWN_PARTS, m.blocks.get(i + 1).map_or(std::slice::from_ref(&m.head), |b| &b.qkv));
            self.stamp("turn 2");
        }
    }
    /// The arguments of layer `i`'s attention for `n` tokens from `pos` on. `old`: where the blocks are that have left the window.
    fn keys(&self, i: usize, old: Ptr, pos: usize, n: usize) -> Attn {
        let (f, b, sc) = (far(i), &self.m.blocks[i], &self.sc);
        let ring = if !f { RING } else if self.win > 0 { self.win * KV_POS } else { self.ctx };
        Attn { y: sc.y, wq: b.q_norm, wk: b.k_norm, turns: sc.turns + if f { NEAR as Ptr / 2 * 8 } else { 0 }, k: self.kv[i].0, v: self.kv[i].1, part: sc.part, dots: sc.dots, x: sc.mid, tops: 0, old, step: (KV_POS * self.form.both()) as i64, kstep: (KV_POS * self.form.k) as i64, vstep: (KV_POS * self.form.v) as i64, pos: pos as i32, window: if f { 1 << 30 } else { WINDOW as i32 }, ring: ring as i32, t: n as i32, unit: 0, u0: 0, parts: 1, first: if f { (self.first * KV_POS) as i32 } else { 0 } }
    }
    /// Copies what a layer near needs to go on from `pos` between the chat's ring and a prompt's: `there`, or back.
    fn rings(&self, i: usize, pos: usize, there: bool) {
        let from = pos.saturating_sub(WINDOW) / 16 * 16;
        if pos == from { return; }
        for (own, wide) in [(self.kv[i].0, self.wide.0), (self.kv[i].1, self.wide.0 + (self.wide.1 * SLOT) as Ptr)] {
            let ((f, fr), (t, tr)) = if there { ((own, RING), (wide, self.wide.1)) } else { ((wide, self.wide.1), (own, RING)) };
            self.main.launch(self.k.p_ring, (groups(pos - from, 4), 1), 256, &RingA { from: f, to: t, fring: fr as i32, tring: tr as i32, pos: from as i32, words: (SLOT / 4) as i32 });
        }
    }
    /// Attention of `n` tokens whose queries, keys and values are ready.
    /// `sums`: where those of the result go, or 0.
    fn look(&self, a: &Attn, f: bool, n: usize, prompt: bool, sums: Ptr) {
        let (kind, heads) = (f as usize, sizes(f).0);
        let (tokens, lanes) = GROUP[kind];
        for from in (0..n).step_by(BATCH[kind]) {
            let t = (n - from).min(BATCH[kind]);
            let pos = a.pos as usize + from;
            let (u0, parts) = if prompt { (0, PARTS[kind]) } else { units(pos, t, f) };
            let a = Attn { y: a.y + (from * qkv(f) * 4) as Ptr, x: a.x + (from * heads * 2) as Ptr, pos: pos as i32, t: t as i32, unit: if prompt { 0 } else { super::super::unit(pos, f) as i32 }, u0: u0 as i32, parts: parts as i32, tops: if a.tops == 0 { 0 } else { a.tops + (from * 4) as Ptr }, ..*a };
            if f && prompt { self.main.launch(self.far[3], (KV[1] as u32 * groups(t, super::super::PROMPT), parts as u32), lanes, &a); }
            else { self.main.launch(if f { self.far[1] } else { self.k.a_near }, ((KV[kind] * parts) as u32, groups(t, tokens)), lanes, &a); }
            let (g, d) = ((HEADS as u32, t as u32), if f { FAR } else { NEAR } as u32);
            if sums != 0 { self.main.launch(if f { self.far_sums[0] } else { self.k.a_join_near_s }, g, d, &Summed { a, sums }); } else { self.main.launch(if f { self.far[2] } else { self.k.a_join_near }, g, d, &a); }
        }
    }
    /// The scores of up to WIDEST tokens from their inputs at `x`.
    fn head(&self, x: Ptr, n: usize) { self.mix(&[self.m.head], x, self.sc.logits, LOGITS, n, 1.0, false, true); }
    fn wrote(&mut self, pos: usize, n: usize) { self.held = (self.held.0.max((pos + n).saturating_sub(RING)), pos + n); }
    /// Copies the blocks that leave the window to the host spill before anything overwrites their slots.
    fn advance_kv(&mut self, end: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        if self.win == 0 { return; }
        let blocks = end.div_ceil(KV_POS).max(1);
        let target = blocks.saturating_sub(self.win);
        if target <= self.first { return; }
        if target > self.spill_blocks { panic!("KV streaming: a context of {end} positions needs {target} spill blocks, the spill holds {}", self.spill_blocks); }
        let check = std::env::var_os("PYROCLAST_SPILL_SUMS").is_some();
        self.spill_src.record(&self.main);
        self.spill_copy.wait_event(self.spill_src.last());
        for b in self.first..target {
            let slot = b & self.win_mask as usize;
            for layer in (0..LAYERS).filter(|&i| far(i)) {
                let fi = full_index(layer);
                let (kptr, vptr) = self.kv[layer];
                let src_k = kptr + (slot * k_bytes) as Ptr;
                let src_v = vptr + (slot * v_bytes) as Ptr;
                let dst = unsafe { self.spill_host.add(fi * self.spill_per_layer + b * (k_bytes + v_bytes)) };
                self.spill_copy.copy_d2h(dst, src_k, k_bytes);
                self.spill_copy.copy_d2h(unsafe { dst.add(k_bytes) }, src_v, v_bytes);
                if check {
                    self.spill_copy.sync();
                    let mut back = vec![0u8; k_bytes];
                    self.spill_copy.copy_d2h(back.as_mut_ptr(), src_k, k_bytes);
                    self.spill_copy.sync();
                    if back.as_slice() != unsafe { std::slice::from_raw_parts(dst, k_bytes) } { panic!("spilled block {b} layer {layer} K differs from its window slot"); }
                    back.resize(v_bytes, 0);
                    self.spill_copy.copy_d2h(back.as_mut_ptr(), src_v, v_bytes);
                    self.spill_copy.sync();
                    if back.as_slice() != unsafe { std::slice::from_raw_parts(dst.add(k_bytes), v_bytes) } { panic!("spilled block {b} layer {layer} V differs from its window slot"); }
                }
            }
        }
        let from = self.first;
        self.first = target;
        self.spill_dst.record(&self.spill_copy);
        self.main.wait_event(self.spill_dst.last());
        self.keep_last(from);
    }
    /// Brings the last layer's blocks from block `from` on, which have left the window, to where they stay in VRAM. They are in RAM already.
    fn keep_last(&self, from: usize) {
        if self.kept == 0 || from >= self.first { return; }
        let each = KV_POS * self.form.both();
        self.spill_copy.sync();
        self.main.copy_h2d(self.kept + (from * each) as Ptr, unsafe { self.spill_host.add(full_index(LAYERS - 1) * self.spill_per_layer + from * each) }, (self.first - from) * each);
        self.main.sync();
    }
    /// Starts fetching the spilled blocks of one full layer into staging buffer `buf`; attention waits for it first.
    fn prefetch_layer(&self, layer: usize, buf: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        if self.win == 0 || self.stage_bufs[0] == 0 || self.first == 0 { return; }
        let n = self.first * (k_bytes + v_bytes);
        let stage = self.stage_bufs[buf];
        let src = unsafe { self.spill_host.add(full_index(layer) * self.spill_per_layer) };
        self.stage_free[buf].record(&self.main);
        self.spill_copy.wait_event(self.stage_free[buf].last());
        self.spill_copy.copy_h2d(stage, src, n);
        self.stage_ready[buf].record(&self.spill_copy);
    }
    /// Saves the full-layer history of the current conversation into a parked conversation's buffer.
    fn save_stream_full(&self, n: usize, room: usize, buf: *mut u8) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        let (positions, stride) = (n.min(room), room * self.form.both());
        let blocks_total = positions.div_ceil(KV_POS);
        let mut fi = 0;
        for layer in (0..LAYERS).filter(|&i| far(i)) {
            let (kptr, vptr) = self.kv[layer];
            let part_k = unsafe { buf.add(fi * stride) };
            let part_v = unsafe { buf.add(fi * stride + room * self.form.k) };
            let layer_host = unsafe { self.spill_host.add(fi * self.spill_per_layer) };
            for b in 0..self.first.min(blocks_total) {
                let src = unsafe { layer_host.add(b * (k_bytes + v_bytes)) };
                unsafe {
                    std::ptr::copy_nonoverlapping(src, part_k.add(b * k_bytes), k_bytes);
                    std::ptr::copy_nonoverlapping(src.add(k_bytes), part_v.add(b * v_bytes), v_bytes);
                }
            }
            for b in self.first..blocks_total {
                let start = b * KV_POS;
                let count = (positions - start).min(KV_POS);
                if count == 0 { continue; }
                let slot = b & self.win_mask as usize;
                self.main.copy_d2h(unsafe { part_k.add(start * self.form.k) }, kptr + (slot * k_bytes) as Ptr, count * self.form.k);
                self.main.copy_d2h(unsafe { part_v.add(start * self.form.v) }, vptr + (slot * v_bytes) as Ptr, count * self.form.v);
            }
            fi += 1;
        }
        self.main.sync();
    }
    /// Restores a parked conversation's full-layer history into the active spill and window.
    fn restore_stream_full(&mut self, p: &Parked, keep: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        let room = p.tokens.len().next_multiple_of(16);
        let stride = room * self.form.both();
        let blocks_keep = keep.div_ceil(KV_POS);
        let first = blocks_keep.saturating_sub(self.win);
        let keep_round = keep.next_multiple_of(16);
        let load_blocks = keep_round.div_ceil(KV_POS);
        let mut fi = 0;
        for layer in (0..LAYERS).filter(|&i| far(i)) {
            let (kptr, vptr) = self.kv[layer];
            let part_k = unsafe { p.kv.add(fi * stride) };
            let part_v = unsafe { p.kv.add(fi * stride + room * self.form.k) };
            let layer_host = unsafe { self.spill_host.add(fi * self.spill_per_layer) };
            for b in 0..first {
                let dst = unsafe { layer_host.add(b * (k_bytes + v_bytes)) };
                unsafe {
                    std::ptr::copy_nonoverlapping(part_k.add(b * k_bytes), dst, k_bytes);
                    std::ptr::copy_nonoverlapping(part_v.add(b * v_bytes), dst.add(k_bytes), v_bytes);
                }
            }
            for b in first..load_blocks {
                let start = b * KV_POS;
                let end = keep_round.min(start + KV_POS);
                if end <= start { continue; }
                let count = end - start;
                let slot = b & self.win_mask as usize;
                self.main.copy_h2d(kptr + (slot * k_bytes) as Ptr, unsafe { part_k.add(start * self.form.k) as *const u8 }, count * self.form.k);
                self.main.copy_h2d(vptr + (slot * v_bytes) as Ptr, unsafe { part_v.add(start * self.form.v) as *const u8 }, count * self.form.v);
            }
            fi += 1;
        }
        self.first = first;
        self.keep_last(0);
        self.stage_prefetched = NO_PREFETCH;
        self.main.sync();
    }
    /// Truncates the streamed full-layer state to `pos` tokens, restoring any blocks that become resident again.
    fn truncate_stream_full(&mut self, pos: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        if self.win == 0 { return; }
        let blocks = pos.div_ceil(KV_POS);
        let target = blocks.saturating_sub(self.win);
        if target < self.first {
            let end = self.first.min(blocks);
            for b in target..end {
                let slot = b & self.win_mask as usize;
                for layer in (0..LAYERS).filter(|&i| far(i)) {
                    let fi = full_index(layer);
                    let (kptr, vptr) = self.kv[layer];
                    let src = unsafe { self.spill_host.add(fi * self.spill_per_layer + b * (k_bytes + v_bytes)) };
                    self.main.copy_h2d(kptr + (slot * k_bytes) as Ptr, src, k_bytes);
                    self.main.copy_h2d(vptr + (slot * v_bytes) as Ptr, unsafe { src.add(k_bytes) }, v_bytes);
                }
            }
            self.main.sync();
        }
        self.first = target;
    }

    // ------------------------------------------------------------ writing
    /// Queues a pass over `ids` and hands it to the GPU.
    fn pass(&mut self, ids: &[u32], sample: Option<(&Sampling, &[f32], &[usize])>, logits: bool) {
        let (pos, n) = (self.tokens.len(), ids.len());
        if self.win > 0 { self.advance_kv(pos + n); }
        let at = unsafe { self.h_ids.add(self.ctx) };
        for (i, &id) in ids.iter().enumerate() { unsafe { *at.add(i) = word(id) }; }
        self.graph(p(at), pos, n, false, false, None);
        self.stage_parity ^= 1;
        if logits || sample.is_some() { self.head(self.sc.x, n); self.stamp("head"); }
        self.step = self.step.wrapping_add(1).max(1);
        if let Some((sp, us, adjust)) = sample { self.draw(0, n, sp, us, adjust); self.stamp("draw"); }
        self.main.hand_over(self.ev[3]);
        self.wrote(pos, n);
    }
    /// Queues the draw of a token from each of `n` rows of logits, from row `first` on.
    fn draw(&self, first: usize, n: usize, sp: &Sampling, us: &[f32], adjust: &[usize]) {
        let (k, s, sc) = (&self.k, &self.main, &self.sc);
        let mode = if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 { 2 } else { 0 };
        for from in (0..n).step_by(DRAWN) {
            let (rows, at) = ((n - from).min(DRAWN), |p: Ptr, each: usize| p + ((first + from) * each) as Ptr);
            let logits = at(sc.logits, LOGITS * 4);
            let a = Sample { logits, red: at(sc.red, 2048), list: at(sc.list, 8192), token: at(sc.token, 4), out: at(p(self.outs), 64), seq: self.step, mode, top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p, u: std::array::from_fn(|t| us.get(from + t).copied().unwrap_or(0.0)) };
            let g = |per: usize| (groups(LOGITS, per), rows as u32);
            let most = adjust.iter().skip(from).take(rows).copied().max().unwrap_or(0);
            if most > 0 { s.launch(k.s_adjust, (groups(most, 64), rows as u32), 64, &Adjust { logits, list: at(p(self.h_adjust), PENALIZED * 8), n: std::array::from_fn(|t| adjust.get(from + t).map_or(0, |&x| x as i32)), rep: sp.penalty.repeat }); }
            s.launch(k.s_max, g(4096), 256, &a);
            match mode {
                0 => {
                    s.launch(k.s_sum, g(4096), 256, &a);
                    let mut b = Top { v: logits, hist: at(sc.hist, 8192), meta: at(sc.meta, 16), cnt: at(sc.cnt, 1024), out: a.list, stride: LOGITS as i32, n0: LOGITS as i32, inc: 0, level: 0 };
                    for level in 0..3 { b.level = level; s.launch(k.t_hist, g(8192), 256, &b); s.launch(k.t_pick, (1, rows as u32), 32, &b); }
                    s.launch(k.t_count, g(8192), 256, &b);
                    s.launch(k.t_emit, g(8192), 256, &b);
                }
                2 => s.launch(k.s_gum, g(4096), 256, &a),
                _ => {}
            }
            s.launch(k.s_pick, (1, rows as u32), 256, &a);
        }
    }
    /// Waits for the token drawn from row `t`. None: its nucleus is wider than the GPU's 2048 candidates.
    fn drawn(&self, t: usize) -> Option<u32> {
        let o = unsafe { &*self.outs.add(t) };
        wait(o, self.step);
        unsafe { if std::ptr::read_volatile(&o.overflow) != 0 { None } else { Some(std::ptr::read_volatile(&o.token)) } }
    }
    fn row(&self, t: usize) -> Vec<f32> {
        let mut v = vec![0f32; VOCAB];
        self.main.sync();
        self.main.copy_d2h(v.as_mut_ptr() as _, self.sc.logits + (t * LOGITS * 4) as Ptr, VOCAB * 4);
        self.main.sync();
        v
    }
    /// Guesses up to `most` tokens after `input`, as long as they are likely enough to be right together: how many, and the guesses with the
    /// one that was refused.
    fn sketch(&mut self, input: u32, most: usize, sp: &Sampling, us: &[f32], trust: Option<&Trust>) -> (usize, Vec<(u32, f32)>) {
        let (Some(d), Some((_, row))) = (&self.draft, self.last.filter(|l| l.0 == self.runs)) else { return (0, vec![]) };
        let (pos, m, sc) = (self.tokens.len(), &self.m, &self.sc);
        let [near, far] = draft::last(LAYERS).map(|i| self.keys(i, self.kept, pos, 1));
        let lent = draft::Lent {
            s: &self.main, flush: &|| self.main.hand_over(self.ev[2]), stamp: &|w| self.stamp(w), state: (sc.x + (row * H * 2) as Ptr, false), keys: [near, far], kv: self.opt.kv,
            word: &|ids, h| self.main.launch(self.k.g_words, (1, 1), 256, &Words { m: FormatMat { w: m.head.w, rows: m.head.n as i32, fmt: mixed::kernel_format(m.head.ty) as i32 }, ids, h }),
        };
        let mut all = 1.0;
        let trust = trust.unwrap_or(&self.trust);
        let (_, mut g, refused) = d.guess(&lent, input, pos, most, sp, us, draft::Eager { bar: self.opt.bar, ready: READY.min(self.opt.bar), ahead: 1, narrow: NARROW - 1 }, &mut |i, sure| { all *= trust[i][draft::bin(sure)]; all });
        let n = g.len();
        g.extend(refused);
        (n, g)
    }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        let mut w = self.writing(first, max, sp);
        while !w.over { self.fit(self.tokens.len()); self.go_on(&mut w, rules.as_deref_mut(), f); }
    }
    /// An answer of the present chat that begins after `first`.
    fn writing(&mut self, first: u32, max: usize, sp: &Sampling) -> Writing {
        if self.opt.guess > 0 && self.opt.copy > 0 { self.look.start(&self.tokens, first); }
        let repeats = Repeats::new(sp.penalty, self.usual.clone(), self.tokens.iter().copied().chain([first]).collect());
        // under penalties most guesses are wrong: such an answer has its own trust, so that it spoils no other
        let trust = repeats.is_some().then(|| Box::new(self.trust));
        Writing { input: first, left: max, sp: *sp, repeats, trust, over: false, told: Told::default() }
    }
    /// What may come next in an answer of the present chat, in a pass with `room` rows for it: a copy from the text, which is judged also when
    /// it is not used, and what is guessed, each with how sure the draft model is, and after them the one it was not sure enough of; none if that is the copy.
    fn guesses(&mut self, w: &Writing, room: usize, drafts: bool) -> (Vec<u32>, Vec<u32>, Vec<(u32, f32)>) {
        let most = if self.opt.guess == 0 { 0 } else { self.opt.copy.min(WIDEST - 1) };
        let text: Vec<u32> = if most > 0 { self.look.guess(most.min(room - 1)).into_iter().take_while(|&t| word(t) == t).collect() } else { vec![] };
        if !text.is_empty() && self.look.rate[self.look.class] > if drafts { 0.8 } else { 0.3 } { return (text.clone(), text, vec![]); }
        if !drafts || room < 2 { return (text, vec![], vec![]); }
        let pos = self.tokens.len(); // one random number per position, so the text does not depend on how it was cut into passes
        let us: Vec<f32> = (0..draft::MOST).map(|t| uniform(w.sp.seed, pos + t)).collect();
        let (n, sketched) = self.sketch(w.input, self.opt.guess.min(room - 1).min(WIDEST - 1), &w.sp, &us, w.trust.as_deref());
        (text, sketched[..n].iter().map(|g| g.0).collect(), sketched)
    }
    /// Goes on with an answer until it is over, the chat needs more memory, or `pause` is set.
    fn go_on(&mut self, w: &mut Writing, mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        let drafts = self.draft.is_some() && self.opt.guess > 0;
        let mut passes = 0;
        stamps::forget();
        loop {
            let pos = self.tokens.len();
            w.left = w.left.min(self.ctx.saturating_sub(pos + WIDEST)); // tokens that can still come
            if w.left == 0 { w.over = true; }
            if w.over || pos + WIDEST > self.room() || passes > 0 && self.paused() { break; }
            let (text, guess, sketched) = self.guesses(w, room_to_step(pos).min(w.left), drafts);
            let ids: Vec<u32> = std::iter::once(w.input).chain(guess.iter().copied()).collect();
            let us: Vec<f32> = (0..ids.len()).map(|t| uniform(w.sp.seed, pos + t)).collect();
            let mut adjust = vec![];
            self.lists(w, &ids, 0, &mut adjust);
            self.pass(&ids, Some((&w.sp.clone(), &us, &adjust)), false);
            self.take(w, &guess, &sketched, 0, pos, &us, &text, rules.as_deref_mut(), f, ids.len() - 1);
            self.stats.passes += 1;
            passes += 1;
        }
        self.main.sync();
        stamps::report();
    }
    /// Feeds tokens through the decode path, `n` per pass, without drawing. With `logits`, returns them for every token.
    fn feed(&mut self, ids: &[u32], n: usize, mut logits: Option<&mut dyn FnMut(&[f32])>) {
        let mut rest = ids;
        while !rest.is_empty() {
            let (g, after) = rest.split_at(n.min(WIDEST).min(room_to_step(self.tokens.len())).min(rest.len()));
            rest = after;
            self.pass(g, None, logits.is_some());
            self.main.sync();
            self.tokens.extend_from_slice(g);
            if let Some(f) = &mut logits { for t in 0..g.len() { f(&self.row(t)); } }
        }
    }

    // ------------------------------------------------------------ reading
    /// `under_way`: tokens at the end that the GPU has yet to finish.
    fn report_progress(&mut self, under_way: usize) {
        if let Some(f) = self.progress.as_mut() { f(self.progress_cache, self.tokens.len() - under_way, true); }
    }
    fn prepare(&mut self, ids: &[u32]) -> Result<(usize, usize), String> { self.fit(ids.len()); let (reused, read, _) = self.prepare_part(ids, usize::MAX)?; Ok((reused, read)) }
    /// The same for about `most` tokens at a time. The last value: whether that was all.
    fn prepare_part(&mut self, ids: &[u32], most: usize) -> Result<(usize, usize, bool), String> {
        let want = (ids.len() - 1).min(self.ctx - WIDEST);
        let same = self.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(want);
        if self.tokens.len() > same { self.back_to(same); }
        let reused = self.tokens.len();
        self.progress_cache = reused;
        self.report_progress(0);
        for (at, p) in self.pictures.clone() { if at < want && at + p.tokens() > reused && p.seen().is_none() && !self.cancel.load(Relaxed) { self.read_picture(&p)?; } }
        let all = want - reused;
        let now = if all > most.saturating_add(most / 4) { most } else { all };
        self.after = all - now;
        self.prefill(&ids[reused..reused + now], None);
        self.after = 0;
        if now < all { return Ok((reused, now, false)); }
        self.splits.clear();
        self.mark(false);
        Ok((reused, all, true))
    }
    /// Loads the picture reader into RAM if it is not there yet. Needed before a prompt with these pictures.
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        if pictures.iter().any(|(_, p)| Eyes::room(p) > self.m.desk.1) { return Err("this picture is too large: send a smaller one".into()); }
        if self.eyes.is_none() { self.eyes = Some((Eyes::load(file.ok_or("there is no picture reader")?, self.opt.eyes_memory)?, Stream::new(), hip::Ferry::new())); }
        Ok(())
    }
    /// The picture is read where the first weights lie, which come back from RAM afterwards, as with Muse.
    fn read_picture(&mut self, p: &Picture) -> Result<(), String> {
        let (eyes, copy, ferry) = self.eyes.as_mut().expect("open_eyes comes first");
        let (at, size) = self.m.desk;
        self.main.sync();
        if self.lent.0.is_null() {
            self.lent = (hip::try_host_alloc(size, false).unwrap_or_else(|_| Box::leak(vec![0u8; size].into_boxed_slice()).as_mut_ptr()), size);
            self.main.copy_d2h(self.lent.0, at, size);
            self.main.sync();
        }
        eyes.read(p, at, self.main, *copy, ferry)?;
        self.main.copy_h2d(at, self.lent.0, size);
        self.main.sync();
        Ok(())
    }
    /// Drops everything after the first `same` tokens, and as much more as it must: to the newest checkpoint before them if the
    /// rings no longer reach back far enough.
    fn back_to(&mut self, same: usize) {
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        while self.marks.last().is_some_and(|m| m.pos > same) { let m = self.marks.pop().unwrap(); self.spare.push(m.buf); }
        let mut pos = same;
        if same.saturating_sub(WINDOW) < self.held.0 {
            pos = self.marks.last().map_or(0, |m| m.pos);
            if let Some(m) = self.marks.last() { self.window(m.pos, m.buf, true); self.main.sync(); }
            self.held.0 = pos.saturating_sub(WINDOW);
        }
        self.held.1 = pos;
        self.tokens.truncate(pos);
        self.last = None;
        self.truncate_stream_full(pos);
    }
    /// Before `prepare`: if `ids` goes on from a conversation set aside in RAM, brings that one back; if it would overwrite much of
    /// the present one, sets that one aside first. Returns whether one was brought back.
    fn switch_to(&mut self, ids: &[u32]) -> bool {
        if self.opt.park == 0 || ids.is_empty() { return false; }
        let common = |t: &[u32]| t.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let newest = |marks: &[Checkpoint], same: usize| marks.iter().map(|m| m.pos).filter(|&p| p <= same).max().unwrap_or(0);
        let same = common(&self.tokens).min(ids.len() - 1);
        let here = if same.saturating_sub(WINDOW) >= self.held.0 { same } else { newest(&self.marks, same) };
        // Where this prompt leaves a conversation we know, the next one may well leave too: a checkpoint there will serve it.
        let fork = self.parked.iter().map(|p| common(&p.tokens)).chain(self.chats_common(ids)).fold(common(&self.tokens), usize::max);
        if fork >= 1024 && fork + 1024 < ids.len() && self.splits.iter().all(|s| s.abs_diff(fork) > 512) { self.splits.push(fork); }
        let best = self.parked.iter().enumerate().map(|(i, p)| (newest(&p.marks, common(&p.tokens).min(ids.len() - 1)), i)).max(); // (kept, which)
        let next = best.filter(|b| b.0 > here + 1024).map(|(keep, i)| (keep, self.parked.remove(i)));
        // A new answer to the same question loses little; another conversation loses nearly everything.
        if self.tokens.len() >= 2048 && self.tokens.len() - here > self.tokens.len() / 4 { self.set_aside(next.as_ref().map_or(0, |n| self.weight(&n.1))); }
        let Some((keep, p)) = next else { return false };
        self.bring_back(p, keep);
        true
    }
    fn weight(&self, p: &Parked) -> usize { p.size + p.marks.len() * HELD }
    /// Buffers for checkpoints go back to the pile, or to the system if there are enough.
    fn recycle(&mut self, marks: Vec<Checkpoint>) {
        for m in marks { if self.spare.len() + self.marks.len() + self.other_marks() < self.pool { self.spare.push(m.buf); } else { hip::host_free(m.buf); } }
    }
    fn forget(&mut self, p: Parked) { hip::host_free(p.kv); self.recycle(p.marks); }
    /// Copies the first `n` positions of the blocks without a window to `buf`, or `back` from there; `room`: positions `buf` is laid out for.
    fn whole(&self, n: usize, room: usize, buf: *mut u8, back: bool) {
        let mut at = buf;
        for (part, size) in self.kv.iter().enumerate().filter(|x| far(x.0)).flat_map(|x| [(x.1.0, self.form.k), (x.1.1, self.form.v)]) {
            if back { self.main.copy_h2d(part, at, n * size); } else { self.main.copy_d2h(at, part, n * size); }
            at = unsafe { at.add(room * size) };
        }
    }
    /// `other`: bytes of a conversation that is about to come back and may stay in RAM as well.
    fn set_aside(&mut self, other: usize) {
        self.mark(false); // its end
        let len = self.tokens.len();
        if self.marks.last().is_none_or(|m| m.pos != len) { return; }
        let last = self.marks.len().saturating_sub(3);
        let keeps = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= last).count();
        let (room, each) = (len.next_multiple_of(16), HELD);
        let size = room * self.form.both() * FULL_LAYERS;
        let need = size + keeps * each;
        if need + other > self.opt.park { return; }
        // an earlier copy of the same conversation is of no more use
        while let Some(i) = self.parked.iter().position(|p| self.tokens.starts_with(&p.tokens)) { let p = self.parked.remove(i); self.forget(p); }
        self.make_room(need + other);
        let Ok(kv) = hip::try_host_alloc(size, false) else { return };
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        if self.win > 0 { self.save_stream_full(room, room, kv); } else { self.whole(room, room, kv, false); }
        self.main.sync();
        let (mut marks, mut rest) = (vec![], vec![]);
        for (i, m) in std::mem::take(&mut self.marks).into_iter().enumerate() { if m.base || i >= last { marks.push(m) } else { rest.push(m) } }
        self.recycle(rest);
        while self.spare.len() < 3 { match hip::try_host_alloc(each, false) { Ok(b) => self.spare.push(b), Err(_) => break } }
        self.clock += 1;
        self.parked.push(Parked { tokens: std::mem::take(&mut self.tokens), kv, size, marks, used: self.clock });
        // nothing of it is left here
        self.held = (0, 0);
        if self.win > 0 { self.first = 0; self.stage_prefetched = NO_PREFETCH; }
    }
    /// Goes on from the first `keep` tokens of `p`, where it has a checkpoint. A copy stays in RAM if most of it lies beyond.
    fn bring_back(&mut self, mut p: Parked, keep: usize) {
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        let old = std::mem::take(&mut self.marks);
        self.recycle(old);
        if self.win > 0 { self.restore_stream_full(&p, keep); } else { self.whole(keep.next_multiple_of(16), p.tokens.len().next_multiple_of(16), p.kv, true); }
        let i = p.marks.iter().position(|m| m.pos == keep).unwrap();
        self.window(keep, p.marks[i].buf, true);
        self.main.sync();
        self.tokens = p.tokens[..keep].to_vec();
        self.held = (keep.saturating_sub(WINDOW), keep);
        self.last = None;
        if keep > p.tokens.len() / 4 * 3 {
            let after = p.marks.split_off(i + 1);
            self.marks = std::mem::take(&mut p.marks);
            self.recycle(after);
            hip::host_free(p.kv);
        } else {
            if let Some(buf) = self.spare.pop() {
                let m = &p.marks[i];
                unsafe { std::ptr::copy_nonoverlapping(m.buf, buf, HELD) };
                self.marks.push(Checkpoint { buf, ..*m });
            }
            self.clock += 1;
            p.used = self.clock;
            self.parked.push(p);
        }
    }
    /// Chats in RAM make room for one of `need` bytes, the one used longest ago first.
    fn make_room(&mut self, need: usize) {
        while !self.parked.is_empty() && self.parked.iter().map(|p| self.weight(p)).sum::<usize>() + need > self.opt.park {
            let i = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used).unwrap();
            let p = self.parked.remove(i);
            self.forget(p);
        }
    }

    // ------------------------------------------------------------ chats for the SSD, see run.rs and keep.rs
    fn knows(&self, ids: &[u32]) -> usize {
        let newest = |p: &Parked| { let same = p.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len().saturating_sub(1)); p.marks.iter().map(|m| m.pos).filter(|&p| p <= same).max().unwrap_or(0) };
        (0..self.chats.len()).map(|i| self.keeps(i, ids)).chain(self.parked.iter().map(newest)).max().unwrap_or(0)
    }
    /// Hands out the first `room` positions of the keys, or of the values, of a layer that sees everything.
    fn column(&self, layer: usize, values: bool, room: usize, out: &mut dyn FnMut(Piece) -> bool) -> bool {
        const PIECE: usize = 32 << 20;
        let (k, v) = (KV_POS * self.form.k, KV_POS * self.form.v);
        let (at, size, skip) = if values { (self.kv[layer].1, self.form.v, k) } else { (self.kv[layer].0, self.form.k, 0) };
        let card = |from: Ptr, n: usize, out: &mut dyn FnMut(Piece) -> bool| (0..n).step_by(PIECE).all(|i| {
            let mut b = vec![0u8; PIECE.min(n - i)];
            self.main.copy_d2h(b.as_mut_ptr(), from + i as Ptr, b.len());
            self.main.sync();
            out(Piece::Bytes(&b))
        });
        if self.win == 0 { return card(at, room * size, out); }
        (0..room.div_ceil(KV_POS)).all(|b| {
            let n = (room - b * KV_POS).min(KV_POS) * size;
            if b >= self.first { return card(at + ((b & self.win_mask as usize) * KV_POS * size) as Ptr, n, out); }
            out(Piece::Bytes(unsafe { std::slice::from_raw_parts(self.spill_host.add(full_index(layer) * self.spill_per_layer + b * (k + v) + skip), n) }))
        })
    }
    fn hand_out(&mut self, i: usize, out: &mut dyn FnMut(Piece) -> bool) -> Result<bool, String> {
        let bytes = |p: *mut u8, n: usize| unsafe { std::slice::from_raw_parts(p, n) };
        let slots = self.chats.len();
        if i >= slots {
            let p = &self.parked[i - slots];
            let h = Head { tokens: p.tokens.clone(), marks: p.marks.iter().map(|m| (m.pos, m.base, 0)).collect(), bytes: self.weight(p) };
            return Ok(out(Piece::Head(&h)) && bytes(p.kv, p.size).chunks(32 << 20).all(|c| out(Piece::Bytes(c))) && p.marks.iter().all(|m| out(Piece::Bytes(bytes(m.buf, HELD)))));
        }
        self.select(i);
        self.mark(false); // its end
        let len = self.tokens.len();
        if len == 0 || self.marks.last().is_none_or(|m| m.pos != len) { return Err("this chat cannot be kept now".into()); }
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        let last = self.marks.len().saturating_sub(3);
        let keep: Vec<&Checkpoint> = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= last).map(|x| x.1).collect();
        let room = len.next_multiple_of(16);
        let h = Head { tokens: self.tokens.clone(), marks: keep.iter().map(|m| (m.pos, m.base, 0)).collect(), bytes: room * self.form.both() * FULL_LAYERS + keep.len() * HELD };
        Ok(out(Piece::Head(&h)) && (0..LAYERS).filter(|&l| far(l)).all(|l| [false, true].into_iter().all(|v| self.column(l, v, room, out))) && keep.iter().all(|m| out(Piece::Bytes(bytes(m.buf, HELD)))))
    }
    fn take_in(&mut self, h: Head, read: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<(), String> {
        let len = h.tokens.len();
        let size = len.next_multiple_of(16) * self.form.both() * FULL_LAYERS;
        if len == 0 || h.bytes != size + h.marks.len() * HELD || h.marks.last().is_none_or(|m| m.0 != len) || h.marks[0].0 == 0 || h.marks.windows(2).any(|w| w[0].0 >= w[1].0) { return Err("the file does not fit this model".into()); }
        if len >= self.ctx { return Err(format!("the chat has {len} tokens, and {} is the longest possible now", self.ctx)); }
        let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
        if h.bytes > self.opt.park { return Err(format!("the chat takes {:.1} GiB, and --park allows {:.1} GiB of RAM for chats", gib(h.bytes), gib(self.opt.park))); }
        self.make_room(h.bytes);
        let mut p = Parked { tokens: h.tokens, kv: hip::try_host_alloc(size, false)?, size, marks: vec![], used: 0 };
        let mut all = || -> Result<(), String> {
            read(unsafe { std::slice::from_raw_parts_mut(p.kv, size) })?;
            for m in &h.marks {
                let buf = hip::try_host_alloc(HELD, false)?;
                p.marks.push(Checkpoint { pos: m.0, buf, base: m.1 });
                read(unsafe { std::slice::from_raw_parts_mut(buf, HELD) })?;
            }
            Ok(())
        };
        if let Err(e) = all() { self.forget(p); return Err(e); }
        while let Some(i) = self.parked.iter().position(|x| p.tokens.starts_with(&x.tokens)) { let x = self.parked.remove(i); self.forget(x); }
        self.clock += 1;
        p.used = self.clock;
        self.parked.push(p);
        Ok(())
    }
    /// Copies what the blocks with a window need to go on from `pos`: to `buf`, or `back` from there.
    fn window(&self, pos: usize, buf: *mut u8, back: bool) {
        let (from, to) = (pos.saturating_sub(WINDOW) / 16 * 16, pos.next_multiple_of(16));
        let mut at = buf;
        for (kv, size) in self.kv.iter().enumerate().filter(|x| !far(x.0)).map(|x| (x.1, SLOT)) {
            for part in [kv.0, kv.1] {
                let mut a = from;
                while a < to { // in one piece, or two around the ring's end
                    let slot = a % RING;
                    let n = (to - a).min(RING - slot);
                    let gpu = part + (slot * size) as Ptr;
                    if back { self.main.copy_h2d(gpu, at, n * size); } else { self.main.copy_d2h(at, gpu, n * size); }
                    at = unsafe { at.add(n * size) };
                    a += n;
                }
            }
        }
        debug_assert!(at as usize - buf as usize <= HELD);
    }
    /// Keeps a checkpoint at the present position.
    fn mark(&mut self, base: bool) {
        let pos = self.tokens.len();
        if pos < 256 || self.marks.last().is_some_and(|m| m.pos >= pos) || pos.saturating_sub(WINDOW) < self.held.0 { return; }
        if self.spare.is_empty() && self.marks.len() < 2 { self.borrow_mark(); }
        if self.spare.is_empty() {
            if self.marks.len() < 2 { return; }
            // drop the one whose loss leaves the smallest gap
            if self.marks.iter().filter(|m| m.base).count() > 2 { self.marks.iter_mut().find(|m| m.base).unwrap().base = false; }
            let i = (0..self.marks.len() - 1).filter(|&i| !self.marks[i].base).min_by_key(|&i| self.marks[i + 1].pos - if i == 0 { 0 } else { self.marks[i - 1].pos }).unwrap_or(0);
            let m = self.marks.remove(i);
            self.spare.push(m.buf);
        }
        let buf = self.spare.pop().unwrap();
        self.main.sync(); // a copy queued right after an event record can overtake the kernels before it
        self.window(pos, buf, false);
        self.main.sync();
        self.marks.push(Checkpoint { pos, buf, base });
    }
    /// Reads tokens in chunks; `logits` also gets the logits of every position from the given one on (for checks; slow).
    fn prefill(&mut self, ids: &[u32], mut logits: Option<(usize, &mut dyn FnMut(&[f32]))>) {
        let t0 = Instant::now();
        let (mut at, mut sent, mut last) = (0, 0usize, 0);
        while at < ids.len() && !self.cancel.load(Relaxed) {
            let (now, end) = (self.tokens.len(), self.tokens.len() + ids.len() - at + self.after);
            // a chunk also ends where a checkpoint is wanted
            let split = self.splits.iter().copied().filter(|&s| s >= now + 256 && s < end).min().map(|s| s - now);
            let t = (ids.len() - at).min(self.opt.chunk).min(split.unwrap_or(usize::MAX));
            let t = pieces(&self.pictures, now, t, usize::MAX / 2)[0].1;
            // what is reported is what the GPU is done with: all but the last chunk
            if sent >= 2 { self.ev[sent % 2].wait(); self.report_progress(last); } // at most two chunks ahead of the GPU, so that a cancelled prompt ends soon
            if self.win > 0 { self.advance_kv(now + t); }
            let place = unsafe { self.h_ids.add(now) };
            for (i, &id) in ids[at..at + t].iter().enumerate() { unsafe { *place.add(i) = word(id) }; }
            self.graph(p(place), now, t, true, logits.is_none(), None);
            self.stage_parity ^= 1;
            self.main.record(self.ev[sent % 2]);
            sent += 1;
            self.held = (self.held.0.max((now + t).saturating_sub(WINDOW) / 16 * 16), now + t);
            if let Some((from, f)) = logits.as_mut().filter(|l| l.0 < at + t) {
                for i in (from.saturating_sub(at)..t).step_by(WIDEST) {
                    let n = (t - i).min(WIDEST);
                    self.unsummed = true;
                    self.head(self.sc.x + (i * H * 2) as Ptr, n);
                    self.unsummed = false;
                    for r in 0..n { f(&self.row(r)); }
                }
            }
            self.tokens.extend_from_slice(&ids[at..at + t]);
            at += t;
            last = t;
            // One more shortly before the end, for another question about the same text, and one now and then in long prompts.
            let rest = ids.len() - at + self.after;
            if split == Some(t) { self.mark(true); }
            else if logits.is_none() && rest >= 64 && (rest < self.opt.chunk + 64 || (now + t) / 8192 > now / 8192) { self.mark(rest < self.opt.chunk + 64 && ids.len() + self.after >= 4096); } // the end of a long document is worth keeping
        }
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        self.times[5] += t0.elapsed().as_secs_f64();
    }
}

impl crate::run::Engine for Engine {
    fn prepare(&mut self, ids: &[u32]) -> Result<(usize, usize), String> { Engine::prepare(self, ids) }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) { Engine::generate(self, first, max, sp, rules, f) }
    fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>) { Engine::feed(self, ids, n, logits) }
    fn prefill(&mut self, ids: &[u32]) { Engine::prefill(self, ids, None) }
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32])) { Engine::prefill(self, ids, Some((from, f))) }
    fn reset(&mut self) { self.main.sync(); if self.win > 0 { self.spill_copy.sync(); self.first = 0; self.stage_parity = 0; self.stage_prefetched = NO_PREFETCH; } self.tokens.clear(); self.last = None; self.held = (0, 0); while let Some(m) = self.marks.pop() { self.spare.push(m.buf); } }
    fn switch_to(&mut self, ids: &[u32]) -> bool { Engine::switch_to(self, ids) }
    fn split_at(&mut self, pos: usize) { if pos >= 1024 { self.splits.push(pos); } }
    fn width(&self) -> usize { H }
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> { Engine::open_eyes(self, file, pictures) }
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>) { self.pictures = p; }
    fn set_cancel(&mut self, c: Arc<AtomicBool>) { self.cancel = c; }
    fn set_progress(&mut self, p: Option<ProgressCallback>) { self.progress = p; }
    fn set_usual(&mut self, usual: std::ops::Range<u32>) { self.usual = usual; }
    fn set_memory(&mut self, _tokens: f32) {}
    fn sources(&mut self, all: Vec<Vec<u32>>) { self.look.sources(all) }
    fn tokens(&self) -> &[u32] { &self.tokens }
    fn opt(&mut self) -> &mut Options { &mut self.opt }
    fn times(&mut self) -> &mut [f64; 6] { &mut self.times }
    fn stats(&self) -> Stats { self.stats }
    fn trust(&self) -> String { if self.draft.is_none() { return "-".into(); } self.trust[..4].iter().map(|r| r.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join(" | ") }
    fn pcie(&self) -> f64 { 0.0 }
    fn max_ctx(&self) -> usize { self.ctx }
    fn vram_bytes(&self) -> usize { self.own }
    fn model_storage(&self) -> [usize; 3] { [self.m.vram + self.draft.as_ref().map_or(0, |d| d.vram), 0, 0] }
    fn vram_experts(&self) -> usize { 0 }
    fn all_experts(&self) -> usize { 0 }
    fn lookups(&self) -> usize { 0 }
    fn widest(&self) -> usize { WIDEST }
    fn verify_indexer(&mut self) -> Result<String, String> { Ok("none in this engine".into()) }
    fn verify_chats(&mut self) -> Result<String, String> { self.compare_chats() }
    fn verify_sampler(&mut self) -> Result<String, String> { Ok("the kernels of the other engines".into()) }
    fn verify_experts(&mut self) -> Result<String, String> { Ok("no experts in this model".into()) }
    fn profile(&mut self) { println!("not available for this model"); }
    fn timeline(&mut self) { println!("not available for this model"); }
    fn shape(&self) -> String { format!("kv {} {} of {FULL_LAYERS} held {HELD}", self.opt.kv.name(), self.form.both()) }
    fn known(&self) -> Vec<&[u32]> { (0..self.chats.len()).map(|i| self.chat(i).0).chain(self.parked.iter().map(|p| &p.tokens[..])).collect() }
    fn knows(&self, ids: &[u32]) -> usize { Engine::knows(self, ids) }
    fn hand_out(&mut self, i: usize, out: &mut dyn FnMut(Piece) -> bool) -> Result<bool, String> { Engine::hand_out(self, i, out) }
    fn take_in(&mut self, h: Head, read: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<(), String> { Engine::take_in(self, h, read) }
    fn slots(&self) -> usize { self.chats.len() }
    fn set_pause(&mut self, p: Arc<AtomicBool>) { self.pause = Some(p); }
    fn seat(&mut self, ids: &[u32], _: &[(usize, Arc<Picture>)], busy: &[usize]) -> Option<(usize, bool)> { self.seat_chat(ids, busy) }
    fn settle(&mut self, busy: &[usize]) -> Vec<usize> { self.settle_chats(busy) }
    fn select(&mut self, slot: usize) { Engine::select(self, slot) }
    /// A chunk takes most of a second, as with Muse: one while others write, two otherwise.
    fn read(&mut self, ids: &[u32], most: usize) -> Result<(usize, usize, bool), String> { let n = self.opt.chunk; self.prepare_part(ids, most.min(if most <= 2 * CHUNK { n } else { 2 * n })) }
    fn begin(&mut self, first: u32, max: usize, sp: &Sampling) { self.begin_answer(first, max, sp) }
    fn write(&mut self, pens: &mut [Pen]) { self.write_all(pens) }
    fn finish(&mut self, slot: usize) -> Told { self.finish_answer(slot) }
}
